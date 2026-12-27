# SPDX-License-Identifier: Apache-2.0
"""Staged FlashInfer prefill over the Muse INT4 group32 cache."""
import os

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.int4_group32 import load_int4_group32


STAGED_PREFILL_WORKSPACE_BYTES = 64 << 20


@triton.jit
def _stage_pages(
    key, value, page_ids, valid_tokens, out_key, out_value,
    key_bs, key_ts, key_hs, value_bs, value_ts, value_hs,
    PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
):
    dst_page = tl.program_id(0)
    head = tl.program_id(1)
    token = tl.program_id(2) * TILE_TOKENS + tl.arange(0, TILE_TOKENS)
    dim = tl.arange(0, DIM)
    src_page = tl.load(page_ids + dst_page).to(tl.int64)
    populated = token[:, None] < tl.load(valid_tokens + dst_page)
    k = load_int4_group32(
        key + src_page * key_bs + token[:, None] * key_ts + head * key_hs,
        dim[None, :], populated,
    )
    v = load_int4_group32(
        value + src_page * value_bs + token[:, None] * value_ts + head * value_hs,
        dim[None, :], populated,
    )
    offset = ((dst_page * PAGE_SIZE + token[:, None]) * HEADS + head) * DIM
    in_page = token[:, None] < PAGE_SIZE
    tl.store(out_key + offset + dim[None, :], k, in_page)
    tl.store(out_value + offset + dim[None, :], v, in_page)


class Int4FlashInferPrefill:
    def __init__(self, device, page_size, num_heads, num_kv_heads, head_dim, scale):
        self.device = device
        self.page_size = page_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = scale
        staging_mib = int(os.getenv("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB", "32"))
        if staging_mib < 1:
            raise ValueError("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB must be a positive integer")
        fp16_page_bytes = 2 * page_size * num_kv_heads * head_dim * torch.float16.itemsize
        self.max_pages = (staging_mib << 20) // fp16_page_bytes
        self.wrapper = None
        self.staged = None

    def plan(self, metadata):
        qo = metadata.query_start_loc_cpu
        lengths = metadata.seq_lens_cpu_upper_bound
        if lengths is None or metadata.is_prefilling is None:
            return False
        count = metadata.num_reqs
        if count == 0 or not bool(metadata.is_prefilling[:count].all()):
            return False
        lengths = lengths[:count]
        page_size = self.page_size
        if metadata.max_seq_len > self.max_pages * page_size:
            return False
        num_pages = ((lengths + page_size - 1) // page_size).tolist()
        total_pages = sum(num_pages)
        if total_pages > self.max_pages or min(num_pages) <= 0:
            return False

        last = ((lengths - 1) % page_size + 1).to(torch.int32)
        indptr = torch.tensor([0] + num_pages, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        rows = [metadata.block_table_tensor[i, :n] for i, n in enumerate(num_pages)]
        self.page_ids = torch.cat(rows)
        full_pages = torch.full((total_pages,), page_size, dtype=torch.int32)
        full_pages[indptr[1:].long() - 1] = last
        self.valid_tokens = full_pages.to(self.device)
        self.total_pages = total_pages
        if self.staged is None or self.staged.shape[1] < total_pages:
            capacity = min(self.max_pages, triton.next_power_of_2(total_pages))
            self.staged = None
            self.staged = torch.empty(
                (2, capacity, page_size, self.num_kv_heads, self.head_dim),
                device=self.device, dtype=torch.float16,
            )
        if self.wrapper is None:
            from flashinfer import BatchPrefillWithPagedKVCacheWrapper

            workspace = torch.empty(
                STAGED_PREFILL_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device,
            )
            self.wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        self.wrapper.plan(
            qo[:count + 1], indptr, torch.arange(total_pages, dtype=torch.int32, device=self.device),
            last, self.num_heads, self.num_kv_heads, self.head_dim, page_size,
            causal=True, q_data_type=torch.float16, kv_data_type=torch.float16,
            sm_scale=self.scale,
        )
        return True

    def run(self, query, key_cache, value_cache, output):
        stage_k = self.staged[0, :self.total_pages]
        stage_v = self.staged[1, :self.total_pages]
        _stage_pages[(self.total_pages, self.num_kv_heads, triton.cdiv(self.page_size, 8))](
            key_cache, value_cache, self.page_ids, self.valid_tokens, stage_k, stage_v,
            *key_cache.stride()[:3], *value_cache.stride()[:3],
            self.page_size, self.num_kv_heads, self.head_dim, 8, num_warps=4,
        )
        self.wrapper.run(query.contiguous(), (stage_k, stage_v), out=output)
