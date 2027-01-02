# SPDX-License-Identifier: Apache-2.0
"""Staged FlashInfer prefill over the Muse INT4 group32 cache."""
import os

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.int4_group32 import load_int4_group32


STAGED_PREFILL_WORKSPACE_BYTES = 64 << 20
STAGED_PREFILL_MIN_WORKSPACE_BYTES = 256
STAGED_PREFILL_MAX_RETAINED_WRAPPERS = 8


def merge_attention_state_(acc_o, acc_lse, part_o, part_lse):
    """Merge a partial attention state into ``(acc_o, acc_lse)`` in place.

    FlashInfer returns LSE in base 2, and ``acc_o``/``acc_lse`` accumulate in
    float32. Partial outputs may be float16. This helper is kept on plain torch
    ops so the LSE merge can be unit tested without a GPU.
    """
    m = torch.maximum(acc_lse, part_lse)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w_acc = torch.exp2(acc_lse - m_safe)
    w_part = torch.exp2(part_lse - m_safe)
    denom = w_acc + w_part
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    w_acc = (w_acc / safe_denom).unsqueeze(-1)
    w_part = (w_part / safe_denom).unsqueeze(-1)
    acc_o.mul_(w_acc).add_(part_o.to(torch.float32) * w_part)
    merged_lse = torch.where(
        denom > 0,
        m_safe + torch.log2(safe_denom),
        torch.full_like(acc_lse, float("-inf")),
    )
    acc_lse.copy_(merged_lse)


@triton.jit
def _stage_pages(
    key, value, page_ids, valid_tokens, page_offset, out_key, out_value,
    key_bs, key_ts, key_hs, value_bs, value_ts, value_hs,
    PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
):
    dst_page = tl.program_id(0)
    head = tl.program_id(1)
    token = tl.program_id(2) * TILE_TOKENS + tl.arange(0, TILE_TOKENS)
    dim = tl.arange(0, DIM)
    src_page = tl.load(page_ids + page_offset + dst_page).to(tl.int64)
    populated = token[:, None] < tl.load(valid_tokens + page_offset + dst_page)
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
        raw_staging_mib = os.getenv("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB", "")
        staging_mib = int(raw_staging_mib.strip() or "32")
        if staging_mib < 1:
            raise ValueError("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB must be a positive integer")
        fp16_page_bytes = 2 * page_size * num_kv_heads * head_dim * torch.float16.itemsize
        self.max_pages = (staging_mib << 20) // fp16_page_bytes
        if self.max_pages < 1:
            raise ValueError("staging budget is smaller than one FP16 KV page")
        self.workspace = None
        self.workspace_bytes = 0
        self.wrappers = []
        self.wrapper_int_bytes = 0
        self.wrapper = None
        self.staged = None
        self.page_ids = None
        self.valid_tokens = None
        self.total_pages = 0
        self.segmented = False
        self.request_segments = []
        self.part_o = None
        self.part_lse = None
        self.acc_o = None
        self.acc_lse = None

    def _new_wrapper(self, float_workspace, int_bytes):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        wrapper = BatchPrefillWithPagedKVCacheWrapper(
            float_workspace, "NHD", backend="fa2",
        )
        wrapper.reset_workspace_buffer(
            float_workspace,
            torch.empty(
                max(16, int_bytes), dtype=torch.uint8, device=self.device,
            ),
        )
        return wrapper

    def _get_probe_wrapper(self):
        if not self.wrappers:
            dummy = torch.empty(
                STAGED_PREFILL_MIN_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=self.device,
            )
            self.wrappers.append(self._new_wrapper(dummy, 16))
        return self.wrappers[0]

    def _workspace_sizes(self, wrapper, qo, indptr, indices, last, causal):
        try:
            float_bytes, int_bytes = wrapper.workspace_size(
                qo, indptr, indices, last,
                self.num_heads, self.num_kv_heads, self.head_dim, self.page_size,
                causal=causal, q_data_type=torch.float16,
                kv_data_type=torch.float16, sm_scale=self.scale,
            )
        except (AttributeError, NotImplementedError):
            # Older FlashInfer builds do not expose a workspace size query.
            return STAGED_PREFILL_WORKSPACE_BYTES, 8 << 20
        return (
            max(STAGED_PREFILL_MIN_WORKSPACE_BYTES, int(float_bytes)),
            max(16, int(int_bytes)),
        )

    def _synchronize_stream(self):
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _reset_allocations(self):
        # Release partial plan buffers after an OOM so the next call can retry
        # or fall back to Triton without retaining half-built plan state.
        self._synchronize_stream()
        self.workspace = None
        self.workspace_bytes = 0
        self.wrappers = []
        self.wrapper_int_bytes = 0
        self.wrapper = None
        self.staged = None
        self.part_o = None
        self.part_lse = None
        self.acc_o = None
        self.acc_lse = None
        self.segmented = False
        self.request_segments = []
        self.total_pages = 0

    def _prepare_wrappers(self, count, float_bytes, int_bytes):
        workspace_grows = (
            self.workspace is not None and self.workspace_bytes < float_bytes
        )
        int_grows = bool(self.wrappers) and int_bytes > self.wrapper_int_bytes
        synchronized = False
        if workspace_grows or int_grows:
            self._synchronize_stream()
            synchronized = True
        if self.workspace is None or self.workspace_bytes < float_bytes:
            self.workspace = torch.empty(
                float_bytes, dtype=torch.uint8, device=self.device,
            )
            self.workspace_bytes = self.workspace.numel()
            workspace_changed = True
        else:
            workspace_changed = False
        retain = max(count, STAGED_PREFILL_MAX_RETAINED_WRAPPERS)
        if len(self.wrappers) > retain:
            # Keep a bounded high-water pool so changing batch segment counts
            # (for example long/short prefill alternation) does not synchronize
            # and reallocate wrappers on every routine shrink.  Only prune
            # above the retention cap.
            if not synchronized:
                self._synchronize_stream()
            del self.wrappers[retain:]
        if workspace_changed or int_bytes > self.wrapper_int_bytes:
            self.wrapper_int_bytes = max(self.wrapper_int_bytes, int_bytes)
            for wrapper in self.wrappers:
                wrapper.reset_workspace_buffer(
                    self.workspace,
                    torch.empty(
                        self.wrapper_int_bytes,
                        dtype=torch.uint8,
                        device=self.device,
                    ),
                )
        while len(self.wrappers) < count:
            self.wrappers.append(
                self._new_wrapper(self.workspace, self.wrapper_int_bytes)
            )

    def _ensure_staged(self, pages):
        if self.staged is None or self.staged.shape[1] < pages:
            if self.staged is not None:
                self._synchronize_stream()
            capacity = min(self.max_pages, triton.next_power_of_2(pages))
            self.staged = None
            self.staged = torch.empty(
                (2, capacity, self.page_size, self.num_kv_heads, self.head_dim),
                device=self.device, dtype=torch.float16,
            )

    def _ensure_merge_buffers(self, tokens):
        if self.part_o is None or self.part_o.shape[0] < tokens:
            if self.part_o is not None:
                self._synchronize_stream()
            self.part_o = torch.empty(
                (tokens, self.num_heads, self.head_dim),
                device=self.device, dtype=torch.float16,
            )
            self.part_lse = torch.empty(
                (tokens, self.num_heads), device=self.device, dtype=torch.float32,
            )
            self.acc_o = torch.empty(
                (tokens, self.num_heads, self.head_dim),
                device=self.device, dtype=torch.float32,
            )
            self.acc_lse = torch.empty(
                (tokens, self.num_heads), device=self.device, dtype=torch.float32,
            )

    def plan(self, metadata):
        qo = metadata.query_start_loc_cpu
        lengths = metadata.seq_lens_cpu_upper_bound
        if lengths is None or metadata.is_prefilling is None:
            return False
        count = int(metadata.num_reqs)
        if count == 0 or not bool(metadata.is_prefilling[:count].all()):
            return False
        if qo.shape[0] < count + 1:
            return False
        qo = qo[:count + 1]
        lengths = lengths[:count]
        page_size = self.page_size
        if bool((lengths <= 0).any()):
            return False
        if int(qo[0].item()) != 0:
            return False
        q_lens_t = qo[1:] - qo[:-1]
        if bool((q_lens_t <= 0).any()):
            return False
        if bool((lengths < q_lens_t).any()):
            return False
        if int(qo[-1].item()) != int(metadata.num_actual_tokens):
            return False
        num_pages = ((lengths + page_size - 1) // page_size).tolist()
        total_pages = sum(num_pages)
        if total_pages <= 0 or min(num_pages) <= 0:
            return False
        block_table = metadata.block_table_tensor
        if (
            block_table is None
            or block_table.ndim != 2
            or block_table.shape[0] < count
            or block_table.shape[1] < max(num_pages)
        ):
            return False

        last = ((lengths - 1) % page_size + 1).to(torch.int32)
        indptr = torch.tensor([0] + num_pages, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        rows = [block_table[i, :n] for i, n in enumerate(num_pages)]
        self.page_ids = torch.cat(rows)
        full_pages = torch.full((total_pages,), page_size, dtype=torch.int32)
        full_pages[indptr[1:].long() - 1] = last
        self.valid_tokens = full_pages.to(self.device)
        self.total_pages = total_pages

        if total_pages <= self.max_pages and metadata.max_seq_len <= self.max_pages * page_size:
            try:
                self.segmented = False
                self.request_segments = []
                self._ensure_staged(total_pages)
                indices = torch.arange(
                    total_pages, dtype=torch.int32, device=self.device,
                )
                float_bytes, int_bytes = self._workspace_sizes(
                    self._get_probe_wrapper(), qo, indptr, indices, last, True,
                )
                self._prepare_wrappers(1, float_bytes, int_bytes)
                wrapper = self.wrappers[0]
                wrapper.plan(
                    qo, indptr,
                    indices,
                    last, self.num_heads, self.num_kv_heads, self.head_dim, page_size,
                    causal=True, q_data_type=torch.float16, kv_data_type=torch.float16,
                    sm_scale=self.scale,
                )
                self.wrapper = wrapper
                return True
            except torch.cuda.OutOfMemoryError:
                self._reset_allocations()
                return False

        q_lens = q_lens_t.tolist()
        q_starts = qo[:-1].tolist()
        q_ends = qo[1:].tolist()

        plan_slots = {}
        plan_specs = []
        request_segments = []
        max_q = 0
        for req in range(count):
            seq_len = int(lengths[req])
            q_len = int(q_lens[req])
            past = seq_len - q_len
            pages = int(num_pages[req])
            page_base = int(indptr[req])
            if past < 0:
                return False
            raw_segments = []
            if pages <= self.max_pages:
                raw_segments.append((0, pages, int(last[req]), True))
            else:
                final_start = past // page_size
                if final_start <= 0:
                    return False
                final_pages = pages - final_start
                if final_pages > self.max_pages:
                    return False
                cursor = 0
                remaining = final_start
                while remaining > self.max_pages:
                    raw_segments.append((cursor, self.max_pages, page_size, False))
                    cursor += self.max_pages
                    remaining -= self.max_pages
                if remaining > 0:
                    raw_segments.append((cursor, remaining, page_size, False))
                raw_segments.append(
                    (final_start, final_pages, int(last[req]), True)
                )
            segments = []
            for page_start, page_count, last_len, causal in raw_segments:
                key = (q_len, page_count, last_len, causal)
                slot = plan_slots.get(key)
                if slot is None:
                    slot = len(plan_specs)
                    plan_slots[key] = slot
                    plan_specs.append(key)
                segments.append((page_base + page_start, page_count, slot))
            request_segments.append((int(q_starts[req]), int(q_ends[req]), q_len, segments))
            max_q = max(max_q, q_len)

        max_segment_pages = 0
        for req, (_, _, _, segments) in enumerate(request_segments):
            for _, page_count, _ in segments:
                max_segment_pages = max(max_segment_pages, page_count)
        if max_segment_pages <= 0 or max_segment_pages > self.max_pages:
            return False
        try:
            self._ensure_staged(max_segment_pages)
            self._ensure_merge_buffers(max_q)

            max_float_bytes = 0
            max_int_bytes = 0
            probe = self._get_probe_wrapper()
            for q_len, page_count, last_len, causal in plan_specs:
                float_bytes, int_bytes = self._workspace_sizes(
                    probe,
                    torch.tensor([0, q_len], dtype=torch.int32),
                    torch.tensor([0, page_count], dtype=torch.int32),
                    torch.arange(page_count, dtype=torch.int32, device=self.device),
                    torch.tensor([last_len], dtype=torch.int32),
                    causal,
                )
                max_float_bytes = max(max_float_bytes, float_bytes)
                max_int_bytes = max(max_int_bytes, int_bytes)
            self._prepare_wrappers(len(plan_specs), max_float_bytes, max_int_bytes)

            for slot, (q_len, page_count, last_len, causal) in enumerate(plan_specs):
                wrapper = self.wrappers[slot]
                wrapper.plan(
                    torch.tensor([0, q_len], dtype=torch.int32),
                    torch.tensor([0, page_count], dtype=torch.int32),
                    torch.arange(page_count, dtype=torch.int32, device=self.device),
                    torch.tensor([last_len], dtype=torch.int32),
                    self.num_heads, self.num_kv_heads, self.head_dim, page_size,
                    causal=causal, q_data_type=torch.float16, kv_data_type=torch.float16,
                    sm_scale=self.scale,
                )
            self.segmented = True
            self.request_segments = request_segments
            return True
        except torch.cuda.OutOfMemoryError:
            self._reset_allocations()
            return False

    def run(self, query, key_cache, value_cache, output):
        if not self.segmented:
            stage_k = self.staged[0, :self.total_pages]
            stage_v = self.staged[1, :self.total_pages]
            _stage_pages[(self.total_pages, self.num_kv_heads, triton.cdiv(self.page_size, 8))](
                key_cache, value_cache, self.page_ids, self.valid_tokens, 0,
                stage_k, stage_v,
                *key_cache.stride()[:3], *value_cache.stride()[:3],
                self.page_size, self.num_kv_heads, self.head_dim, 8, num_warps=4,
            )
            self.wrapper.run(query.contiguous(), (stage_k, stage_v), out=output)
            return

        query = query.contiguous()
        for q_start, q_end, q_len, segments in self.request_segments:
            q_req = query[q_start:q_end]
            part_o = self.part_o[:q_len]
            part_lse = self.part_lse[:q_len]
            acc_o = self.acc_o[:q_len]
            acc_lse = self.acc_lse[:q_len]
            first = True
            for page_offset, page_count, slot in segments:
                stage_k = self.staged[0, :page_count]
                stage_v = self.staged[1, :page_count]
                _stage_pages[(page_count, self.num_kv_heads, triton.cdiv(self.page_size, 8))](
                    key_cache, value_cache, self.page_ids, self.valid_tokens,
                    page_offset, stage_k, stage_v,
                    *key_cache.stride()[:3], *value_cache.stride()[:3],
                    self.page_size, self.num_kv_heads, self.head_dim, 8, num_warps=4,
                )
                self.wrappers[slot].run(
                    q_req, (stage_k, stage_v), out=part_o, lse=part_lse,
                    return_lse=True, lse_base="log2", lse_layout="NH",
                )
                if first:
                    acc_o.copy_(part_o)
                    acc_lse.copy_(part_lse)
                    first = False
                else:
                    merge_attention_state_(acc_o, acc_lse, part_o, part_lse)
            output[q_start:q_end].copy_(acc_o)
