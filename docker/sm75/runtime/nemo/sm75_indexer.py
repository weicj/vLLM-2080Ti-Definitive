# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 paged FP16 indexer for Turing."""

import os
from collections import OrderedDict

import torch

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerBackend
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping


_PREFILL_MAX_TOKENS = int(os.getenv("VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS", "32768"))
if _PREFILL_MAX_TOKENS < 1:
    raise ValueError("VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS must be a positive integer")


class SM75IndexerMetadataBuilder(AttentionMetadataBuilder):
    # Capture fixes the score width at the maximum model length. The
    # device sequence lengths and block table still update every replay.
    # Full decode graphs use fixed one-request MTP batches. Metadata tensors
    # are updated in place before replay, while piecewise prefill routes
    # request-dependent work through eager breaks.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.slot_mapping = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int64,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CommonAttentionMetadata:
        from dataclasses import replace

        common = common_attn_metadata
        slots = get_compressed_slot_mapping(
            common.num_actual_tokens,
            common.slot_mapping,
            common.query_start_loc,
            common.seq_lens,
            common.block_table_tensor,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=self.slot_mapping,
        )
        return replace(common, slot_mapping=slots)


class SM75IndexerBackend(KimiK3IndexerBackend):
    @staticmethod
    def get_name() -> str:
        return "MISTRAL_SM75_INDEXER"

    @staticmethod
    def get_builder_cls() -> type[SM75IndexerMetadataBuilder]:
        return SM75IndexerMetadataBuilder


@triton.jit
def _store_keys(keys, slots, cache, keys_stride, cache_stride, PAGE: tl.constexpr,
                DIM: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row)
    channels = tl.arange(0, DIM)
    values = tl.load(keys + row * keys_stride + channels)
    base = (slot // PAGE).to(tl.int64) * cache_stride + (slot % PAGE) * DIM
    tl.store(cache + base + channels, values, slot >= 0)


@triton.jit(do_not_specialize=["total_width", "base_col"])
def _paged_scores(
    q, cache, weights, request_ids, ends, table, output,
    q_stride, q_head_stride, cache_stride, weights_stride, table_stride,
    total_width, base_col, output_stride,
    PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    local_col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = base_col + local_col
    req = tl.load(request_ids + row)
    end = tl.load(ends + row)
    valid = (col < end) & (col < total_width)
    page = tl.load(table + req * table_stride + col // PAGE, valid, 0).to(tl.int64)
    key_offsets = page * cache_stride + (col % PAGE) * DIM
    heads = tl.arange(0, 16)
    channels = tl.arange(0, 32)
    product = tl.full((16, TILE), 0.0, tl.float32)
    for start in tl.range(0, DIM, 32, loop_unroll_factor=1):
        query = tl.load(
            q + row * q_stride + heads[:, None] * q_head_stride
            + start + channels[None, :],
            heads[:, None] < HEADS,
            0,
        )
        keys = tl.load(
            cache + key_offsets[None, :] + start + channels[:, None],
            valid[None, :],
            0,
        )
        product = tl.dot(query, keys, product)
    weight = tl.load(weights + row * weights_stride + heads, heads < HEADS, 0)
    score = tl.sum(tl.maximum(product, 0.0) * weight[:, None], axis=0)
    tl.store(
        output + row * output_stride + local_col,
        tl.where(valid, score, -float("inf")),
        local_col < output_stride,
    )


@triton.jit
def _paged_decode_graph_scores(
    q, cache, weights, request_ids, ends, table, output,
    q_stride, q_head_stride, cache_stride, weights_stride, table_stride,
    output_stride,
    PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    TILE: tl.constexpr, WORKERS: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(request_ids + row)
    end = tl.load(ends + row)
    for tile in tl.range(tl.program_id(1), tl.cdiv(end, TILE), WORKERS):
        col = tile * TILE + tl.arange(0, TILE)
        valid = col < end
        page = tl.load(table + req * table_stride + col // PAGE, valid, 0).to(tl.int64)
        key_offsets = page * cache_stride + (col % PAGE) * DIM
        heads = tl.arange(0, 16)
        channels = tl.arange(0, 32)
        product = tl.full((16, TILE), 0.0, tl.float32)
        for start in tl.range(0, DIM, 32, loop_unroll_factor=1):
            query = tl.load(
                q + row * q_stride + heads[:, None] * q_head_stride
                + start + channels[None, :],
                heads[:, None] < HEADS,
                0,
            )
            keys = tl.load(
                cache + key_offsets[None, :] + start + channels[:, None],
                valid[None, :],
                0,
            )
            product = tl.dot(query, keys, product)
        weight = tl.load(weights + row * weights_stride + heads, heads < HEADS, 0)
        score = tl.sum(tl.maximum(product, 0.0) * weight[:, None], axis=0)
        tl.store(
            output + row * output_stride + col,
            score,
            valid,
        )


@triton.jit
def _single_request_graph_scores(
    q, cache, weights, ends, table, output,
    q_stride, q_head_stride, cache_stride, weights_stride, output_stride,
    PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    TILE: tl.constexpr, WORKERS: tl.constexpr, ROWS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
):
    query_head = tl.arange(0, QUERY_HEADS)
    query_rows = query_head // HEADS
    head = query_head % HEADS
    row_idx = tl.arange(0, QUERY_HEADS // HEADS)
    row_end = tl.load(ends + row_idx, row_idx < ROWS, 0)
    max_end = tl.max(row_end, axis=0)
    channels = tl.arange(0, 32)
    weight = tl.load(
        weights + query_rows * weights_stride + head, query_rows < ROWS, 0
    )
    for tile in tl.range(tl.program_id(0), tl.cdiv(max_end, TILE), WORKERS):
        cols = tile * TILE + tl.arange(0, TILE)
        valid_key = cols < max_end
        pages = tl.load(table + cols // PAGE, valid_key, 0).to(tl.int64)
        key_offsets = pages * cache_stride + (cols % PAGE) * DIM
        product = tl.full((QUERY_HEADS, TILE), 0.0, tl.float32)
        for start in tl.range(0, DIM, 32, loop_unroll_factor=1):
            query = tl.load(
                q + query_rows[:, None] * q_stride + head[:, None] * q_head_stride
                + start + channels[None, :],
                query_rows[:, None] < ROWS,
                0,
            )
            key = tl.load(
                cache + key_offsets[None, :] + start + channels[:, None],
                valid_key[None, :],
                0,
            )
            product = tl.dot(query, key, product)
        weighted = tl.maximum(product, 0.0) * weight[:, None]
        score = tl.sum(weighted.reshape(QUERY_HEADS // HEADS, HEADS, TILE), axis=1)
        tl.store(
            output + row_idx[:, None] * output_stride + cols[None, :],
            score,
            (row_idx[:, None] < ROWS) & (cols[None, :] < row_end[:, None]),
        )


@triton.jit(do_not_specialize=["width"])
def _stage_paged_keys(cache, table, staged, width, cache_stride, PAGE: tl.constexpr,
                      DIM: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < width
    pages = tl.load(table + cols // PAGE, valid, 0).to(tl.int64)
    offsets = pages * cache_stride + (cols % PAGE) * DIM
    dims = tl.arange(0, DIM)
    keys = tl.load(cache + offsets[:, None] + dims[None, :], valid[:, None], 0)
    tl.store(staged + cols[:, None] * DIM + dims[None, :], keys, valid[:, None])


@triton.jit
def _update_staged_keys(keys, positions, staged, keys_stride, DIM: tl.constexpr):
    """Copy newly-produced logical rows into a persistent staged key matrix."""
    row = tl.program_id(0)
    position = tl.load(positions + row).to(tl.int64)
    channels = tl.arange(0, DIM)
    tl.store(
        staged + position * DIM + channels,
        tl.load(keys + row * keys_stride + channels),
    )


@triton.jit
def _encode_e4m3(values):
    magnitude = tl.minimum(tl.abs(values), 448.0)
    exponent = tl.floor(tl.log2(tl.maximum(magnitude, 0.015625)))
    mantissa = tl.extra.cuda.libdevice.rint(
        magnitude * tl.exp2(3.0 - exponent)
    )
    encoding = (exponent + 6).to(tl.int32) * 8 + mantissa.to(tl.int32)
    return encoding.to(tl.uint8) | tl.where(
        values < 0, 128, 0
    ).to(tl.uint8)


@triton.jit
def _decode_e4m3(bits):
    bits = bits.to(tl.int32)
    exponent = ((bits >> 3) & 15).to(tl.int32)
    mantissa = (bits & 7).to(tl.float32) * 0.125
    fraction = tl.where(exponent == 0, mantissa, 1.0 + mantissa)
    value = fraction * tl.exp2((tl.maximum(exponent, 1) - 7).to(tl.float32))
    return tl.where((bits & 128) != 0, -value, value)


@triton.jit
def _stage_paged_keys_fp8(
    cache, table, staged, scales, width, cache_stride, PAGE: tl.constexpr,
    DIM: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < width
    pages = tl.load(table + rows // PAGE, valid, 0).to(tl.int64)
    offsets = pages * cache_stride + (rows % PAGE) * DIM
    channels = tl.arange(0, DIM)
    for start in tl.range(0, DIM, GROUP):
        group_channels = start + tl.arange(0, GROUP)
        group = tl.load(
            cache + offsets[:, None] + group_channels[None, :], valid[:, None], 0
        )
        max_abs = tl.max(tl.abs(group), axis=1)
        scale = tl.where(max_abs > 0, max_abs / 448.0, 1.0)
        encoded = _encode_e4m3(group / scale[:, None])
        tl.store(
            staged + rows[:, None] * DIM + start + tl.arange(0, GROUP)[None, :],
            encoded,
            valid[:, None],
        )
        tl.store(scales + rows * (DIM // GROUP) + start // GROUP, scale, valid)


@triton.jit
def _update_staged_keys_fp8(
    keys, positions, staged, scales, keys_stride, DIM: tl.constexpr,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    position = tl.load(positions + row).to(tl.int64)
    for start in tl.range(0, DIM, GROUP):
        group_channels = start + tl.arange(0, GROUP)
        group = tl.load(keys + row * keys_stride + group_channels)
        max_abs = tl.max(tl.abs(group), axis=0)
        scale = tl.where(max_abs > 0, max_abs / 448.0, 1.0)
        encoded = _encode_e4m3(group / scale)
        tl.store(staged + position * DIM + start + tl.arange(0, GROUP), encoded)
        tl.store(scales + position * (DIM // GROUP) + start // GROUP, scale)


@triton.jit
def _dequantize_staged_keys(
    staged, scales, output, width, DIM: tl.constexpr, GROUP: tl.constexpr,
):
    rows = tl.program_id(0)
    valid = rows < width
    channels = tl.arange(0, DIM)
    encoded = tl.load(staged + rows * DIM + channels, valid)
    values = _decode_e4m3(encoded)
    group_scales = tl.load(
        scales + rows * (DIM // GROUP) + channels // GROUP, valid
    )
    tl.store(output + rows * DIM + channels, values * group_scales, valid)


@triton.jit(do_not_specialize=["width", "num_rows"])
def _paged_prefill_scores(
    q, cache, weights, ends, table, output, num_rows, total_width,
    base_col, output_stride, q_stride, q_head_stride, cache_stride, weights_stride,
    PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, STAGED: tl.constexpr,
):
    # All queries in a tile belong to the same request and read the same keys.
    row_start = tl.program_id(0) * BLOCK_Q
    query_rows = row_start + tl.arange(0, BLOCK_Q)
    query_end = tl.load(ends + query_rows, query_rows < num_rows, 0)
    local_cols = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    cols = base_col + local_cols
    valid_key = (cols < total_width) & (cols < tl.max(query_end, 0))
    if STAGED:
        key_offsets = cols.to(tl.int64) * DIM
    else:
        page = tl.load(table + cols // PAGE, valid_key, 0).to(tl.int64)
        key_offsets = page * cache_stride + (cols % PAGE) * DIM
    query_head = tl.arange(0, BLOCK_Q * HEADS)
    flat_rows = row_start + query_head // HEADS
    head = query_head % HEADS
    chan = tl.arange(0, 32)
    product = tl.full((BLOCK_Q * HEADS, BLOCK_K), 0.0, tl.float32)
    for start in tl.range(0, DIM, 32, loop_unroll_factor=1):
        query = tl.load(
            q + flat_rows[:, None] * q_stride + head[:, None] * q_head_stride
            + start + chan[None, :],
            flat_rows[:, None] < num_rows,
            0,
        )
        key = tl.load(
            cache + key_offsets[None, :] + start + chan[:, None],
            valid_key[None, :],
            0,
        )
        product = tl.dot(query, key, product)
    weight = tl.load(
        weights + flat_rows * weights_stride + head, flat_rows < num_rows, 0
    )
    weighted = tl.maximum(product, 0.0) * weight[:, None]
    scores = tl.sum(weighted.reshape(BLOCK_Q, HEADS, BLOCK_K), 1)
    scores = tl.where(cols[None, :] < query_end[:, None], scores, -float("inf"))
    tl.store(
        output + query_rows[:, None] * output_stride + local_cols[None, :],
        scores,
        (query_rows[:, None] < num_rows) & (local_cols[None, :] < output_stride),
    )


def _torch_prefill_scores(q, keys, weights, base_col, tile_width):
    """Compute a prefill score tile with one tensor-core GEMM.

    The SM75 Triton fallback launches one program for every query and key
    tile.  At long contexts that turns a 512-token chunk into hundreds of
    thousands of small launches.  Host-backed KV has already been staged into
    a contiguous FP16 tensor before this function is called, so cuBLAS can
    process all indexer heads and queries as one ``[rows * heads, dim]`` GEMM.
    """
    rows, heads, dim = q.shape
    keys_tile = keys[base_col : base_col + tile_width]
    query = q.reshape(rows * heads, dim)
    scores = torch.mm(query, keys_tile.transpose(0, 1))
    scores = scores.reshape(rows, heads, tile_width)
    scores.clamp_min_(0.0)
    scores.mul_(weights.to(scores.dtype).unsqueeze(-1))
    return scores.sum(dim=1, dtype=torch.float32)


# Host-backed KV is much larger than the T10 device cache. Keep a bounded set
# of contiguous indexer-key matrices on device so MTP decode can reuse the
# expensive host-to-device read on every step. The cache is per process because
# each TP worker owns a separate indexer cache. Entries are evicted oldest-first
# when a new request would exceed the budget.
_STAGED_KEYS: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor | None, int, int]] = OrderedDict()
_STAGED_KEYS_BYTES = 0


def _staged_nbytes(entry):
    data, scales, _, _ = entry
    size = data.numel() * data.element_size()
    if scales is not None:
        size += scales.numel() * scales.element_size()
    return size


def _staged_keys_for_request(
    cache,
    table,
    req,
    request_id,
    req_width,
    page_size,
    dim,
    k,
    begin,
    end,
    ends,
    metadata,
):
    """Return a reusable contiguous key matrix and refresh appended rows."""
    global _STAGED_KEYS_BYTES

    key = (cache.data_ptr(), request_id)
    query_start = int(metadata.query_start_loc_cpu[req])
    query_stop = int(metadata.query_start_loc_cpu[req + 1])
    computed = max(0, int(req_width) - (query_stop - query_start))
    # The CPU upper bound is exact for ordinary prefill and is the safe
    # optimistic bound for asynchronous speculative decode. It avoids a host
    # synchronization on every indexer layer while sizing and versioning the
    # staged matrix.
    current_end = int(req_width)
    cached = _STAGED_KEYS.get(key)
    # Reuse requires a contiguous prefix. Rollbacks and slot reuse can move
    # backwards. Draft prefill chunks that only write host KV can skip staging
    # and leave a gap ahead of the staged prefix.
    reset = cached is None or computed != cached[3]
    capacity = ((max(req_width, current_end) + 4095) // 4096) * 4096
    if cached is not None and cached[0].shape[0] < capacity:
        reset = True
    use_fp8 = os.getenv("VLLM_NEMO_STAGED_DTYPE", "fp8").lower() == "fp8"
    if reset:
        if cached is not None:
            _STAGED_KEYS_BYTES -= _staged_nbytes(cached)
        if use_fp8:
            staged = torch.empty((capacity, dim), dtype=torch.uint8, device=k.device)
            scales = torch.empty(
                (capacity, dim // 32), dtype=torch.float16, device=k.device
            )
            _stage_paged_keys_fp8[(triton.cdiv(req_width, 32),)](
                cache,
                table[req],
                staged,
                scales,
                req_width,
                cache.stride(0),
                PAGE=page_size,
                DIM=dim,
                GROUP=32,
                BLOCK=32,
            )
        else:
            staged = torch.empty((capacity, dim), dtype=k.dtype, device=k.device)
            scales = None
            _stage_paged_keys[(triton.cdiv(req_width, 32),)](
                cache,
                table[req],
                staged,
                req_width,
                cache.stride(0),
                PAGE=page_size,
                DIM=dim,
                BLOCK=32,
            )
        cached = (staged, scales, capacity, current_end)
        _STAGED_KEYS[key] = cached
        _STAGED_KEYS_BYTES += _staged_nbytes(cached)
    else:
        staged, scales, capacity, _ = cached
        cached = (staged, scales, capacity, max(cached[3], current_end))
        _STAGED_KEYS[key] = cached

    # The cache row is updated above before this function is called. Copy only
    # the current query rows by logical position. This removes a full PCIe scan
    # from every decode step while preserving the exact key values.
    if end > begin:
        positions = ends[begin:end] - 1
        if cached[1] is None:
            _update_staged_keys[(end - begin,)](
                k[begin:end],
                positions,
                cached[0],
                k.stride(0),
                DIM=dim,
            )
        else:
            _update_staged_keys_fp8[(end - begin,)](
                k[begin:end],
                positions,
                cached[0],
                cached[1],
                k.stride(0),
                DIM=dim,
                GROUP=32,
            )

    _STAGED_KEYS.move_to_end(key)
    budget = int(os.getenv("VLLM_NEMO_STAGED_CACHE_MIB", "512")) << 20
    while _STAGED_KEYS_BYTES > budget and len(_STAGED_KEYS) > 1:
        old_key, old = _STAGED_KEYS.popitem(last=False)
        _STAGED_KEYS_BYTES -= _staged_nbytes(old)
    return cached[0], cached[1]


def sm75_indexer(q, k, weights, cache, metadata, output):
    rows = metadata.num_actual_tokens
    output = output[: q.shape[0]]
    output.fill_(-1)
    if rows == 0:
        return output

    page_size = cache.shape[1]
    _store_keys[(rows,)](
        k, metadata.slot_mapping, cache, k.stride(0), cache.stride(0),
        PAGE=page_size, DIM=k.shape[-1],
    )

    starts = metadata.query_start_loc
    tokens = torch.arange(rows, dtype=starts.dtype, device=q.device)
    request_ids = torch.searchsorted(starts[1:], tokens, right=True)
    ends = metadata.seq_lens[request_ids] - starts[request_ids + 1]
    ends = ends + tokens + 1
    width = metadata.max_seq_len
    topk = output.shape[1]
    if (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    ):
        # Capture static tensor sizes but read end positions and block mappings
        # from device buffers on replay. Only visible keys participate.
        table = metadata.block_table_tensor
        capacity = table.shape[1] * page_size
        graph_ends = ends.clamp(0, capacity).to(torch.int32).contiguous()
        scores = torch.empty((rows, capacity), dtype=torch.float32, device=q.device)
        heads = q.shape[1]
        if starts.shape[0] == 2 and heads == 4 and rows <= 4:
            # One request can reuse each host key across its MTP rows.
            _single_request_graph_scores[(256,)](
                q, cache, weights, graph_ends, table, scores,
                q.stride(0), q.stride(1), cache.stride(0), weights.stride(0),
                capacity, PAGE=page_size, HEADS=heads, DIM=q.shape[2],
                TILE=64, WORKERS=256, ROWS=rows, QUERY_HEADS=16, num_stages=1,
            )
        else:
            _paged_decode_graph_scores[(rows, 128)](
                q, cache, weights, request_ids, graph_ends, table, scores,
                q.stride(0), q.stride(1), cache.stride(0), weights.stride(0),
                table.stride(0), capacity, PAGE=page_size, HEADS=q.shape[1],
                DIM=q.shape[2], TILE=64, WORKERS=128, num_stages=1,
            )
        ops.top_k_per_row_decode(
            scores, 1, graph_ends, output, rows, scores.stride(0), 1, topk
        )
        # The decode selector may return the same keys in a different order.
        # Feed sparse attention a consistent reduction order, with padding last.
        selected = output[:rows]
        invalid = torch.iinfo(selected.dtype).max
        ordered = selected.masked_fill(selected < 0, invalid).sort(dim=-1).values
        selected.copy_(ordered.masked_fill(ordered == invalid, -1))
        return output
    if width > (1 << 20):
        return output
    if width <= topk:
        columns = torch.arange(width, dtype=output.dtype, device=q.device)
        output[:rows, :width].copy_(torch.where(columns < ends[:, None], columns, -1))
        return output

    # Stream the exact top-k over fixed-width tiles. A full score matrix is
    # prohibitively large at long contexts and can exhaust the CUDA-graph pool.
    score_tile = 131072
    tile_width_budget = min(score_tile, width)
    # Keep the bounded score workspace large enough to fill the grouped
    # prefill kernel's eight-row query tile. The previous tiny batches left
    # most of each tensor-core tile padded at long contexts.
    batch_rows = max(1, (4 * 1024 * 1024) // (tile_width_budget * 4))
    if batch_rows >= 8:
        batch_rows -= batch_rows % 8
    batch_rows = min(64, batch_rows)
    table = metadata.block_table_tensor
    # Multi-token prefill runs by request so a CTA can share paged keys.
    # Short decode and draft verification use the existing per-query kernel.
    host_backed = "VLLM_NEMO_KV_GPU_MIB" in os.environ
    if metadata.max_query_len >= 8 and q.shape[1] == 4:
        q_offsets = metadata.query_start_loc_cpu.tolist()
        ranges = [
            (req, start, min(stop, rows))
            for req, (start, stop) in enumerate(zip(q_offsets, q_offsets[1:]))
            if start < rows
        ]
    elif host_backed:
        # MTP decode has only a few query rows, but it still needs the same
        # long-context indexer.  Treat each request as a staged prefill-like
        # range so decode does not reread mapped host pages for every score
        # tile and token.
        q_offsets = metadata.query_start_loc_cpu.tolist()
        ranges = [
            (req, start, min(stop, rows))
            for req, (start, stop) in enumerate(zip(q_offsets, q_offsets[1:]))
            if start < rows
        ]
    else:
        ranges = [(None, 0, rows)]
    seq_lens_host = metadata.seq_lens_cpu_upper_bound
    for req, begin, end in ranges:
        if (
            not host_backed
            and req is not None
            and end - begin >= 8
            and width <= _PREFILL_MAX_TOKENS
        ):
            # Bound the score workspace while grouping enough rows for a tensor-core tile.
            prefill_rows = min(128, (1 << 20) // width)
            for start in range(begin, end, prefill_rows):
                stop = min(start + prefill_rows, end)
                batch = stop - start
                scores = torch.empty((batch, width), dtype=torch.float32, device=q.device)
                _paged_prefill_scores[(triton.cdiv(batch, 8), triton.cdiv(width, 64))](
                    q[start:stop], cache, weights[start:stop], ends[start:stop],
                    table[req], scores, batch, width, 0, width, q.stride(0),
                    q.stride(1), cache.stride(0), weights.stride(0),
                    PAGE=page_size, HEADS=q.shape[1], DIM=q.shape[2], BLOCK_Q=8,
                    BLOCK_K=64, STAGED=False, num_stages=1,
                )
                values, indices = scores.topk(topk, dim=-1)
                output[start:stop].copy_(indices.masked_fill_(values == -float("inf"), -1))
            continue
        staged = None
        # A long prefill repeatedly reads the same host pages. Stage each
        # request's keys once to amortize the PCIe copy across query tiles.
        if (
            host_backed
            and req is not None
            and (end - begin >= 16 or metadata.max_query_len < 8)
            and seq_lens_host is not None
            and int(seq_lens_host[req]) >= 8192
        ):
            req_width = int(seq_lens_host[req])
            request_id = (
                int(metadata.req_idx[req])
                if metadata.req_idx is not None
                else req
            )
            max_staged_tokens = int(
                os.getenv("VLLM_NEMO_STAGED_MAX_TOKENS", "65536")
            )
            if req_width <= max_staged_tokens:
                staged, scales = _staged_keys_for_request(
                    cache,
                    table,
                    req,
                    request_id,
                    req_width,
                    page_size,
                    k.shape[-1],
                    k,
                    begin,
                    end,
                    ends,
                    metadata,
                )
        if staged is not None:
            staged_for_gemm = staged
            if scales is not None:
                # Keep the persistent decode cache compact. The transient
                # FP16 view is released when this indexer invocation returns.
                staged_for_gemm = torch.empty(
                    (req_width, k.shape[-1]),
                    dtype=k.dtype,
                    device=k.device,
                )
                _dequantize_staged_keys[(req_width,)](
                    staged,
                    scales,
                    staged_for_gemm,
                    req_width,
                    DIM=k.shape[-1],
                    GROUP=32,
                )
            # Run one GEMM for the complete scheduler chunk.  The top-k
            # reduction is sliced separately because torch.topk needs a
            # sizeable temporary workspace on T10.  This keeps the expensive
            # matrix multiply large while bounding the reduction workspace.
            chunk_rows = end - begin
            best_values = torch.full(
                (chunk_rows, topk), -float("inf"), dtype=torch.float32, device=q.device
            )
            best_indices = torch.full(
                (chunk_rows, topk), -1, dtype=output.dtype, device=q.device
            )
            gemm_rows = min(chunk_rows, 64)
            # Staged storage contains this request's rows only. The batch's
            # maximum sequence length may belong to a different request.
            staged_score_tile = req_width if req_width <= 32768 else 8192
            for base_col in range(0, req_width, staged_score_tile):
                tile_width = min(staged_score_tile, req_width - base_col)
                for query_start in range(0, chunk_rows, gemm_rows):
                    query_stop = min(query_start + gemm_rows, chunk_rows)
                    scores = _torch_prefill_scores(
                        q[begin + query_start : begin + query_stop],
                        staged_for_gemm,
                        weights[begin + query_start : begin + query_stop],
                        base_col,
                        tile_width,
                    )
                    query_ends = ends[begin + query_start : begin + query_stop]
                    columns = torch.arange(
                        base_col,
                        base_col + tile_width,
                        dtype=output.dtype,
                        device=q.device,
                    )
                    scores.masked_fill_(
                        columns[None, :] >= query_ends[:, None], -float("inf")
                    )
                    for row_start in range(0, query_stop - query_start, 128):
                        row_stop = min(row_start + 128, query_stop - query_start)
                        tile_values, tile_indices = scores[row_start:row_stop].topk(
                            min(topk, tile_width), dim=-1
                        )
                        tile_indices = tile_indices.to(output.dtype) + base_col
                        merged_values = torch.cat(
                            (best_values[query_start + row_start : query_start + row_stop], tile_values),
                            dim=-1,
                        )
                        merged_indices = torch.cat(
                            (best_indices[query_start + row_start : query_start + row_stop], tile_indices),
                            dim=-1,
                        )
                        best_values[query_start + row_start : query_start + row_stop], selected = merged_values.topk(
                            topk, dim=-1
                        )
                        best_indices[query_start + row_start : query_start + row_stop] = merged_indices.gather(
                            -1, selected
                        )
            output[begin:end].copy_(
                best_indices.masked_fill_(best_values == -float("inf"), -1)
            )
            continue
        for start in range(begin, end, batch_rows):
            stop = min(start + batch_rows, end)
            num_rows = stop - start
            best_values = torch.full(
                (num_rows, topk), -float("inf"), dtype=torch.float32, device=q.device
            )
            best_indices = torch.full(
                (num_rows, topk), -1, dtype=output.dtype, device=q.device
            )
            q_chunk = q[start:stop]
            weights_chunk = weights[start:stop]
            for base_col in range(0, width, score_tile):
                tile_width = min(score_tile, width - base_col)
                if staged is not None:
                    # Staged host-KV rows are contiguous FP16.  A single GEMM
                    # is substantially faster than the per-row Triton kernel
                    # for the long-prefill case.
                    scores = _torch_prefill_scores(
                        q_chunk, staged, weights_chunk, base_col, tile_width
                    )
                else:
                    scores = torch.empty(
                        (num_rows, tile_width), dtype=torch.float32, device=q.device
                    )
                if staged is None and req is not None and end - begin >= 8:
                    # The prefill kernel still writes a local tile. Its width
                    # and offset are fixed for each loop iteration.
                    _paged_prefill_scores[(triton.cdiv(num_rows, 8), triton.cdiv(tile_width, 64))](
                        q[start:stop], cache if staged is None else staged,
                        weights[start:stop], ends[start:stop], table[req], scores,
                        num_rows, width, base_col, tile_width,
                        q.stride(0), q.stride(1), cache.stride(0), weights.stride(0),
                        PAGE=page_size,
                        HEADS=q.shape[1], DIM=q.shape[2], BLOCK_Q=8, BLOCK_K=64,
                        STAGED=staged is not None, num_stages=1,
                    )
                else:
                    _paged_scores[(num_rows, triton.cdiv(tile_width, 32))](
                        q[start:stop], cache, weights[start:stop],
                        request_ids[start:stop], ends[start:stop], table, scores,
                        q.stride(0), q.stride(1), cache.stride(0), weights.stride(0),
                        table.stride(0), width, base_col, tile_width,
                        PAGE=page_size, HEADS=q.shape[1], DIM=q.shape[2], TILE=32,
                        num_stages=1,
                    )
                tile_values, tile_indices = scores.topk(min(topk, tile_width), dim=-1)
                tile_indices = tile_indices.to(output.dtype) + base_col
                merged_values = torch.cat((best_values, tile_values), dim=-1)
                merged_indices = torch.cat((best_indices, tile_indices), dim=-1)
                best_values, selected = merged_values.topk(topk, dim=-1)
                best_indices = merged_indices.gather(-1, selected)
            output[start:stop].copy_(best_indices.masked_fill_(best_values == -float("inf"), -1))
    return output


@eager_break_during_capture
def sm75_indexer_with_break(q, k, weights, output, metadata_prefix):
    """Resolve the bound cache and request metadata on each graph replay."""
    context = get_forward_context()
    metadata_map = context.attn_metadata
    if not isinstance(metadata_map, dict):
        return output
    # The break decorator creates from_blob aliases of tensor arguments.
    # Keep the original CUDA VMM view for host-backed KV, owned by the layer.
    cache = context.no_compile_layers[metadata_prefix].kv_cache
    return sm75_indexer(q, k, weights, cache, metadata_map[metadata_prefix], output)
