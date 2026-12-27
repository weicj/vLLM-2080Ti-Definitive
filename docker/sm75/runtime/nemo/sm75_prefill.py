# SPDX-License-Identifier: Apache-2.0
"""Prefill kernels for Mistral Large 5 on Turing."""

import functools
import itertools

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.models.inkling2.nvidia.ops.e4m3 import e4m3_to_fp32
from vllm.models.mistral.mistral_large5.nvidia.sm75_nvfp4 import load_nvfp4
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    NVFP4_MQA_ROW_BYTES,
)
from vllm.triton_utils import tl, triton


logger = init_logger(__name__)


@triton.jit
def _compact_indices(indices, source_stride, offsets, out, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    first = tl.load(offsets + row)
    length = tl.load(offsets + row + 1) - first
    col = tl.arange(0, BLOCK)
    value = tl.load(indices + row * source_stride + col, col < length, 0)
    tl.store(out + first + col, value, col < length)


@functools.cache
def _flashinfer_wrapper(device: torch.device):
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    logger.info_once("Using FlashInfer FA2 for SM75 Mistral sparse MQA prefill.")
    scratch = torch.empty(16 << 20, dtype=torch.uint8, device=device)
    return BatchPrefillWithPagedKVCacheWrapper(scratch, "NHD", backend="fa2")


@triton.jit
def _stage_fp8_pages(
    cache, row_stride, sorted_pages, destinations, first_occurrence, output,
    ROW_WIDTH: tl.constexpr,
):
    idx = tl.program_id(0)
    if not tl.load(first_occurrence + idx):
        return
    page = tl.load(sorted_pages + idx).to(tl.int64)
    dst = tl.load(destinations + idx).to(tl.int64)
    channels = tl.arange(0, ROW_WIDTH)
    row = cache + page * row_stride
    values = e4m3_to_fp32(tl.load(row + channels, page >= 0, 0))
    scales = (row + ROW_WIDTH).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + channels // 128, page >= 0, 0)
    tl.store(output + dst * ROW_WIDTH + channels, values * scale)


def _stage_selected_pages(kv, pages, max_unique_pages, row_width):
    sorted_pages, permutation = pages.sort()
    starts = torch.ones_like(pages, dtype=torch.bool)
    starts[1:] = sorted_pages[1:] != sorted_pages[:-1]
    destinations = starts.cumsum(0, dtype=torch.int32) - 1
    staged = torch.empty(
        (min(pages.numel(), max_unique_pages), 1, row_width),
        device=kv.device,
        dtype=torch.float16,
    )
    _stage_fp8_pages[(pages.numel(),)](
        kv, kv.stride(0), sorted_pages, destinations, starts, staged,
        ROW_WIDTH=row_width,
    )
    remapped_pages = torch.empty_like(pages)
    remapped_pages.scatter_(0, permutation, destinations)
    return staged, remapped_pages


@triton.jit(do_not_specialize=["length", "offset"])
def _gather_paged_context(
    cache, table, output, length, cache_stride, offset,
    PAGE: tl.constexpr, BLOCK_STRIDE: tl.constexpr, WIDTH: tl.constexpr,
    ROWS: tl.constexpr, FP8: tl.constexpr, NVFP4: tl.constexpr,
):
    local = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pos = local + offset
    channels = tl.arange(0, WIDTH)
    block = tl.load(table + pos // PAGE, local < length, 0).to(tl.int64)
    row = cache + (block * BLOCK_STRIDE + pos % PAGE) * cache_stride
    valid = local[:, None] < length
    if NVFP4:
        dim: tl.constexpr = WIDTH // 2
        half_row: tl.constexpr = dim // 2 + dim // 16
        values = load_nvfp4(
            row[:, None] + (channels[None, :] // dim) * half_row,
            channels[None, :] % dim, valid, dim,
        )
    else:
        values = tl.load(row[:, None] + channels[None, :], valid, 0)
        if FP8:
            scales = (row + WIDTH).to(tl.pointer_type(tl.float32))
            scale = tl.load(scales[:, None] + channels[None, :] // 128, valid, 0)
            values = e4m3_to_fp32(values) * scale
    tl.store(output + local[:, None] * WIDTH + channels[None, :], values, valid)


def _length_tensor(lengths, device):
    if isinstance(lengths, range):
        return torch.arange(
            lengths.start, lengths.stop, lengths.step,
            dtype=torch.int32, device=device,
        )
    return torch.tensor(list(lengths), dtype=torch.int32, device=device)


def _merge_lse_output(acc_out, acc_lse, rows, partial_out, partial_lse):
    """Merge normalized chunk attention outputs using natural-log LSE."""
    old_lse = acc_lse[rows]
    new_lse = torch.logaddexp(old_lse, partial_lse)
    old_scale = torch.exp(old_lse - new_lse)
    part_scale = torch.exp(partial_lse - new_lse)
    # Both inputs are finite for rows that selected at least one key. Guard the
    # all-masked case so the merge stays finite and deterministic.
    old_scale = torch.where(
        torch.isneginf(old_lse), torch.zeros_like(old_scale), old_scale
    )
    part_scale = torch.where(
        torch.isneginf(partial_lse),
        torch.zeros_like(part_scale),
        part_scale,
    )
    merged = (
        acc_out[rows] * old_scale.unsqueeze(-1)
        + partial_out.to(torch.float32) * part_scale.unsqueeze(-1)
    )
    acc_out[rows] = merged
    acc_lse[rows] = new_lse


def _staging_view(staging, rows, width, query):
    if (
        staging is None
        or staging.shape[0] < rows
        or staging.shape[-1] != width
        or staging.dtype != query.dtype
        or staging.device != query.device
    ):
        return torch.empty((rows, 1, width), dtype=query.dtype, device=query.device)
    return staging[:rows]


def _stage_context(
    query, kv, block_table, page_size, block_stride, staged,
    start, length,
):
    width = 2 * query.shape[-1]
    nvfp4 = kv.shape[-1] == NVFP4_MQA_ROW_BYTES
    _gather_paged_context[(triton.cdiv(length, 8),)](
        kv, block_table, staged, length, kv.stride(0), start, PAGE=page_size,
        BLOCK_STRIDE=block_stride, WIDTH=width, ROWS=8,
        FP8=kv.dtype == torch.uint8 and not nvfp4, NVFP4=nvfp4,
    )


def flashinfer_staged_prefill(
    query, kv, indices, lengths, block_table, page_size, block_stride, scale,
    output, *, staging_bytes=None, staging=None,
):
    # Gather once into bounded scratch and reuse the indexer's request-local
    # row numbers for every query. When the full context exceeds the staging
    # budget, run bounded context segments and merge partial outputs by LSE.
    width = 2 * query.shape[-1]
    context = lengths[-1] if isinstance(lengths, range) else max(lengths)
    row_bytes = width * query.element_size()
    chunk_rows = (
        context
        if staging_bytes is None
        else max(1, staging_bytes // row_bytes)
    )
    if chunk_rows >= context:
        staged = _staging_view(staging, context, width, query)
        _stage_context(
            query, kv, block_table, page_size, block_stride, staged, 0, context
        )
        _run_flashinfer_sparse_prefill(
            query, staged, indices, lengths, scale, output
        )
        return

    rows, heads, dim = query.shape
    topk = indices.shape[-1]
    positions = indices
    if positions.dtype != torch.int32:
        positions = positions.to(torch.int32)
    if not positions.is_contiguous():
        positions = positions.contiguous()
    lengths_t = _length_tensor(lengths, query.device)
    if lengths_t.shape[0] != rows:
        raise ValueError("lengths must have one entry per query row")
    columns = torch.arange(topk, dtype=torch.int32, device=query.device)
    valid = (
        (positions >= 0)
        & (positions < lengths_t[:, None])
        & (columns[None, :] < lengths_t.clamp(max=topk)[:, None])
    )
    positions_flat = positions.reshape(-1)
    n_chunks = (context + chunk_rows - 1) // chunk_rows
    counts = torch.zeros(
        (rows, n_chunks), dtype=torch.int32, device=query.device
    )
    for chunk_index in range(n_chunks):
        start = chunk_index * chunk_rows
        end = min(start + chunk_rows, context)
        mask = valid & (positions >= start) & (positions < end)
        counts[:, chunk_index] = mask.sum(dim=1)
    counts_cpu = counts.tolist()

    acc_out = torch.zeros(
        (rows, heads, dim), dtype=torch.float32, device=query.device
    )
    acc_lse = torch.full(
        (rows, heads), -float("inf"), dtype=torch.float32,
        device=query.device,
    )
    stage_rows = min(context, chunk_rows)
    staged = _staging_view(staging, stage_rows, width, query)
    wrapper = _flashinfer_wrapper(query.device)
    for chunk_index in range(n_chunks):
        active_rows = [
            row for row in range(rows)
            if counts_cpu[row][chunk_index] > 0
        ]
        if not active_rows:
            continue
        start = chunk_index * chunk_rows
        end = min(start + chunk_rows, context)
        chunk_length = end - start
        mask = valid & (positions >= start) & (positions < end)
        flat_indices = torch.nonzero(
            mask.reshape(-1), as_tuple=False
        ).squeeze(1)
        pages = (positions_flat[flat_indices] - start).to(torch.int32)
        request_counts = [
            counts_cpu[row][chunk_index] for row in active_rows
        ]
        offsets = list(
            itertools.accumulate(request_counts, initial=0)
        )
        if offsets[-1] != pages.numel():
            raise RuntimeError("segmented prefill page count mismatch")
        indptr = torch.tensor(offsets, dtype=torch.int32)
        active_index = torch.tensor(
            active_rows, dtype=torch.long, device=query.device
        )
        _stage_context(
            query, kv, block_table, page_size, block_stride,
            staged[:chunk_length], start, chunk_length,
        )
        active_query = query.index_select(0, active_index)
        partial_out = torch.empty(
            (len(active_rows), heads, dim),
            dtype=query.dtype, device=query.device,
        )
        wrapper.plan(
            torch.arange(len(active_rows) + 1, dtype=torch.int32),
            indptr,
            pages,
            torch.ones(len(active_rows), dtype=torch.int32),
            heads,
            1,
            dim,
            1,
            causal=False,
            sm_scale=scale,
            q_data_type=query.dtype,
        )
        _, partial_lse = wrapper.run(
            active_query,
            (staged[:chunk_length, None, :, :dim],
             staged[:chunk_length, None, :, dim:]),
            out=partial_out,
            return_lse=True,
            lse_base="ln",
        )
        _merge_lse_output(
            acc_out, acc_lse, active_index, partial_out, partial_lse
        )
    output.copy_(acc_out)


def flashinfer_prefill_requests(
    query, kv, indices, request_lengths, block_table, page_size, block_stride,
    scale, output, staging_bytes,
):
    """Run staged prefill for a batch of requests sharing one staging scratch."""
    width = 2 * query.shape[-1]
    row_bytes = width * query.element_size()
    chunk_rows = max(1, staging_bytes // row_bytes)
    max_context = max(
        lengths[-1] if isinstance(lengths, range) else max(lengths)
        for lengths in request_lengths
    )
    staging = torch.empty(
        (min(max_context, chunk_rows), 1, width),
        dtype=query.dtype,
        device=query.device,
    )
    start = 0
    for request_index, lengths in enumerate(request_lengths):
        stop = start + len(lengths)
        flashinfer_staged_prefill(
            query[start:stop],
            kv,
            indices[start:stop],
            lengths,
            block_table[request_index],
            page_size,
            block_stride,
            scale,
            output[start:stop],
            staging_bytes=staging_bytes,
            staging=staging,
        )
        start = stop


def flashinfer_sparse_prefill(query, kv, indices, request_lengths, scale, output):
    if kv.dtype == torch.uint8:
        # Stage up to 8 MiB of FP16 K/V. For one request, the number of
        # unique rows is bounded by the visible context even when many
        # queries select the same pages.
        topk = indices.shape[-1]
        max_staged_rows = (8 << 20) // (2 * 2 * query.shape[-1])
        begin = 0
        for lengths in request_lengths:
            rows_per_batch = 64
            if lengths[-1] >= max_staged_rows:
                rows_per_batch = max(1, min(64, max_staged_rows // topk))
            for start in range(0, len(lengths), rows_per_batch):
                batch_lengths = lengths[start : start + rows_per_batch]
                batch = slice(begin + start, begin + start + len(batch_lengths))
                _run_flashinfer_sparse_prefill(
                    query[batch], kv, indices[batch], batch_lengths, scale,
                    output[batch], max_unique_pages=batch_lengths[-1] + 1,
                )
            begin += len(lengths)
    else:
        lengths = tuple(itertools.chain.from_iterable(request_lengths))
        _run_flashinfer_sparse_prefill(query, kv, indices, lengths, scale, output)


def _run_flashinfer_sparse_prefill(
    query, kv, indices, lengths, scale, output, *, max_unique_pages=None,
):
    # Each query has its own token-level top-k. Represent each query as a
    # request with one token per virtual page so FlashInfer reads only its keys.
    rows, heads, dim = query.shape
    topk = indices.shape[-1]
    offsets = list(
        itertools.accumulate((min(length, topk) for length in lengths), initial=0)
    )
    indptr = torch.tensor(offsets, dtype=torch.int32)
    if offsets[-1] == rows * topk:
        pages = indices.contiguous().view(-1)
    else:
        ptr_gpu = indptr.to(query.device, non_blocking=True)
        pages = torch.empty(offsets[-1], dtype=torch.int32, device=query.device)
        _compact_indices[(rows,)](indices, indices.stride(0), ptr_gpu, pages, BLOCK=triton.next_power_of_2(topk))
    if max_unique_pages is not None:
        kv, pages = _stage_selected_pages(kv, pages, max_unique_pages, 2 * dim)
    wrapper = _flashinfer_wrapper(query.device)
    wrapper.plan(
        torch.arange(rows + 1, dtype=torch.int32),
        indptr,
        pages,
        torch.ones(rows, dtype=torch.int32),
        heads,
        1,
        dim,
        1,
        causal=False,
        sm_scale=scale,
        q_data_type=query.dtype,
    )
    wrapper.run(query, (kv[:, None, :, :dim], kv[:, None, :, dim:]), out=output)


def flashqla_gdp_prefill(q, k, v, g, beta, initial_state, cu_seqlens):
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_sm75_flashqla import chunk_gated_delta_rule_fwd_legacy_varlen

    # The recurrent extension requires equal K/V widths. The extra V
    # channels are independent, so adding zero channels preserves the state.
    logger.info_once("Using FlashQLA for short SM75 Mistral GDP prefill.")
    pad = q.shape[-1] - v.shape[-1]
    output, final_state = chunk_gated_delta_rule_fwd_legacy_varlen(
        l2norm_fwd(q),
        l2norm_fwd(k),
        F.pad(v, (0, pad)),
        g.float().contiguous(),
        beta.float().contiguous(),
        cu_seqlens.int(),
        initial_state=F.pad(initial_state.float(), (0, 0, 0, pad)),
    )
    return output[..., :v.shape[-1]], final_state[..., :v.shape[-1], :]
