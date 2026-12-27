# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunk-bounded QK and PV passes for SM75 sparse MLA prefill."""

import torch
import triton
import triton.language as tl

from .sparse_mla_sm75 import _load_packed_kv


@triton.jit
def _mark_pages(indices, bitmap, indices_stride, rows, col_begin, width,
                PAGE_SIZE: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    base = indices + row * indices_stride + col_begin
    slot = tl.load(base + col, col < width, -1)
    previous = tl.load(base + col - 1, (col > 0) & (col < width), -1)
    page = slot // PAGE_SIZE
    changed = (slot >= 0) & (page != previous // PAGE_SIZE)
    tl.atomic_or(bitmap + page, 1, changed, sem="relaxed")


@triton.jit
def _list_pages(bitmap, prefix, page_list, pages, CAP: tl.constexpr):
    page = tl.program_id(0) * 256 + tl.arange(0, 256)
    selected = tl.load(bitmap + page, page < pages, 0) != 0
    index = tl.load(prefix + page, selected, 0) - 1
    tl.store(page_list + index, page, selected & (index < CAP))


@triton.jit
def _expand_pages(cache, page_list, scratch, stride, PAGE: tl.constexpr,
                  NVFP4: tl.constexpr):
    i = tl.program_id(0)
    page = tl.load(page_list + i)
    if page >= 0:
        row = tl.program_id(1) * 4 + tl.arange(0, 4)
        channels = tl.arange(0, 512)
        slots = page * PAGE + tl.where(row < PAGE, row, -1)
        values = _load_packed_kv(cache, slots, channels, PAGE, stride, NVFP4)
        tl.store(scratch + (i * PAGE + row[:, None]) * 512 + channels[None, :],
                 values, row[:, None] < PAGE)


@triton.jit
def _load_prefill_kv(cache, slots, channels, stride, expanded, prefix,
                     PAGE: tl.constexpr, NVFP4: tl.constexpr, CAP: tl.constexpr):
    valid = slots >= 0
    mapped = tl.load(prefix + slots // PAGE, valid, 0) - 1
    cached = valid & (mapped >= 0) & (mapped < CAP)
    original = valid & ~cached
    values = tl.load(
        expanded + (mapped[:, None] * PAGE + slots[:, None] % PAGE) * 512 + channels[None, :],
        cached[:, None], 0,
    )
    if tl.sum(original.to(tl.int32), axis=0) != 0:
        extra = _load_packed_kv(cache, tl.where(original, slots, -1), channels,
                                PAGE, stride, NVFP4)
        values = tl.where(original[:, None], extra, values)
    return values


def _expand_cache(cache, indices, col_begin, width, page_size, limit, nvfp4):
    device = cache.device
    bitmap = torch.zeros(cache.shape[0], dtype=torch.int32, device=device)
    if width:
        _mark_pages[(indices.shape[0], triton.cdiv(width, 32))](
            indices, bitmap, indices.stride(0), indices.shape[0], col_begin, width,
            page_size, 32, num_warps=1,
        )
    prefix = bitmap.cumsum(dim=0, dtype=torch.int32)
    page_list = torch.full((limit,), -1, dtype=torch.int32, device=device)
    _list_pages[(triton.cdiv(cache.shape[0], 256),)](
        bitmap, prefix, page_list, cache.shape[0], limit,
    )
    scratch = torch.empty((limit * page_size, 512), dtype=torch.float16, device=device)
    _expand_pages[(limit, triton.cdiv(page_size, 4))](
        cache, page_list, scratch, cache.stride(0), page_size, nvfp4, num_warps=4,
    )
    return scratch, prefix


@triton.jit
def scores(
    q,
    swa,
    compressed,
    indices,
    lengths,
    result,
    swa_expanded,
    swa_prefix,
    comp_expanded,
    comp_prefix,
    q_strides0,
    q_strides1,
    q_strides2,
    indices_stride,
    swa_stride,
    compressed_stride,
    scale,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    SWA_WIDTH: tl.constexpr,
    SWA_BLOCK: tl.constexpr,
    COMP_BLOCK: tl.constexpr,
    NVFP4: tl.constexpr,
    TILE: tl.constexpr,
    TILE_D: tl.constexpr,
    SWA_CAP: tl.constexpr,
    COMP_CAP: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    col = start + tl.arange(0, TILE)
    h = tl.arange(0, 16)
    d_local = tl.arange(0, TILE_D)
    limit = tl.minimum(tl.load(lengths + row), WIDTH)
    slots = tl.load(indices + row * indices_stride + col, col < limit, -1)
    acc = tl.full((16, TILE), 0, tl.float32)
    if start < limit:
        for begin in range(0, 512, TILE_D):
            d = begin + d_local
            query = tl.load(
                q
                + row * q_strides0
                + h[:, None] * q_strides1
                + d[None, :] * q_strides2,
                h[:, None] < HEADS,
                0,
            )
            if start < SWA_WIDTH:
                kv = _load_prefill_kv(swa, slots, d, swa_stride, swa_expanded, swa_prefix,
                                      SWA_BLOCK, False, SWA_CAP)
            else:
                kv = _load_prefill_kv(
                    compressed, slots, d, compressed_stride, comp_expanded, comp_prefix,
                    COMP_BLOCK, NVFP4, COMP_CAP
                )
            acc = tl.dot(query, tl.trans(kv), acc)
    tl.store(
        result + (row * HEADS + h[:, None]) * WIDTH + col[None, :],
        tl.where(slots[None, :] >= 0, acc * scale, -float("inf")),
        (h[:, None] < HEADS) & (col[None, :] < WIDTH),
    )


@triton.jit
def probabilities(
    scores, sink, result, HEADS: tl.constexpr, WIDTH: tl.constexpr, PAD: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, PAD)
    score = tl.load(scores + row * WIDTH + col, col < WIDTH, -float("inf"))
    attention_sink = tl.load(sink + row % HEADS)
    maximum = tl.maximum(tl.max(score, axis=0), attention_sink)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    prob = tl.exp(score - maximum)
    total = tl.sum(prob, axis=0) + tl.exp(attention_sink - maximum)
    tl.store(
        result + row * WIDTH + col, prob / tl.where(total > 0, total, 1.0), col < WIDTH
    )


@triton.jit
def values(
    probs,
    swa,
    compressed,
    indices,
    lengths,
    out,
    swa_expanded,
    swa_prefix,
    comp_expanded,
    comp_prefix,
    out_strides0,
    out_strides1,
    out_strides2,
    indices_stride,
    swa_stride,
    compressed_stride,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    SWA_WIDTH: tl.constexpr,
    SWA_BLOCK: tl.constexpr,
    COMP_BLOCK: tl.constexpr,
    NVFP4: tl.constexpr,
    TILE: tl.constexpr,
    TILE_D: tl.constexpr,
    SWA_CAP: tl.constexpr,
    COMP_CAP: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.program_id(1) * TILE_D + tl.arange(0, TILE_D)
    h = tl.arange(0, 16)
    limit = tl.minimum(tl.load(lengths + row), WIDTH)
    acc = tl.full((16, TILE_D), 0, tl.float32)
    for start in range(0, limit, TILE):
        col = start + tl.arange(0, TILE)
        slots = tl.load(indices + row * indices_stride + col, col < limit, -1)
        prob = tl.load(
            probs + (row * HEADS + h[:, None]) * WIDTH + col[None, :],
            (h[:, None] < HEADS) & (col[None, :] < limit),
            0,
        )
        if start < SWA_WIDTH:
            kv = _load_prefill_kv(swa, slots, d, swa_stride, swa_expanded, swa_prefix,
                                      SWA_BLOCK, False, SWA_CAP)
        else:
            kv = _load_prefill_kv(
                compressed, slots, d, compressed_stride, comp_expanded, comp_prefix,
                    COMP_BLOCK, NVFP4, COMP_CAP
            )
        acc = tl.dot(prob, kv, acc)
    tl.store(
        out
        + row * out_strides0
        + h[:, None] * out_strides1
        + d[None, :] * out_strides2,
        acc,
        h[:, None] < HEADS,
    )


def split_mla(
    q,
    swa,
    comp,
    indices,
    lengths,
    sink,
    out,
    *,
    swa_width,
    swa_block_size,
    compressed_block_size,
    scale,
):
    rows, heads, dims = q.shape
    width = indices.shape[1]
    tile = 32
    qk_tile_d = 32
    pv_tile_d = 64
    assert heads <= 16 and dims == 512 and swa_width % tile == 0
    logits = torch.empty((rows * heads, width), dtype=torch.float32, device=q.device)
    probs = torch.empty_like(logits, dtype=torch.float16)
    swa_cap = triton.cdiv(rows + 256, swa_block_size) + 2
    comp_cap = triton.cdiv(8192, compressed_block_size)
    swa_expanded, swa_prefix = _expand_cache(swa, indices, 0, swa_width,
                                             swa_block_size, swa_cap, False)
    if width > swa_width:
        comp_expanded, comp_prefix = _expand_cache(comp, indices, swa_width,
            width - swa_width, compressed_block_size, comp_cap, comp.shape[-1] == 288)
    else:
        comp_expanded, comp_prefix = swa_expanded, swa_prefix
    cfg = (
        heads,
        width,
        swa_width,
        swa_block_size,
        compressed_block_size,
        comp.shape[-1] == 288,
        tile,
    )
    scores[(rows, triton.cdiv(width, tile))](
        q,
        swa,
        comp,
        indices,
        lengths,
        logits,
        swa_expanded, swa_prefix, comp_expanded, comp_prefix,
        *q.stride(),
        indices.stride(0),
        swa.stride(0),
        comp.stride(0),
        scale,
        *cfg,
        qk_tile_d, swa_cap, comp_cap,
        num_warps=2,
        num_stages=1,
    )
    probabilities[(rows * heads,)](
        logits, sink, probs, heads, width, triton.next_power_of_2(width), num_warps=4
    )
    values[(rows, triton.cdiv(dims, pv_tile_d))](
        probs,
        swa,
        comp,
        indices,
        lengths,
        out,
        swa_expanded, swa_prefix, comp_expanded, comp_prefix,
        *out.stride(),
        indices.stride(0),
        swa.stride(0),
        comp.stride(0),
        *cfg,
        pv_tile_d, swa_cap, comp_cap,
        num_warps=4,
        num_stages=1,
    )
