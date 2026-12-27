# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tiled dense prefill Indexer for SM75."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["width"])
def _index_scores_fp16(
    q,
    k,
    scales,
    weights,
    starts,
    ends,
    output,
    rows,
    width,
    q_stride,
    q_head_stride,
    k_stride,
    w_stride,
    GROUP: tl.constexpr,
    TILE: tl.constexpr,
    K_TILE: tl.constexpr,
):
    first = tl.program_id(0) * GROUP
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    last = tl.minimum(first + GROUP - 1, rows - 1)
    first_start = tl.load(starts + first)
    last_start = tl.load(starts + last)
    row_offsets = tl.arange(0, GROUP)
    end = tl.load(ends + first + row_offsets, first + row_offsets < rows, 0)
    start = tl.load(starts + first + row_offsets, first + row_offsets < rows, 0)
    result = tl.full((GROUP, TILE), -float("inf"), tl.float32)
    if tl.program_id(1) * TILE < tl.max(end - start, 0):
        if first_start == last_start:
            common = _scores_for_request(
                q,
                k,
                scales,
                weights,
                first,
                rows,
                first_start,
                col,
                end,
                width,
                q_stride,
                q_head_stride,
                k_stride,
                w_stride,
                GROUP,
                TILE,
                K_TILE,
            )
            result = common
        else:
            # Run one query per key interval for CTAs crossing request boundaries.
            for i in tl.static_range(GROUP):
                if first + i < rows:
                    one_end = tl.load(ends + first + i)
                    one_start = tl.load(starts + first + i)
                    one_result = _scores_for_request(
                        q,
                        k,
                        scales,
                        weights,
                        first + i,
                        rows,
                        one_start,
                        col,
                        tl.full((1,), 0, tl.int32) + one_end,
                        width,
                        q_stride,
                        q_head_stride,
                        k_stride,
                        w_stride,
                        1,
                        TILE,
                        K_TILE,
                    )
                    one_result = tl.reshape(one_result, (TILE,))
                    result = tl.where(
                        row_offsets[:, None] == i, one_result[None, :], result
                    )
    tl.store(
        output + (first + row_offsets[:, None]) * width + col[None, :],
        result,
        (first + row_offsets[:, None] < rows) & (col[None, :] < width),
    )


@triton.jit
def _scores_for_request(
    q,
    k,
    scales,
    weights,
    first,
    rows,
    start,
    col,
    ends,
    width,
    q_stride,
    q_head_stride,
    k_stride,
    w_stride,
    GROUP: tl.constexpr,
    TILE: tl.constexpr,
    K_TILE: tl.constexpr,
):
    head_rows = tl.arange(0, GROUP * 32)
    head = head_rows % 32
    row = first + head_rows // 32
    col = col + start
    key_valid = (col < width + start) & (col < tl.max(ends, 0))
    channels = tl.arange(0, K_TILE)
    accumulator = tl.full((GROUP * 32, TILE), 0, tl.float32)
    for begin in tl.range(0, 128, K_TILE, loop_unroll_factor=1):
        query = tl.load(
            q
            + row[:, None] * q_stride
            + head[:, None] * q_head_stride
            + begin
            + channels[None, :],
            row[:, None] < rows,
            0,
        )
        key = tl.load(
            k + col[:, None] * k_stride + begin + channels[None, :],
            key_valid[:, None],
            0,
        )
        accumulator = tl.dot(query, tl.trans(key), accumulator)
    weight = tl.load(weights + row * w_stride + head, row < rows, 0)
    score = tl.sum(
        tl.reshape(tl.maximum(accumulator, 0.0) * weight[:, None], (GROUP, 32, TILE)),
        axis=1,
    )
    scale = tl.load(scales + col, key_valid, 0)
    return tl.where(col[None, :] < ends[:, None], score * scale[None, :], -float("inf"))


def index_prefill(q, k, weights, starts, ends, scales, width):
    """Score dense prefill rows using FP16 Tensor Cores over packed FP8 keys."""
    group, tile, k_tile = 4, 32, 16
    rows = q.shape[0]
    q = q.to(torch.float16)
    k = k.to(torch.float16)
    out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    _index_scores_fp16[(triton.cdiv(rows, group), triton.cdiv(width, tile))](
        q,
        k,
        scales,
        weights,
        starts,
        ends,
        out,
        rows,
        width,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        weights.stride(0),
        group,
        tile,
        k_tile,
        num_warps=4,
        num_stages=1,
    )
    return out
