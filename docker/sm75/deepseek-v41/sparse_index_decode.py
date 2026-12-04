# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM75 paged FP8 indexer scoring with register-bounded MMA tiles."""

import torch
import triton
import triton.language as tl

from .sparse_mla_sm75 import _decode_e4m3


@triton.jit(do_not_specialize=["width", "table_stride"])
def _paged_index_scores(
    q, k, weights, ends, block_table, output,
    q_stride, q_head_stride, k_stride, w_stride, table_stride,
    width, PAGE_SIZE: tl.constexpr, NEXT_N: tl.constexpr, KEY_TILE: tl.constexpr,
    K_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    column = tl.program_id(1) * KEY_TILE + tl.arange(0, KEY_TILE)
    head = tl.arange(0, 32)
    end = tl.load(ends + row)
    valid = (column < end) & (column < width)
    page = tl.load(block_table + (row // NEXT_N) * table_stride + column // PAGE_SIZE,
                   valid, 0).to(tl.int64)
    offset = column % PAGE_SIZE
    key_ptr = k + page * k_stride + offset * 128
    scale_ptr = (k + page * k_stride + PAGE_SIZE * 128 + offset * 4).to(tl.pointer_type(tl.float32))
    local_channel = tl.arange(0, K_TILE)
    product = tl.full((32, KEY_TILE), 0.0, tl.float32)
    for begin in tl.range(0, 128, K_TILE, loop_unroll_factor=1):
        bits = tl.load(key_ptr[:, None] + begin + local_channel[None, :], valid[:, None], 0)
        key = _decode_e4m3(bits, 0).to(tl.float16)
        query = tl.load(q + row * q_stride + head[:, None] * q_head_stride
                        + begin + local_channel[None, :])
        product = tl.dot(query, tl.trans(key), product)
    weight = tl.load(weights + row * w_stride + head)
    result = tl.sum(tl.maximum(product, 0.) * weight[:, None], 0)
    result = result * tl.load(scale_ptr, valid, 0)
    tl.store(output + row * width + column, tl.where(valid, result, -float("inf")),
             column < width)


def paged_index(q, cache, weights, ends, block_table, width, next_n):
    tile = 32 if width <= 4096 else 64
    k_tile = 32
    q = q.to(torch.float16)
    output = torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device)
    _paged_index_scores[(q.shape[0], triton.cdiv(width, tile))](
        q, cache.view(torch.uint8), weights, ends, block_table, output,
        q.stride(0), q.stride(1), cache.stride(0), weights.stride(0), block_table.stride(0),
        width, cache.shape[1], next_n, tile, k_tile, num_warps=4, num_stages=1,
    )
    return output
