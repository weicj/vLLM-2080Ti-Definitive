# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interleaved RoPE for short SM75 decode batches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotated_rows(row, col, width: tl.constexpr, rope_half: tl.constexpr,
                  factors, dim_stride):
    is_rotary = (col >= width - 2 * rope_half) & (col < width)
    pair = (col - (width - 2 * rope_half)) // 2
    x = tl.load(row + col, col < width, 0).to(tl.float32)
    other = tl.load(row + (col ^ 1), is_rotary, 0).to(tl.float32)
    c = tl.load(factors + pair, is_rotary, 0).to(tl.float32)
    s = tl.load(factors + rope_half + pair, is_rotary, 0).to(tl.float32)
    s = s * dim_stride
    updated = tl.where(col % 2 == 0, x * c - other * s, x * c + other * s)
    return tl.where(is_rotary, updated, x)


@triton.jit
def _apply_position_rope(
    values, positions, factors, out, token_stride, head_stride, factor_stride,
    WIDTH: tl.constexpr, HEADS: tl.constexpr, ROPE_HALF: tl.constexpr,
    BLOCK: tl.constexpr, DIRECTION: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    position = tl.load(positions + token)
    row = values + token * token_stride + head * head_stride
    rotated = _rotated_rows(
        row, col, WIDTH, ROPE_HALF, factors + position * factor_stride, DIRECTION
    )
    tl.store(out + (token * HEADS + head) * WIDTH + col, rotated, col < WIDTH)


def apply_position_rope(values, positions, factors, *, inverse=False):
    tokens, heads, width = values.shape
    out = torch.empty_like(values, memory_format=torch.contiguous_format)
    _apply_position_rope[(tokens, heads)](
        values, positions, factors, out, values.stride(0), values.stride(1),
        factors.stride(0), width, heads, factors.shape[-1] // 2,
        triton.next_power_of_2(width), -1 if inverse else 1, num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _apply_rope(
    values,
    cos,
    sin,
    out,
    value_token_stride,
    value_head_stride,
    cos_stride,
    sin_stride,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    rope_start = WIDTH - 2 * ROPE_HALF
    rotated = (col >= rope_start) & (col < WIDTH)
    pair = (col - rope_start) // 2
    even_col = col % 2 == 0
    base = values + token * value_token_stride + head * value_head_stride
    value = tl.load(base + col, col < WIDTH, 0).to(tl.float32)
    rotate_other = tl.load(base + (col ^ 1), rotated, 0).to(tl.float32)
    c = tl.load(cos + token * cos_stride + pair, rotated, 0)
    s = tl.load(sin + token * sin_stride + pair, rotated, 0)
    update = tl.where(
        even_col, value * c - rotate_other * s, value * c + rotate_other * s
    )
    tl.store(
        out + (token * HEADS + head) * WIDTH + col,
        tl.where(rotated, update, value),
        col < WIDTH,
    )


def apply_rope(values, cos, sin):
    tokens, width = values.shape[0], values.shape[-1]
    heads = values.shape[1] if values.ndim == 3 else 1
    assert values.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
    out = torch.empty(values.shape, dtype=values.dtype, device=values.device)
    if not tokens:
        return out
    _apply_rope[(tokens, heads)](
        values,
        cos,
        sin,
        out,
        values.stride(0),
        values.stride(1) if values.ndim == 3 else 0,
        cos.stride(0),
        sin.stride(0),
        width,
        heads,
        cos.shape[-1],
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
