# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA over the DeepSeek V4.1 MXFP8 and NVFP4 KV layouts on Turing."""

import torch
import triton
import triton.language as tl

from .sm75_rope import _rotated_rows


@triton.jit
def _encode_e4m3(values):
    magnitude = tl.minimum(tl.abs(values), 448.0)
    exponent = tl.floor(tl.log2(tl.maximum(magnitude, 0.015625)))
    mantissa = tl.extra.cuda.libdevice.rint(magnitude * tl.exp2(3.0 - exponent))
    encoding = (exponent + 6).to(tl.int32) * 8 + mantissa.to(tl.int32)
    return encoding.to(tl.uint8) | tl.where(values < 0, 128, 0).to(tl.uint8)


@triton.jit
def _decode_e4m3(bits, scale_exponent):
    exponent = ((bits >> 3) & 15).to(tl.int32)
    mantissa = (bits & 7).to(tl.float32) * 0.125
    fraction = tl.where(exponent == 0, mantissa, 1.0 + mantissa)
    value = fraction * tl.exp2(
        (tl.maximum(exponent, 1) + scale_exponent - 7).to(tl.float32)
    )
    return tl.where((bits & 128) != 0, -value, value)


@triton.jit
def _round_mxfp8_rows(src, dst, WIDTH: tl.constexpr, GROUPS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    values = tl.reshape(tl.load(src + row * WIDTH + cols).to(tl.float32), (GROUPS, 32))
    # The reference uses MXFP8's UE8M0 power-of-two scales. The scale is
    # rounded upward so the normalized value stays in the E4M3 range.
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-4)
    exponents = tl.ceil(tl.log2(amax * (1.0 / 448.0)))
    codes = _encode_e4m3(values * tl.exp2(-exponents[:, None]))
    rounded = _decode_e4m3(codes, exponents.to(tl.int32)[:, None])
    tl.store(dst + row * WIDTH + cols, tl.reshape(rounded, (WIDTH,)))


def round_mxfp8_rows(values: torch.Tensor) -> torch.Tensor:
    """Round group-of-32 activations to MXFP8 and return them in FP16."""
    width = values.shape[-1]
    assert values.dtype == torch.float16 and values.is_contiguous()
    assert width >= 32 and width == triton.next_power_of_2(width)
    output = torch.empty_like(values)
    if values.numel():
        _round_mxfp8_rows[(values.numel() // width,)](
            values, output, width, width // 32, num_warps=4,
        )
    return output


@triton.jit
def _encode_e2m1(values):
    # Round halfway cases to the encoding with an even mantissa bit.
    magnitude = tl.abs(values)
    code = (magnitude > 0.25).to(tl.uint8)
    code += (magnitude >= 0.75).to(tl.uint8)
    code += (magnitude > 1.25).to(tl.uint8)
    code += (magnitude >= 1.75).to(tl.uint8)
    code += (magnitude > 2.5).to(tl.uint8)
    code += (magnitude >= 3.5).to(tl.uint8)
    code += (magnitude > 5.0).to(tl.uint8)
    return code | tl.where(values < 0, 8, 0).to(tl.uint8)


@triton.jit
def _store_packed_kv(
    kv, slots, cache, kv_stride, cache_stride,
    BLOCK_SIZE: tl.constexpr, NVFP4: tl.constexpr,
    positions=None, factors=None, factor_stride=0,
    ROPE_HALF: tl.constexpr = 0, RATIO: tl.constexpr = 1,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    if slot < 0:
        return
    page = cache + (slot // BLOCK_SIZE).to(tl.int64) * cache_stride
    row = slot % BLOCK_SIZE
    dim = tl.arange(0, 512)
    if ROPE_HALF:
        position = tl.load(positions + token)
        if (position + 1) % RATIO != 0:
            return
        factor_row = factors + (position // RATIO * RATIO) * factor_stride
        values = _rotated_rows(kv + token * kv_stride, dim, 512, ROPE_HALF, factor_row, 1)
    else:
        values = tl.load(kv + token * kv_stride + dim).to(tl.float32)
    if NVFP4:
        groups = tl.reshape(values, (32, 16))
        max_abs = tl.max(tl.abs(groups), axis=1)
        scale = _encode_e4m3(tl.clamp(max_abs * (1.0 / 6.0), 2.0**-9, 448.0))
        scaled = tl.math.div_rn(groups, _decode_e4m3(scale, 0)[:, None])
        codes = _encode_e2m1(tl.reshape(scaled, (512,)))
        lo, hi = tl.split(tl.reshape(codes, (256, 2)))
        payload = page + row * 288
        tl.store(payload + tl.arange(0, 256), lo | (hi << 4))
        tl.store(payload + 256 + tl.arange(0, 32), scale)
    else:
        groups = tl.reshape(values, (16, 32))
        max_abs = tl.maximum(tl.max(tl.abs(groups), axis=1), 1e-4)
        exponent = tl.ceil(tl.log2(max_abs * (1.0 / 448.0)))
        packed = _encode_e4m3(groups * tl.exp2(-exponent[:, None]))
        payload = page + row * 528
        tl.store(payload + dim, tl.reshape(packed, (512,)))
        tl.store(payload + 512 + tl.arange(0, 16), (exponent + 127).to(tl.uint8))


def store_packed_kv(
    kv: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    block_size: int,
    *,
    nvfp4: bool = False,
) -> None:
    assert kv.shape[-1] == 512 and kv.stride(-1) == 1
    assert cache.dtype == torch.uint8 and slots.stride(0) == 1
    assert cache.shape[-1] == (288 if nvfp4 else 528)
    if slots.numel():
        _store_packed_kv[(slots.numel(),)](
            kv, slots, cache, kv.stride(0), cache.stride(0), block_size, nvfp4,
            num_warps=4,
        )


def rotate_and_store_packed_kv(kv, positions, factors, cache, slots, block_size,
                               *, compress_ratio=1):
    _store_packed_kv[(slots.numel(),)](
        kv, slots, cache, kv.stride(0), cache.stride(0), block_size,
        cache.shape[-1] == 288, positions, factors, factors.stride(0),
        factors.shape[-1] // 2, compress_ratio,
        num_warps=4, enable_fp_fusion=False,
    )


@triton.jit
def store_index_k(keys, slots, cache, key_stride, cache_stride, BLOCK_SIZE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    if slot < 0:
        return
    col = tl.arange(0, 128)
    values = tl.load(keys + token * key_stride + col).to(tl.float32)
    max_abs = tl.maximum(tl.max(tl.abs(values), axis=0), 1e-4)
    exponent = tl.ceil(tl.log2(max_abs / 448.0))
    packed = _encode_e4m3(values * tl.exp2(-exponent))
    page = cache + (slot // BLOCK_SIZE).to(tl.int64) * cache_stride
    row = slot % BLOCK_SIZE
    tl.store(page + row * 128 + col, packed)
    scale = (page + BLOCK_SIZE * 128 + row * 4).to(tl.pointer_type(tl.float32))
    tl.store(scale, tl.exp2(exponent))


@triton.jit
def _load_packed_kv(
    cache, slots, d, block_size: tl.constexpr, block_stride, nvfp4: tl.constexpr,
):
    valid = slots[:, None] >= 0
    page = cache + (slots // block_size).to(tl.int64) * block_stride
    row = slots % block_size
    if nvfp4:
        data = page[:, None] + row[:, None] * 288
        packed = tl.load(data + d[None, :] // 2, valid, 0)
        bits = (packed >> (4 * (d[None, :] % 2))) & 15
        magnitude = (bits & 7).to(tl.int32)
        value = tl.where(
            magnitude < 4,
            magnitude * 0.5,
            (2 + (magnitude & 1)) * tl.where(magnitude >= 6, 2.0, 1.0),
        )
        value = tl.where((bits & 8) != 0, -value, value)
        scale = tl.load(data + 256 + d[None, :] // 16, valid, 0)
        return (value * _decode_e4m3(scale, 0)).to(tl.float16)
    data = page[:, None] + row[:, None] * 528
    fp8 = tl.load(data + d[None, :], valid, 0)
    scale = tl.load(data + 512 + d[None, :] // 32, valid, 127)
    return _decode_e4m3(fp8, scale.to(tl.int32) - 127).to(tl.float16)


@triton.jit
def _sparse_mla(
    q, swa, compressed, indices, lengths, sink, out, partial,
    q_token_stride, q_head_stride, q_dim_stride,
    out_token_stride, out_head_stride, out_dim_stride,
    indices_stride, swa_stride, compressed_stride, scale,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, SWA_WIDTH: tl.constexpr,
    SWA_BLOCK: tl.constexpr, COMPRESSED_BLOCK: tl.constexpr,
    SPLITS: tl.constexpr, TILE: tl.constexpr, COMPRESSED_NVFP4: tl.constexpr,
):
    token = tl.program_id(0)
    group = tl.program_id(1)
    split = tl.program_id(2)
    h = group * 16 + tl.arange(0, 16)
    d = tl.arange(0, 512)
    q_values = tl.load(
        q + token * q_token_stride + h[:, None] * q_head_stride + d[None, :] * q_dim_stride,
        h[:, None] < HEADS,
        0,
    )
    # An attention sink contributes mass to the denominator and no value.
    if SPLITS == 1:
        maximum = tl.load(sink + h, h < HEADS, 0).to(tl.float32)
        total = (maximum != -float("inf")).to(tl.float32)
    else:
        maximum = tl.full((16,), -float("inf"), tl.float32)
        total = tl.full((16,), 0, tl.float32)
    accum = tl.full((16, 512), 0, tl.float32)
    end = tl.minimum(tl.load(lengths + token), WIDTH)
    if SPLITS == 1:
        chunk_begin = 0
        chunk_end = end
    else:
        chunk_begin = split * TILE
        chunk_end = tl.minimum(chunk_begin + TILE, end)
    for start in range(chunk_begin, chunk_end, TILE):
        k = start + tl.arange(0, TILE)
        slots = tl.load(indices + token * indices_stride + k, k < end, -1)
        if start < SWA_WIDTH:
            kv = _load_packed_kv(swa, slots, d, SWA_BLOCK, swa_stride, False)
        else:
            kv = _load_packed_kv(
                compressed, slots, d, COMPRESSED_BLOCK, compressed_stride, COMPRESSED_NVFP4
            )
        scores = tl.dot(q_values, tl.trans(kv)) * scale
        scores = tl.where(slots[None, :] >= 0, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        exp_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        old_factor = tl.exp(maximum - exp_max)
        prob = tl.exp(scores - exp_max[:, None])
        total = total * old_factor + tl.sum(prob, axis=1)
        accum = tl.dot(prob.to(tl.float16), kv, accum * old_factor[:, None])
        maximum = next_max
    if SPLITS == 1:
        tl.store(
            out + token * out_token_stride + h[:, None] * out_head_stride + d[None, :] * out_dim_stride,
            accum / tl.where(total > 0, total, 1.0)[:, None],
            h[:, None] < HEADS,
        )
    else:
        row = partial + ((token * HEADS + h) * SPLITS + split) * 514
        tl.store(row[:, None] + d[None, :], accum, h[:, None] < HEADS)
        tl.store(row + 512, maximum, h < HEADS)
        tl.store(row + 513, total, h < HEADS)


@triton.jit
def _merge_sparse_mla(
    out, partial, sink, out_token_stride, out_head_stride, out_dim_stride,
    HEADS: tl.constexpr, SPLITS: tl.constexpr, SPLIT_TILE: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.program_id(2) * 64 + tl.arange(0, 64)
    split = tl.arange(0, SPLIT_TILE)
    row = partial + ((token * HEADS + head) * SPLITS + split) * 514
    maxima = tl.load(row + 512, split < SPLITS, -float("inf"))
    totals = tl.load(row + 513, split < SPLITS, 0)
    sink_value = tl.load(sink + head).to(tl.float32)
    maximum = tl.maximum(tl.max(maxima, axis=0), sink_value)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    factors = tl.exp(maxima - maximum)
    denom = tl.sum(totals * factors, axis=0) + tl.exp(sink_value - maximum)
    values = tl.load(row[:, None] + d[None, :], split[:, None] < SPLITS, 0)
    merged = tl.sum(values * factors[:, None], axis=0) / tl.where(denom > 0, denom, 1.0)
    tl.store(out + token * out_token_stride + head * out_head_stride + d * out_dim_stride, merged)


def sparse_mla(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    compressed_cache: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    *,
    swa_width: int,
    swa_block_size: int,
    compressed_block_size: int,
    scale: float,
) -> None:
    """Run sparse attention on global slots, with SWA slots in the first columns."""
    tokens, heads, dim = q.shape
    width = indices.shape[1]
    if tokens >= 128 and heads <= 16 and swa_width % 32 == 0 and width <= 640:
        from .sparse_mla_prefill import split_mla

        split_mla(
            q, swa_cache, compressed_cache, indices, lengths, sink, out,
            swa_width=swa_width, swa_block_size=swa_block_size,
            compressed_block_size=compressed_block_size, scale=scale,
        )
        return
    tile = 16
    assert dim == 512 and q.dtype == torch.float16
    assert swa_cache.dtype == compressed_cache.dtype == torch.uint8
    assert swa_cache.shape[-1] == 528 and compressed_cache.shape[-1] in (288, 528)
    assert indices.stride(1) == lengths.stride(0) == sink.stride(0) == 1
    assert swa_width % tile == 0 and indices.shape[0] == tokens
    splits = triton.cdiv(width, tile) if tokens <= 16 else 1
    partial = (
        torch.empty((tokens, heads, splits, 514), device=q.device, dtype=torch.float32)
        if splits > 1 else out
    )
    _sparse_mla[(tokens, triton.cdiv(heads, 16), splits)](
        q, swa_cache, compressed_cache, indices, lengths, sink, out, partial,
        *q.stride(), *out.stride(), indices.stride(0),
        swa_cache.stride(0), compressed_cache.stride(0), scale,
        heads, width, swa_width, swa_block_size, compressed_block_size, splits, tile,
        compressed_cache.shape[-1] == 288,
        num_warps=4, num_stages=1,
    )
    if splits > 1:
        _merge_sparse_mla[(tokens, heads, 8)](
            out, partial, sink, *out.stride(), heads, splits, triton.next_power_of_2(splits),
            num_warps=4,
        )


@triton.jit
def _sort_topk_indices(indices, row_stride, width: tl.constexpr, columns: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, columns)
    ptr = indices + row * row_stride + col
    ids = tl.load(ptr, col < width, -1)
    sentinel = 0x7FFFFFFF
    ordered = tl.sort(tl.where(ids >= 0, ids, sentinel), descending=False)
    tl.store(ptr, tl.where(ordered == sentinel, -1, ordered), col < width)


def sort_topk_indices(indices: torch.Tensor) -> None:
    """Keep sparse MLA accumulation in logical KV order, with padding last."""
    rows, width = indices.shape
    if rows and width:
        assert indices.dtype == torch.int32 and indices.stride(1) == 1
        _sort_topk_indices[(rows,)](
            indices, indices.stride(0), width, triton.next_power_of_2(width),
            num_warps=4,
        )


# Sequence length changes every few decode steps. Keep it out of the JIT key.
@triton.jit(do_not_specialize=["width", "table_stride"])
def _index_scores(
    q, k, scales, weights, starts, ends, block_table, output,
    q_stride, q_head_stride, k_stride, w_stride, table_stride,
    width, PAGE_SIZE: tl.constexpr, NEXT_N: tl.constexpr,
    HEADS: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = tl.arange(0, HEADS)
    dim = tl.arange(0, 128)
    end = tl.load(ends + row)
    if PAGE_SIZE:
        valid = (col < end) & (col < width)
        page = tl.load(
            block_table + (row // NEXT_N) * table_stride + col // PAGE_SIZE, valid, 0
        ).to(tl.int64)
        offset = col % PAGE_SIZE
        k_row = k + page * k_stride + offset * 128
        k_scale = (
            k + page * k_stride + PAGE_SIZE * 128 + offset * 4
        ).to(tl.pointer_type(tl.float32))
    else:
        start = tl.load(starts + row)
        valid = (col + start < end) & (col < width)
        k_row = k + (col + start).to(tl.int64) * k_stride
        k_scale = scales + col + start
    key_bits = tl.load(k_row[:, None] + dim[None, :], valid[:, None], 0)
    keys = _decode_e4m3(key_bits, 0).to(tl.float16)
    query_bits = tl.load(q + row * q_stride + head[:, None] * q_head_stride + dim[None, :])
    query = _decode_e4m3(query_bits, 0).to(tl.float16)
    score = tl.maximum(tl.dot(query, tl.trans(keys)), 0.0)
    weight = tl.load(weights + row * w_stride + head)
    result = tl.sum(score * weight[:, None], axis=0) * tl.load(k_scale, valid, 0)
    tl.store(output + row * width + col, tl.where(valid, result, -float("inf")), col < width)


def index_scores(q, k, weights, ends, width, *, starts=None, scales=None,
                 block_table=None, next_n=1):
    rows, heads, dim = q.shape
    assert heads == 32 and dim == 128
    assert ends.is_contiguous() and weights.stride(-1) == q.stride(-1) == 1
    if (
        rows and width and block_table is None and starts is not None
        and scales is not None and q.dtype == torch.float8_e4m3fn
        and k.dtype == torch.float8_e4m3fn
    ):
        from .sparse_index_prefill import index_prefill

        return index_prefill(q, k, weights, starts, ends, scales, width)
    if rows and width and block_table is not None and q.dtype == torch.float8_e4m3fn:
        from .sparse_index_decode import paged_index

        return paged_index(q, k, weights, ends, block_table, width, next_n)
    output = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows and width:
        tile = 64
        paged = block_table is not None
        _index_scores[(rows, triton.cdiv(width, tile))](
            q.view(torch.uint8), k.view(torch.uint8), scales, weights, starts, ends,
            block_table, output, q.stride(0), q.stride(1), k.stride(0),
            weights.stride(0), block_table.stride(0) if paged else 0,
            width, k.shape[1] if paged else 0, next_n, heads, tile,
            num_warps=4,
        )
    return output
