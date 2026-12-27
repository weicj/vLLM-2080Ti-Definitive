# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP16 mHC path for SM75, with FP32 mix coefficients and normalization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mix_coefficients(
    projected, residual_mean, scale, base, post, comb, pre, rms_eps: tl.constexpr,
    pre_eps: tl.constexpr, sinkhorn_eps: tl.constexpr,
    post_multiplier: tl.constexpr, iterations: tl.constexpr,
):
    token = tl.program_id(0)
    hc = tl.arange(0, 4)
    inv = tl.rsqrt(tl.load(residual_mean + token) + rms_eps)
    offsets = token * 24 + hc
    pre_logits = tl.load(projected + offsets) * inv
    pre_logits = pre_logits * tl.load(scale) + tl.load(base + hc)
    post_logits = tl.load(projected + offsets + 4) * inv
    post_logits = post_logits * tl.load(scale + 1) + tl.load(base + hc + 4)
    tl.store(pre + token * 4 + hc, tl.sigmoid(pre_logits) + pre_eps)
    tl.store(post + token * 4 + hc, tl.sigmoid(post_logits) * post_multiplier)

    pair = hc[:, None] * 4 + hc[None, :]
    logits = tl.load(projected + token * 24 + 8 + pair) * inv
    logits = logits * tl.load(scale + 2) + tl.load(base + 8 + pair)
    values = tl.exp(logits - tl.max(logits, 1)[:, None])
    values = values / tl.sum(values, 1)[:, None] + sinkhorn_eps
    values = values / (tl.sum(values, 0)[None, :] + sinkhorn_eps)
    for _ in range(iterations - 1):
        values = values / (tl.sum(values, 1)[:, None] + sinkhorn_eps)
        values = values / (tl.sum(values, 0)[None, :] + sinkhorn_eps)
    tl.store(comb + token * 16 + pair, values)


@triton.jit
def _post_mix(x, residual, post, comb, output, width: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    column = tl.program_id(1) * block + tl.arange(0, block)
    destination = tl.program_id(2)
    residual_row = token * 4 * width + column
    matrix_column = token * 16 + destination
    mixed = tl.full((block,), 0.0, tl.float32)
    for source in tl.static_range(4):
        value = tl.load(residual + residual_row + source * width, column < width, 0)
        coefficient = tl.load(comb + matrix_column + source * 4)
        mixed += value.to(tl.float32) * coefficient
    current = tl.load(x + token * width + column, column < width, 0).to(tl.float32)
    post_weight = tl.load(post + token * 4 + destination)
    tl.store(output + residual_row + destination * width, mixed + current * post_weight,
             column < width)


@triton.jit
def _post_mix_reuse(x, residual, post, comb, output, width: tl.constexpr,
                    block: tl.constexpr):
    token = tl.program_id(0)
    column = tl.program_id(1) * block + tl.arange(0, block)
    valid = column < width
    residual_row = token * 4 * width + column
    values = (
        tl.load(residual + residual_row, valid, 0).to(tl.float32),
        tl.load(residual + residual_row + width, valid, 0).to(tl.float32),
        tl.load(residual + residual_row + 2 * width, valid, 0).to(tl.float32),
        tl.load(residual + residual_row + 3 * width, valid, 0).to(tl.float32),
    )
    current = tl.load(x + token * width + column, valid, 0).to(tl.float32)
    for destination in tl.static_range(4):
        matrix_column = token * 16 + destination
        mixed = tl.full((block,), 0.0, tl.float32)
        for source in tl.static_range(4):
            mixed += values[source] * tl.load(comb + matrix_column + source * 4)
        post_weight = tl.load(post + token * 4 + destination)
        tl.store(output + residual_row + destination * width,
                 mixed + current * post_weight, valid)


def post_reuse(x, residual, post_mix, comb_mix):
    tokens, _, width = residual.shape
    output = torch.empty_like(residual)
    _post_mix_reuse[(tokens, triton.cdiv(width, 256))](
        x, residual, post_mix, comb_mix, output, width, 256,
    )
    return output


def mhc_post(x, residual, post_mix, comb_mix):
    tokens, streams, width = residual.shape
    assert streams == 4
    if tokens >= 128 and residual.dtype == torch.float16:
        return post_reuse(x, residual, post_mix, comb_mix)
    output = torch.empty_like(residual)
    if tokens:
        assert x.is_contiguous() and residual.is_contiguous()
        assert post_mix.is_contiguous() and comb_mix.is_contiguous()
        _post_mix[(tokens, triton.cdiv(width, 256), streams)](
            x, residual, post_mix, comb_mix, output, width, 256,
        )
    return output


@triton.jit
def _collapse_and_square(
    residual, pre_mix, collapsed, squared, width: tl.constexpr, block: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    valid = cols < width
    src = residual + token * 4 * width + cols
    coefficients = pre_mix + token * 4
    # Preserve ATen's addition order for the four FP32 products.
    src0 = tl.load(src, valid, 0).to(tl.float32) * tl.load(coefficients)
    src1 = tl.load(src + width, valid, 0).to(tl.float32) * tl.load(coefficients + 1)
    src2 = tl.load(src + 2 * width, valid, 0).to(tl.float32) * tl.load(coefficients + 2)
    src3 = tl.load(src + 3 * width, valid, 0).to(tl.float32) * tl.load(coefficients + 3)
    total = ((src0 + src1) + src2) + src3
    total = total.to(tl.float16).to(tl.float32)
    offsets = token * width + cols
    tl.store(collapsed + offsets, total, valid)
    tl.store(squared + offsets, total * total, valid)


@triton.jit
def _apply_norm(collapsed, mean, weight, output, width: tl.constexpr,
                block: tl.constexpr, eps: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    valid = cols < width
    offsets = token * width + cols
    values = tl.load(collapsed + offsets, valid, 0)
    inv_rms = tl.rsqrt(tl.load(mean + token) + eps)
    weights = tl.load(weight + cols, valid, 0).to(tl.float32)
    tl.store(output + offsets, (values * inv_rms) * weights, valid)


def collapse_norm(residual, pre_mix, weight, eps):
    batch, _, width = residual.shape
    collapsed = residual.new_empty((batch, width), dtype=torch.float32)
    squared = torch.empty_like(collapsed)
    output = residual.new_empty((batch, width))
    grid = (batch, triton.cdiv(width, 256))
    _collapse_and_square[grid](
        residual, pre_mix, collapsed, squared, width, 256, enable_fp_fusion=False,
    )
    _apply_norm[grid](
        collapsed, squared.mean(dim=-1), weight, output, width, 256, eps,
        enable_fp_fusion=False,
    )
    return output



@triton.jit
def _pack_fp32_views(src, dst, sqdst, length: tl.constexpr, tile: tl.constexpr):
    offsets = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = offsets < length
    values = tl.load(src + offsets, valid, 0).to(tl.float32)
    tl.store(dst + offsets, values, valid)
    tl.store(sqdst + offsets, values * values, valid)


def pack_fp32_views(src):
    values = torch.empty_like(src, dtype=torch.float32)
    squares = torch.empty_like(values)
    tile = 1024
    _pack_fp32_views[(triton.cdiv(src.numel(), tile),)](
        src, values, squares, src.numel(), tile,
    )
    return values, squares


def mix_coefficients(
    residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
    hc_post_mult_value, sinkhorn_repeat, x,
):
    tokens, streams, _ = residual.shape
    assert streams == 4
    values = residual.flatten(1) if x is None else x
    if tokens >= 128 and values.dtype == torch.float16 and values.is_contiguous():
        values, squares = pack_fp32_views(values)
        projected = values @ fn.t()
        residual_mean = squares.mean(dim=-1)
    else:
        values = values.float()
        projected = values @ fn.t()
        residual_mean = values.square().mean(dim=-1)
    post = projected.new_empty((tokens, streams, 1))
    comb = projected.new_empty((tokens, streams, streams))
    pre = projected.new_empty((tokens, streams))
    if tokens:
        _mix_coefficients[(tokens,)](
            projected, residual_mean, hc_scale, hc_base, post, comb, pre, rms_eps,
            hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            num_warps=1, enable_fp_fusion=False,
        )
    return post, comb, pre


def mhc_pre(
    residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
    hc_post_mult_value, sinkhorn_repeat, pre_mix=None, x=None,
    norm_weight=None, norm_eps=1e-6, *, stream=None,
):
    tokens = residual.shape[0]
    def get_coefficients():
        return mix_coefficients(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat, x,
        )
    if stream is None:
        post, comb, pre = get_coefficients()
    else:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            post, comb, pre = get_coefficients()
    if (
        0 < tokens <= 1408
        and residual.dtype == torch.float16
        and pre_mix is not None
        and norm_weight is not None
        and residual.is_contiguous()
        and pre_mix.is_contiguous()
        and norm_weight.is_contiguous()
    ):
        return post, comb, collapse_norm(residual, pre_mix, norm_weight, norm_eps), pre
    layer_input = (
        residual[:, 0]
        if pre_mix is None
        else (pre_mix.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
    )
    if norm_weight is not None:
        values = layer_input.float()
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + norm_eps)
        layer_input = (values * norm_weight.float()).to(residual.dtype)
    return post, comb, layer_input, pre


def mhc_shifted_post_pre(
    x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
    rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
    pre_mix=None, norm_weight=None, norm_eps=1e-6, capture_aux=False, *,
    stream=None, reduce_results=False,
):
    assert isinstance(x, torch.Tensor) and not reduce_results
    residual = mhc_post(x, residual, post_layer_mix, comb_res_mix)
    outputs = mhc_pre(
        residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_mult_value, sinkhorn_repeat, pre_mix=pre_mix,
        norm_weight=norm_weight, norm_eps=norm_eps, stream=stream,
    )
    aux = residual.mean(dim=1) if capture_aux else x.new_empty(0, x.shape[-1])
    return residual, *outputs, aux
