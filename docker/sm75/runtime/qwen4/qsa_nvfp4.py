# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 pages for Qwen4 QSA on SM75."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _decode_e4m3_scale(bits):
    exponent = ((bits >> 3) & 15).to(tl.int32)
    mantissa = (bits & 7).to(tl.float32) * 0.125
    significand = tl.where(exponent == 0, mantissa, 1.0 + mantissa)
    return significand * tl.exp2((tl.maximum(exponent, 1) - 7).to(tl.float32))


@triton.jit
def _encode_e4m3_scale(values):
    magnitude = tl.clamp(values, 2.0**-9, 448.0)
    exponent = tl.floor(tl.log2(tl.maximum(magnitude, 2.0**-6)))
    mantissa = tl.extra.cuda.libdevice.rint(magnitude * tl.exp2(3.0 - exponent))
    return ((exponent + 6).to(tl.int32) * 8 + mantissa.to(tl.int32)).to(tl.uint8)


@triton.jit
def _encode_e2m1(values):
    magnitude = tl.abs(values)
    # Round ties to the encoding with an even mantissa.
    code = (magnitude > 0.25).to(tl.uint8)
    code += (magnitude >= 0.75).to(tl.uint8)
    code += (magnitude > 1.25).to(tl.uint8)
    code += (magnitude >= 1.75).to(tl.uint8)
    code += (magnitude > 2.5).to(tl.uint8)
    code += (magnitude >= 3.5).to(tl.uint8)
    code += (magnitude > 5.0).to(tl.uint8)
    return code | tl.where(values < 0, 8, 0).to(tl.uint8)


@triton.jit
def load_nvfp4(cache_row, dim, valid, HEAD_DIM: tl.constexpr):
    packed = tl.load(cache_row + dim // 2, valid, 0)
    code = (packed >> (4 * (dim % 2))) & 15
    magnitude = (code & 7).to(tl.uint16)
    # Rebase the E2M1 exponent to FP16. Codes 0 and 1 encode 0 and 0.5.
    value_bits = tl.where(
        magnitude < 2, magnitude * 0x3800, (magnitude << 9) + 0x3800,
    )
    value_bits |= (code.to(tl.uint16) & 8) << 12
    value = value_bits.to(tl.uint16).to(tl.float16, bitcast=True)
    scale_bits = tl.load(cache_row + HEAD_DIM // 2 + dim // 16, valid, 0).to(tl.uint16)
    scale_normal = ((scale_bits << 7) + 0x2000).to(tl.uint16).to(tl.float16, bitcast=True)
    scale_subnormal = (scale_bits.to(tl.float32) * (2.0**-9)).to(tl.float16)
    scale = tl.where(scale_bits >= 8, scale_normal, scale_subnormal)
    return tl.inline_asm_elementwise(
        "mul.rn.f16 $0, $1, $2;", constraints="=h,h,h", args=[value, scale],
        dtype=tl.float16, is_pure=True, pack=1,
    )


@triton.jit
def _unpack_rows(packed, output, ROWS: tl.constexpr, HEAD_DIM: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    dim = tl.arange(0, HEAD_DIM)
    width = HEAD_DIM // 2 + HEAD_DIM // 16
    values = load_nvfp4(packed + row[:, None] * width, dim[None, :],
                        row[:, None] < ROWS, HEAD_DIM)
    tl.store(output + row[:, None] * HEAD_DIM + dim[None, :], values,
             row[:, None] < ROWS)


def unpack_nvfp4_rows(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    rows = packed.shape[0]
    assert packed.is_contiguous()
    output = torch.empty((rows, head_dim), device=packed.device, dtype=torch.float16)
    _unpack_rows[(triton.cdiv(rows, 16),)](packed, output, rows, head_dim, num_warps=4)
    return output


@triton.jit
def _store_nvfp4(
    key, value, cache, slots,
    stride_kt, stride_kh, stride_vt, stride_vh,
    stride_cb, stride_ct, stride_ch,
    PAGE_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    side = tl.program_id(2)
    slot = tl.load(slots + token)
    if slot < 0:
        return
    dims = tl.arange(0, HEAD_DIM)
    if side == 0:
        vals = tl.load(key + token * stride_kt + head * stride_kh + dims)
    else:
        vals = tl.load(value + token * stride_vt + head * stride_vh + dims)
    groups = tl.reshape(vals.to(tl.float32), (HEAD_DIM // 16, 16))
    amax = tl.max(tl.abs(groups), axis=1)
    scale = _encode_e4m3_scale(amax / 6.0)
    normalized = groups / _decode_e4m3_scale(scale)[:, None]
    codes = _encode_e2m1(tl.reshape(normalized, (HEAD_DIM,)))
    low, high = tl.split(tl.reshape(codes, (HEAD_DIM // 2, 2)))
    dst = (
        cache + (slot // PAGE_SIZE).to(tl.int64) * stride_cb
        + (slot % PAGE_SIZE) * stride_ct + head * stride_ch
        + side * (HEAD_DIM // 2 + HEAD_DIM // 16)
    )
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), low | (high << 4))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale)


def store_nvfp4(
    key: torch.Tensor, value: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
) -> None:
    """Scatter quantized K/V to a strided [page, head, token, bytes] view."""
    head_dim = key.shape[-1]
    assert key.stride(-1) == value.stride(-1) == slots.stride(0) == cache.stride(-1) == 1
    assert cache.dtype == torch.uint8 and cache.shape[-1] == 2 * (head_dim // 2 + head_dim // 16)
    if slots.numel():
        _store_nvfp4[(slots.numel(), key.shape[1], 2)](
            key, value, cache, slots, *key.stride()[:2], *value.stride()[:2],
            cache.stride(0), cache.stride(2), cache.stride(1), cache.shape[2],
            head_dim, num_warps=4,
        )
