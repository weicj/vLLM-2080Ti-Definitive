# SPDX-License-Identifier: Apache-2.0
"""Correctness checks for the generic SM75 W4/W8 x INT8 GEMM operator."""

from __future__ import annotations

import torch
from vllm_sm75_wint8 import ops as wint8


def _groups(k: int, gs: int) -> int:
    return 1 if gs == 0 else (k + gs - 1) // gs


def _ref_quantize(
    x: torch.Tensor,
    gs: int,
    round_scale_fp16: bool = False,
    act_scale: torch.Tensor | None = None,
):
    xf = x.float()
    if act_scale is not None:
        scale = act_scale.float().unsqueeze(1)
    elif round_scale_fp16:
        scale = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(2.0**-24)
        scale = scale.to(torch.float16).float()
    else:
        scale = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    if round_scale_fp16:
        codes = torch.round(xf / scale).clamp(-127, 127).to(torch.int8)
    else:
        # Match the kernel/Humming reciprocal-multiply FP32 recipe.
        codes = torch.round(xf * (1.0 / scale)).clamp(-127, 127).to(torch.int8)
    m, k = codes.shape
    groups = _groups(k, gs)
    if gs == 0:
        sums = codes.to(torch.int32).sum(dim=1, keepdim=True)
    else:
        padded = torch.zeros((m, groups * gs), dtype=torch.int8, device=x.device)
        padded[:, :k] = codes
        sums = padded.view(m, groups, gs).to(torch.int32).sum(dim=-1)
    return codes, sums, scale.squeeze(1)


def _expand_params(p: torch.Tensor, n: int, groups: int) -> torch.Tensor:
    if p.ndim == 0:
        return p.float().expand(n, groups)
    if p.ndim == 1:
        if p.numel() == 1:
            return p.float().reshape(1, 1).expand(n, groups)
        return p.float().reshape(n, 1).expand(n, groups)
    if p.shape == (1, 1):
        return p.float().expand(n, groups)
    if p.shape == (n, 1) and groups > 1:
        return p.float().expand(n, groups)
    return p.float()


def _expected(
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor | None,
    x: torch.Tensor,
    group_size: int,
    bias: torch.Tensor | None,
    round_scale_fp16: bool = False,
    act_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    n, k = codes.shape
    groups = _groups(k, group_size)
    sc = _expand_params(scales, n, groups)
    off = (
        torch.zeros_like(sc)
        if offsets is None
        else _expand_params(offsets, n, groups)
    )
    sc = sc.double()
    off = off.double()
    if group_size == 0:
        w = (codes.double() + off) * sc
    else:
        pad_k = groups * group_size
        padded = torch.zeros((n, pad_k), dtype=torch.float64, device=codes.device)
        padded[:, :k] = codes.double()
        padded = padded.view(n, groups, group_size)
        w = ((padded + off.unsqueeze(-1)) * sc.unsqueeze(-1)).reshape(n, pad_k)
        w = w[:, :k]
    act_codes, _, scale_used = _ref_quantize(
        x, group_size, round_scale_fp16, act_scale
    )
    # Float64 accumulation isolates the kernel's affine math from FP32 GEMM
    # summation-order rounding.
    act = act_codes.double() * scale_used.double().unsqueeze(1)
    out = act @ w.T
    if bias is not None:
        out = out + bias.double().unsqueeze(0)
    return out.to(torch.float16)


def _pack_w4(codes: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    if k % 2:
        padded = torch.zeros((n, k + 1), dtype=torch.uint8, device=codes.device)
        padded[:, :k] = codes
        codes = padded
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).contiguous()


def _random_w4(n: int, k: int, groups: int, device, *, signed_scale=False):
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, device=device)
    scales = torch.rand((n, groups), dtype=torch.float32, device=device) * 0.05 + 0.002
    if signed_scale:
        scales = scales * torch.where(
            torch.rand((n, groups), device=device) > 0.5, 1.0, -1.0
        )
    offsets = torch.randn((n, groups), dtype=torch.float32, device=device) * 3.0
    return codes, scales, offsets


def _random_w8(n: int, k: int, groups: int, device, *, signed_scale=False):
    codes = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=device)
    scales = torch.rand((n, groups), dtype=torch.float32, device=device) * 0.02 + 0.001
    if signed_scale:
        scales = scales * torch.where(
            torch.rand((n, groups), device=device) > 0.5, 1.0, -1.0
        )
    offsets = torch.randn((n, groups), dtype=torch.float32, device=device) * 2.0
    return codes, scales, offsets


def check_case(
    mode: str,
    m: int,
    n: int,
    k: int,
    group_size: int,
    *,
    bias: bool,
    offsets_none: bool = False,
    signed_scale: bool = False,
    round_scale_fp16: bool = False,
):
    device = torch.device("cuda")
    groups = _groups(k, group_size)
    if mode == "w4":
        codes, scales, offsets = _random_w4(
            n, k, groups, device, signed_scale=signed_scale
        )
        packed = _pack_w4(codes)
        if offsets_none:
            offsets = None
        weight = wint8.pack_w4_weights(
            packed, scales, offsets, n=n, k=k, group_size=group_size
        )
    else:
        codes, scales, offsets = _random_w8(
            n, k, groups, device, signed_scale=signed_scale
        )
        if offsets_none:
            offsets = None
        weight = wint8.pack_w8_weights(
            codes, scales, offsets, n=n, k=k, group_size=group_size
        )
    x = torch.randn((m, k), dtype=torch.float16, device=device)
    if m > 1:
        x[0].zero_()
    bias_t = (
        torch.randn(n, dtype=torch.float16, device=device) * 0.1 if bias else None
    )
    act = wint8.quantize_activations(
        x, group_size, round_scale_fp16=round_scale_fp16
    )
    out = wint8.gemm(weight, act, bias=bias_t)
    assert out.dtype == torch.float16 and out.shape == (m, n)
    ref_scale = _ref_quantize(x, group_size, round_scale_fp16)[2]
    torch.testing.assert_close(act.scales, ref_scale, rtol=2e-5, atol=1e-7)
    expected = _expected(
        codes, scales, offsets, x, group_size, bias_t, round_scale_fp16,
        act_scale=act.scales,
    )
    torch.testing.assert_close(
        out, expected, rtol=2e-3, atol=2e-2,
        msg=lambda msg: (
            f"mode={mode} m={m} n={n} k={k} gs={group_size} bias={bias} "
            f"offsets_none={offsets_none}: {msg}"
        ),
    )


def check_uint8_w8(m: int, n: int, k: int, group_size: int) -> None:
    device = torch.device("cuda")
    groups = _groups(k, group_size)
    codes = torch.randint(0, 256, (n, k), dtype=torch.uint8, device=device)
    scales = torch.rand((n, groups), dtype=torch.float32, device=device) * 0.02 + 0.001
    zp = torch.rand((n, groups), dtype=torch.float32, device=device) * 255.0
    weight = wint8.pack_w8_uint8_weights(
        codes, scales, zp, n=n, k=k, group_size=group_size
    )
    x = torch.randn((m, k), dtype=torch.float16, device=device)
    act = wint8.quantize_activations(x, group_size)
    out = wint8.gemm(weight, act)
    # Map unsigned codes to the signed affine reference.
    signed = (codes.to(torch.int16) - 128).to(torch.int8)
    offsets = 128.0 - zp
    expected = _expected(
        signed, scales, offsets, x, group_size, None, act_scale=act.scales
    )
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-2)


def check_signed_w4(m: int, n: int, k: int, group_size: int) -> None:
    device = torch.device("cuda")
    groups = _groups(k, group_size)
    signed = torch.randint(-8, 8, (n, k), dtype=torch.int8, device=device)
    scales = torch.rand((n, groups), dtype=torch.float32, device=device) * 0.03 + 0.001
    zp = torch.randint(0, 15, (n, groups), device=device).float()
    weight = wint8.pack_w4_signed_weights(
        signed, scales, zp, group_size=group_size
    )
    x = torch.randn((m, k), dtype=torch.float16, device=device)
    act = wint8.quantize_activations(x, group_size)
    out = wint8.gemm(weight, act)
    unsigned = (signed.to(torch.int16) + 8).to(torch.uint8)
    offsets = -(8.0 + zp)
    expected = _expected(
        unsigned, scales, offsets, x, group_size, None, act_scale=act.scales
    )
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-2)


def check_cuda_graph() -> None:
    device = torch.device("cuda")
    n, k, gs = 192, 384, 128
    groups = _groups(k, gs)
    codes, scales, offsets = _random_w4(n, k, groups, device)
    weight = wint8.pack_w4_weights(_pack_w4(codes), scales, offsets, n=n, k=k, group_size=gs)
    x = torch.randn((8, k), dtype=torch.float16, device=device)
    expected = _expected(
        codes, scales, offsets, x, gs, None,
        act_scale=wint8.quantize_activations(x, gs).scales,
    )
    # Warm up workspace before capture.
    wint8.linear(weight, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = wint8.linear(weight, x)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=2e-3, atol=2e-2)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5), "requires SM75"
    torch.manual_seed(2080)
    shapes = [
        (1, 1, 1),
        (1, 7, 31),
        (3, 17, 63),
        (8, 64, 64),
        (9, 65, 65),
        (16, 100, 100),
        (17, 129, 127),
        (31, 1, 129),
        (32, 63, 255),
        (33, 130, 256),
        (64, 65, 257),
        (65, 7, 384),
        (127, 128, 129),
        (128, 129, 512),
        (129, 192, 300),
    ]
    count = 0
    for mode in ("w4", "w8"):
        for m, n, k in shapes:
            for gs in (0, 32, 64, 128, 256):
                check_case(mode, m, n, k, gs, bias=False)
                check_case(mode, m, n, k, gs, bias=True)
                count += 2
    for gs in (0, 32, 64, 128, 256):
        for mode in ("w4", "w8"):
            check_case(mode, 7, 97, 320, gs, bias=True, offsets_none=True)
            count += 1
        check_case("w4", 33, 71, 300, gs, bias=True, signed_scale=True)
        check_case("w8", 65, 71, 300, gs, bias=True, signed_scale=True)
        count += 2
        check_uint8_w8(9, 71, 300, gs)
        check_signed_w4(9, 71, 300, gs)
        check_case("w4", 7, 71, 300, gs, bias=True, round_scale_fp16=True)
        check_case("w8", 65, 71, 300, gs, bias=True, round_scale_fp16=True)
        count += 4
    check_cuda_graph()
    print(f"sm75_wint8 operator checks passed ({count} numeric cases + graph)")


