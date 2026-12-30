# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness and edge-case checks for the Muse SM75 W4A8 GEMM kernel.

Covers the decode dispatch (M <= 64, including the 33..64 MSTEPS=8 path),
the partial-token-tile epilogue, exact-sized activation scale buffers (the
token_scales tail guard), token_start slicing as used by chunked prefill,
canary-guarded output buffers, determinism and CUDA graph replay.
"""

import ctypes as ct
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
from docker.sm75.runtime.muse.vllm_sm75_muse import w4a8 as w4  # noqa: E402

DEV = torch.device("cuda")


def _make_weight(n: int, k: int, seed: int):
    g = torch.Generator(device=DEV).manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, device=DEV, generator=g)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    groups = k // 256
    scales = (torch.rand((n, groups), device=DEV, generator=g) * 0.05 + 0.01).half()
    offsets = (-torch.rand((n, groups), device=DEV, generator=g) * 8.0 - 0.25).half()
    npad = w4.padded_n(n)
    wcodes = torch.empty((k // 64) * npad * 32, dtype=torch.uint8, device=DEV)
    params = torch.empty((k // 256) * npad, dtype=torch.int32, device=DEV)
    stream = torch.cuda.current_stream(DEV).cuda_stream
    w4.repack_weights(packed, scales, offsets, wcodes, params, n, npad, k, stream)
    return wcodes, params, npad


def _make_act(m_total: int, k: int, seed: int, exact_scale_len: int | None = None):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn((m_total, k), dtype=torch.float16, device=DEV, generator=g)
    codes = torch.empty(((m_total + 63) & ~63) * k, dtype=torch.uint8, device=DEV)
    sums = torch.empty((k // 256) * ((m_total + 7) & ~7), dtype=torch.int32, device=DEV)
    slen = m_total if exact_scale_len is None else exact_scale_len
    scales = torch.empty(slen, dtype=torch.float32, device=DEV)
    w4.quantize_activations(x, codes, sums, scales, m_total, k,
                            torch.cuda.current_stream(DEV).cuda_stream)
    return codes, sums, scales


def _gemm(w, a, out, m, n, k, stream):
    w4.gemm(w[0], w[1], a[0], a[1], a[2], out, m, n, k, w[2], stream)


def _gemm_slice(w, a, out, m, n, k, token_start, m_total):
    fn = getattr(w4._lib, "muse_w4a8_gemm_slice", None)
    if fn is None:
        return False
    fn.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 6 + [ct.c_void_p]
    fn.restype = ct.c_int
    rc = fn(w[0].data_ptr(), w[1].data_ptr(), a[0].data_ptr(), a[1].data_ptr(),
            a[2].data_ptr(), out.data_ptr(), m, n, k, w[2], token_start,
            m_total, torch.cuda.current_stream(DEV).cuda_stream)
    if rc:
        raise RuntimeError(f"gemm slice failed: {rc}")
    return True


def _ref_gemm(w_packed_codes, w_scales, w_offsets, x, m, n, k):
    """CPU-free fp32 reference of the W4A8 dequant/requant math."""
    scale = (x.float().abs().amax(dim=1) / 127).clamp_min(2.0 ** -24).to(torch.float16).float()
    qa = (x.float() / scale[:, None]).round().clamp(-127, 127) * scale[:, None]
    groups = k // 256
    u = w_packed_codes.to(torch.int32)
    codes = torch.empty((n, k), dtype=torch.int32, device=u.device)
    codes[:, 0::2] = u & 0xF
    codes[:, 1::2] = (u >> 4) & 0xF
    w = (codes.reshape(n, groups, 256).float()
         + w_offsets.float().unsqueeze(-1)) * w_scales.float().unsqueeze(-1)
    return (qa @ w.reshape(n, k).T).half(), scale


def _make_weight_ref(n, k, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8, device=DEV, generator=g)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    groups = k // 256
    scales = (torch.rand((n, groups), device=DEV, generator=g) * 0.05 + 0.01).half()
    offsets = (-torch.rand((n, groups), device=DEV, generator=g) * 8.0 - 0.25).half()
    return packed, scales, offsets


@torch.inference_mode()
def check_math():
    """Chunk-0 slack, small M, odd N tail and the decode dispatch must agree with
    the fp32 dequant reference."""
    for n, k in ((130, 512), (255, 1024), (300, 768)):
        packed, scales, offsets = _make_weight_ref(n, k, 7 + n)
        w = _make_weight(n, k, 7 + n)
        for m in (1, 8, 16, 32, 33, 64, 65, 128, 256):
            g = torch.Generator(device=DEV).manual_seed(11 + m)
            x = torch.randn((m, k), dtype=torch.float16, device=DEV, generator=g)
            a = _make_act(m, k, 11 + m)
            out = torch.empty((m, n), dtype=torch.float16, device=DEV)
            _gemm(w, a, out, m, n, k, torch.cuda.current_stream(DEV).cuda_stream)
            torch.cuda.synchronize()
            ref, _ = _ref_gemm(packed, scales, offsets, x, m, n, k)
            torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-2)


@torch.inference_mode()
def check_decode_determinism_and_graph():
    for (n, k, m) in ((1280, 6656, 1), (256, 256, 8), (256, 256, 16),
                      (130, 512, 32), (130, 512, 33), (1280, 6656, 64)):
        w = _make_weight(n, k, 11)
        a = _make_act(m, k, 5)
        out = torch.empty((m, n), dtype=torch.float16, device=DEV)
        stream = torch.cuda.current_stream(DEV).cuda_stream
        ys = []
        for _ in range(5):
            _gemm(w, a, out, m, n, k, stream)
            torch.cuda.synchronize()
            ys.append(out.clone())
        assert all(torch.equal(ys[0], y) for y in ys[1:]), "nondeterministic"
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _gemm(w, a, out, m, n, k, s.cuda_stream)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _gemm(w, a, out, m, n, k, s.cuda_stream)
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ys[0]), f"graph mismatch m={m}"


@torch.inference_mode()
def check_exact_scales_tail():
    """Activation buffers with numel == m (no 2048-row padding): the epilogue
    must not read past token_scales for the last full 128-token tile."""
    for n, k in ((255, 1024), (130, 512)):
        w = _make_weight(n, k, 3)
        for m in (128, 256, 512):
            a = _make_act(m, k, 9 + m, exact_scale_len=m)
            out = torch.empty((m, n), dtype=torch.float16, device=DEV)
            _gemm(w, a, out, m, n, k, torch.cuda.current_stream(DEV).cuda_stream)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()


@torch.inference_mode()
def check_token_start_slice():
    """Chunked prefill slices (token_start > 0 inside a larger activation
    tensor) must equal the corresponding rows of a full m_total call."""
    n, k = 255, 1024
    w = _make_weight(n, k, 3)
    m_total = 512
    a = _make_act(m_total, k, 21)
    stream = torch.cuda.current_stream(DEV).cuda_stream
    full = torch.empty((m_total, n), dtype=torch.float16, device=DEV)
    _gemm(w, a, full, m_total, n, k, stream)
    torch.cuda.synchronize()
    for ts, m in ((0, 128), (128, 128), (256, 128), (128, 256)):
        out = torch.empty((m, n), dtype=torch.float16, device=DEV)
        if _gemm_slice(w, a, out, m, n, k, ts, m_total):
            torch.cuda.synchronize()
            assert torch.equal(out, full[ts:ts + m]), f"slice mismatch ts={ts} m={m}"


@torch.inference_mode()
def check_canary():
    """Output region is written exactly; bytes around it stay untouched."""
    n, k = 130, 512
    w = _make_weight(n, k, 3)
    for m in (8, 33, 64, 128):
        a = _make_act(m, k, 17)
        buf = torch.full((m * n + 2 * 4096,), 0x3C00, dtype=torch.float16, device=DEV)
        view = buf.view(torch.uint8)[8192:8192 + m * n * 2].view(torch.float16).view(m, n)
        _gemm(w, a, view, m, n, k, torch.cuda.current_stream(DEV).cuda_stream)
        torch.cuda.synchronize()
        assert bool((buf[:4096] == 0x3C00).all()), "canary before"
        assert bool((buf[4096 + m * n * 2:] == 0x3C00).all()), "canary after"


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    check_math()
    check_decode_determinism_and_graph()
    check_exact_scales_tail()
    check_token_start_slice()
    check_canary()
    print("Muse INT4 W4A8 decode/edge-case checks passed")
