#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM75 WMMA QSA sparse attention gate test: CUDA WMMA path vs Triton reference.

Gates (operator spec):
  * numerics: vs original Triton kernel, max_abs_diff < 2e-3 and
    mean_abs_diff < 2e-4, no NaN/Inf on either side.
  * coverage: fp8 (uint8) and fp16 KV; NUM_SPLITS=1 and 16/64;
    RETURN_LSE=True/False; output_gate on/off; valid_count < TOPK and
    valid_count == 0; TOPK=2048 full.
  * perf: 35K single chunk (rows=2176, TOPK=2048, NUM_SPLITS=1, fp8 KV),
    CUDA-event timing vs Triton -> single-layer <= 10 ms (>= 3x vs ~30 ms);
    decode shape (rows=4, NUM_SPLITS=16) must not be slower than Triton.
  * dispatch: the real host function qsa_sparse_paged_attention routes to
    the WMMA kernel when VLLM_SM75_QSA_ATTN_CUDA=1 (default) and to the
    Triton kernel when =0; both routes must agree numerically. (Every
    Triton-reference comparison below pins the switch off first, so the
    reference never silently becomes the WMMA kernel itself.)

The Triton reference runs through the real vllm host function
(qsa_sparse_paged_attention); the CUDA side mirrors its scale folding,
partial allocation and merge-kernel reuse exactly.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

# Resolve the installed vllm package's ops directory (no machine-specific
# paths; run this test inside the target venv).
_VLLM_SPEC = importlib.util.find_spec("vllm")
if _VLLM_SPEC is None or not _VLLM_SPEC.origin:
    raise RuntimeError("vllm is not importable; run inside the target venv")
OPS_DIR = os.path.join(
    os.path.dirname(_VLLM_SPEC.origin),
    "models",
    "qwen4_exp",
    "nvidia",
    "ops",
)

# ---- load the extension loader directly from its installed location ----
_spec = importlib.util.spec_from_file_location(
    "qsa_attn_sm75_loader", os.path.join(OPS_DIR, "qsa_attn_sm75_loader.py")
)
_loader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_loader)

_EXT = None


def get_ext():
    global _EXT
    if _EXT is None:
        t0 = time.time()
        _EXT = _loader.load_qsa_attn_ext()
        print(f"[ext] qsa_attn_sm75 loaded in {time.time() - t0:.1f}s", flush=True)
    return _EXT


from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops  # noqa: E402

MAX_ABS_GATE = 2e-3
MEAN_ABS_GATE = 2e-4
PERF_MS_GATE = 10.0
PERF_SPEEDUP_GATE = 3.0


def build_lut(device):
    """Exact CPU replica of _maybe_dequant's uint8 -> fp16 bit decode (x*2^-8)."""
    codes = np.arange(256, dtype=np.uint16)
    bits = (
        ((codes & np.uint16(0x80)) << np.uint16(8))
        | (((codes >> np.uint16(3)) & np.uint16(0xF)) << np.uint16(10))
        | ((codes & np.uint16(0x7)) << np.uint16(7))
    )
    f16 = bits.view(np.float16)
    return torch.from_numpy(f16.copy()).to(device)


# Device-keyed cache for the fp8 decode LUT. run_cuda is called inside timing
# regions (time_it) and the decode gate (t_cuda <= t_triton * 1.05) is tight,
# so rebuilding the uint8 LUT on the host and copying it to the GPU on every
# call would pollute the measured kernel time. Build it once per device and
# reuse it so the timed path measures only the kernel.
_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def get_lut(device):
    """Cached :func:`build_lut`. The uint8 -> fp16 LUT is device-invariant,
    so build it once per device; run_cuda (and the decode perf gate) then
    never pays a per-call host rebuild + H2D copy."""
    key = torch.device(device)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = build_lut(key)
        _LUT_CACHE[key] = lut
    return lut


def lut_sanity(device):
    lut = build_lut(torch.device("cpu"))
    codes_u8 = torch.arange(256, dtype=torch.uint8)
    ref = codes_u8.view(torch.float8_e4m3fn).to(torch.float32) * (2.0**-8)
    mask = torch.ones(256, dtype=torch.bool)
    mask[0x7F] = False
    mask[0xFF] = False  # NaN codes: Triton convention decodes to +-1.875
    max_d = (lut.float() - ref)[mask].abs().max().item()
    nan_ok = (
        abs(lut[0x7F].item() - 1.875) < 1e-6 and abs(lut[0xFF].item() + 1.875) < 1e-6
    )
    ok = max_d == 0.0 and nan_ok
    print(
        f"[lut] finite-code max_abs_diff={max_d:.3e} nan_code_convention={nan_ok} "
        f"-> {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def build_case(
    rows,
    *,
    fp8=True,
    valid_count=None,
    seed=0,
    topk=2048,
    page_size=16,
    heads=8,
    kv_heads=1,
    dim=256,
    pages=4096,
    num_reqs=1,
):
    g = torch.Generator().manual_seed(seed)
    pool = pages * page_size
    q = (torch.randn(rows, heads, dim, generator=g) * 0.5).to(torch.float16).cuda()
    if fp8:
        k_scale, v_scale = 0.02, 0.03
        k_f32 = torch.randn(pages, page_size, kv_heads, dim, generator=g) * 0.5
        v_f32 = torch.randn(pages, page_size, kv_heads, dim, generator=g) * 0.5
        k_cache = (
            (k_f32 / k_scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
        )
        v_cache = (
            (v_f32 / v_scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
        )
    else:
        k_scale = v_scale = None
        k_cache = (torch.randn(pages, page_size, kv_heads, dim, generator=g) * 0.5).to(torch.float16).cuda()
        v_cache = (torch.randn(pages, page_size, kv_heads, dim, generator=g) * 0.5).to(torch.float16).cuda()

    vc = topk if valid_count is None else min(valid_count, topk)
    indices = torch.full((rows, topk + 1), -1, dtype=torch.int32)
    if vc > 0:
        indices[:, :vc] = torch.randint(0, pool, (rows, vc), generator=g, dtype=torch.int32)
    indices[:, topk] = vc
    indices = indices.cuda()

    block_table = (
        torch.arange(pages, dtype=torch.int32).reshape(1, pages).repeat(num_reqs, 1).cuda()
    )
    token_to_req = torch.zeros(rows, dtype=torch.int32).cuda()
    gate = (torch.randn(rows, heads, dim, generator=g) * 1.0).to(torch.float16).cuda()
    return {
        "q": q,
        "k": k_cache,
        "v": v_cache,
        "indices": indices,
        "block_table": block_table,
        "token_to_req": token_to_req,
        "gate": gate,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "fp8": fp8,
        "rows": rows,
    }


def run_triton(case, force_splits=None, use_prefill=False, return_lse=False):
    # The host function prefers the CUDA WMMA path while
    # VLLM_SM75_QSA_ATTN_CUDA is on; pin it off for the duration of the call
    # so the reference side really runs the Triton kernel. Without this the
    # "reference" would execute the same WMMA kernel as the CUDA side and the
    # comparison (and the perf speedup) would be self-referential.
    orig = qsa_ops._select_config
    saved_env = os.environ.get("VLLM_SM75_QSA_ATTN_CUDA")
    os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "0"
    if force_splits is not None:

        def patched(num_rows, num_kv_heads, upf, num_columns, is_fp8=False):
            tiles = (num_columns + 31) // 32
            return 32, 4, tiles, min(force_splits, tiles)

        qsa_ops._select_config = patched
    try:
        return qsa_ops.qsa_sparse_paged_attention(
            case["q"],
            case["k"],
            case["v"],
            case["indices"],
            case["block_table"],
            case["token_to_req"],
            use_prefill,
            None,
            case["k_scale"],
            case["v_scale"],
            output_gate=None if return_lse else case["gate"],
            return_lse=return_lse,
        )
    finally:
        qsa_ops._select_config = orig
        if saved_env is None:
            os.environ.pop("VLLM_SM75_QSA_ATTN_CUDA", None)
        else:
            os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = saved_env


def run_dispatch(case, cuda_expected):
    """Call the real host function qsa_sparse_paged_attention with the WMMA
    switch pinned on/off and report which path it actually took.

    cuda_expected=True must route through _try_qsa_attn_sm75_wmma returning
    True (the WMMA kernel produced the output); cuda_expected=False must not
    route to it (the Triton kernel runs). Used to gate the real dispatch
    wiring, not just the kernel in isolation."""
    seen = {}
    orig = qsa_ops._try_qsa_attn_sm75_wmma

    def spy(*args, **kwargs):
        handled = orig(*args, **kwargs)
        seen["cuda_handled"] = bool(handled)
        return handled

    saved_env = os.environ.get("VLLM_SM75_QSA_ATTN_CUDA")
    qsa_ops._try_qsa_attn_sm75_wmma = spy
    try:
        os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "1" if cuda_expected else "0"
        out = qsa_ops.qsa_sparse_paged_attention(
            case["q"],
            case["k"],
            case["v"],
            case["indices"],
            case["block_table"],
            case["token_to_req"],
            False,
            None,
            case["k_scale"],
            case["v_scale"],
            output_gate=case["gate"],
            return_lse=False,
        )
        return out, seen.get("cuda_handled")
    finally:
        qsa_ops._try_qsa_attn_sm75_wmma = orig
        if saved_env is None:
            os.environ.pop("VLLM_SM75_QSA_ATTN_CUDA", None)
        else:
            os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = saved_env


def run_cuda(case, splits, return_lse=False):
    ext = get_ext()
    q, k, v = case["q"], case["k"], case["v"]
    rows, heads, dim = q.shape
    fp8 = k.dtype == torch.uint8
    if fp8:
        softmax_scale = (dim**-0.5) * case["k_scale"]
        output_scale = case["v_scale"]
        softmax_scale *= 256.0
        output_scale *= 256.0
    else:
        softmax_scale = dim**-0.5
        output_scale = 1.0
    out = torch.empty_like(q, dtype=torch.float32 if return_lse else q.dtype)
    out_lse = (
        torch.empty((rows, heads), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )
    gate_view = q if return_lse else case["gate"].view_as(q)
    sel_width = case["indices"].shape[1] - 1
    tiles = (sel_width + 31) // 32
    assert 1 <= splits <= tiles, (splits, tiles)
    if splits == 1:
        p_out = out
        p_lse = out_lse if return_lse else out
    else:
        p_out = torch.empty((splits, rows, heads, dim), dtype=torch.float32, device=q.device)
        p_lse = torch.empty((splits, rows, heads), dtype=torch.float32, device=q.device)
    lut = get_lut(q.device) if fp8 else torch.empty(0, dtype=torch.float16, device=q.device)
    ext.qsa_attn_wmma_launch(
        q,
        k,
        v,
        case["indices"],
        case["block_table"],
        case["token_to_req"],
        p_out,
        p_lse,
        out,
        gate_view,
        softmax_scale,
        output_scale,
        splits,
        return_lse,
        lut,
    )
    if splits > 1:
        qsa_ops._qsa_merge_splitk_kernel[(rows, heads)](
            p_out,
            p_lse,
            out,
            gate_view,
            out.stride(0),
            out.stride(1),
            gate_view.stride(0),
            gate_view.stride(1),
            rows,
            out_lse,
            HEAD_DIM=dim,
            NUM_QUERY_HEADS=heads,
            NUM_SPLITS=splits,
            BLOCK_SPLITS=qsa_ops.triton.next_power_of_2(splits),
            APPLY_GATE=not return_lse,
            num_warps=2,
            num_stages=1,
        )
    return (out, out_lse) if return_lse else out


def compare(name, ref, got):
    ref_f = ref.detach().float()
    got_f = got.detach().float()
    finite = (
        torch.isfinite(ref_f).all().item() and torch.isfinite(got_f).all().item()
    )
    diff = (ref_f - got_f).abs()
    max_d = diff.max().item()
    mean_d = diff.mean().item()
    ok = finite and max_d < MAX_ABS_GATE and mean_d < MEAN_ABS_GATE
    print(
        f"[{name}] max_abs_diff={max_d:.6e} mean_abs_diff={mean_d:.6e} "
        f"finite={finite} -> {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def time_it(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    torch.manual_seed(0)
    cap = torch.cuda.get_device_capability(0)
    if cap != (7, 5):
        print(
            f"[guard] device 0 capability {cap} != (7, 5); run with "
            "CUDA_VISIBLE_DEVICES set to the 2080 Ti pair",
            flush=True,
        )
        sys.exit(2)
    results = []
    perf = {}

    ok_lut = lut_sanity(torch.device("cuda:0"))
    results.append(("lut_sanity", ok_lut))

    # 1. fp8, rows=32 -> production splits=16, full valid_count, gate on
    c = build_case(32, fp8=True, seed=1)
    ref = run_triton(c)
    got = run_cuda(c, splits=16)
    results.append(("fp8_r32_s16_full", compare("fp8_r32_s16_full", ref, got)))

    # 2. fp8 prefill (splits=1), partial valid_count=1500
    c = build_case(2176, fp8=True, valid_count=1500, seed=2)
    ref = run_triton(c, use_prefill=True)
    got = run_cuda(c, splits=1)
    results.append(("fp8_r2176_s1_partial1500", compare("fp8_r2176_s1_partial1500", ref, got)))

    # 3. fp8 prefill, valid_count=0 -> both must be exactly zero
    c = build_case(2176, fp8=True, valid_count=0, seed=3)
    ref = run_triton(c, use_prefill=True)
    got = run_cuda(c, splits=1)
    zero_ok = ref.abs().max().item() == 0.0 and got.abs().max().item() == 0.0
    results.append(("fp8_r2176_s1_zero", compare("fp8_r2176_s1_zero", ref, got) and zero_ok))

    # 4. fp16 KV, rows=32 splits=16
    c = build_case(32, fp8=False, seed=4)
    ref = run_triton(c)
    got = run_cuda(c, splits=16)
    results.append(("fp16_r32_s16", compare("fp16_r32_s16", ref, got)))

    # 5. fp8 prefill RETURN_LSE (no gate), splits=1
    c = build_case(2176, fp8=True, seed=5)
    ref_out, ref_lse = run_triton(c, use_prefill=True, return_lse=True)
    got_out, got_lse = run_cuda(c, splits=1, return_lse=True)
    ok5 = compare("fp8_r2176_s1_lse_out", ref_out, got_out)
    ok5 &= compare("fp8_r2176_s1_lse_lse", ref_lse, got_lse)
    results.append(("fp8_r2176_s1_lse", ok5))

    # 6. fp8 rows=16 -> splits=64, RETURN_LSE (merge LSE path)
    c = build_case(16, fp8=True, seed=6)
    ref_out, ref_lse = run_triton(c, return_lse=True)
    got_out, got_lse = run_cuda(c, splits=64, return_lse=True)
    ok6 = compare("fp8_r16_s64_lse_out", ref_out, got_out)
    ok6 &= compare("fp8_r16_s64_lse_lse", ref_lse, got_lse)
    results.append(("fp8_r16_s64_lse", ok6))

    # 7. fp8 rows=8 -> splits=64, gate on (merge + gate path)
    c = build_case(8, fp8=True, seed=7)
    ref = run_triton(c)
    got = run_cuda(c, splits=64)
    results.append(("fp8_r8_s64_gate", compare("fp8_r8_s64_gate", ref, got)))

    # 8. PERF 35K chunk: rows=2176, TOPK=2048, splits=1, fp8
    c = build_case(2176, fp8=True, seed=8)
    ref = run_triton(c, use_prefill=True)
    got = run_cuda(c, splits=1)
    ok8 = compare("perf35k_numeric", ref, got)
    t_triton = time_it(lambda: run_triton(c, use_prefill=True))
    t_cuda = time_it(lambda: run_cuda(c, splits=1))
    speedup = t_triton / t_cuda
    ok8 &= t_cuda <= PERF_MS_GATE and speedup >= PERF_SPEEDUP_GATE
    perf["35k_chunk"] = {
        "triton_ms": round(t_triton, 4),
        "cuda_ms": round(t_cuda, 4),
        "speedup": round(speedup, 2),
        "gate_ms": PERF_MS_GATE,
        "pass": bool(t_cuda <= PERF_MS_GATE and speedup >= PERF_SPEEDUP_GATE),
    }
    print(
        f"[perf35k] triton={t_triton:.4f} ms cuda={t_cuda:.4f} ms speedup={speedup:.2f}x "
        f"-> {'PASS' if ok8 else 'FAIL'}",
        flush=True,
    )
    results.append(("perf35k", ok8))

    # 9. PERF decode shape: rows=4, NUM_SPLITS=16 (forced both sides)
    c = build_case(4, fp8=True, seed=9)
    ref = run_triton(c, force_splits=16)
    got = run_cuda(c, splits=16)
    ok9 = compare("perf_decode_numeric", ref, got)
    t_triton = time_it(lambda: run_triton(c, force_splits=16))
    t_cuda = time_it(lambda: run_cuda(c, splits=16))
    ok9 &= t_cuda <= t_triton * 1.05
    perf["decode_s16"] = {
        "triton_ms": round(t_triton, 4),
        "cuda_ms": round(t_cuda, 4),
        "pass": bool(t_cuda <= t_triton * 1.05),
    }
    print(
        f"[perf_decode] triton={t_triton:.4f} ms cuda={t_cuda:.4f} ms "
        f"-> {'PASS' if ok9 else 'FAIL'}",
        flush=True,
    )
    results.append(("perf_decode", ok9))

    # 10. real dispatch through qsa_sparse_paged_attention: switch on -> the
    # WMMA path handles the call; switch off -> Triton runs; both outputs
    # must agree numerically.
    c = build_case(32, fp8=True, seed=10)
    out_on, handled_on = run_dispatch(c, cuda_expected=True)
    out_off, handled_off = run_dispatch(c, cuda_expected=False)
    ok10 = handled_on is True and handled_off is False
    if not ok10:
        print(
            f"[dispatch] switch_on handled={handled_on} (expected True), "
            f"switch_off handled={handled_off} (expected False)",
            flush=True,
        )
    ok10 &= compare("dispatch_switch_on_vs_off", out_off, out_on)
    results.append(("dispatch_switch", ok10))

    all_pass = all(ok for _, ok in results) and all(p["pass"] for p in perf.values())
    summary = {
        "cases": {name: bool(ok) for name, ok in results},
        "perf": perf,
        "all_pass": bool(all_pass),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
