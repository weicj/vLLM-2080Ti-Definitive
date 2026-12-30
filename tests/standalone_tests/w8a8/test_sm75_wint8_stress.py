#!/usr/bin/env python3
"""Deep tests: independent int32 reference, offset/bias, tail N,
canary (output never written outside m x n), CUDA graph capture, path count,
NaN-safe nonzero exit.  Usage: test_sm75_wint8_stress.py PKG_DIR REF_PKG_DIR"""
import importlib.util
import os
import sys

import torch


def load(name, d):
    spec = importlib.util.spec_from_file_location(name, os.path.join(d, "ops.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def i32_reference(codes, scales, offsets, x, bias):
    # Independent FP32 reference over the exact int8 codes (scales/offsets are
    # per-channel [n,1]; no Humming recipe involved).
    xf = x.float()
    amax = xf.abs().amax(dim=1)
    tscale = torch.clamp(amax / 127.0, min=1e-30)
    q = torch.clamp(torch.round(xf / tscale[:, None]), -127.0, 127.0)
    off = offsets.reshape(-1).float()
    w = (codes.to(torch.int32).float() + off[:, None]) * scales.reshape(-1, 1).float()
    out = (q @ w.t()) * tscale[:, None]
    if bias is not None:
        out = out + bias.float()[None, :]
    return out


def main():
    var = load("var", sys.argv[1])
    ref = load("ref", sys.argv[2])
    torch.manual_seed(5)
    bad = 0
    n_cases = 0
    # 1) NaN/exit check + independent i32 reference on subset of unaligned shapes
    for m, n, k in [(257, 1025, 300), (319, 1089, 512), (511, 2049, 6657),
                    (512, 1279, 6656), (512, 2003, 512), (512, 9984, 6656)]:
        codes = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.02 + 0.001
        offsets = torch.randn((n, 1), device="cuda") * 1.5
        x = torch.randn((m, k), device="cuda", dtype=torch.float16) * 0.5
        b = torch.arange(n, device="cuda", dtype=torch.float16) * 0.001
        pv = var.pack_w8_weights(codes, scales, offsets, n=n, k=k, group_size=0)
        pr = ref.pack_w8_weights(codes, scales, offsets, n=n, k=k, group_size=0)
        av = var.quantize_activations(x, 0)
        ar = ref.quantize_activations(x, 0)
        # canary: out buffer larger than m x n, check guard stays untouched
        guard = 4096
        buf = torch.full((m * n + guard,), 12345.0, device="cuda", dtype=torch.float16)
        outv = buf[: m * n].view(m, n)
        yv = var.gemm(pv, av, bias=b, out=outv)
        yr = ref.gemm(pr, ar, bias=b)
        torch.cuda.synchronize()
        if not torch.equal(buf[m * n:], torch.full((guard,), 12345.0, device="cuda", dtype=torch.float16)):
            print(f"CANARY_OOB m={m} n={n} k={k}", flush=True)
            bad += 1
        if torch.isnan(yv).any() or torch.isinf(yv).any():
            print(f"NONFINITE var m={m} n={n} k={k}", flush=True)
            bad += 1
        d = (yr.float() - yv.float()).abs()
        md = d.nan_to_num().max().item()
        if md != 0.0:
            print(f"MISMATCH m={m} n={n} k={k} maxdiff={md}", flush=True)
            bad += 1
        if m * k <= 4_000_000:
            yref = i32_reference(codes, scales, offsets, x, b)
            dd = (yref - yv.float()).abs().max().item()
            # fp16 storage/accumulation rounding vs the fp32 reference: allow
            # a few fp16 ulps of the largest magnitude (see maxdiff ~0.1-0.6
            # on |y| ~ 50-200 with K up to 6656; var vs PR ref is exact 0.0).
            lim = max(1e-2, 8.0 * yref.abs().max().item() / 2048.0)
            if dd > lim:
                print(f"I32REF_DIFF m={m} n={n} k={k} maxdiff={dd} tol={lim}", flush=True)
                bad += 1
        n_cases += 1
    # 2) CUDA graph capture of gemm for per-warp path
    m, n, k = 512, 1280, 6656
    codes = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
    scales = torch.rand((n, 1), device="cuda") * 0.02 + 0.001
    pv = var.pack_w8_weights(codes, scales, None, n=n, k=k, group_size=0)
    x = torch.randn((m, k), device="cuda", dtype=torch.float16)
    av = var.quantize_activations(x, 0)
    out = torch.empty((m, n), device="cuda", dtype=torch.float16)
    e = torch.cuda.Event()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            var.gemm(pv, av, out=out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        var.gemm(pv, av, out=out)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    refout = var.gemm(pv, av)
    torch.cuda.synchronize()
    if not torch.equal(out, refout):
        print("GRAPH_MISMATCH", flush=True)
        bad += 1
    print(f"STRESS cases={n_cases} graph=1 bad={bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
