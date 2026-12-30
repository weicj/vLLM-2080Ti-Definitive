#!/usr/bin/env python3
"""Real-path correctness tests for the per-warp kernel.

Forces the dispatch predicate: is_w8 && group_size==0 && 256<=m<=512 &&
row_tiles>=16 && ceil(m/256)*(npad/64)>=32, with unaligned N (tail columns),
unaligned K, offsets (non-zero group offset) and bias, plus m tail rows.
Usage (inside container): test_sm75_wint8_realpath.py PKG_DIR [REF_DIR]
"""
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


def main():
    var = load("var", sys.argv[1])
    ref = load("ref", sys.argv[2]) if len(sys.argv) > 2 else var
    torch.manual_seed(11)
    cases = []
    # n must yield npad/64 >= 16 (npad >= 1024) and grid>=32 (token_tiles=1 or 2)
    for m in (256, 260, 300, 384, 511, 512):
        for n in (1025, 1033, 1100, 1279, 1280, 1281, 2000, 2003):
            for k in (320, 512, 6664):
                cases.append((m, n, k, True))
                cases.append((m, n, k, False))
    worst = 0.0
    n_run = 0
    for m, n, k, with_bias in cases:
        codes = torch.randint(-128, 128, (n, k), device="cuda", dtype=torch.int8)
        scales = torch.rand((n, 1), device="cuda") * 0.02 + 0.001
        offsets = torch.randn((n, 1), device="cuda") * 1.7  # non-zero offset path
        pv = var.pack_w8_weights(codes, scales, offsets, n=n, k=k, group_size=0)
        pr = ref.pack_w8_weights(codes, scales, offsets, n=n, k=k, group_size=0)
        x = torch.randn((m, k), device="cuda", dtype=torch.float16)
        av = var.quantize_activations(x, 0)
        ar = ref.quantize_activations(x, 0)
        b = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1 if with_bias else None
        yr = ref.gemm(pr, ar, bias=b)
        yv = var.gemm(pv, av, bias=b)
        torch.cuda.synchronize()
        d = (yr.float() - yv.float()).abs()
        both_nan = torch.isnan(yr) & torch.isnan(yv)
        d = torch.where(both_nan, torch.zeros_like(d), d)
        md = d.max().item()
        if md != 0.0:
            print(f"MISMATCH m={m} n={n} k={k} bias={with_bias} maxdiff={md}", flush=True)
        worst = max(worst, md)
        n_run += 1
    print(f"REALPATH cases={n_run} worst={worst}", flush=True)
    sys.exit(0 if worst == 0.0 else 1)


if __name__ == "__main__":
    main()
