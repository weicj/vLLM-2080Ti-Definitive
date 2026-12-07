#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM75 QSA decode launch-tuning gate (persistent regression test).

Pins the decode launch tuning shipped by docker/sm75/qwen4/qsa-sm75.patch
(``_decode_kernel_launch``: BLOCK_N=32, num_warps=4 for fp16 (4,128) heads at
query_len in {4, 8} on SM75) so future refactors cannot silently drop it.
Background: losing this tuning regressed 100K-context decode from ~387 to
~328 tok/s on 2x RTX 2080 Ti (DFlash2 verify, q_len=8), and restoring it
brought the regression back to ~398-407 tok/s.

Checks:

  1. _decode_kernel_launch routing: SM75 + fp16 + (4,128) + query_len in
     {4,8} with tune_sm75 -> (BLOCK_N=32, num_warps=4); everything else
     keeps the shipped default (64, 2/1). query_len is the per-request
     uniform decode query length (DFlash2 verify = 8), never
     batch_size * query_len.
  2. Numerical equivalence (64,2) vs (32,4) at 25,000 compressed columns
     (~100K ctx, compress_ratio=4), q_len=8, fp16 compressed K, SHUFFLED
     random page table: logits max_abs_diff <= 1e-3 (observed
     bitwise-identical), top-K per-row set overlap >= 99% (observed 100%;
     persistent_topk ordering is call-nondeterministic by design, so the
     gate compares sets).
  3. Wiring: qsa_select_paged_decode exposes the tune_sm75 flag, routes
     through _decode_kernel_launch, its default (untuned) path matches the
     direct (64,2) kernel selection, and a real tune_sm75=True run (two
     requests, which keeps the bare test env clear of the DCP branch's
     get_dcp_group()) actually uses the tuned (32,4) launch config and
     keeps the same top-K selection.
  4. Perf: >= 2.0x speedup of the tuned (32,4) path vs (64,2) at 25K cols /
     q_len=8 (hard gate). The 0.26 ms absolute figure is reported as an
     advisory reference only: the measured margin was ~4% on a quiet card,
     so clock and power state make a hard absolute gate flaky; run alone
     (no concurrent GPU load) for stable timing.

Exit code 0 = all checks pass (2 = environment guard, e.g. not SM75).
Usage:
    python test_qsa_indexer_decode_sm75.py            # full gate
"""
from __future__ import annotations

import inspect
import math
import sys
import time

import torch

DEV = "cuda:0"
PAGE = 16
NH = 4
HD = 128
DQL = 8
PTW = 3520
COLUMNS = PTW * PAGE
VISIBLE = 25000
TOPK = 2048
CR = 4
BLOCK_TOPK = TOPK // CR

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail else ""))
    if not cond:
        fails.append(name)


def main() -> None:
    cap = torch.cuda.get_device_capability(0)
    if cap != (7, 5):
        print(
            f"[guard] device 0 capability {cap} != (7, 5); run with "
            "CUDA_VISIBLE_DEVICES set to an SM75 card",
            flush=True,
        )
        sys.exit(2)

    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_mod
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        _decode_kernel_launch,
        _qsa_mqa_paged_uniform_kernel,
        _topk,
        qsa_select_paged_decode,
    )

    # ---------- 1. routing ----------
    check("route qlen=8 -> (32,4)", _decode_kernel_launch(torch.float16, NH, HD, 8, True) == (32, 4))
    check("route qlen=4 -> (32,4)", _decode_kernel_launch(torch.float16, NH, HD, 4, True) == (32, 4))
    check("route qlen=1 -> (64,2)", _decode_kernel_launch(torch.float16, NH, HD, 1, True) == (64, 2))
    check("route fp8 qlen=8 -> (64,1)", _decode_kernel_launch(torch.float8_e4m3fn, NH, HD, 8, True) == (64, 1))
    check("route tune=False -> (64,2)", _decode_kernel_launch(torch.float16, NH, HD, 8, False) == (64, 2))
    check("route bf16 -> (64,2)", _decode_kernel_launch(torch.bfloat16, NH, HD, 8, True) == (64, 2))

    # ---------- inputs: shuffled page table ----------
    torch.manual_seed(1234)
    pages = torch.randperm(PTW, dtype=torch.int32, device=DEV)
    k = torch.randn((PTW + 8, PAGE, 1, HD), device=DEV, dtype=torch.float16)
    pt = pages.unsqueeze(0)
    visible = torch.full((DQL,), VISIBLE, dtype=torch.int32, device=DEV)
    q = torch.randn((DQL, NH, HD), device=DEV, dtype=torch.float16)
    logits_buf = torch.empty((DQL, COLUMNS), dtype=torch.float32, device=DEV)

    def run_kernel(block_n: int, warps: int) -> torch.Tensor:
        logits_buf.fill_(float("nan"))
        grid = (1, math.ceil(COLUMNS / block_n))
        _qsa_mqa_paged_uniform_kernel[grid](
            q, k, pt, visible, logits_buf,
            *q.stride()[:-1], *k.stride()[:2], *pt.stride()[:-1],
            *logits_buf.stride()[:-1],
            PAGE_SIZE=PAGE, PAGE_TABLE_WIDTH=PTW, NUM_HEADS=NH, HEAD_DIM=HD,
            DECODE_QUERY_LEN=DQL, BLOCK_N=block_n, TILES_PER_PROG=1,
            STAGES=2, num_warps=warps,
        )
        return logits_buf.clone()

    # ---------- 2. numerical equivalence ----------
    lg_new = run_kernel(32, 4)
    lg_old = run_kernel(64, 2)
    valid = slice(0, VISIBLE)
    diff = (lg_new[:, valid] - lg_old[:, valid]).abs().max().item()
    check("logits max_abs_diff <= 1e-3", diff <= 1e-3, f"max_abs_diff={diff:.3e}")
    check(
        "no NaN in valid logits",
        not torch.isnan(lg_new[:, valid]).any().item()
        and not torch.isnan(lg_old[:, valid]).any().item(),
    )

    def topk_of(lg: torch.Tensor) -> torch.Tensor:
        # Fresh workspace per call, matching production allocation.
        bi = torch.empty((DQL, BLOCK_TOPK), dtype=torch.int32, device=DEV)
        _topk(lg, visible, TOPK, CR, bi, torch.empty((1024 * 1024,), dtype=torch.uint8, device=DEV))
        return bi

    bi_new = topk_of(lg_new)
    bi_old = topk_of(lg_old)
    set_ov = [
        len(set(bi_new[r].tolist()) & set(bi_old[r].tolist())) / BLOCK_TOPK
        for r in range(DQL)
    ]
    check(
        "top-K per-row set overlap >= 99%",
        min(set_ov) >= 0.99,
        f"order_same={torch.equal(bi_new, bi_old)} per-row overlap={[round(x, 4) for x in set_ov]}",
    )

    # ---------- 3. wiring ----------
    sig = inspect.signature(qsa_select_paged_decode)
    check("qsa_select_paged_decode exposes tune_sm75", "tune_sm75" in sig.parameters)
    src = inspect.getsource(qsa_select_paged_decode)
    check(
        "qsa_select_paged_decode routes through _decode_kernel_launch",
        "_decode_kernel_launch(" in src and "tune_sm75" in src,
    )
    # The default (untuned) path must match the direct (64,2) selection.
    bi_dep = torch.empty((DQL, BLOCK_TOPK), dtype=torch.int32, device=DEV)
    qsa_select_paged_decode(q, k, pt, visible, TOPK, CR, DQL, bi_dep)
    dep_ov = [
        len(set(bi_dep[r].tolist()) & set(bi_old[r].tolist())) / BLOCK_TOPK
        for r in range(DQL)
    ]
    check(
        "default qsa_select_paged_decode == direct (64,2)",
        min(dep_ov) >= 0.99,
        f"order_same={torch.equal(bi_dep, bi_old)} per-row overlap={[round(x, 4) for x in dep_ov]}",
    )
    # Real tuned execution: run qsa_select_paged_decode with tune_sm75=True
    # on a two-request batch. The DCP branch inside the qsa-sm75.patch
    # wiring only triggers for num_requests == 1 with query_len == 8, so
    # two requests keep the bare test env clear of get_dcp_group() while
    # still exercising the tuned (32,4) launch config end to end.
    launch_calls: list[tuple[bool, tuple[int, int]]] = []
    orig_launch = qsa_indexer_mod._decode_kernel_launch

    def spy_launch(dtype, num_heads, head_dim, query_len, tune):
        cfg = orig_launch(dtype, num_heads, head_dim, query_len, tune)
        launch_calls.append((tune, cfg))
        return cfg

    qsa_indexer_mod._decode_kernel_launch = spy_launch
    try:
        torch.manual_seed(4321)
        pages2 = torch.randperm(PTW, dtype=torch.int32, device=DEV)
        k2 = torch.randn((PTW + 8, PAGE, 1, HD), device=DEV, dtype=torch.float16)
        pt2 = pages2.unsqueeze(0).repeat(2, 1)
        visible2 = torch.full((2 * DQL,), VISIBLE, dtype=torch.int32, device=DEV)
        q2 = torch.randn((2 * DQL, NH, HD), device=DEV, dtype=torch.float16)
        bi_tuned = torch.empty((2 * DQL, BLOCK_TOPK), dtype=torch.int32, device=DEV)
        qsa_select_paged_decode(
            q2, k2, pt2, visible2, TOPK, CR, DQL, bi_tuned, tune_sm75=True
        )
        bi_untuned = torch.empty((2 * DQL, BLOCK_TOPK), dtype=torch.int32, device=DEV)
        qsa_select_paged_decode(q2, k2, pt2, visible2, TOPK, CR, DQL, bi_untuned)
    finally:
        qsa_indexer_mod._decode_kernel_launch = orig_launch
    check(
        "tune_sm75=True run routes through _decode_kernel_launch with (32,4)",
        any(tune and cfg == (32, 4) for tune, cfg in launch_calls),
        f"calls={launch_calls}",
    )
    tuned_ov = [
        len(set(bi_tuned[r].tolist()) & set(bi_untuned[r].tolist())) / BLOCK_TOPK
        for r in range(2 * DQL)
    ]
    check(
        "tuned run keeps the same top-K selection as untuned",
        min(tuned_ov) >= 0.99,
        f"per-row overlap={[round(x, 4) for x in tuned_ov]}",
    )

    # ---------- 4. perf ----------
    def timeit(block_n: int, warps: int, iters: int = 50):
        run_kernel(block_n, warps)
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(iters):
            t0 = time.perf_counter()
            run_kernel(block_n, warps)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        return best * 1000

    t_new = timeit(32, 4)
    t_old = timeit(64, 2)
    # The absolute 0.26 ms figure is advisory only (see header): the
    # quiet-card margin was ~4%, so clock/power jitter made a hard absolute
    # gate flaky. The hard gate is the relative speedup, which is what
    # actually pins the tuning against a (64,2) regression.
    note = (
        "within" if t_new <= 0.26 else "EXCEEDS (advisory only; see header note)"
    )
    print(f"tuned path best-of-50 = {t_new:.3f} ms ({note} the 0.26 ms reference)")
    check("speedup >= 2.0x vs (64,2)", (t_old / t_new) >= 2.0, f"old={t_old:.3f} ms ratio={t_old / t_new:.2f}x")

    print()
    print("RESULT:", "ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
