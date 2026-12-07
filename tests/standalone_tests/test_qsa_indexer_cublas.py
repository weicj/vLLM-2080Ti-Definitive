#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM75 QSA cuBLAS prefill-indexer gate test.

Gates the shipped patch (qsa-sm75-cublas-prefill-indexer.patch) against the
Triton ``_prefill_logits`` reference on SM75 hardware:

  * accuracy: ``qsa_ops._prefill_logits_cublas`` vs the Triton kernel on the
    valid causal region (fp32 logits max/mean abs diff, Top-512 block-set
    overlap after the same ``_topk``) across the shape matrix
    (4K/35K/100K/499K, batch-2, tail-chunk offsets).
  * dispatch: ``qsa_select_paged_prefill`` routes to the cuBLAS scorer when
    VLLM_SM75_QSA_INDEXER_CUBLAS is on (default), to the Triton kernel when
    it is "0", and falls back to Triton when the cuBLAS scorer raises (one
    warning, cuBLAS disabled for the rest of the run). The selected block
    sets must match the pure-Triton reference.
  * perf: 35K single-layer (one 2176-row chunk) CUDA-event time, cuBLAS
    <= 3.0 ms and >= 2x vs Triton; 100K reported alongside.

Run on SM75 hardware. When multiple GPUs are visible the script re-execs
itself on the first SM75 card. Run alone (no concurrent GPU load) for
stable timing. Exit code 0 = all checks pass (1 = a check failed,
2 = environment guard).

Usage (run inside the target venv, on SM75 hardware):
  python tests/standalone_tests/test_qsa_indexer_cublas.py
"""

import argparse
import inspect
import os
import sys

import torch

from vllm import _custom_ops  # noqa: E402,F401  (registers torch.ops._C.*)
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_ops  # noqa: E402
from vllm.utils.math_utils import round_up  # noqa: E402

NUM_HEADS = 4
HEAD_DIM = 128
COMPRESS_RATIO = 4
TOKEN_TOPK = 2048
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO  # 512
PAGE_SIZE = 512  # test-local compressed-cache page size

SWITCH_ENV = "VLLM_SM75_QSA_INDEXER_CUBLAS"

CRIT_MAX_ABS_DIFF = 5e-2
CRIT_OVERLAP_MEAN = 0.995
# 35K single-layer cuBLAS budget, in ms. _time_fn reports the MEDIAN of
# per-iteration CUDA-event timings over --iters runs (default 10), not the
# mean of a short batch: a single clock spike / GC pause / driver hiccup can
# skew a tight mean, while the median is robust to such outliers and still
# fails genuine slowdowns. With the median the 3.0 ms budget is stable
# run-to-run (the previous 5-iteration mean could jitter across the line).
CRIT_35K_MS = 3.0
CRIT_SPEEDUP = 2.0
# Per-row floor for the dispatch "selection matches Triton reference" checks.
# The upstream topk op (torch.ops._C.persistent_topk; SM75 uses it because
# cooperative_topk needs capability 90) resolves near-boundary ties
# non-deterministically across runs, so two identical Triton runs (the fallback
# case) or cuBLAS-vs-Triton (switch-on) differ by ~1-2% on the worst row
# (observed overlap_min 0.9844-0.9922) while overlap_mean stays ~0.9998. This
# is inherent upstream tie-breaking, NOT a patch bug (patch 1 leaves _topk and
# the topk ops untouched). Guard regressions with the stable mean
# (CRIT_OVERLAP_MEAN) plus a per-row floor loose enough to absorb tie variance
# (observed floor ~0.984) yet far below any real selection failure (a wrong or
# garbage selection drives rows toward ~0).
DISPATCH_OVERLAP_MIN_FLOOR = 0.95

fails: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + ((" | " + detail) if detail else ""))
    if not cond:
        fails.append(name)


def _reexec_on_sm75():
    """Re-exec on the first SM75 card when the default device is not SM75.

    Selection is by CUDA capability (7, 5), not by device name, so any
    SM75 card (2080 Ti / T4 / T10 ...) is accepted."""
    if os.environ.get("QSA_TEST_ON_SM75"):
        return
    targets = []
    for index in range(torch.cuda.device_count()):
        try:
            if torch.cuda.get_device_capability(index) == (7, 5):
                targets.append(index)
        except Exception:
            continue
    if not targets:
        names = []
        for index in range(torch.cuda.device_count()):
            try:
                names.append(torch.cuda.get_device_name(index))
            except Exception:
                names.append("")
        print(f"ERROR: no SM75 (capability (7, 5)) GPU visible; devices={names}", flush=True)
        sys.exit(2)
    target = targets[0]
    if target == 0:
        return  # the default (logical) card is already SM75; no re-exec
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        # The caller already restricted the visible GPUs (e.g. "1,2" or a GPU
        # UUID list), so logical index i maps to the i-th ORIGINAL entry, not
        # to physical index i. Re-exec on that physical id / UUID so the gate
        # lands on the intended SM75 card instead of an arbitrary one.
        entries = [entry.strip() for entry in cvd.split(",") if entry.strip()]
        if len(entries) <= 1:
            return  # a single visible card; nothing to re-select
        os.environ["CUDA_VISIBLE_DEVICES"] = entries[target]
    else:
        # No restriction in place: logical index == physical index.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(target)
    os.environ["QSA_TEST_ON_SM75"] = "1"
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:])


# ----------------------------------------------------------------------------
# Test-case construction (mirrors the real model: 4 heads x 128 fp16,
# compress_ratio 4, token_topk 2048, paged compressed-K cache).
# ----------------------------------------------------------------------------
def build_case(seq_specs, page_size: int = PAGE_SIZE, seed: int = 1234):
    """seq_specs: list of (seq_len, row_start_pos, num_rows) per request."""
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(seed)
    nreq = len(seq_specs)
    rows_total = sum(nr for _, _, nr in seq_specs)
    max_seq = max(seq for seq, _, _ in seq_specs)
    max_visible = max((start + nr) // COMPRESS_RATIO for _, start, nr in seq_specs)

    visible_parts = []
    for _, start, nr in seq_specs:
        positions = torch.arange(start, start + nr, dtype=torch.int64)
        visible_parts.append(
            ((positions + 1) // COMPRESS_RATIO).to(torch.int32)
        )
    visible_blocks = torch.cat(visible_parts).to(device)

    query_start_loc = [0]
    for _, _, nr in seq_specs:
        query_start_loc.append(query_start_loc[-1] + nr)
    query_start_loc = torch.tensor(query_start_loc, dtype=torch.int32, device=device)

    page_table_width = (max_visible + page_size - 1) // page_size
    num_columns = page_table_width * page_size
    n_blocks = page_table_width * nreq
    k_cache = torch.randn(
        n_blocks, page_size, 1, HEAD_DIM, generator=generator, dtype=torch.float16
    ).to(device)
    permutation = torch.randperm(n_blocks, generator=generator)
    page_table = torch.empty(nreq, page_table_width, dtype=torch.int32)
    for request in range(nreq):
        page_table[request] = permutation[
            request * page_table_width : (request + 1) * page_table_width
        ]
    page_table = page_table.to(device)

    q = torch.randn(
        rows_total, NUM_HEADS, HEAD_DIM, generator=generator, dtype=torch.float16
    ).to(device)

    logits_width = min(
        max(64, round_up((max_seq + COMPRESS_RATIO - 1) // COMPRESS_RATIO, 64)),
        num_columns,
    )
    max_query_len = max(nr for _, _, nr in seq_specs)
    return {
        "q": q,
        "k_cache": k_cache,
        "page_table": page_table,
        "query_start_loc": query_start_loc,
        "visible_blocks": visible_blocks,
        "rows_total": rows_total,
        "logits_width": logits_width,
        "max_query_len": max_query_len,
        "num_columns": num_columns,
        "max_seq": max_seq,
    }


def _diff_stats(ref: torch.Tensor, other: torch.Tensor, visible: torch.Tensor):
    """Compare two [nq, width] fp32 logit views on the valid causal region."""
    width = ref.shape[1]
    columns = torch.arange(width, device=ref.device)
    mask = columns[None, :] < visible[:, None].to(torch.int64)
    delta = (ref - other).abs()
    valid = delta[mask]
    finite = bool(torch.isfinite(ref[mask]).all() and torch.isfinite(other[mask]).all())
    return {
        "cells": int(valid.numel()),
        "max_abs_diff": float(valid.max()) if valid.numel() else 0.0,
        "mean_abs_diff": float(valid.mean()) if valid.numel() else 0.0,
        "max_abs_logit": float(ref[mask].abs().max()) if valid.numel() else 0.0,
        "finite": finite,
    }


def _topk_overlap(bi_ref: torch.Tensor, bi_other: torch.Tensor, visible):
    """Per-row Top-512 block-set overlap (padding entries filtered out)."""
    ref_rows = bi_ref.tolist()
    other_rows = bi_other.tolist()
    vis = visible.tolist()
    overlaps = []
    below = 0
    for index, count in enumerate(vis):
        ref_set = {value for value in ref_rows[index] if 0 <= value < count}
        other_set = {value for value in other_rows[index] if 0 <= value < count}
        if not ref_set and not other_set:
            overlap = 1.0
        else:
            overlap = len(ref_set & other_set) / max(1, min(len(ref_set), len(other_set)))
        overlaps.append(overlap)
        if overlap < CRIT_OVERLAP_MEAN:
            below += 1
    return {
        "rows": len(overlaps),
        "overlap_mean": sum(overlaps) / len(overlaps),
        "overlap_min": min(overlaps),
        "rows_below_995": below,
    }


def _run_topk(logits, visible_slice, rows):
    device = logits.device
    block_indices = torch.empty(rows, BLOCK_TOPK, dtype=torch.int32, device=device)
    topk_workspace = torch.empty(
        (qsa_ops._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=device
    )
    qsa_ops._topk(
        logits, visible_slice, TOKEN_TOPK, COMPRESS_RATIO, block_indices, topk_workspace
    )
    return block_indices


def _call(fn, case, workspace, query_offset, num_queries):
    """Positional call matching the target function's signature exactly.

    ``qsa_ops._prefill_logits`` grew a trailing ``tune_sm75`` flag when the
    qsa-sm75 patch chain is applied; tune_sm75=False keeps the shipped
    default SM75 tile config, i.e. the same reference semantics this gate
    was written against. ``qsa_ops._prefill_logits_cublas`` takes the plain
    10-argument signature."""
    args = [
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["query_start_loc"],
        case["visible_blocks"],
        workspace,
        case["max_query_len"],
        case["logits_width"],
        query_offset,
        num_queries,
    ]
    if fn is qsa_ops._prefill_logits and (
        "tune_sm75" in inspect.signature(fn).parameters
    ):
        args.append(False)
    return fn(*args)


# ----------------------------------------------------------------------------
# Accuracy: shipped cuBLAS scorer vs Triton reference.
# ----------------------------------------------------------------------------
def accuracy_section():
    cases = [
        ("4k-full", [(4096, 0, 4096)], {}),
        ("4k-batch2", [(2048, 2048 - 1088, 1088), (2048, 2048 - 1088, 1088)], {}),
        ("35k-full", [(32768, 0, 32768)], {}),
        (
            "35k-batch2",
            [(16384, 16384 - 1088, 1088), (16384, 16384 - 1088, 1088)],
            {},
        ),
        ("100k-tailchunk", [(100000, 100000 - 2176, 2176)], {}),
        (
            "100k-batch2",
            [(50000, 50000 - 1088, 1088), (50000, 50000 - 1088, 1088)],
            {},
        ),
        (
            "499k-tailchunk-offset",
            [(499000, 499000 - 2108, 2108)],
            {"query_offset": 1054, "num_queries": 1000},
        ),
    ]
    agg = {"cells": 0, "sum_abs": 0.0, "max_abs": 0.0, "rows": 0,
           "overlap_weighted": 0.0, "overlap_min": 1.0, "below": 0,
           "errors": []}
    for name, seq_specs, kwargs in cases:
        try:
            case = build_case(seq_specs)
            device = case["q"].device
            rows = case["rows_total"]
            nq = kwargs.get("num_queries", rows)
            query_offset = kwargs.get("query_offset", 0)
            width = case["logits_width"]
            visible_slice = case["visible_blocks"][query_offset : query_offset + nq]

            workspace_ref = torch.full(
                (nq * width,), -777.0, dtype=torch.float32, device=device
            )
            logits_ref = _call(qsa_ops._prefill_logits, case, workspace_ref, query_offset, nq)
            torch.cuda.synchronize()
            bi_ref = _run_topk(logits_ref, visible_slice, nq)

            workspace_cublas = torch.full(
                (nq * width,), -777.0, dtype=torch.float32, device=device
            )
            logits_cublas = _call(
                qsa_ops._prefill_logits_cublas, case, workspace_cublas, query_offset, nq
            )
            torch.cuda.synchronize()
            bi_cublas = _run_topk(logits_cublas, visible_slice, nq)

            stats = _diff_stats(logits_ref, logits_cublas, visible_slice.to(torch.int64))
            overlap = _topk_overlap(bi_ref, bi_cublas, visible_slice)
        except Exception as exc:
            agg["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"[{name}] CASE FAILED: {type(exc).__name__}: {exc}", flush=True)
            continue
        agg["cells"] += stats["cells"]
        agg["sum_abs"] += stats["mean_abs_diff"] * stats["cells"]
        agg["max_abs"] = max(agg["max_abs"], stats["max_abs_diff"])
        agg["rows"] += overlap["rows"]
        agg["overlap_weighted"] += overlap["overlap_mean"] * overlap["rows"]
        agg["overlap_min"] = min(agg["overlap_min"], overlap["overlap_min"])
        agg["below"] += overlap["rows_below_995"]
        print(
            f"[{name}] rows={nq} width={width} "
            f"max_abs_diff={stats['max_abs_diff']:.6f} "
            f"overlap_mean={overlap['overlap_mean']:.6f} "
            f"overlap_min={overlap['overlap_min']:.4f} finite={stats['finite']}",
            flush=True,
        )
    mean_abs = (agg["sum_abs"] / agg["cells"]) if agg["cells"] else float("nan")
    overlap_mean = (agg["overlap_weighted"] / agg["rows"]) if agg["rows"] else float("nan")
    print(
        f"[accuracy] aggregate: cells={agg['cells']} "
        f"max_abs_diff={agg['max_abs']:.6f} mean_abs_diff={mean_abs:.8f} "
        f"overlap_mean={overlap_mean:.6f} overlap_min={agg['overlap_min']:.4f} "
        f"rows_below_995={agg['below']} errors={agg['errors'][:5]}",
        flush=True,
    )
    check("no accuracy case errored", not agg["errors"])
    check(
        f"logits max_abs_diff <= {CRIT_MAX_ABS_DIFF}",
        agg["cells"] > 0 and agg["max_abs"] <= CRIT_MAX_ABS_DIFF,
        f"max={agg['max_abs']:.3e}",
    )
    check(
        f"top-512 overlap mean >= {CRIT_OVERLAP_MEAN}",
        agg["rows"] > 0 and overlap_mean >= CRIT_OVERLAP_MEAN,
        f"mean={overlap_mean:.6f} min={agg['overlap_min']:.4f}",
    )


# ----------------------------------------------------------------------------
# Dispatch: qsa_select_paged_prefill switch on/off/fallback.
# ----------------------------------------------------------------------------
def _prefill_select(case):
    """Run qsa_select_paged_prefill (untuned, TP-sharding off) and return
    the selected block indices."""
    rows = case["rows_total"]
    block_indices = torch.empty(
        (rows, BLOCK_TOPK), dtype=torch.int32, device=case["q"].device
    )
    qsa_ops.qsa_select_paged_prefill(
        case["q"],
        case["k_cache"],
        case["page_table"],
        case["query_start_loc"],
        case["visible_blocks"],
        TOKEN_TOPK,
        COMPRESS_RATIO,
        case["max_query_len"],
        block_indices,
        case["max_seq"],
        tune_sm75=False,
    )
    return block_indices


def _with_env(key, value, fn):
    saved = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value
    try:
        return fn()
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved


def dispatch_section():
    cases = [
        ("4k", [(4096, 0, 4096)]),
        ("8k-batch2", [(4096, 4096 - 512, 512), (4096, 4096 - 512, 512)]),
    ]
    for name, seq_specs in cases:
        case = build_case(seq_specs)
        visible = case["visible_blocks"]
        reference = _with_env(SWITCH_ENV, "0", lambda: _prefill_select(case))

        # 1) switch on (default): the cuBLAS scorer must run, Triton not.
        counts = {"cublas": 0, "triton": 0}
        orig_cublas = qsa_ops._prefill_logits_cublas
        orig_triton = qsa_ops._prefill_logits

        def cublas_spy(*args, **kwargs):
            counts["cublas"] += 1
            return orig_cublas(*args, **kwargs)

        def triton_spy(*args, **kwargs):
            counts["triton"] += 1
            return orig_triton(*args, **kwargs)

        def run_on():
            qsa_ops._prefill_logits_cublas = cublas_spy
            qsa_ops._prefill_logits = triton_spy
            try:
                return _prefill_select(case)
            finally:
                qsa_ops._prefill_logits_cublas = orig_cublas
                qsa_ops._prefill_logits = orig_triton

        try:
            bi_on = _with_env(SWITCH_ENV, None, run_on)
        except Exception as exc:
            bi_on = None
            print(f"[dispatch {name}] switch-on raised: {exc}", flush=True)
        check(
            f"{name}: switch on routes to cuBLAS (no Triton call)",
            bi_on is not None and counts["cublas"] >= 1 and counts["triton"] == 0,
            f"cublas_calls={counts['cublas']} triton_calls={counts['triton']}",
        )
        if bi_on is not None:
            ov = _topk_overlap(reference, bi_on, visible)
            check(
                f"{name}: switch-on selection matches Triton reference",
                ov["overlap_mean"] >= CRIT_OVERLAP_MEAN
                and ov["overlap_min"] >= DISPATCH_OVERLAP_MIN_FLOOR,
                f"overlap_mean={ov['overlap_mean']:.6f} "
                f"overlap_min={ov['overlap_min']:.4f}",
            )

        # 2) switch off: pure Triton, cuBLAS never touched.
        counts["cublas"] = counts["triton"] = 0
        qsa_ops._prefill_logits_cublas = cublas_spy
        qsa_ops._prefill_logits = triton_spy
        try:
            bi_off = _with_env(SWITCH_ENV, "0", lambda: _prefill_select(case))
        finally:
            qsa_ops._prefill_logits_cublas = orig_cublas
            qsa_ops._prefill_logits = orig_triton
        check(
            f"{name}: switch off routes to Triton (no cuBLAS call)",
            counts["cublas"] == 0 and counts["triton"] >= 1,
            f"cublas_calls={counts['cublas']} triton_calls={counts['triton']}",
        )

    # 3) fallback: a raising cuBLAS scorer must fall back to Triton, warn
    #    once, and disable the cuBLAS path for the rest of the run.
    case = build_case([(4096, 0, 4096)])
    visible = case["visible_blocks"]
    reference = _with_env(SWITCH_ENV, "0", lambda: _prefill_select(case))
    orig_cublas = qsa_ops._prefill_logits_cublas
    orig_triton = qsa_ops._prefill_logits
    orig_disabled = qsa_ops._QSA_CUBLAS_DISABLED
    orig_warned = qsa_ops._QSA_CUBLAS_FALLBACK_WARNED

    def cublas_raise(*args, **kwargs):
        raise RuntimeError("injected failure for the gate test")

    counts = {"triton": 0}

    def triton_spy(*args, **kwargs):
        counts["triton"] += 1
        return orig_triton(*args, **kwargs)

    qsa_ops._prefill_logits_cublas = cublas_raise
    qsa_ops._prefill_logits = triton_spy
    try:
        try:
            bi_fb = _with_env(SWITCH_ENV, None, lambda: _prefill_select(case))
        except Exception as exc:
            bi_fb = None
            print(f"[dispatch fallback] raised instead of falling back: {exc}", flush=True)
        check(
            "fallback: raising cuBLAS scorer falls back to Triton",
            bi_fb is not None and counts["triton"] >= 1,
            f"triton_calls={counts['triton']}",
        )
        check(
            "fallback: cuBLAS disabled one-shot after the failure",
            qsa_ops._QSA_CUBLAS_DISABLED is True
            and qsa_ops._QSA_CUBLAS_FALLBACK_WARNED is True,
        )
        if bi_fb is not None:
            ov = _topk_overlap(reference, bi_fb, visible)
            check(
                "fallback: selection matches Triton reference",
                ov["overlap_mean"] >= CRIT_OVERLAP_MEAN
                and ov["overlap_min"] >= DISPATCH_OVERLAP_MIN_FLOOR,
                f"overlap_mean={ov['overlap_mean']:.6f} "
                f"overlap_min={ov['overlap_min']:.4f}",
            )
        # After the one-shot disable the cuBLAS scorer must not be retried.
        calls_after = {"cublas": 0}

        def cublas_counter(*args, **kwargs):
            calls_after["cublas"] += 1
            return orig_cublas(*args, **kwargs)

        qsa_ops._prefill_logits_cublas = cublas_counter
        counts["triton"] = 0
        bi_after = _with_env(SWITCH_ENV, None, lambda: _prefill_select(case))
        check(
            "fallback: disabled cuBLAS path is not retried",
            bi_after is not None and calls_after["cublas"] == 0 and counts["triton"] >= 1,
            f"cublas_calls={calls_after['cublas']} triton_calls={counts['triton']}",
        )
    finally:
        qsa_ops._prefill_logits_cublas = orig_cublas
        qsa_ops._prefill_logits = orig_triton
        qsa_ops._QSA_CUBLAS_DISABLED = orig_disabled
        qsa_ops._QSA_CUBLAS_FALLBACK_WARNED = orig_warned


# ----------------------------------------------------------------------------
# Perf: 35K / 100K single-chunk CUDA-event timing.
# ----------------------------------------------------------------------------
def _time_fn(fn, case, iters):
    device = case["q"].device
    rows = case["rows_total"]
    width = case["logits_width"]
    workspace = torch.empty(rows * width, dtype=torch.float32, device=device)
    _call(fn, case, workspace, 0, rows)  # warmup (also compiles Triton)
    torch.cuda.synchronize()
    # Time each iteration separately and report the MEDIAN, not the mean of
    # the whole batch: a one-off clock spike, GC pause or driver hiccup in a
    # short run skews a tight mean (the 35K budget sits close to the observed
    # median), while the median stays put and still fails genuine slowdowns.
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _call(fn, case, workspace, 0, rows)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    samples.sort()
    mid = len(samples) // 2
    if len(samples) % 2:
        return samples[mid]
    return 0.5 * (samples[mid - 1] + samples[mid])


def perf_section(iters):
    timing_cases = {
        "35k": build_case([(32768, 32768 - 2176, 2176)]),
        "100k": build_case([(100000, 100000 - 2176, 2176)]),
    }
    ms = {}
    for label, case in timing_cases.items():
        t_triton = _time_fn(qsa_ops._prefill_logits, case, iters)
        t_cublas = _time_fn(qsa_ops._prefill_logits_cublas, case, iters)
        speedup = t_triton / t_cublas if t_cublas > 0 else float("inf")
        ms[label] = (t_triton, t_cublas, speedup)
        print(
            f"[timing {label}] triton={t_triton:.4f} ms cublas={t_cublas:.4f} ms "
            f"speedup={speedup:.2f}x",
            flush=True,
        )
    t_triton, t_cublas, speedup = ms["35k"]
    check(
        f"35K cuBLAS single-layer <= {CRIT_35K_MS} ms",
        t_cublas <= CRIT_35K_MS,
        f"cublas={t_cublas:.4f} ms",
    )
    check(
        f"35K speedup >= {CRIT_SPEEDUP}x vs Triton",
        speedup >= CRIT_SPEEDUP,
        f"speedup={speedup:.2f}x",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--skip-dispatch", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()

    _reexec_on_sm75()
    capability = torch.cuda.get_device_capability()
    if capability != (7, 5):
        print(f"ERROR: expected SM75 (7, 5), got {capability}", flush=True)
        sys.exit(2)
    print(
        f"device={torch.cuda.get_device_name()} cap={capability} "
        f"torch={torch.__version__}",
        flush=True,
    )

    if not args.skip_correctness:
        accuracy_section()
    if not args.skip_dispatch:
        dispatch_section()
    if not args.skip_timing:
        perf_section(args.iters)

    print()
    print("RESULT:", "ALL PASS" if not fails else f"FAILURES: {fails}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"RESULT: FAILURES: ['unhandled: {type(exc).__name__}: {exc}']")
        sys.exit(1)
