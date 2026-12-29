#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit of Muse W4A8 test/quality coverage and GPU validation plan.

This tool does not run GPU work.  It inspects the repository for the CPU tests
and CUDA paths that cover Muse W4A8 weights/projections, lists the known
coverage gaps (fused/chunked kernels, peer kernel numerics, graph capture),
and prints the minimal GPU commands + acceptance metrics that still have to be
executed before the peer/fused changes can be raised for review or release.

Usage::

    python3 tools/muse_w4a8_validation_plan.py            # human summary
    python3 tools/muse_w4a8_validation_plan.py --json     # machine summary
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests" / "standalone_tests"

CPU_TESTS = (
    "test_muse_fractional_q4_cache.py",
    "test_muse_w4a8_scratch.py",
    "test_muse_w4a8_peer_gate.py",
)

GPU_TESTS = (
    "muse_int4_w4a8.py",
    "muse_int4_g32_gqa_mma.py",
    "muse_int4_prefill_segments.py",
    "sm75_wint8.py",
    "sm75_wint8_linear.py",
)

CUDA_SOURCES = (
    ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu",
    ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/norm.cu",
    ROOT / "docker/sm75/runtime/w_int8/wint8.cu",
)

# Each gap: id, title, cpu evidence required (regex over test files), gpu
# command template, acceptance metrics (must stay quantitative and gateable).
GAPS = (
    {
        "id": "W4A8-G1",
        "title": "fused_post_attn_norm_quant / norm_residual_fused numerics",
        "cpu_evidence": [
            r"muse_w4a8_scratch\.py",
            r"run_fused\(|fused_supported",
        ],
        "gpu_command": "python3 tests/standalone_tests/muse_int4_w4a8.py  # plus MODEL profile 512-row path",
        "acceptance": [
            "fused output vs non-fused (kernel + Python residual) max_abs <= 2e-2 fp16, rtol <= 2e-3",
            "residual parity max_abs == 0 for elementwise add (bitwise add in fp16)",
            "no flag timeout; C-side abort/printf absent in stderr",
            "rows 128/256/512/1024/2048; ms/step within 5% of non-fused baseline",
        ],
    },
    {
        "id": "W4A8-G2",
        "title": "_fused_decoder_mlp_chunked per-chunk peer flags",
        "cpu_evidence": [
            r"_fused_decoder_mlp_chunked",
            r"chunk_rows|flags_per_chunk|base_seq",
        ],
        "gpu_command": "python3 tests/standalone_tests/muse_int4_w4a8.py  # rows in {512,1024,2048}",
        "acceptance": [
            "chunked output == full-row output (max_abs <= 2e-2 fp16)",
            "base_seq + c * flags_per_chunk matches peer copy chunk index for every chunk",
            "runs 8 slots/64 flag slots without wrap collision (>= 8 consecutive calls)",
        ],
    },
    {
        "id": "W4A8-G3",
        "title": "TP2 peer kernel numerics (fused/non-fused, copy stream)",
        "cpu_evidence": [
            r"test_muse_w4a8_peer_gate\.py",
            r"_PEER_SLOTS|run_fused|fused_supported",
            r"peer_recv|copy_stream|gemm_pipeline_copy",
        ],
        "gpu_command": "python3 tests/standalone_tests/test_muse_dp_peer.py && MODEL int4_w4a8 TP2 fast (2x2080 Ti, exclusive pair)",
        "acceptance": [
            "peer on vs peer off (NCCL) logits max_abs <= 2e-2 fp16; bitwise not required",
            "rows 128/256/512/1024/2048 match NCCL path within tolerance",
            "seq/bslot wrap after >= 64 chunks produces no flag timeout/cross-talk",
        ],
    },
    {
        "id": "W4A8-G4",
        "title": "CUDA graph capture/replay with workspace isolation",
        "cpu_evidence": [
            r"test_muse_w4a8_scratch\.py",
            r"capture|capturing|is_current_stream_capturing",
        ],
        "gpu_command": "python3 tests/standalone_tests/muse_int4_w4a8.py  # CUDA graph section",
        "acceptance": [
            "capture on stream A, replay after eager growth on stream B; captured output identical to eager",
            "two streams quantize/GEMM interleaved (quantA, quantB, gemmA) with no value corruption",
            "no stale scratch pointer after graph pool teardown",
        ],
    },
    {
        "id": "W4A8-G5",
        "title": "W4A8 vs FP16/BF16 weight-quality control",
        "cpu_evidence": [
            r"test_muse_w4a8_quality_gaps\.py|W4A8.*FP16|BF16",
            r"W4A8-G[1-5]|remaining GPU checks",
        ],
        "gpu_command": "python3 tools/muse_w4a8_validation_plan.py --format-gpu  # then run gate commands",
        "acceptance": [
            "greedy token flip count vs FP16 within documented tier limit (normal: <= 5% fast, <= 20% normal per tier matrix)",
            "same-prefix KL/JS and max |dlogprob| matched (no shortcut via NaN sanitization)",
            "RULER/coding/QA scores reported with N and CI; cannot claim lossless from a subset",
        ],
    },
)


def _test_files() -> dict[str, str]:
    files = {}
    for path in TESTS.glob("*.py"):
        files[path.name] = path.read_text(encoding="utf-8", errors="replace")
    return files


def audit() -> dict:
    files = _test_files()
    gaps = []
    for gap in GAPS:
        evidence = []
        for pattern in gap["cpu_evidence"]:
            hit_files = [
                name for name, text in sorted(files.items()) if re.search(pattern, text)
            ]
            evidence.append({"pattern": pattern, "files": hit_files})
        gaps.append(
            {
                **gap,
                "cpu_evidence": evidence,
                "cpu_covered": all(item["files"] for item in evidence),
            }
        )
    cuda_markers = {}
    for source in CUDA_SOURCES:
        text = source.read_text(encoding="utf-8", errors="replace")
        cuda_markers[str(source.relative_to(ROOT))] = {
            "peer_flag_waits": len(re.findall(r"for \(;;\)", text)),
            "restrict_pointers": len(re.findall(r"__restrict__", text)),
            "has_peer_timeout_guard": "VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED" in text,
        }
    return {
        "root": str(ROOT),
        "cpu_tests": [
            {
                "name": name,
                "exists": (TESTS / name).exists(),
                "command": f"python3 -B tests/standalone_tests/{name}",
            }
            for name in CPU_TESTS
        ],
        "gpu_tests": [
            {
                "name": name,
                "exists": (TESTS / name).exists(),
                "command": f"python3 tests/standalone_tests/{name}",
            }
            for name in GPU_TESTS
        ],
        "cuda_markers": cuda_markers,
        "gaps": gaps,
        "note": (
            "GPU commands are for an exclusive 2x2080 Ti / 2xT10 parity window; "
            "do not run them on shared GPUs.  CPU coverage here is a coverage "
            "inventory, not a quality proof."
        ),
    }


def render_text(report: dict) -> str:
    lines = ["Muse W4A8 validation plan", "=" * 28]
    lines.append("CPU tests:")
    for item in report["cpu_tests"]:
        status = "present" if item["exists"] else "MISSING"
        lines.append(f"  [{status}] {item['name']}: {item['command']}")
    lines.append("GPU tests (exclusive GPU window):")
    for item in report["gpu_tests"]:
        status = "present" if item["exists"] else "MISSING"
        lines.append(f"  [{status}] {item['name']}: {item['command']}")
    lines.append("CUDA markers:")
    for path, marker in report["cuda_markers"].items():
        lines.append(
            f"  {path}: waits={marker['peer_flag_waits']} "
            f"restrict={marker['restrict_pointers']} "
            f"peer_guard={marker['has_peer_timeout_guard']}"
        )
    lines.append("Gaps:")
    for gap in report["gaps"]:
        covered = "CPU evidence present" if gap["cpu_covered"] else "CPU evidence missing"
        lines.append(f"  {gap['id']} {gap['title']} [{covered}]")
        lines.append(f"    GPU: {gap['gpu_command']}")
        for metric in gap["acceptance"]:
            lines.append(f"    - {metric}")
        for item in gap["cpu_evidence"]:
            if not item["files"]:
                lines.append(f"    MISSING CPU PATTERN: {item['pattern']}")
    lines.append(report["note"])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument(
        "--format-gpu",
        action="store_true",
        help="print GPU commands + acceptance metrics only",
    )
    args = parser.parse_args()
    report = audit()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.format_gpu:
        for gap in report["gaps"]:
            print(f"[{gap['id']}] {gap['title']}")
            print(f"  GPU: {gap['gpu_command']}")
            for metric in gap["acceptance"]:
                print(f"  - {metric}")
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
