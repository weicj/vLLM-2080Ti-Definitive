# SPDX-License-Identifier: Apache-2.0
"""CPU-only inventory of Muse W4A8 quality/performance test gaps.

This file does not execute GPU kernels or claim W4A8 weight quality is proven.
It validates the static coverage map produced by
``tools/muse_w4a8_validation_plan.py`` so the remaining GPU gates (fused /
chunked kernels, peer kernel numerics, graph capture, W4A8 vs FP16/BF16
quality) are explicit and machine-checkable.

Run with::

    python3 -B tests/standalone_tests/test_muse_w4a8_quality_gaps.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "tools" / "muse_w4a8_validation_plan.py"
W4A8 = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.py"
CU = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu"
MUSE_FAST = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/muse_fast.py"


def _load_plan():
    spec = importlib.util.spec_from_file_location("muse_w4a8_validation_plan", PLAN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validation_plan_reports_all_gaps():
    plan = _load_plan()
    report = plan.audit()
    gap_ids = [gap["id"] for gap in report["gaps"]]
    assert gap_ids == ["W4A8-G1", "W4A8-G2", "W4A8-G3", "W4A8-G4", "W4A8-G5"], gap_ids
    assert all(cpu["exists"] for cpu in report["cpu_tests"])
    assert all(gpu["exists"] for gpu in report["gpu_tests"])


def test_plan_cpu_evidence_is_present_for_every_gap():
    plan = _load_plan()
    report = plan.audit()
    missing = [
        (gap["id"], item["pattern"])
        for gap in report["gaps"]
        for item in gap["cpu_evidence"]
        if not item["files"]
    ]
    assert not missing, missing


def test_plan_renders_acceptance_metrics():
    plan = _load_plan()
    text = plan.render_text(plan.audit())
    assert "W4A8-G1" in text and "W4A8-G5" in text
    assert "max_abs <= 2e-2" in text
    assert "not a quality proof" in text.lower()


def test_test_files_reference_validation_plan():
    plan = _load_plan()
    report = plan.audit()
    gap_g5 = next(gap for gap in report["gaps"] if gap["id"] == "W4A8-G5")
    assert any(
        "muse_int4_w4a8.py" in f
        for item in gap_g5["cpu_evidence"]
        for f in item["files"]
    )
    source = (ROOT / "tests/standalone_tests/muse_int4_w4a8.py").read_text()
    assert "muse_w4a8_validation_plan" in source


def test_peer_fused_paths_are_guarded_in_source():
    cu_text = CU.read_text()
    assert "VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED" in cu_text
    assert "kPeerFlagTimeoutNs = -1" in cu_text
    py_text = W4A8.read_text()
    assert "_peer_pipeline_allowed" in py_text
    assert "fused_supported" in py_text
    fast_text = MUSE_FAST.read_text()
    assert "_fused_decoder_mlp_chunked" in fast_text
    # Chunked path is present but has no CPU/GPU executable coverage yet.
    assert "chunk_rows" in fast_text


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"Muse W4A8 quality-gap inventory checks passed ({len(tests)} tests)")
