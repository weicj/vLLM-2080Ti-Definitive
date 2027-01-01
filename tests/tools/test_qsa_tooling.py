# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression checks for QSA build tooling and Dockerfile guards."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_build_tool():
    path = ROOT / "tools" / "build_qsa_det_topk.py"
    spec = importlib.util.spec_from_file_location("qsa_build_tool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_tool_resolves_actual_runtime_source() -> None:
    tool = _load_build_tool()
    src = tool.resolve_source(ROOT)
    expected = (
        ROOT / "docker" / "sm75" / "runtime" / "qwen4" / "qsa_det_topk.cu"
    ).resolve()
    assert src == expected
    assert src.is_file()


def test_build_tool_explicit_source_and_missing_error(tmp_path) -> None:
    tool = _load_build_tool()
    fake = tmp_path / "qsa_det_topk.cu"
    fake.write_text("// fake source\n")
    assert tool.resolve_source(ROOT, str(fake)) == fake.resolve()
    with pytest.raises(SystemExit, match="missing source"):
        tool.resolve_source(tmp_path)


def test_build_tool_reports_missing_nvcc_not_missing_source(
    monkeypatch, tmp_path
) -> None:
    tool = _load_build_tool()
    monkeypatch.setattr(tool, "_find_nvcc", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["build_qsa_det_topk.py", "--out-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        tool.main()
    message = str(exc.value)
    assert "nvcc/CUDA toolkit not found" in message
    assert "source resolved OK" in message
    assert "missing source" not in message


def test_dockerfile_has_qsa_indexer_baseline_guard_and_abi_smoke() -> None:
    dockerfile = (ROOT / "docker" / "sm75" / "Dockerfile").read_text()
    runtime = ROOT / "docker" / "sm75" / "runtime" / "qwen4"
    assert "qsa_indexer_det_topk_base.py" in dockerfile
    assert "cmp -s" in dockerfile
    assert "qsa_indexer import + qsa_det_topk ABI smoke OK" in dockerfile
    assert (runtime / "qsa_indexer_det_topk_base.py").is_file()
    assert (runtime / "qsa_indexer_det_topk.py").is_file()


def test_build_sm75_keeps_qsa_paged_deterministic_without_fast_math() -> None:
    build_script = (
        ROOT / "docker" / "sm75" / "runtime" / "qwen4" / "build-sm75.py"
    ).read_text()
    paged = next(
        line for line in build_script.splitlines() if '"qwen4_sm75_qsa_paged"' in line
    )
    indexer = next(
        line for line in build_script.splitlines() if '"qwen4_sm75_qsa_indexer"' in line
    )
    assert '"--use_fast_math"' not in paged
    assert '"--use_fast_math"' in indexer
