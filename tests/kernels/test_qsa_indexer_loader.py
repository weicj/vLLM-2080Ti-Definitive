# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lazy-import, ABI validation, and fail-fast tests for the QSA indexer loader."""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as qsa_indexer


def _probe(code: str, **env_updates: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.update(env_updates)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def test_import_is_lazy_without_extension(tmp_path) -> None:
    missing = tmp_path / "missing"
    code = (
        "import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as m\n"
        "assert '_qsa_det_topk' not in m.__dict__\n"
        "print('LAZY_IMPORT_OK')\n"
    )
    proc = _probe(code, QSA_DET_TOPK_DIR=str(missing))
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_missing_extension_fails_fast_when_accessed(tmp_path) -> None:
    missing = tmp_path / "missing"
    code = (
        "import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as m\n"
        "try:\n"
        "    m._get_qsa_det_topk()\n"
        "except ImportError as exc:\n"
        "    msg = str(exc)\n"
        "    assert 'required API_VERSION=2' in msg, msg\n"
        "    assert 'not found' in msg, msg\n"
        "    print('FAIL_FAST_LOADER_OK')\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    proc = _probe(code, QSA_DET_TOPK_DIR=str(missing))
    assert proc.returncode == 0, proc.stderr
    assert "FAIL_FAST_LOADER_OK" in proc.stdout


def test_override_directory_is_authoritative(tmp_path, monkeypatch) -> None:
    override = tmp_path / "override"
    override.mkdir()
    monkeypatch.setenv("QSA_DET_TOPK_DIR", str(override))
    assert qsa_indexer._qsa_det_topk_candidates() == [
        override / "qsa_det_topk.so"
    ]
    monkeypatch.delenv("QSA_DET_TOPK_DIR", raising=False)
    candidates = qsa_indexer._qsa_det_topk_candidates()
    assert candidates[0].name == "qsa_det_topk.so"
    assert candidates[0].parent == Path(qsa_indexer.__file__).resolve().parent


def _install_fake_spec(monkeypatch, attrs: dict):
    class FakeLoader:
        def create_module(self, spec):
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            for key, value in attrs.items():
                setattr(module, key, value)

    def fake_spec(name, path):
        return importlib.util.spec_from_loader(
            name, FakeLoader(), origin=str(path)
        )

    monkeypatch.setattr(
        qsa_indexer.importlib.util,
        "spec_from_file_location",
        fake_spec,
    )


@pytest.mark.parametrize(
    "attrs,match",
    [
        (
            {"canonicalize_topk": lambda *args: None},
            "ABI/API mismatch",
        ),
        (
            {
                "canonicalize_topk": lambda *args: None,
                "API_VERSION": 1,
                "API_CONTRACT": "qsa_det_topk.v2",
                "FAILURE_SENTINEL": -1,
                "SUPPORTS_FAILURE_SENTINEL": True,
            },
            "ABI/API mismatch",
        ),
        (
            {
                "canonicalize_topk": lambda *args: None,
                "API_VERSION": 2,
                "API_CONTRACT": "qsa_det_topk.v1-legacy",
                "FAILURE_SENTINEL": -1,
                "SUPPORTS_FAILURE_SENTINEL": True,
            },
            "ABI/API mismatch",
        ),
        (
            {
                "API_VERSION": 2,
                "API_CONTRACT": "qsa_det_topk.v2",
                "FAILURE_SENTINEL": -1,
            },
            "missing callable canonicalize_topk",
        ),
    ],
)
def test_loader_rejects_legacy_or_wrong_abi(
    tmp_path, monkeypatch, attrs, match
) -> None:
    so_path = tmp_path / "qsa_det_topk.so"
    so_path.write_bytes(b"fake")
    monkeypatch.setenv("QSA_DET_TOPK_DIR", str(tmp_path))
    monkeypatch.delitem(sys.modules, "qsa_det_topk", raising=False)
    _install_fake_spec(monkeypatch, attrs)
    with pytest.raises(ImportError, match=match):
        qsa_indexer._load_qsa_det_topk()


def test_loader_accepts_current_abi(tmp_path, monkeypatch) -> None:
    so_path = tmp_path / "qsa_det_topk.so"
    so_path.write_bytes(b"fake")
    monkeypatch.setenv("QSA_DET_TOPK_DIR", str(tmp_path))
    monkeypatch.delitem(sys.modules, "qsa_det_topk", raising=False)
    marker = lambda *args: None  # noqa: E731
    _install_fake_spec(
        monkeypatch,
        {
            "canonicalize_topk": marker,
            "API_VERSION": 2,
            "API_CONTRACT": "qsa_det_topk.v2",
            "FAILURE_SENTINEL": -1,
            "SUPPORTS_FAILURE_SENTINEL": True,
        },
    )
    module = qsa_indexer._load_qsa_det_topk()
    assert module.canonicalize_topk is marker
    monkeypatch.delitem(sys.modules, "qsa_det_topk", raising=False)


def test_require_canonicalizer_default_fail_fast(monkeypatch) -> None:
    def fail():
        raise ImportError("simulated missing extension")

    monkeypatch.setattr(qsa_indexer, "_get_qsa_det_topk", fail)
    monkeypatch.delenv(qsa_indexer._QSA_DET_TOPK_FALLBACK_ENV, raising=False)
    with pytest.raises(ImportError, match="failing fast"):
        qsa_indexer._require_canonicalizer()


def test_explicit_fallback_opt_in_warns_once(monkeypatch) -> None:
    def fail():
        raise ImportError("simulated missing extension")

    messages = []
    monkeypatch.setattr(qsa_indexer, "_get_qsa_det_topk", fail)
    monkeypatch.setenv(qsa_indexer._QSA_DET_TOPK_FALLBACK_ENV, "1")
    monkeypatch.setattr(qsa_indexer, "_fallback_warning_emitted", False)
    monkeypatch.setattr(
        qsa_indexer.logger,
        "warning",
        lambda msg, *args: messages.append(msg % args),
    )
    assert qsa_indexer._require_canonicalizer() is None
    assert qsa_indexer._require_canonicalizer() is None
    assert len(messages) == 1
    assert "DISABLED" in messages[0]
    assert qsa_indexer._QSA_DET_TOPK_FALLBACK_ENV in messages[0]


def test_installed_extension_matches_expected_abi() -> None:
    op = qsa_indexer._get_qsa_det_topk()
    assert callable(op.canonicalize_topk)
    assert op.API_VERSION == 2
    assert op.API_CONTRACT == "qsa_det_topk.v2"
    assert op.FAILURE_SENTINEL == -1
    assert op.SUPPORTS_FAILURE_SENTINEL is True
