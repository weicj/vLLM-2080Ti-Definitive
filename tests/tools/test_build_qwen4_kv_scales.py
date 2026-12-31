# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for tools/build_qwen4_kv_scales.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "build_qwen4_kv_scales.py"
SCALE_MODULE = ROOT / "docker" / "sm75" / "runtime" / "qwen4" / "nvidia" / "qsa_kv_scale.py"
LAYER3 = "language_model.model.layers.3.self_attn.attn"
LAYER7 = "language_model.model.layers.7.self_attn.attn"


def _load_scale_module():
    spec = importlib.util.spec_from_file_location("qsa_kv_scale_builder_test", SCALE_MODULE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _raw(layers: int = 2) -> dict:
    return {
        "schema": "qwen4_kv_amax_v1",
        "kv_cache_dtype": "fp8_e4m3",
        "tp_world_size": 4,
        "layers": {
            name: {
                "k_amax": 7.5 + i,
                "v_amax": 8.0 + 2 * i,
                "tokens_seen": 100 + i,
                "tp_world_size": 4,
            }
            for i, name in enumerate((LAYER3, LAYER7)[:layers])
        },
    }


def _run(tmp_path: Path, raw, *extra: str, layers: int = 2) -> subprocess.CompletedProcess[str]:
    raw_path = tmp_path / "raw.json"
    if isinstance(raw, str):
        raw_path.write_text(raw)
    else:
        raw_path.write_text(json.dumps(raw))
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--raw", str(raw_path),
            "--out", str(tmp_path / "scales.json"),
            "--expected-layers", str(layers),
            "--expected-tp-world", "4",
            *extra,
        ],
        capture_output=True,
        text=True,
    )


def test_build_scales_roundtrip_and_runtime_loader(tmp_path) -> None:
    manifest = tmp_path / "prompts.jsonl"
    manifest.write_text('{"id":"calib-1","text":"hello"}\n')
    raw = _raw()
    proc = _run(
        tmp_path, raw,
        "--model", "Qwen4-test",
        "--calibration-manifest", str(manifest),
        "--headroom", "1.02",
    )
    assert proc.returncode == 0, proc.stderr
    assert "KV_SCALES_BUILT" in proc.stdout

    out_path = tmp_path / "scales.json"
    payload = json.loads(out_path.read_text())
    assert payload["schema"] == "qwen4_fp8_kv_scales_v1"
    assert payload["kv_cache_dtype"] == "fp8"
    assert payload["expected_layers"] == 2
    assert payload["tp_world_size"] == 4
    assert payload["model"] == "Qwen4-test"
    assert payload["headroom"] == 1.02
    assert payload["raw_amax_sha256"] == hashlib.sha256(
        (tmp_path / "raw.json").read_bytes()
    ).hexdigest()
    assert payload["calibration_manifest_sha256"] == hashlib.sha256(
        manifest.read_bytes()
    ).hexdigest()
    for name, entry in raw["layers"].items():
        built = payload["layers"][name]
        assert built["k_amax"] == entry["k_amax"]
        assert built["v_amax"] == entry["v_amax"]
        assert built["tokens_seen"] == entry["tokens_seen"]
        assert built["k_scale"] == pytest.approx(entry["k_amax"] * 1.02 / 448.0)
        assert built["v_scale"] == pytest.approx(entry["v_amax"] * 1.02 / 448.0)
        assert math.isfinite(built["k_scale"]) and built["k_scale"] > 0
        assert math.isfinite(built["v_scale"]) and built["v_scale"] > 0

    mod = _load_scale_module()
    tables = mod.load_scale_file(str(out_path), expect_layers=2)
    assert set(tables) == {LAYER3, LAYER7}
    assert tables[LAYER3] == pytest.approx(
        (raw["layers"][LAYER3]["k_amax"] * 1.02 / 448.0,
         raw["layers"][LAYER3]["v_amax"] * 1.02 / 448.0)
    )


@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda r: r.update(schema="wrong"), "schema="),
        (lambda r: r.update(kv_cache_dtype="float16"), "kv_cache_dtype="),
        (lambda r: r.update(tp_world_size=2), "tp_world_size=2"),
        (lambda r: r["layers"].pop(LAYER7), "has 1 layers, expected 2"),
        (lambda r: r["layers"][LAYER3].update(k_amax=0.0), "k_amax"),
        (lambda r: r["layers"][LAYER3].update(v_amax=float("nan")), "v_amax"),
        (lambda r: r["layers"][LAYER3].update(v_amax=float("inf")), "v_amax"),
        (lambda r: r["layers"][LAYER3].update(tokens_seen=-1), "tokens_seen"),
        (lambda r: r["layers"][LAYER3].update(tp_world_size=2), "tp_world_size=2"),
        (lambda r: r["layers"][LAYER3].update(k_amax="1.0"), "k_amax"),
    ],
)
def test_build_scales_rejects_invalid_raw(tmp_path, mutate, needle) -> None:
    raw = _raw()
    mutate(raw)
    proc = _run(tmp_path, raw)
    assert proc.returncode != 0
    assert needle in proc.stderr
    assert not (tmp_path / "scales.json").exists()


def test_build_scales_rejects_bad_headroom_and_json(tmp_path) -> None:
    proc = _run(tmp_path, _raw(), "--headroom", "0.9")
    assert proc.returncode != 0 and "headroom" in proc.stderr
    proc = _run(tmp_path, "{not json")
    assert proc.returncode != 0 and "not valid JSON" in proc.stderr
    proc = _run(tmp_path, _raw(), "--calibration-manifest", str(tmp_path / "missing.jsonl"))
    assert proc.returncode != 0 and "calibration manifest" in proc.stderr


def test_build_flash_next_12_layer_tp8_scales(tmp_path) -> None:
    layers = [
        f"language_model.model.layers.{3 + 4 * i}.self_attn.attn"
        for i in range(12)
    ]
    raw = {
        "schema": "qwen4_kv_amax_v1",
        "kv_cache_dtype": "fp8_e4m3",
        "tp_world_size": 8,
        "layers": {
            name: {
                "k_amax": 6.0 + i,
                "v_amax": 9.0 + i,
                "tokens_seen": 87207,
                "tp_world_size": 8,
            }
            for i, name in enumerate(layers)
        },
    }
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps(raw))
    out_path = tmp_path / "scales.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--raw", str(raw_path),
            "--out", str(out_path),
            "--expected-layers", "12",
            "--expected-tp-world", "8",
            "--model", "Qwen3.8-Flash-Next-NVFP4-NVIDIA",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_path.read_text())
    assert payload["expected_layers"] == 12
    assert payload["tp_world_size"] == 8
    assert set(payload["layers"]) == set(layers)
    mod = _load_scale_module()
    tables = mod.load_scale_file(str(out_path), expect_layers=12)
    assert set(tables) == set(layers)
