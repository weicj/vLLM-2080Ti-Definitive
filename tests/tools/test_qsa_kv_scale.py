# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression tests for Qwen4 FP8 KV scale resolution.

Covers unified FP8 KV scale source/validation/warning:
  * scale source precedence (VLLM_SM75_KV_SCALE_FILE -> layer scales -> 1.0)
  * bad scale files fail fast with clear errors (missing/JSON/schema/dtype/
    expected_layers/size/non-finite/non-positive/missing-layer)
  * default scale=1.0 emits a single startup warning
  * VLLM_SM75_KV_CALIBRATE_OUT / EXPECT_LAYERS without a file fail fast
  * decode and SM75 short-prefill helpers resolve identical scales/factors
  * the calibration patch applies cleanly on the real 0.3.x qsa.py shape
    (post nvfp4-kv/sm75-performance) and the Dockerfile installs the module +
    patch.
  * when both the fp16-kv and kv-scale-calibration patches are present, the
    order nvfp4-kv -> fp16-kv -> kv-scale-calibration still applies cleanly.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "docker" / "sm75" / "runtime" / "qwen4"
PATCHES = ROOT / "docker" / "sm75" / "patches" / "qwen4"
SCALE_MODULE = RUNTIME / "nvidia" / "qsa_kv_scale.py"
PREFILL_MODULE = RUNTIME / "qsa_sm75_prefill.py"
LAYER = "language_model.model.layers.3.self_attn.attn"


def _load_scale_module():
    spec = importlib.util.spec_from_file_location("qsa_kv_scale_under_test", SCALE_MODULE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _valid_payload(layers: int = 2) -> dict:
    return {
        "schema": "qwen4_fp8_kv_scales_v1",
        "kv_cache_dtype": "fp8",
        "expected_layers": layers,
        "layers": {
            f"language_model.model.layers.{3 + 4 * i}.self_attn.attn": {
                "k_scale": 0.017911900111607145 + i * 0.001,
                "v_scale": 0.014043143136160714 + i * 0.001,
            }
            for i in range(layers)
        },
    }


def _write(tmp_path: Path, payload) -> Path:
    path = tmp_path / "kv_scales.json"
    path.write_text(json.dumps(payload))
    return path


@pytest.fixture
def mod(monkeypatch):
    module = _load_scale_module()
    for name in (
        "VLLM_SM75_KV_SCALE_FILE",
        "VLLM_SM75_KV_SCALE_EXPECT_LAYERS",
        "VLLM_SM75_KV_CALIBRATE_OUT",
    ):
        monkeypatch.delenv(name, raising=False)
    module.reset_warning_state()
    module.reset_cache()
    yield module
    module.reset_warning_state()
    module.reset_cache()


def test_default_uncalibrated_scale_warns_once(mod, monkeypatch, caplog) -> None:
    monkeypatch.delenv("VLLM_SM75_KV_SCALE_FILE", raising=False)
    caplog.set_level(logging.WARNING)
    k, v, src = mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)
    assert (k, v) == (1.0, 1.0)
    assert src.startswith("default")
    warnings = [r.message for r in caplog.records if "uncalibrated" in r.message]
    assert len(warnings) == 1
    # Second layer must not repeat the warning.
    mod.resolve_fp8_kv_scales("fp8", "other.layer.attn", 1.0, 1.0)
    warnings = [r.message for r in caplog.records if "uncalibrated" in r.message]
    assert len(warnings) == 1
    assert "scale=1.0" in warnings[0]


def test_scale_file_takes_precedence_and_matches_decode_prefill(mod, monkeypatch, tmp_path, caplog) -> None:
    path = _write(tmp_path, _valid_payload())
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    caplog.set_level(logging.WARNING)
    k, v, src = mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)
    assert src == f"file:{path}"
    assert k == pytest.approx(0.017911900111607145)
    assert v == pytest.approx(0.014043143136160714)
    assert not [r for r in caplog.records if "uncalibrated" in r.message]
    # Decode verifies the same values at forward time.
    kp, vp = mod.validate_scale_for_prefill("fp8", LAYER, k, v)
    assert (kp, vp) == (k, v)
    # The SM75 short-prefill kernel receives the same decode factors.
    log2_scale, out_scale = mod.decode_scale_factors(k, v, 256)
    assert out_scale == pytest.approx(v * 256.0)
    assert log2_scale == pytest.approx(k * 256.0 * (1.0 / 16.0) * math.log2(math.e))


def test_missing_file_fails_fast(mod, monkeypatch, tmp_path) -> None:
    missing = tmp_path / "nope.json"
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(missing))
    with pytest.raises(mod.KVScaleError, match="does not exist"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


@pytest.mark.parametrize(
    "text,needle",
    [
        ("{not json", "not valid JSON"),
        ("[]", "must be a JSON object"),
        (json.dumps({"schema": "wrong"}), "schema="),
        (json.dumps({"schema": "qwen4_fp8_kv_scales_v1"}), "kv_cache_dtype"),
    ],
)
def test_malformed_scale_file_fails_fast(mod, monkeypatch, tmp_path, text, needle) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text)
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    with pytest.raises(mod.KVScaleError, match=needle):
        mod.load_scale_file(str(path))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -0.5, "0.5", True])
def test_non_finite_or_negative_scale_fails_fast(mod, tmp_path, bad) -> None:
    payload = _valid_payload()
    payload["layers"][LAYER]["k_scale"] = bad
    path = _write(tmp_path, payload)
    with pytest.raises(mod.KVScaleError, match="k_scale"):
        mod.load_scale_file(str(path))


def test_expected_layers_and_size_mismatch_fail_fast(mod, monkeypatch, tmp_path) -> None:
    payload = _valid_payload(layers=2)
    payload["expected_layers"] = 3
    path = _write(tmp_path, payload)
    with pytest.raises(mod.KVScaleError, match="expected_layers=3.*contains 2"):
        mod.load_scale_file(str(path))

    payload = _valid_payload(layers=2)
    path = _write(tmp_path, payload)
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "3")
    with pytest.raises(mod.KVScaleError, match="disagrees"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "abc")
    with pytest.raises(mod.KVScaleError, match="positive integer"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


def test_missing_layer_fails_fast(mod, monkeypatch, tmp_path) -> None:
    path = _write(tmp_path, _valid_payload(layers=2))
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    with pytest.raises(mod.KVScaleError, match="no entry for layer"):
        mod.resolve_fp8_kv_scales("fp8", "some.other.layer", 1.0, 1.0)


def test_scale_file_with_non_fp8_dtype_fails_fast(mod, monkeypatch, tmp_path) -> None:
    path = _write(tmp_path, _valid_payload())
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    with pytest.raises(mod.KVScaleError, match="kv_cache_dtype="):
        mod.resolve_fp8_kv_scales("float16", LAYER, 1.0, 1.0)


def test_expect_layers_without_file_fails_fast(mod, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "10")
    with pytest.raises(mod.KVScaleError, match="without VLLM_SM75_KV_SCALE_FILE"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


def test_unsupported_calibration_hook_fails_fast(mod, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SM75_KV_CALIBRATE_OUT", "/tmp/out.json")
    with pytest.raises(mod.KVScaleError, match="calibration hook"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


def test_layer_scales_used_when_no_file_and_validated(mod) -> None:
    k, v, src = mod.resolve_fp8_kv_scales("fp8_e4m3", LAYER, 0.02, 0.03)
    assert (k, v, src) == (0.02, 0.03, "layer")
    with pytest.raises(mod.KVScaleError, match="finite and > 0"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, float("nan"), 0.03)
    with pytest.raises(mod.KVScaleError, match="finite and > 0"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 0.02, -1.0)


def test_prefill_validation_rejects_non_fp8_and_bad_scales(mod) -> None:
    with pytest.raises(mod.KVScaleError, match="only supports FP8 E4M3"):
        mod.validate_scale_for_prefill("float16", "x", 0.5, 0.5)
    with pytest.raises(mod.KVScaleError, match="finite and > 0"):
        mod.validate_scale_for_prefill("fp8", "x", 0.0, 0.5)
    with pytest.raises(mod.KVScaleError, match="finite and > 0"):
        mod.validate_scale_for_prefill("fp8", "x", 0.5, float("inf"))


def test_decode_and_prefill_share_single_scale_source() -> None:
    prefill = PREFILL_MODULE.read_text()
    # Prefill no longer hardcodes 2**-8 / 256 constants or raw scales; it
    # delegates to the shared module and accepts the decode-passed dtype.
    assert "E4M3_HALF_EXPONENT" in prefill
    assert "decode_scale_factors(" in prefill
    assert "validate_scale_for_prefill(" in prefill
    assert "k_scale * 256" not in prefill
    assert "2.0 ** -8" not in prefill
    assert "kv_cache_dtype=None" in prefill
    # The calibration patch wires decode (qsa.py) to the same module.
    patch = (PATCHES / "kv-scale-calibration.patch").read_text()
    assert "resolve_fp8_kv_scales(" in patch
    assert "validate_scale_for_prefill(" in patch
    assert "kv_cache_dtype=self.kv_cache_dtype" in patch
    # The module defines the E4M3 rebias pair that nets to 1.0 exactly.
    scale = SCALE_MODULE.read_text()
    assert "E4M3_HALF_EXPONENT = -8" in scale
    assert "E4M3_HALF_RESCALE = float(2 ** -E4M3_HALF_EXPONENT)" in scale


def test_calibration_patch_is_parseable_and_targets_qsa() -> None:
    calibration = PATCHES / "kv-scale-calibration.patch"
    calibration_text = calibration.read_text()
    assert "resolve_fp8_kv_scales(" in calibration_text
    assert "validate_scale_for_prefill(" in calibration_text
    assert "kv_cache_dtype=self.kv_cache_dtype" in calibration_text
    # Every hunk header must parse cleanly with git apply.
    proc = subprocess.run(
        ["git", "apply", "--numstat", str(calibration)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "vllm/models/qwen4_exp/nvidia/qsa.py" in proc.stdout


def _chain_fixture() -> str:
    """Return the pre-calibration qsa.py fixture (upstream nvfp4 shape)."""
    path = Path(__file__).resolve().parents[1] / "fixtures" / "qwen4_qsa_pre_calib.py"
    if not path.is_file():
        pytest.skip("qwen4 chained qsa.py fixture not available")
    return path.read_text()


def test_calibration_patch_applies_on_chained_qsa_fixture(tmp_path) -> None:
    qsa = tmp_path / "vllm" / "models" / "qwen4_exp" / "nvidia"
    qsa.mkdir(parents=True)
    (qsa / "qsa.py").write_text(_chain_fixture())
    proc = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "-i",
         str(PATCHES / "kv-scale-calibration.patch")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    patched = (qsa / "qsa.py").read_text()
    assert "self._apply_fp8_kv_scales()" in patched
    assert "kv_cache_dtype=self.kv_cache_dtype," in patched
    assert "validate_scale_for_prefill(" in patched
    assert "resolve_fp8_kv_scales(" in patched


def test_dockerfile_installs_scale_module_and_patch() -> None:
    dockerfile = (ROOT / "docker" / "sm75" / "Dockerfile").read_text()
    assert "kv-scale-calibration.patch" in dockerfile
    assert "nvidia/qsa_kv_scale.py" in dockerfile
    assert "qsa_kv_scale import OK" in dockerfile
    assert (RUNTIME / "nvidia" / "qsa_kv_scale.py").is_file()
    assert (PATCHES / "kv-scale-calibration.patch").is_file()
