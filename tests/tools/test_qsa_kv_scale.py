# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only regression tests for Qwen4 FP8 KV scale resolution.

Covers unified FP8 KV scale source/validation/warning:
  * scale source precedence (VLLM_SM75_KV_SCALE_FILE -> layer scales -> 1.0)
  * bad scale files fail fast with clear errors (missing/JSON/schema/dtype/
    expected_layers/size/non-finite/non-positive/missing-layer)
  * default scale=1.0 emits a single startup warning
  * calibration collector mode (VLLM_SM75_KV_CALIBRATE_OUT) is opt-in,
    FP8-only, mutually exclusive with VLLM_SM75_KV_SCALE_FILE, and writes the
    validated qwen4_kv_amax_v1 raw file
  * EXPECT_LAYERS without a file fails fast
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
DEFAULT_SCALE_ASSET = RUNTIME / "kv_scales" / "qwen4-35b-a3b-nvfp4-radixark.json"
SCALE_MANIFEST = RUNTIME / "kv_scales" / "manifest.json"
SCALE_DIR = RUNTIME / "kv_scales"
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
    module.reset_calibration_state()
    yield module
    module.reset_warning_state()
    module.reset_cache()
    module.reset_calibration_state()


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


def test_duplicate_scale_layer_fails_fast(mod, tmp_path) -> None:
    payload = _valid_payload(layers=1)
    entry = json.dumps(payload["layers"][LAYER])
    text = (
        '{"schema": "qwen4_fp8_kv_scales_v1", '
        '"kv_cache_dtype": "fp8", "expected_layers": 1, "layers": {'
        f'"{LAYER}": {entry}, "{LAYER}": {entry}'
        "}}"
    )
    path = tmp_path / "duplicate.json"
    path.write_text(text)
    with pytest.raises(mod.KVScaleError, match="duplicate JSON key"):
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


def test_missing_mtp_layer_uses_layer_fallback(mod, monkeypatch, tmp_path, caplog) -> None:
    path = _write(tmp_path, _valid_payload(layers=2))
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    caplog.set_level(logging.WARNING)
    k, v, src = mod.resolve_fp8_kv_scales("fp8", "mtp.layers.40.self_attn.attn", 1.0, 1.0)
    assert (k, v, src) == (1.0, 1.0, "default(uncalibrated scale=1.0)")
    warnings = [r.message for r in caplog.records if "auxiliary MTP layer" in r.message]
    assert len(warnings) == 1
    # A missing main-model layer must still fail fast.
    with pytest.raises(mod.KVScaleError, match="no entry for layer"):
        mod.resolve_fp8_kv_scales("fp8", "language_model.model.layers.99.self_attn.attn", 1.0, 1.0)


def test_scale_file_with_non_fp8_dtype_fails_fast(mod, monkeypatch, tmp_path) -> None:
    path = _write(tmp_path, _valid_payload())
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(path))
    with pytest.raises(mod.KVScaleError, match="kv_cache_dtype="):
        mod.resolve_fp8_kv_scales("float16", LAYER, 1.0, 1.0)


def test_expect_layers_without_file_fails_fast(mod, monkeypatch) -> None:
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "10")
    with pytest.raises(mod.KVScaleError, match="without VLLM_SM75_KV_SCALE_FILE"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


def test_calibration_mode_is_opt_in_fp8_only(mod, monkeypatch, tmp_path, caplog) -> None:
    out = tmp_path / "raw.json"
    monkeypatch.setenv("VLLM_SM75_KV_CALIBRATE_OUT", str(out))
    caplog.set_level(logging.WARNING)
    k, v, src = mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)
    assert (k, v) == (1.0, 1.0)
    assert src.startswith("calibration")
    assert mod.get_scale_source() == f"calibration:{out}"
    warnings = [r.message for r in caplog.records if "calibration is active" in r.message]
    assert len(warnings) == 1
    mod.resolve_fp8_kv_scales("fp8_e4m3", "other.layer.attn", 1.0, 1.0)
    warnings = [r.message for r in caplog.records if "calibration is active" in r.message]
    assert len(warnings) == 1
    with pytest.raises(mod.KVScaleError, match="only applies to fp8/fp8_e4m3"):
        mod.resolve_fp8_kv_scales("float16", LAYER, 1.0, 1.0)
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", "10")
    with pytest.raises(mod.KVScaleError, match="only valid with VLLM_SM75_KV_SCALE_FILE"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)


def test_calibration_mode_and_scale_file_are_mutually_exclusive(
    mod, monkeypatch, tmp_path
) -> None:
    scale = _write(tmp_path, _valid_payload())
    monkeypatch.setenv("VLLM_SM75_KV_SCALE_FILE", str(scale))
    monkeypatch.setenv("VLLM_SM75_KV_CALIBRATE_OUT", str(tmp_path / "raw.json"))
    with pytest.raises(mod.KVScaleError, match="mutually exclusive"):
        mod.resolve_fp8_kv_scales("fp8", LAYER, 1.0, 1.0)
    with pytest.raises(mod.KVScaleError, match="mutually exclusive"):
        mod.get_scale_source()


def test_record_kv_calibration_amax_merges_and_writes(mod, tmp_path) -> None:
    out = tmp_path / "nested" / "raw.json"
    other_layer = "language_model.model.layers.7.self_attn.attn"
    mod.record_kv_calibration_amax(
        LAYER, 1.5, 2.5, 10, 4, rank=0, out_path=str(out)
    )
    first = json.loads(out.read_text())
    assert first["schema"] == "qwen4_kv_amax_v1"
    assert first["kv_cache_dtype"] == "fp8_e4m3"
    assert first["tp_world_size"] == 4
    assert first["layers"][LAYER] == {
        "k_amax": 1.5,
        "v_amax": 2.5,
        "tokens_seen": 10,
        "tp_world_size": 4,
    }
    mod.record_kv_calibration_amax(
        LAYER, 1.0, 4.0, 5, 4, rank=0, out_path=str(out)
    )
    mod.record_kv_calibration_amax(
        other_layer, 0.5, 0.75, 7, 4, rank=1, out_path=str(out)
    )
    second = json.loads(out.read_text())
    assert second["layers"][LAYER] == {
        "k_amax": 1.5,
        "v_amax": 4.0,
        "tokens_seen": 15,
        "tp_world_size": 4,
    }
    # Non-zero ranks merge local state without rewriting rank-0's file.
    assert other_layer not in second["layers"]
    assert not list(out.parent.glob("*.tmp.*"))


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        ({"layer_name": "", "k_amax": 1.0, "v_amax": 1.0}, "layer name"),
        ({"layer_name": LAYER, "k_amax": float("nan"), "v_amax": 1.0}, "k_amax"),
        ({"layer_name": LAYER, "k_amax": 1.0, "v_amax": -1.0}, "v_amax"),
        ({"layer_name": LAYER, "k_amax": 1.0, "v_amax": 1.0, "tokens_seen": -1}, "tokens_seen"),
        ({"layer_name": LAYER, "k_amax": 1.0, "v_amax": 1.0, "tp_world_size": 0}, "tp_world_size"),
        ({"layer_name": LAYER, "k_amax": 1.0, "v_amax": 1.0, "rank": 4}, "rank"),
    ],
)
def test_record_kv_calibration_amax_rejects_invalid_samples(mod, tmp_path, kwargs, needle) -> None:
    base = {
        "layer_name": LAYER,
        "k_amax": 1.0,
        "v_amax": 1.0,
        "tokens_seen": 1,
        "tp_world_size": 4,
        "rank": 0,
        "out_path": str(tmp_path / "raw.json"),
    }
    base.update(kwargs)
    with pytest.raises(mod.KVScaleError, match=needle):
        mod.record_kv_calibration_amax(**base)


def test_record_kv_calibration_amax_rejects_tp_world_change(mod, tmp_path) -> None:
    out = tmp_path / "raw.json"
    mod.record_kv_calibration_amax(LAYER, 1.0, 1.0, 1, 4, out_path=str(out))
    with pytest.raises(mod.KVScaleError, match="TP world changed"):
        mod.record_kv_calibration_amax(LAYER, 2.0, 2.0, 1, 2, out_path=str(out))


def test_calibration_rejects_fused_prepare_path(mod, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VLLM_SM75_KV_CALIBRATE_OUT", str(tmp_path / "raw.json"))
    with pytest.raises(mod.KVScaleError, match="fused QSA prepare"):
        mod.validate_calibration_prepare_path(LAYER, "fp8", True)
    # Non-fused SM75 FP8 path and non-FP8 caches are unaffected.
    mod.validate_calibration_prepare_path(LAYER, "fp8", False)
    mod.validate_calibration_prepare_path(LAYER, "float16", True)
    monkeypatch.delenv("VLLM_SM75_KV_CALIBRATE_OUT", raising=False)
    mod.validate_calibration_prepare_path(LAYER, "fp8", True)


def test_calibration_rejects_pp_or_dp_topology(mod, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VLLM_SM75_KV_CALIBRATE_OUT", str(tmp_path / "raw.json"))
    mod.validate_calibration_topology(1, 1)
    with pytest.raises(mod.KVScaleError, match=r"requires PP=1 and DP=1"):
        mod.validate_calibration_topology(2, 1)
    with pytest.raises(mod.KVScaleError, match=r"requires PP=1 and DP=1"):
        mod.validate_calibration_topology(1, 2)
    with pytest.raises(mod.KVScaleError, match="pp_world_size"):
        mod.validate_calibration_topology(0, 1)
    with pytest.raises(mod.KVScaleError, match="dp_world_size"):
        mod.validate_calibration_topology(1, 0)
    monkeypatch.delenv("VLLM_SM75_KV_CALIBRATE_OUT")
    mod.validate_calibration_topology(4, 2)


def test_record_kv_calibration_is_noop_without_env(mod, monkeypatch) -> None:
    # No torch is imported when calibration is disabled.
    monkeypatch.delenv("VLLM_SM75_KV_CALIBRATE_OUT", raising=False)
    mod.record_kv_calibration(LAYER, object(), object(), "fp8")
    mod.record_kv_calibration(LAYER, object(), object(), "float16")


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
    # The collector is wired into the KV write path and never imports torch
    # at module import time.
    assert "record_kv_calibration(" in patch
    assert "from .qsa_kv_scale import record_kv_calibration" in patch
    assert "validate_calibration_prepare_path(" in patch
    assert "import torch" in scale
    assert scale.count("import torch") == 1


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
    compile(patched, "qsa.py", "exec")
    assert "self._apply_fp8_kv_scales()" in patched
    assert "kv_cache_dtype=self.kv_cache_dtype," in patched
    assert "validate_scale_for_prefill(" in patched
    assert "resolve_fp8_kv_scales(" in patched
    assert "record_kv_calibration(" in patched
    assert "self._record_kv_calibration = None" in patched
    assert "if self._record_kv_calibration is not None:" in patched
    assert "self._kv_calibrate = bool(" in patched
    assert "validate_calibration_prepare_path(" in patched
    # Validation is done once at load time and once in the SM75 prefill
    # helper, not on every QSA forward call.
    assert patched.count("validate_scale_for_prefill(") == 1
    process_start = patched.index("def process_weights_after_loading")
    process_end = patched.index("def load_weights", process_start)
    assert "validate_scale_for_prefill(" in patched[process_start:process_end]
    assert "VLLM_SM75_KV_CALIBRATE_OUT" not in patched[
        patched.index("def _run_qsa("):process_start
    ]


def test_fp16_then_calibration_patch_apply_in_dockerfile_order(tmp_path) -> None:
    qsa = tmp_path / "vllm" / "models" / "qwen4_exp" / "nvidia"
    qsa.mkdir(parents=True)
    (qsa / "qsa.py").write_text(_chain_fixture())
    for name in ("fp16-kv.patch", "kv-scale-calibration.patch"):
        proc = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "--fuzz=0", "-i",
             str(PATCHES / name)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, name + ": " + proc.stdout + proc.stderr
    patched = (qsa / "qsa.py").read_text()
    assert '"float16"' in patched and '"fp16"' in patched
    assert "record_kv_calibration(" in patched
    assert "self._apply_fp8_kv_scales()" in patched
    assert "if self._record_kv_calibration is not None:" in patched


def test_decode_scale_factors_skip_redundant_validation(mod, monkeypatch) -> None:
    expected = mod.decode_scale_factors(0.0179, 0.0140, 256)

    def fail(*args, **kwargs):
        raise AssertionError("scale revalidated")

    monkeypatch.setattr(mod, "_validate_scale", fail)
    assert mod.decode_scale_factors(
        0.0179, 0.0140, 256, validate=False
    ) == expected
    with pytest.raises(AssertionError, match="scale revalidated"):
        mod.decode_scale_factors(0.0179, 0.0140, 256)


def test_dockerfile_installs_scale_module_and_patch() -> None:
    dockerfile = (ROOT / "docker" / "sm75" / "Dockerfile").read_text()
    assert "kv-scale-calibration.patch" in dockerfile
    assert "nvidia/qsa_kv_scale.py" in dockerfile
    assert "qsa_kv_scale import OK" in dockerfile
    assert (RUNTIME / "nvidia" / "qsa_kv_scale.py").is_file()
    assert (PATCHES / "kv-scale-calibration.patch").is_file()

def test_bundled_default_scale_files_are_valid_and_installed(mod) -> None:
    assert DEFAULT_SCALE_ASSET.is_file()
    manifest = json.loads(SCALE_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["schema"] == "qwen4_kv_scale_manifest_v1"
    models = manifest["models"]
    assert len(models) == 5
    expected_files = {
        "qwen4-35b-a3b-nvfp4-radixark.json",
        "qwen4-35b-a3b-fp8.json",
        "qwen4-35b-a3b-w4a16-autoround.json",
        "qwen38-flash-next-nvfp4-nvidia.json",
        "qwen38-flash-next-gguf.json",
    }
    assert {entry["file"] for entry in models} == expected_files
    qwenflash = next(e for e in models if e["file"] == "qwen38-flash-next-nvfp4-nvidia.json")
    assert qwenflash["config_sha256"] == "deef67a61f3311faf051b23dc4192f442c7fee4f9cd2f38cbcbe4da55c763a80"
    # Qwen3.8-Flash-Next GGUF profiles share one base config and default to the
    # base-model NVFP4 proxy asset (explicit GGUF calibration can override it).
    qgguf = next(e for e in models if e["file"] == "qwen38-flash-next-gguf.json")
    assert qgguf["config_sha256"] == "c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca"
    qflash_tables = mod.load_scale_file(
        str(SCALE_DIR / qwenflash["file"]), qwenflash["expected_layers"]
    )
    qgguf_tables = mod.load_scale_file(
        str(SCALE_DIR / qgguf["file"]), qgguf["expected_layers"]
    )
    assert qgguf_tables == qflash_tables
    qgguf_json = json.loads((SCALE_DIR / "qwen38-flash-next-gguf.json").read_text())
    assert qgguf_json["calibration_inherited"] is True
    assert qgguf_json["calibration_source_model"] == "Qwen3.8-Flash-Next-NVFP4-NVIDIA"
    for entry in models:
        assert entry.get("config_sha256")
        expected_layers = entry.get("expected_layers")
        assert expected_layers in (10, 12), entry["file"]
        path = SCALE_DIR / entry["file"]
        assert path.is_file(), entry["file"]
        tables = mod.load_scale_file(str(path), expect_layers=expected_layers)
        assert len(tables) == expected_layers
        assert all(k > 0 and v > 0 for k, v in tables.values())
    dockerfile = (ROOT / "docker" / "sm75" / "Dockerfile").read_text()
    assert "/opt/qwen4-kv-scales" in dockerfile
    assert "/qwen4-runtime/kv_scales/*.json" in dockerfile
    assert "default Qwen4 KV scales OK" in dockerfile
