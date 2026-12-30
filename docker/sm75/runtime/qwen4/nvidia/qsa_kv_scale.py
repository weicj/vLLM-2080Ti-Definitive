# SPDX-License-Identifier: Apache-2.0
"""Single source of truth for Qwen4 FP8 KV cache dequant scales.

The ModelOpt Qwen4 checkpoint declares ``kv_cache_quant_algo: null``, so
upstream ``set_default_quant_scales()`` leaves ``_k_scale``/``_v_scale`` at
1.0 when an FP8 (E4M3) KV cache is requested.  That uncalibrated scaling is a
known quality regression for uncalibrated FP8 KV, so this module:

* resolves the FP8 KV scale source once per layer with a fixed precedence:
  ``VLLM_SM75_KV_SCALE_EXPECT_LAYERS``/``VLLM_SM75_KV_SCALE_FILE`` ->
  layer scales -> default 1.0;
* validates every source strictly and fails fast with an explicit message on
  a missing/unreadable file, malformed JSON, a wrong schema or dtype, a wrong
  ``expected_layers``/dimension, a duplicate layer, or a non-finite /
  non-positive scale;
* emits one clear startup warning per process when a layer runs with the
  uncalibrated default scale=1.0.

The decode path (``qsa.py`` ``forward``/``_forward_qsa_dcp``) and the SM75
short-prefill path (``qsa_sm75_prefill.py``) both obtain their scales through
``resolve_fp8_kv_scales`` so they can never silently disagree.

This module deliberately depends only on the Python standard library and is
installed next to ``qsa_sm75_prefill.py`` in ``vllm/models/qwen4_exp/nvidia/``
so it is importable as ``.qsa_kv_scale`` from the patched ``qsa.py`` and from
``qsa_sm75_prefill.py``, and is CPU-testable without torch/triton.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from typing import Any

SCALE_FILE_ENV = "VLLM_SM75_KV_SCALE_FILE"
EXPECT_LAYERS_ENV = "VLLM_SM75_KV_SCALE_EXPECT_LAYERS"
CALIBRATE_OUT_ENV = "VLLM_SM75_KV_CALIBRATE_OUT"
SCALE_FILE_SCHEMA = "qwen4_fp8_kv_scales_v1"
FP8_KV_DTYPES = ("fp8", "fp8_e4m3")
DEFAULT_SCALE = 1.0

# E4M3 FN ("float8_e4m3fn") max representable magnitude.  The SM75 FP8 decode
# helpers scale E4M3 bytes by 2**-8 (bias 7, 4 mantissa bits) so that
# ``float8_e4m3fn``->float16->*2**-8 is exact in half precision; the matching
# 256 (= 2**8) factor must multiply the dequant scales in local score/output
# scaling.  The netscale cancels, so the long paged kernel and the short
# prefill kernel are mathematically identical for any positive scale.
E4M3_MAX = 448.0
E4M3_HALF_EXPONENT = -8
E4M3_HALF_RESCALE = float(2 ** -E4M3_HALF_EXPONENT)  # 256.0

_LOCK = threading.Lock()
_WARNED_UNCALIBRATED = False
_FILE_CACHE: dict[str, Any] = {"key": None, "data": None}


class KVScaleError(RuntimeError):
    """Raised when FP8 KV scale configuration is invalid (fail-fast)."""


def _logger() -> logging.Logger:
    try:
        from vllm.logger import init_logger  # type: ignore[import-not-found]

        return init_logger(__name__)
    except Exception:
        return logging.getLogger(__name__)


def reset_warning_state() -> None:
    """Test helper: clear the process-wide uncalibrated warning latch."""
    global _WARNED_UNCALIBRATED
    with _LOCK:
        _WARNED_UNCALIBRATED = False


def reset_cache() -> None:
    """Test helper: clear the parsed scale-file cache."""
    with _LOCK:
        _FILE_CACHE["key"] = None
        _FILE_CACHE["data"] = None


def _validate_scale(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KVScaleError(f"{where} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise KVScaleError(f"{where} must be finite and > 0, got {value!r}")
    return out


def load_scale_file(
    path: str, expect_layers: int | None = None
) -> dict[str, tuple[float, float]]:
    """Read and validate a ``qwen4_fp8_kv_scales_v1`` file.

    Returns ``{layer_name: (k_scale, v_scale)}``.  Raises ``KVScaleError`` on
    any missing/unreadable file, malformed JSON, wrong schema, wrong dtype,
    size/``expected_layers`` mismatch, duplicate layer, or invalid scale.
    """
    if not path:
        raise KVScaleError(f"{SCALE_FILE_ENV} is empty")
    cache_key = (path, expect_layers)
    with _LOCK:
        if _FILE_CACHE["key"] == cache_key:
            return _FILE_CACHE["data"]
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise KVScaleError(
            f"{SCALE_FILE_ENV}={path!r} does not exist"
        ) from exc
    except OSError as exc:
        raise KVScaleError(
            f"{SCALE_FILE_ENV}={path!r} cannot be read: {exc}"
        ) from exc
    except ValueError as exc:
        raise KVScaleError(
            f"{SCALE_FILE_ENV}={path!r} is not valid JSON: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise KVScaleError(f"KV scale file {path!r} must be a JSON object")
    schema = raw.get("schema")
    if schema != SCALE_FILE_SCHEMA:
        raise KVScaleError(
            f"KV scale file {path!r} has schema={schema!r}, "
            f"expected {SCALE_FILE_SCHEMA!r}"
        )
    dtype = raw.get("kv_cache_dtype")
    if dtype not in FP8_KV_DTYPES:
        raise KVScaleError(
            f"KV scale file {path!r} has kv_cache_dtype={dtype!r}, "
            f"expected one of {FP8_KV_DTYPES}"
        )
    expected = raw.get("expected_layers")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
        raise KVScaleError(
            f"KV scale file {path!r} has invalid expected_layers={expected!r}"
        )
    if expect_layers is not None and expect_layers != expected:
        raise KVScaleError(
            f"{EXPECT_LAYERS_ENV}={expect_layers} disagrees with "
            f"KV scale file {path!r} expected_layers={expected}"
        )
    layers = raw.get("layers")
    if not isinstance(layers, dict) or not layers:
        raise KVScaleError(f"KV scale file {path!r} has an empty/invalid layers map")
    if len(layers) != expected:
        raise KVScaleError(
            f"KV scale file {path!r} declares expected_layers={expected} "
            f"but contains {len(layers)} layers"
        )
    parsed: dict[str, tuple[float, float]] = {}
    for name, entry in layers.items():
        if not isinstance(name, str) or not name:
            raise KVScaleError(
                f"KV scale file {path!r} has invalid layer name {name!r}"
            )
        if not isinstance(entry, dict):
            raise KVScaleError(
                f"KV scale file {path!r} entry for {name!r} must be an object"
            )
        k = _validate_scale(entry.get("k_scale"), f"{path}:{name}.k_scale")
        v = _validate_scale(entry.get("v_scale"), f"{path}:{name}.v_scale")
        parsed[name] = (k, v)
    with _LOCK:
        _FILE_CACHE["key"] = cache_key
        _FILE_CACHE["data"] = parsed
    return parsed


def resolve_expect_layers() -> int | None:
    raw = os.environ.get(EXPECT_LAYERS_ENV)
    if raw is None or raw == "":
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise KVScaleError(
            f"{EXPECT_LAYERS_ENV} must be a positive integer, got {raw!r}"
        ) from exc
    if value <= 0:
        raise KVScaleError(
            f"{EXPECT_LAYERS_ENV} must be a positive integer, got {raw!r}"
        )
    return value


def _warn_uncalibrated(layer_name: str) -> None:
    global _WARNED_UNCALIBRATED
    log = _logger()
    with _LOCK:
        if _WARNED_UNCALIBRATED:
            return
        _WARNED_UNCALIBRATED = True
    emit = getattr(log, "warning_once", None) or log.warning
    emit(
        "Qwen4 QSA FP8 KV cache is using uncalibrated scale=1.0 "
        "(VLLM_SM75_KV_SCALE_FILE is not set; first layer=%s). "
        "Uncalibrated FP8 KV is a known quality risk; calibrated FP8 "
        "remains experimental/not promoted, FP16 KV is the quality-first route.",
        layer_name,
    )


def _calibration_unsupported() -> KVScaleError:
    return KVScaleError(
        f"{CALIBRATE_OUT_ENV} is set, but this vLLM build does not install "
        "the FP8 KV calibration hook (calibration is an offline "
        "experiment; remove the variable, or calibrate in an experiment image "
        "and serve with VLLM_SM75_KV_SCALE_FILE)"
    )


def get_scale_source() -> str:
    """Return the configured FP8 KV scale source without touching layers."""
    path = os.environ.get(SCALE_FILE_ENV)
    if path:
        return f"file:{path}"
    # Reading EXPECT_LAYERS/MANIFEST env vars without a scale file is a
    # misconfiguration; fail fast instead of silently ignoring them.  (The
    # calibration collector env is checked lazily on first resolve.)
    expect = os.environ.get(EXPECT_LAYERS_ENV)
    if expect:
        raise KVScaleError(
            f"{EXPECT_LAYERS_ENV} is set without {SCALE_FILE_ENV}; set both "
            "to inject calibrated FP8 KV scales"
        )
    return "default"


def resolve_fp8_kv_scales(
    kv_cache_dtype: str,
    layer_name: str,
    layer_k_scale: Any,
    layer_v_scale: Any,
    *,
    emit_warning: bool = True,
) -> tuple[float, float, str]:
    """Resolve ``(k_scale, v_scale, source)`` for an FP8-kv layer.

    Precedence: calibrated scale file -> layer-provided scales -> default 1.0.
    Raises ``KVScaleError`` when an explicitly configured source is invalid and
    when a non-FP8 KV dtype is combined with explicit scale configuration.
    """
    path = os.environ.get(SCALE_FILE_ENV)
    if os.environ.get(CALIBRATE_OUT_ENV):
        # The calibration collector is not installed in this build; never
        # pretend to collect amax.  Only fail when an FP8 KV cache would use
        # scale=1.0 (non-FP8 KV is unaffected by KV scales).
        if kv_cache_dtype in FP8_KV_DTYPES:
            raise _calibration_unsupported()
    if kv_cache_dtype not in FP8_KV_DTYPES:
        if path:
            raise KVScaleError(
                f"{SCALE_FILE_ENV} is set, but layer {layer_name} uses "
                f"kv_cache_dtype={kv_cache_dtype!r}; calibrated FP8 KV scales "
                "only apply to fp8/fp8_e4m3"
            )
        return DEFAULT_SCALE, DEFAULT_SCALE, "non-fp8"
    if path:
        expect = resolve_expect_layers()
        tables = load_scale_file(path, expect)
        if layer_name not in tables:
            raise KVScaleError(
                f"KV scale file {path!r} has no entry for layer {layer_name!r} "
                f"(contains {sorted(tables)})"
            )
        k, v = tables[layer_name]
        return k, v, f"file:{path}"
    expect = resolve_expect_layers()
    if expect is not None:
        raise KVScaleError(
            f"{EXPECT_LAYERS_ENV} is set without {SCALE_FILE_ENV}; set both "
            "to inject calibrated FP8 KV scales"
        )
    k = _validate_scale(layer_k_scale, f"layer {layer_name} k_scale")
    v = _validate_scale(layer_v_scale, f"layer {layer_name} v_scale")
    source = "layer"
    if k == DEFAULT_SCALE and v == DEFAULT_SCALE:
        source = "default(uncalibrated scale=1.0)"
        if emit_warning:
            _warn_uncalibrated(layer_name)
    return k, v, source


def decode_scale_factors(
    k_scale: float, v_scale: float, dim: int
) -> tuple[float, float]:
    """Local score/output factors for E4M3 bytes pre-scaled by 2**-8.

    Mirrors the long paged kernel contract: dequantized K/V are
    ``e4m3_value * 2**-8 * 256 * scale`` so the ``2**-8``/``256`` pair nets to
    1 and ``scale`` is the exact dequant scale (calibrated FP8 convention:
    cache stores ``x / scale``, softmax/output uses ``scale``).
    """
    k = _validate_scale(k_scale, "k_scale")
    v = _validate_scale(v_scale, "v_scale")
    if not isinstance(dim, int) or dim <= 0:
        raise KVScaleError(f"head dim must be a positive integer, got {dim!r}")
    log2_scale = k * E4M3_HALF_RESCALE * (1.0 / math.sqrt(dim)) * math.log2(math.e)
    out_scale = v * E4M3_HALF_RESCALE
    return log2_scale, out_scale


def validate_scale_for_prefill(
    kv_cache_dtype: str | None,
    layer_name: str,
    k_scale: Any,
    v_scale: Any,
) -> tuple[float, float]:
    """Re-validate the decode-resolved scales at the SM75 prefill boundary.

    ``qsa_sm75_prefill`` is only dispatched for FP8 E4M3 uint8 caches (the
    caller guards on the cache dtype); a non-FP8 ``kv_cache_dtype`` passed
    here is a programming error and fails fast instead of silently feeding
    E4M3 bytes into the kernel.  A missing dtype falls back to re-validating
    the scales alone.
    """
    if kv_cache_dtype is not None and kv_cache_dtype not in FP8_KV_DTYPES:
        raise KVScaleError(
            f"qsa_sm75_prefill only supports FP8 E4M3 KV caches, got "
            f"kv_cache_dtype={kv_cache_dtype!r} for layer {layer_name!r}"
        )
    k = _validate_scale(k_scale, f"prefill {layer_name} k_scale")
    v = _validate_scale(v_scale, f"prefill {layer_name} v_scale")
    return k, v
