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
  uncalibrated default scale=1.0;
* implements the opt-in ``VLLM_SM75_KV_CALIBRATE_OUT`` amax collector so a
  calibrated scale file can be produced by the same shipped image.  The
  collector is mutually exclusive with ``VLLM_SM75_KV_SCALE_FILE`` and only
  records FP8 E4M3 caches on the non-fused KV write path (the SM75 FP8 route).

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
CALIBRATION_AMAX_SCHEMA = "qwen4_kv_amax_v1"
CALIBRATION_KV_DTYPE = "fp8_e4m3"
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
_WARNED_CALIBRATION = False
_WARNED_CAPTURE = False
_WARNED_NONFINITE = False
_WARNED_AUXILIARY_SCALE = False
_FILE_CACHE: dict[str, Any] = {"key": None, "data": None}
_CALIB_LOCK = threading.Lock()
_CALIB_STATE: dict[str, Any] = {"path": None, "layers": {}, "tp_world_size": None}


class KVScaleError(RuntimeError):
    """Raised when FP8 KV scale configuration is invalid (fail-fast)."""


def _logger() -> logging.Logger:
    try:
        from vllm.logger import init_logger  # type: ignore[import-not-found]

        return init_logger(__name__)
    except Exception:
        return logging.getLogger(__name__)


def reset_warning_state() -> None:
    """Test helper: clear the process-wide warning latches."""
    global _WARNED_UNCALIBRATED, _WARNED_CALIBRATION, _WARNED_CAPTURE, _WARNED_NONFINITE, _WARNED_AUXILIARY_SCALE
    with _LOCK:
        _WARNED_UNCALIBRATED = False
        _WARNED_CALIBRATION = False
        _WARNED_CAPTURE = False
        _WARNED_NONFINITE = False
        _WARNED_AUXILIARY_SCALE = False


def reset_cache() -> None:
    """Test helper: clear the parsed scale-file cache."""
    with _LOCK:
        _FILE_CACHE["key"] = None
        _FILE_CACHE["data"] = None


def reset_calibration_state() -> None:
    """Test helper: clear accumulated amax state and its output file."""
    with _CALIB_LOCK:
        _CALIB_STATE["path"] = None
        _CALIB_STATE["layers"] = {}
        _CALIB_STATE["tp_world_size"] = None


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
            raw = json.load(handle, object_pairs_hook=_unique_json_object)
    except KVScaleError:
        raise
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


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON object keys, including duplicate layer names."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise KVScaleError(f"KV scale file contains duplicate JSON key {key!r}")
        result[key] = value
    return result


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
        "Uncalibrated FP8 KV is a known quality risk; the launcher injects "
        "bundled calibrated scales for matching Qwen4 checkpoints by default "
        "(set QWEN4_SM75_DEFAULT_KV_SCALES=0 only for diagnostics). "
        "FP16 KV remains the quality-first route.",
        layer_name,
    )


def _warn_calibration_mode(layer_name: str, out_path: str) -> None:
    global _WARNED_CALIBRATION
    log = _logger()
    with _LOCK:
        if _WARNED_CALIBRATION:
            return
        _WARNED_CALIBRATION = True
    emit = getattr(log, "warning_once", None) or log.warning
    emit(
        "Qwen4 QSA FP8 KV calibration is active: collecting K/V amax to %s "
        "with default scale=1.0 (first layer=%s). Serve the generated scale "
        "file with VLLM_SM75_KV_SCALE_FILE; do not set both env vars at once.",
        out_path, layer_name,
    )


def _warn_capture_skip(layer_name: str) -> None:
    global _WARNED_CAPTURE
    log = _logger()
    with _LOCK:
        if _WARNED_CAPTURE:
            return
        _WARNED_CAPTURE = True
    emit = getattr(log, "warning_once", None) or log.warning
    emit(
        "Qwen4 QSA FP8 KV calibration is active but layer %s ran under CUDA "
        "graph capture; skipping capture-time collection (run calibration "
        "eager so real prefill/decode samples are collected).",
        layer_name,
    )


def _warn_nonfinite_skip(layer_name: str, k_amax: float, v_amax: float) -> None:
    global _WARNED_NONFINITE
    log = _logger()
    with _LOCK:
        if _WARNED_NONFINITE:
            return
        _WARNED_NONFINITE = True
    emit = getattr(log, "warning_once", None) or log.warning
    emit(
        "Qwen4 QSA FP8 KV calibration skipping non-finite K/V sample for %s "
        "(local k=%s v=%s); expected only during startup warmup.",
        layer_name, k_amax, v_amax,
    )


def _warn_auxiliary_scale(layer_name: str, path: str) -> None:
    global _WARNED_AUXILIARY_SCALE
    log = _logger()
    with _LOCK:
        if _WARNED_AUXILIARY_SCALE:
            return
        _WARNED_AUXILIARY_SCALE = True
    emit = getattr(log, "warning_once", None) or log.warning
    emit(
        "Qwen4 QSA FP8 KV scale file %r has no entry for auxiliary MTP "
        "layer %s; using its layer/default scale instead (bundled scale "
        "files cover main-model QSA layers only).",
        path, layer_name,
    )


def _env_paths() -> tuple[str | None, str | None]:
    path = os.environ.get(SCALE_FILE_ENV) or None
    calibrate_out = os.environ.get(CALIBRATE_OUT_ENV) or None
    if path and calibrate_out:
        raise KVScaleError(
            f"{SCALE_FILE_ENV} and {CALIBRATE_OUT_ENV} are mutually exclusive; "
            "run calibration without injecting a scale file, then serve with "
            f"{SCALE_FILE_ENV}"
        )
    return path, calibrate_out


def get_scale_source() -> str:
    """Return the configured FP8 KV scale source without touching layers."""
    path, calibrate_out = _env_paths()
    if path:
        return f"file:{path}"
    if calibrate_out:
        if resolve_expect_layers() is not None:
            raise KVScaleError(
                f"{EXPECT_LAYERS_ENV} is only valid with {SCALE_FILE_ENV}, "
                f"not {CALIBRATE_OUT_ENV}"
            )
        return f"calibration:{calibrate_out}"
    # Reading EXPECT_LAYERS/MANIFEST env vars without a scale file is a
    # misconfiguration; fail fast instead of silently ignoring them.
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
    path, calibrate_out = _env_paths()
    if calibrate_out:
        if resolve_expect_layers() is not None:
            raise KVScaleError(
                f"{EXPECT_LAYERS_ENV} is only valid with {SCALE_FILE_ENV}, "
                f"not {CALIBRATE_OUT_ENV}"
            )
        if kv_cache_dtype not in FP8_KV_DTYPES:
            raise KVScaleError(
                f"{CALIBRATE_OUT_ENV} is set, but layer {layer_name} uses "
                f"kv_cache_dtype={kv_cache_dtype!r}; FP8 KV calibration only "
                "applies to fp8/fp8_e4m3"
            )
        k = _validate_scale(layer_k_scale, f"layer {layer_name} k_scale")
        v = _validate_scale(layer_v_scale, f"layer {layer_name} v_scale")
        if emit_warning:
            _warn_calibration_mode(layer_name, calibrate_out)
        return k, v, "calibration(default scale=1.0)"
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
            if layer_name.startswith("mtp."):
                # MTP draft layers are auxiliary to the main checkpoint and
                # are not part of the bundled main-model calibration files.
                # Preserve their pre-existing layer/default scale instead of
                # failing every Qwen4 MTP FP8 KV route.
                k = _validate_scale(layer_k_scale, f"layer {layer_name} k_scale")
                v = _validate_scale(layer_v_scale, f"layer {layer_name} v_scale")
                if emit_warning:
                    _warn_auxiliary_scale(layer_name, path)
                if k == DEFAULT_SCALE and v == DEFAULT_SCALE:
                    return k, v, "default(uncalibrated scale=1.0)"
                return k, v, "layer"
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


def _validate_amax(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KVScaleError(f"{where} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise KVScaleError(f"{where} must be finite and >= 0, got {value!r}")
    return out


def record_kv_calibration_amax(
    layer_name: str,
    k_amax: float,
    v_amax: float,
    tokens_seen: int,
    tp_world_size: int,
    *,
    rank: int = 0,
    out_path: str | None = None,
) -> None:
    """Merge one TP-global amax sample and let rank 0 atomically persist it.

    This is the torch-free half of the collector, exposed for CPU tests and
    deterministic replay of raw calibration samples.
    """
    path = out_path or os.environ.get(CALIBRATE_OUT_ENV)
    if not path:
        raise KVScaleError(f"{CALIBRATE_OUT_ENV} is not set")
    if not isinstance(layer_name, str) or not layer_name:
        raise KVScaleError(f"invalid calibration layer name {layer_name!r}")
    k = _validate_amax(k_amax, f"{layer_name}.k_amax")
    v = _validate_amax(v_amax, f"{layer_name}.v_amax")
    if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
        raise KVScaleError(
            f"{layer_name}.tokens_seen must be a non-negative integer, "
            f"got {tokens_seen!r}"
        )
    if isinstance(tp_world_size, bool) or not isinstance(tp_world_size, int) or tp_world_size <= 0:
        raise KVScaleError(
            f"tp_world_size must be a positive integer, got {tp_world_size!r}"
        )
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < tp_world_size:
        raise KVScaleError(
            f"rank must be in [0, {tp_world_size}), got {rank!r}"
        )
    with _CALIB_LOCK:
        if _CALIB_STATE["path"] != path:
            _CALIB_STATE.update(path=path, layers={}, tp_world_size=tp_world_size)
        recorded_world = _CALIB_STATE["tp_world_size"]
        if recorded_world is None:
            _CALIB_STATE["tp_world_size"] = tp_world_size
        elif recorded_world != tp_world_size:
            raise KVScaleError(
                f"TP world changed during KV calibration: "
                f"{recorded_world} -> {tp_world_size}"
            )
        layers = _CALIB_STATE["layers"]
        previous = layers.get(layer_name)
        if previous is None:
            entry = {
                "k_amax": k,
                "v_amax": v,
                "tokens_seen": tokens_seen,
                "tp_world_size": tp_world_size,
            }
        else:
            if previous["tp_world_size"] != tp_world_size:
                raise KVScaleError(
                    f"TP world changed for layer {layer_name}: "
                    f"{previous['tp_world_size']} -> {tp_world_size}"
                )
            entry = {
                "k_amax": max(previous["k_amax"], k),
                "v_amax": max(previous["v_amax"], v),
                "tokens_seen": previous["tokens_seen"] + tokens_seen,
                "tp_world_size": tp_world_size,
            }
        layers[layer_name] = entry
        if rank != 0:
            return
        payload = {
            "schema": CALIBRATION_AMAX_SCHEMA,
            "kv_cache_dtype": CALIBRATION_KV_DTYPE,
            "tp_world_size": tp_world_size,
            "layers": {name: dict(value) for name, value in sorted(layers.items())},
        }
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(tmp_path, path)
        except OSError as exc:
            raise KVScaleError(
                f"failed to write KV calibration file {path!r}: {exc}"
            ) from exc


def validate_calibration_prepare_path(
    layer_name: str,
    kv_cache_dtype: str,
    fused_prepare: bool,
) -> None:
    """Fail fast if calibration cannot observe the active QSA KV write path."""
    if (
        os.environ.get(CALIBRATE_OUT_ENV)
        and fused_prepare
        and kv_cache_dtype in FP8_KV_DTYPES
    ):
        raise KVScaleError(
            f"{CALIBRATE_OUT_ENV} is not supported with the fused QSA prepare "
            f"path on layer {layer_name!r}; calibration collects on the "
            "non-fused KV write path used by the SM75 FP8 route"
        )


def validate_calibration_topology(
    pp_world_size: int, dp_world_size: int = 1
) -> None:
    """Reject PP>1/DP>1 calibration runs.

    The collector merges TP ranks and lets TP rank 0 write the output file.
    Every PP stage and DP replica has its own TP rank 0, so those topologies
    would atomically overwrite each other's layer subsets with only a
    partial calibration.
    """
    if not os.environ.get(CALIBRATE_OUT_ENV):
        return
    if isinstance(pp_world_size, bool) or not isinstance(pp_world_size, int) or pp_world_size < 1:
        raise KVScaleError(
            f"pp_world_size must be a positive integer, got {pp_world_size!r}"
        )
    if isinstance(dp_world_size, bool) or not isinstance(dp_world_size, int) or dp_world_size < 1:
        raise KVScaleError(
            f"dp_world_size must be a positive integer, got {dp_world_size!r}"
        )
    if pp_world_size != 1 or dp_world_size != 1:
        raise KVScaleError(
            f"{CALIBRATE_OUT_ENV} requires PP=1 and DP=1 (TP-only parallelism); "
            f"got PP={pp_world_size}, DP={dp_world_size}. Each PP stage/DP "
            "replica would overwrite the shared rank-0 calibration file."
        )


def record_kv_calibration(
    layer_name: str,
    key: Any,
    value: Any,
    kv_cache_dtype: str,
) -> None:
    """Collect TP-global K/V amax when ``VLLM_SM75_KV_CALIBRATE_OUT`` is set.

    Called from the QSA KV write path after K/V are prepared and before they
    are quantized into the FP8 cache.  Default-off; skipped under CUDA graph
    capture (calibration must run eager); non-finite startup-warmup samples
    are skipped collectively so no rank enters a mismatched all-reduce.
    """
    out_path = os.environ.get(CALIBRATE_OUT_ENV)
    if not out_path or kv_cache_dtype not in FP8_KV_DTYPES:
        return
    if key is None or value is None or key.numel() == 0 or value.numel() == 0:
        return
    try:
        import torch
    except Exception as exc:  # pragma: no cover - runtime image always has torch
        raise KVScaleError(
            f"{CALIBRATE_OUT_ENV} requires torch in the serving runtime"
        ) from exc
    try:
        capturing = bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        capturing = False
    if capturing:
        _warn_capture_skip(layer_name)
        return
    with torch.no_grad():
        k_local_t = key.detach().float().abs().amax()
        v_local_t = value.detach().float().abs().amax()
        k_local = float(k_local_t.item())
        v_local = float(v_local_t.item())
    k_finite = math.isfinite(k_local)
    v_finite = math.isfinite(v_local)
    nonfinite = not (k_finite and v_finite)
    safe_k = k_local if k_finite else 0.0
    safe_v = v_local if v_finite else 0.0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = int(torch.distributed.get_rank())
        world = int(torch.distributed.get_world_size())
        group = None
        try:
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group().device_group
            rank = int(torch.distributed.get_rank(group=group))
            world = int(torch.distributed.get_world_size(group=group))
        except Exception:
            group = None
        values = torch.tensor(
            [safe_k, safe_v, 1.0 if nonfinite else 0.0],
            dtype=torch.float32,
            device=key.device,
        )
        torch.distributed.all_reduce(
            values, op=torch.distributed.ReduceOp.MAX, group=group
        )
        k_amax = float(values[0].item())
        v_amax = float(values[1].item())
        any_nonfinite = float(values[2].item()) > 0.0
    else:
        rank = 0
        world = 1
        k_amax = safe_k
        v_amax = safe_v
        any_nonfinite = nonfinite
    if any_nonfinite:
        _warn_nonfinite_skip(layer_name, k_local, v_local)
        return
    record_kv_calibration_amax(
        layer_name,
        k_amax,
        v_amax,
        int(key.shape[0]),
        world,
        rank=rank,
        out_path=out_path,
    )


def decode_scale_factors(
    k_scale: float, v_scale: float, dim: int, *, validate: bool = True
) -> tuple[float, float]:
    """Local score/output factors for E4M3 bytes pre-scaled by 2**-8.

    Mirrors the long paged kernel contract: dequantized K/V are
    ``e4m3_value * 2**-8 * 256 * scale`` so the ``2**-8``/``256`` pair nets to
    1 and ``scale`` is the exact dequant scale (calibrated FP8 convention:
    cache stores ``x / scale``, softmax/output uses ``scale``).
    """
    if validate:
        k = _validate_scale(k_scale, "k_scale")
        v = _validate_scale(v_scale, "v_scale")
    else:
        # Internal fast path for callers that already validated the pair with
        # validate_scale_for_prefill() in the same call.
        k = float(k_scale)
        v = float(v_scale)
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
