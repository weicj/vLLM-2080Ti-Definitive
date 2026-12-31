#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert Qwen4 FP8 KV calibration amax JSON to an injectable scale file.

The serving runtime collects per-layer, TP-global K/V amax when started with
``VLLM_SM75_KV_CALIBRATE_OUT=<raw.json>``.  This tool validates that raw
``qwen4_kv_amax_v1`` file and writes the ``qwen4_fp8_kv_scales_v1`` file
consumed by ``VLLM_SM75_KV_SCALE_FILE``.

Scale convention: ``scale = amax * headroom / 448.0`` (E4M3 max finite).
The cache stores ``x / scale`` and attention dequantizes by ``scale``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

FP8_E4M3_MAX = 448.0
SCHEMA_RAW = "qwen4_kv_amax_v1"
SCHEMA_SCALES = "qwen4_fp8_kv_scales_v1"
FP8_DTYPES = ("fp8", "fp8_e4m3")


def _fail(message: str) -> None:
    raise SystemExit(f"ERROR: {message}")


def _number(value: Any, where: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where} must be a number, got {value!r}")
    out = float(value)
    minimum_ok = out >= 0.0 if allow_zero else out > 0.0
    if not math.isfinite(out) or not minimum_ok:
        bound = ">= 0" if allow_zero else "> 0"
        _fail(f"{where} must be finite and {bound}, got {value!r}")
    return out


def build_scales(
    raw: dict[str, Any],
    *,
    expected_layers: int,
    expected_tp_world: int,
    headroom: float,
    raw_sha256: str,
    model: str | None = None,
    calibration_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        _fail("raw file must contain a JSON object")
    if raw.get("schema") != SCHEMA_RAW:
        _fail(f"raw file schema={raw.get('schema')!r}; expected {SCHEMA_RAW!r}")
    dtype = raw.get("kv_cache_dtype")
    if dtype not in FP8_DTYPES:
        _fail(f"raw file kv_cache_dtype={dtype!r}; expected one of {FP8_DTYPES}")
    if isinstance(expected_layers, bool) or not isinstance(expected_layers, int) or expected_layers <= 0:
        _fail(f"--expected-layers must be a positive integer, got {expected_layers!r}")
    if isinstance(expected_tp_world, bool) or not isinstance(expected_tp_world, int) or expected_tp_world <= 0:
        _fail(f"--expected-tp-world must be a positive integer, got {expected_tp_world!r}")
    if not math.isfinite(headroom) or not 1.0 <= headroom <= 1.25:
        _fail(f"--headroom must be finite in [1.0, 1.25], got {headroom!r}")

    tp_world = raw.get("tp_world_size")
    if isinstance(tp_world, bool) or not isinstance(tp_world, int) or tp_world <= 0:
        _fail(f"raw file has invalid tp_world_size={tp_world!r}")
    if tp_world != expected_tp_world:
        _fail(
            f"raw file tp_world_size={tp_world} disagrees with "
            f"--expected-tp-world={expected_tp_world}"
        )

    layers = raw.get("layers")
    if not isinstance(layers, dict) or not layers:
        _fail("raw file has an empty/invalid layers map")
    if len(layers) != expected_layers:
        _fail(
            f"raw file has {len(layers)} layers, expected {expected_layers}: "
            f"{sorted(layers)}"
        )

    out_layers: dict[str, dict[str, Any]] = {}
    for name, entry in sorted(layers.items()):
        if not isinstance(name, str) or not name:
            _fail(f"raw file has invalid layer name {name!r}")
        if not isinstance(entry, dict):
            _fail(f"raw layer {name!r} must be an object")
        entry_tp = entry.get("tp_world_size")
        if entry_tp is not None:
            if isinstance(entry_tp, bool) or not isinstance(entry_tp, int) or entry_tp != tp_world:
                _fail(
                    f"raw layer {name}.tp_world_size={entry_tp!r} disagrees "
                    f"with top-level tp_world_size={tp_world}"
                )
        tokens_seen = entry.get("tokens_seen")
        if tokens_seen is not None:
            if isinstance(tokens_seen, bool) or not isinstance(tokens_seen, int) or tokens_seen < 0:
                _fail(f"raw layer {name}.tokens_seen must be a non-negative integer, got {tokens_seen!r}")
        k_amax = _number(entry.get("k_amax"), f"{name}.k_amax")
        v_amax = _number(entry.get("v_amax"), f"{name}.v_amax")
        k_scale = k_amax * headroom / FP8_E4M3_MAX
        v_scale = v_amax * headroom / FP8_E4M3_MAX
        if not (
            math.isfinite(k_scale)
            and math.isfinite(v_scale)
            and k_scale > 0.0
            and v_scale > 0.0
        ):
            _fail(f"computed scale for {name} is invalid: k={k_scale}, v={v_scale}")
        out_layers[name] = {
            "k_amax": k_amax,
            "v_amax": v_amax,
            "k_scale": k_scale,
            "v_scale": v_scale,
            "tokens_seen": tokens_seen,
            "tp_world_size": tp_world,
        }

    payload: dict[str, Any] = {
        "schema": SCHEMA_SCALES,
        "kv_cache_dtype": "fp8",
        "fp8_max": FP8_E4M3_MAX,
        "headroom": headroom,
        "scale_semantics": "dequant_scale=amax*headroom/448; cache stores x/scale",
        "expected_layers": expected_layers,
        "tp_world_size": tp_world,
        "raw_amax_sha256": raw_sha256,
        "layers": out_layers,
    }
    if model:
        payload["model"] = model
    if calibration_manifest_sha256:
        payload["calibration_manifest_sha256"] = calibration_manifest_sha256
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True, help="qwen4_kv_amax_v1 JSON from runtime calibration")
    ap.add_argument("--out", required=True, help="output qwen4_fp8_kv_scales_v1 JSON")
    ap.add_argument("--expected-layers", type=int, default=10)
    ap.add_argument("--expected-tp-world", type=int, default=4)
    ap.add_argument("--headroom", type=float, default=1.02)
    ap.add_argument("--model", default="", help="optional model identifier for provenance")
    ap.add_argument("--calibration-manifest", default="", help="optional calibration prompt manifest to hash")
    args = ap.parse_args()

    raw_path = Path(args.raw)
    try:
        raw_bytes = raw_path.read_bytes()
    except OSError as exc:
        _fail(f"cannot read raw file {raw_path!r}: {exc}")
    try:
        raw = json.loads(raw_bytes)
    except ValueError as exc:
        _fail(f"raw file {raw_path!r} is not valid JSON: {exc}")

    manifest_sha = None
    if args.calibration_manifest:
        manifest_path = Path(args.calibration_manifest)
        try:
            manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        except OSError as exc:
            _fail(f"cannot read calibration manifest {manifest_path!r}: {exc}")

    payload = build_scales(
        raw,
        expected_layers=args.expected_layers,
        expected_tp_world=args.expected_tp_world,
        headroom=args.headroom,
        raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        model=args.model or None,
        calibration_manifest_sha256=manifest_sha,
    )

    out_path = Path(args.out)
    parent = out_path.parent
    if parent and str(parent) not in ("", "."):
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _fail(f"cannot create output directory {parent!r}: {exc}")
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(out_path)
    except OSError as exc:
        _fail(f"cannot write output file {out_path!r}: {exc}")

    layers = payload["layers"]
    print(
        "KV_SCALES_BUILT",
        json.dumps(
            {
                "layers": len(layers),
                "headroom": args.headroom,
                "k_scale_min": min(v["k_scale"] for v in layers.values()),
                "k_scale_max": max(v["k_scale"] for v in layers.values()),
                "v_scale_min": min(v["v_scale"] for v in layers.values()),
                "v_scale_max": max(v["v_scale"] for v in layers.values()),
                "out": str(out_path),
            },
            sort_keys=True,
        ),
    )


if __name__ == "__main__":
    main()
