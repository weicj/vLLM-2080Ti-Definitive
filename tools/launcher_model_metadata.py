#!/usr/bin/env python3
"""Detect checkpoint metadata used by the launcher.

The profile files describe context/route settings.  Checkpoint properties such
as architecture family, weight quantization, and weight variant are derived
from ``MODEL_DIR/config.json`` (and GGUF metadata when available).  Explicit
launcher overrides still win in ``launcher.sh``; this module is the shared
read-only detector for the shell launcher and Python console.
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
_GGUF_SCALARS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_GGUF_STRING = 8
_GGUF_ARRAY = 9
_GGUF_INTERESTING_KEYS = {
    "general.architecture",
    "general.name",
    "general.basename",
    "general.file_type",
}


def load_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def load_config(directory: str | Path) -> dict[str, Any]:
    """Read ``config.json`` and return it when it is a JSON object."""
    return load_json_object(Path(directory) / "config.json")


def load_hf_quant_config(directory: str | Path) -> dict[str, Any]:
    """Read optional ``hf_quant_config.json`` sidecar metadata."""
    sidecar = load_json_object(Path(directory) / "hf_quant_config.json")
    if not sidecar:
        return {}
    # Standard ModelOpt sidecars wrap the quantization block; a few custom
    # forks store the fields at the top level.
    if isinstance(sidecar.get("quantization"), dict):
        quant = sidecar["quantization"]
        if isinstance(quant, dict):
            return quant
    return sidecar


def load_params_metadata(directory: str | Path) -> dict[str, Any]:
    """Read optional ``params.json`` identifiers for models without config.json."""
    params = load_json_object(Path(directory) / "params.json")
    if not params:
        return {}
    identifiers: list[str] = []
    for key in ("model_type", "name", "architecture"):
        value = params.get(key)
        if isinstance(value, str):
            identifiers.append(value)
    arch = params.get("architectures")
    if isinstance(arch, list):
        identifiers.extend(str(item) for item in arch)
    if not identifiers:
        return {}
    return {"model_type": " ".join(identifiers)}


def _read_exact(stream: Any, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF metadata")
    return data


def _read_gguf_string(stream: Any, version: int) -> str:
    size = struct.unpack("<I" if version == 1 else "<Q", _read_exact(stream, 4 if version == 1 else 8))[0]
    if size > 16 * 1024 * 1024:
        raise ValueError("GGUF string is too large")
    return _read_exact(stream, size).decode("utf-8", errors="replace")


def _read_gguf_value(stream: Any, value_type: int, version: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ValueError("GGUF array nesting is too deep")
    if value_type in _GGUF_SCALARS:
        fmt, size = _GGUF_SCALARS[value_type]
        value = struct.unpack(fmt, _read_exact(stream, size))[0]
        return bool(value) if value_type == 7 else value
    if value_type == _GGUF_STRING:
        return _read_gguf_string(stream, version)
    if value_type == _GGUF_ARRAY:
        element_type = struct.unpack("<I", _read_exact(stream, 4))[0]
        count = struct.unpack("<I" if version == 1 else "<Q", _read_exact(stream, 4 if version == 1 else 8))[0]
        if count > 100000:
            raise ValueError("GGUF array is too large")
        return [_read_gguf_value(stream, element_type, version, depth + 1) for _ in range(count)]
    raise ValueError(f"unsupported GGUF value type {value_type}")


def read_gguf_metadata(path: str | Path, max_entries: int = 256) -> dict[str, Any]:
    """Read the leading GGUF key/value metadata block.

    This intentionally handles only metadata, not tensors.  Malformed or
    unsupported files return an empty mapping so detection can fall back to
    config/directory heuristics.
    """
    try:
        with Path(path).open("rb") as stream:
            if _read_exact(stream, 4) != GGUF_MAGIC:
                return {}
            version = struct.unpack("<I", _read_exact(stream, 4))[0]
            if version not in (1, 2, 3):
                return {}
            if version == 1:
                _tensor_count, kv_count = struct.unpack("<II", _read_exact(stream, 8))
            else:
                _tensor_count, kv_count = struct.unpack("<QQ", _read_exact(stream, 16))
            metadata: dict[str, Any] = {}
            for _ in range(min(kv_count, max_entries)):
                key = _read_gguf_string(stream, version)
                value_type = struct.unpack("<I", _read_exact(stream, 4))[0]
                value = _read_gguf_value(stream, value_type, version)
                metadata[key] = value
                if _GGUF_INTERESTING_KEYS.issubset(metadata):
                    # Keep only the keys needed by the launcher.
                    return {k: metadata[k] for k in _GGUF_INTERESTING_KEYS if k in metadata}
            return metadata
    except (OSError, ValueError, struct.error, UnicodeError):
        return {}


def find_gguf_files(directory: str | Path) -> list[Path]:
    path = Path(directory)
    try:
        return sorted(
            child for child in path.iterdir()
            if child.is_file() and child.name.lower().endswith(".gguf")
        )
    except OSError:
        return []


def has_checkpoint_metadata(directory: str | Path) -> bool:
    """Whether the directory contains recognizable checkpoint metadata."""
    path = Path(directory)
    if any((path / name).is_file() for name in ("config.json", "params.json", "hf_quant_config.json")):
        return True
    return bool(find_gguf_files(directory))


def read_gguf_metadata_for_dir(directory: str | Path) -> dict[str, Any]:
    for candidate in find_gguf_files(directory):
        metadata = read_gguf_metadata(candidate)
        if metadata:
            return metadata
    return {}


def _config_identifiers(config: dict[str, Any]) -> tuple[str, str]:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    values: list[Any] = [
        config.get("model_type", ""),
        text_config.get("model_type", ""),
    ]
    for source in (config, text_config):
        arch = source.get("architectures")
        if isinstance(arch, list):
            values.extend(arch)
    normalized = " ".join(str(value).lower().replace("-", "_") for value in values)
    compact = re.sub(r"[^a-z0-9]+", "", normalized)
    return normalized, compact


def _gguf_identifiers(metadata: dict[str, Any]) -> tuple[str, str]:
    values = [
        metadata.get("general.architecture", ""),
        metadata.get("general.name", ""),
        metadata.get("general.basename", ""),
    ]
    normalized = " ".join(str(value).lower().replace("-", "_") for value in values)
    compact = re.sub(r"[^a-z0-9]+", "", normalized)
    return normalized, compact


def _family_from_identifiers(
    config: dict[str, Any],
    normalized: str,
    compact: str,
    directory: str,
    *,
    include_directory_specials: bool = True,
) -> str:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    configs = (config, text_config)
    dir_l = directory.lower()

    if any(isinstance(cfg, dict) and cfg.get("hybrid_layer_pattern") and cfg.get("gdp") for cfg in configs):
        return "nemochonk"
    if "deepseek_v41" in normalized or "deepseekv41" in compact:
        return "deepseek_v41"
    if (
        "mistral_large5" in normalized
        or "mistral_large_5" in normalized
        or "mistrallarge5" in compact
        or "nemochonk" in compact
    ):
        return "nemochonk"
    if "muse_glimmer" in normalized or "museglimmer" in compact:
        return "muse_glimmer"
    if include_directory_specials:
        if any(token in dir_l for token in ("nemochonk", "nemo-chonk", "nemo_chonk")):
            return "nemochonk"
        if any(token in dir_l for token in ("muse-glimmer", "muse_glimmer", "museglimmer")):
            return "muse_glimmer"
        if "deepseek" in dir_l and ("v4.1" in dir_l or "v41" in dir_l):
            return "deepseek_v41"
    if "qwen4_moe" in normalized or "qwen4moe" in compact:
        return "qwen4_moe"
    if "qwen4" in compact or "flash_next" in normalized or "flashnext" in compact:
        return "qwen4"
    if "qwen3_5_moe" in normalized or "qwen35moe" in compact:
        return "qwen35moe"
    if (
        "qwen3_5" in normalized
        or "qwen3.5" in normalized
        or "qwen3_8" in normalized
        or "qwen3.8" in normalized
        or "qwen35" in compact
        or "qwen38" in compact
    ):
        return "qwen35"
    if "gemma4" in compact:
        return "gemma4"
    if "inkling2" in compact:
        return "inkling2"
    return ""


def _family_from_directory(directory: str) -> str:
    dir_l = directory.lower()
    if any(token in dir_l for token in ("nemochonk", "nemo-chonk", "nemo_chonk")):
        return "nemochonk"
    if any(token in dir_l for token in ("muse-glimmer", "muse_glimmer", "museglimmer")):
        return "muse_glimmer"
    if "deepseek" in dir_l and ("v4.1" in dir_l or "v41" in dir_l):
        return "deepseek_v41"
    if "gemma" in dir_l:
        return "gemma4"
    if "inkling-2" in dir_l or "inkling2" in dir_l:
        return "inkling2"
    if "qwen4" in dir_l and "moe" in dir_l:
        return "qwen4_moe"
    if "qwen4" in dir_l or "flash-next" in dir_l or "flash_next" in dir_l:
        return "qwen4"
    if "qwen" in dir_l and "moe" in dir_l:
        return "qwen35moe"
    if any(token in dir_l for token in ("qwen3.5", "qwen3_5", "qwen35", "qwen3.6", "qwen36", "qwen3.8", "qwen38", "qwen3_8")):
        return "qwen35"
    return "qwen"


def detect_family_authoritative(directory: str | Path) -> str:
    """Detect family from checkpoint metadata/directory hints without a generic fallback."""
    dir_text = str(directory or "")
    config = load_config(directory) if dir_text else {}
    normalized, compact = _config_identifiers(config)
    family = _family_from_identifiers(config, normalized, compact, dir_text)
    if family:
        return family
    if not config and dir_text:
        params = load_params_metadata(directory)
        if params:
            normalized, compact = _config_identifiers(params)
            family = _family_from_identifiers(config, normalized, compact, dir_text)
            if family:
                return family
        metadata = read_gguf_metadata_for_dir(directory)
        normalized, compact = _gguf_identifiers(metadata)
        family = _family_from_identifiers(config, normalized, compact, dir_text, include_directory_specials=False)
        if family:
            return family
    # Directory-name hints are still checkpoint metadata (for example DFlash
    # draft/assistant directories with generic Qwen configs).
    if dir_text:
        dir_l = dir_text.lower()
        for tokens, value in (
            (("nemochonk", "nemo-chonk", "nemo_chonk"), "nemochonk"),
            (("muse-glimmer", "muse_glimmer", "museglimmer"), "muse_glimmer"),
            (("qwen4", "flash-next", "flash_next"), "qwen4"),
            (("inkling-2", "inkling2"), "inkling2"),
            (("gemma",), "gemma4"),
        ):
            if any(token in dir_l for token in tokens):
                if value == "qwen4" and "qwen4" in dir_l and "moe" in dir_l:
                    return "qwen4_moe"
                return value
        if "deepseek" in dir_l and ("v4.1" in dir_l or "v41" in dir_l):
            return "deepseek_v41"
        if "qwen" in dir_l and "moe" in dir_l:
            return "qwen35moe"
        if any(token in dir_l for token in ("qwen3.5", "qwen3_5", "qwen35", "qwen3.6", "qwen36", "qwen3.8", "qwen38", "qwen3_8")):
            return "qwen35"
    return ""


def detect_family(directory: str | Path) -> str:
    """Return the launcher model family for a local checkpoint directory."""
    return detect_family_authoritative(directory) or _family_from_directory(str(directory or ""))


def _normalized_quant_method(quant: dict[str, Any], model_type: str) -> str | None:
    method = quant.get("quant_method")
    if not isinstance(method, str):
        return None
    method = method.strip()
    if method in {
        "fractional_q4",
        "humming",
        "sm75_wint8",
        "inkling2",
        "gguf",
        "quark",
        "awq_marlin",
        "gptq_marlin",
    }:
        return method
    if method == "modelopt":
        algo = str(quant.get("quant_algo") or "")
        if algo == "MIXED_PRECISION":
            return "modelopt_mixed"
        if algo == "FP8":
            return "modelopt"
        # Unknown ModelOpt variants (NVFP4, MXFP8, custom algorithms) are left
        # to vLLM config-driven auto-detection or an explicit override.
        return "__no_guess__"
    if method in {"fp8", "modelopt", "modelopt_mixed"}:
        return method
    formats: set[str] = set()
    if isinstance(quant.get("format"), str):
        formats.add(quant["format"])
    groups = quant.get("config_groups")
    if isinstance(groups, dict):
        for group in groups.values():
            if isinstance(group, dict) and isinstance(group.get("format"), str):
                formats.add(group["format"])
    if method == "compressed-tensors":
        if formats & {"pack-quantized", "nvfp4-pack-quantized"}:
            return "compressed-tensors"
        # Muse INT8 checkpoints use compressed-tensors W8A8 metadata; the SM75
        # launcher default is the Humming W8A8 backend unless overridden.
        if model_type == "muse_glimmer" and quant.get("format") == "int-quantized" and isinstance(groups, dict) and groups:
            def is_int8(spec: Any) -> bool:
                return isinstance(spec, dict) and spec.get("num_bits") == 8 and spec.get("type") == "int"

            if all(
                isinstance(group, dict)
                and is_int8(group.get("weights"))
                and is_int8(group.get("input_activations"))
                for group in groups.values()
            ):
                return "humming"
        return "__no_guess__"
    return "__no_guess__"


def detect_quantization(directory: str | Path, family: str | None = None) -> str:
    """Return detected quantization or ``__no_guess__`` for unknown explicit config."""
    dir_text = str(directory or "")
    config = load_config(directory) if dir_text else {}
    model_type = str(config.get("model_type") or "")
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = {}
    if not model_type:
        model_type = str(text_config.get("model_type") or "")
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or not quant:
        quant = text_config.get("quantization_config")
    if not isinstance(quant, dict) or not quant:
        sidecar = load_hf_quant_config(directory) if dir_text else {}
        quant = sidecar if sidecar else {}
    if isinstance(quant, dict) and quant:
        method = _normalized_quant_method(quant, model_type)
        if method is not None:
            return method
        return "__no_guess__"
    if dir_text:
        normalized, compact = _config_identifiers(config)
        if "inkling2" in normalized or "inkling2" in compact:
            return "inkling2"
        if find_gguf_files(directory):
            return "gguf"
        lower = dir_text.lower()
        if "fractional_q4" in lower:
            return "fractional_q4"
        if "humming" in lower:
            return "humming"
        if "sm75_wint8" in lower:
            return "sm75_wint8"
        if "fp8" in lower:
            return "fp8"
        if "gptq" in lower:
            return "gptq_marlin"
        if "awq" in lower:
            return "awq_marlin"
        if "quark" in lower:
            return "quark"
    return ""


def detect_variant(directory: str | Path, family: str | None = None, quantization: str | None = None) -> str:
    """Derive a display/diagnostic weight variant from checkpoint metadata."""
    dir_text = str(directory or "")
    family = family if family is not None else detect_family(directory)
    if quantization is None:
        quantization = detect_quantization(directory, family)
    if quantization == "__no_guess__":
        quantization = ""
    config = load_config(directory) if dir_text else {}
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or not quant:
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            quant = text_config.get("quantization_config")
    if not isinstance(quant, dict) or not quant:
        quant = load_hf_quant_config(directory) if dir_text else {}
    quant = quant if isinstance(quant, dict) else {}
    formats: set[str] = set()
    if isinstance(quant.get("format"), str):
        formats.add(str(quant["format"]).lower())
    groups = quant.get("config_groups")
    if isinstance(groups, dict):
        for group in groups.values():
            if isinstance(group, dict) and isinstance(group.get("format"), str):
                formats.add(str(group["format"]).lower())
    has_gguf = bool(find_gguf_files(directory)) if dir_text else False

    quant_algo = str(quant.get("quant_algo") or "").lower()
    nvfp4_metadata = (
        "nvfp4" in quant_algo
        or any("nvfp4" in f for f in formats)
        or "nvfp4" in dir_text.lower()
    )
    if family == "qwen4":
        if quantization == "gguf" or has_gguf or "gguf" in dir_text.lower():
            return "flash-next-gguf"
        if quantization in {"modelopt", "modelopt_mixed"} or nvfp4_metadata:
            return "flash-next-nvfp4"
    if family == "deepseek_v41":
        if quantization in {"", "none", "gguf"} or has_gguf:
            return "gsq-rco-coder-iq2-xxs"
    if family == "inkling2":
        return "official"
    if family == "nemochonk":
        return "official"
    if quantization == "modelopt_mixed" or nvfp4_metadata:
        return "nvfp4"
    if quantization in {"fp8", "modelopt"}:
        return "fp8"
    if quantization == "compressed-tensors":
        if any("nvfp4" in f for f in formats) or "nvfp4" in dir_text.lower():
            return "nvfp4"
        if family in {"qwen35", "qwen35moe"}:
            return "int4"
        return "w4a16"
    if quantization == "fractional_q4":
        return "int4"
    if quantization == "humming":
        return "int8"
    if quantization == "gguf" or has_gguf:
        return "gguf"
    return ""


# Path-derived reference metadata helps the console match a profile when the
# profile itself no longer stores checkpoint metadata.  Runtime launcher
# metadata is always derived from MODEL_DIR, not from these hints.
_PROFILE_FAMILIES = {
    "qwen4-35b-a3b": "qwen4_moe",
    "qwen38-27b": "qwen35",
    "qwen36-35b": "qwen35moe",
    "inkling-2-mini": "inkling2",
    "muse15-30b": "muse_glimmer",
    "nemochonk-nano": "nemochonk",
    "qwen38-flash-next": "qwen4",
    "deepseek-v41-flash-1017": "deepseek_v41",
    "gemma31b": "gemma4",
}


def profile_path_metadata_hints(relative: str) -> dict[str, str]:
    parts = [part for part in str(relative).replace("\\", "/").split("/") if part]
    if not parts:
        return {"MODEL_FAMILY": "", "MODEL_VARIANT": "", "QUANTIZATION": ""}
    model = parts[0]
    family = _PROFILE_FAMILIES.get(model, "")
    quant_dir = ""
    if len(parts) >= 3 and parts[1] in {
        "experimental",
        "quality",
        "fastdecode",
        "normal",
        "fast",
        "aggressive",
    }:
        quant_dir = parts[2]
    elif len(parts) >= 4 and parts[2] in {"quality", "normal", "fast", "aggressive"}:
        quant_dir = parts[1]
    elif len(parts) >= 2:
        quant_dir = parts[1]
    variant = ""
    quant = ""
    if model == "qwen4-35b-a3b":
        variant, quant = {
            "fp8_w8a16": ("fp8", "fp8"),
            "nvfp4_w4a16": ("nvfp4", "modelopt_mixed"),
            "int4_w4a16": ("w4a16", "compressed-tensors"),
        }.get(quant_dir, ("", ""))
    elif model == "qwen38-27b":
        variant, quant = {
            "fp8_w8a16": ("fp8", "fp8"),
            "nvfp4_w4a16": ("nvfp4", "compressed-tensors"),
            "int4_w4a16": ("int4", "compressed-tensors"),
        }.get(quant_dir, ("", ""))
    elif model == "qwen36-35b":
        variant, quant = {"fp8_w8a16": ("fp8", "fp8")}.get(quant_dir, ("", ""))
    elif model == "inkling-2-mini":
        variant, quant = {"inkling2": ("official", "inkling2")}.get(quant_dir, ("", ""))
    elif model == "muse15-30b":
        variant, quant = {
            "fp8_w8a16": ("fp8", "compressed-tensors"),
            "int4_w4a8": ("int4", "fractional_q4"),
            "int8_w8a8": ("int8", "humming"),
            "nvfp4_w4a16": ("nvfp4", "modelopt_mixed"),
        }.get(quant_dir, ("", ""))
    elif model == "nemochonk-nano":
        variant, quant = {
            "mxfp8_mxfp4": ("official", "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"),
        }.get(quant_dir, ("", ""))
    elif model == "qwen38-flash-next":
        if quant_dir.startswith("gguf_"):
            variant, quant = "flash-next-gguf", "gguf"
        elif quant_dir == "nvfp4_w4a16":
            variant, quant = "flash-next-nvfp4", "modelopt_mixed"
    elif model == "deepseek-v41-flash-1017":
        if quant_dir.startswith("gguf_"):
            variant, quant = "gsq-rco-coder-iq2-xxs", "none"
    return {"MODEL_FAMILY": family, "MODEL_VARIANT": variant, "QUANTIZATION": quant}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    field = ""
    directory = ""
    profile_relative = ""
    while args:
        arg = args.pop(0)
        if arg == "--field" and args:
            field = args.pop(0)
        elif arg.startswith("--field="):
            field = arg.split("=", 1)[1]
        elif arg == "--dir" and args:
            directory = args.pop(0)
        elif arg.startswith("--dir="):
            directory = arg.split("=", 1)[1]
        elif arg == "--profile-relative" and args:
            profile_relative = args.pop(0)
        elif arg.startswith("--profile-relative="):
            profile_relative = arg.split("=", 1)[1]
        else:
            print(f"ERROR: unknown argument: {arg}", file=sys.stderr)
            return 2
    if profile_relative:
        hints = profile_path_metadata_hints(profile_relative)
        if field:
            key = {"family": "MODEL_FAMILY", "variant": "MODEL_VARIANT", "quantization": "QUANTIZATION"}.get(field)
            if key is None:
                print("ERROR: --field must be family, quantization, or variant", file=sys.stderr)
                return 2
            print(hints[key])
        else:
            for key, value in hints.items():
                print(f"{key}={value}")
        return 0
    if not directory:
        print("ERROR: --dir or --profile-relative is required", file=sys.stderr)
        return 2
    family = detect_family(directory)
    quantization = detect_quantization(directory, family)
    variant = detect_variant(directory, family, quantization)
    values = {
        "family": family,
        "family-authoritative": detect_family_authoritative(directory),
        "quantization": quantization,
        "variant": variant,
    }
    if field:
        if field not in values:
            print("ERROR: --field must be family, family-authoritative, quantization, or variant", file=sys.stderr)
            return 2
        print(values[field])
        return 0
    for key, value in values.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
