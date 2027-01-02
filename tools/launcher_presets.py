#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""User-owned Launcher instance presets.

An instance preset is a portable snapshot of one Launcher configuration:
route/profile parameters, model and draft paths, service endpoint settings,
GPU topology, chat/reasoning defaults and any explicit launcher overrides.
Presets are deliberately stored outside the repository by default so they do
not ship with the project and stay private to the user.

The module is shared by ``launcher.sh`` (through its small command line
interface) and the Launcher console (through :class:`PresetStore`).  It never
executes or sources preset content.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = "vllm-2080ti.instance-preset"
VERSION = 1
MAX_PRESET_BYTES = 4 * 1024 * 1024

# Keys that describe this machine's launcher invocation rather than the
# instance shown to the user.  They must not travel between installations.
NON_PORTABLE_KEYS = {
    "LOG_DIR",
    "STATE_FILE",
    "RUNTIME_ROOT",
    "PROFILE_DIR",
    "TEMPLATE_DIR",
    "LAUNCHER_UI_STATE",
    "LAUNCHER_INSTANCE_FILE",
    "LAUNCHER_INSTANCE_PRESET_DIR",
}

# Environment variables that could alter shell or interpreter behaviour when
# exported from an imported preset.  Launcher service settings never need
# these names.
DENIED_KEYS = {
    "PATH",
    "HOME",
    "SHELL",
    "IFS",
    "BASH_ENV",
    "ENV",
    "CDPATH",
    "GLOBIGNORE",
    "PROMPT_COMMAND",
    "PS4",
    "BASHOPTS",
    "SHELLOPTS",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "PERL5LIB",
    "RUBYLIB",
    "NODE_PATH",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "DOCKER_HOST",
    "DOCKER_CONFIG",
    "DOCKER_BUILDKIT",
    "VLLM_DOCKER_IMAGE",
    "VLLM_DOCKER_COMMAND",
    "SELECTED_GPU_CAPS_VALUE",
    "EFFECTIVE_ARCH_MODE",
    "EFFECTIVE_GPU_CAPS_DISPLAY",
    "EFFECTIVE_SM75_FEATURES_ENABLED",
}
DENIED_PREFIXES = (
    "LD_",
    "PYTHON",
    "BASH_",
    "SHELL_",
    "GIT_",
    "LAUNCHER_",
    "GPU_CAPS_CACHE_",
    "EFFECTIVE_GPU_ARCH_",
    "SM75_GATE_",
)

# Human-friendly ordering.  Unknown valid keys keep their insertion order after
# these entries.
PREFERRED_KEY_ORDER: tuple[str, ...] = (
    "MODEL_DIR",
    "SERVED_NAME",
    "SPECULATIVE_MODEL",
    "MODEL_FAMILY",
    "MODEL_VARIANT",
    "QUANTIZATION",
    "PROFILE",
    "PROFILE_FILE",
    "MODE",
    "EXPERIMENTAL",
    "GPU_DEVICES",
    "DP_SIZE",
    "TP_SIZE",
    "PP_SIZE",
    "GPU_UTIL",
    "PORT",
    "SERVICE_SCOPE",
    "API_ALLOWED_ORIGINS",
    "MAX_MODEL_LEN",
    "KV_CACHE_DTYPE",
    "KV_CACHE_MIB",
    "MAX_BATCHED_TOKENS",
    "MAX_NUM_SEQS",
    "LONG_PREFILL_TOKEN_THRESHOLD",
    "PREFILL_SCHEDULE_INTERVAL",
    "SPECULATIVE_METHOD",
    "SPECULATIVE_TOKENS",
    "SPECULATIVE_DRAFT_SAMPLE_METHOD",
    "MESSAGE_TYPE",
    "REASONING_MODE",
    "REASONING_PARSER",
    "REASONING_BUDGET",
    "REPETITION_PENALTY",
    "CHAT_TEMPLATE_FILE",
    "CHAT_TEMPLATE_PRESET",
    "DEFAULT_CHAT_TEMPLATE_KWARGS",
    "THINKING_HISTORY",
    "ENABLE_AUTO_TOOL_CHOICE",
    "TOOL_CALL_PARSER",
    "TOOL_PARSER_PLUGIN",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING",
    "ENABLE_PREFIX_CACHING",
    "DISABLE_PREFIX_CACHING",
    "START_TIMEOUT",
)


class PresetError(RuntimeError):
    """Raised when a preset cannot be parsed, validated or stored."""


@dataclass
class PresetInfo:
    id: str
    name: str
    path: Path
    model_dir: str = ""
    served_name: str = ""
    port: str = ""
    service_scope: str = ""
    model_family: str = ""
    profile: str = ""
    created_at: str = ""
    updated_at: str = ""

    @property
    def label(self) -> str:
        return self.name or self.id


def default_preset_dir(ui_state_path: Path | None = None) -> Path:
    """Return the default user-owned preset directory.

    The repository is never used as the default location.  Console callers
    pass their UI state path so custom ``LAUNCHER_UI_STATE`` setups keep their
    presets beside the rest of their console state.
    """

    override = os.environ.get("LAUNCHER_INSTANCE_PRESET_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if ui_state_path is not None:
        return Path(ui_state_path).expanduser().with_name("instance-presets")
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if base:
        return Path(base).expanduser() / "vllm-2080ti" / "instance-presets"
    return Path.home() / ".config" / "vllm-2080ti" / "instance-presets"


def normalize_preset_name(name: str) -> str:
    """Return a safe, stable filename stem for a preset display name."""

    text = str(name or "").strip()
    if not text:
        raise PresetError("instance preset name cannot be empty")
    if any(ord(char) < 32 for char in text):
        raise PresetError("instance preset name contains control characters")
    stem = text
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    slug = re.sub(r"[^\w.-]+", "-", stem, flags=re.UNICODE).strip(".-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug or slug in {".", ".."}:
        raise PresetError(f"invalid instance preset name: {name!r}")
    if len(slug) > 80:
        slug = slug[:80].rstrip(".-")
    if not slug:
        raise PresetError(f"invalid instance preset name: {name!r}")
    return slug


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _key_allowed(key: str) -> bool:
    if key in NON_PORTABLE_KEYS or key.startswith("LAST_"):
        return False
    if key == "launcher_state_version":
        return False
    if key in DENIED_KEYS:
        return False
    if any(key.startswith(prefix) for prefix in DENIED_PREFIXES):
        return False
    return bool(re.fullmatch(r"[A-Z][A-Z0-9_]*", key))


def normalize_values(raw: Mapping[str, Any], *, strict: bool = True) -> dict[str, str]:
    """Validate preset values, dropping non-portable runtime fields."""

    if not isinstance(raw, Mapping):
        raise PresetError("preset values must be an object")
    cleaned: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise PresetError("preset setting names must be strings")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise PresetError(f"invalid preset setting name: {key!r}")
        upper = key.upper()
        if not _key_allowed(upper):
            # Non-portable launcher paths and internal fields are silently
            # ignored; shell-control variables are rejected below.
            if upper in NON_PORTABLE_KEYS or upper.startswith("LAST_") or upper == "LAUNCHER_STATE_VERSION":
                continue
            if upper in DENIED_KEYS or any(upper.startswith(prefix) for prefix in DENIED_PREFIXES):
                if not strict:
                    continue
                raise PresetError(f"unsupported preset setting: {key}")
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", upper):
                raise PresetError(f"invalid preset setting name: {key!r}")
            # Unknown settings are allowed only as long as they are safe env
            # names; launcher `--set KEY=VALUE` uses the same namespace.
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple, set)):
            raise PresetError(f"preset setting {key} must be a scalar value")
        if isinstance(value, bool):
            text = "1" if value else "0"
        else:
            text = str(value)
        if "\x00" in text:
            raise PresetError(f"preset setting {key} contains a NUL byte")
        if any(ch in text for ch in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
            raise PresetError(
                f"preset setting {key} must not contain line breaks or Unicode line separators"
            )
        cleaned[upper] = text
    return cleaned


def _ordered_values(values: Mapping[str, str]) -> dict[str, str]:
    ordered: dict[str, str] = {}
    for key in PREFERRED_KEY_ORDER:
        if key in values:
            ordered[key] = values[key]
    for key in values:
        if key not in ordered:
            ordered[key] = values[key]
    return ordered


def _parse_shell_state(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    # State records are LF-delimited; do not split on Unicode line separators
    # that may appear inside a quoted value.
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        raw_value = raw_value.strip()
        try:
            parts = shlex.split(raw_value, posix=True)
            parsed = parts[0] if len(parts) == 1 else (" ".join(parts) if parts else "")
        except ValueError as exc:
            raise PresetError(f"invalid shell quoting for {key}: {exc}") from exc
        values[key] = parsed
    return values


def _read_payload(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise PresetError(f"cannot read preset {path}: {exc}") from exc
    if size > MAX_PRESET_BYTES:
        raise PresetError(f"preset is too large ({size} bytes): {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PresetError(f"cannot read preset {path}: {exc}") from exc
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        # Also accept a legacy launcher state file or a hand-written KEY=VALUE
        # snapshot; it is parsed without executing shell code.
        values = normalize_values(_parse_shell_state(text))
        if not values:
            raise PresetError(f"no settings found in preset file: {path}")
        return {"schema": SCHEMA, "version": VERSION, "name": path.stem, "values": values}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PresetError(f"preset is not valid JSON ({path}): {exc}") from exc
    if not isinstance(payload, dict):
        raise PresetError(f"preset must be a JSON object: {path}")
    schema = payload.get("schema")
    if schema is not None and schema != SCHEMA:
        raise PresetError(f"unsupported preset schema {schema!r} in {path}")
    version = payload.get("version", VERSION)
    try:
        version_number = int(version)
    except (TypeError, ValueError) as exc:
        raise PresetError(f"invalid preset version {version!r} in {path}") from exc
    if version_number < 1 or version_number > VERSION:
        raise PresetError(f"unsupported preset version {version} in {path}")
    values = payload.get("values")
    if not isinstance(values, dict):
        raise PresetError(f"preset has no values object: {path}")
    cleaned = normalize_values(values)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "name": str(payload.get("name") or path.stem),
        "created_at": str(payload.get("created_at") or ""),
        "updated_at": str(payload.get("updated_at") or ""),
        "launcher_version": str(payload.get("launcher_version") or ""),
        "explicit": [str(key) for key in payload.get("explicit", []) if isinstance(key, str)]
        if isinstance(payload.get("explicit"), list)
        else [],
        "values": cleaned,
    }


class PresetStore:
    """Read and write user-owned instance preset files."""

    def __init__(self, root: Path | None = None, *, ui_state_path: Path | None = None):
        if root is not None:
            self.root = Path(root).expanduser()
        elif ui_state_path is not None:
            self.root = default_preset_dir(ui_state_path)
        else:
            self.root = default_preset_dir()
        self.root = self.root.resolve()

    def _ensure_root(self) -> None:
        existed = self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        if not existed:
            try:
                self.root.chmod(0o700)
            except OSError:
                pass

    def path_for(self, ident: str) -> Path:
        return self.root / f"{normalize_preset_name(ident)}.json"

    def _find(self, name_or_path: str) -> tuple[Path, dict[str, Any]]:
        text = str(name_or_path or "").strip()
        if not text:
            raise PresetError("instance preset name or path is required")
        candidate = Path(text).expanduser()
        if candidate.is_file():
            payload = _read_payload(candidate)
            payload["_path"] = candidate.resolve()
            return candidate.resolve(), payload
        # Display-name or file-stem lookup, case-insensitive.
        direct = self.root / f"{normalize_preset_name(text)}.json"
        if direct.is_file():
            payload = _read_payload(direct)
            payload["_path"] = direct
            return direct, payload
        if self.root.is_dir():
            wanted = text.casefold()
            for path in sorted(self.root.glob("*.json")):
                if path.name.startswith("."):
                    continue
                try:
                    payload = _read_payload(path)
                except PresetError:
                    continue
                names = {
                    path.stem.casefold(),
                    str(payload.get("name", "")).casefold(),
                }
                if wanted in names:
                    payload["_path"] = path.resolve()
                    return path.resolve(), payload
        raise PresetError(f"instance preset not found: {text} (looked in {self.root})")

    def resolve_path(self, name_or_path: str) -> Path:
        path, _ = self._find(name_or_path)
        return path

    def exists(self, name: str) -> bool:
        try:
            self._find(name)
            return True
        except PresetError:
            return False

    def load(self, name_or_path: str) -> dict[str, Any]:
        path, payload = self._find(name_or_path)
        payload = dict(payload)
        payload["path"] = str(path)
        return payload

    def info(self, name_or_path: str) -> PresetInfo:
        path, payload = self._find(name_or_path)
        values = payload.get("values", {})
        return PresetInfo(
            id=path.stem,
            name=str(payload.get("name") or path.stem),
            path=path,
            model_dir=str(values.get("MODEL_DIR", "")),
            served_name=str(values.get("SERVED_NAME", "")),
            port=str(values.get("PORT", "")),
            service_scope=str(values.get("SERVICE_SCOPE", "")),
            model_family=str(values.get("MODEL_FAMILY", "")),
            profile=str(values.get("PROFILE", "")),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or payload.get("created_at") or ""),
        )

    def list(self) -> list[PresetInfo]:
        infos: list[PresetInfo] = []
        if not self.root.is_dir():
            return infos
        for path in sorted(self.root.glob("*.json"), key=lambda item: item.name.casefold()):
            if path.name.startswith("."):
                continue
            try:
                payload = _read_payload(path)
            except PresetError:
                continue
            values = payload.get("values", {})
            infos.append(
                PresetInfo(
                    id=path.stem,
                    name=str(payload.get("name") or path.stem),
                    path=path,
                    model_dir=str(values.get("MODEL_DIR", "")),
                    served_name=str(values.get("SERVED_NAME", "")),
                    port=str(values.get("PORT", "")),
                    service_scope=str(values.get("SERVICE_SCOPE", "")),
                    model_family=str(values.get("MODEL_FAMILY", "")),
                    profile=str(values.get("PROFILE", "")),
                    created_at=str(payload.get("created_at") or ""),
                    updated_at=str(payload.get("updated_at") or payload.get("created_at") or ""),
                )
            )
        infos.sort(key=lambda item: item.name.casefold())
        return infos

    def save(
        self,
        name: str,
        values: Mapping[str, Any],
        *,
        explicit: Sequence[str] | None = None,
        launcher_version: str = "",
        created_at: str = "",
        updated_at: str = "",
    ) -> PresetInfo:
        display_name = str(name or "").strip()
        safe_name = normalize_preset_name(display_name)
        # Live launcher environments may contain shell/control variables that
        # came from the caller's shell; they are not user service settings and
        # are skipped instead of making a save fail.
        cleaned = _ordered_values(normalize_values(values, strict=False))
        if not cleaned:
            raise PresetError("instance preset has no settings to save")
        self._ensure_root()
        target = self.root / f"{safe_name}.json"
        # Reuse an existing file when only the capitalization/punctuation of the
        # display name changed, so overwriting does not create a duplicate.
        if not target.is_file() and self.root.is_dir():
            for candidate in sorted(self.root.glob("*.json")):
                if candidate.name.startswith("."):
                    continue
                try:
                    candidate_payload = _read_payload(candidate)
                except PresetError:
                    continue
                candidate_name = str(candidate_payload.get("name") or candidate.stem)
                if (
                    candidate_name.casefold() == display_name.casefold()
                    or candidate.stem.casefold() == safe_name.casefold()
                ):
                    target = candidate
                    safe_name = candidate.stem
                    break
        previous_created = ""
        if target.is_file():
            try:
                previous_created = str(_read_payload(target).get("created_at") or "")
            except PresetError:
                previous_created = ""
        stamp = _now_iso()
        payload = {
            "schema": SCHEMA,
            "version": VERSION,
            "name": display_name,
            "created_at": created_at or previous_created or stamp,
            "updated_at": updated_at or stamp,
            "launcher_version": launcher_version,
            "explicit": sorted({str(key) for key in (explicit or []) if str(key)}),
            "values": cleaned,
        }
        self._write_json(target, payload)
        return PresetInfo(
            id=safe_name,
            name=display_name,
            path=target,
            model_dir=str(cleaned.get("MODEL_DIR", "")),
            served_name=str(cleaned.get("SERVED_NAME", "")),
            port=str(cleaned.get("PORT", "")),
            service_scope=str(cleaned.get("SERVICE_SCOPE", "")),
            model_family=str(cleaned.get("MODEL_FAMILY", "")),
            profile=str(cleaned.get("PROFILE", "")),
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
        )

    def _write_json(self, target: Path, payload: dict[str, Any]) -> None:
        tmp = target.with_name(target.name + ".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            try:
                tmp.chmod(0o600)
            except OSError:
                pass
            os.replace(tmp, target)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise PresetError(f"cannot write preset {target}: {exc}") from exc

    def delete(self, name: str) -> Path:
        path, _ = self._find(name)
        if self.root not in path.parents and path != self.root:
            # A path outside the preset store can be loaded, but deletion is
            # limited to the managed directory.
            raise PresetError(f"preset is outside the managed preset directory: {path}")
        try:
            path.unlink()
        except OSError as exc:
            raise PresetError(f"cannot delete preset {path}: {exc}") from exc
        return path

    def export(self, name_or_path: str, destination: str) -> Path:
        payload = self.load(name_or_path)
        payload.pop("path", None)
        payload.pop("_path", None)
        dest = Path(destination).expanduser()
        if dest.exists() and dest.is_dir():
            raise PresetError(f"export destination is a directory: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if len(text.encode("utf-8")) > MAX_PRESET_BYTES:
            raise PresetError("preset is too large to export")
        try:
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            try:
                tmp.chmod(0o600)
            except OSError:
                pass
            os.replace(tmp, dest)
        except OSError as exc:
            raise PresetError(f"cannot export preset to {dest}: {exc}") from exc
        return dest

    def import_file(self, source: str, *, name: str = "", overwrite: bool = True) -> tuple[PresetInfo, bool]:
        src = Path(source).expanduser()
        if not src.is_file():
            raise PresetError(f"preset file not found: {src}")
        payload = _read_payload(src)
        display_name = str(name or payload.get("name") or src.stem).strip()
        existed = False
        try:
            existing_path, _ = self._find(display_name)
            existed = existing_path.parent == self.root
        except PresetError:
            existed = False
        if existed and not overwrite:
            raise PresetError(f"instance preset already exists: {display_name}")
        info = self.save(
            display_name,
            payload.get("values", {}),
            explicit=payload.get("explicit", []),
            launcher_version=str(payload.get("launcher_version") or ""),
            created_at=str(payload.get("created_at") or ""),
            updated_at=str(payload.get("updated_at") or _now_iso()),
        )
        return info, existed


# ---------------------------------------------------------------------------
# Command line interface used by launcher.sh
# ---------------------------------------------------------------------------


def _emit_nul(values: Mapping[str, str]) -> None:
    out = sys.stdout.buffer
    for key, value in values.items():
        out.write(key.encode("utf-8"))
        out.write(b"\0")
        out.write(str(value).encode("utf-8"))
        out.write(b"\0")
    out.flush()


def _read_nul_pairs() -> dict[str, str]:
    data = sys.stdin.buffer.read()
    if not data:
        raise PresetError("no settings received on standard input")
    chunks = data.split(b"\0")
    if chunks and chunks[-1] == b"":
        chunks = chunks[:-1]
    if len(chunks) % 2 != 0:
        raise PresetError("malformed setting stream on standard input")
    values: dict[str, str] = {}
    for idx in range(0, len(chunks), 2):
        try:
            key = chunks[idx].decode("utf-8")
            value = chunks[idx + 1].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PresetError("preset settings must be UTF-8") from exc
        values[key] = value
    return values


def _format_list(store: PresetStore, as_json: bool) -> str:
    infos = store.list()
    if as_json:
        return json.dumps(
            [
                {
                    "id": info.id,
                    "name": info.name,
                    "path": str(info.path),
                    "model_dir": info.model_dir,
                    "served_name": info.served_name,
                    "port": info.port,
                    "service_scope": info.service_scope,
                    "model_family": info.model_family,
                    "profile": info.profile,
                    "created_at": info.created_at,
                    "updated_at": info.updated_at,
                }
                for info in infos
            ],
            ensure_ascii=False,
            indent=2,
        )
    if not infos:
        return f"No instance presets found in {store.root}."
    lines = [f"Instance presets in {store.root}:"]
    for info in infos:
        model = Path(info.model_dir).name if info.model_dir else "-"
        endpoint = f":{info.port}" if info.port else "-"
        if info.service_scope:
            endpoint += f" ({info.service_scope})"
        profile = info.profile or "manual"
        lines.append(f"  {info.name}  [{model} {endpoint}, profile={profile}]")
        lines.append(f"    {info.path}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage user-owned Launcher instance presets.")
    parser.add_argument("--dir", default="", help="Preset directory (defaults to LAUNCHER_INSTANCE_PRESET_DIR or the user config directory)")
    sub = parser.add_subparsers(dest="command", required=True)

    path_cmd = sub.add_parser("path", help="Print the resolved path for a preset")
    path_cmd.add_argument("name")

    emit_cmd = sub.add_parser("emit-nul", help="Emit key/NUL/value/NUL pairs")
    emit_cmd.add_argument("name")

    explicit_cmd = sub.add_parser("emit-explicit", help="Emit one explicitly overridden key per line")
    explicit_cmd.add_argument("name")

    save_cmd = sub.add_parser("save", help="Save key/NUL/value/NUL pairs from stdin")
    save_cmd.add_argument("--name", required=True)
    save_cmd.add_argument("--explicit", default="")
    save_cmd.add_argument("--launcher-version", default="")

    list_cmd = sub.add_parser("list", help="List saved presets")
    list_cmd.add_argument("--json", action="store_true")

    delete_cmd = sub.add_parser("delete", help="Delete a saved preset")
    delete_cmd.add_argument("name")

    export_cmd = sub.add_parser("export", help="Export a preset to a JSON file")
    export_cmd.add_argument("name")
    export_cmd.add_argument("destination")

    import_cmd = sub.add_parser("import", help="Import a preset file")
    import_cmd.add_argument("source")
    import_cmd.add_argument("--name", default="")

    args = parser.parse_args(argv)
    root = Path(args.dir).expanduser() if args.dir else None
    store = PresetStore(root)
    try:
        if args.command == "path":
            print(store.resolve_path(args.name))
        elif args.command == "emit-nul":
            payload = store.load(args.name)
            _emit_nul(payload["values"])
        elif args.command == "emit-explicit":
            payload = store.load(args.name)
            for key in payload.get("explicit", []):
                print(key)
        elif args.command == "save":
            values = _read_nul_pairs()
            explicit = [item for item in re.split(r"[\s,]+", args.explicit) if item]
            info = store.save(
                args.name,
                values,
                explicit=explicit,
                launcher_version=args.launcher_version,
            )
            print(f"Saved instance preset '{info.name}': {info.path}")
        elif args.command == "list":
            print(_format_list(store, args.json))
        elif args.command == "delete":
            path = store.delete(args.name)
            print(f"Deleted instance preset '{args.name}': {path}")
        elif args.command == "export":
            dest = store.export(args.name, args.destination)
            print(f"Exported instance preset '{args.name}' to {dest}")
        elif args.command == "import":
            info, existed = store.import_file(args.source, name=args.name, overwrite=True)
            verb = "Updated" if existed else "Imported"
            print(f"{verb} instance preset '{info.name}': {info.path}")
        else:  # pragma: no cover - argparse enforces known commands
            parser.error(f"unknown command: {args.command}")
    except (PresetError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
