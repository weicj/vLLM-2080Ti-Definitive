#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only preflight checks for a resolved launcher configuration.

The launcher resolves profiles, modes and derived defaults before calling this
tool.  The checks here focus on host readiness that can fail late and
expensively after model loading has started: checkpoint visibility, writable
paths, port conflicts, Docker image presence, GPU availability and disk KV
cache storage.  No configuration is modified and no server is started.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_GPU_QUERY = (
    "index,uuid,name,compute_cap,memory.total,memory.free,memory.used,utilization.gpu"
)


def _record(
    checks: list[dict[str, Any]],
    check_id: str,
    status: str,
    message: str,
    **details: Any,
) -> None:
    entry: dict[str, Any] = {
        "id": check_id,
        "status": status,
        "message": message,
    }
    if details:
        entry["details"] = details
    checks.append(entry)


def _nearest_existing(path: Path) -> Path | None:
    current = path
    while True:
        if current.exists():
            return current
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _check_directory(
    checks: list[dict[str, Any]],
    check_id: str,
    path_text: str,
    *,
    label: str,
) -> None:
    if not path_text:
        _record(checks, check_id, "fail", f"{label} path is empty")
        return
    path = Path(path_text).expanduser()
    if path.exists():
        if not path.is_dir():
            _record(checks, check_id, "fail", f"{label} is not a directory: {path}")
            return
        if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            _record(
                checks,
                check_id,
                "fail",
                f"{label} is not readable/writable/searchable: {path}",
            )
            return
        _record(checks, check_id, "pass", f"{label} is writable: {path}", path=str(path))
        return
    ancestor = _nearest_existing(path)
    if ancestor is None or not ancestor.is_dir():
        _record(checks, check_id, "fail", f"{label} has no writable parent: {path}")
        return
    if not os.access(ancestor, os.W_OK | os.X_OK):
        _record(
            checks,
            check_id,
            "fail",
            f"{label} cannot be created; parent is not writable: {ancestor}",
        )
        return
    _record(
        checks,
        check_id,
        "pass",
        f"{label} will be created under writable parent: {ancestor}",
        path=str(path),
    )


def _check_state_file(checks: list[dict[str, Any]], path_text: str) -> None:
    if not path_text:
        _record(checks, "paths.state_file", "fail", "state file path is empty")
        return
    path = Path(path_text).expanduser()
    if path.exists():
        if not path.is_file():
            _record(checks, "paths.state_file", "fail", f"state file is not a file: {path}")
            return
        if not os.access(path, os.W_OK):
            _record(checks, "paths.state_file", "fail", f"state file is not writable: {path}")
            return
        _record(checks, "paths.state_file", "pass", f"state file is writable: {path}")
        return
    _check_directory(checks, "paths.state_file", str(path.parent), label="state file directory")


def _check_model(checks: list[dict[str, Any]], model_dir: str) -> None:
    if not model_dir:
        _record(checks, "model.directory", "fail", "MODEL_DIR is empty")
        return
    root = Path(model_dir).expanduser()
    if not root.exists():
        _record(checks, "model.directory", "fail", f"model directory does not exist: {root}")
        return
    if not root.is_dir():
        _record(checks, "model.directory", "fail", f"model path is not a directory: {root}")
        return
    if not os.access(root, os.R_OK | os.X_OK):
        _record(checks, "model.directory", "fail", f"model directory is not readable: {root}")
        return
    config_present = (root / "config.json").is_file()
    if not config_present:
        _record(
            checks,
            "model.directory",
            "warn",
            "model directory is readable but has no top-level config.json",
            path=str(root),
        )
        return
    _record(
        checks,
        "model.directory",
        "pass",
        f"model directory is readable and has config.json: {root}",
        path=str(root),
    )


def _looks_like_local_path(value: str) -> bool:
    return (
        os.path.isabs(value)
        or value.startswith(("./", "../", "~"))
        or value in (".", "..")
    )


def _check_draft_model(checks: list[dict[str, Any]], draft_model: str) -> None:
    if not draft_model:
        _record(checks, "model.draft", "pass", "no separate draft checkpoint required")
        return
    path = Path(draft_model).expanduser()
    if path.exists():
        if not path.is_dir():
            _record(
                checks,
                "model.draft",
                "fail",
                f"draft model path is not a directory: {path}",
            )
            return
        if not os.access(path, os.R_OK | os.X_OK):
            _record(checks, "model.draft", "fail", f"draft model directory is not readable: {path}")
            return
        _record(
            checks,
            "model.draft",
            "pass",
            f"draft model directory is readable: {path}",
            path=str(path),
        )
        return
    if _looks_like_local_path(draft_model):
        _record(
            checks,
            "model.draft",
            "fail",
            f"local draft model directory does not exist: {path}",
        )
        return
    _record(
        checks,
        "model.draft",
        "warn",
        "draft model is not a local directory; assuming a configured remote/cached model id",
        draft_model=draft_model,
    )


def _check_profile(checks: list[dict[str, Any]], profile: str, profile_file: str) -> None:
    if not profile_file:
        if profile:
            _record(
                checks,
                "config.profile",
                "warn",
                "profile was named but no resolved profile file was provided to preflight",
                profile=profile,
            )
        else:
            _record(checks, "config.profile", "pass", "launcher is using manual configuration")
        return
    path = Path(profile_file).expanduser()
    if not path.is_file() or not os.access(path, os.R_OK):
        _record(
            checks,
            "config.profile",
            "fail",
            f"resolved profile file is not readable: {path}",
            profile=profile,
        )
        return
    _record(
        checks,
        "config.profile",
        "pass",
        f"profile file is readable: {path}",
        profile=profile,
        path=str(path),
    )


def _port_unavailable_reason(port: int) -> str | None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        try:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return "a TCP listener is already accepting connections on 127.0.0.1"
        except OSError:
            pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return "binding 0.0.0.0 failed with EADDRINUSE"
            if exc.errno == errno.EACCES:
                return "cannot bind this port without additional privileges"
            return f"bind test failed: {exc}"
    finally:
        sock.close()
    return None


def _check_port(checks: list[dict[str, Any]], port_text: str) -> None:
    try:
        port = int(port_text)
    except ValueError:
        _record(checks, "port.available", "fail", f"invalid port: {port_text!r}")
        return
    if not 1 <= port <= 65535:
        _record(checks, "port.available", "fail", f"port out of range: {port}")
        return
    reason = _port_unavailable_reason(port)
    if reason is not None:
        _record(checks, "port.available", "fail", f"TCP port {port} is not available: {reason}")
        return
    _record(checks, "port.available", "pass", f"TCP port {port} is available", port=port)


def _check_docker(
    checks: list[dict[str, Any]],
    docker_command: str,
    docker_image: str,
    *,
    require_thinking_history: bool = False,
) -> None:
    if not docker_image:
        _record(checks, "runtime.image", "fail", "runtime Docker image is empty")
        return
    try:
        command = shlex.split(docker_command or "docker")
    except ValueError as exc:
        _record(checks, "runtime.image", "fail", f"cannot parse Docker command: {exc}")
        return
    if not command:
        _record(checks, "runtime.image", "fail", "Docker command is empty")
        return
    executable = shutil.which(command[0])
    if executable is None:
        _record(
            checks,
            "runtime.image",
            "fail",
            f"Docker command not found: {command[0]}",
        )
        return
    command[0] = executable
    inspect = [*command, "image", "inspect"]
    if require_thinking_history:
        label = '{{ index .Config.Labels "io.github.weicj.vllm.thinking-history" }}'
        inspect.extend(["--format", label])
    try:
        result = subprocess.run(
            [*inspect, docker_image],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _record(checks, "runtime.image", "fail", f"Docker image inspect failed: {exc}")
        return
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        hint = "run ./build.sh first" if "No such image" in (result.stderr or "") else "check Docker daemon permission"
        _record(
            checks,
            "runtime.image",
            "fail",
            f"runtime image is unavailable: {docker_image} ({hint})",
            returncode=result.returncode,
            stderr=detail[-1] if detail else "",
        )
        return
    if require_thinking_history and result.stdout.strip() != "1":
        _record(
            checks,
            "runtime.image",
            "fail",
            f"Rebuild {docker_image} with ./build.sh for thinking history "
            "or select --thinking-history native.",
        )
        return
    _record(
        checks,
        "runtime.image",
        "pass",
        f"runtime image is present: {docker_image}",
        image=docker_image,
    )


def _parse_int(value: str, default: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _gpu_tokens(devices: str) -> list[str]:
    return [token.strip() for token in devices.replace(" ", "").split(",") if token.strip()]


def _match_gpu(token: str, gpus: list[dict[str, Any]]) -> dict[str, Any] | None:
    for gpu in gpus:
        if token == str(gpu["index"]) or token == gpu["uuid"]:
            return gpu
    if token.startswith("GPU-"):
        for gpu in gpus:
            if gpu["uuid"].startswith(token):
                return gpu
    return None


def _parse_compute_cap(value: str) -> tuple[int, int] | None:
    text = str(value or "").strip().lower().replace("sm", "").strip(" _-")
    if not text or text in {"n/a", "na", "none", "unknown", "-"}:
        return None
    if text.isdigit() and len(text) == 2:
        return int(text[0]), int(text[1])
    try:
        major_text, minor_text = text.split(".", 1)
        major = int(major_text)
        minor = int(minor_text)
    except (TypeError, ValueError):
        return None
    return major, minor


def _classify_compute_caps(caps: list[str]) -> tuple[str, bool]:
    classes: set[str] = set()
    for cap in caps:
        parsed = _parse_compute_cap(cap)
        if parsed is None:
            classes.add("unknown")
        elif parsed == (7, 5):
            classes.add("sm75")
        elif parsed >= (8, 0):
            classes.add("non_sm75")
        else:
            classes.add("unsupported_legacy")
    if "unsupported_legacy" in classes:
        arch_class = "unsupported_legacy"
    elif "non_sm75" in classes:
        arch_class = "non_sm75"
    elif "unknown" in classes:
        arch_class = "unknown"
    elif "sm75" in classes:
        arch_class = "sm75"
    else:
        arch_class = "unknown"
    mixed = len(classes) > 1
    return arch_class, mixed


def _record_arch_mode(
    checks: list[dict[str, Any]],
    gpus: list[dict[str, Any]],
    force_sm75: bool,
) -> dict[str, Any]:
    caps = [str(gpu.get("compute_cap", "")) for gpu in gpus]
    arch_class, mixed = _classify_compute_caps(caps)
    if arch_class == "sm75":
        arch_mode = "sm75_native"
    elif force_sm75:
        arch_mode = "sm75_forced"
    else:
        arch_mode = "mainline_compat"
    selected_caps = [
        {"index": gpu.get("index"), "compute_cap": gpu.get("compute_cap", "")}
        for gpu in gpus
    ]
    if arch_mode == "sm75_native":
        _record(
            checks,
            "gpu.arch_mode",
            "pass",
            "arch mode: sm75_native (all selected GPUs are SM75; SM75 features enabled)",
            arch_mode=arch_mode,
            arch_class=arch_class,
            mixed=mixed,
            compute_caps=selected_caps,
        )
    elif arch_mode == "sm75_forced":
        _record(
            checks,
            "gpu.arch_mode",
            "warn",
            "arch mode: sm75_forced (SM75 features forcibly enabled on non-SM75 GPU; compatibility and quality issues are your own risk)",
            arch_mode=arch_mode,
            arch_class=arch_class,
            mixed=mixed,
            compute_caps=selected_caps,
        )
    else:
        reason = {
            "non_sm75": "non-SM75 GPU selected; mainline compatibility parameters active; SM75-only settings saved but not applied",
            "unsupported_legacy": "selected GPU is older than SM75; mainline compatibility mode may fail",
            "unknown": "compute capability unknown; treating as mainline compatibility for safety",
            "sm75": "mixed SM75/non-SM75 selection; whole instance uses mainline compatibility mode",
        }.get(arch_class, "mainline compatibility mode")
        if mixed:
            reason = "mixed SM75 and non-SM75 GPUs; the whole instance uses mainline compatibility mode"
        _record(
            checks,
            "gpu.arch_mode",
            "warn",
            f"arch mode: mainline_compat ({reason}; repository image still in use)",
            arch_mode=arch_mode,
            arch_class=arch_class,
            mixed=mixed,
            compute_caps=selected_caps,
        )
    return {
        "arch_mode": arch_mode,
        "arch_class": arch_class,
        "mixed": mixed,
        "compute_caps": selected_caps,
    }


def _check_gpus(
    checks: list[dict[str, Any]],
    gpu_devices: str,
    tp_size: str,
    pp_size: str,
    dp_size: str,
    force_sm75: bool = False,
) -> dict[str, Any]:
    def unknown_tokens(tokens: list[str]) -> list[dict[str, Any]]:
        if tokens:
            return [{"index": token, "compute_cap": ""} for token in tokens]
        return [{"index": None, "compute_cap": ""}]

    def fail_with_arch_mode(payload: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return _record_arch_mode(
            checks,
            payload if payload is not None else unknown_tokens(_gpu_tokens(gpu_devices)),
            force_sm75,
        )

    executable = shutil.which("nvidia-smi")
    if executable is None:
        _record(
            checks,
            "gpu.devices",
            "warn",
            "nvidia-smi not available; skipped GPU visibility and memory checks",
        )
        return fail_with_arch_mode()
    try:
        result = subprocess.run(
            [
                executable,
                f"--query-gpu={_GPU_QUERY}",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _record(checks, "gpu.devices", "fail", f"nvidia-smi query failed: {exc}")
        return fail_with_arch_mode()
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        _record(
            checks,
            "gpu.devices",
            "fail",
            "nvidia-smi query returned a non-zero exit status",
            stderr=detail[-1] if detail else "",
        )
        return fail_with_arch_mode()

    gpus: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 8 or not fields[0]:
            continue
        try:
            gpus.append(
                {
                    "index": int(fields[0]),
                    "uuid": fields[1],
                    "name": fields[2],
                    "compute_cap": fields[3],
                    "memory_total_mib": int(float(fields[4])),
                    "memory_free_mib": int(float(fields[5])),
                    "memory_used_mib": int(float(fields[6])),
                    "utilization_gpu": fields[7],
                }
            )
        except ValueError:
            _record(checks, "gpu.devices", "fail", f"cannot parse nvidia-smi output line: {line}")
            return fail_with_arch_mode()
    if not gpus:
        _record(checks, "gpu.devices", "fail", "nvidia-smi reported no GPUs")
        return fail_with_arch_mode()

    tokens = _gpu_tokens(gpu_devices)
    if not tokens:
        _record(
            checks,
            "gpu.devices",
            "warn",
            "no GPU devices were supplied; launcher default device detection will be used",
            available_gpus=len(gpus),
        )
        mode_info = _record_arch_mode(checks, gpus, force_sm75)
        return mode_info

    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    seen_indices: set[int] = set()
    for token in tokens:
        gpu = _match_gpu(token, gpus)
        if gpu is None:
            missing.append(token)
            continue
        if gpu["index"] in seen_indices:
            continue
        seen_indices.add(gpu["index"])
        selected.append(gpu)
    if missing:
        _record(
            checks,
            "gpu.devices",
            "fail",
            f"requested GPU device(s) not visible: {', '.join(missing)}",
            requested=tokens,
            missing=missing,
            available=[gpu["index"] for gpu in gpus],
        )
        return fail_with_arch_mode(
            selected + [{"index": token, "compute_cap": ""} for token in missing]
        )
    _record(
        checks,
        "gpu.devices",
        "pass",
        f"requested GPU device(s) are visible: {', '.join(str(gpu['index']) for gpu in selected)}",
        requested=tokens,
        selected=selected,
    )

    unsupported = [gpu for gpu in selected if gpu["compute_cap"] != "7.5"]
    if unsupported:
        _record(
            checks,
            "gpu.compute_capability",
            "warn",
            "some selected GPUs are not SM75: "
            + ", ".join(f"{gpu['index']}={gpu['compute_cap']}" for gpu in unsupported),
            selected=[
                {"index": gpu["index"], "compute_cap": gpu["compute_cap"]}
                for gpu in selected
            ],
        )
    else:
        _record(
            checks,
            "gpu.compute_capability",
            "pass",
            f"all selected GPUs report SM75 (compute capability 7.5)",
            selected=[
                {"index": gpu["index"], "compute_cap": gpu["compute_cap"]}
                for gpu in selected
            ],
        )
    mode_info = _record_arch_mode(checks, selected, force_sm75)

    idle = [gpu for gpu in selected if gpu["memory_used_mib"] == 0]
    exhausted = [gpu for gpu in selected if gpu["memory_free_mib"] <= 0]
    busy = [gpu for gpu in selected if gpu["memory_used_mib"] > 0]
    memory_details = [
        {
            "index": gpu["index"],
            "memory_total_mib": gpu["memory_total_mib"],
            "memory_free_mib": gpu["memory_free_mib"],
            "memory_used_mib": gpu["memory_used_mib"],
        }
        for gpu in selected
    ]
    if exhausted:
        _record(
            checks,
            "gpu.memory",
            "fail",
            "selected GPU(s) have no free memory: "
            + ", ".join(str(gpu["index"]) for gpu in exhausted),
            gpus=memory_details,
        )
    elif busy:
        _record(
            checks,
            "gpu.memory",
            "warn",
            f"{len(idle)}/{len(selected)} selected GPU(s) are idle; "
            + ", ".join(
                f"GPU{gpu['index']} used {gpu['memory_used_mib']}/{gpu['memory_total_mib']} MiB"
                for gpu in busy
            ),
            gpus=memory_details,
        )
    else:
        _record(
            checks,
            "gpu.memory",
            "pass",
            f"all {len(selected)} selected GPU(s) are idle",
            gpus=memory_details,
        )

    expected = _parse_int(tp_size) * _parse_int(pp_size) * _parse_int(dp_size)
    if len(selected) != expected:
        _record(
            checks,
            "gpu.topology_count",
            "warn",
            f"selected GPU count ({len(selected)}) differs from TP×PP×DP ({expected})",
            selected=len(selected),
            tp_size=tp_size,
            pp_size=pp_size,
            dp_size=dp_size,
        )
    else:
        _record(
            checks,
            "gpu.topology_count",
            "pass",
            f"selected GPU count matches TP×PP×DP ({expected})",
        )
    return mode_info


def _host_mem_available_bytes() -> int | None:
    try:
        lines = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) >= 2:
                try:
                    return int(fields[1]) * 1024
                except ValueError:
                    return None
    return None


def _filesystem_type(path: Path) -> str | None:
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    resolved = str(path.resolve())
    best_mount = ""
    best_type = None
    for line in mounts:
        fields = line.split()
        if len(fields) < 3:
            continue
        mount_point, fs_type = fields[1], fields[2]
        if resolved == mount_point or resolved.startswith(mount_point.rstrip("/") + "/"):
            if len(mount_point) >= len(best_mount):
                best_mount = mount_point
                best_type = fs_type
    return best_type


def _check_disk_kv(checks: list[dict[str, Any]], args: argparse.Namespace) -> None:
    cache_dir = args.kv_disk_cache_dir.strip()
    if not cache_dir:
        _record(checks, "disk_kv.config", "pass", "disk KV cache is disabled")
        return
    if not os.path.isabs(cache_dir):
        _record(
            checks,
            "disk_kv.config",
            "fail",
            f"disk KV cache directory must be an absolute path: {cache_dir}",
        )
        return
    try:
        cpu_bytes = int(args.kv_disk_cpu_bytes)
    except ValueError:
        _record(
            checks,
            "disk_kv.config",
            "fail",
            f"KV_DISK_CPU_BYTES is not an integer: {args.kv_disk_cpu_bytes!r}",
        )
        return
    if cpu_bytes <= 0:
        _record(checks, "disk_kv.config", "fail", "KV_DISK_CPU_BYTES must be positive")
        return
    if not args.checkpoint_fingerprint:
        _record(
            checks,
            "disk_kv.config",
            "fail",
            "checkpoint fingerprint is missing for disk KV cache",
        )
        return
    _record(
        checks,
        "disk_kv.config",
        "pass",
        "disk KV cache configuration is structurally valid",
        checkpoint_fingerprint=args.checkpoint_fingerprint,
    )

    cache_path = Path(cache_dir)
    if cache_path.exists():
        if not cache_path.is_dir():
            _record(
                checks,
                "disk_kv.storage",
                "fail",
                f"disk KV cache path is not a directory: {cache_path}",
            )
            return
        if not os.access(cache_path, os.R_OK | os.W_OK | os.X_OK):
            _record(
                checks,
                "disk_kv.storage",
                "fail",
                f"disk KV cache directory is not readable/writable/searchable: {cache_path}",
            )
            return
        anchor = cache_path
    else:
        ancestor = _nearest_existing(cache_path)
        if ancestor is None or not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            _record(
                checks,
                "disk_kv.storage",
                "fail",
                f"disk KV cache directory cannot be created: {cache_path}",
            )
            return
        anchor = ancestor
    try:
        usage = shutil.disk_usage(anchor)
    except OSError as exc:
        _record(checks, "disk_kv.storage", "fail", f"cannot query disk KV cache storage: {exc}")
        return
    details = {
        "cache_dir": str(cache_path),
        "cpu_bytes": cpu_bytes,
        "disk_free_bytes": usage.free,
        "filesystem_type": _filesystem_type(anchor),
    }
    if usage.free < cpu_bytes:
        _record(
            checks,
            "disk_kv.storage",
            "warn",
            f"free disk ({usage.free} B) is smaller than KV_DISK_CPU_BYTES ({cpu_bytes} B)",
            **details,
        )
    elif details["filesystem_type"] in {"tmpfs", "ramfs", "devtmpfs"}:
        _record(
            checks,
            "disk_kv.storage",
            "warn",
            "disk KV cache is on a RAM-backed filesystem; persistent storage is recommended",
            **details,
        )
    else:
        _record(
            checks,
            "disk_kv.storage",
            "pass",
            f"disk KV cache storage is writable with {usage.free} bytes free",
            **details,
        )
    available = _host_mem_available_bytes()
    if available is not None and cpu_bytes > available * 3 // 4:
        _record(
            checks,
            "disk_kv.host_memory",
            "warn",
            f"KV_DISK_CPU_BYTES ({cpu_bytes} B) exceeds 75% of available host RAM ({available} B)",
            cpu_bytes=cpu_bytes,
            mem_available_bytes=available,
        )
    elif available is not None:
        _record(
            checks,
            "disk_kv.host_memory",
            "pass",
            "host available RAM covers the configured CPU KV staging bytes",
            cpu_bytes=cpu_bytes,
            mem_available_bytes=available,
        )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    _check_model(checks, args.model_dir)
    _check_draft_model(checks, args.draft_model)
    _check_profile(checks, args.profile, args.profile_file)
    _check_directory(checks, "paths.log_dir", args.log_dir, label="log directory")
    _check_state_file(checks, args.state_file)
    if args.runtime_root:
        _check_directory(checks, "paths.runtime_root", args.runtime_root, label="runtime root")
    _check_port(checks, args.port)
    _check_docker(
        checks,
        args.docker_command,
        args.docker_image,
        require_thinking_history=args.require_thinking_history,
    )
    gpu_info = _check_gpus(
        checks,
        args.gpu_devices,
        args.tp_size,
        args.pp_size,
        args.dp_size,
        force_sm75=bool(getattr(args, "force_sm75_features", False)),
    )
    arch_mode = str(
        (gpu_info or {}).get("arch_mode")
        or ("sm75_forced" if bool(getattr(args, "force_sm75_features", False)) else "mainline_compat")
    )
    _check_disk_kv(checks, args)

    summary = {
        "pass": sum(1 for check in checks if check["status"] == "pass"),
        "warn": sum(1 for check in checks if check["status"] == "warn"),
        "fail": sum(1 for check in checks if check["status"] == "fail"),
    }
    return {
        "tool": "launcher_preflight",
        "schema_version": _SCHEMA_VERSION,
        "arch_mode": arch_mode,
        "ok": summary["fail"] == 0,
        "summary": summary,
        "context": {
            "model_family": args.model_family,
            "mode": args.mode,
            "profile": args.profile,
            "kv_cache_dtype": args.kv_cache_dtype,
            "runtime_image": args.docker_image,
            "gpu_devices": args.gpu_devices,
            "port": args.port,
            "service_scope": args.service_scope,
            "arch_mode": arch_mode,
            "force_sm75_features": bool(getattr(args, "force_sm75_features", False)),
        },
        "checks": checks,
    }


def render_text(report: dict[str, Any]) -> str:
    lines = ["Launcher preflight:"]
    for check in report["checks"]:
        lines.append(
            f"  [{check['status'].upper():4}] {check['id']}: {check['message']}"
        )
    summary = report["summary"]
    result = "PASS" if report["ok"] else "FAIL"
    lines.append(
        f"Preflight result: {result} ({summary['pass']} passed, "
        f"{summary['warn']} warning(s), {summary['fail']} failed)"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only preflight checks for a resolved vLLM 2080 Ti launch."
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--draft-model", default="")
    parser.add_argument("--profile", default="")
    parser.add_argument("--profile-file", default="")
    parser.add_argument("--model-family", default="")
    parser.add_argument("--mode", default="")
    parser.add_argument("--gpu-devices", default="")
    parser.add_argument("--port", default="")
    parser.add_argument("--service-scope", default="")
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--state-file", default="")
    parser.add_argument("--runtime-root", default="")
    parser.add_argument("--docker-command", default="docker")
    parser.add_argument("--docker-image", default="")
    parser.add_argument("--require-thinking-history", action="store_true")
    parser.add_argument("--kv-disk-cache-dir", default="")
    parser.add_argument("--kv-disk-cpu-bytes", default="")
    parser.add_argument("--checkpoint-fingerprint", default="")
    parser.add_argument("--tp-size", default="")
    parser.add_argument("--pp-size", default="")
    parser.add_argument("--dp-size", default="")
    parser.add_argument("--kv-cache-dtype", default="")
    parser.add_argument("--force-sm75-features", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = evaluate(args)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print(render_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
