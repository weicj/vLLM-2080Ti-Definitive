#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit embedded SM75 CUDA code and register/local/stack/shared limits.

The tool runs ``cuobjdump --dump-resource-usage`` on compiled artifacts (or
directories containing ``.so``/``.cubin`` files), enforces the allowed target
architecture and resource budgets, and emits a deterministic text or JSON
report.  It is intended as a local/CI gate after building custom SM75
extensions; it is read-only and does not require a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


_SCHEMA_VERSION = 1
_ARCH_RE = re.compile(r"\barch\s*=\s*(sm_[A-Za-z0-9_]+)")
_ELF_SM_RE = re.compile(r"\bsm=(\d+)\b")
_METRIC_RE = re.compile(r"\b(REG|STACK|SHARED|SMEM|LOCAL|LMEM):\s*(\d+)\b")
_ARTIFACT_SUFFIXES = {".so", ".cubin", ".fatbin"}


@dataclass
class Kernel:
    name: str
    arch: str
    metrics: dict[str, int] = field(default_factory=dict)

    def value(self, *names: str) -> int:
        for name in names:
            if name in self.metrics:
                return self.metrics[name]
        return 0


@dataclass
class FileAudit:
    path: str
    architectures: list[str] = field(default_factory=list)
    kernels: list[Kernel] = field(default_factory=list)
    violations: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "architectures": self.architectures,
            "kernels": [
                {
                    "name": kernel.name,
                    "arch": kernel.arch,
                    "registers": kernel.value("REG"),
                    "stack_bytes": kernel.value("STACK"),
                    "shared_bytes": kernel.value("SHARED", "SMEM"),
                    "local_bytes": kernel.value("LOCAL", "LMEM"),
                }
                for kernel in self.kernels
            ],
            "violations": self.violations,
            "error": self.error,
        }


def parse_resource_usage(output: str) -> tuple[list[str], list[Kernel]]:
    """Parse cuobjdump --dump-resource-usage text into architecture + kernels."""
    architectures: list[str] = []
    kernels: list[Kernel] = []
    current_arch = ""
    current_kernel: Kernel | None = None

    def flush() -> None:
        nonlocal current_kernel
        if current_kernel is not None and current_kernel.metrics:
            kernels.append(current_kernel)
        current_kernel = None

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Fatbin"):
            flush()
            current_arch = ""
            continue
        arch_match = _ARCH_RE.search(line)
        if arch_match:
            current_arch = arch_match.group(1)
            if current_arch not in architectures:
                architectures.append(current_arch)
            continue
        if line.startswith("Function"):
            flush()
            name = line[len("Function") :].strip()
            if name.startswith(":"):
                name = name[1:].strip()
            if name.endswith(":"):
                name = name[:-1].strip()
            if name:
                current_kernel = Kernel(name=name, arch=current_arch)
            continue
        if current_kernel is not None:
            matches = _METRIC_RE.findall(line)
            for metric, raw_value in matches:
                current_kernel.metrics[metric] = int(raw_value)
    flush()
    return architectures, kernels


def _run_cuobjdump(
    cuobjdump: str, path: Path, *extra_args: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [cuobjdump, *extra_args, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        check=False,
    )


def _audit_file(
    path: Path,
    cuobjdump: str,
    allowed_archs: set[str],
    limits: dict[str, int],
) -> FileAudit:
    audit = FileAudit(path=str(path))
    try:
        result = _run_cuobjdump(cuobjdump, path, "--dump-resource-usage")
    except (OSError, subprocess.TimeoutExpired) as exc:
        audit.error = f"failed to run cuobjdump: {exc}"
        return audit
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        audit.error = (
            f"cuobjdump exited with status {result.returncode}"
            + (f": {detail[-1]}" if detail else "")
        )
        return audit

    architectures, kernels = parse_resource_usage(result.stdout)
    if not architectures:
        try:
            elf_result = _run_cuobjdump(cuobjdump, path, "--dump-elf")
        except (OSError, subprocess.TimeoutExpired) as exc:
            audit.error = f"failed to run cuobjdump fallback: {exc}"
            return audit
        if elf_result.returncode == 0:
            for match in _ELF_SM_RE.findall(elf_result.stdout):
                arch = f"sm_{match}"
                if arch not in architectures:
                    architectures.append(arch)
    audit.architectures = architectures
    audit.kernels = kernels

    if not architectures:
        audit.error = "no CUDA architecture marker found in artifact"
        return audit
    unexpected_archs = [arch for arch in architectures if arch not in allowed_archs]
    if unexpected_archs:
        audit.violations.append(
            {
                "kind": "architecture",
                "value": unexpected_archs,
                "allowed": sorted(allowed_archs),
                "message": f"unexpected target architecture(s): {', '.join(unexpected_archs)}",
            }
        )
    if not kernels:
        audit.violations.append(
            {
                "kind": "no_kernels",
                "message": "artifact contains no CUDA kernels with resource usage",
            }
        )
        return audit

    for kernel in kernels:
        checks = (
            ("local", kernel.value("LOCAL", "LMEM"), limits["max_local"]),
            ("stack", kernel.value("STACK"), limits["max_stack"]),
            ("shared", kernel.value("SHARED", "SMEM"), limits["max_smem"]),
        )
        for kind, value, limit in checks:
            if value > limit:
                audit.violations.append(
                    {
                        "kind": kind,
                        "kernel": kernel.name,
                        "arch": kernel.arch,
                        "value": value,
                        "limit": limit,
                        "message": f"{kernel.name}: {kind}={value} exceeds {limit}",
                    }
                )
        if limits["max_regs"] > 0:
            registers = kernel.value("REG")
            if registers > limits["max_regs"]:
                audit.violations.append(
                    {
                        "kind": "registers",
                        "kernel": kernel.name,
                        "arch": kernel.arch,
                        "value": registers,
                        "limit": limits["max_regs"],
                        "message": f"{kernel.name}: REG={registers} exceeds {limits['max_regs']}",
                    }
                )
    return audit


def _collect_paths(inputs: list[str]) -> list[Path]:
    collected: list[Path] = []
    seen: set[str] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            candidates = sorted(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix in _ARTIFACT_SUFFIXES
            )
            if not candidates:
                raise ValueError(f"no CUDA artifacts found under directory: {path}")
        else:
            candidates = [path]
        for candidate in candidates:
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                collected.append(candidate)
    return collected


def _build_report(args: argparse.Namespace, audits: list[FileAudit]) -> dict[str, Any]:
    limits = {
        "max_local": args.max_local,
        "max_stack": args.max_stack,
        "max_smem": args.max_smem,
        "max_regs": args.max_regs,
    }
    violations: list[dict[str, Any]] = []
    for audit in audits:
        if audit.error:
            violations.append(
                {"kind": "error", "path": audit.path, "message": audit.error}
            )
        for violation in audit.violations:
            violations.append({"path": audit.path, **violation})
    return {
        "tool": "sm75_kernel_audit",
        "schema_version": _SCHEMA_VERSION,
        "ok": not violations,
        "limits": limits,
        "allowed_architectures": sorted(args.allowed_archs),
        "files": [audit.to_dict() for audit in audits],
        "violations": violations,
        "summary": {
            "files": len(audits),
            "kernels": sum(len(audit.kernels) for audit in audits),
            "violations": len(violations),
        },
    }


def render_text(report: dict[str, Any]) -> str:
    limits = report["limits"]
    lines = [
        "SM75 kernel audit:",
        "  Allowed architectures: " + ", ".join(report["allowed_architectures"]),
        "  Limits: "
        f"local<={limits['max_local']}B stack<={limits['max_stack']}B "
        f"shared<={limits['max_smem']}B"
        + (
            f" registers<={limits['max_regs']}"
            if limits["max_regs"] > 0
            else ""
        ),
    ]
    for file_report in report["files"]:
        status = "PASS" if not file_report["violations"] and not file_report["error"] else "FAIL"
        archs = ",".join(file_report["architectures"]) or "unknown"
        lines.append(
            f"  [{status}] {file_report['path']} "
            f"(arch={archs}, kernels={len(file_report['kernels'])})"
        )
        if file_report["error"]:
            lines.append(f"    error: {file_report['error']}")
        for violation in file_report["violations"]:
            lines.append(f"    violation: {violation['message']}")
    summary = report["summary"]
    result = "PASS" if report["ok"] else "FAIL"
    lines.append(
        f"SM75 kernel audit: {result} "
        f"({summary['files']} file(s), {summary['kernels']} kernel(s), "
        f"{summary['violations']} violation(s))"
    )
    return "\n".join(lines)


def _parse_allowed_archs(raw: list[str] | None) -> set[str]:
    values = raw if raw else ["sm_75"]
    allowed: set[str] = set()
    for item in values:
        for part in re.split(r"[,\s]+", item.strip()):
            if part:
                allowed.add(part)
    if not allowed:
        raise ValueError("at least one architecture must be allowed")
    return allowed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit SM75 CUDA artifacts with cuobjdump resource usage and "
            "architecture checks."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Compiled artifacts (.so/.cubin/.fatbin) or directories to scan.",
    )
    parser.add_argument(
        "--cuobjdump",
        default=os.environ.get("CUOBJDUMP", ""),
        help="Path to cuobjdump (defaults to CUOBJDUMP or PATH lookup).",
    )
    parser.add_argument(
        "--allow-arch",
        action="append",
        dest="allow_archs",
        default=None,
        help="Allowed architecture(s); repeatable or comma-separated (default: sm_75).",
    )
    parser.add_argument("--max-local", type=int, default=0, help="Max LOCAL bytes per kernel.")
    parser.add_argument("--max-stack", type=int, default=0, help="Max STACK bytes per kernel.")
    parser.add_argument(
        "--max-smem", type=int, default=65536, help="Max SHARED bytes per kernel."
    )
    parser.add_argument(
        "--max-regs",
        type=int,
        default=0,
        help="Optional max register count per kernel (0 disables).",
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("max_local", "max_stack", "max_smem", "max_regs"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    try:
        args.allowed_archs = _parse_allowed_archs(args.allow_archs)
    except ValueError as exc:
        parser.error(str(exc))
    cuobjdump = args.cuobjdump or shutil.which("cuobjdump") or ""
    if not cuobjdump or (
        shutil.which(cuobjdump) is None and not Path(cuobjdump).is_file()
    ):
        print("ERROR: cuobjdump not found; set --cuobjdump or CUOBJDUMP.", file=sys.stderr)
        return 2
    try:
        paths = _collect_paths(args.paths)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    limits = {
        "max_local": args.max_local,
        "max_stack": args.max_stack,
        "max_smem": args.max_smem,
        "max_regs": args.max_regs,
    }
    audits = [
        _audit_file(path, cuobjdump, args.allowed_archs, limits) for path in paths
    ]
    report = _build_report(args, audits)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print(render_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
