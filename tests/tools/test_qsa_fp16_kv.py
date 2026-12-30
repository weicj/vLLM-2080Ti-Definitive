# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the Qwen4 QSA FP16 main KV allow-list patch."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATCHES = ROOT / "docker" / "sm75" / "patches" / "qwen4"
PATCH_PATH = PATCHES / "fp16-kv.patch"


def _patch_preimage(patch_text: str) -> str:
    """Reconstruct a qsa.py pre-image from the patch's own hunk lines.

    Each hunk is placed at its original line number so the test proves that
    ``patch --fuzz=0`` applies every hunk unchanged, independent of a checked
    in full qsa.py fixture.
    """
    hunks: list[tuple[int, list[str]]] = []
    start = None
    body: list[str] = []
    for line in patch_text.splitlines(keepends=True):
        match = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", line)
        if match:
            if start is not None:
                hunks.append((start, body))
            start = int(match.group(1))
            body = []
        elif start is not None and not line.startswith("--- ") and not line.startswith("+++ "):
            if line.startswith("\\"):
                continue
            if line.startswith("+") and not line.startswith("+++"):
                continue
            body.append(line[1:] if line[:1] in (" ", "-") else line)
    if start is not None:
        hunks.append((start, body))

    out: list[str] = []
    next_line = 1
    for old_start, lines in hunks:
        while next_line < old_start:
            out.append("\n")
            next_line += 1
        out.extend(lines)
        next_line += len(lines)
    return "".join(out)


def test_fp16_kv_patch_allows_explicit_fp16_aliases(tmp_path: Path) -> None:
    target = tmp_path / "vllm" / "models" / "qwen4_exp" / "nvidia"
    target.mkdir(parents=True)
    qsa = target / "qsa.py"
    qsa.write_text(_patch_preimage(PATCH_PATH.read_text()))

    proc = subprocess.run(
        [
            "patch",
            "-p1",
            "--batch",
            "--forward",
            "--fuzz=0",
            "-i",
            str(PATCH_PATH),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    patched = qsa.read_text()
    assert '"float16"' in patched and '"fp16"' in patched
    assert "Qwen4Exp QSA requires BF16, FP16, FP8 E4M3 or NVFP4 main KV" in patched
    assert patched.count('"float16"') >= 3
    assert patched.count('"fp16"') >= 3


def test_fp16_patch_in_dockerfile_and_patch_file_present() -> None:
    dockerfile = (ROOT / "docker" / "sm75" / "Dockerfile").read_text()
    assert "fp16-kv.patch" in dockerfile
    assert PATCH_PATH.is_file()
