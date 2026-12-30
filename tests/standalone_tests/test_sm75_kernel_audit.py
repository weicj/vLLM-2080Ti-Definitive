# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for SM75 CUDA artifact resource auditing."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import sm75_kernel_audit  # noqa: E402


SAMPLE_CLEAN = """
Fatbin elf code:
================
arch = sm_75
code version = [1,8]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0
 Function kernel_alpha:
  REG:64 STACK:0 SHARED:1024 LOCAL:0 CONSTANT[0]:416
 Function kernel_beta:
  REG:80 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:416

Fatbin ptx code:
================
arch = sm_75
code version = [9,0]
host = linux
compile_size = 64bit
compressed
"""

SAMPLE_SPILL = """
Fatbin elf code:
arch = sm_75
Resource usage:
 Common:
  GLOBAL:0
 Function spilled_kernel:
  REG:128 STACK:16 SHARED:70000 LOCAL:8
"""


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class ResourceParserTests(unittest.TestCase):
    def test_parses_architectures_and_kernel_metrics(self):
        archs, kernels = sm75_kernel_audit.parse_resource_usage(SAMPLE_CLEAN)
        self.assertEqual(["sm_75"], archs)
        self.assertEqual(2, len(kernels))
        self.assertEqual("kernel_alpha", kernels[0].name)
        self.assertEqual(64, kernels[0].value("REG"))
        self.assertEqual(1024, kernels[0].value("SHARED"))
        self.assertEqual(0, kernels[0].value("STACK"))
        self.assertEqual(4096, kernels[1].value("SHARED"))

    def test_detects_non_sm75_arch_and_spills(self):
        sample = SAMPLE_SPILL.replace("sm_75", "sm_80")
        archs, kernels = sm75_kernel_audit.parse_resource_usage(sample)
        self.assertEqual(["sm_80"], archs)
        self.assertEqual(1, len(kernels))
        self.assertEqual(16, kernels[0].value("STACK"))
        self.assertEqual(8, kernels[0].value("LOCAL"))
        self.assertEqual(70000, kernels[0].value("SHARED"))


class KernelAuditCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.artifact = self.base / "kernel.so"
        self.artifact.write_bytes(b"fake cubin")
        self.fake_cuobjdump = self.base / "cuobjdump"
        self.script = Path(__file__).resolve().parents[2] / "tools" / "sm75_kernel_audit.py"

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_tool(self, sample: str) -> None:
        _write_executable(
            self.fake_cuobjdump,
            "#!/bin/sh\n"
            "cat <<'CUOBJ'\n"
            f"{sample}\n"
            "CUOBJ\n",
        )

    def _run(self, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(self.script),
                "--cuobjdump",
                str(self.fake_cuobjdump),
                *extra,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

    def test_clean_artifact_passes_json(self):
        self._fake_tool(SAMPLE_CLEAN)
        result = self._run("--format", "json", str(self.artifact))
        self.assertEqual(0, result.returncode, result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"], report)
        self.assertEqual(0, report["summary"]["violations"])
        self.assertEqual(2, report["summary"]["kernels"])
        self.assertEqual(["sm_75"], report["files"][0]["architectures"])

    def test_non_sm75_architecture_fails(self):
        self._fake_tool(SAMPLE_CLEAN.replace("sm_75", "sm_80"))
        result = self._run("--format", "json", str(self.artifact))
        self.assertEqual(1, result.returncode)
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual("architecture", report["violations"][0]["kind"])
        self.assertIn("sm_80", report["violations"][0]["value"])

    def test_resource_limit_violations_fail(self):
        self._fake_tool(SAMPLE_SPILL)
        result = self._run("--format", "json", str(self.artifact))
        self.assertEqual(1, result.returncode)
        report = json.loads(result.stdout)
        kinds = {violation["kind"] for violation in report["violations"]}
        self.assertEqual({"stack", "shared", "local"}, kinds)

    def test_overrides_allow_requested_arch_and_limits(self):
        self._fake_tool(SAMPLE_SPILL.replace("sm_75", "sm_80"))
        result = self._run(
            "--format",
            "json",
            "--allow-arch",
            "sm_80",
            "--max-stack",
            "16",
            "--max-local",
            "8",
            "--max-smem",
            "70000",
            str(self.artifact),
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertTrue(json.loads(result.stdout)["ok"])

    def test_directory_scan_ignores_non_cuda_files(self):
        self._fake_tool(SAMPLE_CLEAN)
        directory = self.base / "artifacts"
        directory.mkdir()
        (directory / "a.so").write_bytes(b"a")
        (directory / "b.cubin").write_bytes(b"b")
        (directory / "notes.txt").write_text("ignore", encoding="utf-8")
        result = self._run("--format", "json", str(directory))
        self.assertEqual(0, result.returncode, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(2, report["summary"]["files"])

    def test_text_output_reports_status(self):
        self._fake_tool(SAMPLE_CLEAN)
        result = self._run(str(self.artifact))
        self.assertEqual(0, result.returncode)
        self.assertIn("SM75 kernel audit: PASS", result.stdout)
        self.assertIn("[PASS]", result.stdout)

    def test_missing_or_invalid_artifact_fails(self):
        self._fake_tool("not a cuda binary")
        result = self._run("--format", "json", str(self.artifact))
        self.assertEqual(1, result.returncode)
        report = json.loads(result.stdout)
        self.assertFalse(report["ok"])
        self.assertEqual("error", report["violations"][0]["kind"])

        missing = subprocess.run(
            [
                sys.executable,
                str(self.script),
                "--cuobjdump",
                str(self.base / "missing-cuobjdump"),
                str(self.artifact),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(2, missing.returncode)
        self.assertIn("cuobjdump not found", missing.stderr)


if __name__ == "__main__":
    unittest.main()
