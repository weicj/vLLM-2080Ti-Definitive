# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for launcher_preflight host/config validation."""

from __future__ import annotations

import io
import json
import os
import socket
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import launcher_preflight  # noqa: E402


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class LauncherPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.model = self.base / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}\n", encoding="utf-8")
        (self.model / "model.safetensors").write_bytes(b"weights")
        self.logs = self.base / "logs"
        self.logs.mkdir()
        self.runtime = self.base / "runtime"
        self.runtime.mkdir()
        self.bin = self.base / "bin"
        self.bin.mkdir()
        _write_executable(self.bin / "docker", "#!/bin/sh\nexit 0\n")
        _write_executable(
            self.bin / "nvidia-smi",
            "#!/bin/sh\n"
            "printf '0, GPU-aaaa, Tesla T10, 7.5, 16384, 16000, 0, 0\\n'\n"
            "printf '1, GPU-bbbb, Tesla T10, 7.5, 16384, 15000, 0, 0\\n'\n",
        )
        self.docker = str(self.bin / "docker")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.profile_file = self.base / "route.env"
        self.profile_file.write_text("MODE=fast\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _parse(self, *extra: str):
        return launcher_preflight.build_parser().parse_args(
            [
                "--model-dir",
                str(self.model),
                "--profile",
                "test/route",
                "--profile-file",
                str(self.profile_file),
                "--model-family",
                "qwen4_moe",
                "--mode",
                "fast",
                "--gpu-devices",
                "0,1",
                "--port",
                str(self.port),
                "--service-scope",
                "localhost",
                "--log-dir",
                str(self.logs),
                "--state-file",
                str(self.logs / "state"),
                "--runtime-root",
                str(self.runtime),
                "--docker-command",
                self.docker,
                "--docker-image",
                "vllm-2080ti:test",
                "--tp-size",
                "2",
                "--pp-size",
                "1",
                "--dp-size",
                "1",
                "--kv-cache-dtype",
                "fp8",
                "--kv-disk-cpu-bytes",
                "67108864",
                *extra,
            ]
        )

    def _by_id(self, report: dict) -> dict[str, dict]:
        return {check["id"]: check for check in report["checks"]}

    def test_clean_configuration_passes_json_and_text(self):
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            report = launcher_preflight.evaluate(self._parse())
        self.assertTrue(report["ok"], report)
        self.assertEqual(0, report["summary"]["fail"])
        self.assertEqual(0, report["summary"]["warn"])
        self.assertEqual("sm75_native", report["arch_mode"])
        checks = self._by_id(report)
        self.assertEqual("pass", checks["gpu.arch_mode"]["status"])
        self.assertEqual("sm75_native", checks["gpu.arch_mode"]["details"]["arch_mode"])
        for check_id in (
            "model.directory",
            "config.profile",
            "paths.log_dir",
            "paths.state_file",
            "paths.runtime_root",
            "port.available",
            "runtime.image",
            "gpu.devices",
            "gpu.compute_capability",
            "gpu.memory",
            "gpu.topology_count",
            "disk_kv.config",
        ):
            self.assertEqual("pass", checks[check_id]["status"], checks[check_id])
        text = launcher_preflight.render_text(report)
        self.assertIn("Preflight result: PASS", text)
        self.assertIn("[PASS] port.available", text)

    def test_missing_model_and_busy_port_fail(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", self.port))
            listener.listen(1)
            args = self._parse("--model-dir", str(self.base / "missing"))
            with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                report = launcher_preflight.evaluate(args)
        self.assertFalse(report["ok"])
        checks = self._by_id(report)
        self.assertEqual("fail", checks["model.directory"]["status"])
        self.assertEqual("fail", checks["port.available"]["status"])

    def test_missing_docker_image_fails_with_build_hint(self):
        _write_executable(
            self.bin / "docker",
            "#!/bin/sh\necho 'Error response from daemon: No such image' >&2\nexit 1\n",
        )
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            report = launcher_preflight.evaluate(self._parse())
        checks = self._by_id(report)
        self.assertFalse(report["ok"])
        self.assertEqual("fail", checks["runtime.image"]["status"])
        self.assertIn("build.sh", checks["runtime.image"]["message"])

    def test_missing_docker_command_fails(self):
        report = launcher_preflight.evaluate(
            self._parse("--docker-command", str(self.base / "missing-docker"))
        )
        checks = self._by_id(report)
        self.assertFalse(report["ok"])
        self.assertEqual("fail", checks["runtime.image"]["status"])

    def test_gpu_warnings_and_missing_device(self):
        _write_executable(
            self.bin / "nvidia-smi",
            "#!/bin/sh\n"
            "printf '0, GPU-aaaa, GeForce RTX 4090, 8.9, 24576, 20000, 4000, 3\\n'\n"
            "printf '1, GPU-bbbb, Tesla T10, 7.5, 16384, 1024, 15360, 99\\n'\n",
        )
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            report = launcher_preflight.evaluate(self._parse())
        checks = self._by_id(report)
        self.assertTrue(report["ok"])
        self.assertEqual("warn", checks["gpu.compute_capability"]["status"])
        self.assertEqual("warn", checks["gpu.memory"]["status"])

        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            missing = launcher_preflight.evaluate(self._parse("--gpu-devices", "0,7"))
        self.assertFalse(missing["ok"])
        self.assertEqual("fail", self._by_id(missing)["gpu.devices"]["status"])

    def test_gpu_architecture_modes(self):
        cases = (
            (
                "8.6",
                "8.6",
                [],
                "mainline_compat",
                "non_sm75",
                False,
            ),
            (
                "7.5",
                "8.6",
                [],
                "mainline_compat",
                "non_sm75",
                True,
            ),
            (
                "8.6",
                "8.6",
                ["--force-sm75-features"],
                "sm75_forced",
                "non_sm75",
                False,
            ),
            (
                "6.1",
                "6.1",
                [],
                "mainline_compat",
                "unsupported_legacy",
                False,
            ),
        )
        for cap0, cap1, extra, expected_mode, expected_class, expected_mixed in cases:
            with self.subTest(cap0=cap0, cap1=cap1, extra=extra):
                _write_executable(
                    self.bin / "nvidia-smi",
                    "#!/bin/sh\n"
                    f"printf '0, GPU-aaaa, Test GPU, {cap0}, 16384, 16000, 0, 0\\n'\n"
                    f"printf '1, GPU-bbbb, Test GPU, {cap1}, 16384, 15000, 0, 0\\n'\n",
                )
                with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                    report = launcher_preflight.evaluate(self._parse(*extra))
                checks = self._by_id(report)
                self.assertEqual(expected_mode, report["arch_mode"])
                self.assertEqual(expected_mode, report["context"]["arch_mode"])
                self.assertEqual("warn", checks["gpu.arch_mode"]["status"])
                self.assertEqual(expected_mode, checks["gpu.arch_mode"]["details"]["arch_mode"])
                self.assertEqual(expected_class, checks["gpu.arch_mode"]["details"]["arch_class"])
                self.assertEqual(expected_mixed, checks["gpu.arch_mode"]["details"]["mixed"])
                self.assertTrue(report["ok"], report)

        _write_executable(
            self.bin / "nvidia-smi",
            "#!/bin/sh\n"
            "printf '0, GPU-aaaa, Tesla T10, 7.5, 16384, 0, 16384, 99\\n'\n"
            "printf '1, GPU-bbbb, Tesla T10, 7.5, 16384, 0, 16384, 99\\n'\n",
        )
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            exhausted = launcher_preflight.evaluate(self._parse())
        self.assertFalse(exhausted["ok"])
        self.assertEqual("fail", self._by_id(exhausted)["gpu.memory"]["status"])

    def test_missing_nvidia_smi_is_warning(self):
        no_gpu_bin = self.base / "no-gpu"
        no_gpu_bin.mkdir()
        with patch.dict(os.environ, {"PATH": str(no_gpu_bin)}):
            report = launcher_preflight.evaluate(self._parse())
        checks = self._by_id(report)
        self.assertTrue(report["ok"])
        self.assertEqual("warn", checks["gpu.devices"]["status"])
        self.assertIn("skipped GPU", checks["gpu.devices"]["message"])

    def test_gpu_probe_failures_are_fail_closed_and_forced_mode_consistent(self):
        cases = (
            ("exit 1\n", "fail", "mainline_compat", "unknown"),
            ("exit 0\n", "fail", "mainline_compat", "unknown"),
            (
                "printf '0, GPU-aaaa, Test GPU, 7.5, 16384, 16000, 0, 0\\n'\n",
                "fail",
                "mainline_compat",
                "unknown",
            ),
        )
        for body, devices_status, mode, arch_class in cases:
            with self.subTest(body=body):
                _write_executable(self.bin / "nvidia-smi", "#!/bin/sh\n" + body)
                with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                    report = launcher_preflight.evaluate(self._parse())
                    forced = launcher_preflight.evaluate(self._parse("--force-sm75-features"))
                checks = self._by_id(report)
                self.assertEqual(devices_status, checks["gpu.devices"]["status"])
                self.assertEqual(mode, report["arch_mode"])
                self.assertEqual(mode, report["context"]["arch_mode"])
                self.assertEqual(mode, checks["gpu.arch_mode"]["details"]["arch_mode"])
                self.assertEqual(arch_class, checks["gpu.arch_mode"]["details"]["arch_class"])
                forced_checks = self._by_id(forced)
                self.assertEqual("sm75_forced", forced["arch_mode"])
                self.assertEqual(
                    "sm75_forced",
                    forced_checks["gpu.arch_mode"]["details"]["arch_mode"],
                )

        no_gpu_bin = self.base / "no-gpu-fail-closed"
        no_gpu_bin.mkdir()
        with patch.dict(os.environ, {"PATH": str(no_gpu_bin)}):
            missing = launcher_preflight.evaluate(self._parse())
            missing_forced = launcher_preflight.evaluate(self._parse("--force-sm75-features"))
        self.assertEqual("mainline_compat", missing["arch_mode"])
        self.assertEqual(
            "unknown",
            self._by_id(missing)["gpu.arch_mode"]["details"]["arch_class"],
        )
        self.assertEqual("sm75_forced", missing_forced["arch_mode"])
        self.assertFalse(missing["context"]["force_sm75_features"])
        self.assertTrue(missing_forced["context"]["force_sm75_features"])

    def test_remote_draft_warns_and_local_draft_missing_fails(self):
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            remote = launcher_preflight.evaluate(
                self._parse("--draft-model", "meta-models/Muse-assistant")
            )
            missing = launcher_preflight.evaluate(
                self._parse("--draft-model", str(self.base / "missing-draft"))
            )
        self.assertTrue(remote["ok"])
        self.assertEqual("warn", self._by_id(remote)["model.draft"]["status"])
        self.assertFalse(missing["ok"])
        self.assertEqual("fail", self._by_id(missing)["model.draft"]["status"])

    def test_disk_kv_storage_and_host_memory_checks(self):
        cache = self.base / "kv-cache"
        cache.mkdir()
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            report = launcher_preflight.evaluate(
                self._parse(
                    "--kv-disk-cache-dir",
                    str(cache),
                    "--checkpoint-fingerprint",
                    "a" * 64,
                )
            )
        self.assertTrue(report["ok"])
        checks = self._by_id(report)
        self.assertEqual("pass", checks["disk_kv.config"]["status"])
        self.assertEqual("pass", checks["disk_kv.storage"]["status"])
        self.assertEqual("pass", checks["disk_kv.host_memory"]["status"])

        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            relative = launcher_preflight.evaluate(
                self._parse(
                    "--kv-disk-cache-dir",
                    "relative/cache",
                    "--checkpoint-fingerprint",
                    "a" * 64,
                )
            )
            bad_bytes = launcher_preflight.evaluate(
                self._parse(
                    "--kv-disk-cache-dir",
                    str(cache),
                    "--checkpoint-fingerprint",
                    "a" * 64,
                    "--kv-disk-cpu-bytes",
                    "not-a-number",
                )
            )
            missing_fingerprint = launcher_preflight.evaluate(
                self._parse("--kv-disk-cache-dir", str(cache))
            )
        self.assertEqual("fail", self._by_id(relative)["disk_kv.config"]["status"])
        self.assertEqual("fail", self._by_id(bad_bytes)["disk_kv.config"]["status"])
        self.assertEqual("fail", self._by_id(missing_fingerprint)["disk_kv.config"]["status"])

        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            huge = launcher_preflight.evaluate(
                self._parse(
                    "--kv-disk-cache-dir",
                    str(cache),
                    "--checkpoint-fingerprint",
                    "a" * 64,
                    "--kv-disk-cpu-bytes",
                    str(1 << 60),
                )
            )
        self.assertEqual("warn", self._by_id(huge)["disk_kv.storage"]["status"])
        self.assertEqual("warn", self._by_id(huge)["disk_kv.host_memory"]["status"])

    def test_cli_json_output_is_parseable(self):
        argv = [
            "--format",
            "json",
            "--model-dir",
            str(self.model),
            "--log-dir",
            str(self.logs),
            "--state-file",
            str(self.logs / "state"),
            "--runtime-root",
            str(self.runtime),
            "--port",
            str(self.port),
            "--docker-command",
            self.docker,
            "--docker-image",
            "vllm-2080ti:test",
            "--gpu-devices",
            "0,1",
            "--tp-size",
            "2",
            "--pp-size",
            "1",
            "--dp-size",
            "1",
        ]
        output = io.StringIO()
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            with redirect_stdout(output):
                code = launcher_preflight.main(argv)
        self.assertEqual(0, code)
        report = json.loads(output.getvalue())
        self.assertEqual("launcher_preflight", report["tool"])
        self.assertTrue(report["ok"])


if __name__ == "__main__":
    unittest.main()
