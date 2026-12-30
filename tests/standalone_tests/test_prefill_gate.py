#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for tools/prefill_gate.py using a local mock SSE endpoint."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "prefill_gate.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("prefill_gate", TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return text.split()

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        return " ".join(ids)


class MockState:
    def __init__(self) -> None:
        self.metric_value = 100.0
        self.metric_increment = 64.0
        self.metric_available = True
        self.usage_prompt_tokens = 64
        self.usage_completion_tokens = 5
        self.include_usage = True
        self.return_needle = True
        self.status = 200
        self.delay_s = 0.03
        self.requests = 0
        self.paths: list[str] = []
        self.request_bodies: list[dict] = []


def _serve(state: MockState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            del format, args

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            state.paths.append(self.path)
            if self.path != "/metrics":
                self._send_json(404, {"error": "not found"})
                return
            lines = [
                "# HELP vllm:prefill_computed_tokens_total Prompt tokens scheduled for compute.",
                "# TYPE vllm:prefill_computed_tokens_total counter",
            ]
            if state.metric_available:
                lines.append(
                    f"vllm:prefill_computed_tokens_total {state.metric_value:g}"
                )
            lines.append('vllm:other_total{label="x"} 7')
            body = ("\n".join(lines) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            state.paths.append(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            state.request_bodies.append(payload)
            state.requests += 1
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            if state.status != 200:
                self._send_json(state.status, {"error": "mock failure"})
                return
            state.metric_value += state.metric_increment
            if self.path == "/v1/chat/completions":
                prompt = "".join(
                    message.get("content", "")
                    for message in payload.get("messages", [])
                    if isinstance(message, dict)
                )
            else:
                prompt = payload.get("prompt", "")
            match = re.search(r"GATE-[0-9A-F]{8}", str(prompt))
            needle = match.group(0) if (match and state.return_needle) else "WRONG"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            time.sleep(state.delay_s)

            def send(obj: dict) -> None:
                self.wfile.write(
                    ("data: " + json.dumps(obj) + "\n\n").encode("utf-8")
                )
                self.wfile.flush()

            if self.path == "/v1/chat/completions":
                first = {"choices": [{"delta": {"content": "answer "}}]}
                second = {"choices": [{"delta": {"content": needle}}]}
            else:
                first = {"choices": [{"text": "answer "}]}
                second = {"choices": [{"text": needle}]}
            send(first)
            send(second)
            if state.include_usage:
                send(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": state.usage_prompt_tokens,
                            "completion_tokens": state.usage_completion_tokens,
                            "total_tokens": state.usage_prompt_tokens
                            + state.usage_completion_tokens,
                        },
                    }
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


class PrefillGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = MockState()
        self.server, self.root = _serve(self.state)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(TOOL), *args],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )

    def test_build_length_prompt_exact_and_unique(self) -> None:
        module = _load_module()
        tokenizer = FakeTokenizer()
        first, first_len = module.build_length_prompt(
            tokenizer,
            64,
            needle_code="GATE-ABCDEF12",
            needle_depth=0.5,
            nonce="aaaa1111",
        )
        second, second_len = module.build_length_prompt(
            tokenizer,
            64,
            needle_code="GATE-ABCDEF12",
            needle_depth=0.5,
            nonce="bbbb2222",
        )
        self.assertEqual(first_len, 64)
        self.assertEqual(second_len, 64)
        self.assertIn("GATE-ABCDEF12", first)
        self.assertIn("aaaa1111", first)
        self.assertNotEqual(first, second)
        with self.assertRaises(module.ConfigFailure):
            module.build_length_prompt(
                tokenizer, 4, needle_code="GATE-ABCDEF12"
            )

    def test_explicit_prompt_needle_and_metrics_pass(self) -> None:
        out = Path(self.tmp.name) / "report"
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Read carefully. Question: What is the secret code? Reply with the code.",
            "--prompt-tokens",
            "64",
            "--max-tokens",
            "4",
            "--check-prefill-metric",
            "--out",
            str(out),
            "--format",
            "json",
        )
        self.assertEqual(proc.returncode, 0, (proc.stdout, proc.stderr))
        report = json.loads(proc.stdout)
        run = report["runs"][0]
        self.assertTrue(run["ok"])
        self.assertEqual(run["prompt_tokens"], 64)
        self.assertTrue(run["needle_passed"])
        self.assertEqual(run["prefill_computed_delta"], 64)
        self.assertGreater(run["prefill_tok_s"], 0)
        self.assertGreater(run["ttft_s"], 0)
        self.assertEqual(report["summary"]["passed"], 1)
        self.assertTrue((out.with_suffix(".json")).is_file())
        self.assertTrue((out.with_suffix(".csv")).is_file())
        self.assertIn("prefill_tok_s", (out.with_suffix(".csv")).read_text())
        # The request used a unique nonce and the generated needle was injected.
        prompt = self.state.request_bodies[0]["prompt"]
        self.assertIn("[request ", prompt)
        self.assertRegex(prompt, r"GATE-[0-9A-F]{8}")

    def test_needle_miss_fails_gate(self) -> None:
        self.state.return_needle = False
        out = Path(self.tmp.name) / "needle-miss"
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "64",
            "--max-tokens",
            "4",
            "--out",
            str(out),
        )
        self.assertEqual(proc.returncode, 1, (proc.stdout, proc.stderr))
        report = json.loads((out.with_suffix(".json")).read_text())
        self.assertFalse(report["runs"][0]["needle_passed"])
        self.assertIn("not found", " ".join(report["runs"][0]["failures"]))
        self.assertEqual(report["summary"]["failed"], 1)

    def test_metric_mismatch_fails_gate(self) -> None:
        self.state.metric_increment = 10
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "64",
            "--check-prefill-metric",
        )
        self.assertEqual(proc.returncode, 1, (proc.stdout, proc.stderr))
        self.assertIn("deviates", proc.stdout)

    def test_missing_metric_fails_when_required(self) -> None:
        self.state.metric_available = False
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "64",
            "--check-prefill-metric",
        )
        self.assertEqual(proc.returncode, 1, (proc.stdout, proc.stderr))
        self.assertIn("unavailable", proc.stdout)

    def test_transport_error_exits_3(self) -> None:
        self.state.status = 500
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "64",
        )
        self.assertEqual(proc.returncode, 3, (proc.stdout, proc.stderr))
        self.assertIn("HTTP 500", proc.stderr)

    def test_usage_fallback_and_chat_endpoint(self) -> None:
        self.state.include_usage = False
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--endpoint",
            "chat",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "96",
            "--max-tokens",
            "4",
            "--min-prefill-tok-s",
            "0.001",
        )
        self.assertEqual(proc.returncode, 0, (proc.stdout, proc.stderr))
        self.assertIn("/v1/chat/completions", self.state.paths)
        self.assertIn("tokens=96", proc.stdout)

    def test_invalid_arguments_exit_2(self) -> None:
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--lengths",
            "128",
        )
        self.assertEqual(proc.returncode, 2, (proc.stdout, proc.stderr))
        self.assertIn("--tokenizer", proc.stderr)
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Question: What is the secret code?",
            "--prompt-tokens",
            "64",
            "--metric-tolerance-pct",
            "-1",
        )
        self.assertEqual(proc.returncode, 2, (proc.stdout, proc.stderr))

    def test_no_needle_and_min_rate_gate(self) -> None:
        self.state.usage_prompt_tokens = 128
        self.state.metric_increment = 128
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Hello",
            "--prompt-tokens",
            "128",
            "--no-needle",
            "--min-prefill-tok-s",
            "1000000",
        )
        self.assertEqual(proc.returncode, 1, (proc.stdout, proc.stderr))
        self.assertIn("below minimum", proc.stdout)
        proc = self._run(
            "--url",
            self.root + "/v1",
            "--model",
            "mock",
            "--prompt",
            "Hello",
            "--prompt-tokens",
            "128",
            "--no-needle",
            "--min-prefill-tok-s",
            "0.001",
        )
        self.assertEqual(proc.returncode, 0, (proc.stdout, proc.stderr))
        self.assertIn("needle=off", proc.stdout)


if __name__ == "__main__":
    unittest.main()
