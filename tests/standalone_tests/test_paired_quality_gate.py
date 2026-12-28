#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit checks for tools/paired_quality_gate.py using mock SSE endpoints."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "paired_quality_gate.py"


def _serve(
    responses: dict[str, str | list[str]],
) -> tuple[ThreadingHTTPServer, str]:
    counts: dict[str, int] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            prompt = payload.get("prompt", "")
            response = responses.get(prompt, "?")
            if isinstance(response, list):
                index = counts.get(prompt, 0)
                counts[prompt] = index + 1
                text = response[min(index, len(response) - 1)]
            else:
                text = response
            chunks = [text[: len(text) // 2], text[len(text) // 2 :]]
            chunks = [chunk for chunk in chunks if chunk] or [""]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                event = {
                    "choices": [{"index": 0, "text": chunk, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            usage = {
                "choices": [],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            }
            self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


def _serve_fail_then_ok() -> tuple[ThreadingHTTPServer, str]:
    attempts = {"count": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            if attempts["count"] == 0:
                attempts["count"] += 1
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            attempts["count"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            event = {
                "choices": [{"index": 0, "text": "4", "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(
                b'data: {"choices": [], "usage": {"prompt_tokens": 8, '
                b'"completion_tokens": 2, "total_tokens": 10}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


def _run(tool_args: list[str], tasks: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), "--tasks", str(tasks), *tool_args],
        text=True,
        capture_output=True,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tasks = tmp_path / "tasks.json"
        tasks.write_text(
            json.dumps(
                [
                    {"id": "math", "prompt": "2+2", "expected": "4"},
                    {"id": "cap", "prompt": "fr capital", "expected": "Paris"},
                ]
            )
        )
        baseline_responses = {"2+2": "4", "fr capital": "Paris"}
        baseline, baseline_url = _serve(baseline_responses)
        candidate, candidate_url = _serve(baseline_responses)
        try:
            args = [
                "--baseline-url", baseline_url,
                "--candidate-url", candidate_url,
                "--model", "mock",
                "--repeats", "1",
            ]
            out = tmp_path / "pass"
            passed = _run([*args, "--out", str(out)], tasks)
            assert passed.returncode == 0, (passed.stdout, passed.stderr)
            report = json.loads((tmp_path / "pass.json").read_text())
            assert report["score_delta"] == 0
            assert report["text_mismatches_on_baseline_pass"] == []
            assert (tmp_path / "pass.csv").exists()
            assert "paired quality gate passed" in passed.stdout

            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve({"2+2": "5", "fr capital": "Paris"})
            regressed = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "1",
                    "--out", str(tmp_path / "fail"),
                ],
                tasks,
            )
            assert regressed.returncode == 1, (regressed.stdout, regressed.stderr)
            report = json.loads((tmp_path / "fail.json").read_text())
            assert report["score_delta"] == -1
            assert report["candidate"]["passed"] == 1
            assert "candidate passed fewer tasks" in regressed.stderr

            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve({"2+2": "4 (yes)", "fr capital": "Paris"})
            mismatch = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "1",
                    "--fail-on-mismatch",
                ],
                tasks,
            )
            assert mismatch.returncode == 1, (mismatch.stdout, mismatch.stderr)
            assert "text mismatches on ['math']" in mismatch.stderr

            duplicate_tasks = tmp_path / "duplicate.json"
            duplicate_tasks.write_text(
                json.dumps(
                    [
                        {"id": "dup", "prompt": "2+2", "expected": "4"},
                        {"id": "dup", "prompt": "3+3", "expected": "6"},
                    ]
                )
            )
            duplicate = _run(
                [*args, "--out", str(tmp_path / "duplicate")],
                duplicate_tasks,
            )
            assert duplicate.returncode == 2, (duplicate.stdout, duplicate.stderr)
            assert "duplicate task id" in duplicate.stderr

            bad_regex_tasks = tmp_path / "bad-regex.json"
            bad_regex_tasks.write_text(
                json.dumps(
                    [
                        {
                            "id": "regex",
                            "prompt": "2+2",
                            "expected": "(",
                            "match": "regex",
                        }
                    ]
                )
            )
            bad_regex = _run(
                [*args, "--out", str(tmp_path / "bad-regex")],
                bad_regex_tasks,
            )
            assert bad_regex.returncode == 2, (bad_regex.stdout, bad_regex.stderr)
            assert "invalid regex" in bad_regex.stderr

            # Fail when a later repeat diverges from baseline even if the first
            # repeat matches and all repeats still pass the expected predicate.
            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve({"2+2": ["4", "5"]})
            later_mismatch_tasks = tmp_path / "later-mismatch.json"
            later_mismatch_tasks.write_text(
                json.dumps(
                    [{"id": "math", "prompt": "2+2", "expected": ["4", "5"]}]
                )
            )
            later = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "2",
                    "--fail-on-mismatch",
                    "--out", str(tmp_path / "later-mismatch"),
                ],
                later_mismatch_tasks,
            )
            assert later.returncode == 1, (later.stdout, later.stderr)
            report = json.loads((tmp_path / "later-mismatch.json").read_text())
            assert report["text_mismatches_on_baseline_pass"] == ["math"]
            assert not report["candidate"]["tasks"][0]["repeat_consistent"]
            assert "text mismatches on ['math']" in later.stderr

            # A failed repeat is preserved in the report even if a later repeat
            # succeeds; request errors must fail the gate.
            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve_fail_then_ok()
            failed_then_ok = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "2",
                    "--out", str(tmp_path / "failed-then-ok"),
                ],
                tmp_path / "tasks.json",
            )
            assert failed_then_ok.returncode == 1, (
                failed_then_ok.stdout,
                failed_then_ok.stderr,
            )
            report = json.loads((tmp_path / "failed-then-ok.json").read_text())
            assert report["candidate_errors"] == ["math"]
            failed_task = report["candidate"]["tasks"][0]
            assert failed_task["match"] is False
            assert len(failed_task["errors"]) == 1
            assert "HTTP Error 500" in failed_task["errors"][0]
            assert failed_task["repeat_consistent"] is False
        finally:
            for server in (baseline, candidate):
                server.shutdown()
                server.server_close()
    print("paired_quality_gate standalone checks passed")


if __name__ == "__main__":
    main()
