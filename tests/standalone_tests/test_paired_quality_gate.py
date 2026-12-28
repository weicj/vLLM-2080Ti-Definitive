#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU unit checks for tools/paired_quality_gate.py using mock SSE endpoints."""

from __future__ import annotations

import csv
import json
import os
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
    *,
    required_token: str | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    counts: dict[str, int] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            if required_token is not None and (
                self.headers.get("Authorization") != f"Bearer {required_token}"
            ):
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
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


def _serve_sse_error() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"error":{"message":"engine failed","type":"server_error"}}\n\n'
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"



def _serve_truncated_sse() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"index":0,"text":"4","finish_reason":null}]}\n\n'
            )
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


def _serve_non_sse_200() -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            body = b'{"error":"proxy returned a non-SSE body"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"

def _run(
    tool_args: list[str], tasks: Path, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    run_env = None
    if env is not None:
        run_env = os.environ.copy()
        run_env.update(env)
    return subprocess.run(
        [sys.executable, str(TOOL), "--tasks", str(tasks), *tool_args],
        text=True,
        capture_output=True,
        env=run_env,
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
            assert report["schema_version"] == 1
            assert report["score_delta"] == 0
            assert report["text_mismatches_on_baseline_pass"] == []
            assert report["baseline"]["tasks"][0]["error_count"] == 0
            assert report["baseline"]["tasks"][0]["usage_received"] is True
            assert report["baseline"]["tasks"][0]["completion_tokens"] == 2
            assert (tmp_path / "pass.csv").exists()
            assert "paired quality gate passed" in passed.stdout
            with (tmp_path / "pass.csv").open(newline="", encoding="utf-8") as fh:
                pass_rows = {row["task"]: row for row in csv.DictReader(fh)}
            assert pass_rows["math"]["text_same"] == "True"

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
            later_mismatch_tasks = tmp_path / "later-mismatch-tasks.json"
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
            with (tmp_path / "later-mismatch.csv").open(
                newline="", encoding="utf-8"
            ) as fh:
                later_rows = {row["task"]: row for row in csv.DictReader(fh)}
            assert later_rows["math"]["text_same"] == "False"
            math_line = next(
                line for line in later.stdout.splitlines() if line.startswith("math")
            )
            assert math_line.split()[3] == "False", math_line

            # Both sides failing with identical empty text must not count as
            # matching text in the table or CSV.
            failing, failing_url = _serve_sse_error()
            try:
                both_failed = _run(
                    [
                        "--baseline-url", failing_url,
                        "--candidate-url", failing_url,
                        "--model", "mock",
                        "--repeats", "2",
                        "--out", str(tmp_path / "both-failed"),
                    ],
                    tasks,
                )
                assert both_failed.returncode == 3, (
                    both_failed.stdout,
                    both_failed.stderr,
                )
                with (tmp_path / "both-failed.csv").open(
                    newline="", encoding="utf-8"
                ) as fh:
                    failed_rows = {
                        row["task"]: row for row in csv.DictReader(fh)
                    }
                assert failed_rows["math"]["text_same"] == "False"
                assert failed_rows["cap"]["text_same"] == "False"
                assert failed_rows["math"]["baseline_text"] == ""
                assert failed_rows["math"]["candidate_text"] == ""
                math_line = next(
                    line
                    for line in both_failed.stdout.splitlines()
                    if line.startswith("math")
                )
                assert math_line.split()[3] == "False", math_line
            finally:
                failing.shutdown()
                failing.server_close()

            # Even without --fail-on-mismatch, successful repeats that disagree
            # with each other fail the gate as a quality failure.
            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve({"2+2": ["4", "5"]})
            inconsistent = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "2",
                    "--out", str(tmp_path / "inconsistent"),
                ],
                later_mismatch_tasks,
            )
            assert inconsistent.returncode == 1, (
                inconsistent.stdout,
                inconsistent.stderr,
            )
            report = json.loads((tmp_path / "inconsistent.json").read_text())
            assert report["candidate_repeat_inconsistent"] == ["math"]
            assert "inconsistent repeats" in inconsistent.stderr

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
            assert failed_then_ok.returncode == 3, (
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

            # Invalid JSON task shapes and CLI values are usage errors (exit 2),
            # separate from request failures (exit 3) and quality regressions (exit 1).
            missing_tasks = tmp_path / "missing-tasks.json"
            missing_tasks.write_text(json.dumps({"not_tasks": []}))
            missing = _run([*args], missing_tasks)
            assert missing.returncode == 2, (missing.stdout, missing.stderr)
            assert "must contain a 'tasks' list" in missing.stderr

            bad_stop_tasks = tmp_path / "bad-stop.json"
            bad_stop_tasks.write_text(
                json.dumps(
                    [{"id": "math", "prompt": "2+2", "stop": [1]}]
                )
            )
            bad_stop = _run([*args], bad_stop_tasks)
            assert bad_stop.returncode == 2, (bad_stop.stdout, bad_stop.stderr)
            assert "stop list must contain non-empty strings" in bad_stop.stderr

            bad_limit = _run([*args, "--max-tokens", "0"], tasks)
            assert bad_limit.returncode == 2, (bad_limit.stdout, bad_limit.stderr)
            assert "--max-tokens must be >= 1" in bad_limit.stderr

            bad_timeout = _run([*args, "--timeout", "nan"], tasks)
            assert bad_timeout.returncode == 2, (bad_timeout.stdout, bad_timeout.stderr)
            assert "finite number" in bad_timeout.stderr

            # Bearer auth is sent when configured, never written to reports, and
            # a missing token produces a request failure rather than a quality fail.
            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve(
                {"2+2": "4", "fr capital": "Paris"}, required_token="sekret-token"
            )
            auth_args = [
                "--baseline-url", baseline_url,
                "--candidate-url", candidate_url,
                "--model", "mock",
                "--repeats", "1",
            ]
            no_auth = _run(
                [*auth_args, "--out", str(tmp_path / "no-auth")],
                tasks,
            )
            assert no_auth.returncode == 3, (no_auth.stdout, no_auth.stderr)
            no_auth_report = json.loads((tmp_path / "no-auth.json").read_text())
            assert no_auth_report["candidate_errors"] == ["math", "cap"]
            assert "HTTP Error 401" in no_auth_report["candidate"]["tasks"][0]["error"]
            assert "sekret-token" not in json.dumps(no_auth_report)
            with_auth = _run(
                [
                    *auth_args,
                    "--candidate-api-key", "sekret-token",
                    "--out", str(tmp_path / "with-auth"),
                ],
                tasks,
            )
            assert with_auth.returncode == 0, (with_auth.stdout, with_auth.stderr)
            with_auth_text = (tmp_path / "with-auth.json").read_text()
            assert "sekret-token" not in with_auth_text
            env_auth = _run(
                [*auth_args, "--out", str(tmp_path / "env-auth")],
                tasks,
                env={"CANDIDATE_API_KEY": "sekret-token"},
            )
            assert env_auth.returncode == 0, (env_auth.stdout, env_auth.stderr)
            assert "sekret-token" not in (tmp_path / "env-auth.json").read_text()

            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve_sse_error()
            sse_error = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "1",
                    "--out", str(tmp_path / "sse-error"),
                ],
                tasks,
            )
            assert sse_error.returncode == 3, (sse_error.stdout, sse_error.stderr)
            sse_report = json.loads((tmp_path / "sse-error.json").read_text())
            assert sse_report["candidate_errors"] == ["math", "cap"]
            assert "server error event" in sse_report["candidate"]["tasks"][0]["error"]
            assert sse_report["candidate"]["tasks"][0]["all_runs_successful"] is False

            # Tasks without an expected answer are valid parity checks and must
            # participate in --fail-on-mismatch.
            parity_tasks = tmp_path / "parity.json"
            parity_tasks.write_text(json.dumps([{"id": "parity", "prompt": "2+2"}]))
            for helper, needle in (
                (_serve_truncated_sse, "truncated or non-SSE response"),
                (_serve_non_sse_200, "truncated or non-SSE response"),
            ):
                candidate.shutdown()
                candidate.server_close()
                candidate, candidate_url = helper()
                broken = _run(
                    [
                        "--baseline-url", baseline_url,
                        "--candidate-url", candidate_url,
                        "--model", "mock",
                        "--repeats", "1",
                        "--out", str(tmp_path / f"broken-{needle[:5]}"),
                    ],
                    tasks,
                )
                assert broken.returncode == 3, (broken.stdout, broken.stderr)
                broken_report = json.loads(
                    (tmp_path / f"broken-{needle[:5]}.json").read_text()
                )
                assert broken_report["candidate_errors"] == ["math", "cap"]
                assert needle in broken_report["candidate"]["tasks"][0]["error"]

            candidate.shutdown()
            candidate.server_close()
            candidate, candidate_url = _serve({"2+2": "5"})
            parity = _run(
                [
                    "--baseline-url", baseline_url,
                    "--candidate-url", candidate_url,
                    "--model", "mock",
                    "--repeats", "1",
                    "--fail-on-mismatch",
                    "--out", str(tmp_path / "parity-mismatch"),
                ],
                parity_tasks,
            )
            assert parity.returncode == 1, (parity.stdout, parity.stderr)
            parity_report = json.loads((tmp_path / "parity-mismatch.json").read_text())
            assert parity_report["text_mismatches_on_baseline_pass"] == ["parity"]
        finally:
            for server in (baseline, candidate):
                server.shutdown()
                server.server_close()
    print("paired_quality_gate standalone checks passed")


if __name__ == "__main__":
    main()
