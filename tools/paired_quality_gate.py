#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired deterministic quality and timing gate for two vLLM endpoints.

The gate sends the same greedy requests to a baseline and a candidate server,
checks each task against an expected answer/pattern, and reports paired
prefill/decode timings from streaming responses. It is intended for validating
SM75 quantization and kernel changes where a single numeric unit test can miss
answer flips on real tasks.

Example:
    python3 tools/paired_quality_gate.py \
      --baseline-url http://127.0.0.1:18801/v1 \
      --candidate-url http://127.0.0.1:18802/v1 \
      --model Qwen4-35B-A3B-W4A16-AutoRound \
      --out /tmp/w4a8-gate

A JSON task file may be supplied with ``--tasks``. Each task has ``id``,
``prompt``, optional ``expected`` (string or list), optional ``match``
(``contains`` [default], ``exact``, ``prefix`` or ``regex``), and optional
``max_tokens``/``stop`` overrides. With no ``--tasks`` file, a small built-in
suite is used.

Optional bearer auth is supported with ``--api-key`` /
``--baseline-api-key`` / ``--candidate-api-key`` or the corresponding
``OPENAI_API_KEY`` / ``BASELINE_API_KEY`` / ``CANDIDATE_API_KEY`` environment
variables (keys are never written to reports). Decode throughput uses ``(completion_tokens - 1) / (elapsed - ttft)``
and requires the stream's usage block; prefill uses ``prompt_tokens / ttft``.
Exit codes: 0 pass, 1 quality regression/mismatch/inconsistent repeats,
2 invalid arguments/tasks, 3 endpoint request failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_TASKS: list[dict[str, Any]] = [
    {
        "id": "capital_fr",
        "prompt": "What is the capital of France? Choose one: A) London B) Paris C) Rome D) Berlin.\nAnswer:",
        "expected": ["B", "Paris"],
        "match": "contains",
        "max_tokens": 16,
    },
    {
        "id": "mul_17_23",
        "prompt": "What is 17 * 23? Give only the number.\nAnswer:",
        "expected": "391",
        "match": "contains",
        "max_tokens": 16,
    },
    {
        "id": "pow_2_10",
        "prompt": "What is 2 ** 10? Give only the number.\nAnswer:",
        "expected": "1024",
        "match": "contains",
        "max_tokens": 16,
    },
    {
        "id": "reverse_word",
        "prompt": "Reverse the letters in the word 'stressed'. Give only the reversed word.\nAnswer:",
        "expected": "desserts",
        "match": "contains",
        "max_tokens": 16,
    },
    {
        "id": "translate_hello",
        "prompt": "Translate 'Hello, world!' into Simplified Chinese. Give only the translation.\nAnswer:",
        "expected": ["你好", "世界"],
        "match": "contains",
        "max_tokens": 32,
    },
    {
        "id": "prime_97",
        "prompt": "What is the largest two-digit prime number? Give only the number.\nAnswer:",
        "expected": "97",
        "match": "contains",
        "max_tokens": 16,
    },
]


MATCH_MODES = ("contains", "exact", "prefix", "regex")
EXIT_OK = 0
EXIT_QUALITY_FAILURE = 1
EXIT_REQUEST_FAILURE = 3


def _normalise_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    path = "chat/completions" if endpoint == "chat" else "completions"
    return f"{base}/{path}"


def _stream_request(
    url: str,
    model: str,
    task: dict[str, Any],
    *,
    endpoint: str,
    max_tokens: int,
    timeout: float,
    disable_thinking: bool,
    api_key: str | None = None,
) -> dict[str, Any]:
    prompt = task["prompt"]
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": int(task.get("max_tokens", max_tokens)),
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    stop = task.get("stop")
    if stop:
        payload["stop"] = stop
    if endpoint == "chat":
        payload["messages"] = [{"role": "user", "content": prompt}]
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["prompt"] = prompt

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    start = time.perf_counter()
    first_token_at: float | None = None
    parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    saw_data_event = False
    saw_done = False
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                saw_done = True
                break
            if not data:
                continue
            saw_data_event = True
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                raise ValueError("SSE chunk is not a JSON object")
            if chunk.get("error"):
                raise RuntimeError(
                    "server error event: "
                    + json.dumps(chunk["error"], ensure_ascii=False)
                )
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                text = choice.get("text")
                if text is None:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    parts.append(text)
    if (not saw_data_event and not saw_done) or (
        not saw_done and not finish_reason
    ):
        raise RuntimeError("truncated or non-SSE response")
    end = time.perf_counter()
    ttft = None if first_token_at is None else first_token_at - start
    elapsed = end - start
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    # TTFT includes queueing/network/tokenization; the first emitted token
    # arrives at ttft, so subsequent-token decode speed excludes it.
    prefill_tok_s = (
        prompt_tokens / ttft
        if isinstance(prompt_tokens, (int, float)) and ttft and ttft > 0
        else None
    )
    decode_tokens = None
    if isinstance(completion_tokens, (int, float)) and completion_tokens > 1:
        decode_tokens = float(completion_tokens) - 1.0
    decode_tok_s = (
        decode_tokens / (elapsed - ttft)
        if decode_tokens is not None
        and ttft is not None
        and elapsed > ttft
        else None
    )
    return {
        "text": "".join(parts),
        "ttft_s": ttft,
        "elapsed_s": elapsed,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "usage_received": bool(usage),
    }


def _matches(text: str, task: dict[str, Any]) -> bool | None:
    expected = task.get("expected")
    if expected is None:
        return None
    values = expected if isinstance(expected, list) else [expected]
    actual = text.strip()
    mode = task.get("match", "contains")
    if mode == "exact":
        return any(actual == value for value in values)
    if mode == "prefix":
        return any(actual.startswith(value) for value in values)
    if mode == "regex":
        return any(re.search(value, actual) for value in values)
    if mode == "contains":
        lowered = actual.lower()
        return any(str(value).lower() in lowered for value in values)
    raise ValueError(f"unsupported match mode: {mode}")


def _median(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if isinstance(value, (int, float))]
    return statistics.median(clean) if clean else None


def _validate_tasks(tasks: Any) -> list[dict[str, Any]]:
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("--tasks must contain a non-empty task list")
    seen_ids: set[str] = set()
    for index, task in enumerate(tasks):
        if not isinstance(task, dict) or "id" not in task or "prompt" not in task:
            raise ValueError(f"task #{index} needs 'id' and 'prompt'")
        task_id = task["id"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"task #{index} id must be a non-empty string")
        if task_id in seen_ids:
            raise ValueError(f"duplicate task id: {task_id}")
        seen_ids.add(task_id)
        if not isinstance(task["prompt"], str):
            raise ValueError(f"task {task_id!r} prompt must be a string")
        mode = task.get("match", "contains")
        if mode not in MATCH_MODES:
            raise ValueError(f"task {task_id!r} has unsupported match mode: {mode}")
        expected = task.get("expected")
        if expected is not None:
            values = expected if isinstance(expected, list) else [expected]
            if not values or any(not isinstance(value, str) for value in values):
                raise ValueError(
                    f"task {task_id!r} expected must be a string or list of strings"
                )
            if mode == "regex":
                for pattern in values:
                    try:
                        re.compile(pattern)
                    except re.error as exc:
                        raise ValueError(
                            f"task {task_id!r} has invalid regex {pattern!r}: {exc}"
                        ) from exc
        if "max_tokens" in task:
            max_tokens = task["max_tokens"]
            if (
                not isinstance(max_tokens, int)
                or isinstance(max_tokens, bool)
                or max_tokens < 1
            ):
                raise ValueError(
                    f"task {task_id!r} max_tokens must be a positive integer"
                )
        stop = task.get("stop")
        if stop is not None:
            if not isinstance(stop, (str, list)) or not stop:
                raise ValueError(f"task {task_id!r} stop must be a non-empty string or list")
            if isinstance(stop, list) and any(
                not isinstance(value, str) or not value for value in stop
            ):
                raise ValueError(
                    f"task {task_id!r} stop list must contain non-empty strings"
                )
    return tasks


def _describe_request_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read(500).decode("utf-8", "replace").strip()
        except Exception:  # noqa: BLE001
            body = ""
        if body:
            message = f"{message}: {body}"
    return message


def _evaluate_endpoint(
    label: str,
    base_url: str,
    model: str,
    tasks: list[dict[str, Any]],
    args: argparse.Namespace,
    api_key: str | None = None,
) -> dict[str, Any]:
    url = _normalise_url(base_url, args.endpoint)
    results: list[dict[str, Any]] = []
    for task in tasks:
        runs: list[dict[str, Any]] = []
        for _ in range(args.repeats):
            error: str | None = None
            try:
                run = _stream_request(
                    url,
                    model,
                    task,
                    endpoint=args.endpoint,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    disable_thinking=args.disable_thinking,
                    api_key=api_key,
                )
            except Exception as exc:  # noqa: BLE001
                error = _describe_request_error(exc)
                run = {
                    "text": "",
                    "match": False,
                    "ttft_s": None,
                    "elapsed_s": None,
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "finish_reason": None,
                    "usage_received": False,
                }
            run["match"] = _matches(run["text"], task) if error is None else False
            run["error"] = error
            runs.append(run)
        errors = [run["error"] for run in runs if run["error"]]
        texts = [run["text"] for run in runs]
        matches = [run["match"] for run in runs]
        if all(match is None for match in matches):
            task_match: bool | None = None
        else:
            task_match = all(match is True for match in matches)
        all_runs_successful = not errors
        repeat_consistent = all_runs_successful and all(
            text == texts[0] for text in texts
        )
        first = runs[0]
        results.append(
            {
                "id": task["id"],
                "prompt": task["prompt"],
                "text": first["text"],
                "match": task_match,
                "match_count": sum(1 for run in runs if run["match"] is True),
                "error": errors[0] if errors else None,
                "errors": errors,
                "error_count": len(errors),
                "all_runs_successful": all_runs_successful,
                "repeat_consistent": repeat_consistent,
                "usage_received": all(run.get("usage_received") for run in runs),
                "prompt_tokens": _median([run.get("prompt_tokens") for run in runs]),
                "completion_tokens": _median(
                    [run.get("completion_tokens") for run in runs]
                ),
                "finish_reason": first.get("finish_reason"),
                "ttft_s": _median([run["ttft_s"] for run in runs]),
                "elapsed_s": _median([run["elapsed_s"] for run in runs]),
                "prefill_tok_s": _median([run["prefill_tok_s"] for run in runs]),
                "decode_tok_s": _median([run["decode_tok_s"] for run in runs]),
                "texts": texts,
                "runs": runs,
            }
        )
    passed = sum(1 for item in results if item["match"] is True)
    return {
        "label": label,
        "url": url,
        "model": model,
        "passed": passed,
        "total": len(tasks),
        "prefill_tok_s": _median([item["prefill_tok_s"] for item in results]),
        "decode_tok_s": _median([item["decode_tok_s"] for item in results]),
        "tasks": results,
    }


def _load_tasks(path: str | None) -> list[dict[str, Any]]:
    if path is None:
        return _validate_tasks(DEFAULT_TASKS)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "tasks" not in raw:
            raise ValueError("--tasks JSON object must contain a 'tasks' list")
        tasks = raw["tasks"]
    else:
        tasks = raw
    return _validate_tasks(tasks)


def _print_table(baseline: dict[str, Any], candidate: dict[str, Any]) -> None:
    by_id = {item["id"]: item for item in candidate["tasks"]}
    print(
        f"{'task':<20} {'base':>6} {'cand':>6} {'same':>5} "
        f"{'base prefill':>13} {'cand prefill':>13} "
        f"{'base decode':>12} {'cand decode':>12}"
    )
    for base_item in baseline["tasks"]:
        cand_item = by_id[base_item["id"]]
        same = (
            base_item["texts"] == cand_item["texts"]
            and base_item["all_runs_successful"]
            and cand_item["all_runs_successful"]
        )
        def fmt(value: Any) -> str:
            return "-" if value is None else f"{value:.1f}"
        print(
            f"{base_item['id']:<20} "
            f"{str(base_item['match']):>6} {str(cand_item['match']):>6} "
            f"{str(same):>5} "
            f"{fmt(base_item['prefill_tok_s']):>13} "
            f"{fmt(cand_item['prefill_tok_s']):>13} "
            f"{fmt(base_item['decode_tok_s']):>12} "
            f"{fmt(cand_item['decode_tok_s']):>12}"
        )
    print(
        f"passed: baseline {baseline['passed']}/{baseline['total']}, "
        f"candidate {candidate['passed']}/{candidate['total']}; "
        f"prefill median {baseline['prefill_tok_s']} -> "
        f"{candidate['prefill_tok_s']} tok/s; "
        f"decode median {baseline['decode_tok_s']} -> "
        f"{candidate['decode_tok_s']} tok/s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-url", required=True, help="e.g. http://127.0.0.1:18801/v1")
    parser.add_argument("--candidate-url", required=True, help="e.g. http://127.0.0.1:18802/v1")
    parser.add_argument("--model", default="", help="served model name for both endpoints")
    parser.add_argument("--baseline-model", help="override served model name for baseline")
    parser.add_argument("--candidate-model", help="override served model name for candidate")
    parser.add_argument(
        "--api-key",
        help="bearer token for both endpoints (not written to reports); "
        "falls back to OPENAI_API_KEY",
    )
    parser.add_argument("--baseline-api-key", help="bearer token for baseline only")
    parser.add_argument("--candidate-api-key", help="bearer token for candidate only")
    parser.add_argument("--tasks", help="JSON task list; defaults to the built-in short suite")
    parser.add_argument("--endpoint", choices=("completions", "chat"), default="completions")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--disable-thinking", action="store_true",
                        help="pass chat_template_kwargs.enable_thinking=false for chat")
    parser.add_argument("--out", type=Path, help="write <out>.json and <out>.csv")
    parser.add_argument("--allow-score-drop", type=int, default=0,
                        help="allowed candidate passed-task drop before failing")
    parser.add_argument("--fail-on-mismatch", action="store_true",
                        help="fail if any baseline-passing or expected-free task produces different text")
    parser.add_argument("--min-baseline-pass", type=int, default=0,
                        help="minimum baseline passed tasks before candidate comparison (default 0)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite number > 0")
    if args.allow_score_drop < 0:
        parser.error("--allow-score-drop must be >= 0")
    if args.min_baseline_pass < 0:
        parser.error("--min-baseline-pass must be >= 0")

    try:
        tasks = _load_tasks(args.tasks)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    baseline_model = args.baseline_model or args.model
    candidate_model = args.candidate_model or args.model
    baseline_api_key = (
        args.baseline_api_key
        if args.baseline_api_key is not None
        else (
            args.api_key
            or os.environ.get("BASELINE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
    )
    candidate_api_key = (
        args.candidate_api_key
        if args.candidate_api_key is not None
        else (
            args.api_key
            or os.environ.get("CANDIDATE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
    )
    baseline = _evaluate_endpoint(
        "baseline", args.baseline_url, baseline_model, tasks, args, baseline_api_key
    )
    candidate = _evaluate_endpoint(
        "candidate", args.candidate_url, candidate_model, tasks, args, candidate_api_key
    )
    _print_table(baseline, candidate)

    by_id = {item["id"]: item for item in candidate["tasks"]}
    mismatches = [
        base_item["id"]
        for base_item in baseline["tasks"]
        if base_item["match"] is not False
        and (
            base_item["texts"] != by_id[base_item["id"]]["texts"]
            or not base_item["all_runs_successful"]
            or not by_id[base_item["id"]]["all_runs_successful"]
        )
    ]
    baseline_errors = [
        item["id"] for item in baseline["tasks"] if not item["all_runs_successful"]
    ]
    candidate_errors = [
        item["id"] for item in candidate["tasks"] if not item["all_runs_successful"]
    ]
    baseline_repeat_inconsistent = [
        item["id"]
        for item in baseline["tasks"]
        if item["all_runs_successful"] and not item["repeat_consistent"]
    ]
    candidate_repeat_inconsistent = [
        item["id"]
        for item in candidate["tasks"]
        if item["all_runs_successful"] and not item["repeat_consistent"]
    ]
    if baseline_errors:
        print(f"baseline request errors: {baseline_errors}", file=sys.stderr)
    if candidate_errors:
        print(f"candidate request errors: {candidate_errors}", file=sys.stderr)
    if baseline["passed"] == 0 and any(
        item["match"] is False for item in baseline["tasks"]
    ):
        print(
            "warning: baseline passed 0/"
            f"{baseline['total']} tasks; check baseline health or use "
            "--min-baseline-pass",
            file=sys.stderr,
        )

    report = {
        "schema_version": 1,
        "endpoint": args.endpoint,
        "repeats": args.repeats,
        "max_tokens": args.max_tokens,
        "tasks_file": args.tasks,
        "baseline": baseline,
        "candidate": candidate,
        "score_delta": candidate["passed"] - baseline["passed"],
        "text_mismatches_on_baseline_pass": mismatches,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "baseline_repeat_inconsistent": baseline_repeat_inconsistent,
        "candidate_repeat_inconsistent": candidate_repeat_inconsistent,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        json_path = args.out.with_suffix(".json")
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        csv_path = args.out.with_suffix(".csv")
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "task", "baseline_match", "candidate_match", "text_same",
                "baseline_all_runs_successful", "candidate_all_runs_successful",
                "baseline_repeat_consistent", "candidate_repeat_consistent",
                "baseline_error", "candidate_error",
                "baseline_prefill_tok_s", "candidate_prefill_tok_s",
                "baseline_decode_tok_s", "candidate_decode_tok_s",
                "baseline_text", "candidate_text",
            ])
            for base_item in baseline["tasks"]:
                cand_item = by_id[base_item["id"]]
                writer.writerow([
                    base_item["id"], base_item["match"], cand_item["match"],
                    base_item["texts"] == cand_item["texts"],
                    base_item["all_runs_successful"],
                    cand_item["all_runs_successful"],
                    base_item["repeat_consistent"],
                    cand_item["repeat_consistent"],
                    base_item["error"] or "",
                    cand_item["error"] or "",
                    base_item["prefill_tok_s"], cand_item["prefill_tok_s"],
                    base_item["decode_tok_s"], cand_item["decode_tok_s"],
                    base_item["text"], cand_item["text"],
                ])
        print(f"wrote {json_path} and {csv_path}")

    regressed = report["score_delta"] < -args.allow_score_drop
    mismatched = args.fail_on_mismatch and bool(mismatches)
    inconsistent = bool(baseline_repeat_inconsistent or candidate_repeat_inconsistent)
    request_failed = bool(candidate_errors or baseline_errors)
    baseline_too_low = baseline["passed"] < args.min_baseline_pass
    if request_failed:
        print(
            "paired quality gate failed: endpoint request errors "
            "(exit 3; quality/usage failures use exit 1/2)",
            file=sys.stderr,
        )
        return EXIT_REQUEST_FAILURE
    if regressed or mismatched or inconsistent or baseline_too_low:
        if baseline_too_low:
            print(
                f"quality gate failed: baseline passed {baseline['passed']}/"
                f"{baseline['total']}, below --min-baseline-pass "
                f"{args.min_baseline_pass}",
                file=sys.stderr,
            )
        if regressed:
            print("quality gate failed: candidate passed fewer tasks", file=sys.stderr)
        if mismatched:
            print(f"quality gate failed: text mismatches on {mismatches}", file=sys.stderr)
        if inconsistent:
            print(
                "quality gate failed: inconsistent repeats "
                f"baseline={baseline_repeat_inconsistent} "
                f"candidate={candidate_repeat_inconsistent}",
                file=sys.stderr,
            )
        return EXIT_QUALITY_FAILURE
    print("paired quality gate passed")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
