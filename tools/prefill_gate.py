#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent prefill throughput, metric, and needle-retrieval gate.

The gate sends streaming OpenAI-compatible requests with fresh prompts, measures
time-to-first-token, computes effective prefill throughput from prompt tokens
and TTFT, cross-checks vLLM's prefill-computed-token counter, and optionally
checks a needle inserted at a configurable depth.

Example:
    python3 tools/prefill_gate.py \
      --url http://127.0.0.1:8000/v1 \
      --model Qwen4-35B-A3B-NVFP4 \
      --tokenizer /path/to/Qwen4-35B-A3B-NVFP4 \
      --lengths 4096,32768,131072 \
      --check-prefill-metric \
      --out /tmp/qwen4-prefill

Exit codes: 0 pass, 1 gate failure, 2 invalid arguments/config, 3 request or
transport failure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


METRIC_NAME = "vllm:prefill_computed_tokens_total"
FILLER_PARAGRAPH = (
    "The archive contains routine notes about weather, transport, maintenance "
    "schedules, and historical records. None of these details are needed for the "
    "final question. "
)
_METRIC_RE = re.compile(
    r"^\s*([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)"
)
CANCEL_REASONING = ("reasoning", "reasoning_content")


class RequestFailure(RuntimeError):
    """The endpoint could not complete a streaming request."""


class ConfigFailure(ValueError):
    """Invalid CLI input or missing local dependency."""


def normalize_api_base(url: str) -> str:
    url = url.rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        return url
    path = f"{path}/v1" if path else "/v1"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def api_url(api_base: str, endpoint: str) -> str:
    path = {"completions": "completions", "chat": "chat/completions"}[endpoint]
    return f"{normalize_api_base(api_base)}/{path}"


def derive_metrics_url(api_base: str) -> str:
    parsed = urllib.parse.urlsplit(api_base.rstrip("/"))
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    path = f"{path}/metrics" if path else "/metrics"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def _decode(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)


def _take_filler(filler_ids: list[int], count: int) -> list[int]:
    if count <= 0:
        return []
    repeats = count // len(filler_ids) + 1
    return (filler_ids * repeats)[:count]


def build_length_prompt(
    tokenizer: Any,
    target_tokens: int,
    *,
    needle_code: str | None = None,
    needle_depth: float = 0.5,
    nonce: str = "",
    question: str | None = None,
) -> tuple[str, int]:
    """Return a prompt whose tokenizer-measured length is close to target_tokens.

    The filler, optional needle, and question are assembled from token IDs and
    then re-encoded a few times to absorb tokenizer boundary merges. ``actual``
    is returned so callers can record the true constructed length.
    """
    if target_tokens <= 0:
        raise ConfigFailure("target token length must be positive")
    prefix = f"[request {nonce}]\n" if nonce else ""
    if needle_code:
        question = question or "What is the secret code? Reply with only the code."
        suffix = f"\nQuestion: {question}\n"
        needle_text = f"\nImportant note: the secret code is {needle_code}.\n"
    else:
        suffix = f"\n{question or 'Reply with exactly: PREFILL_OK'}\n"
        needle_text = ""
    prefix_ids = _encode(tokenizer, prefix)
    suffix_ids = _encode(tokenizer, suffix)
    needle_ids = _encode(tokenizer, needle_text) if needle_text else []
    filler_ids = _encode(tokenizer, FILLER_PARAGRAPH)
    if not filler_ids:
        raise ConfigFailure("tokenizer produced no tokens for the filler text")
    fixed = len(prefix_ids) + len(suffix_ids) + len(needle_ids)
    if target_tokens <= fixed + 4:
        raise ConfigFailure(
            f"target_tokens={target_tokens} is too small for prefix/needle/question "
            f"({fixed} tokens)"
        )
    body_count = target_tokens - fixed
    depth = min(1.0, max(0.0, needle_depth))
    split = int(round(body_count * depth)) if needle_text else 0
    before_ids = _take_filler(filler_ids, split)
    after_ids = _take_filler(filler_ids, body_count - split)
    prompt = ""
    for _ in range(10):
        prompt = (
            prefix
            + _decode(tokenizer, before_ids)
            + needle_text
            + _decode(tokenizer, after_ids)
            + suffix
        )
        actual = len(_encode(tokenizer, prompt))
        delta = target_tokens - actual
        if delta == 0:
            break
        if delta > 0:
            after_ids.extend(_take_filler(filler_ids, delta))
        elif len(after_ids) > -delta + 1:
            after_ids = after_ids[: delta]
        elif len(before_ids) > -delta + 1:
            before_ids = before_ids[: delta]
        else:
            break
    return prompt, len(_encode(tokenizer, prompt))


def inject_needle(prompt: str, needle_code: str, depth: float = 0.5) -> str:
    if needle_code in prompt:
        return prompt
    depth = min(1.0, max(0.0, depth))
    position = int(round(len(prompt) * depth))
    note = f"\nImportant note: the secret code is {needle_code}.\n"
    return prompt[:position] + note + prompt[position:]


def load_tokenizer(source: str) -> Any:
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise ConfigFailure(
            "--tokenizer requires the transformers package; install it or use "
            "--prompt/--prompt-tokens"
        ) from exc
    try:
        return AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001
        raise ConfigFailure(f"failed to load tokenizer from {source}: {exc}") from exc


def _request_payload(
    *,
    model: str,
    endpoint: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    include_stream_usage: bool,
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if include_stream_usage:
        payload["stream_options"] = {"include_usage": True}
    if endpoint == "chat":
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    payload.update(extra_body)
    return payload


def stream_request(
    api_base: str,
    endpoint: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    url = api_url(api_base, endpoint)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": "vllm-2080ti-prefill-gate/1",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    first: float | None = None
    usage: dict[str, Any] | None = None
    parts: list[str] = []
    chunks = 0
    stream_done = False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            if "application/json" in content_type.lower():
                body = response.read().decode("utf-8", "replace")[:500]
                raise RequestFailure(
                    f"endpoint returned non-streaming JSON instead of SSE: {body}"
                )
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    stream_done = True
                    break
                if not data:
                    continue
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise RequestFailure(f"stream error: {obj['error']}")
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                token_ids = choice.get("token_ids")
                if endpoint == "completions":
                    text = choice.get("text")
                else:
                    delta = choice.get("delta") or {}
                    text = "".join(
                        part
                        for part in (
                            delta.get("reasoning_content"),
                            delta.get("reasoning"),
                            delta.get("content"),
                        )
                        if isinstance(part, str)
                    )
                if token_ids or (isinstance(text, str) and text):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    chunks += 1
                    if isinstance(text, str):
                        parts.append(text)
            total = time.perf_counter() - started
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RequestFailure(f"HTTP {exc.code}: {body}") from exc
    except RequestFailure:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RequestFailure(f"request failed: {exc}") from exc
    if first is None:
        raise RequestFailure("stream completed without content tokens")
    ttft_s = max(first - started, 1e-9)
    return {
        "ttft_s": ttft_s,
        "total_s": total,
        "text": "".join(parts),
        "usage": usage,
        "chunks": chunks,
        "stream_done": stream_done,
    }


def fetch_prefill_metric(
    metrics_url: str,
    *,
    timeout: float = 15.0,
) -> tuple[float | None, str | None]:
    try:
        request = urllib.request.Request(
            metrics_url,
            headers={
                "Accept": "text/plain",
                "User-Agent": "vllm-2080ti-prefill-gate/1",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return None, f"metrics endpoint unavailable: {exc}"
    values: list[float] = []
    for line in text.splitlines():
        match = _METRIC_RE.match(line)
        if not match or match.group(1) != METRIC_NAME:
            continue
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        if value == value and value not in (float("inf"), float("-inf")):
            values.append(value)
    if not values:
        return None, f"metric {METRIC_NAME} not found at {metrics_url}"
    return sum(values), None


def _usage_int(usage: dict[str, Any] | None, key: str) -> int | None:
    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_length: dict[str, Any] = {}
    lengths = sorted(
        {int(run["target_tokens"]) for run in runs if run.get("target_tokens") is not None}
    )
    for length in lengths:
        subset = [run for run in runs if run.get("target_tokens") == length]
        prefill_values = [
            float(run["prefill_tok_s"])
            for run in subset
            if _is_number(run.get("prefill_tok_s"))
        ]
        ttft_values = [
            float(run["ttft_s"]) for run in subset if _is_number(run.get("ttft_s"))
        ]
        by_length[str(length)] = {
            "runs": len(subset),
            "passed": sum(1 for run in subset if run.get("ok")),
            "prefill_tok_s_min": min(prefill_values) if prefill_values else None,
            "prefill_tok_s_median": _median(prefill_values),
            "prefill_tok_s_max": max(prefill_values) if prefill_values else None,
            "ttft_s_median": _median(ttft_values),
        }
    successful = [run for run in runs if not run.get("error")]
    return {
        "runs": len(runs),
        "passed": sum(1 for run in runs if run.get("ok")),
        "failed": sum(1 for run in runs if not run.get("ok")),
        "request_errors": sum(1 for run in runs if run.get("error")),
        "by_length": by_length,
        "prefill_tok_s_median": _median(
            [
                float(run["prefill_tok_s"])
                for run in successful
                if _is_number(run.get("prefill_tok_s"))
            ]
        ),
        "needle_passed": sum(1 for run in runs if run.get("needle_passed") is True),
        "needle_checked": sum(1 for run in runs if run.get("needle_expected")),
    }


def _print_text_report(report: dict[str, Any]) -> None:
    print(
        f"Prefill gate: url={report['url']} model={report['model']} "
        f"endpoint={report['endpoint']}"
    )
    for run in report["runs"]:
        length = run.get("target_tokens")
        label = f"target={length}" if length is not None else "prompt"
        if run.get("error"):
            print(f"  {label} run={run['repeat']}: ERROR {run['error']}")
            continue
        rate = run.get("prefill_tok_s")
        rate_text = f"{rate:.1f}" if _is_number(rate) else "n/a"
        ttft = run.get("ttft_s")
        ttft_text = f"{ttft:.3f}s" if _is_number(ttft) else "n/a"
        metric = run.get("prefill_computed_delta")
        metric_text = f"{metric:g}" if _is_number(metric) else "n/a"
        needle = run.get("needle_passed")
        needle_text = (
            "PASS" if needle is True else "FAIL" if needle is False else "off"
        )
        status = "OK" if run.get("ok") else "FAIL"
        suffix = f" [{'; '.join(run.get('failures') or [])}]" if run.get("failures") else ""
        print(
            f"  {label} run={run['repeat']}: tokens={run.get('prompt_tokens')} "
            f"ttft={ttft_text} prefill={rate_text} tok/s "
            f"metric_delta={metric_text} needle={needle_text} {status}{suffix}"
        )
    summary = report["summary"]
    median = summary.get("prefill_tok_s_median")
    median_text = f"{median:.1f}" if _is_number(median) else "n/a"
    print(
        f"Summary: {summary['passed']}/{summary['runs']} passed; "
        f"median prefill={median_text} tok/s; "
        f"needle {summary['needle_passed']}/{summary['needle_checked']}"
    )


def _write_reports(out_prefix: Path, report: dict[str, Any]) -> None:
    base = out_prefix
    if base.suffix in (".json", ".csv"):
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path = base.with_name(base.name + ".json")
    csv_path = base.with_name(base.name + ".csv")
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fields = [
        "target_tokens",
        "repeat",
        "prompt_tokens",
        "ttft_s",
        "total_s",
        "prefill_tok_s",
        "completion_tokens",
        "decode_tok_s",
        "needle_expected",
        "needle_passed",
        "prefill_computed_delta",
        "metric_prefill_tok_s",
        "ok",
        "failures",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for run in report["runs"]:
            row = dict(run)
            row["failures"] = "; ".join(run.get("failures") or [])
            writer.writerow(row)


def parse_lengths(raw: str) -> list[int]:
    lengths: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError as exc:
            raise ConfigFailure(f"invalid token length: {item!r}") from exc
        if value <= 0:
            raise ConfigFailure(f"token length must be positive: {value}")
        lengths.append(value)
    if not lengths:
        raise ConfigFailure("--lengths must contain at least one positive integer")
    return lengths


def parse_extra_body(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigFailure(f"--extra-body is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigFailure("--extra-body must be a JSON object")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure effective prefill throughput and optionally verify a needle.",
    )
    parser.add_argument("--url", required=True, help="OpenAI-compatible API base URL")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument(
        "--endpoint",
        choices=("completions", "chat"),
        default="completions",
        help="API endpoint (default: completions)",
    )
    parser.add_argument(
        "--tokenizer",
        help="local tokenizer path used to build exact-length prompts and count tokens",
    )
    parser.add_argument(
        "--lengths",
        default="4096",
        help="comma-separated target prompt token lengths (default: 4096)",
    )
    parser.add_argument("--repeats", type=int, default=1, help="runs per length")
    parser.add_argument("--prompt", help="use an explicit prompt instead of --lengths")
    parser.add_argument("--prompt-file", help="read an explicit prompt from a UTF-8 file")
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        help="fallback prompt token count when server usage and tokenizer are absent",
    )
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="bearer token (default: OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--needle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="insert a needle and verify retrieval (default: enabled)",
    )
    parser.add_argument("--needle-code", help="fixed needle code (default: random per run)")
    parser.add_argument("--needle-depth", type=float, default=0.5)
    parser.add_argument(
        "--unique",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="add a per-run request nonce to avoid prefix-cache hits (default: enabled)",
    )
    parser.add_argument(
        "--stream-usage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="request stream_options.include_usage (default: enabled)",
    )
    parser.add_argument(
        "--extra-body",
        help="JSON object merged into each request body (e.g. chat template options)",
    )
    parser.add_argument("--warmup", type=int, default=0, help="unmeasured warmup requests")
    parser.add_argument(
        "--min-prefill-tok-s",
        type=float,
        help="fail when any measured prefill rate is below this value",
    )
    parser.add_argument(
        "--check-prefill-metric",
        action="store_true",
        help=f"require {METRIC_NAME} to advance with prompt tokens",
    )
    parser.add_argument(
        "--metric-tolerance-pct",
        type=float,
        default=5.0,
        help="allowed deviation between metric delta and prompt tokens (default: 5)",
    )
    parser.add_argument(
        "--metrics-url",
        help="override Prometheus metrics URL (default: derived from --url; 'off' disables)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="stdout report format",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="prefix for <out>.json and <out>.csv reports",
    )
    return parser


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.repeats < 1:
        raise ConfigFailure("--repeats must be at least 1")
    if args.max_tokens < 1:
        raise ConfigFailure("--max-tokens must be at least 1")
    if args.timeout <= 0:
        raise ConfigFailure("--timeout must be positive")
    if not 0.0 <= args.needle_depth <= 1.0:
        raise ConfigFailure("--needle-depth must be between 0 and 1")
    if args.metric_tolerance_pct < 0:
        raise ConfigFailure("--metric-tolerance-pct must be non-negative")
    if args.prompt is not None and args.prompt_file is not None:
        raise ConfigFailure("use either --prompt or --prompt-file, not both")
    if args.prompt_tokens is not None and args.prompt_tokens <= 0:
        raise ConfigFailure("--prompt-tokens must be positive")
    explicit_prompt = args.prompt
    if args.prompt_file is not None:
        path = Path(args.prompt_file)
        if not path.is_file():
            raise ConfigFailure(f"prompt file not found: {path}")
        explicit_prompt = path.read_text(encoding="utf-8")
    extra_body = parse_extra_body(args.extra_body)
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    lengths = parse_lengths(args.lengths) if explicit_prompt is None else [None]
    if explicit_prompt is None and tokenizer is None:
        raise ConfigFailure(
            "--lengths requires --tokenizer to construct exact-length prompts; "
            "pass --prompt/--prompt-file or --tokenizer"
        )
    metrics_url: str | None
    if args.metrics_url and args.metrics_url.lower() != "off":
        metrics_url = args.metrics_url
    elif args.metrics_url and args.metrics_url.lower() == "off":
        metrics_url = None
    else:
        metrics_url = derive_metrics_url(args.url)
    if args.check_prefill_metric and metrics_url is None:
        raise ConfigFailure("--check-prefill-metric cannot be used with --metrics-url off")

    api_base = normalize_api_base(args.url)
    warmup_payload = _request_payload(
        model=args.model,
        endpoint=args.endpoint,
        prompt="Reply with exactly: OK",
        max_tokens=2,
        temperature=0.0,
        include_stream_usage=False,
        extra_body=extra_body,
    )
    for _ in range(args.warmup):
        stream_request(
            api_base,
            args.endpoint,
            warmup_payload,
            api_key=args.api_key,
            timeout=args.timeout,
        )

    runs: list[dict[str, Any]] = []
    for length in lengths:
        for repeat in range(1, args.repeats + 1):
            nonce = secrets.token_hex(4) if args.unique else ""
            needle_code = (
                args.needle_code
                if args.needle_code
                else (f"GATE-{secrets.token_hex(4).upper()}" if args.needle else None)
            )
            prompt_tokenizer_count: int | None = None
            if explicit_prompt is not None:
                prompt = explicit_prompt
                if args.unique:
                    prompt = f"[request {nonce}]\n{prompt}"
                if args.needle:
                    if not needle_code:
                        raise ConfigFailure("needle code is required when --needle is enabled")
                    prompt = inject_needle(prompt, needle_code, args.needle_depth)
                if tokenizer is not None:
                    prompt_tokenizer_count = len(_encode(tokenizer, prompt))
            else:
                if tokenizer is None:
                    raise ConfigFailure("generated prompts require --tokenizer")
                assert length is not None
                prompt, prompt_tokenizer_count = build_length_prompt(
                    tokenizer,
                    length,
                    needle_code=needle_code if args.needle else None,
                    needle_depth=args.needle_depth,
                    nonce=nonce,
                )
            target_tokens = length if length is not None else prompt_tokenizer_count
            payload = _request_payload(
                model=args.model,
                endpoint=args.endpoint,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                include_stream_usage=args.stream_usage,
                extra_body=extra_body,
            )
            metric_before: float | None = None
            metric_before_error: str | None = None
            if metrics_url is not None:
                metric_before, metric_before_error = fetch_prefill_metric(metrics_url)
            try:
                response = stream_request(
                    api_base,
                    args.endpoint,
                    payload,
                    api_key=args.api_key,
                    timeout=args.timeout,
                )
            except RequestFailure as exc:
                runs.append(
                    {
                        "target_tokens": target_tokens,
                        "repeat": repeat,
                        "prompt_tokens": None,
                        "prompt_tokens_tokenizer": prompt_tokenizer_count,
                        "ttft_s": None,
                        "total_s": None,
                        "prefill_tok_s": None,
                        "completion_tokens": None,
                        "decode_tok_s": None,
                        "needle_expected": needle_code if args.needle else None,
                        "needle_passed": None,
                        "prefill_computed_before": metric_before,
                        "prefill_computed_delta": None,
                        "metric_prefill_tok_s": None,
                        "prefill_metric_error": metric_before_error,
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                        if prompt
                        else None,
                        "ok": False,
                        "failures": ["request failed"],
                        "error": str(exc),
                    }
                )
                report = {
                    "url": args.url,
                    "model": args.model,
                    "endpoint": args.endpoint,
                    "metrics_url": metrics_url,
                    "runs": runs,
                    "summary": _summarize(runs),
                }
                return report, 3
            metric_after: float | None = None
            metric_after_error: str | None = None
            if metrics_url is not None:
                metric_after, metric_after_error = fetch_prefill_metric(metrics_url)
            usage = response["usage"]
            prompt_tokens = _usage_int(usage, "prompt_tokens")
            if prompt_tokens is None:
                prompt_tokens = prompt_tokenizer_count
            if prompt_tokens is None:
                prompt_tokens = args.prompt_tokens
            if prompt_tokens is None:
                raise ConfigFailure(
                    "cannot determine prompt_tokens: server returned no usage; "
                    "provide --tokenizer or --prompt-tokens"
                )
            completion_tokens = _usage_int(usage, "completion_tokens")
            ttft_s = float(response["ttft_s"])
            total_s = float(response["total_s"])
            prefill_tok_s = prompt_tokens / ttft_s
            decode_tok_s = None
            if completion_tokens is not None and completion_tokens >= 2 and total_s > ttft_s:
                decode_tok_s = (completion_tokens - 1) / (total_s - ttft_s)
            needle_passed: bool | None = None
            if args.needle and needle_code:
                needle_passed = needle_code in response["text"]
            failures: list[str] = []
            if args.needle and needle_passed is not True:
                failures.append(f"needle {needle_code!r} not found in response")
            if (
                args.min_prefill_tok_s is not None
                and prefill_tok_s < args.min_prefill_tok_s
            ):
                failures.append(
                    f"prefill {prefill_tok_s:.1f} tok/s below minimum "
                    f"{args.min_prefill_tok_s:.1f}"
                )
            metric_delta: float | None = None
            metric_prefill_tok_s: float | None = None
            metric_error = metric_before_error or metric_after_error
            if metric_before is not None and metric_after is not None:
                metric_delta = metric_after - metric_before
                metric_prefill_tok_s = metric_delta / ttft_s
            if args.check_prefill_metric:
                if metric_delta is None:
                    failures.append(
                        f"prefill metric unavailable: {metric_error or 'unknown error'}"
                    )
                elif metric_delta <= 0:
                    failures.append(
                        f"prefill metric did not advance: delta={metric_delta:g}"
                    )
                else:
                    deviation = abs(metric_delta - prompt_tokens) / prompt_tokens * 100.0
                    if deviation > args.metric_tolerance_pct:
                        failures.append(
                            f"prefill metric delta {metric_delta:g} deviates "
                            f"{deviation:.2f}% from prompt_tokens {prompt_tokens}"
                        )
            runs.append(
                {
                    "target_tokens": target_tokens,
                    "repeat": repeat,
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_tokenizer": prompt_tokenizer_count,
                    "ttft_s": ttft_s,
                    "total_s": total_s,
                    "prefill_tok_s": prefill_tok_s,
                    "completion_tokens": completion_tokens,
                    "decode_tok_s": decode_tok_s,
                    "needle_expected": needle_code if args.needle else None,
                    "needle_passed": needle_passed,
                    "prefill_computed_before": metric_before,
                    "prefill_computed_after": metric_after,
                    "prefill_computed_delta": metric_delta,
                    "metric_prefill_tok_s": metric_prefill_tok_s,
                    "prefill_metric_error": metric_error,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "ok": not failures,
                    "failures": failures,
                    "error": None,
                }
            )
    report = {
        "url": args.url,
        "model": args.model,
        "endpoint": args.endpoint,
        "metrics_url": metrics_url,
        "runs": runs,
        "summary": _summarize(runs),
    }
    return report, 0 if all(run["ok"] for run in runs) else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report, code = run(args)
        if code == 3:
            error = report["runs"][-1].get("error") if report["runs"] else "request failed"
            raise RequestFailure(error)
    except ConfigFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RequestFailure as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    if args.out:
        _write_reports(args.out, report)
    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_text_report(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
