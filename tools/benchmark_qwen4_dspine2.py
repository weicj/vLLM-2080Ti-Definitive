#!/usr/bin/env python3
"""Measure paired Qwen4 synthetic, Python and Chinese prose decode workloads."""

import argparse
import hashlib
import json
from pathlib import Path

import requests
from transformers import AutoTokenizer

from profile_request import build_repeat_prompt, repeat_text_matches, stream_request


TASKS = {
    "python-lru": (
        "Implement a typed Python LRU cache with configurable TTL, O(1) get/put, "
        "and deterministic tests using an injected clock. Use only the standard library."
    ),
    "python-csv": (
        "Write a self-contained Python module to join two sorted streams of CSV records "
        "by key. Handle duplicate keys, validate sorting, and include unittest cases."
    ),
    "python-schedule": (
        "Implement a Python dependency scheduler. Return deterministic batches of tasks "
        "that can run in parallel, detect cycles, and provide runnable unittest examples."
    ),
    "prose-ferry": "写一篇约七百字的中文叙事散文。冬天一艘渡船停航，两个陌生人沿江走回镇上。用细节推动叙事，不要总结。",
    "prose-library": "写一篇约七百字的中文散文。主题是小城旧图书馆搬迁，第一人称，涉及手写借阅卡和雨天搬书，不要用小标题。",
    "prose-repair": "写一篇约七百字的中文叙事散文。一个维修工在凌晨修理停摆的车站钟，叙述自然，不要用抽象议论。",
}
COUNTERS = {
    "rounds": "vllm:spec_decode_num_drafts_total",
    "proposed": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
    "preemptions": "vllm:num_preemptions_total",
}


def counters(url):
    response = requests.get(f"{url.removesuffix('/v1')}/metrics", timeout=20)
    response.raise_for_status()
    values = dict.fromkeys(COUNTERS, 0)
    for row in response.text.splitlines():
        for key, metric in COUNTERS.items():
            if row.startswith(metric + "{"):
                values[key] += int(float(row.rsplit(maxsplit=1)[1]))
    return values


def bench(args, tokenizer):
    pattern = tokenizer.encode(" 1 2 3 4", add_special_tokens=False)
    workloads = (
        [("warmup", 4096, 128)]
        + [("4K/128", 4096, 128) for _ in range(3)]
        + [("32K/512", 32768, 512)]
    )
    if args.long:
        workloads.append(("100K/512", 102400, 512))
    workloads += [(task, None, 1024) for task in TASKS]
    if args.capacity:
        prefix = tokenizer.encode(f"Benchmark {len(workloads)}\n", add_special_tokens=False)
        if args.capacity < 512 + len(prefix) + len(pattern):
            raise SystemExit("--capacity must fit the prompt prefix, one repetition and 512 output tokens")
        workloads.append(("capacity", args.capacity - 512, 512))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8"):
        pass
    for index, (task, input_length, max_tokens) in enumerate(workloads):
        before = counters(args.url)
        expected = None
        if input_length is not None:
            prompt, expected = build_repeat_prompt(
                tokenizer, f"Benchmark {index}", pattern, input_length, max_tokens
            )
            result = stream_request(
                args.url,
                {
                    "model": args.name,
                    "prompt": prompt,
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "ignore_eos": True,
                    "add_special_tokens": False,
                    "return_token_ids": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                "completions",
                180,
            )
        else:
            result = stream_request(
                args.url,
                {
                    "model": args.name,
                    "messages": [{"role": "user", "content": TASKS[task]}],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "return_token_ids": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                "chat/completions",
                180,
            )
        if (
            not result["stream_done"]
            or result["http_status"] != 200
            or not result["ttft_s"]
        ):
            raise RuntimeError(f"{task}: {result}")
        if expected is not None and not repeat_text_matches(
            result, input_length, expected
        ):
            raise RuntimeError(f"{task}: synthetic continuation mismatch")
        after = counters(args.url)
        counts = {key: after[key] - before[key] for key in before}
        usage = result["usage"]
        if counts["preemptions"]:
            raise RuntimeError(f"{task}: {counts['preemptions']} preemptions")
        first = result["first_token_batch_size"] or 1
        decode = result["token_delivery_s"] or (result["elapsed_s"] - result["ttft_s"])
        output_ids = result["completion_token_ids"]
        if expected is None and not result["text"]:
            raise RuntimeError(f"{task}: empty completion")
        if decode <= 0 or usage["completion_tokens"] <= first:
            raise RuntimeError(f"{task}: insufficient tokens to measure decode")

        row = {
            "task": task,
            "prompt_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "ttft_s": result["ttft_s"],
            "total_s": result["elapsed_s"],
            "decode_s": decode,
            "prefill_tok_s": usage["prompt_tokens"] / result["ttft_s"],
            "decode_tok_s": (usage["completion_tokens"] - first) / decode,
            "total_tok_s": usage["completion_tokens"] / result["elapsed_s"],
            "mean_accept_length": (
                1 + counts["accepted"] / counts["rounds"] if counts["rounds"] else None
            ),
            "output_id_sha256": (
                hashlib.sha256(json.dumps(output_ids).encode()).hexdigest()
                if output_ids
                else None
            ),
            "output_ids_reported": len(output_ids),
            "text": result["text"] if expected is None else None,
            **counts,
        }
        with args.out.open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            json.dumps({key: value for key, value in row.items() if key != "text"}),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--long", action="store_true", help="Run the 100K/512 workload."
    )
    parser.add_argument(
        "--capacity", type=int, help="Exercise this many context tokens."
    )
    args = parser.parse_args()
    if args.capacity is not None and not 512 < args.capacity <= 131072:
        parser.error("--capacity must exceed 512 and be at most 131072 tokens")

    bench(args, AutoTokenizer.from_pretrained(args.model, trust_remote_code=True))


if __name__ == "__main__":
    main()
