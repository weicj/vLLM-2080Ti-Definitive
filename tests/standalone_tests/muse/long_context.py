# SPDX-License-Identifier: Apache-2.0
# Incremental Java review benchmark. Only timing and token counts go to stdout.
import argparse
import json
import re
import secrets
import time
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer


def post(endpoint, **body):
    req = urllib.request.Request(
        args.url + endpoint,
        json.dumps(dict(model=args.model, **body), separators=(",", ":")).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=900)


def metrics():
    with urllib.request.urlopen(args.url + "/metrics", timeout=15) as response:
        body = response.read().decode()
    pattern = (
        r'^vllm:(\w+)\{engine="0",model_name="'
        + re.escape(args.model)
        + r'"\} ([\d.e+-]+)'
    )
    return {k: float(v) for k, v in re.findall(pattern, body, re.MULTILINE)}


def template(marker):
    task = (
        f"Use these {args.project} source excerpts as context. Write a detailed engineering "
        "review in Chinese for a developer maintaining this Java renderer. Give 24 "
        "numbered sections, each at least 180 Chinese characters, with a concrete "
        "example and a regression test in every section. Cover frame synchronization, "
        "command buffers, swapchain recreation, descriptor lifetime, memory, resource "
        "ownership, pipeline caching and error handling. Distinguish facts from "
        "assumptions. Start with the most important issue. No outline or preamble. "
        "Write the full review.\n\n" + marker + "\n\nEnd of excerpts. Begin the review."
    )
    with post(
        "/tokenize",
        messages=[{"role": "user", "content": task}],
        chat_template_kwargs={"reasoning_effort": "low"},
    ) as response:
        return json.load(response)["tokens"]


def measure(ids, limit, salt):
    before = metrics()
    points = []
    count = 0
    usage = None
    start = time.monotonic()
    with post(
        "/v1/completions",
        prompt=ids,
        add_special_tokens=False,
        temperature=0,
        max_tokens=limit,
        cache_salt=salt,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    ) as stream:
        for line in stream:
            if not line.startswith(b"data: {"):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                tokens = choice.get("token_ids") or []
                if tokens:
                    count += len(tokens)
                    points.append((count, time.monotonic() - start))
    if not usage or count != usage["completion_tokens"] or count < 2:
        raise RuntimeError("Incomplete response or missing streamed token IDs")
    for _ in range(12):
        time.sleep(0.25)
        d = {k: v - before.get(k, 0) for k, v in metrics().items()}
        if d.get("request_decode_time_seconds_count"):
            break
    hits = usage["prompt_tokens_details"]["cached_tokens"]
    computed = d["request_prefill_kv_computed_tokens_sum"]
    if (
        d["request_prefill_time_seconds_count"] != 1
        or d["request_decode_time_seconds_count"] != 1
        or usage["prompt_tokens"] != len(ids)
        or computed + hits != len(ids)
        or hits != d["prompt_tokens_cached_total"]
        or d.get("num_preemptions_total", 0)
    ):
        raise RuntimeError(
            "Concurrent traffic, cache accounting mismatch or preemption"
        )
    segments = []
    previous = points[0]
    for cut in range(512, count + 1, 512):
        now = next(x for x in points if x[0] >= cut)
        segments.append(round((now[0] - previous[0]) / (now[1] - previous[1]), 2))
        previous = now
    return {
        "input_tokens": len(ids),
        "cached": hits,
        "computed": computed,
        "generated": count,
        "prefill_tps": round(computed / d["request_prefill_time_seconds_sum"], 2),
        "decode_tps": round((count - 1) / d["request_decode_time_seconds_sum"], 2),
        "ttft_seconds": round(points[0][1], 3),
        "decode_segments": segments,
    }


def main():
    tok = Tokenizer.from_file(str(args.tokenizer))
    code = tok.encode(
        args.source.read_text(encoding="utf-8"), add_special_tokens=False
    ).ids
    a, b = template("A"), template("B")
    i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    j = next(i for i, (x, y) in enumerate(zip(reversed(a), reversed(b))) if x != y)
    if not j or tok.decode(a[i:-j]) != "A" or tok.decode(b[i:-j]) != "B":
        raise ValueError(
            "Tokenizer and server template disagree on the insertion point"
        )
    lengths = ([step * 10240 for step in range(1, 26)] + [260096])[: args.rounds]
    if len(code) < lengths[-1] - i - j:
        raise ValueError("Source too short for the requested number of rounds")
    salt = secrets.token_hex(16)
    previous = 0
    for n in lengths:
        prompt = a[:i] + code[: n - i - j] + a[-j:]
        limit = 2048 if n in (10240, 133120, 260096) else 16
        row = measure(prompt, limit, salt)
        print(json.dumps(row), flush=True)
        if row["cached"] < previous - 512:
            raise RuntimeError("Unexpected loss of the shared prefix")
        previous = n
        if args.pause and n != lengths[-1]:
            time.sleep(args.pause)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test an idle 262144-token Muse service"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--project", default="Java renderer")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=range(1, 27), default=26)
    parser.add_argument("--pause", type=float, default=0.0)
    args = parser.parse_args()
    main()
