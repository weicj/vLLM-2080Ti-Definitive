# SPDX-License-Identifier: Apache-2.0
# Run against one idle local vLLM engine with request metrics enabled.
import argparse
import json
import re
import secrets
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8000")
parser.add_argument("--model", required=True)
parser.add_argument("--context", type=int, choices=[16384, 262144], required=True)
args = parser.parse_args()


def post(path, **body):
    request = urllib.request.Request(
        args.url + path,
        json.dumps(dict(model=args.model, **body)).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def metrics():
    with urllib.request.urlopen(args.url + "/metrics", timeout=10) as response:
        text = response.read().decode()
    return {
        k: float(v)
        for k, v in re.findall(
            r'^vllm:(\w+)\{engine="0",model_name="'
            + re.escape(args.model)
            + r'"\} ([\d.e+-]+)',
            text,
            re.MULTILINE,
        )
    }


def run(n, g, token):
    before = metrics()
    usage = post(
        "/v1/completions",
        prompt=[token] * n,
        temperature=0,
        max_tokens=g,
        ignore_eos=True,
        add_special_tokens=False,
        cache_salt=secrets.token_hex(16),
    )["usage"]
    time.sleep(0.5)
    delta = {k: v - before.get(k, 0) for k, v in metrics().items()}
    if (
        usage["prompt_tokens"] != n
        or usage["completion_tokens"] != g
        or delta["request_prefill_time_seconds_count"] != 1
        or delta["request_decode_time_seconds_count"] != 1
        or delta["prompt_tokens_cached_total"] != 0
        or delta["request_prefill_kv_computed_tokens_sum"] != n
    ):
        raise RuntimeError("Unexpected counts or prefix reuse. Run on an idle server.")
    return n / delta["request_prefill_time_seconds_sum"], (g - 1) / delta[
        "request_decode_time_seconds_sum"
    ]


(token,) = post("/tokenize", prompt=" the", add_special_tokens=False)["tokens"]
for n, g, reps in [(4096, 128, 3), (32768, 512, 1)]:
    if n + g > args.context:
        continue
    for _ in range(reps):
        pre, dec = run(n, g, token)
        print(f"{n}/{g}  prefill {pre:.2f} tok/s  decode {dec:.2f} tok/s", flush=True)
