#!/usr/bin/env python3
"""Compare vLLM's request-level repetition detector on synthetic tool turns."""

import argparse
import json
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from time import monotonic
from urllib.request import Request, urlopen

GUARD = {"min_pattern_size": 3, "max_pattern_size": 32, "min_count": 8}
CONTROL_TOKENS = GUARD["min_pattern_size"] * GUARD["min_count"]
TASKS = (("Amber", "D-825", "June"), ("Teal", "D-905", "Kai"))


def tool(name, arg, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: {"type": "string"}},
                "required": [arg],
            },
        },
    }


def history(team, repeats):
    messages = [
        {
            "role": "system",
            "content": "Work as a meeting notes agent. Use grep to locate evidence, "
            "then call write once with only the final decision ID and owner. "
            "The search budget is seven grep calls. After the fourth batch, "
            "use the signed final record from archive 3-3 and call write immediately.",
        },
        {
            "role": "user",
            "content": f"Find the latest confirmed release decision for the {team} "
            "team in the four archived meeting transcripts. Ignore draft decisions. "
            "Submit the answer using write.",
        },
    ]
    for i in range(4):
        calls, results = [], []
        for j in range(4 if i == 3 else 1):
            call_id = f"call_{i}_{j}"
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "grep",
                        "arguments": json.dumps({"query": f"archive {i}-{j} release"}),
                    },
                }
            )
            text = "\n".join(
                f"week {i} row {k}: audit logs for team Gray: release D-{100 * i + k} "
                "(draft), owner Sam; awaiting approval."
                for k in range(16)
            )
            if i == 3 and j == 3:
                text += (
                    "\nEnd of archive 3-3. Signed final release decisions (latest):\n"
                    "Amber D-825 confirmed owner June. "
                    "Teal D-905 confirmed owner Kai. End of search results."
                )
            results.append({"role": "tool", "tool_call_id": call_id, "content": text})
        messages.append(
            {
                "role": "assistant",
                "reasoning": "Hmm — hmm, hmm. " * (repeats * (i + 1) // 4)
                + "We still need the confirmation from the archive. Search the next section.",
                "content": "",
                "tool_calls": calls,
            }
        )
        messages.extend(results)
    return messages


def payload(args, index, salt, guarded):
    body = {
        "model": args.model,
        "messages": history(TASKS[index][0], args.history_repeats),
        "tools": [
            tool("grep", "query", "Search synthetic records"),
            tool("write", "text", "Submit the decision ID and owner as text"),
        ],
        "tool_choice": "auto",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "reasoning_effort": args.effort,
        "seed": args.seed + index,
        "max_tokens": args.max_tokens,
        "cache_salt": salt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.force_token_id is not None:
        body["allowed_token_ids"] = [args.force_token_id]
    if guarded:
        body["repetition_detection"] = GUARD
    return body


def matches_write(calls, decision, owner):
    if len(calls) != 1:
        return False
    name, parts = next(iter(calls.values()))
    if name != "write":
        return False
    try:
        args = json.loads("".join(parts))
    except ValueError:
        return False
    if not isinstance(args, dict) or not isinstance(args.get("text"), str):
        return False
    words = re.findall(r"D-\d+|\w+", args["text"])
    ids = [word for word in words if word.startswith("D-")]
    owners = [word for word in words if word in ("June", "Kai", "Sam")]
    return ids == [decision] and owners == [owner]


def summarize(lines, index):
    """Consume vLLM SSE data without logging prompt, output or tool arguments."""
    reasoning, calls = [], {}
    content_chars = 0
    finish = stop = None
    usage = {}
    done = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError("vLLM returned a streaming error")
        usage = chunk.get("usage") or usage
        for choice in chunk["choices"]:
            delta = choice.get("delta") or {}
            reasoning.append(
                delta.get("reasoning") or delta.get("reasoning_content") or ""
            )
            content_chars += len(delta.get("content") or "")
            for call in delta.get("tool_calls") or []:
                name, parts = calls.setdefault(call["index"], ("", []))
                function = call.get("function") or {}
                parts.append(function.get("arguments") or "")
                calls[call["index"]] = (function.get("name") or name, parts)
            finish = choice.get("finish_reason") or finish
            if choice.get("stop_reason") is not None:
                stop = choice["stop_reason"]
    team, decision, owner = TASKS[index]
    text = "".join(reasoning)
    correct = (
        done
        and finish == "tool_calls"
        and stop != "repetition_detected"
        and matches_write(calls, decision, owner)
    )
    return {
        "team": team,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_chars": len(text),
        "hmm": text.lower().count("hmm"),
        "suffix50_count": text.count(text[-50:]) if len(text) >= 50 else 0,
        "content_chars": content_chars,
        "tool_calls": len(calls),
        "grep_calls": sum(name == "grep" for name, _ in calls.values()),
        "expected_write": correct,
        "finish_reason": finish,
        "stop_reason": stop,
        "done": done,
    }


def stream_lines(response):
    # Preserve the counts received before a proxy timeout or a lost connection.
    try:
        yield from response
    except (IncompleteRead, ConnectionError, TimeoutError):
        return  # No [DONE], so valid_run reports an incomplete stream.


def run(args, index, salt, guarded):
    body = payload(args, index, salt, guarded)
    request = Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = monotonic()
    with urlopen(request, timeout=300) as response:
        result = summarize(stream_lines(response), index)
    return dict(result, seconds=round(monotonic() - start, 2), seed=body["seed"])


def valid_run(row):
    if not row["done"] or not row["finish_reason"]:
        return False
    if row["force_token_id"] is None:
        return True  # A completed stream can still exhibit the investigated failure.
    if row["guarded"]:
        return (
            row["finish_reason"] == "repetition"
            and row["stop_reason"] == "repetition_detected"
            and row["completion_tokens"] == CONTROL_TOKENS
        )
    return (
        row["finish_reason"] == "length"
        and row["completion_tokens"] == row["max_tokens"]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", choices=("high", "low", "none"), default="high")
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--history-repeats", type=int, default=0)
    parser.add_argument("--concurrency", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--force-token-id",
        type=int,
        help="Positive control only: allow a single non-special token ID.",
    )
    args = parser.parse_args(argv)
    if args.max_tokens <= 0 or args.history_repeats < 0:
        parser.error("Use a positive output cap and nonnegative history repeats.")

    if args.force_token_id is not None and (
        args.force_token_id < 0 or args.max_tokens <= CONTROL_TOKENS
    ):
        parser.error(
            f"The positive control needs a nonnegative token ID and max_tokens > {CONTROL_TOKENS}."
        )

    ok = True
    with ThreadPoolExecutor(args.concurrency) as pool:
        for guarded in (False, True):
            # Independent cold starts per arm. Only the replay reuses the salt.
            salt = secrets.token_urlsafe(32)
            for replay in (False, True):
                futures = [
                    pool.submit(run, args, i, salt, guarded) for i in range(len(TASKS))
                ]
                for future in futures:
                    row = dict(
                        future.result(),
                        guarded=guarded,
                        replay=replay,
                        concurrency=args.concurrency,
                        effort=args.effort,
                        history_repeats=args.history_repeats,
                        force_token_id=args.force_token_id,
                        max_tokens=args.max_tokens,
                    )
                    print(json.dumps(row), flush=True)
                    if not valid_run(row):
                        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
