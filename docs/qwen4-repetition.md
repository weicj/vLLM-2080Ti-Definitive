# Diagnosing Qwen4 reasoning repetition in tool calls

[简体中文](qwen4-repetition.zh-CN.md) · [Issue #451](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/451)

A long reasoning stream can still end in a useful tool call. Look for a repeated
suffix **and** a missing result. If the client disconnected, record the finish
reason as unknown. A high aggregate prefix hit rate alone cannot identify a
cache fault.

## Limit one request

With v0.3.10 (vLLM 0.34.0), try adding these fields to the JSON body of
`POST /v1/chat/completions` on a small subset of agent turns. Choose a token
cap that leaves enough space for the answer or tool arguments.

```json
{
  "max_tokens": 4096,
  "repetition_detection": {
    "min_pattern_size": 3,
    "max_pattern_size": 32,
    "min_count": 8
  }
}
```

With the OpenAI Python SDK, pass `max_tokens` normally and put
`repetition_detection` inside `extra_body`. Check that the adapter forwards
the field. This is a vLLM request option. No launcher or profile change is
needed.

The detector checks generated token IDs for eight consecutive copies of a
3–32 token pattern. It covers reasoning, text and tool arguments. It can miss
varying loops or stop legitimate repeated code and tables. It does not repair
the answer. Treat `finish_reason="repetition"` or
`stop_reason="repetition_detected"` as an incomplete turn. Also handle
`length` and missing stream termination. Never execute partial tool calls.
Check for prior side effects before retrying from the last good turn. Try
`reasoning_effort="low"` on a bounded retry and keep the failed reasoning out
of history.

## Run a synthetic comparison

Use a local endpoint with the Qwen4 reasoning and tool parsers, auto tool
choice and room for the prompt plus the output cap. Set `MODEL` to the
served name from `/v1/models`. The script needs Python 3 and no extra packages.

```bash
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 1024
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 1024 --history-repeats 80
```

The default URL is `http://127.0.0.1:8000/v1`. Override it with `--base-url`.
Two synthetic tasks each end with four grep results and require a single
`write` with the correct decision ID and owner. No tool runs. The second
command injects progressively more copies of the reported phrase into prior
reasoning. It is a stress test. Compare prompt token counts to check whether
the template retained that history.

Each command prints eight JSON lines. Both tasks run together, then replay
with the same seeds and cache salt. The detector arm gets a fresh salt and
repeats the sequence. Check `cached_tokens` for actual reuse. A missing count
means unknown. Seeds alone do not make concurrent decoding deterministic.

- Compare `expected_write`, `done`, finish/stop reasons and completion tokens.
  `grep_calls` distinguishes further searches from a missing tool call.
  `hmm` is case insensitive. `suffix50_count` counts non-overlapping matches
  of the final 50 reasoning characters, including the suffix itself.
- Change one variable at a time. Try `--effort low`, `--concurrency 1`, then
  restart with `--set DISABLE_PREFIX_CACHING=1` or a matching non-speculative
  route. Repeat across seeds. Preserve the same model, KV precision and inputs.
- For a positive control only, add `--force-token-id 85152 --max-tokens 128`
  instead of the original cap. First verify that this ID represents a single
  ordinary token (` Hmm` on the tested tokenizer) using `/tokenize`. This forces
  repetition. The probe expects 128 tokens without the detector and 24 with
  it (eight groups of three). It exits nonzero on a control mismatch or an
  incomplete stream. In ordinary runs inspect the results even on exit zero.

### Reproduce a reasoning-only turn with a short cap

With prefix caching enabled, the following test reproduced a reasoning-only
turn on both the first request and replay. The prompt contains repeated
phrases in previous assistant turns. No output tokens are forced.

```bash
python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 512 \
  --history-repeats 175 --seed 822 --effort high
```

| Teal task (seed 823) | Cached tokens, first / replay | Output tokens per turn | Hmm count | Finish reason | Tool calls |
| --- | --- | ---: | ---: | --- | ---: |
| Default | 0 / 4,608 | 512 | 256 | length | 0 |
| Detection enabled | 0 / 4,608 | 49 | 25 | repetition | 0 |

Repeat with `--history-repeats 0`. In this test the same Teal task then
returned four correct writes. The other task hit the length limit twice
without repeating. Length alone cannot identify a repetition loop.

On a test server launched with `--set DISABLE_PREFIX_CACHING=1`, compare
the same two seeds with and without the repeated phrases in prior reasoning.

```bash
for repeats in 175 0; do
  python3 tools/probe_qwen4_repetition.py --model "$MODEL" --max-tokens 512 \
    --history-repeats "$repeats" --seed 816 --effort low
done
```

With repeated history and unrestricted output tokens, the Teal task (seed
817) returned only reasoning on both attempts. Without detection it reached
512 tokens with 256 occurrences of `Hmm`. With detection it stopped after 49
tokens with 25 occurrences. Neither produced a write. Removing the injected
phrases yielded eight correct writes across both tasks and both settings.

This is a synthetic stress case. The short cap matters. In a separate run
with a 1,024-token cap, seed 817 produced 423 occurrences of `Hmm` and still
submitted a correct write after 896 tokens. An early stop can save work at
the cost of losing an answer. A low effort setting alone did not prevent
repetition.

The test used v0.3.10, two 16 GB Tesla T10 GPUs, TP2, Qwen4-35B-A3B NVFP4
(RadixArk), DFlash2 with seven draft tokens, calibrated FP8 KV, a 32,768-token
context and two concurrent requests. This does not establish the cause of
the private 2080 Ti session.

## Reporting

Share only reviewed counts, sampling fields actually sent, client timeout,
versions, hardware, model revisions, cache settings and draft acceptance if
available. Omit private prompts, outputs, tool arguments, credentials and raw
request logs.
