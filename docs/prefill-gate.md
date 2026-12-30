# Prefill throughput gate

`tools/prefill_gate.py` is an independent, dependency-light check for long-prompt
prefill behavior on OpenAI-compatible endpoints. It complements
`tools/paired_quality_gate.py` by focusing on effective prefill throughput,
prompt-compute accounting, and long-context retrieval instead of paired decode
tasks.

## What it measures

For each run the tool:

1. Builds a fresh prompt of a requested token length (using a local tokenizer),
   optionally inserting a random needle at a configurable depth.
2. Streams one request and records time-to-first-token (TTFT), total latency,
   server-reported usage, and generated text.
3. Computes effective prefill throughput as `prompt_tokens / TTFT`. This is a
   client-observed rate; an engine's internal prefill timer may exclude HTTP,
   queueing, and first-token overhead and report a higher number.
4. Optionally reads `vllm:prefill_computed_tokens_total` before and after the
   request and checks that its delta matches the prompt token count.
5. Optionally verifies that the generated response contains the needle code.

By default each run uses a unique request nonce so prefix caching cannot turn a
long prompt into a cache hit. Use `--no-unique` only when explicitly measuring
cache behavior.

## Usage

```bash
python3 tools/prefill_gate.py \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-NVFP4 \
  --tokenizer /path/to/Qwen4-35B-A3B-NVFP4 \
  --lengths 4096,32768,131072 \
  --max-tokens 16 \
  --check-prefill-metric \
  --min-prefill-tok-s 1000 \
  --out /tmp/qwen4-prefill
```

The tool writes `<out>.json` and `<out>.csv` and prints a short per-run table.
`--format json` prints the complete report to stdout. Use `--no-needle` for a
throughput-only run, or `--no-stream-usage` for servers that do not accept
`stream_options`; in that case pass `--tokenizer` or `--prompt-tokens` so prompt
lengths remain known.

For an explicit prompt:

```bash
python3 tools/prefill_gate.py \
  --url http://127.0.0.1:8000/v1 \
  --model my-model \
  --prompt "Read the document and answer the final question." \
  --prompt-tokens 4096
```

Use `--no-needle` when the prompt has no needle question. With `--needle`
enabled, the gate expects the exact random code (or `--needle-code`) in the
streamed response, including reasoning streams when a server emits them.

## Metric cross-check

When `--check-prefill-metric` is set, `vllm:prefill_computed_tokens_total` must
be present, must advance during the request, and its delta must be within
`--metric-tolerance-pct` (default `5%`) of the request's prompt tokens. Run this
check on a quiet endpoint; concurrent requests change the metric delta between
the before/after samples. For non-vLLM servers or endpoints with metrics
disabled, use `--metrics-url off` (the check is skipped unless explicitly
required).

## Exit codes

- `0`: all runs passed.
- `1`: a gate failed (needle miss, prefill rate below `--min-prefill-tok-s`, or
  prefill metric mismatch).
- `2`: invalid arguments or configuration (for example `--lengths` without
  `--tokenizer`).
- `3`: request or transport failure.
