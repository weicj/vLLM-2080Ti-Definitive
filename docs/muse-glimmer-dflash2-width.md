# Muse-Glimmer DFlash2 speculative width: n=7 vs n=15

[简体中文](muse-glimmer-dflash2-width.zh-CN.md) · [Muse-Glimmer benchmark reference](muse-glimmer-benchmarks.md) · [Speculative decoding settings](speculative-decoding.md)

This supplementary note records an exploratory check of DFlash2 candidate widths above the shipped `n=7` (`b=8`) setting on the 2 × T10 Muse-Glimmer INT4 route. The `Muse-Glimmer-1.5-30B-INT4-assistant` draft declares `block_size: 16`, and the runtime sizes the draft block as `1 + num_speculative_tokens`; `SPECULATIVE_TOKENS=15` started, captured decode CUDA graphs and served requests without a width-7 cap. No profile or runtime default changes are proposed: shipped profiles keep DFlash2/7.

## Conditions

Unless noted, measurements used Superserver Tesla T10 pairs, the official `Muse-Glimmer-1.5-30B-INT4` checkpoint and `Muse-Glimmer-1.5-30B-INT4-assistant` draft, the historical 2 × 262K route `muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env` (2 × T10, TP2, FP8 target KV, FP16 draft KV, `MAX_MODEL_LEN=262144`, `MAX_NUM_SEQS=2`, decode CUDA Graphs), Launcher fast mode, `DISABLE_PREFIX_CACHING=1`, and `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. That profile file was later renamed to `dflash2-fp8kv-2x400K-text-image.env`; the launcher's legacy profile mapping resolves the old name to the new profile, so the command below explicitly passes `--set MAX_MODEL_LEN=262144` to reproduce these 262K measurements. The route uses fractional-Q4 `libw4a8.so` W4A8 language projections with dynamic per-token INT8 activations; the launcher summary's printed `W/A type` label is a directory-name heuristic and does not select the runtime path.

Each width ran in a separate TP2 server process with `--set SPECULATIVE_TOKENS=7` or `15`. Model startup (about four minutes per TP2 instance in fast mode) is excluded from end-to-end (E2E) times. The results are single sessions at `temperature=1.0`, so output lengths differ between widths; compare effective throughput and latency rather than identical token counts.

## Sampling and measurement protocol

- Sampling follows the Muse-Glimmer model card: `temperature=1.0`, `top_p=0.95`, `top_k=64`, and `reasoning_effort=xhigh` (the model default; the card recommends high or xhigh for complex problem solving and coding). Requests also set `seed=29` for reproducibility.
- **Launcher real tasks** use the four tasks from `tools/launcher_console_data.py` (`real_code`, `real_sci`, `real_scifi`, `real_wuxia`), including its prompt trimming to a 1,900-token target. Each task is one streaming `/v1/chat/completions` request with `max_tokens=16384`. Completion tokens include reasoning and final-answer tokens; wall time is the main streaming request duration; effective tok/s is completion tokens divided by that wall time. Prefill uses the launcher's uncached replay probe, and reasoning/body decode split follows `include_reasoning`.
- **GSM8K** uses the pinned manager dataset `gsm8k-test.jsonl` (1,319 rows, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`). The first 101 rows are measured as an approximately 100-question sample, not the full test set. Each question appends `\nSolve the problem. Write your final number on the last line after ####.` and runs as a chat completion with `max_tokens=2048` and concurrency 2. Strict accuracy requires the final `#### <number>` at the end of the answer content; loose accuracy accepts `#### <number>` anywhere in the content. Generation wall time covers the request pool from first dispatch to the last response and excludes startup and regex scoring.
- **HumanEval** uses the pinned manager dataset `HumanEval.jsonl.gz` (164 rows, SHA-256 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`). All 164 rows are measured. Each row asks for a complete Python function in one code block tagged `python`; code is extracted from the final content and executed with the problem tests in an isolated host `python3 -I -B` subprocess with a 4-second timeout. Requests use chat completions with `max_tokens=2048` and concurrency 2. The 164 rows are split into two 82-row shards running in parallel on two 2 × T10 pairs; generation wall time is reported both per shard and as the parallel window. Test scoring added about 3.1 s of CPU time in total.

## Launcher real tasks

| Task | n=7 completion tokens (reasoning) | n=7 wall (s) | n=7 effective tok/s | n=15 completion tokens (reasoning) | n=15 wall (s) | n=15 effective tok/s | Mean acceptance length, n=7 → n=15 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `real_code` | 6,632 (5,388) | 63.50 | 104.4 | 5,309 (4,703) | 74.00 | 71.7 | 4.31 → 3.40 |
| `real_sci` | 5,343 (4,903) | 47.35 | 112.8 | 9,626 (9,143) | 108.68 | 88.6 | 4.63 → 4.18 |
| `real_scifi` | 4,333 (3,993) | 65.94 | 65.7 | 2,759 (2,342) | 40.81 | 67.6 | 2.71 → 3.21 |
| `real_wuxia` | 4,005 (3,595) | 57.99 | 69.1 | 4,730 (4,400) | 55.12 | 85.8 | 2.84 → 4.06 |
| **Suite** | **20,313** | **240.38** | **84.5** | **22,424** | **283.99** | **79.0** | — |

Supporting metrics:

- Draft acceptance rate was 47.3–51.9% for `real_code`/`real_sci` and 24.4–26.3% for `real_scifi`/`real_wuxia` at n=7, versus 16.0–21.2% and 14.7–20.4% at n=15.
- Engine step time was 40.5–40.8 ms at n=7 and 46.6–47.0 ms at n=15. Prefill was 2,675–2,754 tok/s at n=7 and 2,644–2,678 tok/s at n=15.
- Final-answer body decode was faster at n=15 (277–343 tok/s versus 186–192 tok/s at n=7), while reasoning decode was 60–86 tok/s at n=15 versus 63–110 tok/s at n=7. Reasoning tokens were 88% of n=7 completion tokens and 92% of n=15 completion tokens.
- The full suite wall time was 18.1% longer at n=15, with 6.6% lower effective completion throughput. Individual task walls vary with sampled output length (for example, `real_scifi` and `real_wuxia` generated fewer tokens at n=15), so the suite result is the meaningful comparison. All four tasks finished with `stop` and none reached the 16,384-token cap.

## GSM8K and HumanEval end-to-end

GSM8K, first 101 rows:

| Metric | n=7 | n=15 |
| --- | ---: | ---: |
| Completed (stop / length) | 98 / 3 | 99 / 2 |
| Strict accuracy | 95/101 (94.06%) | 96/101 (95.05%) |
| Loose accuracy | 96/101 (95.05%) | 97/101 (96.04%) |
| **E2E generation wall** | **469.5 s (7m50s)** | **566.6 s (9m27s)** |
| Mean request latency (median; max) | 9.09 s (6.90 s; 30.73 s) | 11.02 s (8.69 s; 41.36 s) |
| Completion tokens (total; mean) | 74,057; 733.2 | 73,394; 726.7 |
| Aggregate completion throughput | 157.7 tok/s | 129.5 tok/s |

HumanEval, all 164 rows:

| Metric | n=7 | n=15 |
| --- | ---: | ---: |
| Completed (stop / length) | 128 / 36 | 127 / 37 |
| Overall pass@1 | 128/164 (78.05%) | 127/164 (77.44%) |
| Pass among completed (stop) | 128/128 (100%) | 127/127 (100%) |
| **E2E generation wall, two 82-row shards in parallel** | **704.2 s (11m44s)** | **825.4 s (13m45s)** |
| Shard walls (82 + 82 rows) | 578.4 + 693.2 s | 715.7 + 794.4 s |
| Summed shard wall | 1,271.6 s | 1,510.1 s |
| Mean request latency (median; max) | 15.28 s (12.20 s; 35.54 s) | 18.24 s (14.00 s; 47.54 s) |
| Completion tokens (total; mean) | 210,851; 1,285.7 | 211,909; 1,292.1 |
| Per-shard aggregate completion throughput | 164.1 / 167.3 tok/s | 135.4 / 144.7 tok/s |

Accuracy differs by one item in each test, within sampling noise at `temperature=1.0`. n=7 was faster in E2E time by 20.7% on GSM8K and 17.2% on HumanEval (15.8% lower summed shard compute time). Both widths hit the `max_tokens=2048` cap on about 22% of HumanEval rows; every row that stopped normally passed its tests. Those truncated rows are budget-limited failures in this protocol, so the absolute pass@1 above is specific to the 2,048-token cap; a larger cap would increase both completion/pass rates and E2E time.

## Synthetic 100% acceptance

To isolate the width effect when every draft token is accepted, prompts repeated the tokenized sequence ` 1 2 3 4` to 4,096 prompt tokens and requested 128 or 512 completion tokens through `/v1/completions` with greedy decoding (`temperature=0`), `ignore_eos`, `return_token_ids`, and `stream_options.include_usage`. Each length ran one 4K/128 warm-up followed by three measured requests; values are medians. All prompt/completion usage counts matched and every emitted token ID matched the expected repeated sequence (3/3 runs at each length for both widths). The n=15 and n=7 servers ran concurrently on separate T10 pairs (6–7 and 8–9).

| Metric | n=7 | n=15 | n=15 vs n=7 |
| --- | ---: | ---: | ---: |
| Draft acceptance rate | 100% | 100% | — |
| Mean acceptance length | 8.0 (max 8) | 16.0 (max 16) | 2× |
| 4K/128 prefill (tok/s) | 2,882.7 | 2,844.1 | -1.3% |
| 4K/128 decode (tok/s) | 197.38 | 329.84 | 1.67× |
| 4K/128 engine step (ms) | 40.21 | 48.13 | +19.7% |
| 4K/512 prefill (tok/s) | 2,861.3 | 2,829.9 | -1.1% |
| 4K/512 decode (tok/s) | 198.18 | 335.44 | 1.69× |
| 4K/512 engine step (ms) | 40.29 | 47.61 | +18.2% |
| 4K/512 request wall, including prefill (s) | 4.02 | 2.98 | 1.35× faster |
| Step-derived decode ceiling (tok/s) | 198.9 | 336.1 | 1.69× |
| Exact token/usage match | 3/3 | 3/3 | — |

## Interpretation

At 100% draft acceptance, n=15 commits twice as many tokens per target step and delivers a real **1.67–1.69× decode speedup** over n=7. The gain is not 2× because the larger verification block raises engine step time by 18–20% (roughly 48 ms versus 40 ms); the theoretical ceiling computed from those step times matches the measured throughput.

In the four launcher real tasks, acceptance rate fell to 15–21% at n=15 versus 24–52% at n=7, mean acceptance length was similar or lower (3.2–4.2 versus 2.7–4.6), and step time was higher. Final-answer content still decoded faster at n=15 on these runs, but reasoning tokens dominated 88–92% of output, so the suite E2E was 18.1% longer and effective throughput was 6.6% lower. On GSM8K and HumanEval at the model card's sampling settings with `reasoning_effort=xhigh`, accuracy was within one item and n=7 was 17–21% faster end to end.

**Conclusion:** n=15 is supported on this DFlash2 path and has a clear speed advantage on high-acceptance, highly predictable output, but it does not improve real-task E2E or quality on Muse-Glimmer INT4 under the official sampling settings. Shipped profiles keep DFlash2/7; wider DFlash2 settings are an opt-in experiment for structured, low-entropy workloads.

## Scope and limitations

- One session per width was used for the launcher tasks and one sample per item for GSM8K/HumanEval; results are not multi-seed medians. Fixed `seed=29` does not produce identical token streams across widths.
- GSM8K measured 101 of 1,319 rows; HumanEval measured all 164 rows.
- HumanEval absolute pass rates are specific to the 2,048-token completion cap and the chat-completion code-extraction prompt. Code tests ran in isolated `python3 -I -B` host subprocesses with a 4-second timeout, not the manager's Docker harness.
- Model startup is excluded from E2E times. No profile files or runtime defaults are changed by this note.

## Launching n=15

```bash
./launcher.sh \
  --profile muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --gpu-devices 6,7 --tp-size 2 --pp-size 1 --mode fast --port 18820 \
  --set SPECULATIVE_TOKENS=15 --set MAX_MODEL_LEN=262144 \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

Use `--set SPECULATIVE_TOKENS=7` (the profile default) for the n=7 baseline.
