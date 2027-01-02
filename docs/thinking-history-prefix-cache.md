# Thinking history and prefix caching across tool calls

[简体中文](thinking-history-prefix-cache.zh-CN.md) · [Launcher thinking history settings](non-interactive-launch.md#thinking-history)

**Both Qwen4 and Muse reused cached prefixes with `--thinking-history off`.** Across these 12-turn tool tasks, reuse differed by less than 0.4 percentage points between `off` and `native` on each model. Keep the launcher default of `off` on these routes to avoid feeding old thoughts back into the model. If your task depends on earlier reasoning details, check its accuracy against `native`.

## Why prefixes still match

With `off`, the launcher removes `reasoning` and `reasoning_content` from earlier assistant messages before rendering the chat. It keeps visible text, tool calls, arguments, IDs and results. The current response can still use reasoning. If the client omits both fields, the filter leaves the input unchanged.

`native` passes the original messages to the model template. The experimental `adaptive` policy removes only thoughts that meet the short-loop repetition criteria.

Prefix caching reuses consecutive matching tokens from the start of the rendered input. With `off`, earlier thoughts are consistently absent, so prior tool records can form a stable prefix. With `last`, a new nonempty thought replaces the previously retained one. This can change the input early in the history and prevent reuse of tool results that follow it.

## Continuous tool calls

Each model ran three independent tasks per policy. The model read 11 simulated ledger pages in sequence and submitted three confirmed codes in page order. Each request included the previous response's actual reasoning, text, tool calls and corresponding results. **All 24 tasks passed** across 288 calls. Checks covered every page cursor and the final codes and their order.

| Model | Policy | Turns with hits | Reuse | Uncached/turn | TTFT (ms) | First delta (ms) | Task (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | `native` | 27/33 | 67.98% | 2,203 | 744 | 750 | 13.58 |
| Qwen4 | `off` | 27/33 | 68.29% | 2,139 | 726 | 814 | 12.65 |
| Qwen4 | `last` | 24/33 | 63.97% | 2,438 | 591 | 701 | 12.08 |
| Qwen4 | `adaptive` | 27/33 | 67.98% | 2,203 | 569 | 575 | 12.52 |
| Muse | `native` | 33/33 | 87.07% | 795 | 373 | 430 | 10.00 |
| Muse | `off` | 33/33 | 86.94% | 774 | 369 | 575 | 10.66 |
| Muse | `last` | 33/33 | 76.96% | 1,373 | 418 | 675 | 12.58 |
| Muse | `adaptive` | 33/33 | 87.07% | 795 | 380 | 426 | 10.35 |

- Cache and first-response metrics cover turns 2–12, or 33 requests per row. A hit means `cached_tokens > 0`. Reuse is `Σ cached_tokens / Σ prompt_tokens`. Uncached/turn is the mean of `prompt_tokens - cached_tokens`, in tokens.
- TTFT measures server time to first token. First delta measures client time from sending the request to receiving nonempty reasoning, text or tool data. Both are medians. Task time sums the 12 streaming request durations including turn 1, excluding metrics collection and simulated tool handling, then takes the median across three tasks.

**Check uncached tokens alongside reuse.** On Muse, `last` had a cache hit on every follow-up request but still averaged 1,373 uncached tokens per turn, compared with 774 for `off`. Both models had their lowest reuse with `last`.

**Output length and test batches also affect timing.** Moving from `native` to `off` reduced mean generation from 67 to 40 tokens per turn on Qwen4 and increased it from 74 to 80 on Muse. No thought triggered the `adaptive` repetition check. Its input and cached token counts matched `native` turn by turn, yet timings differed. These measurements do not establish a general speed ranking.

## Turn-by-turn example

Both models used `off` for the task with seed 451. Counts are in tokens. Each task used a unique `cache_salt` shared across its turns.

| Turn | Qwen4 input | Qwen4 cached | Muse input | Muse cached |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,226 | 0 | 1,484 | 0 |
| 2 | 2,139 | 0 | 2,226 | 1,472 |
| 3 | 3,060 | 0 | 2,965 | 2,176 |
| 4 | 3,979 | 2,304 | 3,703 | 2,944 |
| 5 | 4,890 | 2,304 | 4,442 | 3,648 |
| 6 | 5,817 | 4,608 | 5,184 | 4,416 |
| 7 | 6,743 | 4,608 | 5,928 | 5,120 |
| 8 | 7,664 | 4,608 | 6,666 | 5,888 |
| 9 | 8,584 | 6,912 | 7,402 | 6,656 |
| 10 | 9,498 | 6,912 | 8,137 | 7,360 |
| 11 | 10,414 | 9,216 | 8,875 | 8,128 |
| 12 | 11,332 | 9,216 | 9,613 | 8,832 |

Qwen4 used 2,304-token attention cache blocks in this configuration. Neither of the first two prompts filled a block. Turn 3 first crossed that boundary, so turn 4 was the first to reuse a full matching block. Muse recorded hits from turn 2. Block sizes and the first hit can vary by configuration.

## Fixed long-history control

To remove variation in model output, each configuration also ran one fixed 12-turn sequence. Each step appended a scripted tool call, its ledger page and a synthetic reasoning field of 384 pseudorandom English words. Each request generated one token that was discarded. This separate prefill comparison covers turns 2–12 and contributes no accuracy scores.

| Model | Policy | Reuse | Uncached/turn | TTFT (ms) |
| --- | --- | ---: | ---: | ---: |
| Qwen4 | `native` | 74.13% | 2,340 | 776 |
| Qwen4 | `off` | 68.39% | 2,130 | 552 |
| Qwen4 | `last` | 52.94% | 3,352 | 890 |
| Qwen4 | `adaptive` | 74.13% | 2,340 | 727 |
| Muse | `native` | 85.91% | 1,164 | 599 |
| Muse | `off` | 86.95% | 773 | 364 |
| Muse | `last` | 71.07% | 1,826 | 802 |
| Muse | `adaptive` | 85.91% | 1,164 | 603 |

On Qwen4, `off` shortened the final prompt from 15,556 to 11,332 tokens. Even with a lower reuse percentage, it averaged about 209 fewer uncached tokens per turn. Filtering changes the denominator of the reuse rate.

## Test conditions and limits

- The launcher and renderer came from [the tested revision of PR #461](https://github.com/weicj/vLLM-2080Ti-Definitive/commit/a2e917b6bd69053232ad14405a5d6e641bbc03b7) with an incremental image built on `vllm-2080ti:0.3.10-vllm0.34.0`. The actual test host used Tesla T10 16 GiB GPUs (SM75, PCIe). Qwen4 and Muse each had a dedicated T10 pair, TP2, FP8 KV and DFlash2 with seven draft tokens. `2x22G` and `2x16G` are release Profile capacity names, not the cards used in this measurement.
- [Qwen4-35B-A3B-NVFP4-RadixArk](../profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env) used W4A16, calibrated FP8 KV scales and `Qwen4-35B-A3B-DFlash2`. The batch token limit was 4,096.
- [Muse-Glimmer-1.5-30B-INT4](../profiles/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) used W4A8 and `Muse-Glimmer-1.5-30B-INT4-assistant`. The batch token limit was 1,024.
- Both routes used `--mode fast --set MAX_MODEL_LEN=32768 --set KV_CACHE_DTYPE=fp8 --allow-kv-oversubscription` with two sequences configured. Each instance ran one task at a time. Prefix caching was enabled and SWA next-turn retention was disabled. The first batch ran `native` and `off`, then the same GPUs ran `last` and `adaptive`.
- Each instance warmed up for three turns. Scored tasks used seeds 451, 822 and 904 with `temperature=0`, `reasoning_effort=high`, `max_tokens=1024` and automatic tool choice. Cached counts came from streaming `usage.prompt_tokens_details.cached_tokens` and were checked against server counters.
- This single-task test did not measure multi-user contention, maximum profile capacity or recurrence of [#451](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/451). Filtering prior thoughts cannot stop a loop already generating.
