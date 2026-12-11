# Qwen4 35B-A3B · 2x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

Both cards sit on one NVLink bridge (`0↔3` or `1↔2`), so these profiles run TP2
inside a single island and need **no P2P**. They are the profiles to use when a
four-card box has stock kernel modules, when only two cards are installed, or
when two independent engines are wanted on a four-card box.

The context labels below are derived from the measured KV budget of one 2080 Ti
pair (886,523 tokens at `MAX_MODEL_LEN=524288`, `GPU_UTIL=0.95`), not from the
T10 ladder. Earlier revisions of this page advertised `1x1M`, `2x524K` and
`4x262K`, which need 1,048,576 KV tokens — 18 % more than the pair can hold, so
they could not start.

| Profile | Context | KV | Speculative decoding | Concurrency | Messages |
|---|---:|---|---|---:|---|
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | 1 x 524K | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-2x262K-text-image.env](nvfp4/dflash2-fp8kv-2x262K-text-image.env) | 2 x 262K | FP8 | DFlash2/7 | 2 | text+image |
| [dflash2-fp8kv-3x175K-text-image.env](nvfp4/dflash2-fp8kv-3x175K-text-image.env) | 3 x 175K | FP8 | DFlash2/7 | 3 | text+image |
| [dflash2-fp8kv-4x131K-text-image.env](nvfp4/dflash2-fp8kv-4x131K-text-image.env) | 4 x 131K | FP8 | DFlash2/7 | 4 | text+image |

## Measured

2x RTX 2080 Ti 22 GB on one NVLink bridge, driver 615.78.08, unlocker active,
clocks 1500–2145 MHz, 0.95 utilisation, TP2 with `DECODE_CONTEXT_PARALLEL_SIZE=1`
(the default). Prompt lengths 4K / 10K / 32K, decode 128 / 400 / 512 tokens,
temperature 0, DFlash2 k=7. Prefill / decode tokens per second, aggregate above
concurrency 1.

| Profile | 4K/128 | 10K/400 | 32K/512 |
|---|---|---|---|
| 1x524K | 6,641 / 438 | 6,162 / 434 | 5,846 / 421 |
| 2x262K | 6,492 / 756 | 6,070 / 749 | 5,840 / 732 |
| 3x175K | 6,433 / 988 | 6,022 / 966 | 5,786 / 936 |
| 4x131K | 6,382 / 831 | 5,977 / 780 | 5,756 / 771 |

Aggregate decode saturates near 990 tok/s on two cards. `VLLM_QWEN4_SM75_TUNING`
is worth +11 % prefill / +6 % decode here (6,688 / 440 · 6,203 / 437 ·
5,854 / 426 versus 6,033 / 416 · 5,714 / 415 · 5,527 / 403) and requires the
sm75 multicast guard, because a box with no peer access at all also fails the
QSA direct-DCP workspace rendezvous.

Two of these engines, one per NVLink pair, reach ~1,990 tok/s aggregate decode
at concurrency 3 each on a four-card box, roughly twice a single TP4 engine.
See [4x2080Ti](../../4x2080Ti/qwen4-35b-a3b/README.md#throughput).
