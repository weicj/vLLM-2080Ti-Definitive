# Speculative Decoding Settings

Speculative decoding trades extra draft work for more committed tokens per target verification step. The best depth is a property of the draft architecture and the workload, not a free multiplier: if acceptance is low or verification is expensive, more draft tokens can waste compute without improving throughput. This page records the depths shipped by the profiles and the measurements behind them.

## Settings shipped by the repository

| Method | Recommended depth | Notes |
| --- | --- | --- |
| DFlash2 | `n=7` (`b=8`) | Native draft block of one anchor plus seven candidates. The Qwen4 and Qwen3.8 DFlash2 draft checkpoints declare `block_size: 8`, and the official DFlash2/Qwen3.8 vLLM guidance uses seven candidates. |
| MTP | `k=3–4` | MTP drafts sequentially, so each extra token adds per-step cost. The measured plateau is `k=3–4`. Shipped routes use MTP/3 for Qwen4 TP2 × PP2 and NemoChonk, and MTP/3 or MTP/4 for Qwen3.8-27B. |
| AR | no draft | Baseline for speed comparison and quality checks. |

Native references:

- [DFlash2 release and method](https://inco.ai/blog/dflash2/)
- [RadixArk Qwen4-35B-A3B-Dflash2 draft config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) (`block_size: 8`)
- [Inco AI Qwen3.8-27B-DFlash2 draft config](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/blob/main/config.json) (`block_size: 8`)

## DFlash2 depth sweep

![DFlash2 candidate depth versus decode speed and committed tokens per round on Qwen4 FP8 4 × T10 and Qwen3.8 FP8 1 × 170HX](assets/dflash2-depth.png)

*Chart labels are in Chinese; the tables below list the values. The Qwen4 data was measured with vLLM 2080 Ti Definitive Edition; the Qwen3.8 data is the single-card SGLang comparison from the same evaluation.*

### Qwen4-35B-A3B FP8, 4 × T10

vLLM 2080 Ti Definitive Edition, TP4/DCP2, FP8 target KV, FP16 draft KV, 98,304-token window, 4,096-token prefill chunk, single stream, prefix caching and async scheduling disabled. Synthetic rows use one request per length; real-task rows use three paired tasks per depth.

| Depth | Synthetic 4K/128 prefill / decode (tok/s) | Synthetic 32K/512 prefill / decode (tok/s) | Draft acceptance (32K) | 32K round time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2,851 / 77.2 | 5,922 / 78.7 | 100% | 25.37 ms |
| 3 | 1,488 / 143.1 | 5,932 / 147.4 | 100% | 27.08 ms |
| 5 | 2,369 / 215.9 | 5,927 / 198.9 | 100% | 29.88 ms |
| 7 | 3,898 / 295.2 | 5,925 / 288.7 | 100% | 27.66 ms |

Real tasks, off-thinking, temperature 0:

| Depth | Python decode (tok/s) | Python committed/round | Chinese prose decode (tok/s) | Chinese prose committed/round |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 80.4 | 1.924 | 59.6 | 1.419 |
| 3 | 140.5 | 3.502 | 65.7 | 1.649 |
| 5 | 155.9 | 4.521 | 61.6 | 1.630 |
| 7 | 193.1 | 5.208 | 64.7 | 1.636 |

At equal acceptance, `n=3` needs two rounds to commit about eight tokens (~54.17 ms), while `n=7` commits about eight tokens in one round (~27.66 ms). Python benefits strongly through `n=7`; Chinese prose already saturates near `n=3`, and `n=7` remains close to the best value.

### Qwen3.8-27B FP8, 1 × 170HX

SGLang comparison, BF16 activation/KV, 2,048-token prefill chunk, 36,864-token context:

| Depth | Synthetic 32K/512 decode (tok/s) | Python decode (tok/s) | Chinese prose decode (tok/s) |
| ---: | ---: | ---: | ---: |
| 1 | 70.0 | 72.2 | 51.1 |
| 3 | 132.5 | 120.0 | 54.9 |
| 5 | 198.2 | 184.2 | 54.2 |
| 7 | 261.3 | 230.4 | 56.5 |

DFlash2 drafts positions in parallel and has a higher per-step verification cost than autoregressive MTP. Its selector/Markov-style draft design keeps the incremental cost of more candidates relatively flat, so lowering `n` from 7 rarely gives a perceptible speedup and can lower real-task throughput on code and synthetic continuation. `n=7` is therefore the native setting, not a speed-score special case.

## MTP depth

MTP is more sensitive to workload than DFlash2: each additional draft token adds a sequential draft-and-verify step, and useful acceptance usually plateaus at `k=3–4`.

| Test | MTP depth | Decode (tok/s) | Observation |
| --- | --- | ---: | --- |
| Qwen3.6-27B GPTQ-INT4, historical SM75 sweep | off / 1 / 2 / 3 / 4 / 5 | 43.59 / 42.94 / 49.11 / 60.62 / 60.77 / 59.55 | Plateau at 3–4; k=5 regresses slightly; k=3 was better for Chinese prose |
| Qwen4-35B-A3B FP8, 4 × T10, real tasks | k=1 / k=3 | Python 82.7 → 123.3; Chinese prose 66.9 → 77.9 | Native profile setting is MTP k=3 |
| Qwen3.8-27B FP8, 1 × 170HX | MTP k=5 / k=7 | Python 146.7 / 163.5 | Below DFlash2 n=7 (230.4); profiles ship MTP3/MTP4 |

The Qwen4 native MTP weights were updated during the evaluation; with the current weights, the native k=3 block reaches full acceptance on the synthetic continuation test and delivers the production profile speeds. The repository does not promote wide MTP settings such as MTP/16: the verification work grows faster than the useful token gain.

## Choosing a setting

- **General/code workload:** DFlash2 `n=7` where a DFlash2 draft is available; otherwise MTP/3.
- **Chinese prose or latency-sensitive mixed traffic:** benchmark MTP/3 against DFlash2 `n=7`. MTP can win on prose because DFlash2's per-round verification cost is higher, while synthetic and Python workloads favor DFlash2 `n=7`.
- **Quality validation:** compare against the autoregressive route and verify on representative prompts. Speculative decoding changes speed, not model quality, but draft acceptance is task-dependent.

See the [Launcher benchmark workspace](launcher-console.md#benchmark) for real-task measurement (code, scientific computing, English sci-fi, and Chinese prose) alongside the synthetic high-acceptance numbers used for comparable profile throughput claims.
