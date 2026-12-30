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

A Muse-Glimmer 2 × T10 INT4 check of `n=15` against the shipped `n=7` is recorded in [Muse-Glimmer DFlash2 speculative width](muse-glimmer-dflash2-width.md). Both widths started and completed requests; at 100% draft acceptance `n=15` reached 1.67–1.69× decode, but on launcher real tasks and GSM8K/HumanEval at the model card's recommended sampling settings acceptance fell and E2E was slower than `n=7`, so `n=7` remains the shipped setting.

## MTP depth

MTP is more sensitive to workload than DFlash2: each additional draft token adds a sequential draft-and-verify step, and useful acceptance usually plateaus at `k=3–4`.

| Test | MTP depth | Decode (tok/s) | Observation |
| --- | --- | ---: | --- |
| Qwen3.6-27B GPTQ-INT4, historical SM75 sweep | off / 1 / 2 / 3 / 4 / 5 | 43.59 / 42.94 / 49.11 / 60.62 / 60.77 / 59.55 | Plateau at 3–4; k=5 regresses slightly; k=3 was better for Chinese prose |
| Qwen4-35B-A3B FP8, 4 × T10, real tasks | k=1 / k=3 | Python 82.7 → 123.3; Chinese prose 66.9 → 77.9 | Native profile setting is MTP k=3 |
| Qwen3.8-27B FP8, 1 × 170HX | MTP k=5 / k=7 | Python 146.7 / 163.5 | Below DFlash2 n=7 (230.4); profiles ship MTP3/MTP4 |

The Qwen4 native MTP weights were updated during the evaluation; with the current weights, the native k=3 block reaches full acceptance on the synthetic continuation test and delivers the production profile speeds. The repository does not promote wide MTP settings such as MTP/16: the verification work grows faster than the useful token gain.

### 0.1.x LongGen3 task-sensitivity sweep

The 0.1.x line ran a fuller MTP depth sweep on dual RTX 2080 Ti TP=2. This
LongGen3 4096/1024 test used three Chinese long-generation prompts of about
4,096 prompt tokens and up to 1,024 generated tokens each; cold start, model
load, graph capture and first-request JIT are excluded. `Prefill TTFT` is
prompt tokens divided by TTFT; `Decode` is completion tokens divided by decode
time after TTFT. The task columns are per-case decode tok/s: `Code` (simple
Python generation), `Science` (scientific-computing analysis) and `Prose`
(Chinese romance/natural prose). Weighted acceptance is the log-window
`SpecDecoding` metric mapped back to the sequential requests, not a separate
benchmark-runner field.

#### Qwen3.6-27B GPTQ-INT4

| MTP | Prefill TTFT tok/s | Decode tok/s | vs noMTP | Code | Science | Prose | Weighted accept |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| noMTP | 1788.36 | 43.59 | 1.00x | 43.27 | 44.11 | 43.27 | — |
| MTP1 | 1740.58 | 42.94 | 0.99x | 44.05 | 46.35 | 38.98 | 87.0% |
| MTP2 | 1735.05 | 49.11 | 1.13x | 48.01 | 55.19 | 45.04 | 77.2% |
| MTP3 | 1729.25 | 60.62 | 1.39x | 59.95 | 63.87 | 58.14 | 67.9% |
| MTP4 | 1738.42 | 60.77 | 1.39x | 63.10 | 64.57 | 55.31 | 57.7% |
| MTP5 | 1732.00 | 59.55 | 1.37x | 61.16 | 66.67 | 52.41 | 51.3% |

MTP3 and MTP4 are effectively tied on aggregate decode (60.62 vs 60.77 tok/s),
but MTP3 is stronger on Chinese prose (58.14 vs 55.31 tok/s). That is why MTP3
remains the conservative mixed-workload default, while MTP4 is a code/science
speed option.

Weighted acceptance fell from 87.0% at MTP1 to 51.3% at MTP5. Higher K adds
draft and verification work even as acceptance falls, so high-K MTP is a tuned
profile choice for structured workloads, not a universal default.

## Choosing a setting

- **General/code workload:** DFlash2 `n=7` where a DFlash2 draft is available; otherwise MTP/3.
- **Chinese prose or latency-sensitive mixed traffic:** benchmark MTP/3 against DFlash2 `n=7`. MTP can win on prose because DFlash2's per-round verification cost is higher, while synthetic and Python workloads favor DFlash2 `n=7`.
- **Quality validation:** compare against the autoregressive route and verify on representative prompts. Speculative decoding changes speed, not model quality, but draft acceptance is task-dependent.

See the [Launcher benchmark workspace](launcher-console.md#benchmark) for real-task measurement (code, scientific computing, English sci-fi, and Chinese prose) alongside the synthetic high-acceptance numbers used for comparable profile throughput claims.
