# Qwen4 35B-A3B · 4xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

## NVFP4 · DCP2

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | text+image | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [NVFP4](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | text+image | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [NVFP4](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | text+image | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

Tests use v0.3.5-post4 and 4 × T10 16 GiB with PCIe P2P under one switch. The profiles use DFlash2 n=7, FP8 target KV, FP16 draft KV, RAM Engram, FULL decode CUDA Graph, and 4,096-token chunks. The NVFP4 dual-stream profile allows each request to use the full prefill batch budget. The NVFP4 four-stream profile uses static KV with 0.96 GPU utilization and a 1,024-token prefill cap per request under concurrency.

Text continuation tests use the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Each request uses the full prompt length. Single-stream results use engine timings. Concurrent prefill divides total input tokens by the time from first dispatch until every request receives its first token. Concurrent decode reports aggregate throughput over the shared decode window. Context capacity comes from the startup KV pool.

## FP8 · DCP2

These profiles use static FP8 KV and 0.96 GPU utilization. The dual- and triple-stream profiles allow each request to use the full prefill batch budget.

| Profile | Context | Chunk size | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/dflash2-fp8kv-1x850K-text-image.env) | 1 × 850,000 | 4,096 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [FP8](fp8/dflash2-fp8kv-2x360K-text-image.env) | 2 × 360,000 | 4,096 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [FP8](fp8/dflash2-fp8kv-3x200K-text-image.env) | 3 × 200,000 | 4,096 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

The 850K profile reached 5,787.38 / 338.05 tok/s with 102,400 input and 512 output tokens in one measured run after warmup. All three configurations passed image QA and synthetic continuation at their listed concurrency. The single-stream configuration also completed a full-window request with 849,872 input and 128 output tokens on v0.3.5.

## NVFP4 · TP2 × PP2

These profiles use TP2 × PP2 with a 20/20 decoder layer partition, NVFP4 weights and NVFP4 KV, 0.94 GPU utilization, 4,096-token chunks, and autoregressive decoding (`SPECULATIVE_METHOD=none`, no draft). Each pipeline stage holds five full-attention layers. The image processor is capped at 50,176 pixels, and the profiles enable text and image input. The dual- and four-stream profiles allow each request to use the full prefill batch budget. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4](nvfp4/tp2pp2/nomtp-nvfp4kv-2x1M-text-image.env) | 2 × 1,048,576 | 4,533,426 | 15305 / 14865 | 2.87% | 15901 / 15443 | 2.88% | 2366.56 / 121.04 | 2726.11 / 118.84 |
| [NVFP4](nvfp4/tp2pp2/nomtp-nvfp4kv-4x500K-text-image.env) | 4 × 500,000 | 4,459,016 | 15303 / 14901 | 2.63% | 15931 / 15507 | 2.66% | 3050.12 / 190.95 | 3163.95 / 189.59 |
| [NVFP4](nvfp4/tp2pp2/nomtp-nvfp4kv-4x1M-text-image.env) | 4 × 1,048,576 | 4,529,265 | 15305 / 14901 | 2.64% | 15931 / 15509 | 2.66% | 3051.58 / 195.91 | 3145.19 / 194.37 |

All three profiles passed startup smoke, image QA at their listed concurrency, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup NVFP4 KV pool holds 4,459,016–4,533,426 tokens, above 4M; the 2 × 1M, 4 × 500K, and 4 × 1M tiers use that capacity, and a 1 × 1M profile is not shipped because it would leave concurrency unused. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak gaps stay within 3% (startup 2.63%–2.87%, peak 2.66%–2.88%). These are autoregressive decode results without a draft model and are lower than the DFlash2 routes.

## FP8 · TP2 × PP2

These profiles use TP2 × PP2 with a 20/20 decoder layer partition, FP8 weights and static FP8 KV, 0.94 GPU utilization, 4,096-token chunks, and autoregressive decoding (`SPECULATIVE_METHOD=none`, no draft). Each pipeline stage holds five full-attention layers. The two- and four-stream profiles allow each request to use the full prefill batch budget. The image processor is capped at 50,176 pixels, and the profiles enable text and image input. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/nomtp-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,541,532 | 15315 / 14875 | 2.87% | 15909 / 15453 | 2.87% | 2973.78 / 65.03 | 4529.24 / 64.28 |
| [FP8](fp8/tp2pp2/nomtp-fp8kv-2x750K-text-image.env) | 2 × 750,000 | 1,529,085 | 15313 / 14891 | 2.75% | 15907 / 15467 | 2.77% | 2944.81 / 120.11 | 3369.36 / 118.79 |
| [FP8](fp8/tp2pp2/nomtp-fp8kv-4x320K-text-image.env) | 4 × 320,000 | 1,498,089 | 15313 / 14893 | 2.74% | 15941 / 15471 | 2.95% | 3684.16 / 186.93 | 3841.61 / 184.18 |

All three profiles passed startup smoke, image QA at their listed concurrency, warmup, and synthetic continuation at 4K/128 and 32K/512. Context capacity comes from the startup KV pool: 1,541,532 tokens on 1 × 1M, 1,529,085 tokens on 2 × 750K, and 1,498,089 tokens on 4 × 320K, enough for all three tiers. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak GPU memory across the four cards stay within 3% (2.74%–2.95%). These are autoregressive decode results without a draft model and are lower than the DFlash2 routes.

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md)
