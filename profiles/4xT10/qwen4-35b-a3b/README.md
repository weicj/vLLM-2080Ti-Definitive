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

These profiles use TP2 × PP2 with a 22/18 decoder layer partition, NVFP4 weights, NVFP4 KV, and MTP n=3 with the FP8 checkpoint as the MTP draft weight source (`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`; resolved as the FP8 sibling directory next to the NVFP4 target directory). The target NVFP4 checkpoint's own MTP weights are BF16 and much heavier, so the FP8 draft restores decode throughput while keeping the NVFP4 KV route. Each pipeline stage holds five full-attention layers. GPU utilization is 0.94, chunks are 4,096 tokens, and the image processor is capped at 50,176 pixels. Text and image input are enabled. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-2x1M-text-image.env) | 2 × 1,048,576 | 3,491,116 | 15305 / 15173 | 0.86% | 15901 / 15747 | 0.97% | 3094.17 / 189.25 | 2483.53 / 195.09 |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-4x500K-text-image.env) | 4 × 500,000 | 3,305,882 | 15305 / 15177 | 0.84% | 15933 / 15915 | 0.11% | 2616.97 / 378.71 | 2776.89 / 363.19 |

Both profiles passed startup smoke, image QA at their listed concurrency, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup NVFP4 KV pool holds 3.31M–3.49M tokens, above 2M but below 4M; the 2 × 1M and 4 × 500K tiers use that capacity, so a 1 × 1M profile is not shipped to avoid wasting concurrency and a 4 × 1M tier is not included because the pool does not cover it. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak gaps stay within 3% (startup 0.84%–0.86%, peak 0.11%–0.97%). MTP with the FP8 draft improves decode while still lower than the four-GPU TP4 DFlash2 routes; prefill remains bound by TP2 × PP2's two-GPU-per-stage compute.

## FP8 · TP2 × PP2

These profiles use TP2 × PP2 with a 21/19 decoder layer partition, FP8 weights, static FP8 KV, and MTP n=3 from the FP8 checkpoint's own MTP weights. Each pipeline stage holds five full-attention layers. GPU utilization is 0.94, chunks are 4,096 tokens except for the four-stream profile, which uses 2,048-token chunks to avoid peak activation and CUDA-graph OOM at four concurrent streams. The image processor is capped at 50,176 pixels, and the profiles enable text and image input. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,159,947 | 14999 / 15275 | 1.81% | 15593 / 15855 | 1.65% | 2923.71 / 129.27 | 4079.50 / 131.24 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | 2 × 560,000 | 1,120,000 | 14999 / 15275 | 1.82% | 15593 / 15883 | 1.84% | 3789.86 / 199.04 | 3032.13 / 200.91 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | 4 × 280,000 | 1,156,438 | 15253 / 15505 | 1.69% | 15535 / 15835 | 1.96% | 2931.47 / 366.78 | 2825.47 / 356.19 |

All three profiles passed startup smoke, image QA at their listed concurrency, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup FP8 KV pool holds 1.12M–1.16M tokens: 1 × 1M, 2 × 560K, and 4 × 280K fit that capacity. MTP and its draft KV cache reduce the FP8 KV pool below the 1.5M tier, so the earlier 2 × 750K and 4 × 320K contexts do not fit with MTP and were reduced accordingly. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak gaps stay within 3% (startup 1.69%–1.82%, peak 1.65%–1.96%). MTP improves decode over autoregressive decoding, while prefill remains bound by TP2 × PP2's two-GPU-per-stage compute.

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md)
