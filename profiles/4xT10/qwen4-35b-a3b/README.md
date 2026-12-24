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

These profiles use TP2 × PP2 with a 22/18 decoder layer partition, NVFP4 weights, NVFP4 KV, and MTP n=3 with the FP8 checkpoint as the MTP draft weight source (`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`; resolved as the FP8 sibling directory next to the NVFP4 target directory). The target NVFP4 checkpoint's own MTP weights are BF16 and much heavier, so the FP8 draft restores decode throughput while keeping the NVFP4 KV route. Each pipeline stage holds five full-attention layers. Fast mode enables the SM75 tuned QSA/GDN/PCIe kernels for TP2 × PP2 without HC sequence parallelism, which the runtime restricts to PP1. GPU utilization is 0.94 for 3×1M and 4×800K, while the 8×400K profile uses 0.95 because CUDA-graph and eight-stream overhead otherwise leave the KV pool below 8 × 400K. Chunks are 4,096 tokens, and the image processor is capped at 50,176 pixels. Text and image input are enabled. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | 3 × 1,048,576 | 3,489,048 | 15155 / 15075 | 0.53% | 15771 / 15927 | 1.03% | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | 4 × 800,000 | 3,436,132 | 15155 / 15081 | 0.49% | 15787 / 15789 | 0.04% | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | 8 × 400,000 | 3,211,483 | 15329 / 15239 | 0.59% | 15929 / 15807 | 0.77% | 6212.18 / 612.58 | 6534.90 / 217.03 |

All three profiles passed startup smoke, image QA, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup NVFP4 KV pool holds 3.21M–3.49M tokens. The 3 × 1M, 4 × 800K, and 8 × 400K tiers fit that capacity; a 1 × 1M profile is not shipped because the pool already covers more than three concurrent 1M requests and a single 1M tier would waste concurrency, while 4 × 1M does not fit. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak gaps stay within 3% (startup 0.49%–0.59%, peak 0.04%–1.03%). Tuned kernels raise prefill throughput substantially compared with the untuned TP2 × PP2 route; long multi-chunk prompts can overlap PP0 and PP1 work across queued chunks, while a single 4K chunk has no cross-stage overlap and HC sequence parallelism remains unavailable at PP2.

NVFP4 weights + NVFP4 KV DFlash2 candidates were tested and not promoted: the 3 × 1M candidate failed KV admission (2,868,163 < 3,145,728), and the 2 × 1M candidate passed KV and continuation tests but showed 5.35% startup and 5.75% peak four-card memory gaps, above the 3% limit because the DFlash2 draft KV cache and target embedding copy reside on PP1.

## FP8 · TP2 × PP2

These profiles use TP2 × PP2 with a 21/19 decoder layer partition, FP8 weights, static FP8 KV, and MTP n=3 from the FP8 checkpoint's own MTP weights. Each pipeline stage holds five full-attention layers. Fast mode enables the SM75 tuned QSA/GDN/PCIe kernels for TP2 × PP2 without HC sequence parallelism, which the runtime restricts to PP1. GPU utilization is 0.94, chunks are 4,096 tokens except for the four-stream profile, which uses 1,024-token chunks to keep the four-card peak memory gap below 3% and fit the KV pool at four concurrent streams. The image processor is capped at 50,176 pixels, and the profiles enable text and image input. Tests use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` on 4 × T10 16 GiB under one switch.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,159,947 | 14841 / 15155 | 2.19% | 15451 / 15879 | 2.81% | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | 2 × 560,000 | 1,120,000 | 14821 / 15157 | 2.22% | 15431 / 15783 | 2.23% | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | 4 × 280,000 | 1,206,301 | 15195 / 15467 | 1.77% | 15319 / 15619 | 1.93% | 4961.51 / 379.67 | 4782.26 / 367.61 |

All three profiles passed startup smoke, image QA at their listed concurrency, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup FP8 KV pool holds 1.12M–1.21M tokens: 1 × 1M, 2 × 560K, and 4 × 280K fit that capacity. MTP and its draft KV cache reduce the FP8 KV pool below the 1.5M tier, so the earlier 2 × 750K and 4 × 320K contexts do not fit with MTP and were reduced accordingly. Startup and peak GPU MiB are the maximum nvidia-smi readings among the TP ranks in each pipeline stage; the gap is the spread across all four cards. Startup and peak gaps stay within 3% (startup 1.77%–2.22%, peak 1.93%–2.81%). The 4 × 280K profile uses 1,024-token chunks; with 2,048-token chunks the tuned peak spread rose to 3.10%, above the 3% limit, whereas 1,024-token chunks kept it at 1.93% and raised the KV pool to 1.21M tokens. Tuned kernels raise prefill throughput substantially compared with the untuned route; a single 4K chunk has no cross-stage overlap, while long multi-chunk prompts can overlap PP0 and PP1 work across queued chunks.

## FP8 · TP2 × PP2 · DFlash2 incremental

These incremental profiles keep the FP8 weights and FP8 KV route, the 21/19 partition, the 50,176-pixel image cap, and text and image input, while switching decoding to DFlash2 n=7 with `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2` (the sibling draft directory). DFlash2 on TP2 × PP2 needs the runtime patch `docker/sm75/qwen4/dflash2-pp2.patch`, applied by `docker/sm75/Dockerfile`; the measurements use v0.3.7-post3 image `vllm-2080ti:0.3.7-post3-vllm0.34.0` with that patch overlaid. Fast mode enables the SM75 tuned QSA/GDN/PCIe kernels for TP2 × PP2 without HC sequence parallelism. GPU utilization is 0.94 and chunks are 2,048 tokens to avoid the long-prefill activation OOM observed with 4,096-token chunks. The 21/19 partition splits auxiliary capture into a PP0 prefix (layer 20) and a PP1 suffix (24, 28, 32, 36), while each stage still holds five full-attention layers.

| Profile | Context | Startup GPU KV tokens | Startup GPU MiB (PP0/PP1) | Startup gap | Peak GPU MiB (PP0/PP1) | Peak gap | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,296,922 | 15339 / 15113 | 1.47% | 15601 / 15507 | 0.60% | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [FP8](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | 2 × 560,000 | 1,211,347 | 15341 / 15139 | 1.32% | 15619 / 15515 | 0.67% | 5856.02 / 517.70 | 4927.13 / 508.04 |

Both profiles passed startup smoke, image QA, warmup, and synthetic continuation at 4K/128 and 32K/512. The startup FP8 KV pool holds 1.21M–1.30M tokens, covering 1 × 1M and 2 × 560K. The 4 × 280K DFlash2 attempt failed KV admission (1,006,250 < 1,120,000) with four-stream CUDA-graph overhead, so it is not shipped. Startup and peak gaps stay within 3% (startup 1.32%–1.47%, peak 0.60%–0.67%). DFlash2 raises decode throughput over MTP; tuned kernels also raise prefill throughput substantially, and long multi-chunk prompts can overlap PP0 and PP1 work across queued chunks.

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md)
