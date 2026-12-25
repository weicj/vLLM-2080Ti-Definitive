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

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md) · [DSpine2](../../experimental/qwen4-35b-a3b-dspine2/README.md)
