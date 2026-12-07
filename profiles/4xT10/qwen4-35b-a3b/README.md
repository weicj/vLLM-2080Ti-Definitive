# Qwen4 35B-A3B · 4xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

## NVFP4 · DCP2

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | text+image | 1,410,510 | 6352.11 / 365.01 | 5447.11 / 326.32 |
| [NVFP4](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | text+image | 1,275,955 | 5417.03 / 645.99 | 4657.91 / 569.03 |
| [NVFP4](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | text+image | 1,380,625 | 4548.24 / 784.26 | 3977.75 / 645.46 |

Tests use 4 × T10 16 GiB, PCIe P2P under one switch, and the v0.3.5 candidate runtime based on the official vLLM v0.34.0 Docker image. The profiles use DFlash2 (n=7), FP8 target KV, FP16 draft KV, Marlin, RAM Engram, and FULL decode CUDA Graph. All Qwen4 profiles use 4,096-token chunks. The NVFP4 dual-stream profile allows each request to use the full prefill batch budget. The DCP2 four-stream profile uses static KV with 0.96 GPU utilization and a 1,024-token prefill cap per request under concurrency.

Text continuation tests use the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Each request uses the full prompt length. Prefill is total input tokens divided by the time from first dispatch until every concurrent request has received its first token. Decode is total throughput over the shared decode window. Context capacity comes from the startup KV pool. Benchmarks use prompts up to 32K.

## FP8 · DCP2

These profiles use static FP8 KV and 0.96 GPU utilization. The dual- and triple-stream profiles allow each request to use the full prefill batch budget.

| Profile | Context | Chunk size | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/dflash2-fp8kv-1x850K-text-image.env) | 1 × 850,000 | 4,096 | 872,261 | 6739.26 / 359.51 | 5727.29 / 320.94 |
| [FP8](fp8/dflash2-fp8kv-2x360K-text-image.env) | 2 × 360,000 | 4,096 | 732,115 | 6079.71 / 578.35 | 5810.83 / 538.92 |
| [FP8](fp8/dflash2-fp8kv-3x200K-text-image.env) | 3 × 200,000 | 4,096 | 611,594 | 5921.75 / 723.24 | 5817.07 / 691.88 |

All three configurations passed image QA and synthetic continuation at their listed concurrency. The single-stream configuration also completed a full-window request with 849,872 input and 128 output tokens.

For the FP8 dual-stream profile, 32K/512 reports the median of four runs with compiled kernels and fresh prompt prefixes.

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md)
