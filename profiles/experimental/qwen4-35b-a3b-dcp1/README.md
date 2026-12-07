# Qwen4 35B-A3B DCP1

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## 4 x T10 16 GiB

Weights [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | 1 × 800,000 | text+image | 821,447 | 6836.39 / 402.34 | 2529.02 / 354.39 |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | 2 × 375,000 | text+image | 756,962 | 4705.48 / 644.75 | 3269.19 / 577.75 |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | 3 × 220,000 | text+image | 684,545 | 3548.06 / 780.05 | 3290.12 / 760.24 |
| [FP8](4xT10/fp8/dflash2-fp8kv-1x220K-text-image-dcp1.env) | 1 × 220,000 | text+image | 222,727 | 6956.47 / 379.00 | 2793.03 / 335.64 |

Tests use 4 × T10 16 GiB, PCIe P2P under one switch, and the v0.3.5 candidate runtime based on the official vLLM v0.34.0 Docker image. The profiles use DFlash2 (n=7), FP8 target KV, FP16 draft KV, Marlin, RAM Engram, and FULL decode CUDA Graph. All Qwen4 profiles use 4,096-token chunks.

Text continuation tests use the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Each request uses the full prompt length. Prefill is total input tokens divided by the time from first dispatch until every concurrent request has received its first token. Decode is total throughput over the shared decode window. Context capacity comes from the startup KV pool. Benchmarks use prompts up to 32K.

A separate four-GPU FP8 DCP1 experiment used a single 245,760-token window. One 32K/512 run per setting measured 2,848 tok/s prefill with both of cghgoe's QSA optimizations disabled and 5,322 tok/s with both enabled. The 220K profile in the table defaults to both off. [#279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279)
