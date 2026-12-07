# Qwen4 35B-A3B · 2xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | text+image | 423,652 | 4985.48 / 360.78 | 4019.91 / 324.88 |

Tested with 2 × T10 16 GiB, PCIe P2P under one switch, and the v0.3.5 candidate runtime based on the official vLLM v0.34.0 Docker image. This profile uses DFlash2 (n=7), FP8 target KV, FP16 draft KV, Marlin, RAM Engram, and FULL decode CUDA Graph. Fast mode enables HC sequence parallelism and optimized sparse attention for prefill. The prefill batch is 4,096 tokens, with 0.9685 GPU utilization. Throughput is the median of three 4K/128 runs and four 32K/512 runs.

The image processor caps each image at 1,048,576 pixels. Image QA passed separately with 480 × 480 source images. Text continuation tests run at the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Concurrent decode throughput is the total across the shared decode window. Context capacity comes from the startup KV pool.

The dual 200K candidate reported 398,437 startup KV tokens at 0.97 GPU utilization. Two 200K requests require 400,000.
