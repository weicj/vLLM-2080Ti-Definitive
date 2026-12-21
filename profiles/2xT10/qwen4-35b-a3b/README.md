# Qwen4 35B-A3B · 2xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | text+image | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |
| [NVFP4 weights with NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | text+image | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

Both profiles were tested on v0.3.5-post4 with 2 × T10 16 GiB under one PCIe switch. Tests use P2P, DFlash2 n=7, FP16 draft KV, RAM Engram, and FULL decode CUDA Graph. AutoRound INT4 uses FP8 target KV and 4,096-token chunks. The NVFP4 KV profile uses 2,048-token chunks.

Both profiles passed image QA. Throughput uses high-acceptance synthetic text continuation, with a median of three 4K/128 runs and one warmed 32K/512 run. The KV capacity comes from the startup logs.

[Tuning, long-context measurements and quality evaluation](../../../docs/qwen4-35b-a3b-2xt10-benchmarks.md)
