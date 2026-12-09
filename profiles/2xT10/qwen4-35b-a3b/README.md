# Qwen4 35B-A3B · 2xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | text+image | 423,652 | 4985.48 / 360.78 | 4019.91 / 324.88 |
| [NVFP4 weights with NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | text+image | 208,896 | 5018 / 309 | 4448 / 304 |

Tested with 2 × T10 16 GiB, PCIe P2P under one switch, and the v0.3.5 candidate runtime based on the official vLLM v0.34.0 Docker image. This profile uses DFlash2 (n=7), FP8 target KV, FP16 draft KV, Marlin, RAM Engram, and FULL decode CUDA Graph. Fast mode enables HC sequence parallelism and optimized sparse attention for prefill. The prefill batch is 4,096 tokens, with 0.9685 GPU utilization. Throughput is the median of three 4K/128 runs and four 32K/512 runs.

The image processor caps each image at 1,048,576 pixels. Image QA passed separately with 480 × 480 source images. Text continuation tests run at the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Concurrent decode throughput is the total across the shared decode window. Context capacity comes from the startup KV pool.

The dual 200K candidate reported 398,437 startup KV tokens at 0.97 GPU utilization. Two 200K requests require 400,000.

## NVFP4 KV capacity and throughput

This profile uses TP2, DCP1, Marlin, FP16 compute, DFlash2 n=7, and FULL decode CUDA Graph. The target's long-range QSA K/V uses E2M1 values and an E4M3 scale per 16 elements. Each 256-element vector occupies 144 bytes, 43.75% less than with FP8 data. The draft uses FP16 KV.

The Profile keeps KV on the GPU and uses RAM for Engram in the tested configuration. It allows one image per request, caps the image processor at 50,176 pixels, and disables prefix caching for independent KV pools. A 208,896-token window includes both input and generation.

At this window size, the complete GPU KV allocation was 1.03 GiB per GPU. An FP8 KV control with the same independent pools and settings allocated 1.47 GiB per GPU at startup. NVFP4 saved 453 MiB per GPU (30.1% of the total KV allocation).

| Test | FP8 KV | NVFP4 KV |
| --- | ---: | ---: |
| 4K/128 | 5,008 / 323 | 5,018 / 309 |
| 32K/512 | 4,215 / 319 | 4,448 / 304 |

Values are prefill / decode in tok/s. All runs used the same two T10s under one PCIe switch, NVFP4 weights, a 208,896-token window, DFlash2 n=7 and 2,048-token chunks with the vLLM v0.34.0-based runtime. Text and image input was enabled. Throughput uses single-stream high-acceptance synthetic text continuation, with a three-run median for 4K/128 and one measured run for 32K/512. The optimized path reuses the short QSA prefill and reduces the unpacking work in paged prefill and decode.

A separate request with 204,004 input tokens, including 49 image tokens, correctly identified the color of a shape and retrieved a code placed in the middle of the text with both KV precisions.

```bash
./build.sh
./launcher.sh --profile 2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env \
  --gpu-devices 0,1 --tp-size 2 --ple-placement ram \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2
```
