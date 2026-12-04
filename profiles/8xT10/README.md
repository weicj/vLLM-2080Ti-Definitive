# 8xT10 Profiles

Language: English | [简体中文](README.zh-CN.md)

## Qwen3.8 Flash Next NVFP4

Each T10 has 16 GiB. Select TP8 × PP1 in the launcher. The text and image profile uses DCP=2, PCIe P2P, Marlin W4A16 experts, FP8 E4M3 target KV, DFlash2 with seven speculative tokens, and a 3,200 MiB KV budget per GPU. Testing used SSD PLE, 2,048-token prefill chunks, and FULL decode CUDA Graph. A separate image request passed. [NVFP4 weights](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

| Profile | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DFlash2 FP8, three text and image slots](qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 1 | 2281.28 / 263.47 | 1744.94 / 242.81 |
| [DFlash2 FP8, three text and image slots](qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 3 | 2174.59 / 504.40 | 1715.48 / 443.02 |

Measured on the v0.3.1 Docker runtime with vLLM v0.34.0 and CUDA 13.0. Both concurrency levels used the same profile and text requests that continue the launcher's repeated `1 2 3 4` sequence. All outputs matched the expected token IDs. Throughput is in tok/s. For three simultaneous requests, prefill ends at the last first token and decode uses the shared decode window. At each concurrency, 4K/128 reports the median of three runs and 32K/512 reports one run. Context is the startup capacity.

## DeepSeek V4.1 Flash 1017 Coder

[Experimental DeepSeek V4.1 Flash 1017 Coder](deepseek-v41-flash-1017/README.md)
