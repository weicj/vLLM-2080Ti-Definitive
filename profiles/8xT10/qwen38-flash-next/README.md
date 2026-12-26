# Qwen3.8 Flash Next · 8xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Each T10 has 16 GiB. Select TP8 × PP1 in the launcher. The text and image profile uses DCP=2, PCIe P2P, Marlin W4A16 experts, FP8 E4M3 target KV, DFlash2 with seven speculative tokens, and a 3,200 MiB KV budget per GPU. Testing used SSD PLE, 2,048-token prefill chunks, and FULL decode CUDA Graph. A separate image request passed. [NVFP4 weights](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

Select this preset from **Experimental profiles**. To retain all three 240,000-token slots, launch with `--set DISABLE_PREFIX_CACHING=1`. The table uses compact KV allocation with the global Prefix Cache setting disabled. With Prefix Cache enabled on v0.3.7-post3, the same 3,200 MiB per GPU reported 642,352 KV tokens, or an estimated 2.68 requests at 240,000 tokens each. FULL decode CUDA Graphs started successfully, and a second request with the same system prompt hit 15,360 of 15,630 input tokens.

| Profile | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DFlash2 with FP8 KV, three text and image slots](../../experimental/qwen38-flash-next/8xT10/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 1 | 3080.72 / 257.24 | 2292.20 / 233.78 |
| [DFlash2 with FP8 KV, three text and image slots](../../experimental/qwen38-flash-next/8xT10/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 3 | 2848.51 / 498.36 | 2245.93 / 445.77 |

Measured on a Docker image built from v0.3.5-post2 (vLLM v0.34.0, CUDA 13.0) with SM75 GDN and paged QSA optimizations enabled. To reproduce the settings, export these values before starting the launcher in fast mode and pass them through to Docker.

```bash
export VLLM_QWEN4_SM75_TUNING=1
export VLLM_QWEN4_SM75_GDN_WARPS=2
export VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1
export VLLM_SM75_QSA_ATTN_CUDA=1
```

The GPU KV pool reports 720,000 tokens at startup with CPU and SSD KV offload disabled. The throughput runs used the launcher's repeated `1 2 3 4` sequence and verified all output token IDs. Throughput is in tok/s. For three simultaneous requests, prefill ends at the last first token and decode uses the shared decode window. At each concurrency, 4K/128 reports the median of three runs and 32K/512 reports one run.
