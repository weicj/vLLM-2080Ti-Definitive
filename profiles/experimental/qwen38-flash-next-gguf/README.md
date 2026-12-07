# Qwen3.8 Flash Next GGUF

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## 4 x T10 16 GiB

The experimental profiles use TP4 × PP1, DCP=2, FP8 E4M3 KV, and DFlash2 with seven draft tokens. Set `MODEL_DIR` to the original model's local config and tokenizer directory, `GGUF_FILE` to the first of the downloaded GGUF shards, and `GGUF_MM_PROJ` to the BF16 vision projector. Both GGUF paths are available in the interactive runtime menu. [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q2_0) · [Model config and tokenizer](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) · [ISTA Coder IQ1_M and vision projector](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43)

The launcher can enable Prefix Cache for Flash Next GGUF with its standard KV allocator. The four-T10 UD-Q2_0 test validated 2 × 8,192 tokens with 1,250 MiB of KV per GPU.

| Profile | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 throughput | 32K/512 throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| [UD-Q2_0 single text and image](4xT10/ud-q2-0/dflash2-fp8kv-1x262K-text-image.env) | 1 × 262,144 | 262,144 | 1 | 1196.30 / 161.95 | 1007.15 / 150.51 |
| [ISTA Coder IQ1_M triple text and image](4xT10/iq1-m-coder/dflash2-fp8kv-3x262K-text-image.env) | 3 × 262,144 | 786,432 | 1 | 1233.53 / 146.46 | 1055.65 / 138.44 |
| ↳ Same profile | 3 × 262,144 | 786,432 | 3 | 1217.15 / 202.51 | 1028.36 / 190.07 |

The vLLM v0.34.0 SM75 development image used additional GGUF kernels, SSD PLE, and FULL decode CUDA Graph. Prefill chunks are 2,048 tokens. IQ1_M uses separate KV page pools with a 4,096 MiB KV budget per GPU.

The v0.3.1 release image confirmed the startup KV capacities and passed an image smoke test for each profile. Throughput is prefill / decode in tok/s using the Launcher text continuation sequence with 100% draft acceptance. 4K/128 is the median of three runs. Concurrent decode measures total throughput over the shared decode window.
