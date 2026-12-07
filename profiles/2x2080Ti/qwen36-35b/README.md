# Qwen3.6-35B-A3B · 2x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)

| Profile | Context | KV | Speculative decoding | Messages | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
|---|---:|---|---|---|---:|---:|---:|
| [nomtp-fp16kv-1x262K-text-only.env](w8a16/nomtp-fp16kv-1x262K-text-only.env) | 262K | FP16 | None (autoregressive) | text-only | 284,760 | 6690.07 / 113.63 | 5941.16 / 105.92 |
| [nomtp-fp8kv-1x221K-text-image.env](w8a16/nomtp-fp8kv-1x221K-text-image.env) | 221K | FP8 | None (autoregressive) | text+image | 223,158 | 6357.56 / 110.25 | 5493.10 / 102.23 |

## Test Notes

- The Qwen3.8 and Qwen3.6 results come from September 19, 2026 tests on the 0.2.x native runtime (`v0.2.1`). These profiles carry over from 0.2.x and await 0.3.x Docker validation. The test pair used 2 × RTX 2080 Ti 22 GB with NVLink (NV2) and TP2, NVIDIA driver 595.91.07, CUDA 13.0, and PyTorch `2.13.0+cu130`. [Published profile guide](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.md)
- Throughput is in tok/s. The launcher sent one text-only request at a time with Prefix Cache disabled and excluded warm-up. 4K/128 reports the median of three requests, and 32K/512 reports one completed request. Input/output lengths were 4,096/128 and 32,768/512 tokens. Image understanding was checked separately.
