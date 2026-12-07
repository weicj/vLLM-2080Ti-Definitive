# Qwen4 35B-A3B · 2x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

| Profile | Context | KV | Speculative decoding | Messages |
|---|---:|---|---|---|
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 x 524K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4/dflash2-fp8kv-3x300K-text-image.env) | 3 x 300K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 x 262K | FP8 | DFlash2/7 | text+image |

These four profiles target two 22 GiB RTX 2080 Ti GPUs with NVLink and TP2. The profiles use 4,096-token prefill chunks. Capacity and throughput on v0.3.5 are pending. Thanks to Discord user `t_h_e_c_h_e_f` and Bilibili user **小田切十三** for their earlier community tests. [Community benchmark](https://www.bilibili.com/opus/1278196741390204982)
