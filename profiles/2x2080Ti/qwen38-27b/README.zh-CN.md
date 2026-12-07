# Qwen3.8-27B · 2x2080Ti

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## FP8

[Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
|---|---:|---|---|---|---:|---:|---:|
| [mtp4-fp16kv-1x148K-text-only.env](w8a16/mtp4-fp16kv-1x148K-text-only.env) | 148K | FP16 | MTP/4 | text-only | 149,964 | 1643.37 / 97.55 | 1425.34 / 95.10 |
| [nomtp-fp16kv-1x176K-text-only.env](w8a16/nomtp-fp16kv-1x176K-text-only.env) | 176K | FP16 | 无/自回归 | text-only | 179,940 | 1694.94 / 33.17 | 1483.04 / 30.80 |
| [nomtp-fp16kv-1x121K-text-image.env](w8a16/nomtp-fp16kv-1x121K-text-image.env) | 121K | FP16 | 无/自回归 | text+image | 122,608 | 1697.78 / 32.81 | 1447.04 / 30.65 |
| [mtp4-fp8kv-1x262K-text-only.env](w8a16/mtp4-fp8kv-1x262K-text-only.env) | 262K | FP8 | MTP/4 | text-only | 295,455 | 1623.68 / 94.60 | 1393.94 / 92.47 |
| [mtp4-fp8kv-1x186K-text-image.env](w8a16/mtp4-fp8kv-1x186K-text-image.env) | 186K | FP8 | MTP/4 | text+image | 190,540 | 1634.73 / 96.11 | 1384.95 / 93.17 |
| [yarn-fp8kv-1x338K-text-only.env](w8a16/yarn-fp8kv-1x338K-text-only.env) | 338K | FP8 | 无 + YaRN | text-only | 354,143 | 1239.30 / 23.71 | 1338.48 / 17.91 |

## NVFP4

[unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
|---|---:|---|---|---|---:|---:|---:|
| [dflash2-fp8kv-1x262K-text-image.env](w4a16/dflash2-fp8kv-1x262K-text-image.env) | 262K | FP8 | DFlash2/7 | text+image | 285,081 | 1370.18 / 220.84 | 1264.66 / 209.35 |
| [mtp4-fp8kv-2x229K-text-only.env](w4a16/mtp4-fp8kv-2x229K-text-only.env) | 2 x 229K | FP8 | MTP/4 | text-only | 468,978 | 1432.48 / 116.04 | 1247.12 / 109.72 |
| [yarn-fp8kv-1x524K-text-only.env](w4a16/yarn-fp8kv-1x524K-text-only.env) | 524K | FP8 | 无 + YaRN | text-only | 588,863 | 1466.29 / 41.36 | 1274.26 / 37.22 |
| [dflash-fp8kv-2x176K-text-only.env](w4a16/dflash-fp8kv-2x176K-text-only.env) | 2 x 176K | FP8 | DFlash/7 | text-only | 357,194 | 1412.94 / 223.08 | 1249.27 / 211.10 |
| [mtp4-tq4nc-3x262K-text-only.env](w4a16/mtp4-tq4nc-3x262K-text-only.env) | 3 x 262K | TQ4NC | MTP/4 | text-only | 837,832 | 1446.95 / 127.86 | 1265.68 / 68.64 |

## 测试说明

- Qwen3.8 和 Qwen3.6 数据于 2026-09-19 在 0.2.x 原生运行时（`v0.2.1`）下测得。配置沿用 0.2.x，等待 0.3.x Docker 验证。测试使用 2 × RTX 2080 Ti 22 GB，NVLink（NV2）、TP2、NVIDIA 驱动 595.91.07、CUDA 13.0 和 PyTorch `2.13.0+cu130`。[发布版 Profile 指南](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.zh-CN.md)
- 吞吐单位为 tok/s。Launcher 每次发送一条纯文本请求，关闭 Prefix Cache，预热不计入统计。4K/128 取三次中位数，32K/512 完整跑一次，输入和输出分别为 4,096/128 和 32,768/512 tokens。图像理解另行验证。
