# Qwen3.6-35B-A3B · 2x2080Ti

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
|---|---:|---|---|---|---:|---:|---:|
| [nomtp-fp16kv-1x262K-text-only.env](w8a16/nomtp-fp16kv-1x262K-text-only.env) | 262K | FP16 | 无/自回归 | text-only | 284,760 | 6690.07 / 113.63 | 5941.16 / 105.92 |
| [nomtp-fp8kv-1x221K-text-image.env](w8a16/nomtp-fp8kv-1x221K-text-image.env) | 221K | FP8 | 无/自回归 | text+image | 223,158 | 6357.56 / 110.25 | 5493.10 / 102.23 |

## 测试说明

- Qwen3.8 和 Qwen3.6 数据于 2026-09-19 在 0.2.x 原生运行时（`v0.2.1`）下测得。配置沿用 0.2.x，等待 0.3.x Docker 验证。测试使用 2 × RTX 2080 Ti 22 GB，NVLink（NV2）、TP2、NVIDIA 驱动 595.91.07、CUDA 13.0 和 PyTorch `2.13.0+cu130`。[发布版 Profile 指南](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.zh-CN.md)
- 吞吐单位为 tok/s。Launcher 每次发送一条纯文本请求，关闭 Prefix Cache，预热不计入统计。4K/128 取三次中位数，32K/512 完整跑一次，输入和输出分别为 4,096/128 和 32,768/512 tokens。图像理解另行验证。
