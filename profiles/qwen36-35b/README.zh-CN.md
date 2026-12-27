# Qwen3.6-35B-A3B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/qwen36-35b/
└── fp8_w8a16/
    └── 2x22G/
        └── tp2/
```

## fp8_w8a16

权重 [Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [nomtp-fp16kv-1x262K-text-only.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x262K-text-only.env) | FP16 | AR | 262K | text-only | 284,760 | 6690.07 / 113.63 | 5941.16 / 105.92 |
| [nomtp-fp8kv-1x221K-text-image.env](fp8_w8a16/2x22G/tp2/nomtp-fp8kv-1x221K-text-image.env) | FP8 | AR | 221K | text+image | 223,158 | 6357.56 / 110.25 | 5493.10 / 102.23 |

使用 2 × RTX 2080 Ti 22 GiB、NVLink（NV2）和 TP2，数据来自 0.2.x 原生运行时，等待 0.3.x Docker 验证。4K/128 取三次请求中位数；32K/512 测一次。

## 说明

- 数据于 2026-09-19 在 0.2.x 原生运行时（`v0.2.1`）下测得，硬件为 2 × RTX 2080 Ti 22 GB、NVLink（NV2）、TP2，驱动 595.91.07，CUDA 13.0，PyTorch `2.13.0+cu130`。配置沿用 0.2.x，等待 0.3.x Docker 验证。[发布版 Profile 指南](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.zh-CN.md)
- 吞吐单位为 tok/s。Launcher 每次只发送一条纯文本请求，关闭 Prefix Cache，预热不计入统计。输入/输出长度分别为 4,096/128 和 32,768/512 token；图像理解另行验证。
