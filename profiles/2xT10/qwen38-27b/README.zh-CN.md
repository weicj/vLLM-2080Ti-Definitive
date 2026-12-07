# Qwen3.8-27B · 2xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| [mtp3-fp8kv-1x262K-text-only.env](w4a16/mtp3-fp8kv-1x262K-text-only.env) | 262,144 | FP8 | MTP/3 | text-only | 293,422 | 1176.34 / 87.28 | 1107.18 / 81.90 |
| [mtp3-tqk8v4-2x155K-text-only.env](w4a16/mtp3-tqk8v4-2x155K-text-only.env) | 2 × 155,648 | TQK8V4 | MTP/3 | text-only | 351,112 | 1059.92 / 95.09 | 1069.71 / 107.12 |
| [mtp3-tq4nc-2x220K-text-only.env](w4a16/mtp3-tq4nc-2x220K-text-only.env) | 2 × 220,000 | TQ4NC | MTP/3 | text-only | 511,566 | 1164.18 / 85.29 | 1122.17 / 73.27 |
| [mtp3-tqk8v4-1x196K-text-image.env](w4a16/mtp3-tqk8v4-1x196K-text-image.env) | 196,000 | TQK8V4 | MTP/3 | text+image | 253,866 | 1196.41 / 87.30 | 1136.75 / 60.36 |

## 测试说明

- **环境**为vLLM 2080 Ti Definitive Edition `v0.3.0`，基于官方 vLLM `v0.34.0` Docker 镜像。CUDA 13.0、PyTorch `2.14.0+cu130`、NVIDIA 驱动 610.43.03。2 张 16 GiB Tesla T10，TP2、PCIe P2P，使用 fast 模式并关闭 Prefix Cache。测试日期为 2026-11-27 至 28 日。
- **吞吐**单位为 tok/s，4K/128 与 32K/512 分别是每路 4,096 输入 / 128 输出和 32,768 输入 / 512 输出。并发 prefill 以最晚首 token 为止，并发 decode 只统计共同解码窗口，窗口两端各裁 10%，每端最多 250 ms。
- **Qwen3.8** 使用单路纯文本和 2,048 token 批次上限。4K/128 取三次中位数，32K/512 跑一次。196K 档使用 `1 2 3 4` 续写，草稿接受率 100%，其余使用固定 token ` the`。FP8 KV 262K 和 TQK8V4 155K 档跑通了满上下文。
