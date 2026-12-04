# 8xT10 Profile

语言：[English](README.md) | 简体中文

## Qwen3.8 Flash Next NVFP4

T10 单卡 16 GiB。在 Launcher 选择 TP8 × PP1。图文 Profile 采用 DCP=2、PCIe P2P、Marlin W4A16 专家、FP8 E4M3 主模型 KV、DFlash2 七草稿以及每卡 3,200 MiB 的 KV 预算。测试使用 SSD 直读 PLE、2,048 token 预填充分块和 FULL 解码 CUDA Graph，另通过单路图文冒烟。 [NVFP4 权重](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

| Profile | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DFlash2 FP8，三路图文](qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 1 | 2281.28 / 263.47 | 1744.94 / 242.81 |
| [DFlash2 FP8，三路图文](qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image.env) | 3 × 240,000 | 720,000 | 3 | 2174.59 / 504.40 | 1715.48 / 443.02 |

使用基于 vLLM v0.34.0 和 CUDA 13.0 的 v0.3.1 Docker 运行时测试。两个并发档使用同一个 Profile 和 Launcher 的纯文本重复序列 `1 2 3 4`，输出均通过逐 token 校验。吞吐单位为 tok/s。三路同时发起时，预填充计至最后一路首 token，解码统计共同解码窗口。每个并发档的 4K/128 取三轮中位数，32K/512 测一轮。上下文来自启动容量。

## DeepSeek V4.1 Flash 1017 Coder

[DeepSeek V4.1 Flash 1017 Coder 实验档](deepseek-v41-flash-1017/README.zh-CN.md)
