# Inkling 2 Mini · 4xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重与草稿 [官方权重](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 草稿](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

所有档使用 FP8 主模型 KV。DSpark/7 自动加载官方权重里的 `mtp.safetensors`。DFlash2/7 使用 FP16 草稿 KV 和 LBNHC 布局。

| Profile | 并发 × 每路上下文 | 测速并发 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-1x1048K-text-image.env](dspark7-fp8kv-1x1048K-text-image.env) | 1 × 1,048,576 | 1 | 1,252,517 | 3495.49 / 314.43 | 3517.83 / 232.72 |
| [dspark7-fp8kv-2x500K-text-image.env](dspark7-fp8kv-2x500K-text-image.env) | 2 × 500,000 | 2 | 1,438,512 | 2014.68 / 405.64 | 2047.55 / 273.72 |
| [dspark7-fp8kv-4x250K-text-image.env](dspark7-fp8kv-4x250K-text-image.env) | 4 × 250,000 | 4 | 1,256,622 | 1539.25 / 570.08 | 1288.98 / 372.64 |
| [dflash2-fp8kv-1x1048K-text-image.env](dflash2-fp8kv-1x1048K-text-image.env) | 1 × 1,048,576 | 1 | 1,258,521 | 3729.50 / 290.63 | 3480.09 / 232.84 |
| [dflash2-fp8kv-2x512K-text-image.env](dflash2-fp8kv-2x512K-text-image.env) | 2 × 512,000 | 2 | 1,083,356 | 3398.49 / 444.66 | 3353.87 / 338.78 |
| [dflash2-fp8kv-4x250K-text-image.env](dflash2-fp8kv-4x250K-text-image.env) | 4 × 250,000 | 4 | 1,013,599 | 2966.63 / 653.72 | 2992.04 / 427.90 |

## 测试说明

- **环境**为vLLM 2080 Ti Definitive Edition `v0.3.0`，基于官方 vLLM `v0.34.0` Docker 镜像。CUDA 13.0、PyTorch `2.14.0+cu130`、NVIDIA 驱动 610.43.03。4 张 16 GiB Tesla T10，TP4、PCIe P2P，使用 fast 模式并关闭 Prefix Cache。Inkling 使用 NCCL。测试日期为 2026-11-27 至 28 日。
- **吞吐**单位为 tok/s，4K/128 与 32K/512 分别是每路 4,096 输入 / 128 输出和 32,768 输入 / 512 输出。并发 prefill 以最晚首 token 为止，并发 decode 只统计共同解码窗口，窗口两端各裁 10%，每端最多 250 ms。
- **Inkling** 的 DSpark/7 和 DFlash2/7 用 `1 2 3 4` 高接受率续写，每路包含一张 480 × 480 图片。4K/128 取三轮中位数。32K/512 的 DSpark/7 取两轮，DFlash2/7 取三轮。四路 DFlash2 在同一 PCIe switch 下复测，批处理上限 1024，prefill 阈值 256。长上下文吞吐实测每路最多 32,768 输入 token，表中 KV 容量为启动估算。DFlash2/7 的草稿接受率为 100%，零抢占。
