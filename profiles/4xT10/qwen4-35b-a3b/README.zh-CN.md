# Qwen4 35B-A3B · 4xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

## NVFP4 · DCP2

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 图文 | 1,410,510 | 6352.11 / 365.01 | 5447.11 / 326.32 |
| [NVFP4](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | 图文 | 1,275,955 | 5417.03 / 645.99 | 4657.91 / 569.03 |
| [NVFP4](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | 图文 | 1,380,625 | 4548.24 / 784.26 | 3977.75 / 645.46 |

实测使用 4 × T10 16 GiB、同一 PCIe 交换芯片内 P2P，以及基于官方 vLLM v0.34.0 的 v0.3.5 候选运行时。各档均开启 DFlash2（n=7）、主模型 FP8 KV、草稿 FP16 KV、Marlin、内存 Engram 和 FULL decode CUDA Graph。Qwen4 各档均使用 4,096 token 分块。NVFP4 双路允许单条请求使用整批预填充预算。DCP2 四路使用静态 KV 和 0.96 显存利用率，并发时每条请求的预填充分块上限为 1,024 tokens。

按表中路数并行发起纯文本续写，每路使用完整的输入长度。4K/128 取三轮中位数，32K/512 测一轮。Prefill 用总输入 token 数除以从首个请求发出到所有请求收到首 token 的耗时，decode 统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认，吞吐测试最长为 32K 输入。

## FP8 · DCP2

以下各档使用静态 FP8 KV，显存利用率均为 0.96，双路及三路均允许单条请求使用整批预填充预算。

| Profile | 上下文 | 分块 | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/dflash2-fp8kv-1x850K-text-image.env) | 1 × 850,000 | 4,096 | 872,261 | 6739.26 / 359.51 | 5727.29 / 320.94 |
| [FP8](fp8/dflash2-fp8kv-2x360K-text-image.env) | 2 × 360,000 | 4,096 | 732,115 | 6079.71 / 578.35 | 5810.83 / 538.92 |
| [FP8](fp8/dflash2-fp8kv-3x200K-text-image.env) | 3 × 200,000 | 4,096 | 611,594 | 5921.75 / 723.24 | 5817.07 / 691.88 |

三档均通过图像问答和标称并发的合成续写。单路另通过 849,872 输入与 128 输出的满窗口测试。

FP8 双路的 32K/512 在内核编译完成后复测四轮，使用未命中前缀缓存的请求，取中位数。

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md) · [循环](../../experimental/qwen4-35b-a3b-loop/README.zh-CN.md)
