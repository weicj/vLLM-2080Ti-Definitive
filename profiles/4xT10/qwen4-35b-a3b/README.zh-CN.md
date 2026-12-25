# Qwen4 35B-A3B · 4xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

## NVFP4 · DCP2

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 图文 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [NVFP4](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | 图文 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [NVFP4](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | 图文 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

实测使用 v0.3.5-post4，4 × T10 16 GiB 在同一 PCIe 交换芯片内通过 P2P 通信。各档使用 DFlash2 n=7、FP8 主 KV、FP16 草稿 KV、内存 Engram、FULL decode CUDA Graph 和 4,096 token 分块。NVFP4 双路允许单条请求使用整批预填充预算。NVFP4 四路使用静态 KV、0.96 显存利用率和每路 1,024 token 的并发预填充上限。

按表中路数并行发起纯文本续写，每路使用完整的输入长度。4K/128 取三轮中位数，32K/512 测一轮。单路采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐，decode 统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认。

## FP8 · DCP2

以下各档使用静态 FP8 KV，显存利用率均为 0.96，双路及三路均允许单条请求使用整批预填充预算。

| Profile | 上下文 | 分块 | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/dflash2-fp8kv-1x850K-text-image.env) | 1 × 850,000 | 4,096 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [FP8](fp8/dflash2-fp8kv-2x360K-text-image.env) | 2 × 360,000 | 4,096 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [FP8](fp8/dflash2-fp8kv-3x200K-text-image.env) | 3 × 200,000 | 4,096 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

850K 单路档在预热后测了一轮 102,400 输入、512 输出，达到 5,787.38 / 338.05 tok/s。三档均通过图像问答和标称并发的合成续写。此前 v0.3.5 的 FP8 单路档还通过了 849,872 输入与 128 输出的满窗口测试。

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md) · [循环](../../experimental/qwen4-35b-a3b-loop/README.zh-CN.md) · [DSpine2](../../experimental/qwen4-35b-a3b-dspine2/README.zh-CN.md)
