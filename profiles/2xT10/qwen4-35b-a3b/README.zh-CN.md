# Qwen4 35B-A3B · 2xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | 图文 | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |
| [NVFP4 权重与 NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | 图文 | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

两档均使用 v0.3.5-post4，在同一 PCIe 交换芯片下的 2 × T10 16 GiB 上实测。实测开启 P2P、DFlash2 n=7、FP16 草稿 KV、内存 Engram 和 FULL decode CUDA Graph。AutoRound INT4 使用 FP8 主 KV 和 4,096 token 分块，NVFP4 KV 档使用 2,048 token 分块。

两档均通过图像问答。吞吐采用高接受率的合成文本续写，4K/128 为三次中位数，32K/512 为预热后一次。容量来自启动日志。

[调优、长上下文及质量测试](../../../docs/qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md)
