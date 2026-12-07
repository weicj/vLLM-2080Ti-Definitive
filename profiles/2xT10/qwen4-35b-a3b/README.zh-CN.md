# Qwen4 35B-A3B · 2xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | 图文 | 423,652 | 4985.48 / 360.78 | 4019.91 / 324.88 |

实测环境为 2 × T10 16 GiB、同一 PCIe 交换芯片内 P2P，v0.3.5 候选运行时基于官方 vLLM v0.34.0 Docker 镜像。此档使用 DFlash2（n=7）、主模型 FP8 KV、草稿 FP16 KV、Marlin、内存 Engram 和 FULL decode CUDA Graph。Fast 模式的预填充启用 HC 序列并行和优化后的稀疏注意力。Prefill 批次为 4,096 tokens，显存利用率为 0.9685。吞吐取三轮 4K/128 和四轮 32K/512 的中位数。

图像处理器将每张图限制在 1,048,576 像素以内。AutoRound INT4 通过 480 × 480 图像问答。纯文本续写按表中路数并发，4K/128 取三轮中位数，32K/512 测一轮。并发解码统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认。

双路 200K 候选档在 0.97 显存利用率下获得 398,437 个启动 KV tokens，低于双路需要的 400,000。
