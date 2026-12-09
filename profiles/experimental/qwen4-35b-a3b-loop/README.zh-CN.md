# Qwen4 35B-A3B 循环

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 4 x T10 16 GiB

v0.3.5-post4 的实验档使用 Looped Qwen4 v3，循环三次，开启 FP8 主 KV、FP16 草稿 KV 和 DFlash2 n=7。请在 Launcher 运行时菜单中设置适配器路径。 [循环模式用法](../../../docs/non-interactive-launch.zh-CN.md#qwen4-循环模式)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4 循环](4xT10/nvfp4/dflash2-fp8kv-1x500K-text-image-loop.env) | 1 × 500,000 | 图文 | 709,433 | 1809.59 / 156.92 | 1682.41 / 155.65 |
| [NVFP4 循环](4xT10/nvfp4/dflash2-fp8kv-2x245K-text-image-loop.env) | 2 × 245,000 | 图文 | 588,636 | 1141.08 / 268.38 | 1300.88 / 254.60 |

两档均使用同一 PCIe 交换芯片下的四张 T10 和 Humming 专家算子。图文已开启，两档均通过图像问答和标称并发的纯文本续写。4K/128 取预热后三次中位数，32K/512 取预热后一次。