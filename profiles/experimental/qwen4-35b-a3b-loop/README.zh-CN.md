# Qwen4 35B-A3B 循环

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 4 x T10 16 GiB

v0.3.5 的循环档使用 Looped Qwen4 v3 三轮推理，采用相同的主模型 FP8 KV、草稿 FP16 KV 和 DFlash2（n=7）。在 Launcher 运行参数菜单设置适配器路径。 [循环模式用法](../../../docs/non-interactive-launch.zh-CN.md#qwen4-循环模式)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4 循环](4xT10/nvfp4/dflash2-fp8kv-1x500K-text-image-loop.env) | 1 × 500,000 | 图文 | 692,452 | 1764.16 / 154.48 | 1640.13 / 146.54 |
| [NVFP4 循环](4xT10/nvfp4/dflash2-fp8kv-2x245K-text-image-loop.env) | 2 × 245,000 | 图文 | 575,909 | 1023.55 / 274.46 | 1312.57 / 254.71 |

两档均在 v0.3.5 候选运行时通过图像问答和标称并发的合成续写。
