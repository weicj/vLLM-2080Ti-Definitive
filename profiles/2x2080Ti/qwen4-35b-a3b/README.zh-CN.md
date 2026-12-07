# Qwen4 35B-A3B · 2x2080Ti

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4 权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

| Profile | 上下文 | KV | 投机解码 | 消息 |
|---|---:|---|---|---|
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 x 524K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4/dflash2-fp8kv-3x300K-text-image.env) | 3 x 300K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 x 262K | FP8 | DFlash2/7 | text+image |

以上四档使用双 RTX 2080 Ti 22 GiB NVLink 和 TP2，v0.3.5 吞吐待复测，预填充分块为 4,096 tokens。感谢 Discord 网友 `t_h_e_c_h_e_f` 和 B 站用户 **小田切十三** 提供此前的社区测试。 [社区测试](https://www.bilibili.com/opus/1278196741390204982)
