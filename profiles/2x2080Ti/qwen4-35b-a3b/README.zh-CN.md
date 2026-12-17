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
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4/dflash2-nvfp4kv-1x1M-text-image.env) | **1 x 1M** | NVFP4 | DFlash2/7 | text+image |
| [dflash2-nvfp4kv-2x524K-text-image.env](nvfp4/dflash2-nvfp4kv-2x524K-text-image.env) | **2 x 524K** | NVFP4 | DFlash2/7 | text+image |

原有的 FP8 KV `1x1M` 配置继续作为无显示器双卡机器的默认项。在本机
v0.3.5-post8 容器双卡（`0,3`、PLE 位于 SSD、SM 频率锁定 1500 MHz）上实测：
启动 KV 为 1,132,630 token；4K/128 为 6,362 / 388.0，10K/400 为
5,816 / 387.5，32K/512 为 5,657 / 376.0。在 101,982、256,982、515,982 和
937,982 个提示 token 下均正确检索到植入的 vault code，prefill 为
5,315 / 4,599 / 3,327 / 1,789 tok/s。3,000 token 回答后的后续请求命中
11,520 个缓存 token，并返回正确的最后单词；重复发送 6,005 token 提示命中
4,608 个缓存 token。

NVFP4 KV 配置使用按需分配的 1,048,576 token 池。`1x1M`（1M 上下文的 1.00×）
4K/128 为 6,199 / 374.0，10K/400 为 6,526 / 371.0，32K/512 为 6,350 / 360.0。
`2x524K`（524,288 token 请求的 2.00×）4K/128 为 6,509 / 626.5，10K/400 为
6,207 / 622.0，32K/512 为 6,148 / 614.5。在 101,982、256,982、515,982 和
937,982 个提示 token 下均正确检索到植入的 vault code，prefill 为
5,715 / 4,915 / 3,506 / 1,842 tok/s。两个配置都在 `.env` 中显式设置
`DISABLE_PREFIX_CACHING=0`，因为 launcher 对 Qwen4 NVFP4 KV 默认关闭前缀缓存；
启用后重复发送 6,005 token 提示时，第二次命中 4,608 个缓存 token；3,000
token 回答后的后续请求命中 11,520 个缓存 token，并返回正确结果。这些路由
默认的 `--limit-mm-per-prompt {"image":4,...}` 也由 64 降为 4：实测 4 张图片
成功，5 张被拒绝并返回 `At most 4 image(s) may be provided in one prompt`。
可用 `MM_IMAGE_LIMIT` 或 `MM_LIMIT_JSON` 覆盖该上限。
