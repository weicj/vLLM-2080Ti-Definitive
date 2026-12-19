# <img src="../../../docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B INT4 · 4 × T10

Language: [English](README.md) | 简体中文

[返回 4 × T10 Profile](../README.zh-CN.md)

官方 INT4 模型在 4 张 16 GiB T10 上使用 TP4。Humming 保留打包的语言权重与分组参数，使用 FP16 激活。按模型卡推荐，13 层全局注意力使用每组 32 个值的非对称 INT4 KV，39 层 2,048-token 滑窗注意力使用 FP16 KV。官方 DFlash2 草稿使用 FP16 KV，每步最多提议 15 个 token。 [模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [草稿模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

双路和四路档均使用 92% 显存利用率，prefill chunk 分别为 4,096 和 3,072 token。每张图最多 1,024 个图像 token。上下文上限含输入与生成。容量来自启动时的显存 KV 池和并发准入检查。吞吐使用下表的标准请求，输出质量另做抽样检查。

| Profile | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [2 × 1,048,576](dflash15-int4kv-2x1048K-text-image.env) | 2,405,047 | 1 | 1,249 / 228.2 | 641 / 90.7 |
| [2 × 1,048,576](dflash15-int4kv-2x1048K-text-image.env) | 2,405,047 | 2 | 1,187 / 467.3 | 604 / 171.8 |
| [4 × 524,288](dflash15-int4kv-4x524K-text-image.env) | 2,346,246 | 1 | 1,234 / 219.2 | 641 / 91.1 |
| [4 × 524,288](dflash15-int4kv-4x524K-text-image.env) | 2,346,246 | 4 | 1,245 / 656.2 | 630 / 226.1 |

下面的 INT4-KV 数据来自此前的 Muse 验证运行时 和 Launcher fast 模式测试。目标和草稿解码均使用 CUDA Graph。算术、Python 和图文测试通过。双路和四路档分别同时识别了两张和四张不同图片。

测速关闭前缀缓存，使用独立前缀和高命中合成文本续写，单位为 tok/s。单路 4K/128 取三次中位数，32K/512 取一次长测。并发档各取三次中位数。并发 prefill 统计所有请求拿到首个 token 前的总输入吞吐，并发 decode 统计共同解码区间的总输出吞吐。区间两端各裁去 10%，每端最多 250 ms。
