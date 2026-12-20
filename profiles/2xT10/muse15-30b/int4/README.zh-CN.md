# <img src="../../../../docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B INT4 · 2 × T10

Language: [English](README.md) | 简体中文

[返回 2 × T10 Profile](../../README.zh-CN.md)

官方 INT4 模型在 2 张 16 GiB T10 上使用 TP2。Humming 保留打包的语言权重与分组参数，使用 FP16 激活。按模型卡推荐，13 层全局注意力使用每组 32 个值的非对称 INT4 KV，39 层 2,048-token 滑窗注意力使用 FP16 KV。官方 DFlash2 草稿使用 FP16 KV，每步最多提议 7 个 token。 [模型卡](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [草稿模型](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

INT4 KV 单路和双路的显存 KV 预算分别为每卡 2,304 MiB 和 2,176 MiB。每张图最多 512 个图像 token。上下文上限含输入与生成。容量来自启动时的显存 KV 池和并发准入检查。吞吐使用下表的标准请求，输出质量另做抽样检查。

FP8 KV 档使用 v0.3.7 默认镜像实测，每卡固定 2,176 MiB KV，prefill 预算 1,024 token。该档通过了算术、Python、图形识别和读码检查。

| Profile | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [FP8 KV · 1 × 262,144](dflash7-fp8kv-1x262K-text-image.env) | 608,337 | 1 | 1,184 / 267.3 | 1,093 / 301.3 |
| [INT4 KV · 1 × 1,048,576](dflash7-int4kv-1x1048K-text-image.env) | 1,096,235 | 1 | 922 / 225.0 | 377 / 89.8 |
| [INT4 KV · 2 × 477,000](dflash7-int4kv-2x477K-text-image.env) | 969,958 | 1 | 915 / 229.2 | 375 / 90.4 |
| [INT4 KV · 2 × 477,000](dflash7-int4kv-2x477K-text-image.env) | 969,958 | 2 | 909 / 393.3 | 373 / 122.0 |

两个 INT4 KV 档都在 v0.3.7 通过了启动、图文和文本检查。上表 INT4 KV 吞吐来自此前 Muse 验证环境的 Launcher fast 模式测试。目标和草稿解码均使用 CUDA Graph。算术、Python 和图文测试通过。双路档分别识别了两张不同图片。长文单路档从 65,158 个输入 token 中找回了指定标记。

当前发布的 Profile 统一使用 DFlash2/7。上表吞吐保留为早期草稿长度设置下的历史数据，最新真实任务 DFlash2/7 对照已记录在 NVFP4 Profile 指南中。

测速关闭前缀缓存，使用独立前缀和高命中合成文本续写，单位为 tok/s。单路 4K/128 取三次中位数，32K/512 取一次长测。并发档各取三次中位数。并发 prefill 统计所有请求拿到首个 token 前的总输入吞吐，并发 decode 统计共同解码区间的总输出吞吐。区间两端各裁去 10%，每端最多 250 ms。
