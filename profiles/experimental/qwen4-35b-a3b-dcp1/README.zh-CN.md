# Qwen4 35B-A3B DCP1

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 4 x T10 16 GiB

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | 1 × 800,000 | 图文 | 821,447 | 6836.39 / 402.34 | 2529.02 / 354.39 |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | 2 × 375,000 | 图文 | 756,962 | 4705.48 / 644.75 | 3269.19 / 577.75 |
| [NVFP4](4xT10/nvfp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | 3 × 220,000 | 图文 | 684,545 | 3548.06 / 780.05 | 3290.12 / 760.24 |
| [FP8](4xT10/fp8/dflash2-fp8kv-1x220K-text-image-dcp1.env) | 1 × 220,000 | 图文 | 222,727 | 6956.47 / 379.00 | 2793.03 / 335.64 |

实测使用 4 × T10 16 GiB、同一 PCIe 交换芯片内 P2P，以及基于官方 vLLM v0.34.0 的 v0.3.5 候选运行时。各档均开启 DFlash2（n=7）、主模型 FP8 KV、草稿 FP16 KV、Marlin、内存 Engram 和 FULL decode CUDA Graph。Qwen4 各档均使用 4,096 token 分块。

按表中路数并行发起纯文本续写，每路使用完整的输入长度。4K/128 取三轮中位数，32K/512 测一轮。Prefill 用总输入 token 数除以从首个请求发出到所有请求收到首 token 的耗时，decode 统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认，吞吐测试最长为 32K 输入。

在单独的 FP8 DCP1 单路对照中，cghgoe 的 QSA 优化将 32K/512 的 prefill 从 2,848 提升到 5,322 tok/s。 [#279](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/279)
