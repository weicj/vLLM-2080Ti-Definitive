# Qwen4 35B-A3B · 2x2080Ti

Language: [English](README.md) | 简体中文

[返回配置指南](../README.md)

[NVFP4 权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

两张卡位于同一条 NVLink 桥（`0↔3` 或 `1↔2`），因此这些配置在单个岛内运行 TP2，
**不需要 P2P**。适用于：四卡机器仍使用原版内核模块、只装了 两张卡、或希望在
四卡机器上运行两个独立引擎的场景。

下表的上下文标签基于单对 2080 Ti 的实测 KV 容量（`MAX_MODEL_LEN=524288`、
`GPU_UTIL=0.95` 时为 886,523 token），不再沿用 T10 的阶梯。此前本页提供的
`1x1M`、`2x524K`、`4x262K` 需要 1,048,576 个 KV token，比单对可用容量多 18 %，
实际无法启动。

| 配置 | 上下文 | KV | 投机解码 | 并发 | 消息类型 |
|---|---:|---|---|---:|---|
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | 1 x 524K | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-2x262K-text-image.env](nvfp4/dflash2-fp8kv-2x262K-text-image.env) | 2 x 262K | FP8 | DFlash2/7 | 2 | text+image |
| [dflash2-fp8kv-3x175K-text-image.env](nvfp4/dflash2-fp8kv-3x175K-text-image.env) | 3 x 175K | FP8 | DFlash2/7 | 3 | text+image |
| [dflash2-fp8kv-4x131K-text-image.env](nvfp4/dflash2-fp8kv-4x131K-text-image.env) | 4 x 131K | FP8 | DFlash2/7 | 4 | text+image |

## 实测

2x RTX 2080 Ti 22 GB 单条 NVLink 桥，驱动 615.78.08，解锁生效，频率
1500–2145 MHz，利用率 0.95，TP2 使用默认 `DECODE_CONTEXT_PARALLEL_SIZE=1`。
提示长度 4K / 10K / 32K，生成 128 / 400 / 512 token，温度 0，DFlash2 k=7。
数值为 prefill / decode token/s，并发大于 1 时为聚合值。

| 配置 | 4K/128 | 10K/400 | 32K/512 |
|---|---|---|---|
| 1x524K | 6,641 / 438 | 6,162 / 434 | 5,846 / 421 |
| 2x262K | 6,492 / 756 | 6,070 / 749 | 5,840 / 732 |
| 3x175K | 6,433 / 988 | 6,022 / 966 | 5,786 / 936 |
| 4x131K | 6,382 / 831 | 5,977 / 780 | 5,756 / 771 |

两卡上聚合 decode 约为 990 token/s 上限。此处 `VLLM_QWEN4_SM75_TUNING`
带来 +11 % prefill / +6 % decode（6,688 / 440 · 6,203 / 437 · 5,854 / 426
对比 6,033 / 416 · 5,714 / 415 · 5,527 / 403），并且需要 sm75 multicast 保护
补丁：完全无 peer access 的机器在 QSA 直连 DCP 工作区 rendezvous 处也会失败。

在四卡机器上每对 NVLink 各跑一个此类引擎，并发各为 3 时可达到约
1,990 token/s 聚合 decode，约为单个 TP4 引擎的两倍。
参见 [4x2080Ti](../../4x2080Ti/qwen4-35b-a3b/README.md#throughput)。
