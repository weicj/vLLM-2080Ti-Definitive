# Qwen4 35B-A3B · 4x2080Ti

Language: [English](README.md) | 简体中文

[返回 4x2080Ti 指南](../README.md)

[NVFP4 权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 草稿模型](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## 本页所有配置都需要 P2P

这些配置在四张卡上运行 TP4。若 Turing 机器的 NVLink 桥仅覆盖 0↔3 与 1↔2，
TP4 会跨越两个 PCIe 岛，因此进程需要四张卡之间的 peer access：

- 启用 BAR1 P2P 的内核模块（615.78.08 对应
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p`，并设置 `iommu=pt`、
  `pcie_acs_override`）。
- `NCCL_P2P_LEVEL=SYS`：原版 NVML 仍报告不支持 P2P，否则 NCCL 会退回 SHM
  （约 3.7 GB/s，而单条链路为约 25.8 GB/s）。
- `nvidia-smi topo -p2p r` 必须对所有组合显示 `OK`。

没有 peer access 时引擎根本无法启动：
`CUDART error: peer access is not supported between these two devices`。
这与模型和调优设置无关。若机器无法启用 P2P，请改用
[2x2080Ti](../2x2080Ti/qwen4-35b-a3b/README.md) 配置——它们位于单个 NVLink
桥内，无需 P2P。

## 配置

| 配置 | 上下文 | KV | 投机解码 | 并发 | 消息类型 |
|---|---:|---|---|---:|---|
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | 1 x 524K | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-2x950K-text-image.env](nvfp4/dflash2-fp8kv-2x950K-text-image.env) | 2 x 950K | FP8 | DFlash2/7 | 2 | text+image |
| [dflash2-fp8kv-3x650K-text-image.env](nvfp4/dflash2-fp8kv-3x650K-text-image.env) | 3 x 650K | FP8 | DFlash2/7 | 3 | text+image |
| [dflash2-fp8kv-4x490K-text-image.env](nvfp4/dflash2-fp8kv-4x490K-text-image.env) | 4 x 490K | FP8 | DFlash2/7 | 4 | text+image |

`nvfp4kv/` 目录另有 `1x1M`、`2x524K`、`2x1M` 三档：KV 使用 NVFP4，
必须以 `DECODE_CONTEXT_PARALLEL_SIZE=1` 运行，KV 池按
`MAX_MODEL_LEN × MAX_NUM_SEQS` 精确分配（`2x1M` 为 2,097,152 token），
是四卡上唯一能超过 1M 上下文的方式。代价是 DCP1 的 KV 容量低于 DCP2，
decode 也略低于 FP8 KV 档。FP8 权重提供 `1x524K`、`1x1M`、`2x700K`、
`3x470K`、`4x350K` 五档（见 [README](README.md)）。NVFP4 每卡组的 KV 多约 100 万 token，同并发下 decode
快 3.5–8 %；FP8 保留参考量化。

## 实测

见英文版表格。要点：`MAX_MODEL_LEN=524288` 与 131072 的吞吐几乎相同
（9,645 / 507 对比 9,603 / 508），而 `MAX_MODEL_LEN=1048576` 的 prefill
下降约 28 %（6,911 / 488）。除非确实需要 1M 上下文，否则优先选择 `1x524K`；
追求吞吐则选 `4x490K` / `4x350K`。
