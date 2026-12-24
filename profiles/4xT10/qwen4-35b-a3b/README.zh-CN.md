# Qwen4 35B-A3B · 4xT10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

## NVFP4 · DCP2

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 图文 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [NVFP4](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | 图文 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [NVFP4](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | 图文 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

实测使用 v0.3.5-post4，4 × T10 16 GiB 在同一 PCIe 交换芯片内通过 P2P 通信。各档使用 DFlash2 n=7、FP8 主 KV、FP16 草稿 KV、内存 Engram、FULL decode CUDA Graph 和 4,096 token 分块。NVFP4 双路允许单条请求使用整批预填充预算。NVFP4 四路使用静态 KV、0.96 显存利用率和每路 1,024 token 的并发预填充上限。

按表中路数并行发起纯文本续写，每路使用完整的输入长度。4K/128 取三轮中位数，32K/512 测一轮。单路采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐，decode 统计共同解码窗口内的总吞吐。上下文容量由启动时的 KV 池确认。

## FP8 · DCP2

以下各档使用静态 FP8 KV，显存利用率均为 0.96，双路及三路均允许单条请求使用整批预填充预算。

| Profile | 上下文 | 分块 | 启动 GPU KV tokens | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/dflash2-fp8kv-1x850K-text-image.env) | 1 × 850,000 | 4,096 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [FP8](fp8/dflash2-fp8kv-2x360K-text-image.env) | 2 × 360,000 | 4,096 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [FP8](fp8/dflash2-fp8kv-3x200K-text-image.env) | 3 × 200,000 | 4,096 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

850K 单路档在预热后测了一轮 102,400 输入、512 输出，达到 5,787.38 / 338.05 tok/s。三档均通过图像问答和标称并发的合成续写。此前 v0.3.5 的 FP8 单路档还通过了 849,872 输入与 128 输出的满窗口测试。

## NVFP4 · TP2 × PP2

各档采用 TP2 × PP2、22/18 解码层划分、NVFP4 权重、NVFP4 KV 与 MTP n=3，草稿权重来源为同目录下的 FP8 检查点（`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`，解析为 NVFP4 目标目录旁的 FP8 兄弟目录）。NVFP4 目标检查点自带的 MTP 权重为 BF16，负担很重，因此用 FP8 草稿在保持 NVFP4 KV 路线时恢复解码吞吐。每个流水线阶段各含 5 层全注意力。Fast 模式为 TP2 × PP2 启用 SM75 tuned QSA/GDN/PCIe 内核，但不启用运行时限定为 PP1 的 HC sequence parallelism。3 × 1M 与 4 × 800K 档显存利用率为 0.94；8 × 400K 档使用 0.95，否则 CUDA Graph 与八路开销会使 KV 池不足以容纳 8 × 400K。分块为 4,096 token，图像处理器限制为 50,176 像素，各档均支持图文输入。实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`，4 × T10 16 GiB 位于同一 PCIe 交换芯片内。

| Profile | 上下文 | 启动 GPU KV tokens | 启动显存 MiB (PP0/PP1) | 启动差 | 峰值显存 MiB (PP0/PP1) | 峰值差 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | 3 × 1,048,576 | 3,489,048 | 15155 / 15075 | 0.53% | 15771 / 15927 | 1.03% | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | 4 × 800,000 | 3,436,132 | 15155 / 15081 | 0.49% | 15787 / 15789 | 0.04% | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [NVFP4](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | 8 × 400,000 | 3,211,483 | 15329 / 15239 | 0.59% | 15929 / 15807 | 0.77% | 6212.18 / 612.58 | 6534.90 / 217.03 |

三档均通过启动 smoke、图像问答、预热及 4K/128、32K/512 合成续写。启动 NVFP4 KV 池容量为 3.21M–3.49M tokens，可覆盖 3 × 1M、4 × 800K 与 8 × 400K；KV 池已支持超过三路 1M 并发，因此不提供会浪费并发的 1 × 1M 档，也不提供超出容量的 4 × 1M 档。启动与峰值显存 MiB 为各流水线阶段内 TP rank 的最大 nvidia-smi 读数，差值为四张卡之间的极差。四卡启动与峰值最大差保持在 3% 以内（启动 0.49%–0.59%，峰值 0.04%–1.03%）。Fast 模式运行 tuned SM75 QSA/GDN/PCIe 内核路线；长 prompt 的多 chunk 可在排队的 chunk 之间重叠 PP0 与 PP1 工作，而单个 4K chunk 没有跨阶段 overlap，且 PP2 仍不能启用 HC sequence parallelism。

NVFP4 权重 + NVFP4 KV 的 DFlash2 候选经实测后未发布：3 × 1M 候选 KV 容量不足（2,868,163 < 3,145,728）；2 × 1M 候选通过了 KV 与续写测试，但四卡启动显存差 5.35%、峰值差 5.75%，超过 3% 限制，原因是 DFlash2 草稿 KV 与目标 embedding 副本位于 PP1。

## FP8 · TP2 × PP2

各档采用 TP2 × PP2、21/19 解码层划分、FP8 权重、静态 FP8 KV 与 MTP n=3，草稿使用 FP8 检查点自带的 MTP 权重。每个流水线阶段各含 5 层全注意力。Fast 模式为 TP2 × PP2 启用 SM75 tuned QSA/GDN/PCIe 内核，但不启用运行时限定为 PP1 的 HC sequence parallelism。显存利用率为 0.94，分块为 4,096 token；四路档改为 1,024 token 分块，使四卡峰值显存差保持在 3% 以内，并让四路并发的 KV 池保持足够容量。图像处理器限制为 50,176 像素，各档均支持图文输入。实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`，4 × T10 16 GiB 位于同一 PCIe 交换芯片内。

| Profile | 上下文 | 启动 GPU KV tokens | 启动显存 MiB (PP0/PP1) | 启动差 | 峰值显存 MiB (PP0/PP1) | 峰值差 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,159,947 | 14841 / 15155 | 2.19% | 15451 / 15879 | 2.81% | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | 2 × 560,000 | 1,120,000 | 14821 / 15157 | 2.22% | 15431 / 15783 | 2.23% | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [FP8](fp8/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | 4 × 280,000 | 1,206,301 | 15195 / 15467 | 1.77% | 15319 / 15619 | 1.93% | 4961.51 / 379.67 | 4782.26 / 367.61 |

三档均通过启动 smoke、标称并发的图像问答、预热及 4K/128、32K/512 合成续写。启动 FP8 KV 池容量为 1.12M–1.21M tokens，可覆盖 1 × 1M、2 × 560K 与 4 × 280K。MTP 及其草稿 KV 使 FP8 KV 池低于 1.5M 档，早先的 2 × 750K 与 4 × 320K 在启用 MTP 后无法容纳，因此相应缩减上下文。启动与峰值显存 MiB 为各流水线阶段内 TP rank 的最大 nvidia-smi 读数，差值为四张卡之间的极差。四卡启动与峰值最大差保持在 3% 以内（启动 1.77%–2.22%，峰值 1.93%–2.81%）。4 × 280K 档使用 1,024 token 分块；2,048 token 分块时 tuned 峰值差升至 3.10%，超过 3% 限制，而 1,024 token 分块将其降到 1.93%，并把 KV 池提高到 1.21M tokens。Fast 模式运行 tuned SM75 QSA/GDN/PCIe 内核路线，不启用 HC sequence parallelism；单个 4K chunk 没有跨阶段 overlap，长 prompt 的多 chunk 可以在排队 chunk 之间重叠 PP0 与 PP1 工作。

## FP8 · TP2 × PP2 · DFlash2 增量档

这些增量档保留 FP8 权重与 FP8 KV 路线、21/19 层划分、50,176 像素图像限制和图文输入，但解码改用 DFlash2 n=7，草稿路径为 `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2`（同父目录下的草稿目录）。DFlash2 在 TP2 × PP2 上需要运行时补丁 `docker/sm75/qwen4/dflash2-pp2.patch`，由 `docker/sm75/Dockerfile` 应用；实测使用 v0.3.7-post3 镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0` 叠加该补丁。Fast 模式为 TP2 × PP2 启用 SM75 tuned QSA/GDN/PCIe 内核，但不启用 HC sequence parallelism。显存利用率为 0.94，分块为 2,048 token，避免 4,096 token 分块时的长预填充激活 OOM。21/19 划分把辅助捕获拆成 PP0 前缀（第 20 层）和 PP1 后缀（24、28、32、36 层），每个流水线阶段仍各含 5 层全注意力。

| Profile | 上下文 | 启动 GPU KV tokens | 启动显存 MiB (PP0/PP1) | 启动差 | 峰值显存 MiB (PP0/PP1) | 峰值差 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FP8](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 1,296,922 | 15339 / 15113 | 1.47% | 15601 / 15507 | 0.60% | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [FP8](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | 2 × 560,000 | 1,211,347 | 15341 / 15139 | 1.32% | 15619 / 15515 | 0.67% | 5856.02 / 517.70 | 4927.13 / 508.04 |

两档均通过启动 smoke、图像问答、预热及 4K/128、32K/512 合成续写。启动 FP8 KV 池容量为 1.21M–1.30M tokens，可覆盖 1 × 1M 与 2 × 560K。4 × 280K DFlash2 尝试因四路 CUDA Graph 开销导致 KV 容量不足（1,006,250 < 1,120,000），未发布。四卡启动与峰值最大差保持在 3% 以内（启动 1.32%–1.47%，峰值 0.60%–0.67%）。DFlash2 提升了解码吞吐；启用 tuned 内核后预填充吞吐也大幅提升，长 prompt 的多 chunk 可以在排队 chunk 之间重叠 PP0 与 PP1 工作。

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md) · [循环](../../experimental/qwen4-35b-a3b-loop/README.zh-CN.md)
