<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-def-title.png)

语言：[English](README.md) | 简体中文

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla
T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。

这个硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher
profile 和验证资料。它基于上游 vLLM。再发布派生版本时必须保留上游许可证、上游署名以及
`github.com/weicj` 的项目署名。

欢迎在 [Discord 交流群](https://discord.gg/VFqVVySdMS) 分享使用体验、提出功能请求，
以及交流部署和运行问题。

当前版本为 **v0.3.8**。默认镜像基于官方 vLLM 0.34.0 镜像，使用 CUDA 13.0。[镜像版本与 digest](PROJECT_RELEASE.env)

0.3.x 分支起，使用 Docker 部署。需要宿主机原生构建的用户可使用 [0.2.x 发行版](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3)。

版本记录：[CHANGELOG.md](CHANGELOG.md)

## 💡 主要支持架构

本项目的运行时覆盖 NVIDIA Turing（SM75，CUDA 计算能力 7.5）全系列显卡。
可按单卡显存和卡数选用已有实测的 Profile 作为起点。

- **单卡 16 GiB** 包括 Tesla T10、Tesla T4 和 Quadro RTX 5000。支持 `2x16G`、`4x16G` 和 `8x16G` 三种容量；按模型组织的路线见 [Profile 指南](profiles/README.zh-CN.md)。
- **单卡 24 GiB** 包括 TITAN RTX、Quadro RTX 6000 和 24 GiB 版 Tesla T40。双卡 2080 Ti 22 GiB 的容量名为 `2x22G`，见 [Profile 指南](profiles/README.zh-CN.md)。

| 指标 | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| 张量并行 | TP2 | TP2 | TP4 |
| CUDA 核心总数 | 8,704 | 7,168 | 14,336 |
| Tensor Core 总数 | 1,088 | 896 | 1,792 |
| 理论稠密 FP16 Tensor 算力 | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| 总显存 | 44 GiB | 32 GiB | 64 GiB |
| 总显存带宽（理论） | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Ring All-Reduce 理论累计带宽 | 100 GB/s（NVLink NV2） | 31.5 GB/s（PCIe 3.0 x16 P2P） | 63.0 GB/s（PCIe 3.0 x16 P2P） |
| Qwen3.8-27B 每解码 token 的总归约流量 | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| 每 token 的链路传输时间下限 | 26.2 µs | 83.2 µs | 124.8 µs |
| 每 token 的 FP16 归约加法时间下限 | 23 ns | 29 ns | 43 ns |
| 推荐配置 | [Profile 指南](profiles/README.zh-CN.md) | [Profile 指南](profiles/README.zh-CN.md) | [Profile 指南](profiles/README.zh-CN.md) |

## 🧠 支持模型

### <img src="docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

**v0.3.8 · 2026-12-26 · 2 × / 4 × T10 · 自动 KV**

- **2 × T10 NVFP4** · 多模态（`text+image`）档移除 `KV_CACHE_MIB` 并使用自动 KV 分配：NVFP4 KV 支持 1 × 1M、2 × 750K、4 × 375K 和 8 × 170K，FP8 KV 支持 1 × 900K。
- **4 × T10 NVFP4** · 多模态自动 KV 档：TP2 × PP2 支持 4 × 1M 和 8 × 512K；TP4 支持 2 × 1M、4 × 512K 和 8 × 256K。
- **4 × T10 FP8** · 多模态档：TP2 × PP2 支持 1 × 1M 和 2 × 560K；TP4 支持 1 × 1M。自动 KV 取代原先固定的 FP8 KV 预算。
- **INT4 与 INT8** · INT4 档使用自动 KV 分配和 FlashInfer 暂存 prefill；INT8 Coder393 档使用 Humming W8A8 引擎并在 v0.3.8 上复测：TP4 1 × 262K 保留每卡 1,408 MiB 固定 KV 预算，TP2 × PP2 采用 31/21 层分区、自动 KV 分配和 2 × 750K 上下文（需要仓库 Dockerfile 中的 Humming epilogue 修复）。

<details>
<summary>展开测速数据</summary>

| Hardware | Weights | Target KV | Input | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **1 × 1,048,576** | 1 | 1,109 / 191 | 1,080 / 192 | — |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **2 × 750,000** | 2 | 1,037 / 193 | 1,002 / 192 | 363 |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **4 × 375,000** | 4 | 1,024 / 192 | 1,013 / 194 | 582 |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **8 × 170,000** | 8 | 1,058 / 191 | 1,011 / 191 | 793 |
| 2 × T10 | NVFP4 | FP8 | text+image | **1 × 900,000** | 1 | 1,092 / 192 | 1,104 / 192 | — |
| 2 × T10 | INT4 (W4A8) | INT4 group32 | text+image | **1 × 1,048,576** | 1 | 2,290 / 182 | 2,473 / 183 | — |
| 2 × T10 | INT4 (W4A8) | INT4 group32 | text+image | **2 × 650,000** | 2 | 2,338 / 178 | 2,475 / 180 | 315 |
| 4 × T10 · TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | **1 × 1,048,576** | 1 | 1,280 / 109 | 1,700 / 110 | — |
| 4 × T10 · TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | **2 × 560,000** | 2 | 1,337 / 110 | 1,672 / 110 | 201 |
| 4 × T10 · TP4 | FP8 (W8A16) | FP8 | text+image | **1 × 1,048,576** | 1 | 1,154 / 150 | 1,244 / 155 | — |
| 4 × T10 · TP2 × PP2 | INT8 (W8A8) | FP8 | text+image | **2 × 750,000** | 2 | 1,576 / 110 | 2,188 / 110 | 188 |
| 4 × T10 · TP4 | INT8 (W8A8) | FP8 | text+image | **1 × 262,144** | 1 | 1,278 / 151 | 1,475 / 153 | — |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **2 × 1,048,576** | 2 | 1,229 / 197 | 1,366 / 197 | 347 |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **4 × 512,000** | 4 | 1,282 / 198 | 1,354 / 201 | 572 |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **8 × 256,000** | 8 | 1,271 / 194 | 1,353 / 202 | 826 |
| 4 × T10 · TP2 × PP2 | NVFP4 | NVFP4 | text+image | **4 × 1,048,576** | 4 | 1,439 / 163 | 1,716 / 166 | 503 |
| 4 × T10 · TP2 × PP2 | NVFP4 | NVFP4 | text+image | **8 × 512,000** | 8 | 1,530 / 164 | 1,766 / 166 | 721 |

· **运行时** · 测速使用 Launcher fast 模式和解码 CUDA Graph。NVFP4/FP8/INT4/INT8 行使用 `vllm-2080ti:0.3.8-vllm0.34.0`；仓库 Dockerfile 应用 `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`，并安装通用 `vllm_sm75_wint8` 后端（`docker/sm75/runtime/w_int8/`）。NVFP4 使用 Humming W4A16/W4A4，FP8 权重在 SM75 上使用 Marlin W8A16，INT4 使用 Humming W4A8 和融合 RMSNorm（Muse fractional-Q4 保留 `libw4a8.so` 快速路径），INT8 将符合条件的 SM75 compressed-tensors W8A8 层分发到通用后端并以 Humming W8A8 作为回退（`VLLM_SM75_WINT8_LINEAR=auto`，设为 `off` 强制 Humming）。表中保留 v0.3.8 Humming 基线数值；通用后端对比与 Muse INT4 测试镜像回归见[测速记录](docs/muse-glimmer-benchmarks.zh-CN.md#sm75-通用-w8a8w4a8-后端对比)。各档的实测版本、调度参数和数据来源见 [Muse 测速记录](docs/muse-glimmer-benchmarks.zh-CN.md)。

· **KV 与输入** · v0.3.8 的所有 Muse 档都支持图文输入。Muse 视觉 MLP 在 TP rank 间做张量并行分片；低显存的 2 × T10 和 FP8 TP4 档设置 `SKIP_MM_PROFILING=1` 以跳过多模态 profiling 峰值，同时推理时仍启用视觉塔。2 × T10 在并发档位间共享 1,048,576 个原生位置，因此单路最高 1 × 1M，多路档位为 2 × 750K、4 × 375K 和 8 × 170K。图像通过 `MM_PROCESSOR_KWARGS` 限制为最多 512 token。自动 KV 分配在 TP2 × PP2 流水线上可能超过其报告的 fit（每级 0.15–0.49 GiB），8 路 profile 还需要为 CUDA Graph 捕获留出额外空间。因此所有 TP2 × PP2 自动 KV profile 使用 `GPU_UTIL=0.92`，其中 8 × 512K 使用 `0.90`，INT8 2 × 750K 使用 `0.91`；2 × T10 8 × 170K 使用 `0.93`，FP8 TP4 1 × 1M 使用 `0.92`，4 × T10 TP4 NVFP4 档使用 `0.90` 为 DFlash2 Graph 捕获留出余量，其余自动 KV 档使用 `0.94`。INT8 TP2 × PP2 使用 31/21 层分区和自动 KV 分配（`GPU_UTIL=0.91`），每级加载 10.57/10.65 GiB，KV 池 3.18 GiB；INT8 TP4 保留每卡 1,408 MiB 固定 KV 预算（`GPU_UTIL=0.94`）。INT4 的全局 attention 使用 group32 INT4 KV，滑窗层使用 FP16 KV，符合条件的 prefill 会使用 FlashInfer 暂存。

· **投机解码** · 每个档位使用配套的 DFlash2 草稿模型，每步最多 7 个草稿 token，草稿 KV 为 FP16。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。4K/128 取三次顺序测试的中位数，32K/512 为单次测试，两者都是单路；最后一列为按 profile 并发数发送 128 输入 / 8,096 输出请求时的 N 路并发解码。测试使用合成续写并关闭前缀缓存；各档调度参数和完整口径见 [Muse 测速参考](docs/muse-glimmer-benchmarks.zh-CN.md)。 [Muse-Glimmer Profile](profiles/muse15-30b/README.zh-CN.md)

**模型卡** · [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [Firworks FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [Coder393 INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

</details>

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>展开测速数据</summary>

| KV 精度 | KV 放置 | 消息类型 | 解码方式 | 上下文 | 测速并发 | 4K/128 | 32K/512 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NVFP4 | 显存 | 纯文本 | 自回归 | **1 x 368K** | 1 | 3281 / 34.6 | 4971 / 33.5 |
| NVFP4 | 显存 | 纯文本 | 自回归 | **2 x 180K** | 1 | 3343 / 35.1 | 4997 / 33.9 |
| NVFP4 | 显存 | 纯文本 | 自回归 | **2 x 180K** | 2 | 3808 / 69.9 | 3454 / 67.5 |
| NVFP4 | 显存 | 纯文本 | MTP/3 | **1 x 210K** | 1 | 3315 / 76.0 | 5034 / 50.0 |
| NVFP4 | 显存 | 图文 | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| FP8 | 显存 | 图文 | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| FP8 | 主存 | 图文 | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| FP8 | 主存 | 图文 | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

· **运行时** · 测速使用本仓库 v0.3.6 定义的 NemoChonk 专用运行时，其中包含本 fork 集成的 Humming、FlashQLA、FlashInfer 和 FULL_AND_PIECEWISE CUDA Graph。1 × 368K 显存 KV 档和 2 × 500K 主存 KV 档为实验配置。 [测试环境与数据来源](profiles/nemochonk-nano/README.zh-CN.md)

· **KV 与输入** · 六个 profile 包含五个显存 KV 档和一个锁页主存 KV 档。测速请求为纯文本，另行验证文本和图文质量。

· **投机解码** · MTP/3 启用三 token 投机解码，草稿 attention KV 使用 FP16。自回归档关闭投机解码。测试采用高接受率合成续写，真实任务的解码速度取决于接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。并发 prefill 统计到所有请求收到首 token 时的总输入吞吐，decode 统计共同解码窗口内的总吞吐。[Profile 与测试口径](profiles/nemochonk-nano/README.zh-CN.md)

**模型卡** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) |
| 2 x T10 16G | INT4 | **1 x 420K** | 1 | 5396 / 363 | 4237 / 356 |
| 2 x T10 16G | _NVFP4_<sup>&#42;</sup> | **1 x 208K** | 1 | 5334 / 312 | 4683 / 307 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 6739 / 364 | 5758 / 357 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 5377 / 630 | 4842 / 623 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 4591 / 790 | 4091 / 676 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup>（TP2 × PP2，MTP3 + FP8 草稿） | **3 x 1M** | 3 | 4597 / 303 | 5708 / 298 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup>（TP2 × PP2，MTP3 + FP8 草稿） | **4 x 800K** | 4 | 5137 / 375 | 6010 / 367 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup>（TP2 × PP2，MTP3 + FP8 草稿） | **8 x 400K** | 8 | 6212 / 613 | 6535 / 217 |
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |
| 4 x T10 16G | FP8（TP2 × PP2，MTP3） | **1 x 1M** | 1 | 4762 / 138 | 6682 / 135 |
| 4 x T10 16G | FP8（TP2 × PP2，MTP3） | **2 x 560K** | 2 | 6174 / 210 | 4871 / 206 |
| 4 x T10 16G | FP8（TP2 × PP2，MTP3） | **4 x 280K** | 4 | 4962 / 380 | 4782 / 368 |
| 4 x T10 16G | FP8（TP2 × PP2，DFlash2 增量档） | **1 x 1M** | 1 | 5964 / 300 | 7233 / 292 |
| 4 x T10 16G | FP8（TP2 × PP2，DFlash2 增量档） | **2 x 560K** | 2 | 5856 / 518 | 4927 / 508 |

· **测试版本** · T10 的 DCP2 档使用 v0.3.5-post4；TP2 × PP2 档使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`，fast 模式启用 SM75 QSA/GDN/PCIe tuning 但不启用运行时限定为 PP1 的 HC sequence parallelism；FP8 DFlash2 增量档还叠加了 `docker/sm75/patches/qwen4/dflash2-pp2.patch`。双 2080 Ti 社区实测使用 v0.3.5-post4。

· **KV 与输入** · \* 标记 NVFP4 权重搭配 NVFP4 KV 的档位；NVFP4 TP2 × PP2 档的 MTP 草稿从旁边的 FP8 检查点加载，目标 KV 仍为 NVFP4。FP8 TP2 × PP2 档使用 FP8 权重和 FP8 KV；MTP 使用检查点自带的 MTP 权重，DFlash2 增量档使用 DFlash2 n=7 与 FP16 草稿 KV。其余档使用 FP8 KV，包括 NVFP4 权重的 DCP2 档。各档均开启图文，TP2 × PP2 档图像处理器限制为 50,176 像素；测速请求为纯文本。

· **投机解码** · DCP2 档开启 DFlash2 投机解码（`n=7`），采用草稿高接受率的合成续写；TP2 × PP2 的 MTP 档采用三个草稿 token：FP8 档使用检查点自带的 MTP 权重与 21/19 划分；NVFP4 权重 + NVFP4 KV 档使用 FP8 检查点的 MTP 草稿与 22/18 划分。NVFP4 MTP 档覆盖 3 × 1M、4 × 800K、8 × 400K（八路档显存利用率 0.95 以容纳 3.2M KV tokens）；FP8 MTP 档覆盖 1 × 1M、2 × 560K、4 × 280K（四路档采用 1,024 token 分块使 tuned 峰值差保持在 3% 内）。FP8 + FP8 KV 的 DFlash2 增量档覆盖 1 × 1M、2 × 560K，并需要 PP2 运行时补丁；4 × 280K DFlash2 因 KV 准入不足未发布，NVFP4 + NVFP4 KV DFlash2 候选因 3 × 1M 容量不足及 2 × 1M 四卡显存差超过 3% 而未发布。MTP 提升了自回归解码吞吐，tuned 内核也大幅提升了预填充吞吐；分块预算为 4,096 token 时，单个 4K prompt 没有跨阶段重叠。预算为 2,048 或 1,024 token 时，同一 prompt 分为两块或四块，PP0 与 PP1 可同时处理不同的排队分块。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。T10 每路按表头的输入和输出 token 数测试，单路采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐，decode 统计共同解码窗口内的总吞吐。

· **显存均衡** · TP2 × PP2 档采用均衡的 21/19 或 22/18 解码层划分，四卡启动与峰值显存最大差均在 3% 以内（精确读数与 KV 容量见 Qwen4 profile README）。

**模型卡** · [AutoRound INT4](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

· **运行时** · 双 2080 Ti 使用 v0.2.1，四卡 T10 使用 v0.3.0。

· **KV 与输入** · 四卡 FP8 权重的 1 × 262K 和 1 × 240K 档使用 FP16 KV，NVFP4 权重的 4 × 220K 档使用 TQK8V4 KV，其余使用 FP8 KV。双 2080 Ti 档和四卡 1 × 240K 档开启图文，其余为纯文本档。各档均用纯文本请求测速。

· **投机解码** · 开启 DFlash2 投机解码（`n=7`），采用草稿高接受率的合成续写。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [Unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **运行时** · 实验档测速使用 v0.3.5-post2，开启 SM75 GDN 和分页 QSA 优化，关闭 Prefix Cache。 [复测配置](profiles/qwen38-flash-next/README.zh-CN.md)

· **KV 与输入** · 使用 FP8 KV，开启图文，测速请求为纯文本。

· **投机解码** · 开启 DFlash2 投机解码（`n=7`），采用草稿高接受率的合成续写。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [NVIDIA NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

</details>

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>展开测速数据</summary>

| 硬件 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

· **运行时** · 使用 v0.3.0。

· **KV 与输入** · 使用 FP8 KV。双 T10 的 2 × 176K 为纯文本档，其余档位开启图文，测速时每条请求包含一张图片。

· **投机解码** · 表中开启 DFlash2 投机解码（`n=7`），采用草稿高接受率的合成续写。Profile 指南中的 DSpark 测试也使用高接受率续写。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 草稿](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

</details>

## 🧪 实验性功能

### GGUF

在 SM75 显卡上用 vLLM 运行 Qwen3.8 Flash Next 和 DeepSeek V4.1 Flash 1017 Coder 的低比特 GGUF 权重，评估有限显存下的可用上下文和吞吐。 [Qwen3.8 Flash Next 指南](profiles/qwen38-flash-next/README.zh-CN.md) · [DeepSeek V4.1 Flash 1017 Coder 指南](profiles/deepseek-v41-flash-1017/README.zh-CN.md)

### 激活引导

通过 `vllm_xargs` 为 Muse-Glimmer、Qwen4Exp 和 NemoChonk 按请求选择控制向量，支持 GGUF/NPY/PT 向量加载、CUDA Graph 安全缓冲区、前缀缓存隔离，以及拒绝方向采集与拟合工具。 [激活引导指南](docs/activation-steering.zh-CN.md) · [Issue #335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335)

### Qwen4-35B-A3B 实验性功能

- **MoE Top-K 与 Token Alpha**。可在 Launcher 中调整路由专家数，测试不同专家数和 Token Alpha 校准的效果。 [配置、吞吐与质量实测](docs/qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md#实验性路由专家数量)
- **循环模式**用同一套 Qwen4 权重执行三轮前向，评估输出质量是否改善，以及对吞吐和 KV 显存占用的影响。 [循环配置与实测](profiles/qwen4-35b-a3b/README.zh-CN.md)
- **DCP1** 在四张 T10 上停用解码上下文分片，对照 DCP2，评估解码速度与上下文容量的取舍。 [DCP1 配置与实测](profiles/qwen4-35b-a3b/README.zh-CN.md)
- **DSpine2** 为四张 T10 的 FP8 路线加入 Tencent Qwen4-35B-A3B-DSpine2-b8 草稿模型。同一基准下，Python 与中文散文的每步接受长度高于 DFlash2，但 decode 吞吐仍低于 DFlash2，属于实验性支持。 [DSpine2 对比](docs/qwen4-35b-a3b-4xt10-experiments.zh-CN.md)

## 🚀 构建与启动

克隆仓库。

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### 构建

在仓库根目录执行默认构建。需要 Linux x86-64、Docker、BuildKit 和 Buildx。

```bash
./build.sh
```

使用 NemoChonk 时，执行 `./build.sh --with-nemochonk` 构建专用镜像。

已发布且镜像构建成功的版本可从 GHCR 拉取默认镜像。开发工作区和带本地补丁的版本请在本地构建。

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

如需通过 Docker Hub 镜像站拉取底座，在构建命令前加 `VLLM_DOCKER_MIRROR=docker.m.daocloud.io`。镜像站需提供对应的 digest。GitHub 源码和 Python 包仍从各自来源下载。

### 启动

Launcher 是运行时参数编排器，不只是一个 TUI。它根据模型和 Profile 选择镜像、KV 路线、投机解码和必要的兼容参数，同时负责 GPU/DP/TP/PP、网络范围、健康检查、smoke 测试和服务停止。既可以交互式启动，也可以用命令行非交互式启动。

```bash
./launcher.sh
```

交互式 TTY 启动现在默认进入支持鼠标的中英双语 **Launcher 控制台**：模型与分层路线
Profile 浏览器（支持“显示全部”切换）、GPU 选择与 DP/TP/PP 并行布局、自适应终端的实时监控（服务会话整体峰值与实时进行中请求行）、多并发对话窗口、侧栏多实例切换与实例详情
（实例网关与仅属于该实例的 GPU/CPU/内存占用）、独立“系统”工作区中可设置的运行时/日志/缓存目录与外观/语言偏好、帮助（详细 Launcher 操作指南）与关于（项目/作者/运行时信息）页面、可调思考模式与温度的性能测试工作区（勾选测试集，按模型提供允许的思考档、正文与思考链解码分开统计，标准单会话 4K/128 与 32K/512 复读、服务允许 2 路以上并发时的 4Kpp/4Ktg 共同复读、带警告确认的 16K–1M 长文稳定性 256 token 档位列及满上下文档位，以及代码/科学计算/英文科幻小说/中文武侠小说真实任务（选用高接受率的可预测题型），测试完成显示正文解码柱状图与下方从左到右的 prefill/decode 柱状图并标注引擎单步时间、投机草稿接受率与思考链速度，可生成详细文本报告）、更新与 JIT 缓存管理（按 SHA 删除/清空/绑定/复用配置）、
启动时自动检查更新并优先展示更新说明、11 套配色主题（默认 `dark`，另有纯 ANSI 16 色 `tty` 主题），以及完整的纯键盘操作流程。控制台默认以实时指标
（`DISABLE_LOG_STATS=0`）启动服务，保证速度显示可用；如需与已验证基准路线保持
一致，可在“设置 → 服务”中关闭。数字经典菜单使用 `./launcher.sh --classic`，脚本中强制
进入控制台可用 `./launcher.sh --console`。

[Launcher 控制台](docs/launcher-console.zh-CN.md) · [经典交互式说明](docs/interactive-launch.zh-CN.md) · [非交互启动说明](docs/non-interactive-launch.zh-CN.md) · [CLI 监控台](docs/launcher-monitor.zh-CN.md)

![Launcher 控制台首页工作区](docs/assets/launcher-console-home.zh-CN.png)

**监控**工作区模拟预览：4 路并发 Muse NVFP4 解码速度（示意数值，非实测截图）：

![Launcher 控制台监控工作区四路并发模拟预览](docs/assets/launcher-console-monitor.zh-CN.png)

在经典菜单按 `M`，或运行 `./launcher.sh --monitor`，可打开只读 CLI 监控台。
它显示每条运行中路线实时的 prefill/decode 吞吐、填充式多行波形、根据 `/metrics`
计数器差值重建的最近已完成请求、按槽位的上下文进度与 p/d 速度、KV/Prefix Cache
统计与延迟指标。启动服务时使用
`DISABLE_LOG_STATS=0`（或 `--set DISABLE_LOG_STATS=0`）即可暴露实时指标。

启动双卡 Muse NVFP4 时，可在一条命令中传入模型路径、Profile 和 GPU 拓扑，直接非交互启动。

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 MODE=fast \
NON_INTERACTIVE=1 ./launcher.sh
```

### 更新

`./update.sh` 对 Git 工作树的跟踪分支执行快进更新，归档安装则检查稳定的 0.3.x Release。脚本保留本地缓存、虚拟环境、日志和 `profiles/local`。`./update.sh --check [--json]` 只检查并输出本地/远程版本、Git 状态以及 GitHub Release 的名称/说明/链接；`--yes`、`--build`、`--no-build`、`--help` 支持非交互使用。控制台默认在启动时自动检查一次（在“系统 → 更新”按 `A` 可开关），发现新版本先展示更新说明再询问是否更新，并以流式日志运行同一流程。使用 NemoChonk 时，更新后执行 `./build.sh --with-nemochonk`。使用 GHCR 时，更新后重新拉取对应版本。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。

有多个权重版本的 Qwen 和 Muse 模型使用 `profiles/<硬件>/<模型>/<权重>/`。
启动模式默认为 `MODE=fast`，可以由 launcher 或 profile 显式设置。

可用模式：

- `normal`：稳定的日常部署模式。
- `fast`：用于已验证路线的更高性能模式，也是默认模式。
- `aggressive`：性能最高，但质量风险也最高。
- `safe`：用于排障和兼容性的保守回退模式。

Profile 只选择路线参数。GPU、端口、target 与 draft 模型路径、chat template 和
reasoning 默认值由 launcher 统一管理。

## 🛠️ 目标硬件

- 两张经 NVLink 连接的 RTX 2080 Ti 22 GB
- 两张通过 PCIe 连接的 16 GiB Tesla T10（TP=2 Profile）
- 四张通过 PCIe 连接的 16 GiB Tesla T10（TP=4 Profile）
- 八张通过 PCIe 连接的 16 GiB Tesla T10（TP=8 Profile）
- NVIDIA Turing / SM75，已验证的 tensor parallel size 为 2、4 和 8

其它 Turing 显卡仍需针对显存容量、PCIe/NVLink 拓扑、模型 head dimension、
KV cache dtype 和 CUDA Graph 行为独立验证。

## ❓ 硬件 Q&A

**需要什么样的卡间互联？**

推荐 NVLink。PCIe P2P 是底线，但没有 NVLink 时不能把窄 PCIe 链路直接视为已验证
替代方案；应先确认 P2P，再按实际主机拓扑测试。

**需要很强的 CPU 或很多内存吗？**

不需要高端 CPU，但现代单核性能和较低的平台延迟很重要。更多内存主要帮助构建、
下载和 compile cache；即使 GPU 相同，老旧 CPU 平台也可能降低 decode 吞吐。

**可以混用 11 GB 和 22 GB Turing 卡吗？**

不建议用于文档中的 27B/35B TP=2 路线。TP 会受到较小 rank 显存的限制。更好的
候选是成对的高显存 TU102 卡，例如 TITAN RTX、Quadro RTX 6000 或 Quadro RTX
8000，并且要有 NVLink 或确认可用的 PCIe P2P，之后仍需独立验证 profile。

**应该使用哪些 CUDA 和 PyTorch 版本？**

宿主机需要 Python 3、NVIDIA Container Toolkit 和兼容对应 CUDA 版本的驱动。默认镜像提供 PyTorch 2.14.0 和 CUDA 13.0，NemoChonk 专用镜像提供 PyTorch 2.14.0 和 CUDA 13.2。各模型的测试版本见对应 Profile 说明。

**还有哪些硬件风险？**

注意散热、供电稳定性，以及模型和编译缓存所需的 SSD 空间。长 prefill 或反复
CUDA Graph/AOT 编译时降频很容易被误判为软件性能回退。

## 🔗 相关项目

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)：双 2080 Ti
  模型路线、benchmark 汇总、模型记录和运行建议的配套工具箱。本仓库聚焦于补丁后
  的 vLLM runtime。

## 🙏 致谢 / 上游项目

本仓库是基于上游 vLLM 的硬件定向 fork，遵循 Apache-2.0 许可证，提供 SM75 运行时
补丁、启动 profile 和验证资料。[上游 vLLM](https://github.com/vllm-project/vllm)

当前使用或集成的加速组件包括：

- [vLLM](https://github.com/vllm-project/vllm)：基础推理引擎和 serving 框架。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：attention、sampling
  和量化 kernel 路线。
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)：上游 Gated DeltaNet /
  Qwen hybrid linear-attention 实现。
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75)：
  SM70/SM75 适配版本，用于已验证的 Qwen prefill 路线。
- TurboQuant、Marlin、CUTLASS、Triton 以及 vLLM 相关 kernel。

本项目移植 Inkling 2 Mini 的上游实现，并采用 lvb-s 的 SM75 适配。
[上游实现](https://github.com/vllm-project/vllm/pull/69028) ·
[社区 SM75 移植](https://github.com/lvb-s/vllm-inkling-sm75)

上游更新合入后，仍会在本 fork 的 SM75 范围内重新验证。
