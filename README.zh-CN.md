<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-2080ti-definitive-title.jpeg)

语言：[English](README.md) | 简体中文

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla
T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。

这个硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher
profile 和验证资料。它基于上游 vLLM。再发布派生版本时必须保留上游许可证、上游署名以及
`github.com/weicj` 的项目署名。

欢迎在 [Discord 交流群](https://discord.gg/VFqVVySdMS) 分享使用体验、提出功能请求，
以及交流部署和运行问题。

![0.2.x 单请求推理速度演示](docs/assets/vllmspeed_dflash.gif)

**v0.3.7** 沿用 v0.3.5-post8 的 vLLM 0.34.0 和 CUDA 13.0 底座，在默认镜像中加入 Muse-Glimmer 1.5 的 INT4 和 NVFP4 权重支持。NemoChonk 使用独立构建的 vLLM 0.36.0rc1.dev217 和 CUDA 13.2 镜像。两个底座均按 digest 固定。 [版本与镜像](PROJECT_RELEASE.env)

0.3.x 分支起，使用 Docker 部署。需要宿主机原生构建的用户可使用 [0.2.x 发行版](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3)。

Launcher 在 SM75 上为 Qwen4-35B-A3B、Qwen3.8-27B 和 Qwen3.6-35B-A3B
优先选择 Humming。遇到不支持的权重格式或矩阵形状时，运行时按层回退。
SM75 上的 Humming NVFP4 indexed 专家算子在写回 FP16 前以 FP32 应用路由权重。
设置 `VLLM_SM75_PREFER_HUMMING=0` 可以恢复此前的后端选择。

版本记录：[CHANGELOG.md](CHANGELOG.md)

## 💡 主要支持架构

本项目的运行时覆盖 NVIDIA Turing（SM75，CUDA 计算能力 7.5）全系列显卡。
可按单卡显存和卡数选用已有实测的 Profile 作为起点。

- **单卡 16 GiB** 包括 Tesla T10、Tesla T4 和 Quadro RTX 5000。按卡数参考 T10 的配置指南。[2 x T10](profiles/2xT10/README.zh-CN.md) · [4 x T10](profiles/4xT10/README.zh-CN.md) · [8 x T10](profiles/8xT10/README.zh-CN.md)
- **单卡 24 GiB** 包括 TITAN RTX、Quadro RTX 6000 和 24 GiB 版 Tesla T40。双卡可参考 [2 x 2080 Ti Profile 指南](profiles/2x2080Ti/README.zh-CN.md)。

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
| 推荐配置 | [Profile 指南](profiles/2x2080Ti/README.zh-CN.md) | [Profile 指南](profiles/2xT10/README.zh-CN.md) | [Profile 指南](profiles/4xT10/README.zh-CN.md) |

## ⚡ 性能亮点

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

**v0.3.7 可选镜像** · v0.3.6 技术验证数据 · 4 × T10 · PP4 · MXFP8 + MXFP4 权重

- **上下文容量** · NVFP4 KV 纯文本自回归档支持 368K，开启 MTP/3 后支持 210K，图文 MTP/3 档支持 72K。
- **预填充与解码** · NVFP4 图文 MTP/3 档在 32K/512 达到 5400 / 44 tok/s。FP8 主存实验档支持双路 500K，同口径双路吞吐达 4609 / 62.6 tok/s。

<details>
<summary>展开测速数据</summary>

全部路线均使用 MXFP8 + MXFP4 权重和 4 张 T10 的 PP4。

| 硬件 | KV 精度 | KV 放置 | 输入 | 解码 | 上下文 | 测速并发 | 4K/128 | 32K/512 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | NVFP4 | 显存 | 纯文本 | AR | **1 x 368K** | 1 | 3281 / 34.6 | 4971 / 33.5 |
| 4 x T10 16G | NVFP4 | 显存 | 纯文本 | AR | **2 x 180K** | 1 | 3343 / 35.1 | 4997 / 33.9 |
| 4 x T10 16G | NVFP4 | 显存 | 纯文本 | AR | **2 x 180K** | 2 | 3808 / 69.9 | 3454 / 67.5 |
| 4 x T10 16G | NVFP4 | 显存 | 纯文本 | MTP/3 | **1 x 210K** | 1 | 3315 / 76.0 | 5034 / 50.0 |
| 4 x T10 16G | NVFP4 | 显存 | 图文 | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| 4 x T10 16G | FP8 | 显存 | 图文 | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| 4 x T10 16G | FP8 | 主存 | 图文 | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| 4 x T10 16G | FP8 | 主存 | 图文 | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

· **运行时** · 使用基于 vLLM `0.36.0rc1.dev217` 的 v0.3.6 技术验证环境，开启 PP4、Humming、FlashQLA、FlashInfer 和 FULL_AND_PIECEWISE CUDA Graph。主存档采用实验性 indexer 与 prefill 修复，整合 runtime 仍需复验。

· **KV 与输入** · 六个 profile 包含五个显存 KV 档和一个锁页主存 KV 档。测速请求为纯文本，另行验证文本和图文质量。

· **投机解码** · MTP/3 启用三 token 投机解码，草稿 attention KV 使用 FP16。自回归档关闭投机解码。测试采用高接受率合成续写，真实任务的解码速度取决于接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。并发 prefill 统计到所有请求收到首 token 时的总输入吞吐，decode 统计共同解码窗口内的总吞吐。[Profile 与测试口径](profiles/4xT10/nemochonk-nano/README.zh-CN.md)

**模型卡** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

</details>

### <img src="docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

**v0.3.7 新增** · 2 × / 4 × T10 · 图文 · DFlash2

两张 16 GiB T10 运行官方 NVFP4 权重时，FP8 KV 档提供单路 320K 上下文，32K 输入的 prefill 达到 972 tok/s。需要更长上下文或双并发时，可选 NVFP4 KV 的单路 600K 或双路 2 × 260K。官方 INT4 权重另有双卡和四卡配置。

**模型卡** · [NVFP4 权重](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [INT4 权重](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 目标 KV | 草稿步数 | 上下文 | 测速并发 | 4K/128 | 32K/512 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | NVFP4 | FP8 | 7 | **1 × 320K** | 1 | 1,031 / 160.6 | 972 / 161.7 |
| 2 × T10 | NVFP4 | NVFP4 | 7 | **1 × 600K** | 1 | 754 / 160.6 | 447 / 127.2 |
| 2 × T10 | NVFP4 | NVFP4 | 7 | **2 × 260K** | 2 | 710 / 304.3 | 434 / 197.6 |
| 2 × T10 | INT4 | FP8 | 7 | **1 × 262K** | 1 | 1,184 / 267.3 | 1,093 / 301.3 |
| 2 × T10 | INT4 | INT4 group32 | 7 | **1 × 1,048K** | 1 | 922 / 225.0 | 377 / 89.8 |
| 4 × T10 | INT4 | FP8 | 7 | **2 × 259K** | 2 | 1,440 / 492.9 | 1,421 / 540.7 |
| 4 × T10 | INT4 | INT4 group32 | 7 | **2 × 1,048K** | 1 | 1,249 / 228.2 | 641 / 90.7 |

表中为 prefill / decode，单位 tok/s。并发档报告合计吞吐。INT4 group32 KV 行保留此前 Muse 验证环境的实测数据，其余各行使用 v0.3.7 默认镜像。上下文为配置上限，速度使用关闭前缀缓存的高命中合成文本续写测得。图文质量单独检查。

当前发布的 Muse Profile 统一使用 DFlash2/7。INT4 表格保留早期草稿长度设置下的历史数据，仅作归档参考，不代表最新 DFlash2/7 吞吐。

[双卡 NVFP4](profiles/2xT10/muse15-30b/nvfp4/README.zh-CN.md) · [双卡 INT4](profiles/2xT10/muse15-30b/int4/README.zh-CN.md) · [四卡 INT4](profiles/4xT10/muse15-30b/int4/README.zh-CN.md)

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
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |

· **测试版本** · T10 使用 v0.3.5-post4。双 2080 Ti 社区实测使用 v0.3.5-post4。

· **KV 与输入** · \* 标记的档位使用 NVFP4 KV，其余使用 FP8 KV。各档均开启图文，测速请求为纯文本。

· **投机解码** · 开启 DFlash2 投机解码（`n=7`），采用草稿高接受率的合成续写。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 吞吐按 prefill / decode 显示，单位为 tok/s。T10 每路按表头的输入和输出 token 数测试，单路采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐，decode 统计共同解码窗口内的总吞吐。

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

· **运行时** · 使用 v0.3.5-post2，开启 SM75 GDN 和分页 QSA 优化。 [复测配置](profiles/8xT10/qwen38-flash-next/README.zh-CN.md)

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

## 实验性功能

### GGUF

在 SM75 显卡上用 vLLM 运行 Qwen3.8 Flash Next 和 DeepSeek V4.1 Flash 1017 Coder 的低比特 GGUF 权重，评估有限显存下的可用上下文和吞吐。 [Qwen3.8 Flash Next 指南](profiles/experimental/qwen38-flash-next-gguf/README.zh-CN.md) · [DeepSeek V4.1 Flash 1017 Coder 指南](profiles/experimental/deepseek-v41-flash-1017/README.zh-CN.md)

### Qwen4-35B-A3B 实验性功能

- **MoE Top-K 与 Token Alpha**。可在 Launcher 中调整路由专家数，测试不同专家数和 Token Alpha 校准的效果。 [配置、吞吐与质量实测](profiles/2xT10/qwen4-35b-a3b/README.zh-CN.md#实验性路由专家数量)
- **循环模式**用同一套 Qwen4 权重执行三轮前向，评估输出质量是否改善，以及对吞吐和 KV 显存占用的影响。 [循环配置与实测](profiles/experimental/qwen4-35b-a3b-loop/README.zh-CN.md)
- **DCP1** 在四张 T10 上停用解码上下文分片，对照 DCP2，评估解码速度与上下文容量的取舍。 [DCP1 配置与实测](profiles/experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md)

## 🚀 构建与启动

克隆仓库。

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### 本地构建

在仓库根目录按模型选择构建命令。只运行一种模型时，执行对应的一行即可。构建需要 Linux x86-64、Docker、BuildKit 和 Buildx。运行服务还需要 Python 3、NVIDIA Container Toolkit 和兼容对应 CUDA 版本的驱动。

| 模型 | 构建命令 | 上游 vLLM | PyTorch / CUDA |
| --- | --- | --- | --- |
| Qwen、Inkling 2、Muse-Glimmer、Flash Next GGUF、DeepSeek V4.1 | `./build.sh` | 0.34.0 | 2.14.0 / 13.0 |
| NemoChonk Nano | `./build.sh --with-nemochonk` | 0.36.0rc1.dev217 | 2.14.0 / 13.2 |

每次执行只构建表格中的一个目标。`./build.sh` 构建默认的 vLLM 0.34.0 镜像，`./build.sh --with-nemochonk` 构建独立的 NemoChonk nightly 镜像。第二条命令不会重建或替换默认镜像。如果同一台主机需要运行两类模型，请把两条命令都执行一次。

Launcher 按模型选择本地镜像。可用 `--print-config` 查看镜像名、底座版本和启动参数。使用自定义镜像时，默认镜像用 `VLLM_DOCKER_IMAGE`，NemoChonk 专用镜像用 `VLLM_NEMO_DOCKER_IMAGE`。切换回本地默认标签前执行 `unset VLLM_DOCKER_IMAGE VLLM_NEMO_DOCKER_IMAGE`。

如需通过 Docker Hub 镜像站拉取底座，在构建命令前加 `VLLM_DOCKER_MIRROR=docker.m.daocloud.io`。镜像站需提供对应的 digest。GitHub 源码和 Python 包仍从各自来源下载。

### GHCR 预构建镜像

已发布且镜像构建成功的版本可从 GHCR 拉取默认镜像。开发工作区和带本地补丁的版本请按上表构建。以下命令仅在拉取成功后为当前终端设置镜像名。

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

### 更新与启动

`./update.sh` 对 Git 工作树的跟踪分支执行快进更新，归档安装则检查稳定的 0.3.x Release。脚本保留本地缓存、虚拟环境、日志和 `profiles/local`，可按提示构建默认镜像。使用 NemoChonk 时，更新后执行 `./build.sh --with-nemochonk`。使用 GHCR 时，更新后重新拉取对应版本。

启动和管理服务。

```bash
./launcher.sh
```

交互式 launcher 可选择 target 与 DFlash draft 权重、应用 Profile、设置 GPU 和
TP/PP 拓扑、选择启动模式与网络配置，并在启动时自动完成健康检查和 smoke 测试；
也可以在菜单中停止已启动的服务。

在 **Profile → Edit current runtime parameters → PLE placement** 中可选
`auto`、`ram` 或 `ssd`。Qwen4 35B-A3B 默认自动判断，扣除 Engram 表的
大小后还剩至少 32 GiB 可用内存时使用锁页主存，否则从 SSD 按需读取。
Qwen Flash Next 默认从 SSD 读取。自动化启动可用 `--ple-placement`。

![0.2.x launcher.sh 交互式主菜单](docs/assets/launcher-main-menu.png)

自动化部署可使用非交互参数：

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

使用 `./launcher.sh --print-config` 预览路线。自动化部署见
[非交互启动说明](docs/non-interactive-launch.zh-CN.md)。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。

有多个权重版本的 Qwen 模型使用 `profiles/<硬件>/<模型>/<权重>/`。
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

默认镜像提供 PyTorch 2.14.0 和 CUDA 13.0，NemoChonk 专用镜像提供 PyTorch 2.14.0 和 CUDA 13.2。各模型的测试版本见对应 Profile 说明。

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
