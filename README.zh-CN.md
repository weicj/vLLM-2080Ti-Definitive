<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-def-title.png)

语言：[English](README.md) | 简体中文

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla
T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。

这个硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher
profile 和验证资料。它基于上游 vLLM；再发布派生版本时保留上游许可证与
`github.com/weicj` 项目署名。

[Discord 交流群](https://discord.gg/VFqVVySdMS) · 最新版本 **v0.3.8**
（默认镜像：官方 vLLM 0.34.0 底座，CUDA 13.0；[版本与 digest](PROJECT_RELEASE.env)）·
[版本记录](CHANGELOG.md)。0.3.x 使用 Docker 部署；原生构建见
[0.2.x 发行版](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3)。

## 💡 主要支持架构

覆盖 NVIDIA Turing（SM75，计算能力 7.5），已验证 TP 大小为 2、4、8。

- **单卡 16 GiB**（Tesla T10/T4、Quadro RTX 5000）：`2x16G`、`4x16G`、`8x16G`。
- **单卡 24 GiB**（TITAN RTX、Quadro RTX 6000、24 GiB 版 Tesla T40），以及
  22 GiB 魔改 2080 Ti：双卡为 `2x22G`；四卡为 `4x22G`（TP4 跨两个 NVLink 岛，
  需要 BAR1 P2P 内核模块与 `NCCL_P2P_LEVEL=SYS`）。
- 路线选择见 [Profile 指南](profiles/README.zh-CN.md)。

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

<details>
<summary>测速数据</summary>

#### INT4 (W4A8)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | INT4 group32 | **1M** | 1 | 2,401 / 180 | 2,484 / 179 | — |
| 2 × T10 | TP2 | INT4 group32 | **2 × 650K** | 2 | 2,338 / 178 | 2,475 / 180 | 315 |
| 2 × T10 | TP2 | FP8 | **2 × 262K** | 2 | 2,297 / 198 | 2,418 / 199 | 349 |

#### NVFP4

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | NVFP4 | **1M** | 1 | 1,109 / 191 | 1,080 / 192 | — |
| 2 × T10 | TP2 | NVFP4 | **2 × 750K** | 2 | 1,037 / 193 | 1,002 / 192 | 363 |
| 2 × T10 | TP2 | NVFP4 | **4 × 375K** | 4 | 1,024 / 192 | 1,013 / 194 | 582 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,058 / 191 | 1,011 / 191 | 793 |
| 2 × T10 | TP2 | FP8 | **1 × 900K** | 1 | 1,311 / 192 | 1,311 / 196 | — |
| 4 × T10 | TP4 | NVFP4 | **2 × 1M** | 2 | 1,229 / 197 | 1,366 / 197 | 347 |
| 4 × T10 | TP4 | NVFP4 | **4 × 512K** | 4 | 1,282 / 198 | 1,354 / 201 | 572 |
| 4 × T10 | TP4 | NVFP4 | **8 × 256K** | 8 | 1,271 / 194 | 1,353 / 202 | 826 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **4 × 1M** | 4 | 1,439 / 163 | 1,716 / 166 | 503 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **8 × 512K** | 8 | 1,530 / 164 | 1,766 / 166 | 721 |

#### FP8 (W8A16)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **1M** | 1 | 1,280 / 109 | 1,700 / 110 | — |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 560K** | 2 | 1,337 / 110 | 1,672 / 110 | 201 |
| 4 × T10 | TP4 | FP8 | **1M** | 1 | 1,154 / 150 | 1,244 / 155 | — |

#### INT8 (W8A8)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 750K** | 2 | 1,576 / 110 | 2,188 / 110 | 188 |
| 4 × T10 | TP4 | FP8 | **1 × 262K** | 1 | 1,287 / 152 | 1,428 / 154 | — |

· **运行时** · `vllm-2080ti:0.3.8-vllm0.34.0`，Launcher fast 模式与解码 CUDA Graph。

· **KV 与输入** · KV 精度见各行；所有档支持图文输入，使用检查点默认图像 token 处理。

· **投机解码** · 所有行使用 DFlash2 (n=7)，草稿 KV 为 FP16。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景。4K/128 取三次顺序测试的中位数，32K/512 为单次测试，两者均为单路。测试关闭前缀缓存。最后一列为按 Profile 并发数发送 128 输入 / 8,096 输出请求时的 N 路并发解码。

**模型卡** · [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [Firworks FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [Coder393 INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8) · [Profile 与测试方法](profiles/muse15-30b/README.zh-CN.md)

</details>

**v0.3.8 重点提升：**

- **自研 SM75 W4A8 kernel：** 提供本地 `w4a8.cu` / `libw4a8.so` 路径与模型无关的 `sm75_wint8` 算子；相对 v0.3.7-post3，2 × T10 Muse INT4 prefill 在 4K/128 从 1,349 提升至 2,290 tok/s（1.70×）、32K/512 从 1,267 提升至 2,473 tok/s（1.95×），32K/512 decode 从 98 提升至 183 tok/s（1.87×），4K/128 decode 为 158 → 182 tok/s。
- **长上下文 prefill：** 分段 FlashInfer prefill 将 2 × T10 INT4 1 × 1M 的 128K/16 冷启动 prefill 从 175.3 提升到 **1,712.1 tok/s（9.77×）**，256K/16 达到 1,225.2 tok/s。
- **自动 KV 分配：** 取代固定 `KV_CACHE_MIB`，2 × T10 上每路可用上下文 NVFP4 单路 600K → 1M（1.75×）、双路 2 × 260K → 2 × 750K（2.88×），INT4 单路 900K → 1M（1.17×）、双路 2 × 360K → 2 × 650K（1.81×），FP8 KV 单路 320K → 900K（2.81×）；KV 池 3.1–3.4 GiB（启动 KV tokens：INT4 1 × 1M 1,561,356，2 × 650K 1,381,687，FP8 KV 2 × 262K 873,434）。
- **DFlash 预取：** 可选精确 `seq_lens` 预取在 A/B 中使 4K/128、32K/512 解码分别提升 +20.5%、+25.1%（`VLLM_DFLASH_PREP_SEQ_LENS=1`，默认关闭；改编自 @lepoulet1）。
- **图像 token 处理：** 所有档由 512 token 提升为检查点默认 4096 token，视觉识别准确率大幅提升。
- **视觉 MLP 分片：** TP2 下 2 × T10 每卡模型加载显存减少 1.41 GiB（−11.7%），从 12.09 GiB 降到 10.68 GiB；TP4 下 4 × T10 FP8 每卡加载从 12.68 GiB 降到 10.58 GiB。

详见 [Muse 测速](docs/muse-glimmer-benchmarks.zh-CN.md)。

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>测速数据</summary>

| KV 精度 | KV 放置 | 解码方式 | 上下文 | 测速并发 | 4K/128 | 32K/512 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NVFP4 | 显存 | 自回归 | **1 x 368K**\* | 1 | 3281 / 34.6 | 4971 / 33.5 |
| NVFP4 | 显存 | 自回归 | **2 x 180K**\* | 1 | 3343 / 35.1 | 4997 / 33.9 |
| NVFP4 | 显存 | 自回归 | **2 x 180K**\* | 2 | 3808 / 69.9 | 3454 / 67.5 |
| NVFP4 | 显存 | MTP/3 | **1 x 210K**\* | 1 | 3315 / 76.0 | 5034 / 50.0 |
| NVFP4 | 显存 | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| FP8 | 显存 | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| FP8 | 主存 | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| FP8 | 主存 | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

\* 纯文本档；其余档支持图文输入。

· **运行时** · v0.3.6 运行时，集成 Humming、FlashQLA、FlashInfer 与 FULL_AND_PIECEWISE CUDA Graph。

· **KV 与输入** · 六个 Profile 包含五个显存 KV 档和一个锁页主存 KV 档；测速请求为纯文本。

· **投机解码** · MTP/3 使用三个投机 token，草稿 attention KV 为 FP16；AR 档为自回归解码。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景。每路请求按表头的 4K/128 或 32K/512 输入/输出 token 数测试。并发 prefill 统计到所有请求收到首 token 时的总输入吞吐；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Profile 与测试方法](profiles/nemochonk-nano/README.zh-CN.md)

</details>

**v0.3.8 重点提升：**

- **分段稀疏 MQA prefill：** 将 4 × T10 的 116,972-token NVFP4 prefill 从 2,105 提升到 **3,392 tok/s（+61.1%）**。
- **FP8 长上下文：** 将 46,803-token FP8 prefill 从 2,272 提升到 **4,738 tok/s（+108.5%）**。
- **2 × 180K 预算：** 开启 Prefix Cache 时，每卡 608 MiB 报告 366,625 个 KV token（576 MiB 时为 347,852）。
- **实验性 1 × 368K 预算：** 每卡 640 MiB 报告 406,309 个 token。
- **Host-KV 修复：** 修复 CUDA Graph 捕获与输出波动（#341、#342）。

详见 [NemoChonk Profile](profiles/nemochonk-nano/README.zh-CN.md)。

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>测速数据</summary>

#### INT4

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 x T10 16G | TP2 | FP8 | DFlash2 (n=7) | **1 x 420K** | 1 | 5396 / 363 | 4237 / 356 |

#### NVFP4

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | FP8 | DFlash2 (n=7) | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 1M** | 1 | [6199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) | [6350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **2 x 524K** | 2 | [6509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R29) | [6148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R30) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [9502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) | [7978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) | [6168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 950K** | 2 | [3907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) | [4676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 650K** | 3 | [5438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) | [5433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 490K** | 4 | [5937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) | [5825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) |
| 2 x T10 16G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 208K** | 1 | 5334 / 312 | 4683 / 307 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | 6739 / 364 | 5758 / 357 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 524K** | 2 | 5377 / 630 | 4842 / 623 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **4 x 262K** | 4 | 4591 / 790 | 4091 / 676 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **3 x 1M** | 3 | 4597 / 303 | 5708 / 298 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **4 x 800K** | 4 | 5137 / 375 | 6010 / 367 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **8 x 400K** | 8 | 6212 / 613 | 6535 / 217 |

#### FP8

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [6886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) | [6148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) | [6144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 700K** | 2 | [4100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) | [4604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 470K** | 3 | [6185 / 1021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) | [6602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 350K** | 4 | [6063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) | [5811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **1 x 1M** | 1 | 4762 / 138 | 6682 / 135 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **2 x 560K** | 2 | 6174 / 210 | 4871 / 206 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **4 x 280K** | 4 | 4962 / 380 | 4782 / 368 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **1 x 1M** | 1 | 5964 / 300 | 7233 / 292 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **2 x 560K** | 2 | 5856 / 518 | 4927 / 508 |

· **测试版本** · 双 2080 Ti 与 T10 DCP2 使用 v0.3.5-post4；TP2 × PP2 使用 v0.3.7-post3；4 × 2080 Ti 与 2 × 2080 Ti NVFP4-KV 行为 [@JohnieBraaf](https://github.com/JohnieBraaf) 在 [PR #302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302) 中提供的 v0.3.5-post8 参考数据，未经本仓库独立复测。FP8 DFlash2 档还叠加 `docker/sm75/patches/qwen4/dflash2-pp2.patch`。

· **KV 与输入** · 所有档支持图文输入（TP2 × PP2 限制图像为 50,176 像素；NVFP4-KV 档保留 Launcher 的四图提示限制），测速使用纯文本。4 × 2080 Ti 档需要 BAR1 P2P 内核模块与 `NCCL_P2P_LEVEL=SYS`。

· **投机解码** · MTP/3 使用三个草稿 token，DFlash2 使用 n=7（增量档需叠加上述 PP2 补丁）。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景。T10 每路按表头的输入/输出 token 数测试，单路结果采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [AutoRound INT4](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Profile 与测试方法](profiles/qwen4-35b-a3b/README.zh-CN.md)

</details>

**v0.3.8 重点提升：** 新增实验性 DSpine2 草稿支持，提供 131,072-token 单路档。

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>测速数据</summary>

#### NVFP4

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 4 | 1585 / 797 | 1540 / 711 |

#### FP8

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | TP4 | **1 x 262K**\* | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | TP4 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | TP4 | **2 x 220K**\* | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | TP4 | **2 x 220K**\* | 2 | 1670 / 385 | 1487 / 355 |

\* 纯文本档；其余档支持图文输入。

· **运行时** · v0.2.1（双 2080 Ti）、v0.3.0（4 × T10）。

· **KV 与输入** · 4 × T10 FP8 1 × 262K/240K 为 FP16 KV，4 × T10 NVFP4 为 TQK8V4 KV，其余为 FP8 KV；测速请求使用纯文本。

· **投机解码** · 测试使用 DFlash2 (n=7)。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [Unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) · [Profile 与测试方法](profiles/qwen38-27b/README.zh-CN.md)

</details>

**v0.3.8 重点说明：**

- 本版本无该模型的运行时或 Profile 调整，上表数据沿用既有测试。

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>测速数据</summary>

#### NVFP4

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | TP8 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | TP8 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **运行时** · 实验档 v0.3.5-post2，开启 SM75 GDN 与分页 QSA 优化，关闭 Prefix Cache。

· **KV 与输入** · FP8 KV；支持图文输入；测速请求使用纯文本。

· **投机解码** · 测试使用 DFlash2 (n=7)。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [NVIDIA NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) · [Profile 与测试方法](profiles/qwen38-flash-next/README.zh-CN.md)

</details>

**v0.3.8 重点说明：**

- 本版本无该模型的运行时或 Profile 调整，上表实验档数据沿用既有测试。

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>测速数据</summary>

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | TP2 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | TP2 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | TP2 | **2 x 176K**\* | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | TP4 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | TP4 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | TP4 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

\* 纯文本档；其余档支持图文输入，测速每条请求包含一张图片。

· **运行时** · v0.3.0。

· **KV 与输入** · 全部档使用 FP8 KV；多模态档测速每条请求包含一张图片。

· **投机解码** · 测试使用 DFlash2 (n=7)。Profile 指南中的 DSpark 测试也使用高接受率续写。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 草稿](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [Profile 与测试方法](profiles/inkling-2-mini/README.zh-CN.md)

</details>

**v0.3.8 重点说明：**

- `INKLING_PREFIX_TILE` 现为受校验的路线字段（`VLLM_INKLING_PREFIX_TILE`，默认 `16384`），用于全注意力前缀 prefill。
- Launcher 与 Nemo override 补丁传递相同值，未改动 Profile 的吞吐不作提升声明。

## 🧪 实验性功能

- **GGUF** — Qwen3.8 Flash Next 与 DeepSeek V4.1 Flash 1017 Coder 低比特路线：[Qwen 指南](profiles/qwen38-flash-next/README.zh-CN.md) · [DeepSeek 指南](profiles/deepseek-v41-flash-1017/README.zh-CN.md)。
- **激活引导** — 通过 `vllm_xargs` 为 Muse-Glimmer、Qwen4Exp 和 NemoChonk 按请求选择控制向量：[指南](docs/activation-steering.zh-CN.md) · [Issue #335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335)。
- **SWA 下一轮前缀保留** — 可选地在对话轮次间复用滑动窗口 KV 尾部，移植自 lepoulet1 的 SM75 fork：[指南](docs/non-interactive-launch.zh-CN.md#swa-下一轮前缀保留)。
- **Qwen4-35B-A3B** — MoE Top-K / Token Alpha（[实测](docs/qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md#实验性路由专家数量)）、循环模式、DCP1 与 DSpine2 草稿：[Profile](profiles/qwen4-35b-a3b/README.zh-CN.md) · [实验](docs/qwen4-35b-a3b-4xt10-experiments.zh-CN.md)。

## 🚀 构建与启动

克隆仓库。

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### 构建

需要 Linux x86-64、Docker、BuildKit 和 Buildx。

```bash
./build.sh
```

NemoChonk 使用 `./build.sh --with-nemochonk`。已发布版本从 GHCR 拉取镜像；
本地补丁请在本地构建。

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

如需通过 Docker Hub 镜像站拉取底座，在构建命令前加
`VLLM_DOCKER_MIRROR=docker.m.daocloud.io`。

### 启动

Launcher 选择镜像与路线，管理 GPU/DP/TP/PP 拓扑、健康检查、smoke 测试和
服务停止，支持交互式或非交互式运行。

```bash
./launcher.sh
```

交互式 TTY 默认进入中英双语、支持鼠标的 **Launcher 控制台**：Profile 浏览器、
GPU/布局选择、实时监控、多并发对话、性能测试、更新/JIT 缓存管理、设置、11 套
主题和内置帮助。数字经典菜单用 `./launcher.sh --classic`，脚本中强制控制台用
`./launcher.sh --console`。详见 [Launcher 控制台指南](docs/launcher-console.zh-CN.md) · [经典交互说明](docs/interactive-launch.zh-CN.md) · [非交互启动说明](docs/non-interactive-launch.zh-CN.md)。

![Launcher 控制台首页工作区](docs/assets/launcher-console-home.zh-CN.png)

**监控**工作区预览：4 路并发 Muse NVFP4 流（模拟速度）：

![Launcher 控制台监控工作区四路并发预览](docs/assets/launcher-console-monitor.zh-CN.png)

命令行监控运行 `./launcher.sh --monitor`；启动服务时使用 `DISABLE_LOG_STATS=0`
暴露实时指标。[CLI 监控台指南](docs/launcher-monitor.zh-CN.md)

非交互启动双卡 Muse NVFP4：

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 MODE=fast \
NON_INTERACTIVE=1 ./launcher.sh
```

### 更新

`./update.sh` 更新 Git 工作树和 0.3.x 归档，同时保留缓存、虚拟环境、日志和
`profiles/local`。`--check [--json]` 只检查并输出状态；`--yes`、`--build`、
`--no-build` 和 `--help` 支持脚本调用。控制台启动时自动检查更新。使用
NemoChonk 时更新后执行 `./build.sh --with-nemochonk`；使用 GHCR 时重新拉取对应镜像。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。多权重 Qwen 和
Muse 模型使用 `profiles/<硬件>/<模型>/<权重>/`。

模式：`normal`（稳定日常）、`fast`（默认，已调优）、`aggressive`（最快，质量风险
更高）、`safe`（保守回退）。Profile 只选择路线参数；GPU、端口、模型路径、
chat template 和 reasoning 默认值由 launcher 管理。

## ❓ Q&A

<details>
<summary>为什么测速使用高草稿接受率的合成续写？</summary>

Profile 标称速度统一采用连续复读的高草稿接受率合成续写，以便在统一、可复现的绝对
口径下对比不同模型、量化和激活路线的吞吐上限。真实任务速度高度依赖 prompt 风格、
输出形态与任务难度——同一需求在中英文下的草稿接受率也可能相差甚远——因此需要固定合
成基线来隔离运行时在满草稿条件下的吞吐能力。

标称数据均基于交付的生产配置测得（MTP 采用 `k=3–4`、DFlash2 采用 `n=7`，并保持文
档中的 KV/激活设置），不是刷分配置；若仅追求分数，完全可以使用 MTP 宽度 16 等低
验证成本的非生产参数。

如需观察真实任务速度与合成上限的差距，可使用
[Launcher 性能测试工作区](docs/launcher-console.zh-CN.md#性能测试)运行代码、科学
计算、英文科幻小说和中文创作实测。

</details>

<details>
<summary>DFlash2 为什么用 n=7，而 MTP 只用 k=3？</summary>

具备原生 MTP 的模型推荐使用 **MTP `k=3–4`**，提供 DFlash2 草稿的路线推荐使用
**DFlash2 `n=7`**（`b=8`：1 个 anchor 加 7 个候选）。仓库交付路线均遵循这一默认
配置：Qwen4 TP2 × PP2 和 NemoChonk 使用 MTP/3，Qwen3.8-27B 使用 MTP/3 或 MTP/4，
DFlash2 路线统一使用 `n=7`。

两个深度看起来不同，是因为草稿机制不同。MTP 串行逐 token 草稿，每多一个 token
就多一轮草稿/验证开销，接受率在 `k=3–4` 已进入平台期。DFlash2 并行验证一组候选
位置，其选择器/Markov 式设计使增加候选的边际成本相对平缓，所以调低 `n` 很少带来
可感知的提速，反而往往降低真实任务吞吐。因此 `DFlash2 n=7` 是模型原生块宽，并非
面向合成测速的调参：Qwen4 与 Qwen3.8 的草稿 checkpoint 均声明
`block_size: 8`，与官方 [DFlash2](https://inco.ai/blog/dflash2/) 及 Qwen3.8 的
vLLM 指引一致（每块 7 个候选）。两者的计数对象也不同：MTP 的 `k` 是每步串行
草稿 token 数，DFlash2 的 `n` 是一个并行验证块中的候选数
（`block_size = n + 1`）。所以 `k=3` 与 `n=7` 看似深度不同，实际对应不同的
权衡，并不矛盾。

`n=1 / 3 / 5 / 7` 的实测扫描印证了这一权衡：

- **Qwen4 FP8（四卡 T10），Python 解码：** `80.4 → 140.5 → 155.9 → 193.1 tok/s`
- **Qwen4 FP8（四卡 T10），中文创作：** `59.6 → 65.7 → 61.6 → 64.7 tok/s`（`n=3`
  附近饱和，`n=7` 仍接近峰值）
- **Qwen3.8 FP8（单卡 170HX），32K/512 合成解码：**
  `70.0 → 132.5 → 198.2 → 261.3 tok/s`

完整的深度扫描、数据表与图表见
[投机解码参考](docs/speculative-decoding.zh-CN.md)。

</details>

<details>
<summary>权重、KV 和激活精度如何权衡质量与速度？</summary>

在同类实现和相同校准条件下，质量大致遵循 **FP16 > FP8 > INT8 > NVFP4 > INT4**；
精度越高，对显存容量、带宽和算力的需求也越高。

- **权重与激活：** INT8 激活路线（`W4A8` / `W8A8`）可利用图灵整数加速显著提升
  prefill 吞吐，但推理质量通常低于 FP16 激活路线（如 `NVFP4 W4A16`、
  `FP8 W8A16`、`INT8 W8A16`），具体差距取决于 checkpoint、校准数据、量化器与任务
  类型。质量敏感场景优先选择 `W4A16` 或 `W8A16`；性能优先且质量满足需求时，可选
  用模型原生的 `W4A8` / `W8A8` 路线（例如 `Muse INT4`）。
- **KV 缓存：** 默认推荐 **FP8 KV** 以平衡质量与速度；上下文长度或容量吃紧时，可
  选用模型支持的 **NVFP4 KV** 或 **INT4 KV**（如 Qwen4 NVFP4 KV、Muse INT4
  KV）。
- **质量指标：** KLD 和 PPL 结果依赖参考模型、checkpoint、量化器与评测集，请参考
  [公开的 Qwen3.8-27B NVFP4/INT4 质量与速度对比](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/192)
  以及各模型与量化卡片的实测说明。

</details>

<details>
<summary>哪些图灵显卡可以使用仓库 Profile？</summary>

仓库主要面向两张及以上、每张至少 16 GB 显存的图灵显卡系统，按 Profile 的显存档位
与 TP/PP 拓扑选择对应路线：

- **`Nx16G` Profile：** Tesla T10/T4、Quadro RTX 6000 及其他 16 GB 以上图灵显
  卡。
- **`2x22G` Profile：** 2080 Ti 22 GB、TITAN RTX 与 RTX 8000（容量满足时同样可使
  用 `2x16G` Profile）。

非参考卡在部署前请先执行 smoke test 和短测速。

</details>

<details>
<summary>卡间互联有什么要求？</summary>

**PCIe P2P** 是受支持的基线，推荐 **NVLink** 以获得最佳的 prefill、多流和高并发
吞吐。

选择 Profile 前请确认平台 P2P 已实际启用，并按真实拓扑测速验证。如果机器既没有
PCIe P2P 也没有 NVLink，请看下一条。

</details>

<details>
<summary>没有 PCIe P2P 或 NVLink 可以用吗？影响多大？</summary>

可以。运行时会按当前平台条件自动适配最佳卡间通信路径。

在现代 CPU 平台上，低并发 decode 有无卡间直连的速度差异通常处于测量误差范围内。
满速 PCIe P2P 或 NVLink 的优势主要体现在高通信负载场景：prefill、大 batch/高并发
以及多实例流量会明显受益，直连同时也能降低宿主机 CPU 负担。

不同拓扑下 Profile 可达到的吞吐存在差异，生产部署前建议按实际互联状态做一次
smoke test 和短测速。

</details>

<details>
<summary>宿主机需要什么样的 CPU 和系统内存？</summary>

常规模型对宿主机要求不高；针对较新的 N-gram/PLE 架构模型（如 Qwen4、DeepSeek），
建议配备**至少 32 GB 系统内存**。

- **CPU：** 优先关注现代单核性能与较低的平台延迟，这直接影响调度与 prefill。
- **常规内存：** 额外内存主要有助于构建、下载和编译缓存（compile cache）。
- **模型相关内存（N-gram/PLE）：** Qwen4、DeepSeek 等架构的 N-gram 查找数据常驻
  主机内存，尽可能多地将数据保留在内存中效果最佳。SSD 直读路径可显著降低内存需
  求，但查找表仍需保留一部分内存缓存区域，因此建议至少 32 GB 内存。DDR3 或更新平
  台即可——内存代际并非主要瓶颈，不过更快的内存有助于降低查找与调度延迟。

</details>

<details>
<summary>可以混用 11 GB 和 22 GB 卡吗？</summary>

文档中的 27B/35B TP=2 路线不支持混用。张量并行要求同规格卡对称切分，可用显存会受
限于较小 rank，因此请成对使用高显存 TU102 显卡。

</details>

<details>
<summary>CUDA 和 PyTorch 版本有什么要求？</summary>

宿主机需要 **Python 3**、**NVIDIA Container Toolkit** 和兼容的 NVIDIA 驱动；
PyTorch 与 CUDA 版本由容器镜像提供：

- **默认镜像：** PyTorch 2.14.0 与 CUDA 13.0
- **NemoChonk 镜像：** PyTorch 2.14.0 与 CUDA 13.2

</details>

<details>
<summary>散热和存储有什么要求？</summary>

确保多卡持续负载下的散热与供电稳定，并为模型权重和编译缓存预留充足的 SSD 空间。

</details>

## 🔗 相关项目

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)：模型路线、
  benchmark 汇总与运行记录的配套工具箱。

## 🙏 致谢 / 上游项目

本仓库是基于上游 [vLLM](https://github.com/vllm-project/vllm) 的硬件定向 fork，
遵循 Apache-2.0 许可证，集成 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)、
[QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)、
[weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75)、
TurboQuant、Marlin、CUTLASS、Triton 及相关 vLLM kernel。

Inkling 2 Mini 移植[上游实现](https://github.com/vllm-project/vllm/pull/69028)，
并采用 [lvb-s 的 SM75 适配](https://github.com/lvb-s/vllm-inkling-sm75)。
