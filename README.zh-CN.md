<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-def-title.png)

语言：[English](README.md) | 简体中文

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。
本硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher profile 和验证资料。

稳定版本：[v0.3.10](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.10)（[版本记录](CHANGELOG.md)） | 开发版：[v0.3.11-dev160](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/dev)

当前版本使用 Docker 部署。默认镜像：官方 vLLM 0.34.0 底座，CUDA 13.0（[发布元数据与 digest](PROJECT_RELEASE.env)）。

本项目基于上游 vLLM；再发布派生版本时保留上游许可证与 `github.com/weicj` 项目署名。
[加入 Discord 交流群](https://discord.gg/VFqVVySdMS)。

## 💡 主要支持架构

覆盖 NVIDIA Turing（SM75，计算能力 7.5），已验证 TP 大小为 2、4、8。

- **单卡 16 GiB**（Tesla T10/T4、Quadro RTX 5000）：`2x16G`、`4x16G`、`8x16G`。
- **单卡 24 GiB**（TITAN RTX、Quadro RTX 6000、24 GiB 版 Tesla T40），以及
  22 GiB 魔改 2080 Ti：双卡为 `2x22G`；四卡为 `4x22G`（TP4 跨两个 NVLink 岛，
  需要 BAR1 P2P 内核模块与 `NCCL_P2P_LEVEL=SYS`）。

## 🧠 支持模型

详细测试模型卡与测试方法见 [Profile 指南](profiles/README.zh-CN.md)。

### <img src="docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

**0.3.11** 版本提供四个质量档位。在 2 × T10 INT4 权重下，可参考的真实任务正文 decode 速度为（2 × 350K FP8 KV，DFlash2 投机解码（n=7），FP16 草稿 KV，单路贪心请求，3 次运行中位数）：

| 任务类型 | 质量 | 常规 | 快速 | 激进 |
| --- | ---: | ---: | ---: | ---: |
| 代码 | 171.73 tok/s | 190.61 tok/s | 201.45 tok/s | 222.09 tok/s |
| 科学计算 | 174.14 tok/s | 193.66 tok/s | 204.80 tok/s | 211.93 tok/s |
| 英文科幻 | 72.96 tok/s | 80.88 tok/s | 85.54 tok/s | 92.38 tok/s |
| 中文武侠 | 43.06 tok/s | 47.89 tok/s | 50.60 tok/s | 54.18 tok/s |
| 单步耗时 | 38.34 ms | 34.50 ms | 32.63 ms | 30.83 ms |
| 平均加速比 | 1.00× | 1.11× | 1.17× | 1.26× |

具体说明请查看 [Muse-Glimmer 1.5 30B Profile 指南](profiles/muse15-30b/README.zh-CN.md)。

<details>
<summary>预设配置</summary>

#### INT4(W4A8)-激进档

三个调优开关全开（W4A8 输出门控合并、DFlash 提前规划与 Triton 非因果
split-K），保留现有 2 × 350K / 3 × 220K FP8 KV 路线，并新增 4 × 350K /
8 × 170K NVFP4 KV 变体以支持更高并发：解码约 +22%～30%；部分开放题的
贪心轨迹可能变化；NVFP4 KV 以 KV 精度与 prefill 吞吐换取并发能力。

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 350K** | 2 | 2,132 / 256 | 2,270 / 257 | 442 |
| 2 × T10 | TP2 | FP8 | **3 × 220K** | 3 | 2,306 / 257 | 2,297 / 259 | 453 |
| 2 × T10 | TP2 | NVFP4 | **4 × 350K** | 4 | 1,171 / 225 | 568 / 162 | 563 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,160 / 225 | 571 / 161 | 875 |

#### INT4(W4A8)-快速档

W4A8 输出门控合并 + DFlash 提前规划（关闭 split-K）：2 × 350K FP8 KV Profile
输出与基线逐字节一致，解码约 +17%～20%；4 × 350K / 8 × 170K NVFP4 KV 变体
支持更高并发，但以 KV 精度与 prefill 吞吐为代价。每卡额外常驻 +0.50 GiB 显存。

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 350K** | 2 | 2,288 / 240 | 2,269 / 243 | 428 |
| 2 × T10 | TP2 | NVFP4 | **4 × 350K** | 4 | 1,197 / 214 | 571 / 156 | 550 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,154 / 214 | 570 / 156 | 859 |

#### INT4(W4A8)-常规档

默认 INT4 档：仅开启 DFlash 提前规划；保留全部现有上下文预算，输出与基线
逐字节一致。解码约 +11%～14%。

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | INT4 group32 | **1M** | 1 | 2,549 / 227 | 2,293 / 186 | — |
| 2 × T10 | TP2 | INT4 group32 | **2 × 500K** | 2 | 2,556 / 222 | 2,297 / 183 | 343 |
| 2 × T10 | TP2 | FP8 | **2 × 400K** | 2 | 2,584 / 231 | 2,293 / 205 | 377 |
| 2 × T10 | TP2 | INT4 group32 | **4 × 220K** | 4 | 2,551 / 228 | 2,288 / 179 | 459 |
| 2 × 2080Ti 22G | TP2 | INT4 group32 | **3 × 1M** | 3 | — | — | — |

#### INT4(W4A8)-质量档

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 400K** | 2 | 2,579 / 203 | 2,292 / 206 | 381 |

#### NVFP4(W4A16)-质量档

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | NVFP4 | **1M** | 1 | 1,396 / 198 | 1,262 / 200 | — |
| 2 × T10 | TP2 | NVFP4 | **2 × 750K** | 2 | 1,330 / 198 | 1,186 / 199 | 374 |
| 2 × T10 | TP2 | NVFP4 | **4 × 375K** | 4 | 1,328 / 199 | 1,177 / 200 | 592 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,331 / 199 | 1,185 / 195 | 797 |
| 2 × T10 | TP2 | FP8 | **1 × 900K** | 1 | 1,395 / 196 | 1,305 / 198 | — |
| 4 × T10 | TP4 | NVFP4 | **2 × 1M** | 2 | 1,457 / 222 | 1,384 / 231 | 411 |
| 4 × T10 | TP4 | NVFP4 | **4 × 512K** | 4 | 1,458 / 221 | 1,386 / 231 | 679 |
| 4 × T10 | TP4 | NVFP4 | **8 × 256K** | 8 | 1,454 / 221 | 1,387 / 231 | 915 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **4 × 1M** | 4 | 1,637 / 169 | 1,720 / 172 | 516 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **8 × 512K** | 8 | 1,661 / 169 | 1,782 / 170 | 713 |

#### FP8(W8A16)-质量档

| 硬件 | 拓扑 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **1M** | 1 | 1,512 / 111 | 1,697 / 112 | — |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 560K** | 2 | 1,513 / 113 | 1,708 / 114 | 206 |
| 4 × T10 | TP4 | FP8 | **1M** | 1 | 1,318 / 167 | 1,267 / 171 | — |

#### INT8(W8A8)-质量档

| 硬件 | 拓扑 | 线性内核 | 目标 KV | 上下文 | 并发 | 4K/128 预填充 / 解码 | 32K/512 预填充 / 解码 | N 路并发解码 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | Humming（默认） | FP8 | **2 × 500K** | 2 | 2,058 / 111 | 2,252 / 112 | 205 |
| 4 × T10 | TP2 × PP2 | SM75 W8A8 per-warp | FP8 | **2 × 500K** | 2 | 2,138 / 113 | 2,341 / 114 | 207 |
| 4 × T10 | TP4 | Humming（默认） | FP8 | **1 × 262K** | 1 | 1,569 / 167 | 1,502 / 173 | — |
| 4 × T10 | TP4 | SM75 W8A8 per-warp | FP8 | **1 × 262K** | 1 | 1,668 / 162 | 1,593 / 166 | — |

· **运行时** · 2026-12-31 T10 16G 全量复测使用 `vllm-2080ti:0.3.9-vllm0.34.0`；2027-01-02 的 INT4 分级行在 2 × T10 16G 上使用 #425/#426/#427 对应的 SM75 运行时补丁、Launcher fast 模式和解码 CUDA Graph 复测。

· **KV 与输入** · KV 精度见各行；所有档支持图文输入，使用检查点默认图像 token 处理。

· **INT8 kernel** · 默认 INT8 Profile 使用 Humming；`-wint8` Profile 变体显式使用自研 SM75 W8A8 per-warp kernel（`VLLM_SM75_WINT8_LINEAR=force`）。两者均为 W8A8 路线。

· **投机解码** · 所有行使用 DFlash2 (n=7)，草稿 KV 为 FP16。Muse 最高支持 n=15（`block_size: 16`），但 n=7 与 n=15 的真实任务对比显示，在官方采样设置下 n=7 的端到端速度更快、质量持平，因此仓库默认保持 n=7；详见 [DFlash2 投机宽度对比](docs/muse-glimmer-dflash2-width.zh-CN.md)。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。INT4 分级的 4K/128 decode 数值来自 2027-01-02 复测；32K/512 与 N 路数值沿用之前的基准测试。

· **档位说明** · `normal/` 是默认 INT4 档；`fast/` 增加 W4A8 输出门控合并（每卡 +0.50 GiB，2 × 350K）；`aggressive/` 增加 split-K，可能改变贪心轨迹。开关、显存核算与受控真实任务消融见下方模型 Profile 指南。

· **2080Ti 22G** · 2 × 2080Ti 22G 3 × 1M INT4 Profile 已在 Profile 指南中提供；测速结果暂不展示。

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [Muse-Glimmer 1.5 30B Profile 指南](profiles/muse15-30b/README.zh-CN.md)。

</details>

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>预设配置</summary>

#### MXFP8 / MXFP4 (W8A16 / W4A16)

| KV 精度 | KV 放置 | 解码方式 | 上下文 | 并发 | 4K/128 | 32K/512 | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 显存 | 自回归 | **1 x 368K**\*† | 1 | 4,295 / 32 | 5,257 / 29 | — |
| NVFP4 | 显存 | 自回归 | **2 x 180K**\* | 2 | 4,258 / 33 | 5,238 / 30 | 69 |
| NVFP4 | 显存 | MTP/3 | **1 x 210K**\* | 1 | 4,244 / 54 | 5,243 / 46 | — |
| NVFP4 | 显存 | MTP/3 | **1 x 72K** | 1 | 4,492 / 57 | 5,731 / 46 | — |
| FP8 | 显存 | MTP/3 | **1 x 56K** | 1 | 4,506 / 51 | 5,730 / 45 | — |
| FP8 | 主存 | MTP/3 | **2 x 500K**† | 2 | 4,034 / 44 | 5,559 / 27 | 48 |

\* 纯文本档；其余档支持图文输入。
† 实验性档。

· **运行时** · `vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217`（vLLM 0.36.0rc1.dev217 底座），集成 Humming、FlashQLA、FlashInfer 与 FULL_AND_PIECEWISE CUDA Graph。

· **KV 与输入** · 六个 Profile 包含五个显存 KV 档和一个锁页主存 KV 档；测速请求为纯文本。

· **投机解码** · MTP/3 使用三个投机 token，草稿 attention KV 为 FP16；AR 档为自回归解码。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [NemoChonk-Nano-95B-A7B-Preview Profile 指南](profiles/nemochonk-nano/README.zh-CN.md)。

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>预设配置</summary>

#### INT4 (W4A16)

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 x T10 16G | TP2 | FP8 | DFlash2 (n=7) | **1 x 420K** | 1 | 5,154 / 363 | 4,369 / 353 | — |

#### NVFP4 (W4A16)

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | FP8 | DFlash2 (n=7) | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | — |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 1M** | 1 | [6199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) | [6350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) | — |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **2 x 524K** | 2 | [6509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R29) | [6148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R30) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [9502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) | [7978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) | [6168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 950K** | 2 | [3907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) | [4676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 650K** | 3 | [5438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) | [5433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 490K** | 4 | [5937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) | [5825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) | — |
| 2 x T10 16G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 208K** | 1 | 4,989 / 293 | 4,449 / 306 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | 6,201 / 326 | 5,386 / 319 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 524K** | 2 | 6,296 / 350 | 5,391 / 342 | 629 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **4 x 262K** | 4 | 6,300 / 352 | 5,407 / 348 | 750 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **3 x 1M** | 3 | 4,794 / 143 | 7,124 / 141 | 362 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **4 x 800K** | 4 | 4,781 / 143 | 7,119 / 140 | 439 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3（FP8 草稿） | **8 x 400K** | 8 | 4,759 / 145 | 7,119 / 142 | 247 |

#### FP8 (W8A16)

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [6886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) | [6148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) | [6144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 700K** | 2 | [4100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) | [4604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 470K** | 3 | [6185 / 1021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) | [6602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 350K** | 4 | [6063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) | [5811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 850K** | 1 | 6,241 / 355 | 5,394 / 348 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 360K** | 2 | 6,264 / 358 | 5,374 / 354 | 629 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **3 x 200K** | 3 | 6,286 / 355 | 5,402 / 349 | 797 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **1 x 1M** | 1 | 4,741 / 139 | 6,578 / 136 | — |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **2 x 560K** | 2 | 4,715 / 141 | 6,523 / 138 | 262 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **4 x 280K** | 4 | 5,315 / 147 | 6,091 / 143 | 445 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **1 x 1M** | 1 | 5,898 / 290 | 7,087 / 281 | — |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **2 x 560K** | 2 | 5,881 / 292 | 7,098 / 283 | 482 |

#### Quality (NVFP4 W4A16)

| 硬件 | 拓扑 | 目标 KV | 投机解码 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 x T10 16G | TP4 | FP16 | DFlash2 (n=7) | **2 x 262K** | 2 | 3,825 / 330 | 3,414 / 351 | 636 |

· **测试版本** · T10 16G 行使用 2026-12-31 0.3.9 全量复测（`vllm-2080ti:0.3.9-vllm0.34.0`）。

· **KV 与输入** · 所有档支持图文输入（TP2 × PP2 限制图像为 50,176 像素；NVFP4-KV 档保留 Launcher 的四图提示限制），测速使用纯文本。4 × 2080 Ti 档需要 BAR1 P2P 内核模块与 `NCCL_P2P_LEVEL=SYS`。

· **投机解码** · MTP/3 使用三个草稿 token，DFlash2 使用 n=7。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [Qwen4-35B-A3B Profile 指南](profiles/qwen4-35b-a3b/README.zh-CN.md)。

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>预设配置</summary>

#### NVFP4 (W4A16)

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 4 | 1585 / 797 | 1540 / 711 |

#### FP8 (W8A16)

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

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [Qwen3.8-27B Profile 指南](profiles/qwen38-27b/README.zh-CN.md)。

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>预设配置</summary>

#### NVFP4 (W4A16)

| 硬件 | 拓扑 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | TP8 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | TP8 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **运行时** · 实验档 v0.3.5-post2，开启 SM75 GDN 与分页 QSA 优化，关闭 Prefix Cache。

· **KV 与输入** · FP8 KV；支持图文输入；测速请求使用纯文本。

· **投机解码** · 测试使用 DFlash2 (n=7)。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景；并发 decode 统计共同解码窗口内的总吞吐。

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [Qwen3.8-Flash-Next Profile 指南](profiles/qwen38-flash-next/README.zh-CN.md)。

</details>

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>预设配置</summary>

#### NVFP4 (W4A16)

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

· **Profile 指南** · 完整模型卡、测试方法与启动配置见 [Inkling 2 Mini Profile 指南](profiles/inkling-2-mini/README.zh-CN.md)。

</details>

## 🧪 实验性功能

- **激活引导（控制向量）** — 通过 `vllm_xargs` 为 Muse-Glimmer、Qwen4Exp 和 NemoChonk 按请求选择控制向量：[指南](docs/activation-steering.zh-CN.md)。
- **SWA 下一轮前缀保留** — 可选地在对话轮次间复用滑动窗口 KV 尾部，移植自 lepoulet1 的 SM75 fork：[指南](docs/non-interactive-launch.zh-CN.md#swa-下一轮前缀保留)。
- **Qwen4-35B-A3B** — MoE Top-K / Token Alpha、循环模式、DCP1 与 DSpine2 草稿：[Profile](profiles/qwen4-35b-a3b/README.zh-CN.md)。
- **GGUF** — Qwen3.8 Flash Next 与 DeepSeek V4.1 Flash 1017 Coder 低比特路线：[Qwen 指南](profiles/qwen38-flash-next/README.zh-CN.md) · [DeepSeek 指南](profiles/deepseek-v41-flash-1017/README.zh-CN.md)。

## 🚀 构建与启动

可克隆仓库，或从 [GitHub Releases](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/latest) 获取源码归档。

```bash
git clone --branch main https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

使用 `--branch dev` 跟踪开发版；需要固定版本时检出 release tag。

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

运行时镜像会记录内容指纹。当精确版本 tag 不存在时，Launcher 与 Console 会自动
复用本地运行时指纹一致的镜像（按当前 SM75 构建上下文、底座镜像和上游版本计算），
因此 Launcher、Console 或文档导致的版本号变化无需重新构建镜像。只有
`docker/sm75`、`tools/flashqla_sm75_patches`、底座镜像或上游版本变化时才需要重新构建。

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

在 **设置 → 对话 → 历史思考** 中选择模型能看到哪些历史思考。Qwen4 MoE 和 Muse-Glimmer
默认使用 `off`，保留工具调用和结果，当前轮仍可思考，前缀缓存仍可复用。
参见[启动参数](docs/non-interactive-launch.zh-CN.md#历史思考)和[连续 12 次工具调用的缓存实测](docs/thinking-history-prefix-cache.zh-CN.md)。

![Launcher 控制台首页工作区](docs/assets/launcher-console-home.zh-CN.png)

**监控**工作区预览：4 路并发 Muse NVFP4 流：

![Launcher 控制台监控工作区四路并发预览](docs/assets/launcher-console-monitor.zh-CN.png)

命令行监控运行 `./launcher.sh --monitor`；Launcher 默认开启实时指标（`LIVE_METRICS=1`）。[CLI 监控台指南](docs/launcher-monitor.zh-CN.md)

非交互启动双卡 Muse NVFP4：

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 GRAPH_POLICY=auto \
NON_INTERACTIVE=1 ./launcher.sh
```

### 更新

`./update.sh` 更新 Git 工作树和源码归档，同时保留缓存、虚拟环境、日志和
`profiles/local`。默认 `stable`（正式版）渠道检查并更新 GitHub 最新正式 Release；
`--dev`（`--channel dev`）跟踪仓库开发分支（默认 `dev`，可用
`UPDATE_DEV_REF` 覆盖），包含尚未发布正式版的提交。`--check [--json]` 只检查并输出状态；
`--yes`、`--build`、`--no-build` 和 `--help` 支持脚本调用。控制台启动时自动检查更新，
并可在更新面板选择正式版/开发版（或按 `S` / `D` 切换）。使用
NemoChonk 时更新后执行 `./build.sh --with-nemochonk`；使用 GHCR 时重新拉取对应镜像。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。多权重 Qwen 和
Muse 模型使用 `profiles/<模型>/<权重>/<硬件>/<拓扑>/`。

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
- [vLLM-2080Ti-Rust](https://github.com/cebeh0/vLLM-2080Ti-Rust)：Rust 适配。
- [VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)：2 × T10 Muse 解码性能提升优化。

## 🙏 致谢 / 上游项目

本仓库是基于上游 [vLLM](https://github.com/vllm-project/vllm) 的硬件定向 fork，
遵循 Apache-2.0 许可证，集成 [FlashInfer](https://github.com/flashinfer-ai/flashinfer)、
[QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)、
[weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75)、
TurboQuant、Marlin、CUTLASS、Triton 及相关 vLLM kernel。
