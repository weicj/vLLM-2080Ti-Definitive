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
- **单卡 24 GiB**（TITAN RTX、Quadro RTX 6000、24 GiB 版 Tesla T40）：双
  2080 Ti 22 GiB 为 `2x22G`。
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

**v0.3.8 · 2 × / 4 × T10 · DFlash2 (n=7) · 图文输入**

<details>
<summary>测速数据</summary>

#### INT4 (W4A8)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | INT4 group32 | **1M** | 1 | 2,290 / 182 | 2,473 / 183 | — |
| 2 × T10 | TP2 | INT4 group32 | **2 × 650K** | 2 | 2,338 / 178 | 2,475 / 180 | 315 |

#### NVFP4

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | NVFP4 | **1M** | 1 | 1,109 / 191 | 1,080 / 192 | — |
| 2 × T10 | TP2 | NVFP4 | **2 × 750K** | 2 | 1,037 / 193 | 1,002 / 192 | 363 |
| 2 × T10 | TP2 | NVFP4 | **4 × 375K** | 4 | 1,024 / 192 | 1,013 / 194 | 582 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,058 / 191 | 1,011 / 191 | 793 |
| 2 × T10 | TP2 | FP8 | **1 × 900K** | 1 | 1,092 / 192 | 1,104 / 192 | — |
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
| 4 × T10 | TP4 | FP8 | **1 × 262K** | 1 | 1,278 / 151 | 1,475 / 153 | — |

· **运行时** · `vllm-2080ti:0.3.8-vllm0.34.0`，Launcher fast 模式与解码 CUDA Graph。

· **KV 与输入** · KV 精度见各行；所有档支持图文输入，图像限制为 512 token。

· **投机解码** · 所有行使用 DFlash2 (n=7)，草稿 KV 为 FP16。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景。4K/128 取三次顺序测试的中位数，32K/512 为单次测试，两者均为单路。测试关闭前缀缓存。最后一列为按 Profile 并发数发送 128 输入 / 8,096 输出请求时的 N 路并发解码。

**模型卡** · [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [Firworks FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [Coder393 INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8) · [Profile 与测试方法](profiles/muse15-30b/README.zh-CN.md)

</details>

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

**v0.3.6 运行时 · MTP/3 与自回归解码**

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
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **1 x 1M** | 1 | 4762 / 138 | 6682 / 135 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **2 x 560K** | 2 | 6174 / 210 | 4871 / 206 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **4 x 280K** | 4 | 4962 / 380 | 4782 / 368 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **1 x 1M** | 1 | 5964 / 300 | 7233 / 292 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) 增量档 | **2 x 560K** | 2 | 5856 / 518 | 4927 / 508 |

· **测试版本** · 双 2080 Ti 与 T10 DCP2 使用 v0.3.5-post4；TP2 × PP2 使用 v0.3.7-post3，FP8 DFlash2 档还叠加 `docker/sm75/patches/qwen4/dflash2-pp2.patch`。

· **KV 与输入** · 所有档支持图文输入（TP2 × PP2 限制图像为 50,176 像素），测速使用纯文本。

· **投机解码** · MTP/3 使用三个草稿 token，DFlash2 使用 n=7（增量档需叠加上述 PP2 补丁）。真实任务的解码速度取决于草稿接受率。

· **吞吐统计** · 表中数值为 prefill / decode tok/s。测试采用高接受率（高草稿命中率）合成续写，decode 数值反映该高命中率场景。T10 每路按表头的输入/输出 token 数测试，单路结果采用引擎延迟。并发 prefill 统计首个请求发出到所有请求收到首 token 期间的总吞吐；并发 decode 统计共同解码窗口内的总吞吐。

**模型卡** · [AutoRound INT4](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Profile 与测试方法](profiles/qwen4-35b-a3b/README.zh-CN.md)

</details>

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

## ❓ 硬件 Q&A

<details>
<summary>为什么测速使用高草稿接受率的合成续写？</summary>

真实任务速度受 prompt、输出类型和任务难度影响很大；同一个需求在中英文下的
草稿接受率也可能完全不同。因此 Profile 标称速度统一采用连续复读、高草稿接受
率的合成续写，给出运行时在当前配置下的极限吞吐，让不同模型、量化和激活路线
可以在同一绝对口径下比较。这些是生产配置，不是刷分配置：仓库路线保持
MTP/3–4 或 DFlash2 `n=7`，以及文档中的 KV/激活设置；如果只为刷分，完全可以
采用 MTP 宽度 16 等低验证成本的非生产设置。
[Launcher 性能测试工作区](docs/launcher-console.zh-CN.md#性能测试)还提供代码、
科学计算、英文科幻小说和中文创作的实测，可观察真实任务速度与合成上限的差距。

</details>

<details>
<summary>推荐的投机解码深度是多少？DFlash2 为什么用 n=7？</summary>

有原生 MTP 的模型使用 **MTP `k=3–4`**；提供 DFlash2 草稿的路线使用
**DFlash2 `n=7`**（`b=8`：1 个 anchor 加 7 个候选）。仓库交付路线遵循这些
默认值：Qwen4 TP2 × PP2 和 NemoChonk 使用 MTP/3，Qwen3.8-27B 使用 MTP/3 或
MTP/4，DFlash2 路线使用 `n=7`。更宽的 MTP 会增加串行草稿与验证成本，却无法
突破接受率平台期。

`DFlash2 n=7` 也不是刷分选择：一个草稿块为 8 个 token（1 个 anchor 加 7 个
候选），Qwen4 与 Qwen3.8 的草稿 checkpoint 均声明 `block_size: 8`，官方
[DFlash2](https://inco.ai/blog/dflash2/) 与 Qwen3.8 的 vLLM 指引也使用 7 个
候选。DFlash2 会并行验证多个位置，单步验证成本高于自回归 MTP；其选择器/
Markov 式设计让增加候选的边际成本相对平缓，因此把 `n` 调低通常没有可感知的
加速，反而可能降低真实任务吞吐。四卡 T10 的 Qwen4 FP8 实测中，Python 解码在
`n=1/3/5/7` 时为 80.4 → 140.5 → 155.9 → 193.1 tok/s；中文创作为
59.6 → 65.7 → 61.6 → 64.7 tok/s（`n=3` 附近饱和，`n=7` 仍接近最佳）。
Qwen3.8 FP8 的 32K/512 合成解码为 70.0 → 132.5 → 198.2 → 261.3 tok/s。
完整实测扫描、表格与图表见[投机解码参考](docs/speculative-decoding.zh-CN.md)。

</details>

<details>
<summary>权重、KV 和激活精度如何权衡质量与速度？</summary>

在同类实现与相同校准条件下，质量/精度大致为
**FP16 > FP8 > INT8 > NVFP4 > INT4**；精度越高通常质量越好，但显存占用、
带宽和算力要求也越高。INT8 激活（W4A8/W8A8）可以利用图灵整数加速，尤其
prefill 阶段提速明显，但推理质量相比 NVFP4 W4A16、FP8 W8A16、INT8 W8A16
等 FP16 激活路线通常会有降低；具体差距取决于 checkpoint、校准数据、量化
算法和任务。质量敏感场景优先选 W4A16/W8A16；性能敏感且模型原生提供时可
使用 W4A8/W8A8（例如 Muse INT4）。仓库默认推荐 FP8 KV 以平衡质量与速度；
上下文敏感场景可选择模型支持的 NVFP4 或 INT4 KV（Qwen4 的 NVFP4 KV、
Muse 的 INT4 KV）。KLD/PPL 对比依赖参考模型和评测集，可参考
[公开的 Qwen3.8-27B NVFP4/INT4 质量与速度对比](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/192)
以及各模型/量化卡片的实测说明。

</details>

<details>
<summary>哪些图灵显卡可以使用仓库 Profile？</summary>

仓库面向显存 16 GB 及以上的图灵显卡。Tesla T10/T4、Quadro RTX 6000 等
16 GB 以上显卡可以使用 `Nx16G` Profile；2080 Ti 22G、TITAN RTX、RTX 8000
除 `2x16G` 外，在容量允许时还可使用 `2x22G` Profile。请按显存和 TP/PP
拓扑选择路线；非参考卡在部署前先做 smoke test 和短测速。

</details>

<details>
<summary>卡间互联有什么要求？</summary>

推荐使用 NVLink，以获得最佳的 prefill、多流和并发吞吐。PCIe P2P 是支持的
基线；使用前请确认 P2P 已启用，并按实际平台拓扑测速后再选择 Profile。如果
机器既没有 P2P 也没有 NVLink，请看下一条解答。

</details>

<details>
<summary>没有 PCIe P2P 或 NVLink 可以用吗？影响多大？</summary>

可以。运行时会根据当前平台适配可用的通信路径。现代 CPU 平台上，小并发
decode 在有无卡间直连时的速度差异通常在测量误差级别。仍然推荐满速 PCIe
P2P 或 NVLink：prefill、大 batch/高并发和多实例流量会明显受益，直连也能
降低 CPU 负担。不同拓扑下 Profile 能达到的吞吐可能不同，生产部署前建议按
实际连接做一次 smoke test 和短测速。

</details>

<details>
<summary>宿主机需要强 CPU 或大内存吗？</summary>

现代单核性能和较低平台延迟会影响调度与 prefill；额外内存主要帮助构建、
下载和 compile cache。模型相关的内存需求见下一条。

</details>

<details>
<summary>系统内存需要多少？</summary>

取决于模型。带 N-gram/PLE 的模型（例如 Qwen4 架构、DeepSeek 架构）内存需求
更高，因为 N-gram 查找数据常驻主机内存；内存越大越好，最优是把尽可能完整
的 N-gram 数据放进内存。仓库也提供 SSD 直读机制，可显著降低内存需求，但仍
需要一部分内存作为 N-gram 查找表的缓存区域。新架构模型建议至少 32 GB 系统
内存；DDR3 或更新平台即可，内存代际不是主要瓶颈，更快的内存有助于降低查找
与调度延迟。

</details>

<details>
<summary>可以混用 11 GB 和 22 GB 卡吗？</summary>

文档中的 27B/35B TP=2 路线不行：这些路线使用同规格卡，TP 受较小 rank 限制；
建议成对使用高显存 TU102 卡。

</details>

<details>
<summary>CUDA 和 PyTorch 版本有什么要求？</summary>

宿主机需要 Python 3、NVIDIA Container Toolkit 和兼容驱动。默认镜像使用
PyTorch 2.14.0 与 CUDA 13.0；NemoChonk 使用 PyTorch 2.14.0 与 CUDA 13.2。

</details>

<details>
<summary>散热和存储有什么要求？</summary>

保持散热与供电稳定，并为模型权重和编译缓存预留足够的 SSD 空间。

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

SWA 下一轮 KV 保留移植自
[lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)，
遵循 Apache-2.0 许可证（commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7`）。
