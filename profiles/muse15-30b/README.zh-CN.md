# Muse-Glimmer 1.5 30B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/muse15-30b/
├── int4_w4a8/
│   ├── 2x16G/
│   │   └── tp2/
│   └── 2x22G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x16G/
│   │   └── tp2/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── int8_w8a8/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
└── fp8_w8a16/
    └── 4x16G/
        ├── tp2pp2/
        └── tp4/
```

## int4_w4a8

权重 [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,561,356 | 2,290.12 / 181.97 | 2,472.57 / 182.78 | — |
| [dflash2-int4kv-2x650K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 650,000 | 1,308,349 | 2,337.94 / 177.87 | 2,474.87 / 180.01 | 314.56 |
| [dflash2-int4kv-4x262K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 262,144 | 1,077,111 | 2,438.13 / 180.23 | 2,441.45 / 182.30 | 469.02 |
| [dflash2-fp8kv-2x400K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 908,714 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |

W4A8 语言投影配合按 token 动态量化的 INT8 激活，全局层使用 INT4 group32 KV 或改用 FP8 KV；自动 KV 分配并支持图文输入。4 路 4 × 262K 档使用 `GPU_UTIL=0.89` 和 16 MiB 暂存预算，已启用分页暂存 INT4 FlashInfer FA2 prefill；其 4 × 262K 吞吐与满上下文分页暂存路径检查由当前开发树构建的预发布测试镜像测得（在 `vllm-2080ti:0.3.8-vllm0.34.0` 上替换本分支 `int4_fi_prefill.py`），在最终镜像重建前不能视为已发布最终镜像结论。该档已从 `dflash2-fp8kv-2x262K-text-image.env` 改名为 `dflash2-fp8kv-2x400K-text-image.env`；保存的 launcher 状态、`--profile-file` 和脚本中的旧路由名会解析到新档（早期 2 × 262K 测速与冷 prefill 结果仍保留在[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md#2xt10--int4)）。FP8 KV 2 × 400K 档改编自 [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)（`7851c990`，Apache-2.0），并按本仓库 route schema 与自动 KV 分配调整。4K/128 取三次中位数，32K/512 测一次，最后一列为 N 路并发解码。该 FP8 KV 档通过两路全上下文压力测试（各 399,900-token 提示与 16 token 输出，两路均返回 HTTP 200，无 OOM、无预抢占）；1280×960 图像卡片检查（1,532 图像 token）读出两段 OCR 文字和全部颜色、识别出三角形与矩形，但把蓝色圆形描述为“oval”（严格匹配“circle”失败，早期 2 × 262K 探测同样如此）。匹配的 INT4 group32 2 × 650K 基线通过 4K/32K/并发测试、`GPU_UTIL=0.90` 下的满上下文 2 × 650K 压力检查与严格的小图卡片检查，两者均通过文本检查（见[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md#2xt10--int4)）。

开启前缀缓存并启用可选的 SWA 下一轮保留（全局 launcher 设置 `--prefix-cache-retention-interval 17920 --prefix-cache-next-turn-retention 1`）时，1x1M 路线在 2xT10 贪心多轮实测中第 2 轮复用 7,094 个提示中的 7,040 个 token，第 3 轮复用 7,137–7,138 个中的 7,104 个，未缓存第 2 轮 token 从 246 降至 54；见[启动指南](../../docs/non-interactive-launch.zh-CN.md#swa-下一轮前缀保留)。该选项默认关闭。

DFlash 路线还支持可选的 `VLLM_DFLASH_PREP_SEQ_LENS` 开关（默认 `0` 关闭；`1` 复用精确预取的 `seq_lens`，`2` 每次复用都校验）。在 2 × T10 INT4 路线的固定 token A/B 中，模式 1 在 12 个一致性用例里与 baseline token ID 完全一致，4K/128 与 32K/512 decode 分别提升 20.5% 和 25.1%，prefill 无回退；可通过 `--set VLLM_DFLASH_PREP_SEQ_LENS=1` 启用。测试方法、缓存 prompt 行为及被拒绝的 3D attention 变体见 [DFlash 精确 seq_lens 预取](../../docs/muse-glimmer-benchmarks.zh-CN.md#dflash-prep-seq-lens)。

在 2 × T10 上对 DFlash2 `n=15` 与已交付 `n=7` 的 Launcher 真实任务、GSM8K 和 HumanEval 补充对比见 [Muse-Glimmer DFlash2 投机宽度](../../docs/muse-glimmer-dflash2-width.zh-CN.md)；发布的默认值仍为 `n=7`。

### 2x22G

在 2x2080Ti 22 GiB 上测试（3 × 1M 档报告）。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,105,272 | 3,599.73 / 258.30 | 3,121.66 / 261.99 | 516.57 |

2 × 2080 Ti 22 GiB 三路档使用 `MAX_BATCHED_TOKENS=2048` 与 `GPU_UTIL=0.92`；报告的启动 KV 池为 3,105,272 token（3.11× 1,000,000），可通过 3 × 1,000,000 并发准入检查。参考数据在开启前缀缓存且 benchmark 使用唯一前缀的条件下测得：4K/128 与 32K/512 为单路 prefill / decode tok/s，最后一列为 3 路 128/8096 共享解码区间合计 decode tok/s。图像冒烟通过。该配置依据这份 2 × 2080 Ti 22 GiB 报告加入；报告未包含满上下文 3 × 1M 压力检查。

## nvfp4_w4a16

权重 [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,659,521 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,699 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,620,501 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,016,025 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |

NVFP4 权重搭配 NVFP4 或 FP8 目标 KV、DFlash2/7、FP16 草稿 KV 和自动 KV 分配，运行于 2 × T10。4K/128 与 32K/512 为单路结果，最后一列为 N 路并发解码。

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 调度（tokens / step） | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 4,099,284 | — | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,885,972 | — | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,530,452 | — | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |

TP2 × PP2 与 TP4 NVFP4 路线，使用 DFlash2/7、FP16 草稿 KV 和 FULL decode CUDA Graph。4K/128 与 32K/512 为单路结果，最后一列为 N 路并发解码。

## int8_w8a8

权重与内置草稿 [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x750K-text-image.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 750,000 | 1,512,735 | 1,576.15 / 110.42 | 2,187.74 / 110.49 | 187.56 |
| [dflash2-fp8kv-1x262K-text-image.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,287.13 / 152.03 | 1,427.61 / 154.44 | — |

Coder393-EfficientThink INT8 权重，搭配 v0.3.8 W8A8 路径（`QUANTIZATION=humming`；默认 `VLLM_SM75_WINT8_LINEAR=auto` 让 W8A8 层继续走 Humming 引擎，仅符合条件的 W4 `pack-quantized` 层自动升级到通用 `vllm_sm75_wint8` 后端；设置 `force` 或显式 `--quantization sm75_wint8` 可将 W8 层切换到通用路径，`off` 强制 Humming）、FP8 主 KV、DFlash2/7 和 FULL decode CUDA Graph；需要仓库 Dockerfile 中的 Humming epilogue 补丁。TP2 × PP2 使用 31/21 层分区和自动 KV 分配（`GPU_UTIL=0.91`）；TP4 现使用自动 KV 分配（`GPU_UTIL=0.93`，948,782 token，3.62× 262,144）。上表记录 v0.3.8 Humming 基线。后续针对通用后端的一次优化复测中，在同一 PCIe switch 的 4 × T10 上强制 W8 的 4K/128 为 1,285.13 / 137.91 tok/s，32K/512 为 1,435.75 / 140.48；匹配 Humming 对照为 1,320.28 / 143.56 与 1,477.88 / 145.34（prefill 慢 2.7–2.9%，decode 慢 3.3–3.9%），因此发布 W8A8 档默认保留 Humming 引擎。4K/128 取预热后三次合成续写的中位数。两档均通过图像卡片 OCR/颜色/形状检查，并按标称并发通过 65,158-token 自然填充存档密钥检索检查（TP4 单路、TP2 × PP2 双路并发）。完整对比与 Muse INT4 测试镜像回归结果见[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md#sm75-通用-w8a8w4a8-后端对比)。

## fp8_w8a16

权重 [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,283,030 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |

Firworks W8A16 权重和 Meta BF16 DFlash2 草稿，支持 TP2 × PP2 与 TP4、自动 KV 分配。4K/128 与 32K/512 为单路结果；2 × 560K 行给出两路 128/8096 的 N 路并发解码。

## 说明

### 通用说明

- v0.3.8 的 NVFP4、FP8 KV、INT4 和 INT8 路线均为多模态（`MESSAGE_TYPE=text+image`）；NVFP4、FP8 KV、INT4 与 INT8 全部使用自动 KV 分配（已移除 `KV_CACHE_MIB`）：INT8 TP2 × PP2 使用 `GPU_UTIL=0.91`，TP4 使用 `GPU_UTIL=0.93`（948,782 token，3.62× 262,144）。图像使用检查点默认 token 处理（`processor_config.json` 中 `max_image_tokens` 为 4096；v0.3.8 移除此前 profile 的 512 token 覆盖以保留细节）。在 1280×960 图像卡片（1,532 图像 token）上，INT4 FP8 KV 2 × 400K 档读出两段 OCR 文字和全部颜色，并识别出三角形与矩形，但把蓝色圆形称为“oval”；因此严格匹配“circle”失败，早期 2 × 262K 路线同样如此。启动 KV 容量为 908,714 token。模型原生上下文为 1,048,576 token（`max_position_embeddings`）。
- 在显存紧张的 16 GiB `SKIP_MM_PROFILING=1` 路线上，如果发送超高分辨率或多图 prompt 时视觉激活接近 OOM，可通过 Launcher Console（`Max image tokens per image`）或 `--set MM_PROCESSOR_KWARGS='{"images_kwargs":{"max_image_tokens":512}}'` 重新设置每图上限；v0.3.8 默认不设上限。
- Muse-Glimmer 图文路线支持磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）。v0.3.8 镜像将引擎内的 `OffloadingConnector` 排除在 vLLM 的分离式 KV consumer 判定之外，使多模态编码器预算保持 4,096 token，而不是被抬高到导致启动 OOM 的 76,800（[#324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)）。
- Muse 视觉 MLP 在 TP rank 间做张量并行分片：2 × T10 上每卡模型加载从 12.09 GiB 降到 10.68 GiB，自动 KV 容量高于 3.2 GiB；4 × T10 FP8 TP4 1 × 1M 每卡加载 10.58 GiB（原 12.68 GiB），配合 `SKIP_MM_PROFILING=1` 与 `GPU_UTIL=0.92` 可在视觉塔启用时准入 1M token。
- v0.3.8 数据使用最终 `vllm-2080ti:0.3.8-vllm0.34.0` 镜像，在 Tesla T10 上以 Launcher fast 模式、关闭前缀缓存、合成续写运行：三次顺序 4K/128（取中位数）、一次 32K/512，以及按 Profile 并发数执行一次满并发 128/8096。INT8 行使用由仓库 Dockerfile 构建的 v0.3.8 镜像，已包含 `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`。4K/128 与 32K/512 为单路结果，最后一列为 N 路并发解码。所有行除特别说明外使用 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。2 × T10 单路 Profile 设置 `MAX_BATCHED_TOKENS=1024`，多路 Profile 为 512；4 × T10 Profile 为 1024，TP4 NVFP4 Profile 为 2048。启动 KV 容量来自引擎分配和并发准入检查。[测试方法与历史数据](../../docs/muse-glimmer-benchmarks.zh-CN.md)

### 2x16G 配置

- 配置使用 2 × 16 GiB T10、TP2、DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。原生上下文为 1,048,576 token，单路档为 1 × 1M，多路档为 2 × 750K、4 × 375K、8 × 170K 以及 INT4 2 × 650K、4 × 262K；FP8 KV 档为 1 × 900K，INT4 FP8 KV 档为 2 × 400K。
- INT4 语言投影使用 Humming W4A8 和按 token 动态量化的 INT8 激活；NVFP4 权重使用 Humming W4A16 和 W4A4。INT4 在全局层保存 group32 KV、滑窗层保存 FP16 KV；符合条件的 prefill 批次在每卡 `MUSE_INT4_FLASHINFER_STAGING_MIB` 预算内将 KV 页暂存为 FP16 交给 FlashInfer（Launcher 级设置，不写入路线 Profile；TP2 默认 32 MiB，每块可容纳 4,096 个 FP16 页，即 65,536 个 token）。4 路 4 × 262K 档在 `GPU_UTIL=0.89` 下按 16 MiB（2,048 页 / 32,768 token）验证以保留运行时余量，需要同等余量时在 Launcher 中设为 16。超过暂存预算的 KV 前缀会按页切分为不超过该预算的块，逐块交由 FlashInfer 计算，再以 float32、base-2 LSE 在线 softmax 合并（非因果前缀块加请求末尾的因果块）；解码及不满足条件的批次仍使用 Triton。该暂存路径支持调度器准入的任意并发 prefill 批次，并根据当前 plan 形状通过 `workspace_size()` 分配共享的 FlashInfer float workspace 和每个 wrapper 的 int workspace，而不是固定分配；plan 槽位按活跃形状动态增长（接口不可用时回退 64 MiB float / 8 MiB int 默认分配）。并发度交由 profile 的 `MAX_NUM_SEQS` 与 `GPU_UTIL` 约束，不再设置运行时序列数上限。因此 4 路 4 × 262K 档现在走暂存 FlashInfer FA2 prefill。暂存 prefill 要求使用自动 KV 分配，或显式 `KV_CACHE_MIB` 在单路时不超过 2048 MiB、多路时不超过 1792 MiB；更大的显式预算会继续走 Triton INT4 路径。INT4 FP8 KV 档选择 `KV_CACHE_DTYPE=fp8`，走原生 FlashInfer FP8 prefill 路径，不使用 INT4 分页暂存路径。
- INT4 group32 KV 档使用自动 KV 分配：`GPU_UTIL=0.92` 为 1 × 1M 提供 1,561,356 个启动 KV token（1.49×），`GPU_UTIL=0.90` 为 2 × 650K 提供 1,308,349 token（2.01× 650,000）。2 × 650K 档此前使用 `GPU_UTIL=0.91`（1,381,687 token），但在 64K/256 请求的 DFlash2 隐状态暂存阶段 OOM；`0.90` 增加了 prefill 余量并通过满上下文双路并发检查。4 路 4 × 262K 档使用 `GPU_UTIL=0.89`，分配 1,077,111 个启动 KV token（4.11× 262,144），并通过满上下文 4 路并发检查。INT4 FP8 KV 2 × 400K 档在 `GPU_UTIL=0.91` 下分配 908,714 个启动 KV token（2.27× 400,000）；早期 2 × 262K 版本在 `GPU_UTIL=0.94` 下曾扩大到 1,007,175 token 并在首个 4K prefill OOM，因此该档采用与双路档一致的显存余量。显存余量更大的机器可加 `--set MUSE_INT4_FLASHINFER_STAGING_MIB=64`（或在 Launcher → 设置 → 缓存中修改）并用 `--print-config` 查看实际值；原生构建可设置 `VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB`。该值是 Launcher 级的每个分块 FP16 暂存预算，默认 32 MiB，不写入路线 Profile；4 路 4 × 262K 档按 16 MiB 验证。
- NVFP4、FP8 KV 与 INT4 档设置 `SKIP_MM_PROFILING=1`，跳过多模态 profiling 峰值但推理时仍启用视觉塔。8 × 170K 档使用 `GPU_UTIL=0.925` 为 8 路 CUDA Graph 和 prefill 留出余量；其余自动 KV NVFP4/FP8 TP2 档使用 0.94，INT4 档使用 0.92（1 × 1M）、0.90（2 × 650K）、0.89（4 × 262K）和 0.91（FP8 KV 2 × 400K）。图文 NVFP4 与 INT4 档均通过严格的小图卡片 OCR/颜色/形状冒烟检查；在 1280×960 大图（1,532 图像 token）上，INT4 FP8 KV 2 × 400K 档读出两段 OCR 文字和全部颜色、识别出三角形与矩形，但把蓝色圆形描述为“oval”（严格匹配“circle”失败，早期 2 × 262K 探测同样如此）。表中 INT4 FP8 KV 2 × 400K 档及其匹配 INT4 KV 基线对照已在最终镜像上复测，详见[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md#2xt10--int4)。

### 4x16G FP8 与 NVFP4 配置

- FP8 使用 Firworks W8A16 权重和 Meta BF16 DFlash2 草稿；NVFP4 使用 Meta 的 NVFP4 权重及对应 DFlash2 草稿。v0.3.8 配置移除固定 KV 预算，支持图文输入和默认图像 token 处理；TP2 × PP2 使用 `GPU_UTIL=0.92` 为流水线 KV 和 CUDA Graph 留出余量，8 × 512K 与全部 TP4 NVFP4 档使用 0.90，FP8 TP4 1 × 1M 使用 `SKIP_MM_PROFILING=1` 和 0.92。
- 4 × 1M NVFP4 档使用 32/20 分层，并发 prefill 上限 256 token、每步调度一次；8 × 512K 档使用 31/21 分层和 Launcher 默认的 128-token 上限、每 4 步间隔。两档均为图文输入，并分别使用 `GPU_UTIL=0.92` 和 0.90。视觉 MLP 在 TP2 × PP2 的两个 TP rank 间做张量并行分片，降低 PP0 模型加载并提高 FP8 TP2 × PP2 启动 KV 容量；NVFP4 TP2 × PP2 路线仍由第二级流水线限制共享 KV token 上限。全部 TP4 NVFP4 运行使用同一 PCIe switch 下的 4 × T10、DFlash2/7 与 FP16 草稿 KV、`FULL_DECODE_ONLY` 解码 CUDA Graph、关闭前缀缓存、图文输入、每步 512-token prefill 上限和 0.90 显存利用率为 DFlash2 图捕获留出余量。
- v0.3.8 的 FP8 实测使用同一 PCIe switch 下的 T10（TP2 × PP2 与 TP4 各一组）、Launcher fast 模式、DFlash2/7 与 FP16 草稿 KV、`FULL_DECODE_ONLY` 解码 CUDA Graph、关闭前缀缓存、图文输入和每步 512-token prefill 上限。TP4 1 × 1M 每卡加载 10.58 GiB，准入 1,067,528 个 KV token（1.02×）。图文 FP8 TP4 路线通过图像卡片 OCR/颜色/形状冒烟检查；NVFP4 表格保留固定预算时期的历史实测，见[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md)。

### 4x16G INT8 配置

- Coder393-EfficientThink 权重对量化语言模型投影使用逐通道 INT8 权重和按 token 动态量化的 INT8 激活。目标检查点使用 `INT8` 目录，草稿使用 `INT8/DFlash-2`。
- 由仓库 Dockerfile 构建的 v0.3.8 镜像（vLLM 0.34.0、CUDA 13.0）已应用 Humming epilogue 补丁 `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`，并通过 `QUANTIZATION=humming` 选择 Humming。SM75 补丁在将 INT32 累加器收窄为 FP16 之前，以 FP32 应用逐通道权重缩放；未打补丁的镜像会使 INT8 TP2 × PP2 输出崩坏。默认镜像还安装通用 `vllm_sm75_wint8` 后端（`docker/sm75/runtime/w_int8/`）；默认 `VLLM_SM75_WINT8_LINEAR=auto` 仅自动升级符合条件的 W4 层，W8A8 仍走 Humming；`force` 或显式 `--quantization sm75_wint8` 可将 W8 层切换到通用路径，`off` 在 Humming 配置上强制走上游 Humming；不支持的 schema 保持 Humming 回退。测试使用同一 PCIe switch 下的 T10（TP4 与 TP2 × PP2 各一组）、FP8 主 KV、FP16 草稿 KV、DFlash2/7 和 `FULL_DECODE_ONLY` 图捕获。TP4 使用自动 KV 分配（`GPU_UTIL=0.93`，948,782 启动 KV token，3.62× 262,144；`GPU_UTIL=0.94` 也通过并分配到 995,328 token，选 0.93 保留一档余量）。TP2 × PP2 使用 `GPU_UTIL=0.91`、31/21 层分区和自动 KV 分配；PP0/PP1 每卡模型加载分别为 10.57/10.65 GiB，KV 池 3.18 GiB（1,512,735 token，2.02× 750K）。31/21 分区在分区扫描中提供最高 KV 容量；`GPU_UTIL=0.91` 在 0.92 预热 OOM 后为激活显存留出余量。
- 吞吐取每个长度预热后三次合成续写的中位数，关闭前缀缓存。每个实测请求均匹配预期 token 序列；输入、输出长度均为每路值，吞吐为合计 tok/s。并发解码使用完整共享解码窗口；上下文上限来自启动 KV 分配与准入。[测速辅助脚本](../../tools/profile_request.py)
- 两档均通过图像卡片 OCR/颜色/形状检查；65,158-token 自然填充检索在 TP4 单路和 TP2 × PP2 双路并发下均通过，吞吐与探测运行的服务日志均无 KV 抢占记录。检索请求走 `/v1/chat/completions`，设置 `reasoning_effort=low` 和 `include_reasoning=false`，并要求最终回答字段包含指定密钥。

## 准备模型

下载 Coder393-EfficientThink INT8 权重和内置草稿：

```bash
hf download nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --revision c1d003d164cdfd63707f16b9da961f2ce5015018 \
  --include 'INT8/*' --local-dir ./models/Muse-Coder393
```

## 启动

NVFP4、FP8 和 INT8 路线先运行 `./build.sh`；INT4 配置使用同一构建，并需匹配的 INT4 权重与草稿。v0.3.8 镜像通过 `docker/sm75/Dockerfile` 应用 Humming epilogue 补丁（`docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`），并安装通用 SM75 W8A8/W4A8 算子（`docker/sm75/runtime/w_int8/`），默认构建已包含 INT8 修复和通用分发。同一默认镜像还应用 `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch`，对 128 行的 FP8 校验步选择 64 行 SM75 FlashInfer FA2 Q tile（见[测速参考](../../docs/muse-glimmer-benchmarks.zh-CN.md)）。Muse fractional-Q4 检查点保留现有 `libw4a8.so` W4A8 快速路径。

2 × T10 多模态 NVFP4 1 × 1M：

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

4 × T10 FP8（先 TP2 × PP2，后 TP4）：

```bash
./launcher.sh --profile muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

```bash
./launcher.sh --profile muse15-30b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

4 × T10 NVFP4（先 TP2 × PP2，后 TP4）：

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

使用 `dflash2-nvfp4kv-4x1M-text-image.env` 时，传入 `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` 复现四路测速调度设置。

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

INT8 Coder393 TP2 × PP2（单路请选择表中的 TP4 Profile）：

```bash
profile=muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env
model_dir="$PWD/models/Muse-Coder393/INT8"
./launcher.sh --profile "$profile" --model-dir "$model_dir" \
  --speculative-model "$model_dir/DFlash-2" --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --long-prefill-token-threshold 512 \
  --prefill-schedule-interval 1
```

## quality

`quality/` 目录保存质量优先的路由，不是最大上下文路由；当匹配时，Launcher Console 的自动匹配会优先选用 quality 路由作为质量优先默认，常规路由仍可选择以获得最大上下文与吞吐。

### 2x16G

| Profile | 目标 KV | 草稿 KV | 投机解码 | 并发 × 每请求上下文 |
| --- | --- | --- | --- | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 |

INT4 权重、FP8 目标 KV、FP16 草稿 KV。INT4 KV 与 hybrid KV 路由不纳入 quality 目录。
