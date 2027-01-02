# Muse-Glimmer 1.5 30B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

Muse Profile 先按质量档位、再按权重类型组织：`muse15-30b/{quality,normal,fast,aggressive}/<量化类型>/<硬件>/<拓扑>/<路线>.env`。`quality/` 存放所有 Muse 量化的全关基线 Profile（INT4 W4A8、NVFP4 W4A16、INT8 W8A8 与 FP8 W8A16）。`normal/`、`fast/`、`aggressive/` 目前只随仓提供已验证的 INT4 W4A8 Profile；其他量化请使用 `quality/` 下的基线档，需要时可通过 `--set`/环境变量或本地 Profile 自行开启对应开关。

```text
profiles/muse15-30b/
├── quality/
│   ├── int4_w4a8/
│   │   ├── 2x16G/tp2/
│   │   └── 2x22G/tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/tp2/
│   │   ├── 2x22G/tp2/
│   │   └── 4x16G/
│   │       ├── tp2pp2/
│   │       └── tp4/
│   ├── int8_w8a8/
│   │   └── 4x16G/
│   │       ├── tp2pp2/
│   │       └── tp4/
│   └── fp8_w8a16/
│       └── 4x16G/
│           ├── tp2pp2/
│           └── tp4/
├── normal/
│   └── int4_w4a8/
│       ├── 2x16G/tp2/
│       └── 2x22G/tp2/
├── fast/
│   └── int4_w4a8/
│       └── 2x16G/tp2/
└── aggressive/
    └── int4_w4a8/
        └── 2x16G/tp2/
```

## Muse 分级

下表汇总已验证的 INT4 W4A8 档位。所有 Muse Profile 都使用相同的四个顶层档位目录；`quality/` 同时存放 NVFP4、INT8 与 FP8 的基线 Profile。

| 档位 | 调优开关 | 上下文 Profile | 相对基线的输出 | 解码收益 | 额外显存 |
| --- | --- | --- | --- | --- | --- |
| `quality/` | 全关 | 2 × 400K 与 2x22G 1 × 1M FP8 KV | 基线参考 | — | — |
| `normal/` | 仅提前规划（`VLLM_DFLASH_PREP_SEQ_LENS=1`） | 保留现有 2 × 400K、2 × 500K、1 × 1M、4 × 220K 与 2x22G 3 × 1M 档 | 逐字节一致 | 约 +11%～14% | 每个活跃 wrapper 懒分配约 2 MiB GPU + 2 MiB pinned host |
| `fast/` | 合并门控 + 提前规划（`VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1`、`VLLM_DFLASH_PREP_SEQ_LENS=1`） | 2 × 350K FP8 KV | 逐字节一致 | 约 +17%～20% | 每卡多 +0.50 GiB 常驻显存；2 × 350K 下为 723,434 tokens（较同上下文 868,308 下降 16.7%；较 2 × 400K 的 877,872 下降 17.6%） |
| `aggressive/` | 三项全开，新增 `VLLM_TRITON_NONCAUSAL_SPLITK=1` | 保留现有 2 × 350K 与 3 × 220K FP8 KV 档 | 部分开放题贪心轨迹可能分叉 | 约 +22%～30% | 与 `fast/` 相同的 +0.50 GiB/GPU |

`normal/` 是默认档：只开启 DFlash 提前规划，保住所有现有 INT4 上下文预算，输出逐字节一致。`fast/` 增加 W4A8 输出门控合并并配合较小的 2 × 350K 上下文预算；`aggressive/` 保留之前的 fastdecode 档并开启 split-K，作为最高解码速度选项。三个开关都需要 #425/#426/#427 对应的 SM75 运行时补丁；未包含补丁时 Profile 按原路径运行且开关被忽略。

## quality

`quality/` 是所有 Muse 量化的全关基线档：INT4 W4A8、NVFP4 W4A16、INT8 W8A8 与 FP8 W8A16。此档保持三个调优开关全关。其他量化目前只随仓提供该基线档；如需体验 `normal/`、`fast/`、`aggressive/` 档，用户可自行通过 `--set`/环境变量或本地 Profile 开启对应开关。

### int4_w4a8


权重 [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

#### 2x16G

| Profile | 目标 KV | 草稿 KV | 投机解码 | 并发 × 每请求上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 | 877,872 | 2,579.40 / 203.04 | 2,291.98 / 206.43 | 381.27 |

#### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,317,194 | 3,758.28 / 273.23 | 3,241.66 / 275.51 | — |

1 × 1M FP8-KV 档在 v0.3.10 镜像上测得：每卡 260 W、NVLink 桥、启动器 `fast` 模式、开启前缀缓存，为 4 次启动的中位数。单个请求（1,047,239 个 prompt tokens、64 个输出 tokens）可完整运行，含 16 张 1,792 × 1,792 图片的请求也可完整运行。请保持 `GPU_UTIL=0.90`：设为 0.94 时，首张该尺寸的图片就会使服务器显存不足。

### nvfp4_w4a16

权重 [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

#### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,652,574 | 1,395.64 / 197.56 | 1,262.47 / 199.79 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,203 | 1,329.57 / 197.99 | 1,185.71 / 199.10 | 373.59 |
| [dflash2-nvfp4kv-4x375K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,619,061 | 1,328.19 / 199.40 | 1,176.79 / 199.92 | 592.04 |
| [dflash2-nvfp4kv-8x170K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,331.11 / 198.51 | 1,185.07 / 194.73 | 796.79 |
| [dflash2-fp8kv-1x900K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,011,828 | 1,394.86 / 196.48 | 1,305.04 / 197.85 | — |

#### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,514,138 | 1,605.94 / 258.80 | 1,490.32 / 266.74 | — |

1 × 1M FP8-KV 档在 v0.3.10 镜像上测得：每卡 260 W、NVLink 桥、启动器 `fast` 模式、开启前缀缓存，为 4 次启动的中位数。单个请求（1,047,239 个 prompt tokens、64 个输出 tokens）可完整运行，含 16 张 1,792 × 1,792 图片的请求也可完整运行，均使用该 Profile 的 `GPU_UTIL=0.94`。数据使用 [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) 权重，即官方权重的修改版，配置相同。未对官方权重做基准测试。

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 调度（tokens / step） | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,637.03 / 169.32 | 1,720.39 / 171.66 | 516.45 |
| [dflash2-nvfp4kv-8x512K-text-image.env](quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,660.63 / 168.94 | 1,782.15 / 170.14 | 713.11 |
| [dflash2-nvfp4kv-2x1M-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 3,956,724 | — | 1,456.85 / 222.46 | 1,384.27 / 230.96 | 410.68 |
| [dflash2-nvfp4kv-4x512K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,749,863 | — | 1,458.06 / 220.99 | 1,385.54 / 231.40 | 679.39 |
| [dflash2-nvfp4kv-8x256K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,405,400 | — | 1,453.56 / 221.30 | 1,387.10 / 230.53 | 915.30 |

### int8_w8a8

权重与内置草稿 [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

#### 4x16G

在 4xT10 上测试。

| Profile | 线性 kernel | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x500K-text-image.env](quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env) | Humming（默认） | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,226,273 | 2,058.37 / 111.20 | 2,252.49 / 112.36 | 204.84 |
| [dflash2-fp8kv-2x500K-text-image-wint8.env](quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,215,104 | 2,137.79 / 112.65 | 2,341.34 / 113.77 | 206.67 |
| [dflash2-fp8kv-1x262K-text-image.env](quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | Humming（默认） | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,568.79 / 167.49 | 1,501.91 / 172.61 | — |
| [dflash2-fp8kv-1x262K-text-image-wint8.env](quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 944,335 | 1,667.77 / 162.44 | 1,593.46 / 166.48 | — |

`-wint8` 变体显式使用自研 SM75 W8A8 per-warp kernel
（`VLLM_SM75_WINT8_LINEAR=force`）；默认档继续使用 Humming。两者均为
W8A8 路线。在 2026-12-31 同场复测中，`-wint8` 让 TP2 × PP2 的
prefill/decode 提升约 4%/1%，TP4 的 prefill 提升约 6%，但 TP4 decode 降低约 3–4%。

### fp8_w8a16

权重 [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,511.92 / 111.44 | 1,697.00 / 111.95 | — |
| [dflash2-fp8kv-2x560K-text-image.env](quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,206,997 | 1,513.43 / 112.80 | 1,708.29 / 113.64 | 205.51 |
| [dflash2-fp8kv-1x1M-text-image.env](quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,317.64 / 166.85 | 1,266.52 / 171.00 | — |

## normal

默认 INT4 档：仅开启提前规划，保留原有上下文预算。

### 2x16G

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,510,918 | 2,549.43 / 227.25 | 2,293.08 / 185.94 | — |
| [dflash2-int4kv-2x500K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 500,000 | 1,227,355 | 2,555.54 / 222.39 | 2,297.40 / 183.43 | 342.84 |
| [dflash2-int4kv-4x220K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 220,000 | 899,243 | 2,551.11 / 227.62 | 2,287.99 / 179.48 | 458.64 |
| [dflash2-fp8kv-2x400K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 877,872 | 2,583.92 / 231.08 | 2,293.37 / 205.06 | 376.68 |

### 2x22G

2x2080Ti 22 GiB Profile；需要 22 GiB 硬件进行复测。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](normal/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,462,470 | — | — | — |

## fast

合并门控 + 提前规划，关闭 split-K；输出与默认路线逐字节一致，合并门控带来 +0.50 GiB/GPU 代价并压缩 KV 容量。

### 2x16G

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,288.00 / 240.11 | 2,269.00 / 242.55 | 428.49 |

## aggressive

三个开关全开，包含 Triton 非因果 split-K；保留之前的 fastdecode 档。split-K 可能改变低位 FP16 舍入，并在部分开放题上改变贪心轨迹。

### 2x16G

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,131.71 / 255.69 | 2,269.87 / 257.39 | 441.99 |
| [dflash2-fp8kv-3x220K-text-image.env](aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | text+image | 3 × 220,000 | 685,346 | 2,306.46 / 256.63 | 2,296.76 / 258.66 | 452.96 |

## Launcher 真实任务

Launcher Console 四个真实任务（代码、科学计算、英文科幻小说、中文武侠小说）：约 2K 输入、16K 输出上限、`thinking=low`、贪心 `temperature=0`、单路请求，预热后取三轮中位数；2 × T10 TP2、关闭 Prefix Cache、`MAX_BATCHED_TOKENS=1024`、`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。下方受控消融四组均使用 2 × 350K FP8-KV 路线，仅改变三个调优开关。

| 配置 | 任务 | Prefill tok/s | 正文 decode tok/s | 思考链 decode tok/s | 草稿接受率 / 长度 | 输出 / 思考 tokens | 总耗时 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| quality（全关） | 代码 | 2,550.4 | 171.73 | 81.65 | 61.0% / 5.27 | 770 / 176 | 7.32 |
| quality（全关） | 科学计算 | 2,513.8 | 174.14 | 152.14 | 75.3% / 6.27 | 558 / 242 | 4.73 |
| quality（全关） | 英文科幻 | 2,534.7 | 72.96 | 95.34 | 27.3% / 2.91 | 631 / 80 | 9.98 |
| quality（全关） | 中文武侠 | 2,537.0 | 43.06 | 67.09 | 11.7% / 1.82 | 578 / 120 | 13.98 |
| normal（仅提前规划） | 代码 | 2,573.8 | 190.61 | 90.48 | 61.0% / 5.27 | 770 / 176 | 6.76 |
| normal（仅提前规划） | 科学计算 | 2,544.5 | 193.66 | 169.21 | 75.3% / 6.27 | 558 / 242 | 4.37 |
| normal（仅提前规划） | 英文科幻 | 2,555.0 | 80.88 | 105.93 | 27.3% / 2.91 | 631 / 80 | 9.17 |
| normal（仅提前规划） | 中文武侠 | 2,564.4 | 47.89 | 74.59 | 11.7% / 1.82 | 578 / 120 | 12.73 |
| fast（合并门控 + 提前规划） | 代码 | 2,596.2 | 201.45 | 95.63 | 61.0% / 5.27 | 770 / 176 | 6.46 |
| fast（合并门控 + 提前规划） | 科学计算 | 2,558.4 | 204.80 | 178.96 | 75.3% / 6.27 | 558 / 242 | 4.19 |
| fast（合并门控 + 提前规划） | 英文科幻 | 2,580.7 | 85.54 | 111.99 | 27.3% / 2.91 | 631 / 80 | 8.76 |
| fast（合并门控 + 提前规划） | 中文武侠 | 2,574.5 | 50.60 | 78.81 | 11.7% / 1.82 | 578 / 120 | 12.12 |
| aggressive（三项全开） | 代码 | 2,607.8 | 222.09 | 101.35 | 63.0% / 5.41 | 780 / 176 | 6.14 |
| aggressive（三项全开） | 科学计算 | 2,562.2 | 211.93 | 192.89 | 75.3% / 6.27 | 558 / 242 | 4.05 |
| aggressive（三项全开） | 英文科幻 | 2,582.0 | 92.38 | 103.25 | 27.3% / 2.91 | 595 / 105 | 7.95 |
| aggressive（三项全开） | 中文武侠 | 2,605.4 | 54.18 | 77.95 | 11.6% / 1.81 | 447 / 93 | 9.28 |

`quality`、`normal`、`fast` 在四个任务上的输出逐字节一致；`normal` 正文 decode 约 +11%，`fast` 约 +17%，`aggressive` 约 +22%～29%。`aggressive` 的轨迹分叉已隔离到 `VLLM_TRITON_NONCAUSAL_SPLITK=1`：split-K 合并分段 attention 输出可能改变低位 FP16 舍入，一旦某个接近平局的贪心 token 翻转，后续内容和长度都会变化（代码 770→780 tokens、英文科幻 631→595、中文武侠 578→447）。`real_sci` 在四组下都逐字节一致。需要与默认路线逐 token 一致时使用 `quality/`、`normal/` 或 `fast/`，不要使用 `aggressive/`。

## 说明

- Muse Profile 采用档位优先路径（`muse15-30b/<quality|normal|fast|aggressive>/<量化类型>/...`）。`quality/` 包含 INT4 W4A8、NVFP4 W4A16、INT8 W8A8 与 FP8 W8A16 的现有全关基线 Profile。只有 INT4 W4A8 随仓提供已验证的 `normal/`、`fast/`、`aggressive/` Profile；NVFP4、INT8 与 FP8 可通过 `--set`/环境变量在基线档上开启开关，或在所需档位下添加本地 Profile。合并门控对这些量化不生效，提前规划与 split-K 也尚未在这些量化上验证。
- T10 16G 的 INT4 Profile 于 2027-01-02 使用 Launcher fast 模式、关闭 Prefix Cache 并带 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1` 复测。启动 KV token 来自引擎分配。`quality`/`normal`/`fast`/`aggressive` 分级复测使用 `vllm-2080ti:pr416-test` 及 #425/#426/#427 的 opt-in 行为；随仓 Profile 已显式写入对应开关。2x22G 3 × 1M Profile 需要 22 GiB 硬件，未在 16 GiB T10 上复测。
- 分级测速口径：4K/128 decode 列来自迁移后各 Profile 的复测（启动后单次 4K/128 请求）；4K prefill、32K/512 与 N 路列来自之前的基准测试（`normal/` 的这些列在提前规划成为该档默认前测得，因此会低估当前 decode 速度）。复测确认启动 KV 预算：`quality`/`normal` 2 × 400K 为 877,872 tokens，`normal` 2 × 500K 为 1,227,355，`normal` 1 × 1M 为 1,510,918，`normal` 4 × 220K 为 899,243，`fast`/`aggressive` 2 × 350K 为 723,434，`aggressive` 3 × 220K 为 685,346。`quality`/`normal` 的常驻 consumed 显存保持 10.77 GiB/GPU，`fast`/`aggressive` 为 11.27 GiB/GPU。
- `fast/` 开启 `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1` 与 `VLLM_DFLASH_PREP_SEQ_LENS=1`，关闭 split-K；2 × 350K 启动 KV 为 723,434 tokens（为配置总量 700,000 的 1.03×；单路 350K 上下文为 2.07×）。合并门控每卡多约 +0.50 GiB 常驻显存；同上下文下 KV 容量下降约 16.7%（2 × 350K 基线 868,308 → 723,434；2 × 400K 基线 877,872 → 731,403），改用 2 × 350K 相对 2 × 400K 基线下降约 17.6%；它只作用于 W4A8 层，输出与默认路线逐字节一致。
- `aggressive/` 保留之前的两个 fastdecode Profile（2 × 350K 与 3 × 220K）并开启三个开关，启动 KV 分别为 723,434 tokens（配置总量 700,000 的 1.03×；单路 2.07×）与 685,346 tokens（配置总量 660,000 的 1.04×；单路 3.12×）。split-K 可能改变低位 FP16 舍入，在部分开放题上改变贪心轨迹；它不改变模型语义或使输出失效，但不是默认路线的逐 token 副本。
- `quality/` 保留现有全关参考 Profile。`VLLM_DFLASH_PREP_SEQ_LENS` 在运行时环境变量中默认 `0`，避免影响其他模型家族（例如 Qwen3.8 上会回退约 5%～6%）；Muse INT4 Profile 显式开启。另外两个开关的环境变量默认值也是 `0`。
- FP8 TP2 × PP2 2 × 560K 档使用 `GPU_UTIL=0.91`；INT4 4 × 220K 档使用 `GPU_UTIL=0.875` 与 `MAX_BATCHED_TOKENS=1024`。
- 所有档均支持图文输入并使用自动 KV 分配；默认 INT8 档使用 Humming，`-wint8` 变体显式使用自研 SM75 W8A8 per-warp kernel；INT4 使用 Humming W4A8 与分页暂存 FlashInfer FA2 prefill。合并门控调优只对 Muse INT4 W4A8 生效；NVFP4、INT8、FP8 Muse 路线中为空操作。

## 启动

使用 `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`；详见[非交互式启动指南](../../docs/non-interactive-launch.zh-CN.md)。
