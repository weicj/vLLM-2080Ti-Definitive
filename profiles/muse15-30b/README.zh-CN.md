# Muse-Glimmer 1.5 30B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线、`fastdecode/` 快速解码路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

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
├── fp8_w8a16/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── fastdecode/
│   └── int4_w4a8/
│       └── 2x16G/
│           └── tp2/
└── quality/
    └── int4_w4a8/
        └── 2x16G/
            └── tp2/
```

## int4_w4a8

权重 [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,510,918 | 2,549.43 / 176.20 | 2,293.08 / 185.94 | — |
| [dflash2-int4kv-2x500K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 500,000 | 1,227,355 | 2,555.54 / 177.68 | 2,297.40 / 183.43 | 342.84 |
| [dflash2-int4kv-4x220K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 220,000 | 899,243 | 2,551.11 / 179.47 | 2,287.99 / 179.48 | 458.64 |
| [dflash2-fp8kv-2x400K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 877,872 | 2,583.92 / 201.32 | 2,293.37 / 205.06 | 376.68 |

### 2x22G

2x2080Ti 22 GiB Profile；测速结果暂不展示。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,462,470 | — | — | — |

## nvfp4_w4a16

权重 [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,652,574 | 1,395.64 / 197.56 | 1,262.47 / 199.79 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,203 | 1,329.57 / 197.99 | 1,185.71 / 199.10 | 373.59 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,619,061 | 1,328.19 / 199.40 | 1,176.79 / 199.92 | 592.04 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,331.11 / 198.51 | 1,185.07 / 194.73 | 796.79 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,011,828 | 1,394.86 / 196.48 | 1,305.04 / 197.85 | — |

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 调度（tokens / step） | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,637.03 / 169.32 | 1,720.39 / 171.66 | 516.45 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,660.63 / 168.94 | 1,782.15 / 170.14 | 713.11 |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 3,956,724 | — | 1,456.85 / 222.46 | 1,384.27 / 230.96 | 410.68 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,749,863 | — | 1,458.06 / 220.99 | 1,385.54 / 231.40 | 679.39 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,405,400 | — | 1,453.56 / 221.30 | 1,387.10 / 230.53 | 915.30 |

## int8_w8a8

权重与内置草稿 [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

### 4x16G

在 4xT10 上测试。

| Profile | 线性 kernel | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x500K-text-image.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env) | Humming（默认） | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,226,273 | 2,058.37 / 111.20 | 2,252.49 / 112.36 | 204.84 |
| [dflash2-fp8kv-2x500K-text-image-wint8.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,215,104 | 2,137.79 / 112.65 | 2,341.34 / 113.77 | 206.67 |
| [dflash2-fp8kv-1x262K-text-image.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | Humming（默认） | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,568.79 / 167.49 | 1,501.91 / 172.61 | — |
| [dflash2-fp8kv-1x262K-text-image-wint8.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 944,335 | 1,667.77 / 162.44 | 1,593.46 / 166.48 | — |

`-wint8` 变体显式使用自研 SM75 W8A8 per-warp kernel
（`VLLM_SM75_WINT8_LINEAR=force`）；默认档继续使用 Humming。两者均为
W8A8 路线。在 2026-12-31 同场复测中，`-wint8` 让 TP2 × PP2 的
prefill/decode 提升约 4%/1%，TP4 的 prefill 提升约 6%，但 TP4 decode 降低约 3–4%。

## fp8_w8a16

权重 [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 草稿 [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,511.92 / 111.44 | 1,697.00 / 111.95 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,206,997 | 1,513.43 / 112.80 | 1,708.29 / 113.64 | 205.51 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,317.64 / 166.85 | 1,266.52 / 171.00 | — |

## quality

### 2x16G

| Profile | 目标 KV | 草稿 KV | 投机解码 | 并发 × 每请求上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 | 877,872 | 2,579.40 / 200.68 | 2,291.98 / 206.43 | 381.27 |

## fastdecode

### 2x16G

| Profile | 目标 KV | 投机解码 | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,131.71 / 255.15 | 2,269.87 / 257.39 | 441.99 |
| [dflash2-fp8kv-3x220K-text-image.env](fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | text+image | 3 × 220,000 | 685,346 | 2,306.46 / 255.71 | 2,296.76 / 258.66 | 452.96 |

### Launcher 真实任务

Launcher Console 四个真实任务（代码、科学计算、英文科幻小说、中文武侠小说）：约 2K 输入、16K 输出上限、`thinking=low`、贪心 `temperature=0`、单路请求，预热后取三轮中位数。基线 `2x400K` 在未含 #416 补丁的 `vllm-2080ti:0.3.11-dev6-vllm0.34.0` 上测得；fastdecode 两行在启用三个 opt-in 开关的 `vllm-2080ti:pr416-test` 上测得。两者均为 2 × T10 TP2、关闭 Prefix Cache、`MAX_BATCHED_TOKENS=1024`、`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`。

| Profile | 任务 | Prefill tok/s | 正文 decode tok/s | 思考链 decode tok/s | 草稿接受率 / 长度 | 输出 / 思考 tokens | 总耗时 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 400K（默认） | 代码 | 2,579.43 | 170.98 | 81.27 | 61.0% / 5.27 | 770 / 176 | 7.33 |
| 2 × 400K（默认） | 科学计算 | 2,539.93 | 174.00 | 152.10 | 75.3% / 6.27 | 558 / 242 | 4.71 |
| 2 × 400K（默认） | 英文科幻 | 2,563.77 | 72.77 | 95.38 | 27.3% / 2.91 | 631 / 80 | 9.98 |
| 2 × 400K（默认） | 中文武侠 | 2,566.93 | 43.01 | 67.08 | 11.7% / 1.82 | 578 / 120 | 13.96 |
| fastdecode 2 × 350K | 代码 | 2,622.65 | 222.41 | 101.51 | 63.0% / 5.41 | 780 / 176 | 6.18 |
| fastdecode 2 × 350K | 科学计算 | 2,575.71 | 212.05 | 193.13 | 75.3% / 6.27 | 558 / 242 | 4.04 |
| fastdecode 2 × 350K | 英文科幻 | 2,604.03 | 92.41 | 103.31 | 27.3% / 2.91 | 595 / 105 | 7.93 |
| fastdecode 2 × 350K | 中文武侠 | 2,611.36 | 54.22 | 78.00 | 11.6% / 1.81 | 447 / 93 | 9.25 |
| fastdecode 3 × 220K | 代码 | 2,632.48 | 222.61 | 101.57 | 63.0% / 5.41 | 780 / 176 | 6.13 |
| fastdecode 3 × 220K | 科学计算 | 2,565.71 | 212.35 | 193.26 | 75.3% / 6.27 | 558 / 242 | 4.04 |
| fastdecode 3 × 220K | 英文科幻 | 2,597.74 | 92.54 | 103.48 | 27.3% / 2.91 | 595 / 105 | 7.93 |
| fastdecode 3 × 220K | 中文武侠 | 2,612.81 | 54.29 | 78.10 | 11.6% / 1.81 | 447 / 93 | 9.26 |

四个真实任务上，fastdecode 两档的正文 decode 提升约 **+22%～+30%**，思考链 decode 提升 **+8%～+27%**，请求总耗时下降 **-14%～-34%**；prefill 仍在约 2,540–2,630 tok/s 的同一水平。两档 fastdecode 在单路真实任务上几乎完全一致，按所需并发与上下文切分选择 2 × 350K 或 3 × 220K 即可。所有请求均返回 `status=ok`、`finish_reason=stop`，且 2 × 350K 与 3 × 220K 的四个任务输出逐字一致。质量复核：`real_sci` 与默认路径正文和思考链完全一致；`real_code` 思考链一致，双方均为可直接解析的纯 Python 代码并通过 LRU API smoke test（fastdecode 版是略有差异的 780-token 实现）；`real_scifi` 与 `real_wuxia` 都按题目要求完成情节推进并自然收尾，但贪心输出比默认路径短（595 vs 631、447 vs 578 completion tokens），并非逐 token 相同。因此真实任务质量按格式、任务要求和基本正确性验证，而不是与默认路径逐 token 相等。

## 说明

- T10 16G Profile 于 2026-12-31 使用 `vllm-2080ti:0.3.9-vllm0.34.0`、Launcher fast 模式、关闭 Prefix Cache 并带 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1` 测试。每次 helper 调用前先发一次不计时的 4K/16 `--pre-warmup` 请求；4K/128 取三次中位数，32K/512 测一次，最后一列为 N 路 128/8096 合计 decode。启动 KV token 来自引擎分配。INT8 的 Humming 与 `-wint8` 行在同场、同一组 GPU 上复测。
- `fastdecode/` 行于 2027-01-02 使用 `vllm-2080ti:pr416-test`、相同 Launcher fast 模式与参数测试，并开启三个 opt-in 开关。4K/128 取三次中位数，32K/512 取两次平均值，最后一列取三次 N 路 4K/128 的中位数（2 × 350K 为 2 路，3 × 220K 为 3 路）。启动 KV 容量覆盖配置并发：2 × 350K 为 723,434 tokens（2.07×），3 × 220K 为 685,346 tokens（3.12×）。这些 Profile 需要 #425/#426/#427 对应的运行时补丁；镜像不含补丁时开关会被忽略，按原路径运行。它们用上下文预算换取约 25% 的解码吞吐提升；常规与 `quality/` 路线保持开关关闭并保留原有上下文预算。
- FP8 TP2 × PP2 2 × 560K 档使用 `GPU_UTIL=0.91`；INT4 4 × 220K 档使用 `GPU_UTIL=0.875` 与 `MAX_BATCHED_TOKENS=1024`。
- 2 × 2080Ti 22G 3 × 1M Profile 使用 `GPU_UTIL=0.88`；测速结果暂不展示。
- 所有档均支持图文输入并使用自动 KV 分配；默认 INT8 档使用 Humming，`-wint8` 变体显式使用自研 SM75 W8A8 per-warp kernel；INT4 使用 Humming W4A8 与分页暂存 FlashInfer FA2 prefill。`quality/` 为质量优先路线，常规路线保留最大上下文，`fastdecode/` 路线用上下文换取更低解码延迟。

## 启动

使用 `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`；详见[非交互式启动指南](../../docs/non-interactive-launch.zh-CN.md)。
