# Qwen4 35B-A3B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/qwen4-35b-a3b/
├── int4_w4a16/
│   └── 2x16G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x16G/
│   │   └── tp2/
│   ├── 2x22G/
│   │   └── tp2/
│   ├── 4x16G/
│   │   ├── tp2pp2/
│   │   └── tp4/
│   └── 4x22G/
│       └── tp4/
├── fp8_w8a16/
│   ├── 4x16G/
│   │   ├── tp2pp2/
│   │   └── tp4/
│   └── 4x22G/
│       └── tp4/
├── experimental/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/
│   │   │   └── tp2/
│   │   └── 4x16G/
│   │       └── tp4/
│   └── fp8_w8a16/
│       └── 4x16G/
│           └── tp4/
└── quality/
    └── nvfp4_w4a16/
        └── 4x16G/
            └── tp4/
```

## int4_w4a16

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x420K-text-image.env](int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env) | FP8 | DFlash2/7 | 1 × 420,000 | 图文 | 459,729 | 5,154.41 / 362.53 | 4,368.51 / 352.62 | — |

## nvfp4_w4a16

权重 [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP 草稿 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 4,988.55 / 292.50 | 4,449.24 / 305.96 | — |

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 |
| --- | --- | --- | ---: | --- |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | 1 x 1M | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | 2 x 524K | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env) | FP8 | DFlash2/7 | 3 x 300K | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | 4 x 262K | text+image |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | 1 x 1M | text+image |
| [dflash2-nvfp4kv-2x524K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image.env) | NVFP4 | DFlash2/7 | 2 x 524K | text+image |

2x22G 指标：

| 路线 | 启动 GPU KV tokens | 4K/128 | 10K/400 | 32K/512 |
| --- | ---: | ---: | ---: | ---: |
| FP8 KV 1x1M | [1,132,630](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R20) | [6,362 / 388.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R20) | [5,816 / 387.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R21) | [5,657 / 376.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R21) |
| NVFP4 KV 1x1M | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R27) | [6,199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) | [6,526 / 371.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) | [6,350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R28) |
| NVFP4 KV 2x524K | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R27) | [6,509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R29) | [6,207 / 622.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R30) | [6,148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-ea51ba333d486f4927bbef3446a85614844e49c9a77760e0086bd86e933ee8d6R30) |

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 3 × 1,048,576 | 3,486,980 | 4,794.01 / 142.67 | 7,124.33 / 140.59 | 362.19 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 4 × 800,000 | 3,432,061 | 4,781.23 / 142.51 | 7,118.99 / 140.32 | 438.56 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 8 × 400,000 | 3,209,569 | 4,758.57 / 145.47 | 7,118.55 / 142.33 | 246.68 |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | 1,498,265 | 6,200.89 / 326.01 | 5,386.03 / 319.15 | — |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 524,288 | 1,360,053 | 6,295.60 / 349.85 | 5,391.26 / 341.80 | 628.77 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 262,144 | 1,462,663 | 6,300.48 / 351.68 | 5,407.43 / 347.59 | 749.55 |

### 4x22G

在 4x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,955,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR67) | [9,502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) | [7,978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR95) |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [3,216,605](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR66) | [6,923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) | [6,168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR96) |
| [dflash2-fp8kv-2x950K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-2x950K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 950,000 | [3,176,304](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR68) | [3,907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) | [4,676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR97) |
| [dflash2-fp8kv-3x650K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-3x650K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 650,000 | [3,019,545](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR69) | [5,438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) | [5,433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR98) |
| [dflash2-fp8kv-4x490K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-4x490K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 490,000 | [2,826,923](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR70) | [5,937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) | [5,825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR99) |

## fp8_w8a16

权重 [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 草稿 [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 1 × 1,048,576 | 1,159,947 | 4,740.62 / 139.43 | 6,577.60 / 136.03 | — |
| [mtp3-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 2 × 560,000 | 1,120,000 | 4,715.18 / 140.51 | 6,523.07 / 137.86 | 261.93 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 4 × 280,000 | 1,206,301 | 5,315.37 / 146.88 | 6,091.44 / 142.80 | 445.19 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7（增量） | TP2 × PP2 | 1 × 1,048,576 | 1,296,922 | 5,897.63 / 289.78 | 7,086.63 / 281.46 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7（增量） | TP2 × PP2 | 2 × 560,000 | 1,211,347 | 5,881.47 / 292.13 | 7,098.35 / 282.88 | 482.35 |
| [dflash2-fp8kv-1x850K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 850,000 | 895,388 | 6,241.36 / 355.33 | 5,394.45 / 348.44 | — |
| [dflash2-fp8kv-2x360K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x360K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 360,000 | 772,200 | 6,264.18 / 357.52 | 5,374.20 / 353.82 | 629.41 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 200,000 | 656,923 | 6,285.59 / 355.30 | 5,401.99 / 349.47 | 796.84 |

### 启动期显存分析

### 4x22G

在 4x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,051,395](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR62) | [6,886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) | [6,148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR100) |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [2,243,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR61) | [6,865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) | [6,144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR101) |
| [dflash2-fp8kv-2x700K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-2x700K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 700,000 | [2,125,925](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR63) | [4,100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) | [4,604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR102) |
| [dflash2-fp8kv-3x470K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-3x470K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 470,000 | [1,999,840](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR64) | [6,185 / 1,021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) | [6,602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR103) |
| [dflash2-fp8kv-4x350K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-4x350K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 350,000 | [1,808,040](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR65) | [6,063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) | [5,811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-b52a43184c82d694b357c76cc708e7d6b7635311aca998c389cf88bc7456a27eR104) |

## 实验性

### nvfp4_w4a16

权重 [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP 草稿 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

#### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 | N 路并发 decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 5,472.07 / 312.94 | 4,836.53 / 311.04 | — |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 4,420.33 / 263.44 | 4,015.57 / 277.18 | — |

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x800K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 1 × 800,000 | 866,124 | 6,278.88 / 372.52 | 5,015.97 / 362.89 | — |
| [dflash2-fp8kv-2x375K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 2 × 375,000 | 800,813 | 6,219.73 / 368.04 | 5,022.62 / 357.33 | 653.60 |
| [dflash2-fp8kv-3x220K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 3 × 220,000 | 738,974 | 6,242.13 / 364.87 | 5,019.29 / 354.42 | 860.30 |
| [dflash2-fp8kv-1x500K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env) | FP8 | DFlash2/7 | TP4（循环 ×3） | 1 × 500,000 | 709,433 | 1,809.59 / 156.92 | 1,682.41 / 155.65 | — |
| [dflash2-fp8kv-2x245K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env) | FP8 | DFlash2/7 | TP4（循环 ×3） | 2 × 245,000 | 588,636 | 1,141.08 / 268.38 | 1,300.88 / 254.60 | — |

循环 Profile 需要通过 `--qwen4-loop-adapter` 指定本地 Looped Qwen4 v3 safetensors 文件；2026-12-31 复测未运行这两档，上表数字为先前实测。

### fp8_w8a16

权重 [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 草稿 [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x220K-text-image-dcp1.env](experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 1 × 220,000 | 259,487 | 6,165.47 / 368.51 | 4,983.06 / 361.02 | — |
| [dspine2-fp8kv-1x131K-text-only.env](experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env) | FP8 | DFlash2/7 | TP4（DCP1，DSpine2） | 1 × 131,072 | 208,645 | 6,127.64 / 284.61 | 5,034.85 / 281.26 | — |

## quality

### 4x16G

| Profile | 目标 KV | 投机解码 | 并发 × 每请求上下文 | 并行 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-2x262K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env) | FP16 | DFlash2/7 | 2 × 262,144 | TP4 · DCP2 | 732,130 | 3,825.21 / 330.03 | 3,413.63 / 350.97 | 635.68 |

## 说明

- T10 16G Profile（含 quality 与 experimental；循环 Profile 除外）于 2026-12-31 使用 `vllm-2080ti:0.3.9-vllm0.34.0`、Launcher fast 模式、关闭 Prefix Cache 与标准 Launcher 基准口径测试：每次 helper 调用前先发一次不计时的 4K/16 `--pre-warmup`；4K/128 取三次中位数，32K/512 测一次，最后一列为按 Profile 并发数的 N 路 128/8096 合计 decode。启动 KV token 来自引擎分配。
- quality 路线使用 DCP2 + Qwen4 SM75 tuning；QSA prefill 加速默认关闭（`QWEN4_QSA_PREFILL=0`），显式 `QWEN4_QSA_PREFILL=1` 启用实验性 WMMA 路径。
- SM75 WMMA QSA decode indexer（opt-in，移植自 cghgoe 的 PR #292）：在 Launcher 的 Qwen4 MoE 运行参数菜单开启 `Qwen4 WMMA decode indexer`，或设置 `QWEN4_QSA_INDEXER_DECODE_WMMA=1`（`--set`、profile 或环境变量），也可直接设置 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`。在符合 Qwen4 SM75 tuning 条件的路线上，开启 WMMA 会自动把 `QWEN4_SM75_TUNING` 置为 `1`，将 `QWEN4_SM75_TUNING` 设为 `0` 会自动关闭 WMMA；不符合条件的路线会关闭 WMMA 并保留 Triton 回退，而不是启动失败。在 SM75 上 Launcher 会转发 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`，显式设置的 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA` 优先。该 opt-in 在该路线的 Qwen4 SM75 tuning 生效（`QWEN4_SM75_TUNING` 解析为开启，`tune_sm75`：CC 7.5、FP16 activation、`Qwen4MoeForConditionalGeneration`）、`q` 为 FP16 `(4, 128)` 且每个请求有 1–8 个 decode query token 时，用原生 WMMA 替换 Triton decode indexer；不支持的张量形状在运行时也会静默保留 Triton 回退，未设置或 `0` 保留 Triton。直接设置 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` 时若 tuning 解析为关闭仍保留 Triton 回退；`SAFETY_DIAGNOSTICS=1` 会强制关闭。Launcher 字段仅适用于 Qwen4 MoE（`MODEL_FAMILY=qwen4_moe`），非 Qwen4 模型与 profile 会拒绝 `QWEN4_QSA_INDEXER_DECODE_WMMA=1`；在不合格路线上仅显式设置 `QWEN4_SM75_TUNING=1`（未开启 WMMA）仍会被 Launcher 校验拒绝。
- Opt-in 验证（`0.3.10-dev1`，镜像 `vllm-2080ti:0.3.10-pr292-vllm0.34.0`，DFlash2/7、PLE SSD、开启 prefix caching，2 次预热 + 5 次测量并使用 `cache_salt` 隔离；取 4K/128、32K/512、64K/512 中位数）：INT4 W4A16 `Qwen4-35B-A3B-W4A16-AutoRound` + FP8 KV，2×T10 TP2（`MAX_MODEL_LEN=73,728`）decode 变化 +1.21% / +2.48% / +5.08%；FP8 W8A16 `Qwen4-35B-A3B-FP8` + FP8 KV，4×T10 TP4（`MAX_MODEL_LEN=131,072`）decode 变化 -0.20% / +3.80% / +4.57%；NVFP4 W4A16 `Qwen4-35B-A3B-NVFP4-RadixArk` + NVFP4 KV，2×T10 TP2（`MAX_MODEL_LEN=73,728`）decode 变化 +0.64% / +2.49% / +4.02%。4K/128 与 prefill 均在噪声范围内。质量冒烟：未套用聊天模板的原始 `/v1/completions` needle 探针在关闭 indexer 时也会退化，不能作为有效质量门禁；改用生产 `/v1/chat/completions` 模板（`enable_thinking=false`、`reasoning_effort=none`、temperature 0）后，FP8 W8A16 + FP8 KV TP4 与 NVFP4 W4A16 + NVFP4 KV TP2 在 indexer ON/OFF 下均通过 12/12 单 needle（8K/16K/32K/64K 各 3 个变体）、64K 多 needle 与数学探针，代码输出均为 sane（NVFP4 + FP8 KV TP2 的 OFF 也通过）；ON/OFF 的 needle hash 完全一致且代码输出合理，全程 `corrupted=0`、`preemptions=0`。此前 FP8 贪心代码 prompt hash 差异并非 indexer 引起：该 prompt 约 280 token，低于 512 block 的 top-k 淘汰阈值，`persistent_topk` 不读取 indexer logits，且 FP8 OFF 重复运行本身已在该开放 prompt 上出现差异；独立 kernel parity 测试测得 Triton 与 WMMA logits `max_abs` <= 1.4e-5、`mean_abs` <= 1.1e-6，且在启用淘汰的合成用例上 top-k 选择索引完全一致。SM75 HMMA 累加与 Triton 属于 FP32 ULP 级接近，而非边界并列时可做到逐位一致。parity 与 fallback 回归测试位于 `tests/kernels/test_qsa_sm75_indexer.py`。
- 除特别说明外，Profile 按表列使用 DFlash2/7 或 MTP/3、FP16 草稿 KV、RAM Engram 与 FULL decode CUDA Graph。
- `kv_cache_quant_algo: null` 的 checkpoint（含 RadixArk NVFP4、Qwen4-35B-A3B-FP8、W4A16 AutoRound）需要校准后的 FP8 KV scale。scale 数值与权重 checkpoint 绑定而非与路线绑定，因此 launcher 会按所选 checkpoint 的 `config.json` 为所有 Qwen4 `fp8`/`fp8_e4m3` 路线自动选择随镜像打包的匹配 scale 文件：RadixArk NVFP4 -> `qwen4-35b-a3b-nvfp4-radixark.json`，FP8 -> `qwen4-35b-a3b-fp8.json`，W4A16 AutoRound -> `qwen4-35b-a3b-w4a16-autoround.json`（均在 `/opt/qwen4-kv-scales/` 下，由内置 manifest 选择）。显式设置 `VLLM_SM75_KV_SCALE_FILE=<宿主机绝对路径>.json` 会覆盖内置文件（loop adapter 专用校准用此项）；设置 `QWEN4_SM75_DEFAULT_KV_SCALES=0`（或 Launcher Qwen4 运行时菜单 / `--set QWEN4_SM75_DEFAULT_KV_SCALES=0`）可关闭默认注入并退回未校准 `scale=1.0`（启动时输出一次告警）。loop 路线默认使用基座 checkpoint 的内置 scale（尚未单独按 adapter 校准）。未识别的 Qwen4 checkpoint 不会套用其他 checkpoint 的 scale，需要各自校准。通用校准流程：以 eager（`GRAPH_POLICY=eager`）+ `KV_CACHE_DTYPE=fp8` 和 `VLLM_SM75_KV_CALIBRATE_OUT=<宿主机绝对路径>.json` 启动采集，运行 `python3 tools/build_qwen4_kv_scales.py --raw <raw.json> --out <scales.json>` 生成 scale 文件，再用 `VLLM_SM75_KV_SCALE_FILE=<宿主机绝对路径>.json` 启动（可选 `VLLM_SM75_KV_SCALE_EXPECT_LAYERS=10`）。校准采集仅支持 TP-only（`DP_SIZE=1`、`PP_SIZE=1`）：每个 PP stage/DP 副本都有独立的 TP rank 0，PP>1/DP>1 会以局部层覆盖同一输出文件，因此 launcher 与运行时都会拒绝。MTP 草稿层（`mtp.*`）是主模型的辅助层，不在内置主模型 scale 文件中；它们会保留自身 layer/默认 scale 并输出一次警告，而主模型层缺少条目时仍会快速失败。校准采集与 scale 注入互斥；launcher 会只读挂载用户 scale 文件、读写挂载校准输出目录。校准后的 FP8 与 FP16 仍有残余差异（不等价于 FP16）；FP16 KV 仍是质量优先路线。 同一默认机制也覆盖 Qwen3.8-Flash-Next（`MODEL_FAMILY=qwen4`）：其内置条目为 `qwen38-flash-next-nvfp4-nvidia.json`（12 个 QSA 层，NVFP4 NVIDIA checkpoint）和 `qwen38-flash-next-gguf.json`（GGUF 共享基础配置，沿用 NVFP4 NVIDIA 校准 scale 作为基座基线；GGUF 权重未单独标定，可用显式 scale 文件覆盖）。详见 [Qwen3.8-Flash-Next 指南](../qwen38-flash-next/README.zh-CN.md#fp8-kv-校准)。
- NVFP4/FP8 KV 同条件对比（2027-01-01）：在 RadixArk NVFP4 权重、相同 TP2/PP1 DFlash2 路线、Launcher fast 模式、关闭 Prefix Cache 且成对参数一致（`MAX_MODEL_LEN=65536`、`MM_IMAGE_LIMIT=4`、相同的多模态 processor kwargs）下，FP8 KV（使用随镜像内置的校准 scale）与 NVFP4 KV 分别运行在两组匹配的 2×T10 实例（FP8 使用 GPU 6,7；NVFP4 使用 GPU 10,11），请求按 FP8/NVFP4 交替，各测三次（`n=3`），使用标准 `tools/profile_request.py` 的 4096/128、32768/512 repeat-text 请求与 `--pre-warmup`。在 2×16G Profile 的 `MAX_BATCHED_TOKENS=2048`（`GPU_UTIL=0.925`）下，FP8 vs NVFP4 KV 的 4K/128 prefill 为 5,017.55 vs 4,893.99 tok/s（-2.46%），32K/512 prefill 为 4,225.60 vs 4,521.33 tok/s（+7.00%）；decode 为 329.71 vs 315.73 tok/s（-4.24%）与 326.15 vs 311.32 tok/s（-4.55%）。在 `MAX_BATCHED_TOKENS=4096`（`GPU_UTIL=0.95`；`GPU_UTIL=0.925` 在 2×16G 上因 FP8 KV 所需 0.84 GiB 大于可用 0.62 GiB 无法启动 64K 上下文）下，两组 4K/128 prefill 为 5,200.36 vs 5,342.61 tok/s（+2.74%），32K/512 prefill 为 4,438.02 vs 4,773.75 tok/s（+7.56%）；decode 为 328.37 vs 314.31 tok/s（-4.28%）与 326.20 vs 312.19 tok/s（-4.29%）。NVFP4 KV prefill 在 32K 稳定更快（+7.0–7.6%），2048 chunk 的 4K 略低，而 4096 chunk 在 0.95 下 4K 也更快；上文历史 2×22G 1x1M 表格用 4096 chunk 测得 4K NVFP4 6,199 vs FP8 6,362（-2.6%），因此 4K 持平与否依赖设置与硬件，不作普遍结论。此前顺序 A/B 的 4K +0.04% 已被本次交替重复测量取代。decode 仍低约 4.2–4.6%。这是 A/B 测量，不是新增发布 Profile；上文的 208K NVFP4 KV Profile 仍是部署预设。原始结果：`/home/max/results/qwen4-nvfp4kv-perf-20270101/results/inter-{fp8,nvfp4}-{2048,4096}.jsonl`。

## 启动

使用 `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`；详见[非交互式启动指南](../../docs/non-interactive-launch.zh-CN.md)。
