# Inkling 2 Mini

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/inkling-2-mini/
└── inkling2/
    ├── 2x16G/
    │   └── tp2/
    ├── 2x22G/
    │   └── tp2/
    └── 4x16G/
        └── tp4/
```

## inkling2

权重 [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · DFlash2 草稿 [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速并发 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-2x200K-text-only.env](inkling2/2x16G/tp2/dspark7-fp8kv-2x200K-text-only.env) | FP8 | DSpark/7 | 2 × 200,000 | 2 | 411,276 | 2003.21 / 338.11 | 1911.51 / 202.07 |
| [dspark7-fp8kv-1x262K-text-image.env](inkling2/2x16G/tp2/dspark7-fp8kv-1x262K-text-image.env) | FP8 | DSpark/7 | 1 × 262,144 | 1 | 306,544 | 2480.39 / 249.43 | 2419.47 / 165.72 |
| [dflash2-fp8kv-1x262K-text-image.env](inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 1 × 262,144 | 1 | 317,129 | 2465.67 / 237.90 | 2418.85 / 174.58 |
| [dflash2-fp8kv-2x128K-text-image.env](inkling2/2x16G/tp2/dflash2-fp8kv-2x128K-text-image.env) | FP8 | DFlash2/7 | 2 × 128,000 | 2 | 267,636 | 2009.46 / 376.91 | 2113.50 / 236.45 |
| [dflash2-fp8kv-2x176K-text-only.env](inkling2/2x16G/tp2/dflash2-fp8kv-2x176K-text-only.env) | FP8 | DFlash2/7 | 2 × 176,000 | 2 | 369,278 | 2370.57 / 384.04 | 2108.90 / 238.03 |
| [nomtp-fp8kv-1x522K-text-image.env](inkling2/2x16G/tp2/nomtp-fp8kv-1x522K-text-image.env) | FP8 | AR | 1 × 522,000 | 1 | 523,533 | 3217.41 / 48.47 | 2858.22 / 46.10 |
| [nomtp-fp8kv-2x203K-text-image.env](inkling2/2x16G/tp2/nomtp-fp8kv-2x203K-text-image.env) | FP8 | AR | 2 × 203,000 | 2 | 409,366 | 1923.62 / 87.11 | 2257.81 / 78.92 |

在 v0.3.0 上使用 2 × T10、TP2、PCIe P2P、fast 模式和关闭 Prefix Cache 测试。纯 AR 使用 97% 显存利用率；DFlash2/7 使用 FP16 草稿 KV，草稿接受率 100%。

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [nomtp-fp8kv-1x1048K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-1x1048K-text-image.env) | FP8 | AR | 1 × 1,048,576 | 1,230,629 | 2929.65 / 60.48 | 2688.90 / 57.70 |
| [nomtp-fp8kv-2x530K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-2x530K-text-image.env) | FP8 | AR | 2 × 530,000 | 1,123,260 | 2584.57 / 104.70 | 2528.88 / 96.55 |
| [nomtp-fp8kv-3x320K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-3x320K-text-image.env) | FP8 | AR | 3 × 320,000 | 1,006,906 | 2885.31 / 147.18 | 2588.91 / 127.83 |
| [nomtp-fp8kv-4x210K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-4x210K-text-image.env) | FP8 | AR | 4 × 210,000 | 888,054 | 2952.78 / 186.48 | 2617.41 / 155.75 |
| [dflash2-fp8kv-1x870K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-1x870K-text-image.env) | FP8 | DFlash2/7 | 1 × 870,000 | 926,614 | 2793.98 / 275.03 | 2580.39 / 207.40 |
| [dflash2-fp8kv-2x410K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-2x410K-text-image.env) | FP8 | DFlash2/7 | 2 × 410,000 | 866,951 | 2626.30 / 408.58 | 2379.89 / 300.10 |
| [dflash2-fp8kv-3x220K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | 3 × 220,000 | 677,026 | 2601.92 / 493.51 | 2376.21 / 298.19 |
| [dflash2-fp8kv-4x140K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-4x140K-text-image.env) | FP8 | DFlash2/7 | 4 × 140,000 | 573,531 | 2736.95 / 594.34 | 2427.26 / 369.16 |
| [dspark7-fp8kv-1x900K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-1x900K-text-image.env) | FP8 | DSpark/7 | 1 × 900,000 | 930,394 | 2700.40 / 233.86 | 2468.55 / 185.43 |
| [dspark7-fp8kv-2x430K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-2x430K-text-image.env) | FP8 | DSpark/7 | 2 × 430,000 | 897,728 | 2575.34 / 354.87 | 2431.29 / 263.60 |
| [dspark7-fp8kv-3x270K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-3x270K-text-image.env) | FP8 | DSpark/7 | 3 × 270,000 | 848,950 | 1379.51 / 414.08 | 1331.07 / 282.97 |
| [dspark7-fp8kv-4x190K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-4x190K-text-image.env) | FP8 | DSpark/7 | 4 × 190,000 | 795,839 | 1706.33 / 491.95 | 1545.74 / 336.36 |

在 v0.3.0 上以原生进程测试，使用 PCIe 并关闭 NCCL P2P；所有配置使用 FP8 主模型 KV、LBNHC 和 `GPU_UTIL=0.96`。4K/128 和 32K/512 取三轮中位数，单位为 tok/s。

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速并发 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-1x1048K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-1x1048K-text-image.env) | FP8 | DSpark/7 | 1 × 1,048,576 | 1 | 1,252,517 | 3495.49 / 314.43 | 3517.83 / 232.72 |
| [dspark7-fp8kv-2x500K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-2x500K-text-image.env) | FP8 | DSpark/7 | 2 × 500,000 | 2 | 1,438,512 | 2014.68 / 405.64 | 2047.55 / 273.72 |
| [dspark7-fp8kv-4x250K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-4x250K-text-image.env) | FP8 | DSpark/7 | 4 × 250,000 | 4 | 1,256,622 | 1539.25 / 570.08 | 1288.98 / 372.64 |
| [dflash2-fp8kv-1x1048K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-1x1048K-text-image.env) | FP8 | DFlash2/7 | 1 × 1,048,576 | 1 | 1,258,521 | 3729.50 / 290.63 | 3480.09 / 232.84 |
| [dflash2-fp8kv-2x512K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-2x512K-text-image.env) | FP8 | DFlash2/7 | 2 × 512,000 | 2 | 1,083,356 | 3398.49 / 444.66 | 3353.87 / 338.78 |
| [dflash2-fp8kv-4x250K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-4x250K-text-image.env) | FP8 | DFlash2/7 | 4 × 250,000 | 4 | 1,013,599 | 2966.63 / 653.72 | 2992.04 / 427.90 |

在 v0.3.0 上使用 4 × T10、TP4、PCIe P2P、fast 模式和关闭 Prefix Cache 测试。DFlash2/7 草稿接受率 100%，零抢占。

## 说明

### 2x22G 测速说明

- 测试环境为 vLLM 2080 Ti Definitive Edition `v0.3.0`、上游 vLLM `v0.34.0`、PyTorch `2.14.0+cu130`、CUDA 13.0、NVIDIA 驱动 595.71.05。验证机使用 PCIe 并关闭 NCCL P2P；从镜像提取的补丁运行时以原生进程运行，沿用 launcher 的 `fast` 参数。
- 每路请求含一张 480 × 480 图片，续写 `1 2 3 4`，关闭 Prefix Cache。测试按表中并发执行，各取三轮中位数，单位为 tok/s。并发 prefill 计至最晚首 token；并发 decode 取共同解码窗口的合计速度，窗口两端各裁 10%，每端最多 250 ms。测试期间零抢占。KV 容量来自启动日志，吞吐实测每路最长 32,768 输入 token。
- DFlash2 使用 FP16 草稿 KV，本次测速请求逐条报告的草稿接受率为 100%。DSpark 从主权重加载 `mtp.safetensors`。

### 2x16G 与 4x16G 测速说明

- 测试日期为 2026-11-27 至 28 日：vLLM 2080 Ti Definitive Edition `v0.3.0`，基于官方 vLLM `v0.34.0` Docker 镜像，CUDA 13.0，PyTorch `2.14.0+cu130`，NVIDIA 驱动 610.43.03，2 张或 4 张 16 GiB Tesla T10，TP2/TP4、PCIe P2P。使用 fast 模式并关闭 Prefix Cache；Inkling 使用 NCCL，2x16G 纯 AR 同时启用 vLLM custom all-reduce。
- 吞吐单位为 tok/s，4K/128 与 32K/512 分别是每路 4,096 输入 / 128 输出和 32,768 输入 / 512 输出。并发 prefill 以最晚首 token 为止；并发 decode 只统计共同解码窗口，窗口两端各裁 10%，每端最多 250 ms。
- DSpark/7 和 DFlash2/7 使用高接受率 `1 2 3 4` 续写，每个图文请求含一张 480 × 480 图片。4K/128 取三轮中位数；32K/512 的 DSpark/7 取两轮，DFlash2/7 取三轮。DSpark/7 1 × 262K 图文档另行跑通满上下文；四路 DFlash2 复测使用同一 PCIe switch、批处理上限 1024、prefill 阈值 256。DFlash2/7 草稿接受率 100%，零抢占。
- 纯 AR 使用 LBNHC 布局和 97% 显存利用率；每路上下文按启动 KV 容量配置并留少量余量。4K/128 和 32K/512 在表中并发下取三轮中位数，每条请求带一张图。

## 前缀预填充分块

SM75 Inkling 运行时会为长提示的全注意力前缀 prefill 分块，并合并各分块的
log-sum-exp 结果。路线 Profile 中的 `INKLING_PREFIX_TILE` 设置每个分块的最大
前缀 token 数；所有正式 Inkling Profile 默认 `16384`。可在 Launcher 中通过
`--set INKLING_PREFIX_TILE=8192`（或 `32768`）覆盖。Launcher 会校验为正整数，
并以 `VLLM_INKLING_PREFIX_TILE` 将生效值传入容器；未设置该环境变量时，运行时
同样默认 `16384`。较小的分块可降低单个分块的临时 FP16 K/V 显存占用，但会增加
attention 启动和 LSE 合并次数。

## 启动

双卡 DSpark/7 图文启动示例：

```bash
MODEL_DIR=/path/to/Inkling-2-Mini \
PROFILE=inkling-2-mini/inkling2/2x16G/tp2/dspark7-fp8kv-1x262K-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 NCCL_P2P_DISABLE=0 DISABLE_PREFIX_CACHING=1 \
NON_INTERACTIVE=1 ./launcher.sh
```
