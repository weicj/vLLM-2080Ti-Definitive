# Qwen3.8-27B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/qwen38-27b/
├── int4_w4a16/
│   └── 2x16G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x22G/
│   │   └── tp2/
│   └── 4x16G/
│       └── tp4/
└── fp8_w8a16/
    ├── 2x22G/
    │   └── tp2/
    └── 4x16G/
        └── tp4/
```

## int4_w4a16

权重 [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [mtp3-fp8kv-1x262K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env) | FP8 | MTP/3 | 262,144 | text-only | 293,422 | 1176.34 / 87.28 | 1107.18 / 81.90 |
| [mtp3-tqk8v4-2x155K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-tqk8v4-2x155K-text-only.env) | TQK8V4 | MTP/3 | 2 × 155,648 | text-only | 351,112 | 1059.92 / 95.09 | 1069.71 / 107.12 |
| [mtp3-tq4nc-2x220K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-tq4nc-2x220K-text-only.env) | TQ4NC | MTP/3 | 2 × 220,000 | text-only | 511,566 | 1164.18 / 85.29 | 1122.17 / 73.27 |
| [mtp3-tqk8v4-1x196K-text-image.env](int4_w4a16/2x16G/tp2/mtp3-tqk8v4-1x196K-text-image.env) | TQK8V4 | MTP/3 | 196,000 | text+image | 253,866 | 1196.41 / 87.30 | 1136.75 / 60.36 |

在 v0.3.0 上使用 2 × T10、TP2、PCIe P2P、fast 模式和关闭 Prefix Cache 测试。4K/128 取三轮中位数；32K/512 测一轮。

## nvfp4_w4a16

权重 [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · DFlash2 草稿 [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-fp8kv-1x262K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 262K | text+image | 285,081 | 1370.18 / 220.84 | 1264.66 / 209.35 |
| [mtp4-fp8kv-2x229K-text-only.env](nvfp4_w4a16/2x22G/tp2/mtp4-fp8kv-2x229K-text-only.env) | FP8 | MTP/4 | 2 x 229K | text-only | 468,978 | 1432.48 / 116.04 | 1247.12 / 109.72 |
| [yarn-fp8kv-1x524K-text-only.env](nvfp4_w4a16/2x22G/tp2/yarn-fp8kv-1x524K-text-only.env) | FP8 | AR + YaRN | 524K | text-only | 588,863 | 1466.29 / 41.36 | 1274.26 / 37.22 |
| [dflash-fp8kv-2x176K-text-only.env](nvfp4_w4a16/2x22G/tp2/dflash-fp8kv-2x176K-text-only.env) | FP8 | DFlash/7 | 2 x 176K | text-only | 357,194 | 1412.94 / 223.08 | 1249.27 / 211.10 |
| [mtp4-tq4nc-3x262K-text-only.env](nvfp4_w4a16/2x22G/tp2/mtp4-tq4nc-3x262K-text-only.env) | TQ4NC | MTP/4 | 3 x 262K | text-only | 837,832 | 1446.95 / 127.86 | 1265.68 / 68.64 |

沿用 0.2.x 原生运行时（`v0.2.1`），等待 0.3.x Docker 验证；4K/128 取三次请求中位数，32K/512 测一次。

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env) | FP16 | DFlash2/7 | 262,144 | text-only | 443,917 | 1 | 1559.39 / 249.82 | 1443.68 / 246.30 |
| [dflash2-fp8kv-2x262K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x262K-text-only.env) | FP8 | DFlash2/7 | 2 × 262,144 | text-only | 703,905 | 1 | 1561.66 / 247.63 | 1428.82 / 243.43 |
| [dflash2-tqk8v4-4x220K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-tqk8v4-4x220K-text-only.env) | TQK8V4 | DFlash2/7 | 4 × 220,000 | text-only | 956,153 | 1 | 1517.36 / 304.25 | 1424.45 / 275.50 |
| [dflash2-tqk8v4-4x220K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-tqk8v4-4x220K-text-only.env) | TQK8V4 | DFlash2/7 | 4 × 220,000 | text-only | 956,153 | 4 | 1585.96 / 797.18 | 1540.44 / 711.94 |
| [mtp4-fp16kv-1x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env) | FP16 | MTP/4 | 262,144 | text+image | 451,426 | 1 | 1557.56 / 143.11 | 1437.54 / 137.96 |
| [mtp4-fp8kv-2x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env) | FP8 | MTP/4 | 2 × 262,144 | text+image | 853,104 | 1 | 1547.72 / 141.89 | 1412.98 / 124.51 |

在 v0.3.0 上使用 4 × T10、TP4、PCIe P2P、fast 模式和关闭 Prefix Cache 测试。4K/128 取三轮中位数；32K/512 并发 1 测一轮，并发档测三轮。

## fp8_w8a16

权重 [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · DFlash2 草稿 [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [mtp4-fp16kv-1x148K-text-only.env](fp8_w8a16/2x22G/tp2/mtp4-fp16kv-1x148K-text-only.env) | FP16 | MTP/4 | 148K | text-only | 149,964 | 1643.37 / 97.55 | 1425.34 / 95.10 |
| [nomtp-fp16kv-1x176K-text-only.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x176K-text-only.env) | FP16 | AR | 176K | text-only | 179,940 | 1694.94 / 33.17 | 1483.04 / 30.80 |
| [nomtp-fp16kv-1x121K-text-image.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x121K-text-image.env) | FP16 | AR | 121K | text+image | 122,608 | 1697.78 / 32.81 | 1447.04 / 30.65 |
| [mtp4-fp8kv-1x262K-text-only.env](fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x262K-text-only.env) | FP8 | MTP/4 | 262K | text-only | 295,455 | 1623.68 / 94.60 | 1393.94 / 92.47 |
| [mtp4-fp8kv-1x186K-text-image.env](fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x186K-text-image.env) | FP8 | MTP/4 | 186K | text+image | 190,540 | 1634.73 / 96.11 | 1384.95 / 93.17 |
| [yarn-fp8kv-1x338K-text-only.env](fp8_w8a16/2x22G/tp2/yarn-fp8kv-1x338K-text-only.env) | FP8 | AR + YaRN | 338K | text-only | 354,143 | 1239.30 / 23.71 | 1338.48 / 17.91 |

沿用 0.2.x 原生运行时（`v0.2.1`），等待 0.3.x Docker 验证；4K/128 取三次请求中位数，32K/512 测一次。

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 | GPU KV tokens | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env) | FP16 | DFlash2/7 | 262,144 | text-only | 331,998 | 1 | 1583.68 / 211.09 | 1466.17 / 210.14 |
| [dflash2-fp16kv-1x240K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x240K-text-image.env) | FP16 | DFlash2/7 | 240,384 | text+image | 293,387 | 1 | 1584.73 / 209.94 | 1443.93 / 218.32 |
| [dflash2-fp8kv-2x220K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env) | FP8 | DFlash2/7 | 2 × 220,000 | text-only | 515,625 | 1 | 1340.62 / 210.43 | 1427.11 / 208.97 |
| [dflash2-fp8kv-2x220K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env) | FP8 | DFlash2/7 | 2 × 220,000 | text-only | 515,625 | 2 | 1670.08 / 385.06 | 1487.07 / 355.14 |
| [mtp4-fp16kv-1x262K-text-image.env](fp8_w8a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env) | FP16 | MTP/4 | 262,144 | text+image | 345,301 | 1 | 1578.10 / 121.59 | 1454.63 / 120.15 |
| [mtp4-fp8kv-2x262K-text-image.env](fp8_w8a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env) | FP8 | MTP/4 | 2 × 262,144 | text+image | 650,056 | 1 | 1567.30 / 124.74 | 1428.35 / 125.80 |

在 v0.3.0 上使用 4 × T10、TP4、PCIe P2P、fast 模式和关闭 Prefix Cache 测试。4K/128 取三轮中位数；32K/512 并发 1 测一轮，并发档测三轮。

## 说明

### 2x22G 配置

- 数据于 2026-09-19 在 0.2.x 原生运行时（`v0.2.1`）下测得，硬件为 2 × RTX 2080 Ti 22 GB、NVLink（NV2）、TP2，驱动 595.91.07，CUDA 13.0，PyTorch `2.13.0+cu130`。配置沿用 0.2.x，等待 0.3.x Docker 验证。[发布版 Profile 指南](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.zh-CN.md)
- 吞吐单位为 tok/s。Launcher 每次只发送一条纯文本请求，关闭 Prefix Cache，预热不计入统计。4K/128 取三次请求中位数，32K/512 完整跑一次，输入/输出长度分别为 4,096/128 和 32,768/512 token；图像理解另行验证。

### 2x16G 与 4x16G 配置

- 测试日期为 2026-11-27 至 28 日：vLLM 2080 Ti Definitive Edition `v0.3.0`，基于官方 vLLM `v0.34.0` Docker 镜像，CUDA 13.0，PyTorch `2.14.0+cu130`，NVIDIA 驱动 610.43.03，2 × 16 GiB Tesla T10（TP2）或 4 × 16 GiB Tesla T10（TP4），PCIe P2P。使用 fast 模式并关闭 Prefix Cache。
- 吞吐单位为 tok/s。4K/128 与 32K/512 每路分别使用 4,096/128 和 32,768/512 输入/输出 token。并发 prefill 计至最晚首 token；并发 decode 只统计共同解码窗口，窗口两端各裁 10%，每端最多 250 ms。
- Qwen3.8 使用纯文本请求和 2,048-token 批处理上限。FP8 2 × 220K 使用 `1 2 3 4`，其余行使用固定 token ` the`。4K/128 取三轮中位数；32K/512 并发 1 测一轮，并发测试测三轮。在同一 PCIe switch 下，双路 FP8 和四路 NVFP4 测试的草稿接受率为 100%，零抢占；NVFP4 2 × 262K 还完成了两路并发 32K/512 请求。多路请求接近上下文上限时，DFlash 临时缓冲区可能耗尽显存。
- INT4 196K 档使用 `1 2 3 4`，草稿接受率 100%；其余 INT4 行使用 ` the`。262K FP8 KV 和 155K TQK8V4 档完成了满上下文测试。
