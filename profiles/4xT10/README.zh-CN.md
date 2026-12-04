# 4xT10 Profiles

语言：[English](README.md) | 简体中文

## Qwen4 35B-A3B

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

| Profile | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4](qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 × 1,048,576 | 图文 | 1,468,006 | 2972.17 / 288.58 | 1954.34 / 241.31 |
| [NVFP4](qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 × 524,288 | 图文 | 1,339,632 | 2736.74 / 509.95 | 2139.26 / 414.25 |
| [NVFP4](qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 × 262,144 | 图文 | 1,106,645 | 3414.53 / 567.05 | 2431.67 / 474.69 |
| [FP8](qwen4-35b-a3b/fp8/dflash2-fp8kv-1x393K-text-image.env) | 1 × 393,216 | 图文 | 420,649 | 2955.21 / 284.00 | 1984.18 / 240.50 |
| [FP8](qwen4-35b-a3b/fp8/dflash2-fp8kv-2x151K-text-image.env) | 2 × 151,552 | 图文 | 308,614 | 2793.90 / 465.06 | 2127.72 / 389.95 |

实测环境为 4 × T10 16 GiB、同一 PCIe 交换芯片内 P2P、v0.3.3 Docker（官方 vLLM v0.34.0 底座）。全部使用 DFlash2（n=7）、主模型 FP8 KV、草稿 FP16 KV、Marlin、内存 Engram 和 FULL decode CUDA Graph。Prefill 批次为 2048 token。四卡档启用 DCP=2。

按表中路数并行发起纯文本续写请求。4K/128 取三轮中位数，32K/512 测一轮。上下文容量由启动时的 KV 池确认，吞吐测试最长为 32K 输入。

## Qwen3.8 Flash Next GGUF

GGUF 支持仍处于实验阶段。Profile 使用 TP4 × PP1、DCP=2、FP8 E4M3 KV 和 DFlash2 七草稿。将原始模型的配置和 tokenizer 目录设为 `MODEL_DIR`，下载全部 GGUF 分片，并在交互菜单将 `GGUF_FILE` 指向首分片、`GGUF_MM_PROJ` 指向 BF16 视觉投影。 [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q2_0) · [模型配置与 tokenizer](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [DFlash2 草稿](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) · [ISTA Coder IQ1_M 及视觉投影](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43)

Flash Next GGUF 可在 Launcher 打开前缀缓存，使用常规 KV 分配。四卡 UD-Q2_0 在每卡 1,250 MiB 的 KV 预算下通过 2 × 8,192 token 容量检查。 [缓存验证](../../docs/deepseek-v41-sm75-performance-audit.zh-CN.md#qwen38-flash-next-gguf-前缀缓存)

| Profile | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [UD-Q2_0 单路图文](qwen38-flash-next/ud-q2-0/dflash2-fp8kv-1x262K-text-image.env) | 1 × 262,144 | 262,144 | 1 | 1196.30 / 161.95 | 1007.15 / 150.51 |
| [ISTA Coder IQ1_M 三路图文](qwen38-flash-next/iq1-m-coder/dflash2-fp8kv-3x262K-text-image.env) | 3 × 262,144 | 786,432 | 1 | 1233.53 / 146.46 | 1055.65 / 138.44 |
| ↳ 同一 Profile | 3 × 262,144 | 786,432 | 3 | 1217.15 / 202.51 | 1028.36 / 190.07 |

数据来自带额外 GGUF 算子的 vLLM v0.34.0 SM75 实验镜像，使用 SSD 直读 PLE 和 FULL 解码 CUDA Graph。预填充分块为 2,048 token。IQ1_M 使用独立 KV 页池，每卡 KV 预算为 4,096 MiB。

v0.3.1 发布镜像复核了两档的启动 KV 容量，均通过图文冒烟。吞吐按预填充 / 解码显示，单位为 tok/s。测试使用 Launcher 纯文本续写序列，草稿接受率为 100%。4K/128 取三轮中位数，并发解码统计共同解码窗口内的总吞吐。

## Qwen3.8-27B-FP8

权重 [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · DFlash2 草稿权重 [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](qwen38-27b/w8a16/dflash2-fp16kv-1x262K-text-only.env) | 262,144 | FP16 | DFlash2/7 | text-only | 331,998 | 1 | 1583.68 / 211.09 | 1466.17 / 210.14 |
| [dflash2-fp16kv-1x240K-text-image.env](qwen38-27b/w8a16/dflash2-fp16kv-1x240K-text-image.env) | 240,384 | FP16 | DFlash2/7 | text+image | 293,387 | 1 | 1584.73 / 209.94 | 1443.93 / 218.32 |
| [dflash2-fp8kv-2x220K-text-only.env](qwen38-27b/w8a16/dflash2-fp8kv-2x220K-text-only.env) | 2 × 220,000 | FP8 | DFlash2/7 | text-only | 515,625 | 1 | 1340.62 / 210.43 | 1427.11 / 208.97 |
| [dflash2-fp8kv-2x220K-text-only.env](qwen38-27b/w8a16/dflash2-fp8kv-2x220K-text-only.env) | 2 × 220,000 | FP8 | DFlash2/7 | text-only | 515,625 | 2 | 1670.08 / 385.06 | 1487.07 / 355.14 |
| [mtp4-fp16kv-1x262K-text-image.env](qwen38-27b/w8a16/mtp4-fp16kv-1x262K-text-image.env) | 262,144 | FP16 | MTP/4 | text+image | 345,301 | 1 | 1578.10 / 121.59 | 1454.63 / 120.15 |
| [mtp4-fp8kv-2x262K-text-image.env](qwen38-27b/w8a16/mtp4-fp8kv-2x262K-text-image.env) | 2 × 262,144 | FP8 | MTP/4 | text+image | 650,056 | 1 | 1567.30 / 124.74 | 1428.35 / 125.80 |

## Qwen3.8-27B-NVFP4

权重 [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · DFlash2 草稿权重 [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

| Profile | 上下文 | KV | 投机解码 | 消息 | GPU KV tokens | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](qwen38-27b/w4a16/dflash2-fp16kv-1x262K-text-only.env) | 262,144 | FP16 | DFlash2/7 | text-only | 443,917 | 1 | 1559.39 / 249.82 | 1443.68 / 246.30 |
| [dflash2-fp8kv-2x262K-text-only.env](qwen38-27b/w4a16/dflash2-fp8kv-2x262K-text-only.env) | 2 × 262,144 | FP8 | DFlash2/7 | text-only | 703,905 | 1 | 1561.66 / 247.63 | 1428.82 / 243.43 |
| [dflash2-tqk8v4-4x220K-text-only.env](qwen38-27b/w4a16/dflash2-tqk8v4-4x220K-text-only.env) | 4 × 220,000 | TQK8V4 | DFlash2/7 | text-only | 956,153 | 1 | 1517.36 / 304.25 | 1424.45 / 275.50 |
| [dflash2-tqk8v4-4x220K-text-only.env](qwen38-27b/w4a16/dflash2-tqk8v4-4x220K-text-only.env) | 4 × 220,000 | TQK8V4 | DFlash2/7 | text-only | 956,153 | 4 | 1585.96 / 797.18 | 1540.44 / 711.94 |
| [mtp4-fp16kv-1x262K-text-image.env](qwen38-27b/w4a16/mtp4-fp16kv-1x262K-text-image.env) | 262,144 | FP16 | MTP/4 | text+image | 451,426 | 1 | 1557.56 / 143.11 | 1437.54 / 137.96 |
| [mtp4-fp8kv-2x262K-text-image.env](qwen38-27b/w4a16/mtp4-fp8kv-2x262K-text-image.env) | 2 × 262,144 | FP8 | MTP/4 | text+image | 853,104 | 1 | 1547.72 / 141.89 | 1412.98 / 124.51 |

## Inkling 2 Mini

权重与草稿 [官方权重](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 草稿](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

所有档使用 FP8 主模型 KV。DSpark/7 自动加载官方权重里的 `mtp.safetensors`。DFlash2/7 使用 FP16 草稿 KV 和 LBNHC 布局。

| Profile | 并发 × 每路上下文 | 测速并发 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-1x1048K-text-image.env](inkling-2-mini/dspark7-fp8kv-1x1048K-text-image.env) | 1 × 1,048,576 | 1 | 1,252,517 | 3495.49 / 314.43 | 3517.83 / 232.72 |
| [dspark7-fp8kv-2x500K-text-image.env](inkling-2-mini/dspark7-fp8kv-2x500K-text-image.env) | 2 × 500,000 | 2 | 1,438,512 | 2014.68 / 405.64 | 2047.55 / 273.72 |
| [dspark7-fp8kv-4x250K-text-image.env](inkling-2-mini/dspark7-fp8kv-4x250K-text-image.env) | 4 × 250,000 | 4 | 1,256,622 | 1539.25 / 570.08 | 1288.98 / 372.64 |
| [dflash2-fp8kv-1x1048K-text-image.env](inkling-2-mini/dflash2-fp8kv-1x1048K-text-image.env) | 1 × 1,048,576 | 1 | 1,258,521 | 3729.50 / 290.63 | 3480.09 / 232.84 |
| [dflash2-fp8kv-2x512K-text-image.env](inkling-2-mini/dflash2-fp8kv-2x512K-text-image.env) | 2 × 512,000 | 2 | 1,083,356 | 3398.49 / 444.66 | 3353.87 / 338.78 |
| [dflash2-fp8kv-4x250K-text-image.env](inkling-2-mini/dflash2-fp8kv-4x250K-text-image.env) | 4 × 250,000 | 4 | 1,013,599 | 2966.63 / 653.72 | 2992.04 / 427.90 |

## 测试说明

- **环境**为vLLM 2080 Ti Definitive Edition `v0.3.0`，基于官方 vLLM `v0.34.0` Docker 镜像。CUDA 13.0、PyTorch `2.14.0+cu130`、NVIDIA 驱动 610.43.03。4 张 16 GiB Tesla T10，TP4、PCIe P2P，使用 fast 模式并关闭 Prefix Cache。Inkling 使用 NCCL。测试日期为 2026-11-27 至 28 日。
- **吞吐**单位为 tok/s，4K/128 与 32K/512 分别是每路 4,096 输入 / 128 输出和 32,768 输入 / 512 输出。并发 prefill 以最晚首 token 为止，并发 decode 只统计共同解码窗口，窗口两端各裁 10%，每端最多 250 ms。
- **Qwen** 用纯文本测速，批处理上限为 2,048 token。FP8 2 × 220K 使用 `1 2 3 4` 续写，其余使用固定 token ` the`。4K/128 取三轮中位数，32K/512 单路跑一次，并发取三轮。同一 PCIe switch 下的双路 FP8 和四路 NVFP4 测试均为 100% 草稿接受率、零抢占。NVFP4 2 × 262K 也跑通双路 32K/512。多路请求同时接近上下文上限时，DFlash 临时缓冲仍可能耗尽显存。
- **Inkling** 的 DSpark/7 和 DFlash2/7 用 `1 2 3 4` 高接受率续写，每路包含一张 480 × 480 图片。4K/128 取三轮中位数。32K/512 的 DSpark/7 取两轮，DFlash2/7 取三轮。四路 DFlash2 在同一 PCIe switch 下复测，批处理上限 1024，prefill 阈值 256。长上下文吞吐实测每路最多 32,768 输入 token，表中 KV 容量为启动估算。DFlash2/7 的草稿接受率为 100%，零抢占。
