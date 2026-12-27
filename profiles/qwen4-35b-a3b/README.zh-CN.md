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
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── fp8_w8a16/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
└── experimental/
    ├── nvfp4_w4a16/
    │   ├── 2x16G/
    │   │   └── tp2/
    │   └── 4x16G/
    │       └── tp4/
    └── fp8_w8a16/
        └── 4x16G/
            └── tp4/
```

## int4_w4a16

权重 [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-fp8kv-1x420K-text-image.env](int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env) | FP8 | DFlash2/7 | 1 × 420,000 | 图文 | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |

使用 AutoRound INT4 权重、FP8 主 KV、DFlash2 n=7、P2P、内存 Engram 和 FULL decode CUDA Graph，在 v0.3.5-post4 上实测。4K/128 取三次中位数；32K/512 预热后测一次。

## nvfp4_w4a16

权重 [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP 草稿 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

使用 NVFP4 权重、NVFP4 主 KV、2,048-token 分块、DFlash2 n=7、FP16 草稿 KV 和内存 Engram，在 v0.3.5-post4 上实测。

### 2x22G

在 2x2080Ti 22 GiB 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 消息 |
| --- | --- | --- | ---: | --- |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | 1 x 1M | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | 2 x 524K | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env) | FP8 | DFlash2/7 | 3 x 300K | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | 4 x 262K | text+image |

使用 NVFP4 权重、FP8 主 KV 和 DFlash2 n=7，运行于 2 × RTX 2080 Ti 22 GiB、TP2。

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 3 × 1,048,576 | 3,489,048 | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 4 × 800,000 | 3,436,132 | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 8 × 400,000 | 3,211,483 | 6212.18 / 612.58 | 6534.90 / 217.03 |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 524,288 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 262,144 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

TP2 × PP2 配置以 NVFP4 KV 搭配 MTP n=3，草稿使用同级 FP8 检查点的 MTP 权重；TP4 配置以 FP8 KV 搭配 DCP2 与 DFlash2 n=7。

## fp8_w8a16

权重 [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 草稿 [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 1 × 1,048,576 | 1,159,947 | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [mtp3-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 2 × 560,000 | 1,120,000 | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 4 × 280,000 | 1,206,301 | 4961.51 / 379.67 | 4782.26 / 367.61 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7（增量） | TP2 × PP2 | 1 × 1,048,576 | 1,296,922 | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7（增量） | TP2 × PP2 | 2 × 560,000 | 1,211,347 | 5856.02 / 517.70 | 4927.13 / 508.04 |
| [dflash2-fp8kv-1x850K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 850,000 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [dflash2-fp8kv-2x360K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x360K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 360,000 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 200,000 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

TP2 × PP2 配置使用 MTP n=3 或增量 DFlash2 n=7，并启用 fast 模式 SM75 tuned 内核；TP4 配置使用 DCP2、DFlash2 n=7 与 FP8 KV。

## 实验性

以下路线位于 `profiles/qwen4-35b-a3b/experimental/`，均设置 `EXPERIMENTAL=1`。

### nvfp4_w4a16

权重 [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP 草稿 [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

#### 2x16G

在 2xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 输入 | 启动 KV 容量 (token) | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 5,882 / 312 | 5,096 / 308 |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | 图文 | 208,896 | 4,681 / 284 | 4,146 / 274 |

Top-4 和 Top-16 为实验性 Token Alpha 配置；100K/512 吞吐见下方说明。

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x800K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 1 × 800,000 | 841,823 | 7106.67 / 387.87 | 3446.53 / 379.56 |
| [dflash2-fp8kv-2x375K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 2 × 375,000 | 776,856 | 4911.79 / 637.75 | 3341.70 / 629.65 |
| [dflash2-fp8kv-3x220K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 3 × 220,000 | 700,000 | 3552.06 / 785.86 | 3455.96 / 812.79 |
| [dflash2-fp8kv-1x500K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env) | FP8 | DFlash2/7 | TP4（循环 ×3） | 1 × 500,000 | 709,433 | 1809.59 / 156.92 | 1682.41 / 155.65 |
| [dflash2-fp8kv-2x245K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env) | FP8 | DFlash2/7 | TP4（循环 ×3） | 2 × 245,000 | 588,636 | 1141.08 / 268.38 | 1300.88 / 254.60 |

DCP1 配置关闭解码上下文分片；循环配置使用 Looped Qwen4 v3 三轮前向，需要在 Launcher 中设置适配器路径。详见下方说明。

### fp8_w8a16

权重 [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 草稿 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 草稿 [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x220K-text-image-dcp1.env](experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4（DCP1） | 1 × 220,000 | 239,090 | 7046.10 / 372.92 | 3429.74 / 367.32 |
| [dspine2-fp8kv-1x131K-text-only.env](experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env) | FP8 | DFlash2/7 | TP4（DCP1，DSpine2） | 1 × 131,072 | 206,861 | 6316.7 / 285.10 | 3301.5 / 283.08 |

DCP1 配置关闭解码上下文分片；DSpine2 使用 Tencent DSpine2-b8 草稿，最多支持 131,072 token 的纯文本单路服务。DSpine2 对比和容量验证见[实验文档](../../docs/qwen4-35b-a3b-4xt10-experiments.zh-CN.md)。

## 说明

### 测速口径

- 按表中路数并行发起纯文本续写，每路使用完整输入长度。4K/128 取三轮中位数，32K/512 测一轮。Prefill 用总输入 token 数除以从首个请求发出到所有请求收到首 token 的耗时；decode 统计共同解码窗口内的总吞吐。上下文容量由启动 KV 池确认；吞吐测试最长 32K 输入。
- 除特别说明外，测试使用同一 PCIe switch 下的 4 × T10 16 GiB、DFlash2 n=7、FP8 主模型 KV、FP16 草稿 KV、Humming、内存 Engram 和 FULL decode CUDA Graph，分块为 4,096 token。

### 2x16G 配置

- AutoRound INT4 和 NVFP4 KV 配置在 v0.3.5-post4 上使用 2 × T10 16 GiB、同一 PCIe switch 下 P2P、DFlash2 n=7、FP16 草稿 KV、内存 Engram 和 FULL decode CUDA Graph 实测。AutoRound INT4 使用 FP8 主 KV 和 4,096-token 分块；NVFP4 KV 配置使用 2,048-token 分块。两个主配置均通过图像问答。
- 吞吐采用高接受率合成文本续写，4K/128 取三次中位数，32K/512 为预热后一次；容量来自启动日志。[调优、长上下文及质量测试](../../docs/qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md)
- 两个实验性 Top-K 配置使用 RadixArk NVFP4 权重、NVFP4 主 KV、DFlash2 n=7 与 FP16 草稿 KV，并启用 Token Alpha 校准。100K/512 吞吐分别为 Top-4 4,749 / 292、Top-16 3,893 / 261。详见 [Qwen4 35B-A3B 2 × T10 基准文档](../../docs/qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md#experimental-routed-expert-count)。

### 4x16G FP8 配置

- TP2 × PP2 配置使用显存利用率 0.94、MTP n=3 或 DFlash2 n=7、均衡的 21/19 或 22/18 解码层划分、50,176 像素图像处理，以及 fast 模式 SM75 tuned QSA/GDN/PCIe 内核（不启用 HC sequence parallelism）。单、双路 MTP 使用 4,096-token 分块；4 × 280K MTP 使用 1,024-token 分块，使四卡峰值差保持在 3% 以内并容纳四路并发；两档增量 DFlash2 使用 2,048-token 分块，并需要 `docker/sm75/patches/qwen4/dflash2-pp2.patch`。实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`。
- TP4 配置使用 DCP2、DFlash2 n=7、静态 FP8 KV、显存利用率 0.96、4,096-token 分块、FP16 草稿 KV、内存 Engram 和 FULL decode CUDA Graph。实测使用 v0.3.5-post4。双路及三路配置允许单条请求使用整批预填充预算。
- 五档 TP2 × PP2 与三档 TP4 配置均通过启动 smoke、图像问答、预热及合成续写。启动 FP8 KV 池覆盖 1.12M–1.30M tokens；4 × 280K DFlash2 尝试因 KV 准入不足（1,006,250 < 1,120,000）未发布。启动与峰值差为四张卡之间的极差，均保持在 3% 以内；长 prompt 的多 chunk 可在排队 chunk 之间重叠 PP0 与 PP1 工作，而单个 4K chunk 没有跨阶段 overlap。
- 850K 单路配置在预热后测了一轮 102,400 输入、512 输出，达到 5,787.38 / 338.05 tok/s，并在 v0.3.5 上通过了 849,872 输入 / 128 输出的满窗口测试。

- DCP1 QSA 优化实验和 DSpine2 对比见 [Qwen4 4 × T10 实验路线](../../docs/qwen4-35b-a3b-4xt10-experiments.zh-CN.md)。

### 4x16G NVFP4 配置

- TP2 × PP2 配置采用 22/18 解码层划分，3 × 1M 与 4 × 800K 使用显存利用率 0.94，8 × 400K 使用 0.95，分块为 4,096 token，启用 tuned SM75 内核和 50,176 像素图像处理；实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`。NVFP4 权重搭配 NVFP4 KV，草稿使用同级 FP8 检查点的 MTP 权重。
- TP4 配置使用 DCP2、DFlash2 n=7、FP8 KV、FP16 草稿 KV；1 × 1M 与 2 × 524K 使用显存利用率 0.95，4 × 262K 使用静态 KV 与 0.96；实测使用 v0.3.5-post4。双路配置允许单条请求使用整批预填充预算；四路配置在并发时每路限制为 1,024 token 预填充上限。
- 三档 TP2 × PP2 配置均通过启动 smoke、图像问答、预热及合成续写。启动 NVFP4 KV 池容量为 3.21M–3.49M tokens，可覆盖 3 × 1M、4 × 800K 与 8 × 400K，其中 1M 上下文最多可容纳三路；8 × 400K 使用 0.95，因为 0.94 下八路与 CUDA Graph 开销会使 KV 池低于 8 × 400K。四卡启动与峰值差保持在 3% 以内。NVFP4 权重 + NVFP4 KV 的 DFlash2 候选未发布：3 × 1M 因 KV 准入不足（2,868,163 < 3,145,728）失败，2 × 1M 因 DFlash2 草稿 KV 与目标 embedding 副本位于 PP1，启动差 5.35%、峰值差 5.75%。
- 三档 TP4 配置均通过标称并发的图像问答与合成续写。

### DCP1 与循环配置（4x16G）

- DCP1 配置（FP8 和 NVFP4）在 4 × T10 16 GiB、同一 PCIe switch 下 P2P 和基于 vLLM v0.34.0 的 v0.3.5-post4 运行时上实测。配置启用 DFlash2 n=7、FP8 主 KV、FP16 草稿 KV、Humming、内存 Engram 和 FULL decode CUDA Graph，分块为 4,096 token。
- v0.3.5-post4 实验性循环配置使用 Looped Qwen4 v3，循环三次，开启 FP8 主 KV、FP16 草稿 KV 和 DFlash2 n=7。请在 Launcher 运行时菜单中设置适配器路径。[循环模式用法](../../docs/non-interactive-launch.zh-CN.md#qwen4-循环模式)
- 两档循环配置均使用同一 PCIe 交换芯片下的四张 T10 和 Humming 专家算子；均通过图像问答和标称并发的纯文本续写。4K/128 取预热后三次中位数，32K/512 取预热后一次。

## 启动

先运行 `./build.sh` 构建当前版本镜像，再从仓库根目录启动。相对的 `SPECULATIVE_MODEL` 名称会解析为目标模型目录旁的兄弟目录。TP2 × PP2 的 DFlash2 增量配置需要带 `dflash2-pp2.patch` 的运行时镜像。

```bash
./launcher.sh --profile qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 DFlash2 参考：

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```
