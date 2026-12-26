# Qwen4 35B-A3B · 4 × T10

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

权重 [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [草稿隐藏状态参考](https://github.com/incoai/splash/pull/951)

各档使用 4 × 16 GiB T10，支持图文输入；TP2 × PP2 档图像处理器限制为 50,176 像素；DFlash2 使用 FP16 草稿 KV，并启用 decode CUDA Graph。TP2 × PP2 档在 fast 模式启用 SM75 tuned QSA/GDN/PCIe 内核但不启用 HC sequence parallelism，解码层采用均衡的 21/19 或 22/18 划分；TP4 档使用 DCP2。启动 KV tokens 来自引擎分配与并发准入；吞吐为合计 prefill / decode tok/s，4K/128 取三轮中位数，32K/512 测一轮。

## FP8

FP8 使用 Qwen 的 FP8 检查点。TP2 × PP2 档使用 MTP n=3，并附带两档增量 DFlash2 n=7；TP4 档使用 DCP2 与 FP8 KV 的 DFlash2 n=7。

### TP2 × PP2

五档均使用显存利用率 0.94；FP8 MTP 档使用 MTP n=3，增量档使用 DFlash2 n=7。单、双路 MTP 档使用 4,096 token 分块，4 × 280K MTP 档改用 1,024 token 分块，使四卡峰值差保持在 3% 以内并容纳四路并发；两档 DFlash2 增量档使用 2,048 token 分块，并需要 `docker/sm75/qwen4/dflash2-pp2.patch`。实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`。

| Profile | 解码 | 并发 × 每路上下文 | 启动 KV tokens | 启动 / 峰值差 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | MTP n=3 | 1 × 1,048,576 | 1,159,947 | 2.19% / 2.81% | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [mtp3-fp8kv-2x560K-text-image.env](fp8/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | MTP n=3 | 2 × 560,000 | 1,120,000 | 2.22% / 2.23% | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | MTP n=3 | 4 × 280,000 | 1,206,301 | 1.77% / 1.93% | 4961.51 / 379.67 | 4782.26 / 367.61 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | DFlash2 n=7 增量 | 1 × 1,048,576 | 1,296,922 | 1.47% / 0.60% | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [dflash2-fp8kv-2x560K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | DFlash2 n=7 增量 | 2 × 560,000 | 1,211,347 | 1.32% / 0.67% | 5856.02 / 517.70 | 4927.13 / 508.04 |

五档均通过启动 smoke、图像问答、预热及合成续写。启动 FP8 KV 池覆盖 1.12M–1.30M tokens；4 × 280K DFlash2 尝试因 KV 准入不足（1,006,250 < 1,120,000）未发布。启动与峰值差为四张卡之间的极差，均保持在 3% 以内；长 prompt 的多 chunk 可在排队 chunk 之间重叠 PP0 与 PP1 工作，而单个 4K chunk 没有跨阶段 overlap。

### TP4

TP4 档使用 DCP2、DFlash2 n=7、静态 FP8 KV、显存利用率 0.96、4,096 token 分块、FP16 草稿 KV、内存 Engram 与 FULL decode CUDA Graph，实测使用 v0.3.5-post4。双路及三路档允许单条请求使用整批预填充预算。

| Profile | 解码 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x850K-text-image.env](fp8/tp4/dflash2-fp8kv-1x850K-text-image.env) | DFlash2 n=7 | 1 × 850,000 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [dflash2-fp8kv-2x360K-text-image.env](fp8/tp4/dflash2-fp8kv-2x360K-text-image.env) | DFlash2 n=7 | 2 × 360,000 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8/tp4/dflash2-fp8kv-3x200K-text-image.env) | DFlash2 n=7 | 3 × 200,000 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

三档均通过标称并发的图像问答与合成续写。850K 单路档在预热后测了一轮 102,400 输入、512 输出，达到 5,787.38 / 338.05 tok/s，并在 v0.3.5 上通过了 849,872 输入 / 128 输出的满窗口测试。

## NVFP4

NVFP4 使用 RadixArk 的 NVFP4 权重。TP2 × PP2 档以 NVFP4 KV 搭配 MTP n=3，草稿使用同父目录 FP8 检查点的 MTP 权重；TP4 档以 FP8 KV 搭配 DCP2 与 DFlash2 n=7。

### TP2 × PP2

三档采用 22/18 解码层划分，3 × 1M 与 4 × 800K 使用显存利用率 0.94，8 × 400K 使用 0.95；均使用 4,096 token 分块与 tuned SM75 内核。实测使用 v0.3.7-post3 与运行时镜像 `vllm-2080ti:0.3.7-post3-vllm0.34.0`。

| Profile | 解码 | 并发 × 每路上下文 | 启动 KV tokens | 启动 / 峰值差 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | MTP n=3，FP8 草稿 | 3 × 1,048,576 | 3,489,048 | 0.53% / 1.03% | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | MTP n=3，FP8 草稿 | 4 × 800,000 | 3,436,132 | 0.49% / 0.04% | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | MTP n=3，FP8 草稿 | 8 × 400,000 | 3,211,483 | 0.59% / 0.77% | 6212.18 / 612.58 | 6534.90 / 217.03 |

三档均通过启动 smoke、图像问答、预热及合成续写。启动 NVFP4 KV 池容量为 3.21M–3.49M tokens，可覆盖 3 × 1M、4 × 800K 与 8 × 400K，其中 1M 上下文最多可容纳三路。8 × 400K 使用 0.95，因为 0.94 下八路与 CUDA Graph 开销会使 KV 池低于 8 × 400K。四卡启动与峰值差保持在 3% 以内。NVFP4 权重 + NVFP4 KV 的 DFlash2 候选未发布：3 × 1M 因 KV 准入不足（2,868,163 < 3,145,728）失败，2 × 1M 因 DFlash2 草稿 KV 与目标 embedding 副本位于 PP1，启动差 5.35%、峰值差 5.75%。

### TP4

TP4 档使用 DCP2、DFlash2 n=7、FP8 KV、FP16 草稿 KV；1 × 1M 与 2 × 524K 使用显存利用率 0.95，4 × 262K 使用静态 KV 与 0.96。实测使用 v0.3.5-post4。双路档允许单条请求使用整批预填充预算；四路档在并发时每路限制为 1,024 token 预填充上限。

| Profile | 解码 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/tp4/dflash2-fp8kv-1x1M-text-image.env) | DFlash2 n=7 | 1 × 1,048,576 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/tp4/dflash2-fp8kv-2x524K-text-image.env) | DFlash2 n=7 | 2 × 524,288 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/tp4/dflash2-fp8kv-4x262K-text-image.env) | DFlash2 n=7 | 4 × 262,144 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

三档均通过标称并发的图像问答与合成续写。

## 启动

先运行 `./build.sh` 构建当前版本镜像，再从仓库根目录启动。相对的 `SPECULATIVE_MODEL` 名称会解析为目标模型目录旁的兄弟目录。TP2 × PP2 的 DFlash2 增量档需要带 `dflash2-pp2.patch` 的运行时镜像。

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 DFlash2 参考：

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/nvfp4/tp4/dflash2-fp8kv-4x262K-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md) · [循环](../../experimental/qwen4-35b-a3b-loop/README.zh-CN.md) · [DSpine2](../../experimental/qwen4-35b-a3b-dspine2/README.zh-CN.md)
