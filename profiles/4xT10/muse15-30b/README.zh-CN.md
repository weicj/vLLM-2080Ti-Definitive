# Muse-Glimmer 1.5 30B · 4 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

这些档使用 4 张 16 GiB T10、DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。v0.3.8 移除 NVFP4 和 FP8 权重档的固定 `KV_CACHE_MIB` 预算，改用自动 KV 分配；所有 v0.3.8 NVFP4 与 FP8 路线都是多模态（`MESSAGE_TYPE=text+image`）。Muse 视觉 MLP 在 TP rank 间做张量并行分片，FP8 TP4 1 × 1M 档每卡加载从 12.68 GiB 降到 10.58 GiB，在启用视觉塔的情况下容纳 1M 上下文（`SKIP_MM_PROFILING=1`、`GPU_UTIL=0.92`）。INT8 Coder393 档在 v0.3.8 中未改动，保留 v0.3.7-post3 的 KV 预算和实测结果。

## INT8 W8A8

Coder393-EfficientThink 的语言模型量化投影使用逐通道 INT8 权重和逐 token 动态 INT8 激活。主模型目录为 `INT8`，草稿目录为 `INT8/DFlash-2`。[权重和配套草稿](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

| Profile | 并行 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x425K-text-image.env](int8/tp2pp2/dflash2-fp8kv-2x425K-text-image.env) | TP2 × PP2 | 2 × 425,000 | 1,026,203 | 2,144.18 / 156.45 | 2,435.28 / 161.21 |
| [dflash2-fp8kv-1x262K-text-image.env](int8/tp4/dflash2-fp8kv-1x262K-text-image.env) | TP4 | 1 × 262,144 | 410,974 | 1,216.68 / 122.92 | 1,511.01 / 124.55 |

两档均使用 v0.3.7-post3 镜像（vLLM 0.34.0、CUDA 13.0），实测选中 `CutlassInt8ScaledMMLinearKernel`。TP4 使用 Superserver 的 10–13 号 T10，TP2 × PP2 使用 6–9 号。两档均使用 FP8 主模型 KV、FP16 草稿 KV、DFlash2/7 和 `FULL_DECODE_ONLY` 解码图。每卡 KV 预算分别为 1,408 和 2,200 MiB。流水线两级分别分配 29 层和 23 层。

测速关闭前缀缓存，每种长度预热后测三轮合成续写并取中位数。所有正式测速请求的续写 token 与预期一致。表中长度为每路输入和输出 token 数，吞吐为合计 tok/s。并发 decode 统计完整的共同解码区间。上下文上限依据启动 KV 分配和准入检查。[测速脚本](../../../tools/profile_request.py)

两档均按各自的并发数通过图像颜色识别和 65,701-token 长文检索。测速和检索期间 KV 抢占为零。

```bash
hf download nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --revision c1d003d164cdfd63707f16b9da961f2ce5015018 \
  --include 'INT8/*' --local-dir ./models/Muse-Coder393
```

下方命令使用 TP2 × PP2 双路档。单路使用表中的 TP4 档。

```bash
profile=4xT10/muse15-30b/int8/tp2pp2/dflash2-fp8kv-2x425K-text-image.env
model_dir="$PWD/models/Muse-Coder393/INT8"
./launcher.sh --profile "$profile" --model-dir "$model_dir" \
  --speculative-model "$model_dir/DFlash-2" --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --long-prefill-token-threshold 512 \
  --prefill-schedule-interval 1
```

## FP8

FP8 使用 Firworks W8A16 权重和 Meta 官方 BF16 DFlash2 草稿。v0.3.8 档移除了固定 FP8 KV 预算，TP2 × PP2 与 TP4 路线均支持图文输入。

| Profile | 并行 | 权重 | 主模型 KV | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | 1 × 1,048,576 | 1,351,229 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | 2 × 560,000 | 1,283,030 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp4/dflash2-fp8kv-1x1M-text-image.env) | TP4 | FP8 (W8A16) | FP8 | text+image | 1 × 1,048,576 | 1,067,528 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |

v0.3.8 的 FP8 实测使用 Superserver 的 6–9 号 T10（TP2 × PP2）和 10–13 号 T10（TP4）、Launcher fast 模式、DFlash2/7 和 FP16 草稿 KV、`FULL_DECODE_ONLY` 解码 CUDA Graph、关闭前缀缓存、图文输入，并使用 token prefill 上限 512、每步调度一次。4K/128 与 32K/512 为单路结果；2 × 560K 行给出两路 128/8096 的 N 路并发解码。TP2 × PP2 两档使用 `GPU_UTIL=0.92` 为流水线 KV 和 CUDA Graph 留出余量；TP4 1 × 1M 使用 `GPU_UTIL=0.92`、`SKIP_MM_PROFILING=1` 和 512 图像 token 上限（`MM_PROCESSOR_KWARGS`），每卡加载 10.58 GiB，准入 1,067,528 KV token（1.02×）。启动容量来自引擎分配和准入检查。固定预算时期的历史数据保留在[测速参考](../../../docs/muse-glimmer-benchmarks.zh-CN.md)。

## NVFP4

NVFP4 使用 Meta 官方 NVFP4 权重和配套 DFlash2 草稿。v0.3.8 档移除 `KV_CACHE_MIB` 并使用图文输入（图像 token 上限 512）。

### TP2 × PP2

| Profile | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 调度（token / 步） | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |

4 × 1M 使用 32/20 分层，并发 prefill 上限 256 token、每步调度一次。8 × 512K 使用 31/21 分层、Launcher 默认的 128-token 上限和每 4 步间隔。两档均为图文输入；4 × 1M 使用 `GPU_UTIL=0.92`，8 × 512K 使用 `0.90`，为流水线 KV 和 CUDA Graph 留出余量。视觉 MLP 在两个 TP rank 间做张量并行分片，降低 PP0 模型加载并提高 FP8 TP2 × PP2 启动 KV 容量；NVFP4 TP2 × PP2 路线仍由第二级流水线限制共享 KV token 上限。固定预算时期的早期数据见[测速参考](../../../docs/muse-glimmer-benchmarks.zh-CN.md)。

### TP4

| Profile | 并行 | 权重 | 主模型 KV | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 2 × 1,048,576 | 4,099,284 | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 4 × 512,000 | 3,885,972 | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 8 × 256,000 | 3,530,452 | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |

v0.3.8 的 TP4 NVFP4 实测使用 10–13 号 T10、DFlash2/7 和 FP16 草稿 KV、`FULL_DECODE_ONLY` 解码 CUDA Graph、关闭前缀缓存、图文输入（图像 token 上限 512），并使用 512-token prefill 上限、每步调度一次。视觉 MLP 在 4 个 TP rank 间做张量并行分片。三个档均使用 `GPU_UTIL=0.90` 为 DFlash2 Graph 捕获留出余量。启动容量来自引擎分配和准入检查。

## 启动

先运行 `./build.sh` 构建当前版本的镜像，再从同一目录启动。

FP8 使用 Firworks W8A16 权重和 Meta 官方 BF16 DFlash2 草稿。

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

TP4 FP8 对照（多模态，1 × 1M）。

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

NVFP4 使用 Meta 官方 NVFP4 权重和配套 DFlash2 草稿。

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast --set DISABLE_PREFIX_CACHING=1
```

使用 `dflash2-nvfp4kv-4x1M-text-image.env` 时，附加 `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` 即可复现四路档的调度设置。

TP4 NVFP4 启动示例。

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

表中 v0.3.8 FP8 与 NVFP4 数据使用 `vllm-2080ti:0.3.8-vllm0.34.0`，在 Superserver T10 上以 Launcher fast 模式、关闭前缀缓存、合成续写运行：三次顺序 4K/128（取中位数）、一次 32K/512，以及按 profile 并发数执行一次满并发 128/8096。4K/128 与 32K/512 为单路结果；最后一列为 N 路并发解码。TP2 × PP2 4 × 1M 使用 `256 / 1`，8 × 512K 使用 `128 / 4`，其余 FP8/NVFP4 档使用 `512 / 1`。所有档均为图文输入。仅 FP8 TP4 1 × 1M 档设置 `SKIP_MM_PROFILING=1`；TP2 × PP2 与 TP4 NVFP4 档使用默认多模态启动 profiling。INT8 Coder393 档沿用 v0.3.7-post3。多模态 FP8 TP4 路线通过图像卡片 OCR/颜色/形状冒烟检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
