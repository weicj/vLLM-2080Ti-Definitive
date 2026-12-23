# Muse-Glimmer 1.5 30B · 4 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

使用 4 张 16 GiB T10，支持图文。所有档均使用 DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。

## FP8

FP8 使用 Firworks W8A16 权重和 Meta 官方 BF16 DFlash2 草稿。表格先列 TP2 × PP2，再列 TP4。

| Profile | 并行 | 权重 | 主模型 KV | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1048K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 1 × 1,048,576 | 1,182,049 | 1,514.40 / 109.63 | 1,703.42 / 110.77 |
| [dflash2-fp8kv-2x525K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x525K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 2 × 525,000 | 1,077,993 | 1,654.80 / 204.71 | 1,708.87 / 194.79 |
| [dflash2-fp8kv-1x180K-text-image.env](fp8/tp4/dflash2-fp8kv-1x180K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 1 × 180,000 | 216,826 | 1,321.38 / 152.25 | 1,266.10 / 154.33 |

## NVFP4

NVFP4 使用 Meta 官方 NVFP4 权重和配套 DFlash2 草稿。

### TP2 × PP2

| Profile | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1048K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image.env) | 4 × 1,048,576 | 4,412,983 | 1,703.57 / 473.59 | 1,710.20 / 480.44 |

四路档使用 32/20 分层，按 256-token 并发预填充上限、每步调度一次进行测速，四路图像检查全部通过。

| Profile | 并发 × 每路上下文 | 启动 KV tokens | 128/8,096 prefill / 共同 decode |
| --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-8x500K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env) | 8 × 500,000 | 4,039,238 | ≈610 / 710.11 |

八路测速使用每路 128 输入 / 8,096 输出 token 和 Launcher 默认的 128-token 并发预填充上限、每 4 步调度一次。八路图像检查全部通过，测速期间观察到八路同时运行、等待队列为零，KV 抢占为零。

### TP4

| Profile | 并行 | 权重 | 主模型 KV | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env) | TP4 | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env) | TP4 | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |

## 启动

先运行 `./build.sh` 构建当前版本的镜像，再从同一目录启动。

FP8 使用 Firworks W8A16 权重和 Meta 官方 BF16 DFlash2 草稿。

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

TP4 FP8 对照。

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x180K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

NVFP4 使用 Meta 官方 NVFP4 权重和配套 DFlash2 草稿。

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast
```

使用 `dflash2-nvfp4kv-4x1048K-text-image.env` 时，附加 `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` 即可复现四路档的调度设置。

TP4 NVFP4 对照。

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

NVFP4 TP4 数据来自 post1。FP8 和 NVFP4 TP2 × PP2 使用带 KV 捕获修复的 post2 构建镜像实测，TP2 × PP2 的镜像还包含 Muse 流水线补丁。FP8 每卡 KV 预算分别为 TP4 的 768 MiB、TP2 × PP2 单路的 2,400 MiB 和双路的 2,272 MiB。测速关闭前缀缓存并使用纯文本合成续写。各测速列分别表示每路输入和输出 token 数，吞吐为合计 tok/s。启动 KV 容量来自引擎分配和并发准入检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
