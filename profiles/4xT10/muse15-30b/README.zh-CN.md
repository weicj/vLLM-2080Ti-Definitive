# Muse-Glimmer 1.5 30B · 4 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

使用 4 张 16 GiB T10，支持图文。所有档均使用 DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。

| Profile | 并行 | 权重 | 主模型 KV | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env) | TP4 | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/dflash2-nvfp4kv-4x500K-text-image.env) | TP4 | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |
| [dflash2-fp8kv-1x180K-text-image.env](fp8/dflash2-fp8kv-1x180K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 1 × 180,000 | 216,826 | 1,321.38 / 152.25 | 1,266.10 / 154.33 |
| [dflash2-fp8kv-2x90K-text-image.env](fp8/dflash2-fp8kv-2x90K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 2 × 90,000 | 196,420 | 1,287.11 / 257.44 | 1,265.47 / 271.02 |
| [dflash2-fp8kv-pp2-1x720K-text-image.env](fp8/dflash2-fp8kv-pp2-1x720K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 1 × 720,000 | 743,600 | 1,589.38 / 111.29 | 1,819.12 / 111.27 |
| [dflash2-fp8kv-pp2-2x350K-text-image.env](fp8/dflash2-fp8kv-pp2-2x350K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 2 × 350,000 | 703,089 | 1,743.42 / 205.88 | 1,805.14 / 197.92 |

## 启动

```bash
./build.sh
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

FP8 使用 Firworks 权重、Marlin W8A16 和 Meta 官方 BF16 DFlash2 草稿。用当前分支的默认镜像启动，双路档将下方 Profile 换成 `dflash2-fp8kv-2x90K-text-image.env`。

```bash
./build.sh
./launcher.sh --profile 4xT10/muse15-30b/fp8/dflash2-fp8kv-1x180K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1 \
  --set DISABLE_PREFIX_CACHING=1
```

720K 单路和 350K 双路 FP8 档会自动选择 TP2 × PP2，默认关闭前缀缓存。按 rank 顺序选择四张 T10，同一流水线阶段的两张卡相邻。请从包含 Muse 流水线补丁的版本构建运行镜像。

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-1x720K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

NVFP4 数据来自 post1。FP8 使用带 FP8 KV 捕获修复的 post2 构建镜像实测，TP4 档每卡 KV 预算 768 MiB，TP2 × PP2 档为 1,536 MiB。TP2 × PP2 的镜像还包含 Muse 流水线补丁。测速关闭前缀缓存并使用纯文本合成续写。4K/128 和 32K/512 分别表示每路输入和输出 token 数，吞吐为合计 tok/s。启动 KV 容量来自引擎分配和并发准入检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
