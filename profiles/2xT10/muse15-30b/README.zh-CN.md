# Muse-Glimmer 1.5 30B · 2 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

这些档使用 2 张 16 GiB T10、TP2、DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。v0.3.8 的所有 NVFP4 与 FP8 KV 档都是多模态（`MESSAGE_TYPE=text+image`）并使用自动 KV 大小（移除 `KV_CACHE_MIB`）；INT4 档保留图文输入和固定 KV 预算。Muse 视觉 MLP 在两个 TP rank 间做张量并行分片，使每卡模型加载从 12.09 GiB 降到 10.68 GiB，自动 KV 容量提升到 3.2 GiB 以上。模型原生上下文为 1,048,576 token（`max_position_embeddings`），因此单路最高 1 × 1M，多路档位使用 2 × 750K、4 × 375K 和 8 × 170K；FP8 KV 使用 1 × 900K。图像通过 `MM_PROCESSOR_KWARGS` 限制为最多 512 token。

INT4 语言投影使用 Humming W4A8，激活按 token 动态量化为 INT8。NVFP4 权重使用 Humming W4A16 和 W4A4。INT4 档的全局层保留 group32 KV；符合条件的 prefill 批次通过 FP16 临时页交给 FlashInfer，固定的 2,048/1,792 MiB 预算保证这条路径可用。长上下文和解码继续使用 Triton。滑窗层使用 FP16 KV。

| Profile | 权重 | 主模型 KV | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发解码 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | NVFP4 | text+image | 1 × 1,048,576 | 1,659,521 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | NVFP4 | text+image | 2 × 750,000 | 1,694,699 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | NVFP4 | text+image | 4 × 375,000 | 1,620,501 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | NVFP4 | text+image | 8 × 170,000 | 1,429,527 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4/dflash2-fp8kv-1x900K-text-image.env) | NVFP4 | FP8 | text+image | 1 × 900,000 | 1,016,025 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 1 × 900,000 | 965,414 | 1,254.09 / 174.56 | 1,262.93 / 174.41 | — |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 2 × 360,000 | 769,909 | 1,203.94 / 172.33 | 1,250.02 / 169.76 | 317.46 |

## 启动

下面演示多模态 NVFP4 1 × 1M 档的启动方式。INT4 权重使用 `./build.sh`，启动时选择 INT4 profile 和配套草稿。

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

表中 v0.3.8 数据使用 `vllm-2080ti:0.3.8-vllm0.34.0` 镜像，在 Superserver 的 Tesla T10 上以 Launcher fast 模式、关闭前缀缓存、合成续写运行：三次顺序 4K/128（取中位数）、一次 32K/512，以及按 profile 并发数执行一次满并发 128/8096。4K/128 与 32K/512 列为单路结果；最后一列为 N 路并发解码。所有档使用 `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`；单路 profile 设置 `MAX_BATCHED_TOKENS=1024`，多路 profile 为 512。NVFP4 与 FP8 KV 档设置 `SKIP_MM_PROFILING=1`，跳过多模态 profiling 峰值但推理时仍启用视觉塔。8 × 170K 档使用 `GPU_UTIL=0.93` 为 8 路 CUDA Graph 留出余量，其余自动 KV 档使用 `0.94`。INT4 档保留 2,048/1,792 MiB KV 预算和图文输入；早期 W4A8 对照见[测速参考](../../../docs/muse-glimmer-benchmarks.zh-CN.md#2xt10--int4)。启动 KV 容量来自引擎分配和并发准入检查。图文 NVFP4 与 INT4 档均通过图像卡片 OCR/颜色/形状冒烟检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
