# Muse-Glimmer 1.5 30B · 2 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

这些档使用 2 张 16 GiB T10、TP2、DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。v0.3.8 的 NVFP4 与 FP8 KV 档改用自动 KV 分配（移除 `KV_CACHE_MIB`）并采用纯文本输入；INT4 档保留图文输入和固定 KV 预算。2 × T10 上图文模式自动 profiling 每卡加载 12.09 GiB，只留下 0.73 GiB KV，无法容纳大上下文配置；纯文本档跳过未激活的视觉塔，每卡加载 8.75 GiB，可用 KV 提升到 4.66–4.87 GiB。需要图文服务时请使用 [4 × T10 档](../../4xT10/muse15-30b/README.zh-CN.md)。

INT4 语言投影使用 Humming W4A8，激活按 token 动态量化为 INT8。NVFP4 权重使用 Humming W4A16 和 W4A4。INT4 档的全局层保留 group32 KV；符合条件的 prefill 批次通过 FP16 临时页交给 FlashInfer，固定的 2,048/1,792 MiB 预算保证这条路径可用。长上下文和解码继续使用 Triton。滑窗层使用 FP16 KV。

| Profile | 权重 | 主模型 KV | 输入 | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路 128/8096 prefill / 共同 decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-only.env](nvfp4/dflash2-fp8kv-1x1M-text-only.env) | NVFP4 | FP8 | text-only | 1 × 1,048,576 | 1,501,186 | 1,141.27 / 189.69 | 1,128.43 / 196.60 | — |
| [dflash2-nvfp4kv-2x1M-text-only.env](nvfp4/dflash2-nvfp4kv-2x1M-text-only.env) | NVFP4 | NVFP4 | text-only | 2 × 1,048,576 | 2,411,480 | 1,130.17 / 189.91 | 1,110.86 / 194.65 | 414.92 / 369.97 |
| [dflash2-nvfp4kv-4x512K-text-only.env](nvfp4/dflash2-nvfp4kv-4x512K-text-only.env) | NVFP4 | NVFP4 | text-only | 4 × 512,000 | 2,281,597 | 1,134.12 / 189.54 | 1,098.23 / 194.92 | 729.58 / 586.91 |
| [dflash2-nvfp4kv-8x256K-text-only.env](nvfp4/dflash2-nvfp4kv-8x256K-text-only.env) | NVFP4 | NVFP4 | text-only | 8 × 256,000 | 2,162,067 | 1,063.12 / 194.82 | 1,082.62 / 195.97 | 834.83 / 800.38 |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 1 × 900,000 | 965,414 | 1,256.97 / 174.38 | 1,250.90 / 176.19 | — |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 2 × 360,000 | 769,909 | 1,183.24 / 171.66 | 1,261.23 / 177.12 | 537.62 / 336.10 |

## 启动

下面演示 NVFP4 纯文本档的启动方式。INT4 权重使用 `./build.sh`，启动时选择 INT4 profile 和配套草稿。

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1M-text-only.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

表中 v0.3.8 数据使用 `vllm-2080ti:0.3.8-vllm0.34.0` 镜像，在 Superserver 的 Tesla T10 上以 Launcher fast 模式、关闭前缀缓存、合成续写运行：三次顺序 4K/128（取中位数）、一次 32K/512，以及按 profile 并发数执行一次满并发 128/8096。4K/128 与 32K/512 列为单路结果；最后一列为合计 prefill / 共同 decode。所有档均为 512-token prefill 分块、每步调度一次。8 × 256K 档使用 `GPU_UTIL=0.92` 为 CUDA Graph 留出余量，其余档使用 `0.94`。INT4 档保留 2,048/1,792 MiB KV 预算和图文输入；早期 W4A8 对照见[测速参考](../../../docs/muse-glimmer-benchmarks.zh-CN.md#2xt10--int4)。启动 KV 容量来自引擎分配和并发准入检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
