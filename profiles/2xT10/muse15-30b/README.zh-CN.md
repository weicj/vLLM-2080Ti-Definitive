# Muse-Glimmer 1.5 30B · 2 × T10

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

使用 2 张 16 GiB T10、TP2，支持图文。所有档均使用 DFlash2/7、FP16 草稿 KV 和解码 CUDA Graph。

INT4 语言投影使用 Humming W4A8，激活按 token 动态量化为 INT8。NVFP4 权重使用 Humming W4A16 和 W4A4。INT4 档的全局层保留 INT4 group32 KV，符合条件的 prefill 通过 FP16 临时页交给 FlashInfer，长上下文和解码使用 Triton。滑窗层使用 FP16 KV。

| Profile | 权重 | 主模型 KV | 并发 × 每路上下文 | 启动 KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x320K-text-image.env](nvfp4/dflash2-fp8kv-1x320K-text-image.env) | NVFP4 | FP8 | 1 × 320,000 | 383,988 | 1,218.92 / 187.99 | 1,145.31 / 191.48 |
| [dflash2-nvfp4kv-1x600K-text-image.env](nvfp4/dflash2-nvfp4kv-1x600K-text-image.env) | NVFP4 | NVFP4 | 1 × 600,000 | 665,786 | 1,201.01 / 177.64 | 1,113.07 / 187.22 |
| [dflash2-nvfp4kv-2x260K-text-image.env](nvfp4/dflash2-nvfp4kv-2x260K-text-image.env) | NVFP4 | NVFP4 | 2 × 260,000 | 605,215 | 1,184.72 / 359.43 | 1,072.79 / 339.52 |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | 1 × 900,000 | 965,414 | 1,349.21 / 158.27 | 1,267.15 / 98.15 |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | 2 × 360,000 | 769,909 | 1,163.36 / 266.66 | 1,101.44 / 147.67 |

## 启动

下面演示 NVFP4 权重的启动方式。INT4 权重使用 `./build.sh`，启动时选择 INT4 profile 和配套草稿。

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast
```

INT4 配置设置了 `MUSE_INT4_FLASHINFER_STAGING_MIB=32`。在 TP2 下，单卡预算最多覆盖整批 65,536 个暂存 token，按每路请求向上取整到完整页。超出预算的 prefill 会走 Triton。该预算覆盖 FP16 K/V 暂存张量，FlashInfer 工作区和持久 KV 缓存各自分配。

显存余量更大的机器可以通过 `--set MUSE_INT4_FLASHINFER_STAGING_MIB=64` 试验，用 `--print-config` 确认实际值。应用了补丁的原生 vLLM 可在启动前设置 `VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB`。默认值为 32 MiB。

在 vLLM 0.34.0 上，Muse-Glimmer 图文路线不能使用磁盘 KV 缓存（`KV_DISK_CACHE_DIR`）：`OffloadingConnector` 的 `kv_both` 角色会放大编码器预算并导致启动 OOM。参见 [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)。

NVFP4 数据来自 v0.3.7-post1，INT4 数据来自 v0.3.7-post2，使用 W4A8 和融合 RMSNorm。双路测速沿用 512-token prefill 分块和 1 步间隔。两者均以表中并发发送纯文本合成续写，关闭前缀缓存。4K/128 和 32K/512 分别表示每路输入和输出 token 数，吞吐为合计 tok/s。启动 KV 容量来自引擎分配和并发准入检查。

[测试方法与历史数据](../../../docs/muse-glimmer-benchmarks.zh-CN.md)
