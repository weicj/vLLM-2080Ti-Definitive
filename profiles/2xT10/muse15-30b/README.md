# Muse-Glimmer 1.5 30B · 2 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

All profiles use TP2 on 2 × 16 GiB T10, with text and image inputs, DFlash2/7, FP16 draft KV, and decode CUDA Graphs.

INT4 language projections use Humming W4A8 with dynamic per-token INT8 activations. NVFP4 weights use Humming W4A16 and W4A4. INT4 profiles store group32 KV in the global layers. Eligible prefill batches stage their KV pages in FP16 for FlashInfer. Long-context prefill and decode use Triton for those layers. Sliding-window layers use FP16 KV.

| Profile | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x320K-text-image.env](nvfp4/dflash2-fp8kv-1x320K-text-image.env) | NVFP4 | FP8 | 1 × 320,000 | 383,988 | 1,218.92 / 187.99 | 1,145.31 / 191.48 |
| [dflash2-nvfp4kv-1x600K-text-image.env](nvfp4/dflash2-nvfp4kv-1x600K-text-image.env) | NVFP4 | NVFP4 | 1 × 600,000 | 665,786 | 1,201.01 / 177.64 | 1,113.07 / 187.22 |
| [dflash2-nvfp4kv-2x260K-text-image.env](nvfp4/dflash2-nvfp4kv-2x260K-text-image.env) | NVFP4 | NVFP4 | 2 × 260,000 | 605,215 | 1,184.72 / 359.43 | 1,072.79 / 339.52 |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | 1 × 900,000 | 965,414 | 1,349.21 / 158.27 | 1,267.15 / 98.15 |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | 2 × 360,000 | 769,909 | 1,163.36 / 266.66 | 1,101.44 / 147.67 |

## Launch

The example launches NVFP4 weights. For INT4, run `./build.sh` and select an INT4 profile with the matching checkpoint and assistant.

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast
```

The INT4 profiles set `MUSE_INT4_FLASHINFER_STAGING_MIB=32`. At TP2 this covers up to 65,536 staged tokens across the batch, rounded up to whole pages per request. Prefill uses Triton when the staged pages exceed the budget. The limit covers the FP16 K/V staging tensors. FlashInfer's separate workspace and the persistent KV cache have their own allocations.

To experiment on GPUs with more free VRAM, add `--set MUSE_INT4_FLASHINFER_STAGING_MIB=64` and verify the effective value with `--print-config`. Native builds with this patch can set `VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB` before startup. The default is 32 MiB.

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and
image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role
inflates the multimodal encoder budget and causes startup OOM.
See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

The NVFP4 rows use v0.3.7-post1 measurements. The INT4 rows use v0.3.7-post2 with W4A8 and fused RMSNorm. The dual-stream benchmark uses a 512-token prefill chunk and a one-step interval. Both use synthetic text continuation at the listed concurrency with prefix caching disabled. Input/output lengths are per request, and throughput is aggregate tok/s. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
