# Muse-Glimmer 1.5 30B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

These profiles use 4 × 16 GiB T10, with text and image inputs, DFlash2/7, FP16 draft KV, and decode CUDA Graphs.

| Profile | Parallelism | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env) | TP4 | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/dflash2-nvfp4kv-4x500K-text-image.env) | TP4 | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |
| [dflash2-fp8kv-1x180K-text-image.env](fp8/dflash2-fp8kv-1x180K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 1 × 180,000 | 216,826 | 1,321.38 / 152.25 | 1,266.10 / 154.33 |
| [dflash2-fp8kv-2x90K-text-image.env](fp8/dflash2-fp8kv-2x90K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 2 × 90,000 | 196,420 | 1,287.11 / 257.44 | 1,265.47 / 271.02 |
| [dflash2-fp8kv-pp2-1x720K-text-image.env](fp8/dflash2-fp8kv-pp2-1x720K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 1 × 720,000 | 743,600 | 1,589.38 / 111.29 | 1,819.12 / 111.27 |
| [dflash2-fp8kv-pp2-2x350K-text-image.env](fp8/dflash2-fp8kv-pp2-2x350K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 2 × 350,000 | 703,089 | 1,743.42 / 205.88 | 1,805.14 / 197.92 |

## Launch

```bash
./build.sh
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

FP8 uses the Firworks weights, Marlin W8A16, and Meta's BF16 DFlash2 assistant. Build the default image from this branch. Select `dflash2-fp8kv-2x90K-text-image.env` for two streams.

```bash
./build.sh
./launcher.sh --profile 4xT10/muse15-30b/fp8/dflash2-fp8kv-1x180K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1 \
  --set DISABLE_PREFIX_CACHING=1
```

The 720K and dual 350K FP8 profiles select TP2 × PP2 and default to prefix caching off.
Select four T10s in rank order, with the two GPUs for each stage adjacent.
Build the runtime from a checkout that includes the Muse pipeline patch.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-1x720K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and
image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role
inflates the multimodal encoder budget and causes startup OOM.
See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

NVFP4 results are from post1. FP8 results use a post2-based image with the FP8 KV capture fix and 768 MiB of KV per GPU on TP4 or 1,536 MiB on TP2 × PP2. The TP2 × PP2 image also includes the Muse pipeline patch. Throughput tests use synthetic text continuation with prefix caching disabled. Input and output lengths are per request, and throughput is aggregate tok/s. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
