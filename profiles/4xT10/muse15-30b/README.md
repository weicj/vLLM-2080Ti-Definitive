# Muse-Glimmer 1.5 30B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

These profiles use 4 × 16 GiB T10, with text and image inputs, DFlash2/7, FP16 draft KV, and decode CUDA Graphs.

## FP8

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant. The table lists TP2 × PP2 first, followed by TP4.

| Profile | Parallelism | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1048K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 1 × 1,048,576 | 1,182,049 | 1,514.40 / 109.63 | 1,703.42 / 110.77 |
| [dflash2-fp8kv-2x525K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x525K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 2 × 525,000 | 1,077,993 | 1,654.80 / 204.71 | 1,708.87 / 194.79 |
| [dflash2-fp8kv-1x180K-text-image.env](fp8/tp4/dflash2-fp8kv-1x180K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 1 × 180,000 | 216,826 | 1,321.38 / 152.25 | 1,266.10 / 154.33 |

## NVFP4

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant. The table lists TP2 × PP2 first, followed by TP4.

| Profile | Parallelism | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x900K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-4x900K-text-image.env) | TP2 × PP2 | NVFP4 | NVFP4 | 4 × 900,000 | 3,785,306 | 1,636.10 / 463.74 | 1,859.51 / 476.58 |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env) | TP4 | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env) | TP4 | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |

## Launch

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 FP8 reference.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x180K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-4x900K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 NVFP4 references.

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and
image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role
inflates the multimodal encoder budget and causes startup OOM.
See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

TP4 NVFP4 results are from post1. FP8 and TP2 × PP2 NVFP4 results use a post2-based image with the KV capture fix. The TP2 × PP2 image also includes the Muse pipeline patch. The FP8 KV budgets per GPU are 768 MiB for TP4, 2,400 MiB for TP2 × PP2 single-stream, and 2,272 MiB for TP2 × PP2 dual-stream. Throughput tests use synthetic text continuation with prefix caching disabled. Input and output lengths are per request, and throughput is aggregate tok/s. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
