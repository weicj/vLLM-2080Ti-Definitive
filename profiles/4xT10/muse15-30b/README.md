# Muse-Glimmer 1.5 30B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

These profiles use 4 × 16 GiB T10, with text and image inputs, DFlash2/7, FP16 draft KV, and decode CUDA Graphs.

## INT8 W8A8

The Coder393-EfficientThink checkpoint uses per-channel INT8 weights and dynamic per-token INT8 activations for quantized language-model projections. Use the `INT8` directory as the target checkpoint and `INT8/DFlash-2` as the draft. [Checkpoint and bundled draft](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

| Profile | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x425K-text-image.env](int8/tp2pp2/dflash2-fp8kv-2x425K-text-image.env) | TP2 × PP2 | 2 × 425,000 | 1,026,203 | 2,144.18 / 156.45 | 2,435.28 / 161.21 |
| [dflash2-fp8kv-1x262K-text-image.env](int8/tp4/dflash2-fp8kv-1x262K-text-image.env) | TP4 | 1 × 262,144 | 410,974 | 1,216.68 / 122.92 | 1,511.01 / 124.55 |

The v0.3.7-post3 image (vLLM 0.34.0, CUDA 13.0) selected `CutlassInt8ScaledMMLinearKernel` on both layouts. The tests used Superserver T10s 10–13 for TP4 and 6–9 for TP2 × PP2, FP8 target KV, FP16 draft KV, DFlash2/7 and `FULL_DECODE_ONLY` graphs. KV budgets were 1,408 and 2,200 MiB per GPU respectively. The pipeline assigns 29 layers to the first stage and 23 to the second.

Throughput is the median of three warmed synthetic continuation runs per length with prefix caching disabled. Every measured request matched the expected token sequence. Input and output lengths are per request, and throughput is aggregate tok/s. Concurrent decode uses the full shared decode window. Context limits come from startup KV allocation and admission. [Benchmark helper](../../../tools/profile_request.py)

Both profiles passed image color and 65,701-token retrieval checks at their configured concurrency. The throughput and retrieval runs recorded zero KV preemptions.

```bash
hf download nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --revision c1d003d164cdfd63707f16b9da961f2ce5015018 \
  --include 'INT8/*' --local-dir ./models/Muse-Coder393
```

The launch command selects the TP2 × PP2 preset for two concurrent requests. Select the TP4 profile from the table for a single stream.

```bash
profile=4xT10/muse15-30b/int8/tp2pp2/dflash2-fp8kv-2x425K-text-image.env
model_dir="$PWD/models/Muse-Coder393/INT8"
./launcher.sh --profile "$profile" --model-dir "$model_dir" \
  --speculative-model "$model_dir/DFlash-2" --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --long-prefill-token-threshold 512 \
  --prefill-schedule-interval 1
```

## FP8

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant. The table lists TP2 × PP2 first, followed by TP4.

| Profile | Parallelism | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1048K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 1 × 1,048,576 | 1,182,049 | 1,514.40 / 109.63 | 1,703.42 / 110.77 |
| [dflash2-fp8kv-2x525K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x525K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | 2 × 525,000 | 1,077,993 | 1,654.80 / 204.71 | 1,708.87 / 194.79 |
| [dflash2-fp8kv-1x180K-text-image.env](fp8/tp4/dflash2-fp8kv-1x180K-text-image.env) | TP4 | FP8 (W8A16) | FP8 | 1 × 180,000 | 216,826 | 1,321.38 / 152.25 | 1,266.10 / 154.33 |

## NVFP4

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant.

### TP2 × PP2

| Profile | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1048K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image.env) | 4 × 1,048,576 | 4,412,983 | 1,703.57 / 473.59 | 1,710.20 / 480.44 |

The four-stream profile uses a 32/20 layer split. Its benchmark used a 256-token concurrent prefill cap every scheduler step, and all four image checks passed.

| Profile | Concurrency × context per request | Startup KV tokens | 128/8,096 prefill / shared decode |
| --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-8x500K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env) | 8 × 500,000 | 4,039,238 | ≈610 / 710.11 |

The eight-stream test uses 128 input and 8,096 output tokens per request and the launcher defaults of a 128-token concurrent prefill cap every four scheduler steps. All eight image checks passed. The benchmark observed eight running requests, an empty wait queue and zero KV preemptions.

### TP4

| Profile | Parallelism | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env) | TP4 | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env) | TP4 | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |

## Launch

Run `./build.sh` to build the current image, then launch from the same directory.

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

TP4 FP8 reference.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x180K-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast
```

With `dflash2-nvfp4kv-4x1048K-text-image.env`, pass `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` to reproduce the four-stream benchmark scheduler settings.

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

TP4 NVFP4 results are from post1. FP8 and TP2 × PP2 NVFP4 results use a post2-based image with the KV capture fix. The TP2 × PP2 image also includes the Muse pipeline patch. The FP8 KV budgets per GPU are 768 MiB for TP4, 2,400 MiB for TP2 × PP2 single-stream, and 2,272 MiB for TP2 × PP2 dual-stream. Throughput tests use synthetic text continuation with prefix caching disabled. All listed input and output lengths are per request, and throughput is aggregate tok/s. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
