# Muse-Glimmer 1.5 30B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [BF16 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

These profiles use 4 × 16 GiB T10, DFlash2/7, FP16 draft KV, and decode CUDA Graphs. v0.3.8 removes fixed `KV_CACHE_MIB` budgets from the NVFP4 and FP8 weight profiles and uses automatic KV sizing; all v0.3.8 NVFP4 and FP8 routes are multimodal (`MESSAGE_TYPE=text+image`). The Muse vision MLP is tensor-parallel sharded across the TP ranks, so the FP8 TP4 1 × 1M profile loads 10.58 GiB per GPU instead of 12.68 GiB and admits 1M tokens with the vision tower active (`SKIP_MM_PROFILING=1`, `GPU_UTIL=0.92`). INT8 Coder393 profiles were not changed in v0.3.8 and retain their v0.3.7-post3 KV budgets and measurements.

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

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant. The v0.3.8 profiles remove the fixed FP8 KV budgets and accept text and images on both the TP2 × PP2 and TP4 routes.

| Profile | Parallelism | Weights | Target KV | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | 1 × 1,048,576 | 1,351,229 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | 2 × 560,000 | 1,283,030 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp4/dflash2-fp8kv-1x1M-text-image.env) | TP4 | FP8 (W8A16) | FP8 | text+image | 1 × 1,048,576 | 1,067,528 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |

The FP8 v0.3.8 runs used Superserver T10s 6–9 for TP2 × PP2 and 10–13 for TP4, Launcher fast mode, DFlash2/7 with FP16 draft KV, `FULL_DECODE_ONLY` decode CUDA Graphs, prefix caching disabled, text-and-image inputs, and a 512-token prefill cap every scheduler step. The 4K/128 and 32K/512 columns are single-stream; the 2 × 560K row reports N-way concurrent decode for its two-stream 128/8096 lane. TP2 × PP2 profiles use `GPU_UTIL=0.92` for pipeline KV and CUDA-graph headroom; the TP4 1 × 1M profile uses `GPU_UTIL=0.92`, `SKIP_MM_PROFILING=1` and a 512-image-token cap (`MM_PROCESSOR_KWARGS`), loading 10.58 GiB per GPU and admitting 1,067,528 KV tokens (1.02×). Startup capacities come from the engine allocation and admission check. Historical fixed-budget measurements remain in the [benchmark reference](../../../docs/muse-glimmer-benchmarks.md).

## NVFP4

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant. The v0.3.8 profiles remove `KV_CACHE_MIB` and use text-and-image inputs with a 512-image-token cap.

### TP2 × PP2

| Profile | Input | Concurrency × context per request | Startup KV tokens | Scheduler (tokens / step) | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |

The 4 × 1M profile uses a 32/20 layer split with a 256-token concurrent prefill cap every scheduler step. The 8 × 512K profile uses a 31/21 split and the launcher defaults of a 128-token cap every four steps. Both use text-and-image inputs; the 4 × 1M profile uses `GPU_UTIL=0.92` and the 8 × 512K profile uses `0.90` for pipeline KV and CUDA-graph headroom. The vision MLP is tensor-parallel sharded across the two TP ranks, lowering PP0 model loading and raising FP8 TP2 × PP2 startup capacity; on the NVFP4 TP2 × PP2 routes the second pipeline stage still sets the shared KV token limit. The [benchmark reference](../../../docs/muse-glimmer-benchmarks.md) records the earlier fixed-budget runs.

### TP4

| Profile | Parallelism | Weights | Target KV | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 2 × 1,048,576 | 4,099,284 | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 4 × 512,000 | 3,885,972 | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | TP4 | NVFP4 | NVFP4 | text+image | 8 × 256,000 | 3,530,452 | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |

All TP4 NVFP4 v0.3.8 runs use T10s 10–13, DFlash2/7 with FP16 draft KV, `FULL_DECODE_ONLY` decode CUDA Graphs, prefix caching disabled, text-and-image inputs with a 512-image-token cap, and a 512-token prefill cap every scheduler step. The vision MLP is tensor-parallel sharded across the four TP ranks. All three profiles use `GPU_UTIL=0.90` for DFlash2 graph-capture headroom. Startup capacities come from the engine allocation and admission check.

## Launch

Run `./build.sh` to build the current image, then launch from the same directory.

FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

TP4 FP8 reference (multimodal, 1 × 1M).

```bash
./launcher.sh --profile 4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant.

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

With `dflash2-nvfp4kv-4x1M-text-image.env`, pass `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` to reproduce the four-stream benchmark scheduler settings.

TP4 NVFP4 launch example.

```bash
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role inflates the multimodal encoder budget and causes startup OOM. See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

The v0.3.8 FP8 and NVFP4 tables use `vllm-2080ti:0.3.8-vllm0.34.0` on Superserver T10s with Launcher fast mode, prefix caching disabled, synthetic continuation, and the launcher-standard lanes: three sequential 4K/128 runs (median), one 32K/512 run, and one full-concurrency 128/8096 run at the profile concurrency. The 4K/128 and 32K/512 columns are single-stream; the last column is N-way concurrent decode. The 4 × 1M TP2 × PP2 row uses `256 / 1`; the 8 × 512K TP2 × PP2 row uses `128 / 4`; the other FP8/NVFP4 rows use `512 / 1`. All rows are text-and-image. Only the FP8 TP4 1 × 1M profile sets `SKIP_MM_PROFILING=1`; TP2 × PP2 and TP4 NVFP4 profiles use the default multimodal startup profiling. INT8 Coder393 profiles remain unchanged from v0.3.7-post3. The image-card OCR/color/shape smoke check passes on the multimodal FP8 TP4 route.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
