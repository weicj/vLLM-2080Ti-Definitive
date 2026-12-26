# Qwen4 35B-A3B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

These profiles use 4 × 16 GiB T10 with text and image input, 50,176-pixel image processing on TP2 × PP2 paths, FP16 draft KV for DFlash2, and decode CUDA Graphs. TP2 × PP2 profiles use fast-mode SM75 tuned QSA/GDN/PCIe kernels without HC sequence parallelism and balanced 21/19 or 22/18 decoder partitions; TP4 profiles use DCP2. Startup KV tokens are from engine allocation and admission; throughput is aggregate prefill / decode in tok/s, with a three-run median for 4K/128 and one run for 32K/512.

## FP8

FP8 uses Qwen's FP8 checkpoint. TP2 × PP2 profiles use MTP n=3, with two incremental DFlash2 n=7 profiles; TP4 profiles use DCP2 and DFlash2 n=7 with FP8 KV.

### TP2 × PP2

All five profiles use GPU utilization 0.94, MTP n=3 for FP8 MTP profiles, and DFlash2 n=7 for incremental profiles. The single- and dual-stream MTP profiles use 4,096-token chunks. The 4 × 280K MTP profile uses 1,024-token chunks to keep the four-card peak gap under 3% and fit four concurrent streams; the two DFlash2 incremental profiles use 2,048-token chunks and require `docker/sm75/qwen4/dflash2-pp2.patch`. Tests use v0.3.7-post3 and runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0`.

| Profile | Decoding | Concurrency × context per request | Startup KV tokens | Startup / peak gap | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | MTP n=3 | 1 × 1,048,576 | 1,159,947 | 2.19% / 2.81% | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [mtp3-fp8kv-2x560K-text-image.env](fp8/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | MTP n=3 | 2 × 560,000 | 1,120,000 | 2.22% / 2.23% | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | MTP n=3 | 4 × 280,000 | 1,206,301 | 1.77% / 1.93% | 4961.51 / 379.67 | 4782.26 / 367.61 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | DFlash2 n=7, incremental | 1 × 1,048,576 | 1,296,922 | 1.47% / 0.60% | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [dflash2-fp8kv-2x560K-text-image.env](fp8/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | DFlash2 n=7, incremental | 2 × 560,000 | 1,211,347 | 1.32% / 0.67% | 5856.02 / 517.70 | 4927.13 / 508.04 |

All five profiles passed startup smoke, image QA, warmup, and synthetic continuation. Startup FP8 KV pools cover 1.12M–1.30M tokens; the 4 × 280K DFlash2 attempt failed KV admission (1,006,250 < 1,120,000) and is not shipped. Startup/peak gaps are the spread across all four cards and stay within 3%; long multi-chunk prompts can overlap PP0 and PP1 work across queued chunks, while a single 4K chunk has no cross-stage overlap.

### TP4

TP4 profiles use DCP2, DFlash2 n=7, static FP8 KV, GPU utilization 0.96, 4,096-token chunks, FP16 draft KV, RAM Engram, and FULL decode CUDA Graphs. Tests use v0.3.5-post4. Dual and triple-stream profiles allow each request to use the full prefill batch budget.

| Profile | Decoding | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x850K-text-image.env](fp8/tp4/dflash2-fp8kv-1x850K-text-image.env) | DFlash2 n=7 | 1 × 850,000 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [dflash2-fp8kv-2x360K-text-image.env](fp8/tp4/dflash2-fp8kv-2x360K-text-image.env) | DFlash2 n=7 | 2 × 360,000 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8/tp4/dflash2-fp8kv-3x200K-text-image.env) | DFlash2 n=7 | 3 × 200,000 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

All three profiles passed image QA and synthetic continuation at their listed concurrency. The 850K profile also measured 5,787.38 / 338.05 tok/s at 102,400 input and 512 output tokens after warmup, and completed a full-window 849,872 input / 128 output run on v0.3.5.

## NVFP4

NVFP4 uses RadixArk's NVFP4 weights. TP2 × PP2 profiles pair NVFP4 KV with MTP n=3, using the sibling FP8 checkpoint's MTP weights as the draft; TP4 profiles pair FP8 KV with DCP2 and DFlash2 n=7.

### TP2 × PP2

The three profiles use a 22/18 decoder partition, GPU utilization 0.94 for 3 × 1M and 4 × 800K, and 0.95 for 8 × 400K; all use 4,096-token chunks and tuned SM75 kernels. Tests use v0.3.7-post3 and runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0`.

| Profile | Decoding | Concurrency × context per request | Startup KV tokens | Startup / peak gap | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | MTP n=3, FP8 draft | 3 × 1,048,576 | 3,489,048 | 0.53% / 1.03% | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | MTP n=3, FP8 draft | 4 × 800,000 | 3,436,132 | 0.49% / 0.04% | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | MTP n=3, FP8 draft | 8 × 400,000 | 3,211,483 | 0.59% / 0.77% | 6212.18 / 612.58 | 6534.90 / 217.03 |

All three profiles passed startup smoke, image QA, warmup, and synthetic continuation. The startup NVFP4 KV pool holds 3.21M–3.49M tokens, fitting 3 × 1M, 4 × 800K, and 8 × 400K; a 1 × 1M profile is not shipped because the pool already covers more than three concurrent 1M requests, while 4 × 1M does not fit. The 8 × 400K profile uses 0.95 because eight-stream and CUDA-graph overhead at 0.94 left the KV pool below 8 × 400K. Four-card startup/peak gaps stay within 3%. NVFP4 weights + NVFP4 KV DFlash2 candidates were not promoted: 3 × 1M failed KV admission (2,868,163 < 3,145,728), and 2 × 1M showed 5.35% startup and 5.75% peak gaps because DFlash2 draft KV and the target embedding copy reside on PP1.

### TP4

TP4 profiles use DCP2, DFlash2 n=7, FP8 KV, FP16 draft KV, GPU utilization 0.95 for 1 × 1M and 2 × 524K, and 0.96 for 4 × 262K with static KV. Tests use v0.3.5-post4. The dual-stream profile allows each request to use the full prefill batch budget; the four-stream profile uses a 1,024-token concurrent prefill cap per request.

| Profile | Decoding | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/tp4/dflash2-fp8kv-1x1M-text-image.env) | DFlash2 n=7 | 1 × 1,048,576 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/tp4/dflash2-fp8kv-2x524K-text-image.env) | DFlash2 n=7 | 2 × 524,288 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/tp4/dflash2-fp8kv-4x262K-text-image.env) | DFlash2 n=7 | 4 × 262,144 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

All three profiles passed image QA and synthetic continuation at their listed concurrency.

## Launch

Run `./build.sh` first, then launch from the repository root. Relative `SPECULATIVE_MODEL` names resolve as sibling directories next to the target model directory. TP2 × PP2 DFlash2 incremental profiles require the `dflash2-pp2.patch` runtime image.

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/fp8/tp2pp2/mtp3-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/nvfp4/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/fp8/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 DFlash2 reference:

```bash
./launcher.sh --profile 4xT10/qwen4-35b-a3b/nvfp4/tp4/dflash2-fp8kv-4x262K-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```

[DCP1](../../experimental/qwen4-35b-a3b-dcp1/README.md) · [Looped Qwen4](../../experimental/qwen4-35b-a3b-loop/README.md) · [DSpine2](../../experimental/qwen4-35b-a3b-dspine2/README.md)
