# Muse-Glimmer 1.5 30B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/muse15-30b/
├── int4_w4a8/
│   ├── 2x16G/
│   │   └── tp2/
│   └── 2x22G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x16G/
│   │   └── tp2/
│   ├── 2x22G/
│   │   └── tp2/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── int8_w8a8/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── fp8_w8a16/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
└── quality/
    └── int4_w4a8/
        └── 2x16G/
            └── tp2/
```

## int4_w4a8

Weights [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,510,918 | 2,549.43 / 176.20 | 2,293.08 / 185.94 | — |
| [dflash2-int4kv-2x500K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 500,000 | 1,227,355 | 2,555.54 / 177.68 | 2,297.40 / 183.43 | 342.84 |
| [dflash2-int4kv-4x220K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 220,000 | 899,243 | 2,551.11 / 179.47 | 2,287.99 / 179.48 | 458.64 |
| [dflash2-fp8kv-2x400K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 877,872 | 2,583.92 / 201.32 | 2,293.37 / 205.06 | 376.68 |

### 2x22G

2x2080Ti 22 GiB profiles; benchmark results of the 3 × 1M profile are not shown yet.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,462,470 | — | — | — |
| [dflash2-fp8kv-1x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,317,194 | 3,758.28 / 273.23 | 3,241.66 / 275.51 | — |

The 1 × 1M FP8-KV profile was measured on the v0.3.10 image at 260 W per card with an NVLink bridge, in `fast` with prefix caching on: medians of four server starts. A single request with 1,047,239 prompt tokens and 64 output tokens completed, and so did one with 16 images of 1,792 × 1,792 pixels. Keep `GPU_UTIL=0.90`: at 0.94 the server ran out of memory at the first image of that size.

## nvfp4_w4a16

Weights [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,652,574 | 1,395.64 / 197.56 | 1,262.47 / 199.79 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,203 | 1,329.57 / 197.99 | 1,185.71 / 199.10 | 373.59 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,619,061 | 1,328.19 / 199.40 | 1,176.79 / 199.92 | 592.04 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,331.11 / 198.51 | 1,185.07 / 194.73 | 796.79 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,011,828 | 1,394.86 / 196.48 | 1,305.04 / 197.85 | — |

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,514,138 | 1,605.94 / 258.80 | 1,490.32 / 266.74 | — |

The 1 × 1M FP8-KV profile was measured on the v0.3.10 image at 260 W per card with an NVLink bridge, in `fast` with prefix caching on: medians of four server starts. A single request with 1,047,239 prompt tokens and 64 output tokens completed, and so did one with 16 images of 1,792 × 1,792 pixels. These numbers are from the checkpoint [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored), an edited version of the official weights with the same configuration. The official checkpoint was not benchmarked.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | Scheduler (tokens / step) | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,637.03 / 169.32 | 1,720.39 / 171.66 | 516.45 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,660.63 / 168.94 | 1,782.15 / 170.14 | 713.11 |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 3,956,724 | — | 1,456.85 / 222.46 | 1,384.27 / 230.96 | 410.68 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,749,863 | — | 1,458.06 / 220.99 | 1,385.54 / 231.40 | 679.39 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,405,400 | — | 1,453.56 / 221.30 | 1,387.10 / 230.53 | 915.30 |

## int8_w8a8

Checkpoint and bundled draft [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

### 4x16G

tested on 4xT10.

| Profile | Linear kernel | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x500K-text-image.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env) | Humming (default) | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,226,273 | 2,058.37 / 111.20 | 2,252.49 / 112.36 | 204.84 |
| [dflash2-fp8kv-2x500K-text-image-wint8.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,215,104 | 2,137.79 / 112.65 | 2,341.34 / 113.77 | 206.67 |
| [dflash2-fp8kv-1x262K-text-image.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | Humming (default) | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,568.79 / 167.49 | 1,501.91 / 172.61 | — |
| [dflash2-fp8kv-1x262K-text-image-wint8.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 944,335 | 1,667.77 / 162.44 | 1,593.46 / 166.48 | — |

The `-wint8` variants select the self-developed SM75 W8A8 per-warp kernel
(`VLLM_SM75_WINT8_LINEAR=force`); the default profiles keep Humming. Both are
W8A8 routes. In the same-session 2026-12-31 retest, `-wint8` raises TP2 × PP2
prefill/decode by about 4%/1% and TP4 prefill by about 6%, while TP4 decode is
about 3–4% lower.

## fp8_w8a16

Weights [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 assistant [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,511.92 / 111.44 | 1,697.00 / 111.95 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,206,997 | 1,513.43 / 112.80 | 1,708.29 / 113.64 | 205.51 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,317.64 / 166.85 | 1,266.52 / 171.00 | — |

## quality

### 2x16G

| Profile | Target KV | Draft KV | Speculative | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 | 877,872 | 2,579.40 / 200.68 | 2,291.98 / 206.43 | 381.27 |

## Notes

- T10 16G profiles were tested on 2026-12-31 with `vllm-2080ti:0.3.9-vllm0.34.0`, Launcher fast mode, Prefix Cache disabled and `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. Each helper invocation follows an untimed 4K/16 `--pre-warmup` request; 4K/128 is a three-run median, 32K/512 is one run, and the last column is N-way 128/8096 aggregate decode. Startup KV tokens are engine allocations. The INT8 Humming and `-wint8` rows were measured together on the same GPU groups.
- The FP8 TP2 × PP2 2 × 560K route uses `GPU_UTIL=0.91`; the INT4 4 × 220K route uses `GPU_UTIL=0.875` and `MAX_BATCHED_TOKENS=1024`.
- The 2 × 2080Ti 22G 3 × 1M profile uses `GPU_UTIL=0.88`; benchmark results for this profile are not shown yet.
- All profiles accept text+image and use automatic KV sizing. Default INT8 profiles use Humming, while the `-wint8` variants select the self-developed SM75 W8A8 per-warp kernel; INT4 uses Humming W4A8 with staged FlashInfer FA2 prefill. The `quality/` route is fidelity-first; regular routes remain the maximum-context/throughput choices.

## Launch

Use `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`; see [Non-interactive launch](../../docs/non-interactive-launch.md).
