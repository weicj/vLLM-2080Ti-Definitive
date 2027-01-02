# Muse-Glimmer 1.5 30B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

Muse profiles are organized first by quality tier and then by quantization: `muse15-30b/{quality,normal,fast,aggressive}/<quantization>/<hardware>/<topology>/<route>.env`. `quality/` holds the all-off baseline profiles for every Muse quantization (INT4 W4A8, NVFP4 W4A16, INT8 W8A8, and FP8 W8A16). `normal/`, `fast/`, and `aggressive/` currently ship only the validated INT4 W4A8 profiles; for other quantizations, use the baseline under `quality/` and opt in via `--set`/exported env or a local profile if desired.

```text
profiles/muse15-30b/
├── quality/
│   ├── int4_w4a8/
│   │   ├── 2x16G/tp2/
│   │   └── 2x22G/tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/tp2/
│   │   ├── 2x22G/tp2/
│   │   └── 4x16G/
│   │       ├── tp2pp2/
│   │       └── tp4/
│   ├── int8_w8a8/
│   │   └── 4x16G/
│   │       ├── tp2pp2/
│   │       └── tp4/
│   └── fp8_w8a16/
│       └── 4x16G/
│           ├── tp2pp2/
│           └── tp4/
├── normal/
│   └── int4_w4a8/
│       ├── 2x16G/tp2/
│       └── 2x22G/tp2/
├── fast/
│   └── int4_w4a8/
│       └── 2x16G/tp2/
└── aggressive/
    └── int4_w4a8/
        └── 2x16G/tp2/
```

## Muse tiers

The table below summarizes the validated INT4 W4A8 tiers. The same tier names are the top-level directories for every Muse profile; `quality/` also contains the baseline profiles for NVFP4, INT8, and FP8.

| Tier | Tuning switches | Context profiles | Output vs baseline | Decode gain | Extra GPU memory |
| --- | --- | --- | --- | --- | --- |
| `quality/` | all off | 2 × 400K and 2x22G 1 × 1M FP8 KV | baseline reference | — | — |
| `normal/` | plan-ahead only (`VLLM_DFLASH_PREP_SEQ_LENS=1`) | existing 2 × 400K, 2 × 500K, 1 × 1M, 4 × 220K and 2x22G 3 × 1M profiles | bit-identical | about +11–14% | lazy ~2 MiB GPU + 2 MiB pinned host per active wrapper |
| `fast/` | merge gate + plan-ahead (`VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1`, `VLLM_DFLASH_PREP_SEQ_LENS=1`) | 2 × 350K FP8 KV | bit-identical | about +17–20% | +0.50 GiB/GPU consumed; 723,434 tokens at 2 × 350K (−16.7% vs 868,308 at the same 2 × 350K context; −17.6% vs 877,872 at 2 × 400K) |
| `aggressive/` | all three, adding `VLLM_TRITON_NONCAUSAL_SPLITK=1` | existing 2 × 350K and 3 × 220K FP8 KV profiles | may diverge on open-ended greedy tasks | about +22–30% | same +0.50 GiB/GPU as `fast/` |

`normal/` is the default tier: it enables only DFlash plan-ahead, preserves
every existing INT4 context budget and keeps outputs byte-identical. `fast/`
adds the W4A8 output-gate merge and pairs it with a smaller 2 × 350K context
budget; `aggressive/` keeps the previous fastdecode profiles with split-K
enabled for maximum decode speed. All three switches require the SM75 runtime
patches behind #425/#426/#427; without them the profile runs the original
path and the switches are ignored.

## quality

`quality/` is the all-off baseline tier for every Muse quantization: INT4 W4A8, NVFP4 W4A16, INT8 W8A8, and FP8 W8A16. Keep all three tuning switches off here. Other quantizations ship only this baseline tier; users can opt in to `normal/`, `fast/`, or `aggressive/` switches themselves via `--set`/environment variables or a local profile.

### int4_w4a8


Weights [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

#### 2x16G

| Profile | Target KV | Draft KV | Speculative | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 | 877,872 | 2,579.40 / 203.04 | 2,291.98 / 206.43 | 381.27 |

#### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,317,194 | 3,758.28 / 273.23 | 3,241.66 / 275.51 | — |

The 1 × 1M FP8-KV profile was measured on the v0.3.10 image at 260 W per card with an NVLink bridge, in launcher mode `fast` with prefix caching on: medians of four server starts. A single request with 1,047,239 prompt tokens and 64 output tokens completed, and so did one with 16 images of 1,792 × 1,792 pixels. Keep `GPU_UTIL=0.90`: at 0.94 the server ran out of memory at the first image of that size.

### nvfp4_w4a16

Weights [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

#### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,652,574 | 1,395.64 / 197.56 | 1,262.47 / 199.79 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,203 | 1,329.57 / 197.99 | 1,185.71 / 199.10 | 373.59 |
| [dflash2-nvfp4kv-4x375K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,619,061 | 1,328.19 / 199.40 | 1,176.79 / 199.92 | 592.04 |
| [dflash2-nvfp4kv-8x170K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,331.11 / 198.51 | 1,185.07 / 194.73 | 796.79 |
| [dflash2-fp8kv-1x900K-text-image.env](quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,011,828 | 1,394.86 / 196.48 | 1,305.04 / 197.85 | — |

#### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 1,048,576 | 2,514,138 | 1,605.94 / 258.80 | 1,490.32 / 266.74 | — |

The 1 × 1M FP8-KV profile was measured on the v0.3.10 image at 260 W per card with an NVLink bridge, in launcher mode `fast` with prefix caching on: medians of four server starts. A single request with 1,047,239 prompt tokens and 64 output tokens completed, and so did one with 16 images of 1,792 × 1,792 pixels, all with the profile's `GPU_UTIL=0.94`. These numbers are from the checkpoint [Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored), an edited version of the official weights with the same configuration. The official checkpoint was not benchmarked.

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | Scheduler (tokens / step) | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,637.03 / 169.32 | 1,720.39 / 171.66 | 516.45 |
| [dflash2-nvfp4kv-8x512K-text-image.env](quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,660.63 / 168.94 | 1,782.15 / 170.14 | 713.11 |
| [dflash2-nvfp4kv-2x1M-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 3,956,724 | — | 1,456.85 / 222.46 | 1,384.27 / 230.96 | 410.68 |
| [dflash2-nvfp4kv-4x512K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,749,863 | — | 1,458.06 / 220.99 | 1,385.54 / 231.40 | 679.39 |
| [dflash2-nvfp4kv-8x256K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,405,400 | — | 1,453.56 / 221.30 | 1,387.10 / 230.53 | 915.30 |

### int8_w8a8

Checkpoint and bundled draft [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

#### 4x16G

tested on 4xT10.

| Profile | Linear kernel | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x500K-text-image.env](quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env) | Humming (default) | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,226,273 | 2,058.37 / 111.20 | 2,252.49 / 112.36 | 204.84 |
| [dflash2-fp8kv-2x500K-text-image-wint8.env](quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 500,000 | 1,215,104 | 2,137.79 / 112.65 | 2,341.34 / 113.77 | 206.67 |
| [dflash2-fp8kv-1x262K-text-image.env](quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | Humming (default) | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,568.79 / 167.49 | 1,501.91 / 172.61 | — |
| [dflash2-fp8kv-1x262K-text-image-wint8.env](quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env) | SM75 W8A8 per-warp | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 944,335 | 1,667.77 / 162.44 | 1,593.46 / 166.48 | — |

The `-wint8` variants select the self-developed SM75 W8A8 per-warp kernel
(`VLLM_SM75_WINT8_LINEAR=force`); the default profiles keep Humming. Both are
W8A8 routes. In the same-session 2026-12-31 retest, `-wint8` raises TP2 × PP2
prefill/decode by about 4%/1% and TP4 prefill by about 6%, while TP4 decode is
about 3–4% lower.

### fp8_w8a16

Weights [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 assistant [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,511.92 / 111.44 | 1,697.00 / 111.95 | — |
| [dflash2-fp8kv-2x560K-text-image.env](quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,206,997 | 1,513.43 / 112.80 | 1,708.29 / 113.64 | 205.51 |
| [dflash2-fp8kv-1x1M-text-image.env](quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,317.64 / 166.85 | 1,266.52 / 171.00 | — |

## normal

Default INT4 tier: plan-ahead only, original contexts preserved.

### 2x16G

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,510,918 | 2,549.43 / 227.25 | 2,293.08 / 185.94 | — |
| [dflash2-int4kv-2x500K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 500,000 | 1,227,355 | 2,555.54 / 222.39 | 2,297.40 / 183.43 | 342.84 |
| [dflash2-int4kv-4x220K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 220,000 | 899,243 | 2,551.11 / 227.62 | 2,287.99 / 179.48 | 458.64 |
| [dflash2-fp8kv-2x400K-text-image.env](normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 877,872 | 2,583.92 / 231.08 | 2,293.37 / 205.06 | 376.68 |

### 2x22G

2x2080Ti 22 GiB profile; needs 22 GiB hardware for validation.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](normal/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,462,470 | — | — | — |

## fast

Merge gate + plan-ahead with split-K off; outputs are byte-identical to the
default route while the merge gate costs +0.50 GiB/GPU and shrinks KV capacity.

### 2x16G

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,288.00 / 240.11 | 2,269.00 / 242.55 | 428.49 |

## aggressive

All three tuning switches, including Triton non-causal split-K. These preserve
the previous fastdecode profiles; split-K can change low-order FP16 rounding
and greedy trajectories on some open-ended tasks.

### 2x16G

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,131.71 / 255.69 | 2,269.87 / 257.39 | 441.99 |
| [dflash2-fp8kv-3x220K-text-image.env](aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | text+image | 3 × 220,000 | 685,346 | 2,306.46 / 256.63 | 2,296.76 / 258.66 | 452.96 |

## Launcher real tasks

Launcher Console real-task suite (Code, Scientific computing, English Sci-Fi,
Chinese Novel): ~2K input, 16K output cap, `thinking=low`, greedy
`temperature=0`, one request at a time, median of three runs after warmup on
2 × T10 TP2 with Prefix Cache disabled, `MAX_BATCHED_TOKENS=1024`,
`--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. The
controlled ablation rows below use the 2 × 350K FP8-KV route for all four
switch combinations so only the three tuning switches differ.

| Configuration | Task | Prefill tok/s | Body decode tok/s | Thinking decode tok/s | Draft accept (rate / length) | Completion / reasoning tokens | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| quality (all off) | Code | 2,550.4 | 171.73 | 81.65 | 61.0% / 5.27 | 770 / 176 | 7.32 |
| quality (all off) | Scientific computing | 2,513.8 | 174.14 | 152.14 | 75.3% / 6.27 | 558 / 242 | 4.73 |
| quality (all off) | English Sci-Fi | 2,534.7 | 72.96 | 95.34 | 27.3% / 2.91 | 631 / 80 | 9.98 |
| quality (all off) | Chinese Novel | 2,537.0 | 43.06 | 67.09 | 11.7% / 1.82 | 578 / 120 | 13.98 |
| normal (plan-ahead only) | Code | 2,573.8 | 190.61 | 90.48 | 61.0% / 5.27 | 770 / 176 | 6.76 |
| normal (plan-ahead only) | Scientific computing | 2,544.5 | 193.66 | 169.21 | 75.3% / 6.27 | 558 / 242 | 4.37 |
| normal (plan-ahead only) | English Sci-Fi | 2,555.0 | 80.88 | 105.93 | 27.3% / 2.91 | 631 / 80 | 9.17 |
| normal (plan-ahead only) | Chinese Novel | 2,564.4 | 47.89 | 74.59 | 11.7% / 1.82 | 578 / 120 | 12.73 |
| fast (merge + plan-ahead) | Code | 2,596.2 | 201.45 | 95.63 | 61.0% / 5.27 | 770 / 176 | 6.46 |
| fast (merge + plan-ahead) | Scientific computing | 2,558.4 | 204.80 | 178.96 | 75.3% / 6.27 | 558 / 242 | 4.19 |
| fast (merge + plan-ahead) | English Sci-Fi | 2,580.7 | 85.54 | 111.99 | 27.3% / 2.91 | 631 / 80 | 8.76 |
| fast (merge + plan-ahead) | Chinese Novel | 2,574.5 | 50.60 | 78.81 | 11.7% / 1.82 | 578 / 120 | 12.12 |
| aggressive (all three) | Code | 2,607.8 | 222.09 | 101.35 | 63.0% / 5.41 | 780 / 176 | 6.14 |
| aggressive (all three) | Scientific computing | 2,562.2 | 211.93 | 192.89 | 75.3% / 6.27 | 558 / 242 | 4.05 |
| aggressive (all three) | English Sci-Fi | 2,582.0 | 92.38 | 103.25 | 27.3% / 2.91 | 595 / 105 | 7.95 |
| aggressive (all three) | Chinese Novel | 2,605.4 | 54.18 | 77.95 | 11.6% / 1.81 | 447 / 93 | 9.28 |

`quality`, `normal`, and `fast` outputs are byte-identical on all four tasks;
`normal` adds about +11% body decode, `fast` about +17%, and `aggressive`
about +22–29% body decode. The trajectory change in `aggressive` was isolated
to `VLLM_TRITON_NONCAUSAL_SPLITK=1`: split-K merges partial attention outputs
and can change low-order FP16 rounding; once a near-tie greedy token flips,
the continuation and length change (Code 770→780 tokens, English Sci-Fi
631→595, Chinese Novel 578→447). `real_sci` stayed byte-identical under all
four combinations. If exact token equality with the default route is
required, use `quality/`, `normal/`, or `fast/`, not `aggressive/`.

## Notes

- Muse profiles use tier-first paths (`muse15-30b/<quality|normal|fast|aggressive>/<quant>/...`). `quality/` contains the existing all-off baseline profiles for INT4 W4A8, NVFP4 W4A16, INT8 W8A8, and FP8 W8A16. Only INT4 W4A8 ships validated `normal/`, `fast/`, and `aggressive/` profiles; for NVFP4, INT8, and FP8, enable switches on the baseline via `--set`/exported env or add a local profile under the desired tier. The merge gate is a no-op for those quantizations, and plan-ahead/split-K are not yet validated on them.
- T10 16G INT4 profiles were validated on 2027-01-02 with Launcher fast mode, Prefix Cache disabled, and `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. Startup KV tokens are engine allocations. The `quality`/`normal`/`fast`/`aggressive` tier retest used `vllm-2080ti:pr416-test` with the #425/#426/#427 opt-in behavior; the shipped profiles set the switches directly. The 2x22G 3 × 1M profile requires 22 GiB hardware and was not retested on 16 GiB T10 cards.
- Tier measurements: the 4K/128 decode column is from the post-migration retest of each profile (one 4K/128 request after startup); the 4K prefill values, 32K/512 and N-way columns are from the earlier benchmark runs (for `normal/`, those columns predate plan-ahead becoming the tier default, so they understate the new decode rate). The retest confirmed startup KV budgets: `quality`/`normal` 2 × 400K 877,872 tokens, `normal` 2 × 500K 1,227,355, `normal` 1 × 1M 1,510,918, `normal` 4 × 220K 899,243, `fast`/`aggressive` 2 × 350K 723,434, and `aggressive` 3 × 220K 685,346. Consumed memory stayed 10.77 GiB/GPU for `quality`/`normal` and 11.27 GiB/GPU for `fast`/`aggressive`.
- `fast/` uses `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1` and `VLLM_DFLASH_PREP_SEQ_LENS=1` with split-K off; its 2 × 350K context starts with 723,434 KV tokens (1.03× the 700,000 configured total; 2.07× a single 350K request context). The merge gate costs about +0.50 GiB/GPU consumed and reduces KV capacity by about 16.7% at the same context (868,308 → 723,434 at 2 × 350K; 877,872 → 731,403 at 2 × 400K), or 17.6% versus the 2 × 400K baseline when shrinking the context to 2 × 350K; it is emitted only for W4A8 layers, and outputs remain byte-identical to the default route.
- `aggressive/` keeps the two previous fastdecode profiles (2 × 350K and 3 × 220K) with all three switches on. Startup KV is 723,434 tokens (1.03× the 700,000 configured total; 2.07× a single request context) and 685,346 tokens (1.04× the 660,000 configured total; 3.12× a single request context). The split-K switch can change low-order FP16 rounding and greedy trajectories on some open-ended tasks; it does not change the semantics of the model or make outputs invalid, but it is not bit-exact to the default route.
- `quality/` retains the existing all-off reference profile. `VLLM_DFLASH_PREP_SEQ_LENS` defaults to `0` in the runtime environment so other model families (for example Qwen3.8, where it regressed decode by about 5–6%) are unaffected; Muse INT4 profiles opt in explicitly. The other two switches default to `0` as well.
- The FP8 TP2 × PP2 2 × 560K route uses `GPU_UTIL=0.91`; the INT4 4 × 220K route uses `GPU_UTIL=0.875` and `MAX_BATCHED_TOKENS=1024`.
- All profiles accept text+image and use automatic KV sizing. Default INT8 profiles use Humming, while the `-wint8` variants select the self-developed SM75 W8A8 per-warp kernel; INT4 uses Humming W4A8 with staged FlashInfer FA2 prefill. Merge-gate tuning only applies to Muse INT4 W4A8; NVFP4, INT8, and FP8 Muse routes leave it as a no-op.

## Launch

Use `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`; see [Non-interactive launch](../../docs/non-interactive-launch.md).
