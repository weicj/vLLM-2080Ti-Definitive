# Muse-Glimmer 1.5 30B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes, `fastdecode/` routes, and `experimental/` routes share the same model tree.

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
├── fastdecode/
│   └── int4_w4a8/
│       └── 2x16G/
│           └── tp2/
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

2x2080Ti 22 GiB profile; benchmark results are not shown yet.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,462,470 | — | — | — |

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

## fastdecode

### 2x16G

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x350K-text-image.env](fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 350,000 | 723,434 | 2,131.71 / 255.15 | 2,269.87 / 257.39 | 441.99 |
| [dflash2-fp8kv-3x220K-text-image.env](fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | text+image | 3 × 220,000 | 685,346 | 2,306.46 / 255.71 | 2,296.76 / 258.66 | 452.96 |

### Launcher real tasks

Launcher Console real-task suite (Code, Scientific computing, English Sci-Fi, Chinese Novel): ~2K input, 16K output cap, `thinking=low`, greedy `temperature=0`, one request at a time, median of three runs after warmup. Baseline `2x400K` was measured on `vllm-2080ti:0.3.11-dev6-vllm0.34.0` without the #416 patches; the fastdecode rows were measured on `vllm-2080ti:pr416-test` with all three opt-in switches enabled. Both use 2 × T10 TP2, Prefix Cache disabled, `MAX_BATCHED_TOKENS=1024`, `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`.

| Profile | Task | Prefill tok/s | Body decode tok/s | Thinking decode tok/s | Draft accept (rate / length) | Completion / reasoning tokens | Wall (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 400K (default) | Code | 2,579.43 | 170.98 | 81.27 | 61.0% / 5.27 | 770 / 176 | 7.33 |
| 2 × 400K (default) | Scientific computing | 2,539.93 | 174.00 | 152.10 | 75.3% / 6.27 | 558 / 242 | 4.71 |
| 2 × 400K (default) | English Sci-Fi | 2,563.77 | 72.77 | 95.38 | 27.3% / 2.91 | 631 / 80 | 9.98 |
| 2 × 400K (default) | Chinese Novel | 2,566.93 | 43.01 | 67.08 | 11.7% / 1.82 | 578 / 120 | 13.96 |
| fastdecode 2 × 350K | Code | 2,622.65 | 222.41 | 101.51 | 63.0% / 5.41 | 780 / 176 | 6.18 |
| fastdecode 2 × 350K | Scientific computing | 2,575.71 | 212.05 | 193.13 | 75.3% / 6.27 | 558 / 242 | 4.04 |
| fastdecode 2 × 350K | English Sci-Fi | 2,604.03 | 92.41 | 103.31 | 27.3% / 2.91 | 595 / 105 | 7.93 |
| fastdecode 2 × 350K | Chinese Novel | 2,611.36 | 54.22 | 78.00 | 11.6% / 1.81 | 447 / 93 | 9.25 |
| fastdecode 3 × 220K | Code | 2,632.48 | 222.61 | 101.57 | 63.0% / 5.41 | 780 / 176 | 6.13 |
| fastdecode 3 × 220K | Scientific computing | 2,565.71 | 212.35 | 193.26 | 75.3% / 6.27 | 558 / 242 | 4.04 |
| fastdecode 3 × 220K | English Sci-Fi | 2,597.74 | 92.54 | 103.48 | 27.3% / 2.91 | 595 / 105 | 7.93 |
| fastdecode 3 × 220K | Chinese Novel | 2,612.81 | 54.29 | 78.10 | 11.6% / 1.81 | 447 / 93 | 9.26 |

Across the four real tasks the fastdecode rows improve body decode by about **+22% to +30%**, thinking-chain decode by **+8% to +27%**, and total request wall time by **-14% to -34%**, while prefill stays in the same ~2,540–2,630 tok/s range. The two fastdecode profiles are nearly identical for single-request real tasks; choose 2 × 350K or 3 × 220K by desired concurrency and context split. All requests returned `status=ok` with `finish_reason=stop`, and all four fastdecode task outputs are identical between 2 × 350K and 3 × 220K. Quality review: `real_sci` matches the default path byte-for-byte (content and reasoning); `real_code` keeps the same reasoning and both outputs are raw Python that parse and pass an LRU API smoke test (the fastdecode code is a slightly different 780-token implementation); `real_scifi` and `real_wuxia` both follow the requested scene progression and stop naturally, though their greedy outputs are shorter than the default path (595 vs 631 and 447 vs 578 completion tokens) and are not token-identical. Real-task outputs are therefore validated for format, task compliance and basic correctness rather than token equality with the default path.

## Notes

- T10 16G profiles were tested on 2026-12-31 with `vllm-2080ti:0.3.9-vllm0.34.0`, Launcher fast mode, Prefix Cache disabled and `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`. Each helper invocation follows an untimed 4K/16 `--pre-warmup` request; 4K/128 is a three-run median, 32K/512 is one run, and the last column is N-way 128/8096 aggregate decode. Startup KV tokens are engine allocations. The INT8 Humming and `-wint8` rows were measured together on the same GPU groups.
- The `fastdecode/` rows were tested on 2027-01-02 with `vllm-2080ti:pr416-test`, the same Launcher fast mode and flags, and the three opt-in switches enabled. 4K/128 is the median of three runs, 32K/512 is the mean of two runs, and the last column is the median of three N-way 4K/128 runs (2-way for 2 × 350K, 3-way for 3 × 220K). Startup KV capacity covers the configured concurrency: 723,434 tokens (2.07×) for 2 × 350K and 685,346 tokens (3.12×) for 3 × 220K. These profiles require the runtime patches behind #425/#426/#427; on an image without them the switches are ignored and the original path runs. They trade context budget for about 25% higher decode throughput; regular and `quality/` routes keep the switches off and preserve their original context budgets.
- The FP8 TP2 × PP2 2 × 560K route uses `GPU_UTIL=0.91`; the INT4 4 × 220K route uses `GPU_UTIL=0.875` and `MAX_BATCHED_TOKENS=1024`.
- The 2 × 2080Ti 22G 3 × 1M profile uses `GPU_UTIL=0.88`; benchmark results for this profile are not shown yet.
- All profiles accept text+image and use automatic KV sizing. Default INT8 profiles use Humming, while the `-wint8` variants select the self-developed SM75 W8A8 per-warp kernel; INT4 uses Humming W4A8 with staged FlashInfer FA2 prefill. The `quality/` route is fidelity-first, regular routes remain the maximum-context choices, and `fastdecode/` routes trade context for lower decode latency.

## Launch

Use `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`; see [Non-interactive launch](../../docs/non-interactive-launch.md).
