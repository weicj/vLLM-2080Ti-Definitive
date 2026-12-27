# Inkling 2 Mini

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/inkling-2-mini/
└── inkling2/
    ├── 2x16G/
    │   └── tp2/
    ├── 2x22G/
    │   └── tp2/
    └── 4x16G/
        └── tp4/
```

## inkling2

Weights [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · DFlash2 draft [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Test concurrency | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-2x200K-text-only.env](inkling2/2x16G/tp2/dspark7-fp8kv-2x200K-text-only.env) | FP8 | DSpark/7 | 2 × 200,000 | 2 | 411,276 | 2003.21 / 338.11 | 1911.51 / 202.07 |
| [dspark7-fp8kv-1x262K-text-image.env](inkling2/2x16G/tp2/dspark7-fp8kv-1x262K-text-image.env) | FP8 | DSpark/7 | 1 × 262,144 | 1 | 306,544 | 2480.39 / 249.43 | 2419.47 / 165.72 |
| [dflash2-fp8kv-1x262K-text-image.env](inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 1 × 262,144 | 1 | 317,129 | 2465.67 / 237.90 | 2418.85 / 174.58 |
| [dflash2-fp8kv-2x128K-text-image.env](inkling2/2x16G/tp2/dflash2-fp8kv-2x128K-text-image.env) | FP8 | DFlash2/7 | 2 × 128,000 | 2 | 267,636 | 2009.46 / 376.91 | 2113.50 / 236.45 |
| [dflash2-fp8kv-2x176K-text-only.env](inkling2/2x16G/tp2/dflash2-fp8kv-2x176K-text-only.env) | FP8 | DFlash2/7 | 2 × 176,000 | 2 | 369,278 | 2370.57 / 384.04 | 2108.90 / 238.03 |
| [nomtp-fp8kv-1x522K-text-image.env](inkling2/2x16G/tp2/nomtp-fp8kv-1x522K-text-image.env) | FP8 | AR | 1 × 522,000 | 1 | 523,533 | 3217.41 / 48.47 | 2858.22 / 46.10 |
| [nomtp-fp8kv-2x203K-text-image.env](inkling2/2x16G/tp2/nomtp-fp8kv-2x203K-text-image.env) | FP8 | AR | 2 × 203,000 | 2 | 409,366 | 1923.62 / 87.11 | 2257.81 / 78.92 |

Tested on v0.3.0 with 2 × T10 TP2, PCIe P2P, fast mode and Prefix Cache disabled. Pure AR uses 97% GPU utilization; DFlash2/7 uses FP16 draft KV and reported 100% draft acceptance.

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [nomtp-fp8kv-1x1048K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-1x1048K-text-image.env) | FP8 | AR | 1 × 1,048,576 | 1,230,629 | 2929.65 / 60.48 | 2688.90 / 57.70 |
| [nomtp-fp8kv-2x530K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-2x530K-text-image.env) | FP8 | AR | 2 × 530,000 | 1,123,260 | 2584.57 / 104.70 | 2528.88 / 96.55 |
| [nomtp-fp8kv-3x320K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-3x320K-text-image.env) | FP8 | AR | 3 × 320,000 | 1,006,906 | 2885.31 / 147.18 | 2588.91 / 127.83 |
| [nomtp-fp8kv-4x210K-text-image.env](inkling2/2x22G/tp2/nomtp-fp8kv-4x210K-text-image.env) | FP8 | AR | 4 × 210,000 | 888,054 | 2952.78 / 186.48 | 2617.41 / 155.75 |
| [dflash2-fp8kv-1x870K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-1x870K-text-image.env) | FP8 | DFlash2/7 | 1 × 870,000 | 926,614 | 2793.98 / 275.03 | 2580.39 / 207.40 |
| [dflash2-fp8kv-2x410K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-2x410K-text-image.env) | FP8 | DFlash2/7 | 2 × 410,000 | 866,951 | 2626.30 / 408.58 | 2379.89 / 300.10 |
| [dflash2-fp8kv-3x220K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-3x220K-text-image.env) | FP8 | DFlash2/7 | 3 × 220,000 | 677,026 | 2601.92 / 493.51 | 2376.21 / 298.19 |
| [dflash2-fp8kv-4x140K-text-image.env](inkling2/2x22G/tp2/dflash2-fp8kv-4x140K-text-image.env) | FP8 | DFlash2/7 | 4 × 140,000 | 573,531 | 2736.95 / 594.34 | 2427.26 / 369.16 |
| [dspark7-fp8kv-1x900K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-1x900K-text-image.env) | FP8 | DSpark/7 | 1 × 900,000 | 930,394 | 2700.40 / 233.86 | 2468.55 / 185.43 |
| [dspark7-fp8kv-2x430K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-2x430K-text-image.env) | FP8 | DSpark/7 | 2 × 430,000 | 897,728 | 2575.34 / 354.87 | 2431.29 / 263.60 |
| [dspark7-fp8kv-3x270K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-3x270K-text-image.env) | FP8 | DSpark/7 | 3 × 270,000 | 848,950 | 1379.51 / 414.08 | 1331.07 / 282.97 |
| [dspark7-fp8kv-4x190K-text-image.env](inkling2/2x22G/tp2/dspark7-fp8kv-4x190K-text-image.env) | FP8 | DSpark/7 | 4 × 190,000 | 795,839 | 1706.33 / 491.95 | 1545.74 / 336.36 |

Tested on v0.3.0 as a native process with PCIe and NCCL P2P disabled; all profiles use FP8 target KV, LBNHC and `GPU_UTIL=0.96`. 4K/128 and 32K/512 are medians of three rounds in tok/s.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Test concurrency | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dspark7-fp8kv-1x1048K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-1x1048K-text-image.env) | FP8 | DSpark/7 | 1 × 1,048,576 | 1 | 1,252,517 | 3495.49 / 314.43 | 3517.83 / 232.72 |
| [dspark7-fp8kv-2x500K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-2x500K-text-image.env) | FP8 | DSpark/7 | 2 × 500,000 | 2 | 1,438,512 | 2014.68 / 405.64 | 2047.55 / 273.72 |
| [dspark7-fp8kv-4x250K-text-image.env](inkling2/4x16G/tp4/dspark7-fp8kv-4x250K-text-image.env) | FP8 | DSpark/7 | 4 × 250,000 | 4 | 1,256,622 | 1539.25 / 570.08 | 1288.98 / 372.64 |
| [dflash2-fp8kv-1x1048K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-1x1048K-text-image.env) | FP8 | DFlash2/7 | 1 × 1,048,576 | 1 | 1,258,521 | 3729.50 / 290.63 | 3480.09 / 232.84 |
| [dflash2-fp8kv-2x512K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-2x512K-text-image.env) | FP8 | DFlash2/7 | 2 × 512,000 | 2 | 1,083,356 | 3398.49 / 444.66 | 3353.87 / 338.78 |
| [dflash2-fp8kv-4x250K-text-image.env](inkling2/4x16G/tp4/dflash2-fp8kv-4x250K-text-image.env) | FP8 | DFlash2/7 | 4 × 250,000 | 4 | 1,013,599 | 2966.63 / 653.72 | 2992.04 / 427.90 |

Tested on v0.3.0 with 4 × T10 TP4, PCIe P2P, fast mode and Prefix Cache disabled. DFlash2/7 had 100% draft acceptance and zero preemptions.

## Notes

### 2x22G benchmark notes

- Tested with vLLM 2080 Ti Definitive Edition `v0.3.0`, upstream vLLM `v0.34.0`, PyTorch `2.14.0+cu130`, CUDA 13.0 and NVIDIA driver 595.71.05. The validation host used PCIe with NCCL P2P disabled; the patched runtime was extracted from the image and run as a native process with the launcher's `fast` arguments.
- Each request continued `1 2 3 4` with one 480 × 480 image and prefix caching disabled. Workloads run at the listed concurrency and report medians over three rounds in tok/s. Concurrent prefill ends at the latest first token; concurrent decode sums tokens across requests in the shared decode window, trimming 10% from each end up to 250 ms per end. No requests were preempted. Startup logs report KV capacity; throughput tests use up to 32,768 input tokens per request.
- DFlash2 uses FP16 draft KV and reported 100% per-request draft acceptance. DSpark loads `mtp.safetensors` from the main checkpoint.

### 2x16G and 4x16G benchmark notes

- Environment for tests run November 27–28, 2026: vLLM 2080 Ti Definitive Edition `v0.3.0` on the official vLLM `v0.34.0` Docker base, CUDA 13.0, PyTorch `2.14.0+cu130`, NVIDIA driver 610.43.03, and 2 × or 4 × 16 GiB Tesla T10 in TP2/TP4 with PCIe P2P. Tests used fast mode with Prefix Cache disabled; Inkling used NCCL, with vLLM custom all-reduce enabled for pure AR on 2x16G.
- Throughput is in tok/s. 4K/128 and 32K/512 use 4,096/128 and 32,768/512 input/output tokens per request. Concurrent prefill ends at the latest first token; concurrent decode counts output only in the shared decode window, trimmed by 10% at each end up to 250 ms.
- DSpark/7 and DFlash2/7 runs use high-acceptance `1 2 3 4` continuation and one 480 × 480 image per multimodal request. 4K/128 uses three-round medians. At 32K/512, DSpark/7 uses two rounds and DFlash2/7 uses three. The DSpark/7 1 × 262K multimodal profile passed a separate full-context test; the four-request DFlash2 retest used one PCIe switch, a 1024-token batch limit, and a 256-token prefill threshold. DFlash2/7 had 100% draft acceptance and zero preemptions.
- Pure AR uses LBNHC and 97% GPU memory utilization; context limits are sized from startup KV capacity with a small margin. 4K/128 and 32K/512 are three-run medians at the listed concurrency with one image per request.

## Prefix prefill tile

The SM75 Inkling runtime tiles full-attention prefix prefill for long prompts
and merges the partial log-sum-exp results. `INKLING_PREFIX_TILE` sets the
maximum number of prefix tokens per tile in the route profile; all shipped
Inkling profiles default to `16384`. Override it from the launcher with
`--set INKLING_PREFIX_TILE=8192` (or `32768`). The launcher requires a positive
integer and forwards the resolved value to the container as
`VLLM_INKLING_PREFIX_TILE`; the runtime also defaults to `16384` when that
environment variable is unset. Smaller tiles lower the temporary FP16 K/V
memory per tile at the cost of more attention launches and LSE merges.

## Launch

Dual-GPU DSpark/7 text-image launch example:

```bash
MODEL_DIR=/path/to/Inkling-2-Mini \
PROFILE=inkling-2-mini/inkling2/2x16G/tp2/dspark7-fp8kv-1x262K-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 NCCL_P2P_DISABLE=0 DISABLE_PREFIX_CACHING=1 \
NON_INTERACTIVE=1 ./launcher.sh
```
