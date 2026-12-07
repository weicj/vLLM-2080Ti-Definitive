# Inkling 2 Mini · 2x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Text and image profiles for 2 × RTX 2080 Ti 22 GiB in TP2. All use FP8 target KV, LBNHC and `GPU_UTIL=0.96`.

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

| Profile | Decoder | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | ---: | ---: | ---: | ---: |
| [nomtp-fp8kv-1x1048K-text-image.env](nomtp-fp8kv-1x1048K-text-image.env) | Pure AR | 1 × 1,048,576 | 1,230,629 | 2929.65 / 60.48 | 2688.90 / 57.70 |
| [nomtp-fp8kv-2x530K-text-image.env](nomtp-fp8kv-2x530K-text-image.env) | Pure AR | 2 × 530,000 | 1,123,260 | 2584.57 / 104.70 | 2528.88 / 96.55 |
| [nomtp-fp8kv-3x320K-text-image.env](nomtp-fp8kv-3x320K-text-image.env) | Pure AR | 3 × 320,000 | 1,006,906 | 2885.31 / 147.18 | 2588.91 / 127.83 |
| [nomtp-fp8kv-4x210K-text-image.env](nomtp-fp8kv-4x210K-text-image.env) | Pure AR | 4 × 210,000 | 888,054 | 2952.78 / 186.48 | 2617.41 / 155.75 |
| [dflash2-fp8kv-1x870K-text-image.env](dflash2-fp8kv-1x870K-text-image.env) | DFlash2/7 | 1 × 870,000 | 926,614 | 2793.98 / 275.03 | 2580.39 / 207.40 |
| [dflash2-fp8kv-2x410K-text-image.env](dflash2-fp8kv-2x410K-text-image.env) | DFlash2/7 | 2 × 410,000 | 866,951 | 2626.30 / 408.58 | 2379.89 / 300.10 |
| [dflash2-fp8kv-3x220K-text-image.env](dflash2-fp8kv-3x220K-text-image.env) | DFlash2/7 | 3 × 220,000 | 677,026 | 2601.92 / 493.51 | 2376.21 / 298.19 |
| [dflash2-fp8kv-4x140K-text-image.env](dflash2-fp8kv-4x140K-text-image.env) | DFlash2/7 | 4 × 140,000 | 573,531 | 2736.95 / 594.34 | 2427.26 / 369.16 |
| [dspark7-fp8kv-1x900K-text-image.env](dspark7-fp8kv-1x900K-text-image.env) | DSpark/7 | 1 × 900,000 | 930,394 | 2700.40 / 233.86 | 2468.55 / 185.43 |
| [dspark7-fp8kv-2x430K-text-image.env](dspark7-fp8kv-2x430K-text-image.env) | DSpark/7 | 2 × 430,000 | 897,728 | 2575.34 / 354.87 | 2431.29 / 263.60 |
| [dspark7-fp8kv-3x270K-text-image.env](dspark7-fp8kv-3x270K-text-image.env) | DSpark/7 | 3 × 270,000 | 848,950 | 1379.51 / 414.08 | 1331.07 / 282.97 |
| [dspark7-fp8kv-4x190K-text-image.env](dspark7-fp8kv-4x190K-text-image.env) | DSpark/7 | 4 × 190,000 | 795,839 | 1706.33 / 491.95 | 1545.74 / 336.36 |

- Tested with vLLM 2080 Ti Definitive Edition `v0.3.0`, upstream vLLM `v0.34.0`, PyTorch `2.14.0+cu130`, CUDA 13.0 and NVIDIA driver 595.71.05. The validation host used PCIe with NCCL P2P disabled. The patched runtime was extracted from the image and run as a native process with the launcher's `fast` arguments.
- Each request continued `1 2 3 4` with one 480 × 480 image and prefix caching disabled. Both workloads run at the listed concurrency and report medians over three rounds in tok/s. Concurrent prefill ends at the latest first token. Concurrent decode sums tokens across requests in the shared decode window, trimming 10% from each end up to 250 ms per end. No requests were preempted. Startup logs report KV capacity, and throughput tests use up to 32,768 input tokens per request.
- DFlash2 uses FP16 draft KV and reported 100% per-request draft acceptance on these benchmark requests. DSpark loads `mtp.safetensors` from the main checkpoint.
