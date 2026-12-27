# Qwen3.8-27B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/qwen38-27b/
├── int4_w4a16/
│   └── 2x16G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x22G/
│   │   └── tp2/
│   └── 4x16G/
│       └── tp4/
└── fp8_w8a16/
    ├── 2x22G/
    │   └── tp2/
    └── 4x16G/
        └── tp4/
```

## int4_w4a16

Weights [RedHatAI/Qwen3.8-27B-INT4](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [mtp3-fp8kv-1x262K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env) | FP8 | MTP/3 | 262,144 | text-only | 293,422 | 1176.34 / 87.28 | 1107.18 / 81.90 |
| [mtp3-tqk8v4-2x155K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-tqk8v4-2x155K-text-only.env) | TQK8V4 | MTP/3 | 2 × 155,648 | text-only | 351,112 | 1059.92 / 95.09 | 1069.71 / 107.12 |
| [mtp3-tq4nc-2x220K-text-only.env](int4_w4a16/2x16G/tp2/mtp3-tq4nc-2x220K-text-only.env) | TQ4NC | MTP/3 | 2 × 220,000 | text-only | 511,566 | 1164.18 / 85.29 | 1122.17 / 73.27 |
| [mtp3-tqk8v4-1x196K-text-image.env](int4_w4a16/2x16G/tp2/mtp3-tqk8v4-1x196K-text-image.env) | TQK8V4 | MTP/3 | 196,000 | text+image | 253,866 | 1196.41 / 87.30 | 1136.75 / 60.36 |

Tested on v0.3.0 with 2 × T10 TP2, PCIe P2P, fast mode and Prefix Cache disabled. 4K/128 is a three-run median; 32K/512 ran once.

## nvfp4_w4a16

Weights [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · DFlash2 draft [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-fp8kv-1x262K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 262K | text+image | 285,081 | 1370.18 / 220.84 | 1264.66 / 209.35 |
| [mtp4-fp8kv-2x229K-text-only.env](nvfp4_w4a16/2x22G/tp2/mtp4-fp8kv-2x229K-text-only.env) | FP8 | MTP/4 | 2 x 229K | text-only | 468,978 | 1432.48 / 116.04 | 1247.12 / 109.72 |
| [yarn-fp8kv-1x524K-text-only.env](nvfp4_w4a16/2x22G/tp2/yarn-fp8kv-1x524K-text-only.env) | FP8 | AR + YaRN | 524K | text-only | 588,863 | 1466.29 / 41.36 | 1274.26 / 37.22 |
| [dflash-fp8kv-2x176K-text-only.env](nvfp4_w4a16/2x22G/tp2/dflash-fp8kv-2x176K-text-only.env) | FP8 | DFlash/7 | 2 x 176K | text-only | 357,194 | 1412.94 / 223.08 | 1249.27 / 211.10 |
| [mtp4-tq4nc-3x262K-text-only.env](nvfp4_w4a16/2x22G/tp2/mtp4-tq4nc-3x262K-text-only.env) | TQ4NC | MTP/4 | 3 x 262K | text-only | 837,832 | 1446.95 / 127.86 | 1265.68 / 68.64 |

Carried over from the 0.2.x native runtime (`v0.2.1`) and awaiting 0.3.x Docker validation; 4K/128 is a three-request median and 32K/512 is one request.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | Test concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env) | FP16 | DFlash2/7 | 262,144 | text-only | 443,917 | 1 | 1559.39 / 249.82 | 1443.68 / 246.30 |
| [dflash2-fp8kv-2x262K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x262K-text-only.env) | FP8 | DFlash2/7 | 2 × 262,144 | text-only | 703,905 | 1 | 1561.66 / 247.63 | 1428.82 / 243.43 |
| [dflash2-tqk8v4-4x220K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-tqk8v4-4x220K-text-only.env) | TQK8V4 | DFlash2/7 | 4 × 220,000 | text-only | 956,153 | 1 | 1517.36 / 304.25 | 1424.45 / 275.50 |
| [dflash2-tqk8v4-4x220K-text-only.env](nvfp4_w4a16/4x16G/tp4/dflash2-tqk8v4-4x220K-text-only.env) | TQK8V4 | DFlash2/7 | 4 × 220,000 | text-only | 956,153 | 4 | 1585.96 / 797.18 | 1540.44 / 711.94 |
| [mtp4-fp16kv-1x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env) | FP16 | MTP/4 | 262,144 | text+image | 451,426 | 1 | 1557.56 / 143.11 | 1437.54 / 137.96 |
| [mtp4-fp8kv-2x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env) | FP8 | MTP/4 | 2 × 262,144 | text+image | 853,104 | 1 | 1547.72 / 141.89 | 1412.98 / 124.51 |

Tested on v0.3.0 with 4 × T10 TP4, PCIe P2P, fast mode and Prefix Cache disabled. 4K/128 is a three-round median; 32K/512 uses one round at concurrency 1 and three rounds for concurrent rows.

## fp8_w8a16

Weights [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · DFlash2 draft [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [mtp4-fp16kv-1x148K-text-only.env](fp8_w8a16/2x22G/tp2/mtp4-fp16kv-1x148K-text-only.env) | FP16 | MTP/4 | 148K | text-only | 149,964 | 1643.37 / 97.55 | 1425.34 / 95.10 |
| [nomtp-fp16kv-1x176K-text-only.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x176K-text-only.env) | FP16 | AR | 176K | text-only | 179,940 | 1694.94 / 33.17 | 1483.04 / 30.80 |
| [nomtp-fp16kv-1x121K-text-image.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x121K-text-image.env) | FP16 | AR | 121K | text+image | 122,608 | 1697.78 / 32.81 | 1447.04 / 30.65 |
| [mtp4-fp8kv-1x262K-text-only.env](fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x262K-text-only.env) | FP8 | MTP/4 | 262K | text-only | 295,455 | 1623.68 / 94.60 | 1393.94 / 92.47 |
| [mtp4-fp8kv-1x186K-text-image.env](fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x186K-text-image.env) | FP8 | MTP/4 | 186K | text+image | 190,540 | 1634.73 / 96.11 | 1384.95 / 93.17 |
| [yarn-fp8kv-1x338K-text-only.env](fp8_w8a16/2x22G/tp2/yarn-fp8kv-1x338K-text-only.env) | FP8 | AR + YaRN | 338K | text-only | 354,143 | 1239.30 / 23.71 | 1338.48 / 17.91 |

Carried over from the 0.2.x native runtime (`v0.2.1`) and awaiting 0.3.x Docker validation; 4K/128 is a three-request median and 32K/512 is one request.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | Test concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-1x262K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env) | FP16 | DFlash2/7 | 262,144 | text-only | 331,998 | 1 | 1583.68 / 211.09 | 1466.17 / 210.14 |
| [dflash2-fp16kv-1x240K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x240K-text-image.env) | FP16 | DFlash2/7 | 240,384 | text+image | 293,387 | 1 | 1584.73 / 209.94 | 1443.93 / 218.32 |
| [dflash2-fp8kv-2x220K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env) | FP8 | DFlash2/7 | 2 × 220,000 | text-only | 515,625 | 1 | 1340.62 / 210.43 | 1427.11 / 208.97 |
| [dflash2-fp8kv-2x220K-text-only.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env) | FP8 | DFlash2/7 | 2 × 220,000 | text-only | 515,625 | 2 | 1670.08 / 385.06 | 1487.07 / 355.14 |
| [mtp4-fp16kv-1x262K-text-image.env](fp8_w8a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env) | FP16 | MTP/4 | 262,144 | text+image | 345,301 | 1 | 1578.10 / 121.59 | 1454.63 / 120.15 |
| [mtp4-fp8kv-2x262K-text-image.env](fp8_w8a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env) | FP8 | MTP/4 | 2 × 262,144 | text+image | 650,056 | 1 | 1567.30 / 124.74 | 1428.35 / 125.80 |

Tested on v0.3.0 with 4 × T10 TP4, PCIe P2P, fast mode and Prefix Cache disabled. 4K/128 is a three-round median; 32K/512 uses one round at concurrency 1 and three rounds for concurrent rows.

## Notes

### 2x22G profiles

- Results are from September 19, 2026 tests on the 0.2.x native runtime (`v0.2.1`) with 2 × RTX 2080 Ti 22 GB NVLink (NV2), TP2, NVIDIA driver 595.91.07, CUDA 13.0, and PyTorch `2.13.0+cu130`. These profiles carry over from 0.2.x and await 0.3.x Docker validation. [Published profile guide](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.md)
- Throughput is in tok/s. The launcher sent one text-only request at a time with Prefix Cache disabled and excluded warm-up. 4K/128 reports the median of three requests, and 32K/512 reports one completed request. Input/output lengths were 4,096/128 and 32,768/512 tokens; image understanding was checked separately.

### 2x16G and 4x16G profiles

- Environment for tests run November 27–28, 2026: vLLM 2080 Ti Definitive Edition `v0.3.0` on the official vLLM `v0.34.0` Docker base, CUDA 13.0, PyTorch `2.14.0+cu130`, NVIDIA driver 610.43.03, and 2 × 16 GiB (TP2) or 4 × 16 GiB (TP4) Tesla T10 with PCIe P2P. Tests used fast mode with Prefix Cache disabled.
- Throughput is in tok/s. 4K/128 and 32K/512 use 4,096/128 and 32,768/512 input/output tokens per request. Concurrent prefill ends at the latest first token. Concurrent decode counts output only in the shared decode window, trimmed by 10% at each end up to 250 ms.
- Qwen3.8 uses text requests and a 2,048-token batch limit. FP8 2 × 220K uses `1 2 3 4`; other rows use the fixed token ` the`. 4K/128 is a three-round median. 32K/512 used one round at concurrency 1 and three rounds for concurrent tests. On one PCIe switch, the dual-request FP8 and four-request NVFP4 tests had 100% draft acceptance and zero preemptions. NVFP4 2 × 262K also completed two concurrent 32K/512 requests. DFlash temporary buffers can exhaust VRAM when multiple requests approach the context limit.
- The INT4 196K profile used `1 2 3 4` with 100% draft acceptance; other INT4 rows used ` the`. The 262K FP8 KV and 155K TQK8V4 profiles completed full-context tests.
