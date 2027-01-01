# Qwen4 35B-A3B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/qwen4-35b-a3b/
├── int4_w4a16/
│   └── 2x16G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x16G/
│   │   └── tp2/
│   ├── 2x22G/
│   │   └── tp2/
│   ├── 4x16G/
│   │   ├── tp2pp2/
│   │   └── tp4/
│   └── 4x22G/
│       └── tp4/
├── fp8_w8a16/
│   ├── 4x16G/
│   │   ├── tp2pp2/
│   │   └── tp4/
│   └── 4x22G/
│       └── tp4/
├── experimental/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/
│   │   │   └── tp2/
│   │   └── 4x16G/
│   │       └── tp4/
│   └── fp8_w8a16/
│       └── 4x16G/
│           └── tp4/
└── quality/
    └── nvfp4_w4a16/
        └── 4x16G/
            └── tp4/
```

## int4_w4a16

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x420K-text-image.env](int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env) | FP8 | DFlash2/7 | 1 × 420,000 | text+image | 459,729 | 5,154.41 / 362.53 | 4,368.51 / 352.62 | — |

## nvfp4_w4a16

Weights [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP draft [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 4,988.55 / 292.50 | 4,449.24 / 305.96 | — |

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Context | Messages |
| --- | --- | --- | ---: | --- |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | 1 x 1M | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | 2 x 524K | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env) | FP8 | DFlash2/7 | 3 x 300K | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | 4 x 262K | text+image |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | 1 x 1M | text+image |
| [dflash2-nvfp4kv-2x524K-text-image.env](nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image.env) | NVFP4 | DFlash2/7 | 2 x 524K | text+image |

2x22G metrics:

| Route | Startup GPU KV tokens | 4K/128 | 10K/400 | 32K/512 |
| --- | ---: | ---: | ---: | ---: |
| FP8 KV 1x1M | [1,132,630](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR20) | [6,362 / 388.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR20) | [5,816 / 387.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR21) | [5,657 / 376.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR21) |
| NVFP4 KV 1x1M | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR27) | [6,199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6,526 / 371.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6,350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR29) |
| NVFP4 KV 2x524K | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR27) | [6,509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6,207 / 622.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6,148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR31) |

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 3 × 1,048,576 | 3,486,980 | 4,794.01 / 142.67 | 7,124.33 / 140.59 | 362.19 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 4 × 800,000 | 3,432,061 | 4,781.23 / 142.51 | 7,118.99 / 140.32 | 438.56 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 8 × 400,000 | 3,209,569 | 4,758.57 / 145.47 | 7,118.55 / 142.33 | 246.68 |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | 1,498,265 | 6,200.89 / 326.01 | 5,386.03 / 319.15 | — |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 524,288 | 1,360,053 | 6,295.60 / 349.85 | 5,391.26 / 341.80 | 628.77 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 262,144 | 1,462,663 | 6,300.48 / 351.68 | 5,407.43 / 347.59 | 749.55 |

### 4x22G

tested on 4x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,955,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR70) | [9,502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) | [7,978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [3,216,605](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR69) | [6,923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) | [6,168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) |
| [dflash2-fp8kv-2x950K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-2x950K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 950,000 | [3,176,304](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR71) | [3,907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) | [4,676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) |
| [dflash2-fp8kv-3x650K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-3x650K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 650,000 | [3,019,545](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR72) | [5,438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) | [5,433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) |
| [dflash2-fp8kv-4x490K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-4x490K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 490,000 | [2,826,923](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR73) | [5,937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) | [5,825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) |

## fp8_w8a16

Weights [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 draft [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 1 × 1,048,576 | 1,159,947 | 4,740.62 / 139.43 | 6,577.60 / 136.03 | — |
| [mtp3-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 2 × 560,000 | 1,120,000 | 4,715.18 / 140.51 | 6,523.07 / 137.86 | 261.93 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 4 × 280,000 | 1,206,301 | 5,315.37 / 146.88 | 6,091.44 / 142.80 | 445.19 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 (incremental) | TP2 × PP2 | 1 × 1,048,576 | 1,296,922 | 5,897.63 / 289.78 | 7,086.63 / 281.46 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 (incremental) | TP2 × PP2 | 2 × 560,000 | 1,211,347 | 5,881.47 / 292.13 | 7,098.35 / 282.88 | 482.35 |
| [dflash2-fp8kv-1x850K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 850,000 | 895,388 | 6,241.36 / 355.33 | 5,394.45 / 348.44 | — |
| [dflash2-fp8kv-2x360K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x360K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 360,000 | 772,200 | 6,264.18 / 357.52 | 5,374.20 / 353.82 | 629.41 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 200,000 | 656,923 | 6,285.59 / 355.30 | 5,401.99 / 349.47 | 796.84 |

### 4x22G

tested on 4x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,051,395](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR65) | [6,886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) | [6,148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [2,243,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR64) | [6,865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) | [6,144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) |
| [dflash2-fp8kv-2x700K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-2x700K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 700,000 | [2,125,925](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR66) | [4,100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) | [4,604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) |
| [dflash2-fp8kv-3x470K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-3x470K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 470,000 | [1,999,840](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR67) | [6,185 / 1,021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) | [6,602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) |
| [dflash2-fp8kv-4x350K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-4x350K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 350,000 | [1,808,040](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR68) | [6,063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) | [5,811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) |

## Experimental

### nvfp4_w4a16

Weights [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP draft [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

#### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 5,472.07 / 312.94 | 4,836.53 / 311.04 | — |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 4,420.33 / 263.44 | 4,015.57 / 277.18 | — |

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x800K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 1 × 800,000 | 866,124 | 6,278.88 / 372.52 | 5,015.97 / 362.89 | — |
| [dflash2-fp8kv-2x375K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 2 × 375,000 | 800,813 | 6,219.73 / 368.04 | 5,022.62 / 357.33 | 653.60 |
| [dflash2-fp8kv-3x220K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 3 × 220,000 | 738,974 | 6,242.13 / 364.87 | 5,019.29 / 354.42 | 860.30 |
| [dflash2-fp8kv-1x500K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env) | FP8 | DFlash2/7 | TP4 (Loop ×3) | 1 × 500,000 | 709,433 | 1,809.59 / 156.92 | 1,682.41 / 155.65 | — |
| [dflash2-fp8kv-2x245K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env) | FP8 | DFlash2/7 | TP4 (Loop ×3) | 2 × 245,000 | 588,636 | 1,141.08 / 268.38 | 1,300.88 / 254.60 | — |

Loop profiles require `--qwen4-loop-adapter` pointing to a local Looped Qwen4 v3 safetensors file. They were not part of the 2026-12-31 runtime retest; the figures above are prior measurements.

### fp8_w8a16

Weights [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 draft [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x220K-text-image-dcp1.env](experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 1 × 220,000 | 259,487 | 6,165.47 / 368.51 | 4,983.06 / 361.02 | — |
| [dspine2-fp8kv-1x131K-text-only.env](experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env) | FP8 | DFlash2/7 | TP4 (DCP1, DSpine2) | 1 × 131,072 | 208,645 | 6,127.64 / 284.61 | 5,034.85 / 281.26 | — |

## quality

### 4x16G

| Profile | Target KV | Speculative | Concurrency × context per request | Parallelism | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp16kv-2x262K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env) | FP16 | DFlash2/7 | 2 × 262,144 | TP4 · DCP2 | 732,130 | 3,825.21 / 330.03 | 3,413.63 / 350.97 | 635.68 |

## Notes

- T10 16G profiles (including quality and experimental; loop-only routes excluded) were tested on 2026-12-31 with `vllm-2080ti:0.3.9-vllm0.34.0`, Launcher fast mode, Prefix Cache disabled, and the standard benchmark: each helper invocation follows an untimed 4K/16 `--pre-warmup`; 4K/128 is a three-run median, 32K/512 is one run, and the last column is N-way 128/8096 aggregate decode. Startup KV tokens are engine allocations.
- The quality route uses DCP2 with Qwen4 SM75 tuning. QSA prefill acceleration defaults to off (`QWEN4_QSA_PREFILL=0`); explicit `QWEN4_QSA_PREFILL=1` opts into the experimental WMMA path.
- SM75 WMMA QSA decode indexer (opt-in, ported from PR #292 by cghgoe): enable `Qwen4 WMMA decode indexer` in the Launcher Qwen4 MoE runtime menu or set `QWEN4_QSA_INDEXER_DECODE_WMMA=1` (`--set` or profile/environment), or set `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` directly. On a Qwen4 SM75-tuning-eligible route, enabling WMMA automatically sets `QWEN4_SM75_TUNING=1`, and setting `QWEN4_SM75_TUNING=0` automatically disables WMMA; on an ineligible route the Launcher disables WMMA and keeps the Triton fallback rather than failing launch. The Launcher forwards `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` on SM75 unless an explicit `VLLM_SM75_QSA_INDEXER_DECODE_WMMA` setting overrides it. The opt-in replaces the Triton decode indexer when Qwen4 SM75 tuning is active for the route (`QWEN4_SM75_TUNING` resolves on, `tune_sm75`: CC 7.5, FP16 activations, `Qwen4MoeForConditionalGeneration`), `q` is FP16 `(4, 128)`, and each request has 1–8 decode query tokens; unsupported tensor shapes also silently keep Triton at runtime, and unset or `0` keeps Triton. Direct `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` keeps the Triton fallback when tuning resolves off; `SAFETY_DIAGNOSTICS=1` forces the opt-in off. The Launcher field is Qwen4-MoE-only (`MODEL_FAMILY=qwen4_moe`); non-Qwen4 models and profiles reject `QWEN4_QSA_INDEXER_DECODE_WMMA=1`, and an explicit `QWEN4_SM75_TUNING=1` on an ineligible route without WMMA is still rejected by Launcher validation.
- Opt-in validation (`0.3.10-dev1`, image `vllm-2080ti:0.3.10-pr292-vllm0.34.0`, DFlash2/7, PLE SSD, prefix caching on, 2 warmups + 5 measured trials with `cache_salt` isolation; medians at 4K/128, 32K/512 and 64K/512): INT4 W4A16 `Qwen4-35B-A3B-W4A16-AutoRound` + FP8 KV on 2×T10 TP2 (`MAX_MODEL_LEN=73,728`) measured +1.21% / +2.48% / +5.08% decode; FP8 W8A16 `Qwen4-35B-A3B-FP8` + FP8 KV on 4×T10 TP4 (`MAX_MODEL_LEN=131,072`) measured -0.20% / +3.80% / +4.57%; NVFP4 W4A16 `Qwen4-35B-A3B-NVFP4-RadixArk` + NVFP4 KV on 2×T10 TP2 (`MAX_MODEL_LEN=73,728`) measured +0.64% / +2.49% / +4.02%. 4K/128 and prefill stay within noise. Quality smoke: raw `/v1/completions` needle probes without the chat template degenerate even with the indexer OFF and are not a valid gate; under the production `/v1/chat/completions` template (`enable_thinking=false`, `reasoning_effort=none`, temperature 0) 12/12 single-needle probes (three variants at 8K/16K/32K/64K), the 64K multi-needle probe, and math passed, and code outputs were sane, with the indexer ON and OFF on FP8 W8A16 + FP8 KV TP4 and NVFP4 W4A16 + NVFP4 KV TP2 (NVFP4 + FP8 KV TP2 also passed OFF); needle hashes were bit-identical ON vs OFF and all code outputs were coherent, with `corrupted=0` and `preemptions=0` throughout. The earlier FP8 greedy code-prompt hash difference is not indexer-caused: that ~280-token prompt stays below the 512-block top-k eviction threshold, where `persistent_topk` does not read indexer logits, and repeated FP8 OFF runs already differ on that open-ended prompt; an independent kernel parity check measured Triton-vs-WMMA logits `max_abs` <= 1.4e-5 / `mean_abs` <= 1.1e-6 with identical selected top-k indices on eviction-active synthetic cases. SM75 HMMA accumulation is close to Triton within FP32 ULP tolerance, not bit-identical on boundary ties. The parity and fallback regression coverage lives in `tests/kernels/test_qsa_sm75_indexer.py`.
- Unless noted, profiles use DFlash2/7 or MTP/3 as listed, FP16 draft KV, RAM Engram and FULL decode CUDA Graphs.
- Checkpoints with `kv_cache_quant_algo: null` (including RadixArk NVFP4, Qwen4-35B-A3B-FP8 and W4A16 AutoRound) need calibrated FP8 KV scales. Scales are checkpoint-specific (not route-specific), so the launcher selects the bundled calibrated scale file matching the selected checkpoint's `config.json` for every Qwen4 `fp8`/`fp8_e4m3` route: RadixArk NVFP4 -> `qwen4-35b-a3b-nvfp4-radixark.json`, FP8 -> `qwen4-35b-a3b-fp8.json`, W4A16 AutoRound -> `qwen4-35b-a3b-w4a16-autoround.json` (all under `/opt/qwen4-kv-scales/`, via the bundled manifest). Explicit `VLLM_SM75_KV_SCALE_FILE=<absolute host path>.json` overrides the bundled file (use it for adapter-specific looped calibration); `QWEN4_SM75_DEFAULT_KV_SCALES=0` (or the Launcher Qwen4 runtime menu / `--set QWEN4_SM75_DEFAULT_KV_SCALES=0`) disables the bundled default and falls back to uncalibrated `scale=1.0` with one startup warning. Looped routes use the base checkpoint's bundled scales by default (not separately adapter-calibrated). Unrecognized Qwen4 checkpoints are not matched and need their own calibration. To calibrate any Qwen4 checkpoint, run eager (`GRAPH_POLICY=eager`) with `KV_CACHE_DTYPE=fp8` and `VLLM_SM75_KV_CALIBRATE_OUT=<absolute host path>.json`, convert with `python3 tools/build_qwen4_kv_scales.py --raw <raw.json> --out <scales.json>`, then serve with `VLLM_SM75_KV_SCALE_FILE=<absolute host path>.json` (optional `VLLM_SM75_KV_SCALE_EXPECT_LAYERS=10`). Calibration runs are TP-only (`DP_SIZE=1`, `PP_SIZE=1`): each PP stage/DP replica has its own TP rank 0, so PP>1/DP>1 would overwrite the shared output file with partial layers and is rejected by both the launcher and runtime. MTP draft layers (`mtp.*`) are auxiliary to the main checkpoint and are not listed in the bundled main-model scale files; they keep their layer/default scale with one warning, while missing main-model layer entries still fail fast. Calibration and scale injection are mutually exclusive; the launcher bind-mounts user scale files read-only and calibration output directories read-write. Calibrated FP8 still has residual differences from FP16 (not FP16-equivalent); FP16 KV remains the quality-first route. The same default mechanism covers Qwen3.8-Flash-Next (`MODEL_FAMILY=qwen4`): its bundled entries are `qwen38-flash-next-nvfp4-nvidia.json` (12 QSA layers, NVFP4 NVIDIA checkpoint) and `qwen38-flash-next-gguf.json` (GGUF shared base config, inheriting the NVFP4 NVIDIA calibration as a base-model baseline; GGUF weights were not separately calibrated and can be overridden with an explicit scale file). See the [Qwen3.8-Flash-Next guide](../qwen38-flash-next/README.md#fp8-kv-calibration).
- Matched KV-precision check (2027-01-01): on RadixArk NVFP4 weights with the same TP2/PP1 DFlash2 route, Launcher fast mode, Prefix Cache disabled, and identical paired settings (`MAX_MODEL_LEN=65536`, `MM_IMAGE_LIMIT=4`, matching multimodal processor kwargs), FP8 KV with the bundled calibrated scales and NVFP4 KV were served on two matched 2×T10 instances (FP8 on GPUs 6,7; NVFP4 on GPUs 10,11) with requests interleaved FP8/NVFP4, three runs each (`n=3`), using the standard `tools/profile_request.py` 4096/128 and 32768/512 repeat-text requests with `--pre-warmup`. At the 2×16G profile chunk `MAX_BATCHED_TOKENS=2048` (`GPU_UTIL=0.925`), FP8 vs NVFP4 KV measured 4K/128 prefill 5,017.55 vs 4,893.99 tok/s (-2.46%) and 32K/512 prefill 4,225.60 vs 4,521.33 tok/s (+7.00%); decode 329.71 vs 315.73 tok/s (-4.24%) and 326.15 vs 311.32 tok/s (-4.55%). At `MAX_BATCHED_TOKENS=4096` (`GPU_UTIL=0.95`; `GPU_UTIL=0.925` failed FP8 KV startup on 2×16G with 0.62 GiB available vs 0.84 GiB KV required for 64K context), both arms measured 4K/128 prefill 5,200.36 vs 5,342.61 tok/s (+2.74%) and 32K/512 prefill 4,438.02 vs 4,773.75 tok/s (+7.56%); decode 328.37 vs 314.31 tok/s (-4.28%) and 326.20 vs 312.19 tok/s (-4.29%). NVFP4 KV prefill is consistently faster at 32K (+7.0–7.6%) and slightly slower at 4K on the 2048 chunk, while 4096 chunk at 0.95 is faster at 4K too; the historical 2×22G 1x1M table above measured 4K NVFP4 6,199 vs FP8 6,362 (-2.6%) with 4096 chunks, so 4K parity is setting/hardware-dependent and not claimed universally. An earlier sequential A/B (+0.04% at 4K) was superseded by these interleaved repeats. Decode remains ~4.2–4.6% lower. This is an A/B measurement, not a new shipped profile; the 208K NVFP4 KV profile above remains the deployment preset. Raw results: `/home/max/results/qwen4-nvfp4kv-perf-20270101/results/inter-{fp8,nvfp4}-{2048,4096}.jsonl`.

## Launch

Use `./launcher.sh --profile <profile.env> --model-dir <model> --gpu-devices ...`; see [Non-interactive launch](../../docs/non-interactive-launch.md).
