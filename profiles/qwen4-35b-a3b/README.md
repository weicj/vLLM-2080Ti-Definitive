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
└── experimental/
    ├── nvfp4_w4a16/
    │   ├── 2x16G/
    │   │   └── tp2/
    │   └── 4x16G/
    │       └── tp4/
    └── fp8_w8a16/
        └── 4x16G/
            └── tp4/
```

## int4_w4a16

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-fp8kv-1x420K-text-image.env](int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env) | FP8 | DFlash2/7 | 1 × 420,000 | text+image | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |

AutoRound INT4 weights with FP8 target KV, DFlash2 n=7, P2P, RAM Engram and FULL decode graphs; tested on v0.3.5-post4. 4K/128 is a three-run median; 32K/512 is one warmed run.

This shipped profile stays on compressed-tensors W4A16. An opt-in Humming experiment is documented in the [2 × T10 benchmark reference](../../docs/qwen4-35b-a3b-2xt10-benchmarks.md#experimental-humming-route-for-autoround-int4): `--set QUANTIZATION=humming` selects Humming, and W4A8 requires `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'`; without that variable Humming runs W4A16 rather than W4A8. The measured W4A8 gain was modest and the route is not a default.

## nvfp4_w4a16

Weights [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP draft [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

NVFP4 weights with NVFP4 target KV, 2,048-token chunks, DFlash2 n=7, FP16 draft KV and RAM Engram; tested on v0.3.5-post4.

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

NVFP4 weights with FP8 or NVFP4 target KV and DFlash2 n=7 on 2 × RTX 2080 Ti 22 GiB in TP2. The two NVFP4-KV routes were contributed by [@JohnieBraaf](https://github.com/JohnieBraaf) in [PR #302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302), adapted to this repository's route layout. The NVFP4-KV routes keep the launcher's four-image prompt limit and use the same image-size processor kwargs as the existing 2 × 2080 Ti FP8-KV routes; prefix caching is left to the global Launcher setting (enabled by default).

Reference measurements from the PR author on a 2 × RTX 2080 Ti 22 GiB pair (driver 620.85.02, SM clocks locked at 1500 MHz, 0.95 utilisation, v0.3.5-post8 image, DFlash2 k=7, prefix caching enabled) are:

| Route | Startup GPU KV tokens | 4K/128 | 10K/400 | 32K/512 |
| --- | ---: | ---: | ---: | ---: |
| FP8 KV 1x1M | [1,132,630](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR20) | [6,362 / 388.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR20) | [5,816 / 387.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR21) | [5,657 / 376.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR21) |
| NVFP4 KV 1x1M | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR27) | [6,199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6,526 / 371.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6,350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR29) |
| NVFP4 KV 2x524K | [1,048,576](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR27) | [6,509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6,207 / 622.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6,148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR31) |

Values are prefill / decode tok/s; rows above concurrency 1 are aggregate. The author retrieved a planted vault code at 101,982, 256,982, 515,982 and 937,982 prompt tokens, and reported cached-token hits with prefix caching enabled. These are reference measurements from the contributor, not independently re-measured by this repository.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [mtp3-fp8draft-nvfp4kv-3x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 3 × 1,048,576 | 3,489,048 | 4596.75 / 302.99 | 5707.90 / 298.21 |
| [mtp3-fp8draft-nvfp4kv-4x800K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 4 × 800,000 | 3,436,132 | 5137.45 / 374.92 | 6010.43 / 367.13 |
| [mtp3-fp8draft-nvfp4kv-8x400K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env) | NVFP4 | MTP/3 | TP2 × PP2 | 8 × 400,000 | 3,211,483 | 6212.18 / 612.58 | 6534.90 / 217.03 |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | 1,447,738 | 6739.22 / 364.38 | 5758.01 / 357.75 |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 524,288 | 1,309,780 | 5377.70 / 630.03 | 4842.24 / 623.46 |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 262,144 | 1,383,802 | 4591.09 / 790.52 | 4091.87 / 676.36 |

TP2 × PP2 profiles pair NVFP4 KV with MTP n=3 using the sibling FP8 checkpoint's MTP weights; TP4 profiles pair FP8 KV with DCP2 and DFlash2 n=7.

### 4x22G

tested on 4x2080Ti 22 GiB.

Contributed by [@JohnieBraaf](https://github.com/JohnieBraaf) in [PR #302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302). Every 4 × 2080 Ti profile runs TP4 across two NVLink islands and requires BAR1 P2P kernel modules, `NCCL_P2P_LEVEL=SYS` (set in each profile), and `nvidia-smi topo -p2p r` reporting `OK` for every pair; without peer access startup fails with `CUDART error: peer access is not supported between these two devices`. The 2 × 2080 Ti profiles stay within one NVLink pair and need neither. Reference measurements use the author's 4 × RTX 2080 Ti 22 GiB box (driver 620.85.02, BAR1-P2P kernel modules, SM clocks locked at 1500 MHz, 0.96 utilisation, v0.3.5-post8 image, DFlash2 k=7, temperature 0; unique prompt prefixes, 4K/128, 10K/400 and 32K/512; median prefill / decode tok/s, aggregate above concurrency 1). These are contributor reference measurements, not independently re-measured by this repository.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,955,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR70) | [9,502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) | [7,978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [3,216,605](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR69) | [6,923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) | [6,168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) |
| [dflash2-fp8kv-2x950K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-2x950K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 950,000 | [3,176,304](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR71) | [3,907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) | [4,676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) |
| [dflash2-fp8kv-3x650K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-3x650K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 650,000 | [3,019,545](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR72) | [5,438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) | [5,433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) |
| [dflash2-fp8kv-4x490K-text-image.env](nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-4x490K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 490,000 | [2,826,923](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR73) | [5,937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) | [5,825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) |

The author also measured 10K/400 at 8,211 / 460, 6,254 / 441, 4,377 / 766, 5,453 / 904 and 5,831 / 869 tok/s for the five NVFP4-weight rows in the order above. On his box, 1M context costs about 27% prefill at 4K compared with 524K (same NVFP4 weights, FP8 KV, DCP2), so take a 524K route unless 1M context is needed.

## fp8_w8a16

Weights [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 draft [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [mtp3-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 1 × 1,048,576 | 1,159,947 | 4761.58 / 137.56 | 6681.63 / 134.80 |
| [mtp3-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-2x560K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 2 × 560,000 | 1,120,000 | 6173.66 / 210.34 | 4870.98 / 206.12 |
| [mtp3-fp8kv-4x280K-text-image.env](fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-4x280K-text-image.env) | FP8 | MTP/3 | TP2 × PP2 | 4 × 280,000 | 1,206,301 | 4961.51 / 379.67 | 4782.26 / 367.61 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 (incremental) | TP2 × PP2 | 1 × 1,048,576 | 1,296,922 | 5964.18 / 300.40 | 7232.97 / 291.69 |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 (incremental) | TP2 × PP2 | 2 × 560,000 | 1,211,347 | 5856.02 / 517.70 | 4927.13 / 508.04 |
| [dflash2-fp8kv-1x850K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 850,000 | 868,214 | 7080.72 / 366.77 | 5995.37 / 356.90 |
| [dflash2-fp8kv-2x360K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x360K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 360,000 | 733,846 | 6123.74 / 587.38 | 6019.71 / 595.51 |
| [dflash2-fp8kv-3x200K-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 200,000 | 610,144 | 6030.23 / 723.59 | 6065.65 / 738.24 |

TP2 × PP2 profiles use MTP n=3 or incremental DFlash2 n=7 with fast-mode SM75 tuned kernels; TP4 profiles use DCP2 and DFlash2 n=7 with FP8 KV.

### Startup memory profiling

`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` defaults to `1` (enabled) in vLLM: startup runs a one-off CUDA graph memory estimate and reserves that estimate before allocating the KV cache. A route can disable it explicitly in its profile or on the command line:

```bash
./launcher.sh --profile qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env \
  --vllm-memory-profiler-estimate-cudagraphs 0
```

or add `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` to a profile. Disabling the estimate can return conservative graph headroom to the KV pool, but graph memory is then not pre-reserved; validate graph capture, health, and OOM headroom on the exact hardware before relying on it (see [issue #372](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/372)). Shipped profiles keep the vLLM default.

The separate `--skip-mm-profiling` flag is controlled by `SKIP_MM_PROFILING`: text-only profiles default to skipping multimodal profiling; text+image profiles default to profiling it unless the profile overrides it.

### 4x22G

tested on 4x2080Ti 22 GiB.

Contributed by [@JohnieBraaf](https://github.com/JohnieBraaf) in [PR #302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302). These FP8-weight TP4 routes use DCP2 (`DECODE_CONTEXT_PARALLEL_SIZE=2`) and require the same BAR1 P2P setup and `NCCL_P2P_LEVEL=SYS` as the NVFP4-weight 4 × 2080 Ti routes. Reference measurements use his 4 × RTX 2080 Ti 22 GiB box and method described above; these are contributor reference measurements, not independently re-measured by this repository.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x524K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 524,288 | [2,051,395](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR65) | [6,886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) | [6,148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 1,048,576 | [2,243,077](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR64) | [6,865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) | [6,144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) |
| [dflash2-fp8kv-2x700K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-2x700K-text-image.env) | FP8 | DFlash2/7 | TP4 | 2 × 700,000 | [2,125,925](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR66) | [4,100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) | [4,604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) |
| [dflash2-fp8kv-3x470K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-3x470K-text-image.env) | FP8 | DFlash2/7 | TP4 | 3 × 470,000 | [1,999,840](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR67) | [6,185 / 1,021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) | [6,602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) |
| [dflash2-fp8kv-4x350K-text-image.env](fp8_w8a16/4x22G/tp4/dflash2-fp8kv-4x350K-text-image.env) | FP8 | DFlash2/7 | TP4 | 4 × 350,000 | [1,808,040](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR68) | [6,063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) | [5,811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) |

The author's 10K/400 reference for these five FP8 rows is 6,233 / 430, 6,215 / 434, 4,348 / 755, 6,634 / 929 and 5,802 / 869 tok/s. Reference startup headroom was 2,458–2,538 MiB free VRAM per card after startup and smoke, within the 0.96 utilisation target.

## Experimental

The routes below live under `profiles/qwen4-35b-a3b/experimental/` and set `EXPERIMENTAL=1`.

### nvfp4_w4a16

Weights [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · MTP draft [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

#### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 5,882 / 312 | 5,096 / 308 |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | NVFP4 | DFlash2/7 | 1 × 208,896 | text+image | 208,896 | 4,681 / 284 | 4,146 / 274 |

Top-4 and Top-16 are experimental Token Alpha profiles; 100K/512 throughput is listed in Notes.

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x800K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 1 × 800,000 | 841,823 | 7106.67 / 387.87 | 3446.53 / 379.56 |
| [dflash2-fp8kv-2x375K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x375K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 2 × 375,000 | 776,856 | 4911.79 / 637.75 | 3341.70 / 629.65 |
| [dflash2-fp8kv-3x220K-text-image-dcp1.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 3 × 220,000 | 700,000 | 3552.06 / 785.86 | 3455.96 / 812.79 |
| [dflash2-fp8kv-1x500K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env) | FP8 | DFlash2/7 | TP4 (Loop ×3) | 1 × 500,000 | 709,433 | 1809.59 / 156.92 | 1682.41 / 155.65 |
| [dflash2-fp8kv-2x245K-text-image-loop.env](experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env) | FP8 | DFlash2/7 | TP4 (Loop ×3) | 2 × 245,000 | 588,636 | 1141.08 / 268.38 | 1300.88 / 254.60 |

DCP1 profiles disable decode context sharding; Loop profiles use Looped Qwen4 v3 with three passes and require an adapter path in Launcher. See Notes for settings.

### fp8_w8a16

Weights [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · DFlash2 draft [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · DSpine2 draft [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x220K-text-image-dcp1.env](experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env) | FP8 | DFlash2/7 | TP4 (DCP1) | 1 × 220,000 | 239,090 | 7046.10 / 372.92 | 3429.74 / 367.32 |
| [dspine2-fp8kv-1x131K-text-only.env](experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env) | FP8 | DFlash2/7 | TP4 (DCP1, DSpine2) | 1 × 131,072 | 206,861 | 6316.7 / 285.10 | 3301.5 / 283.08 |

DCP1 disables decode context sharding; DSpine2 uses Tencent's DSpine2-b8 draft and is limited to 131,072 tokens with text-only single-sequence serving. See the [DSpine2 comparison and capacity validation](../../docs/qwen4-35b-a3b-4xt10-experiments.md).

## Notes

### Benchmark method

- Text continuation tests use the listed concurrency, with a three-run median for 4K/128 and one run for 32K/512. Each request uses the full prompt length. Prefill is total input tokens divided by the time from first dispatch until every concurrent request has received its first token; decode is total throughput over the shared decode window. Context capacity comes from the startup KV pool; benchmarks use prompts up to 32K.
- Unless noted otherwise, tests use 4 × T10 16 GiB with PCIe P2P under one switch, DFlash2 n=7, FP8 target KV, FP16 draft KV, Humming, RAM Engram and FULL decode CUDA Graph, and 4,096-token chunks.

### 2x16G profiles

- AutoRound INT4 and NVFP4 KV profiles were tested on v0.3.5-post4 with 2 × T10 16 GiB under one PCIe switch, P2P, DFlash2 n=7, FP16 draft KV, RAM Engram and FULL decode CUDA Graph. AutoRound INT4 uses FP8 target KV and 4,096-token chunks; the NVFP4 KV profile uses 2,048-token chunks. Both main profiles passed image QA.
- Throughput uses high-acceptance synthetic text continuation, with a median of three 4K/128 runs and one warmed 32K/512 run; KV capacity comes from startup logs. [Tuning, long-context measurements and quality evaluation](../../docs/qwen4-35b-a3b-2xt10-benchmarks.md)
- The two experimental Top-K profiles use RadixArk NVFP4 weights, NVFP4 target KV, DFlash2 n=7 with FP16 draft KV, and Token Alpha calibration. 100K/512 throughput is Top-4 4,749 / 292 and Top-16 3,893 / 261. See the [benchmark notes](../../docs/qwen4-35b-a3b-2xt10-benchmarks.md#experimental-routed-expert-count).

### 4x16G FP8 profiles

- TP2 × PP2 profiles use GPU utilization 0.94, MTP n=3 or DFlash2 n=7, balanced 21/19 or 22/18 decoder partitions, 50,176-pixel image processing, and fast-mode SM75 tuned QSA/GDN/PCIe kernels without HC sequence parallelism. Single- and dual-stream MTP use 4,096-token chunks; 4 × 280K MTP uses 1,024-token chunks to keep the four-card peak gap under 3% and fit four concurrent streams; the two incremental DFlash2 profiles use 2,048-token chunks and require `docker/sm75/patches/qwen4/dflash2-pp2.patch`. Tests use v0.3.7-post3 and runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0`.
- TP4 profiles use DCP2, DFlash2 n=7, static FP8 KV, GPU utilization 0.96, 4,096-token chunks, FP16 draft KV, RAM Engram and FULL decode CUDA Graph. Tests use v0.3.5-post4. Dual- and triple-stream profiles allow each request to use the full prefill batch budget. These FP8 DCP2 profiles already received both SM75 QSA prefill flags before the default-injection change; their default behavior is unchanged. The 2026-12-29 off/on rerun covers DCP1/DSpine2, plus the FP8 DCP2 3 × 200K stability A/B (PASS; prefill +13.4% at 130K and +12.6% at 200K; see the [DCP2 stability A/B section](../../docs/qwen4-35b-a3b-4xt10-experiments.md#fp8-dcp2-3--200k-stability-ab-2026-12-29)).
- All five TP2 × PP2 profiles and all three TP4 profiles passed startup smoke, image QA, warmup and synthetic continuation. Startup FP8 KV pools cover 1.12M–1.30M tokens; the 4 × 280K DFlash2 attempt failed KV admission (1,006,250 < 1,120,000) and is not shipped. Startup/peak gaps are the spread across all four cards and stay within 3%; long multi-chunk prompts can overlap PP0 and PP1 work across queued chunks, while a single 4K chunk has no cross-stage overlap.
- The 850K profile also measured 5,787.38 / 338.05 tok/s at 102,400 input and 512 output tokens after warmup, and completed a full-window 849,872 input / 128 output run on v0.3.5.

- DCP1 QSA optimization experiment and DSpine2 comparison are documented in [Qwen4 4 × T10 experimental routes](../../docs/qwen4-35b-a3b-4xt10-experiments.md).

### 4x16G NVFP4 profiles

- TP2 × PP2 profiles use a 22/18 decoder partition, GPU utilization 0.94 for 3 × 1M and 4 × 800K and 0.95 for 8 × 400K, 4,096-token chunks, tuned SM75 kernels and 50,176-pixel image processing; tests use v0.3.7-post3 and runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0`. NVFP4 weights pair with NVFP4 KV, using the sibling FP8 checkpoint's MTP weights as the draft.
- TP4 profiles use DCP2, DFlash2 n=7, FP8 KV, FP16 draft KV, GPU utilization 0.95 for 1 × 1M and 2 × 524K and 0.96 for 4 × 262K with static KV; tests use v0.3.5-post4. The dual-stream profile allows each request to use the full prefill batch budget; the four-stream profile uses a 1,024-token concurrent prefill cap per request. The NVFP4 TP4 DCP2 profile (`4x262K`) was not covered by the old FP8-only injection condition and now receives the default SM75 QSA prefill flags; its injection is covered by launcher schema tests only (the 2026-12-29 DCP2 stability A/B covers the FP8 3 × 200K profile, not NVFP4 4 × 262K).
- All three TP2 × PP2 profiles passed startup smoke, image QA, warmup and synthetic continuation. The startup NVFP4 KV pool holds 3.21M–3.49M tokens, fitting 3 × 1M, 4 × 800K and 8 × 400K; a 1 × 1M profile is not shipped because the pool already covers more than three concurrent 1M requests, while 4 × 1M does not fit. The 8 × 400K profile uses 0.95 because eight-stream and CUDA-graph overhead at 0.94 left the KV pool below 8 × 400K. Four-card startup/peak gaps stay within 3%. NVFP4 weights + NVFP4 KV DFlash2 candidates were not promoted: 3 × 1M failed KV admission (2,868,163 < 3,145,728), and 2 × 1M showed 5.35% startup and 5.75% peak gaps because DFlash2 draft KV and the target embedding copy reside on PP1.
- All three TP4 profiles passed image QA and synthetic continuation at their listed concurrency.

### DCP1 and Loop profiles (4x16G)

- DCP1 profiles (FP8 and NVFP4) were tested on 4 × T10 16 GiB, PCIe P2P under one switch, and the v0.3.5-post4 runtime based on official vLLM v0.34.0. They use DFlash2 n=7, FP8 target KV, FP16 draft KV, Humming, RAM Engram and FULL decode CUDA Graph, with 4,096-token chunks. For QSA model families the launcher now defaults both SM75 QSA prefill flags to on: `MODEL_FAMILY=qwen4` routes (Qwen4Exp, including Qwen3.8-Flash-Next) receive them without `QWEN4_SM75_TUNING`, and `qwen4_moe` tuned routes (`QWEN4_SM75_TUNING=1`) keep their default; explicit `=0` for either flag (`--set` or exported env) restores the Triton fallback. For `Qwen4Exp` the attention WMMA kernel is effective while indexer cuBLAS remains runtime-gated to `Qwen4Moe`; see [SM75 QSA prefill defaults and off/on evidence](../../docs/qwen4-35b-a3b-4xt10-experiments.md#sm75-qsa-prefill-defaults-and-offon-evidence).
- The v0.3.5-post4 experimental Loop profiles use Looped Qwen4 v3 with three passes, FP8 target KV, FP16 draft KV and DFlash2 n=7. Set the adapter path in the Launcher runtime menu. [Looped Qwen4 setup](../../docs/non-interactive-launch.md#looped-qwen4)
- Both Loop profiles used four T10s under one PCIe switch and Humming expert kernels; both passed image QA and synthetic text continuation at their listed concurrency. The 4K/128 column reports the median of three warmed runs; 32K/512 reports one warmed run.

## Launch

Run `./build.sh` first, then launch from the repository root. Relative `SPECULATIVE_MODEL` names resolve as sibling directories next to the target model directory. TP2 × PP2 DFlash2 incremental profiles require the `dflash2-pp2.patch` runtime image.

For QSA models, both SM75 QSA prefill flags default to on (Qwen4Exp `MODEL_FAMILY=qwen4` routes and tuned Qwen4Moe routes); append `--set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0` to fall back to the Triton prefill path (see [defaults and off/on evidence](../../docs/qwen4-35b-a3b-4xt10-experiments.md#sm75-qsa-prefill-defaults-and-offon-evidence)).

```bash
./launcher.sh --profile qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --mode fast
```

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-FP8 \
  --gpu-devices 0,1,2,3 --mode fast
```

TP4 DFlash2 reference:

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast --set DISABLE_PREFIX_CACHING=1
```

Four-2080Ti TP4 reference (the profile sets `NCCL_P2P_LEVEL=SYS`; BAR1 P2P kernel modules and `nvidia-smi topo -p2p r` peer access are required):

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast
```

Dual-2080Ti NVFP4-KV reference:

```bash
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-RadixArk \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 0,1 --tp-size 2 --mode fast
```

## quality

The `quality/` tree holds fidelity-first routes that trade throughput and
context capacity for lower numerical drift. Regular routes above remain the
maximum-context/throughput options; the Launcher Console auto-apply prefers a
matching quality route as the quality-first default.

### 4x16G

| Profile | Target KV | Speculative | Concurrency × context per request | Parallelism |
| --- | --- | --- | ---: | --- |
| [dflash2-fp16kv-2x262K-text-image.env](quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env) | FP16 | DFlash2/7 | 2 × 262,144 | TP4 |

This route uses NVFP4 weights with FP16 main KV and DFlash2 FP16 draft KV.
Use it for quality-first or tool-calling workloads; lower the request context
if you need more than two concurrent long sequences.
