# Qwen4 35B-A3B · 4x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to 4x2080Ti guide](../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8 weights](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## P2P is required for every profile on this page

These profiles run TP4 across all four cards. On a Turing box whose NVLink
bridges only cover 0↔3 and 1↔2, that spans two PCIe islands, so the process
needs peer access between all four devices:

- Kernel modules with BAR1 P2P enabled (for 615.78.08:
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p`, `iommu=pt`,
  `pcie_acs_override`).
- `NCCL_P2P_LEVEL=SYS`; stock NVML still reports P2P unsupported, so NCCL
  otherwise drops to SHM (~3.7 GB/s of the ~25.8 GB/s a link gives).
- `nvidia-smi topo -p2p r` must report `OK` for every pair.

Without peer access the engine cannot start at all:
`CUDART error: peer access is not supported between these two devices`. That is
independent of any model or tuning setting. If the box cannot do P2P, use the
[2x2080Ti](../2x2080Ti/qwen4-35b-a3b/README.md) profiles instead — they stay
inside one NVLink pair and need no P2P.

Two TP2 servers on the two pairs are not a fallback for these profiles, they
are a different shape: see [Throughput](#throughput).

## Profiles

| Profile | Context | KV | Speculative decoding | Concurrency | Messages |
|---|---:|---|---|---:|---|
| [dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | 1 x 524K | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-2x950K-text-image.env](nvfp4/dflash2-fp8kv-2x950K-text-image.env) | 2 x 950K | FP8 | DFlash2/7 | 2 | text+image |
| [dflash2-fp8kv-3x650K-text-image.env](nvfp4/dflash2-fp8kv-3x650K-text-image.env) | 3 x 650K | FP8 | DFlash2/7 | 3 | text+image |
| [dflash2-fp8kv-4x490K-text-image.env](nvfp4/dflash2-fp8kv-4x490K-text-image.env) | 4 x 490K | FP8 | DFlash2/7 | 4 | text+image |
| [dflash2-fp8kv-1x524K-text-image.env](fp8/dflash2-fp8kv-1x524K-text-image.env) | 1 x 524K | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-1x1M-text-image.env](fp8/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | 1 | text+image |
| [dflash2-fp8kv-2x700K-text-image.env](fp8/dflash2-fp8kv-2x700K-text-image.env) | 2 x 700K | FP8 | DFlash2/7 | 2 | text+image |
| [dflash2-fp8kv-3x470K-text-image.env](fp8/dflash2-fp8kv-3x470K-text-image.env) | 3 x 470K | FP8 | DFlash2/7 | 3 | text+image |
| [dflash2-fp8kv-4x350K-text-image.env](fp8/dflash2-fp8kv-4x350K-text-image.env) | 4 x 350K | FP8 | DFlash2/7 | 4 | text+image |

NVFP4 keeps roughly 1M more KV tokens per card set and is 3.5–8 % faster in
decode at equal concurrency; FP8 keeps the reference quantisation. Both use
TP4, `DECODE_CONTEXT_PARALLEL_SIZE=2` and `GPU_UTIL=0.96`. Start with `1x524K`
for single-stream work and `4x490K`/`4x350K` for throughput.

## Context is free up to 524K, then costs 28 %

The QSA paged kernels index a KV block table sized by `MAX_MODEL_LEN`. Up to
524K the table is not the bottleneck; at 1M it is. Same weights, same prompts,
single stream:

| `MAX_MODEL_LEN` | KV tokens | 4K prompt | 32K prompt |
|---|---:|---|---|
| 131,072 | 2,102,006 | 9,603 / 508 | 8,272 / 495 |
| 524,288 | 3,256,598 | 9,645 / 507 | 8,287 / 493 |
| 1,048,576 | 3,565,572 | 6,911 / 488 | 6,083 / 475 |

Each row is a separate boot of the `1x` profile shape. 131K and 524K are within
noise of each other; 1M is 28 % slower in prefill. The cliff belongs to the 1M
setting, not to a gradual page-count effect, and it is not a hardware limit.

Take a 524K profile unless 1M context is genuinely required: `1x1M` is not a
superset of `1x524K` in throughput.

## Measured

4x RTX 2080 Ti 22 GB, driver 615.78.08 with BAR1-P2P kernel modules, unlocker
active, clocks 1500–2145 MHz, 0.96 utilisation. Prompt lengths 4K / 10K / 32K,
decode 128 / 400 / 512 tokens, temperature 0, DFlash2 k=7. Values are
prefill / decode tokens per second; at concurrency > 1 they are aggregate.

| Profile | 4K/128 | 10K/400 | 32K/512 |
|---|---|---|---|
| nvfp4 1x524K | 9,645 / 507 | 8,608 / 503 | 8,287 / 493 |
| nvfp4 1x1M | 6,911 / 488 | 6,337 / 486 | 6,083 / 475 |
| nvfp4 2x950K | 6,668 / 798 | 6,420 / 782 | 5,891 / 766 |
| nvfp4 3x650K | 6,708 / 992 | 6,365 / 979 | 5,289 / 844 |
| nvfp4 4x490K | 9,044 / 973 | 8,414 / 965 | 6,692 / 923 |
| fp8 1x524K | 9,737 / 485 | 8,731 / 481 | 8,386 / 469 |
| fp8 1x1M | 7,026 / 471 | 6,414 / 467 | 6,060 / 454 |
| fp8 2x700K | 9,240 / 776 | 8,635 / 767 | 8,549 / 715 |
| fp8 3x470K | 6,827 / 901 | 6,430 / 891 | 5,303 / 801 |
| fp8 4x350K | 9,143 / 931 | 8,533 / 920 | 6,948 / 841 |

Aggregate decode saturates near 1,000 tok/s for one TP4 engine at c=3–4.

All of the above require the sm75 multicast guard in `sm75-performance.patch`.
With `VLLM_QWEN4_SM75_TUNING` disabled the same box gives
5,697 / 408 · 5,550 / 405 · 5,595 / 398; with the flag enabled on an unguarded
build the worker crashes on every 2080 Ti, and with BAR1-P2P kernel modules it
takes the display engine down with it
(`NVRM: nvAssertFailedNoLog: Assertion failed: value == 1 @ kern_disp_0400.c:236`).

## Throughput

| Shape | 4K c=1 | 4K c=2 | 4K c=3 | 4K c=4 |
|---|---|---|---|---|
| one TP4 engine (nvfp4) | 6,936 / 502 | 6,829 / 792 | 6,701 / 979 | 6,710 / 947 |
| one TP2 engine, one pair (nvfp4) | 6,641 / 438 | 6,492 / 756 | 6,433 / 988 | 6,382 / 831 |
| two TP2 engines, both pairs (nvfp4) | ~13,300 / ~880 | ~13,000 / ~1,510 | ~12,900 / ~1,990 | — |

A single 2080 Ti pair reaches the same ~990 tok/s aggregate decode ceiling as
TP4, so two independent TP2 servers roughly double aggregate throughput above
concurrency 2 while halving per-server context. TP4 keeps the better
single-stream latency (+15 % decode) and the larger KV budget. Plan the second
replica on the display-free NVLink pair if the console is on GPU2: that pair
measures ~10 % slower under display load.
