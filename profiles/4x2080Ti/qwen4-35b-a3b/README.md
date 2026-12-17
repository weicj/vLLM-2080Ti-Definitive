# Qwen4 35B-A3B · 4x2080Ti

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [FP8 weights](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## P2P is required for every profile on this page

These profiles run TP4 across all four cards. On a Turing box whose NVLink
bridges only cover 0↔3 and 1↔2, that spans two PCIe islands, so the process
needs peer access between all four devices:

- Kernel modules with BAR1 P2P enabled (for 615.78.08:
  `aikitoria/open-gpu-kernel-modules@615.78.08-p2p`, `iommu=pt`,
  `pcie_acs_override=downstream,multifunction`).
- `NCCL_P2P_LEVEL=SYS` is set in every profile `.env`; stock NVML still reports
  P2P unsupported, so NCCL otherwise drops to SHM (~3.7 GB/s of the ~25.8 GB/s
  a link gives).
- `nvidia-smi topo -p2p r` must report `OK` for every pair.

Without peer access the engine cannot start at all:
`CUDART error: peer access is not supported between these two devices`. That is
independent of any model or tuning setting. If the box cannot do P2P, use the
[2x2080Ti](../../2x2080Ti/qwen4-35b-a3b/README.md) profiles instead — they stay
inside one NVLink pair and need no P2P.

## Profiles

| Profile | Weights | KV | Context | Speculative decoding | Concurrency | Messages |
|---|---:|---|---:|---|---:|---|
| [nvfp4/dflash2-fp8kv-1x524K-text-image.env](nvfp4/dflash2-fp8kv-1x524K-text-image.env) | NVFP4 | FP8 | 1 x 524K | DFlash2/7 | 1 | text+image |
| [nvfp4/dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | NVFP4 | FP8 | 1 x 1M | DFlash2/7 | 1 | text+image |
| [nvfp4/dflash2-fp8kv-2x950K-text-image.env](nvfp4/dflash2-fp8kv-2x950K-text-image.env) | NVFP4 | FP8 | 2 x 950K | DFlash2/7 | 2 | text+image |
| [nvfp4/dflash2-fp8kv-3x650K-text-image.env](nvfp4/dflash2-fp8kv-3x650K-text-image.env) | NVFP4 | FP8 | 3 x 650K | DFlash2/7 | 3 | text+image |
| [nvfp4/dflash2-fp8kv-4x490K-text-image.env](nvfp4/dflash2-fp8kv-4x490K-text-image.env) | NVFP4 | FP8 | 4 x 490K | DFlash2/7 | 4 | text+image |
| [fp8/dflash2-fp8kv-1x524K-text-image.env](fp8/dflash2-fp8kv-1x524K-text-image.env) | FP8 | FP8 | 1 x 524K | DFlash2/7 | 1 | text+image |
| [fp8/dflash2-fp8kv-1x1M-text-image.env](fp8/dflash2-fp8kv-1x1M-text-image.env) | FP8 | FP8 | 1 x 1M | DFlash2/7 | 1 | text+image |
| [fp8/dflash2-fp8kv-2x700K-text-image.env](fp8/dflash2-fp8kv-2x700K-text-image.env) | FP8 | FP8 | 2 x 700K | DFlash2/7 | 2 | text+image |
| [fp8/dflash2-fp8kv-3x470K-text-image.env](fp8/dflash2-fp8kv-3x470K-text-image.env) | FP8 | FP8 | 3 x 470K | DFlash2/7 | 3 | text+image |
| [fp8/dflash2-fp8kv-4x350K-text-image.env](fp8/dflash2-fp8kv-4x350K-text-image.env) | FP8 | FP8 | 4 x 350K | DFlash2/7 | 4 | text+image |

Directories group profiles by weight precision; the filename identifies the KV
cache precision.

| directory | weights | KV cache | DCP | why |
|---|---|---|---|---|
| `fp8/` | FP8 | FP8 | 2 | reference weights |
| `nvfp4/` | NVFP4 | FP8 | 2 | smaller weights, ~1M more KV tokens |

All profiles here use FP8 KV with DCP2; NVFP4 KV is a two-card TP2 option only
(see the [2x2080Ti guide](../../2x2080Ti/qwen4-35b-a3b/README.md)).

## Startup KV headroom

Measured in the v0.3.5-post8 Docker image on 4× RTX 2080 Ti 22 GB, driver
620.85.02, BAR1-P2P kernel modules, SM clocks locked at 1500 MHz, TP4 × PP1
(DCP2). “Required” is `MAX_MODEL_LEN × MAX_NUM_SEQS`; free VRAM is the per-card
range after startup and the smoke request, before benchmarks.

| Profile | Required KV tokens | Startup GPU KV tokens | Pool / required | KV capacity at context | Free VRAM per card |
|---|---:|---:|---:|---:|---:|
| fp8 1x1M | 1,048,576 | 2,243,077 | 2.14× | 2.14× | 2,458–2,504 MiB |
| fp8 1x524K | 524,288 | 2,051,395 | 3.91× | 3.91× | 2,458–2,504 MiB |
| fp8 2x700K | 1,400,000 | 2,125,925 | 1.52× | 3.04× | 2,492–2,538 MiB |
| fp8 3x470K | 1,410,000 | 1,999,840 | 1.42× | 4.25× | 2,488–2,512 MiB |
| fp8 4x350K | 1,400,000 | 1,808,040 | 1.29× | 5.17× | 2,492–2,538 MiB |
| nvfp4 1x1M | 1,048,576 | 3,216,605 | 3.07× | 3.07× | 2,474–2,526 MiB |
| nvfp4 1x524K | 524,288 | 2,955,077 | 5.64× | 5.64× | 2,472–2,500 MiB |
| nvfp4 2x950K | 1,900,000 | 3,176,304 | 1.67× | 3.34× | 2,488–2,540 MiB |
| nvfp4 3x650K | 1,950,000 | 3,019,545 | 1.55× | 4.65× | 2,488–2,540 MiB |
| nvfp4 4x490K | 1,960,000 | 2,826,923 | 1.44× | 5.77× | 2,490–2,522 MiB |

## 1M context costs about 27 % prefill at 4K

Same NVFP4 weights, FP8 KV, DCP2, single stream, locked 1500 MHz; two separate
boots:

| `MAX_MODEL_LEN` | Startup GPU KV tokens | 4K/128 | 32K/512 |
|---|---:|---|---|
| 524,288 | 2,955,077 | 9,502 / 462 | 7,978 / 452 |
| 1,048,576 | 3,216,605 | 6,923 / 441 | 6,168 / 430 |

Take a 524K profile unless 1M context is genuinely required: `1x1M` is not a
superset of `1x524K` in throughput.

## Measured

4x RTX 2080 Ti 22 GB, driver 620.85.02, BAR1-P2P kernel modules, SM clocks
locked at 1500 MHz (nvidia-pstate P8 idle, P2 under load), 0.96 utilisation,
v0.3.5-post8 Docker image (vLLM 0.34.0), DFlash2 k=7, temperature 0. Prompt
lengths 4K / 10K / 32K, decode 128 / 400 / 512 tokens; each profile bench uses
unique prompt prefixes with two warm-ups plus three runs for concurrency 1, or
one warm-up plus two runs at the profile concurrency. Median prefill / decode
tokens per second; aggregate above concurrency 1.

| Profile | 4K/128 | 10K/400 | 32K/512 |
|---|---|---|---|
| nvfp4 1x524K | 9,502 / 462 | 8,211 / 460 | 7,978 / 452 |
| nvfp4 1x1M | 6,923 / 441 | 6,254 / 441 | 6,168 / 430 |
| nvfp4 2x950K | 3,907 / 827 | 4,377 / 766 | 4,676 / 727 |
| nvfp4 3x650K | 5,438 / 992 | 5,453 / 904 | 5,433 / 850 |
| nvfp4 4x490K | 5,937 / 983 | 5,831 / 869 | 5,825 / 813 |
| fp8 1x524K | 6,886 / 431 | 6,233 / 430 | 6,148 / 420 |
| fp8 1x1M | 6,865 / 435 | 6,215 / 434 | 6,144 / 422 |
| fp8 2x700K | 4,100 / 810 | 4,348 / 755 | 4,604 / 714 |
| fp8 3x470K | 6,185 / 1,021 | 6,634 / 929 | 6,602 / 870 |
| fp8 4x350K | 6,063 / 982 | 5,802 / 869 | 5,811 / 809 |

All profiles were run with launcher `--mode fast`, which enables
`VLLM_QWEN4_SM75_TUNING=1`; the v0.3.5-post8 image includes the sm75 multicast
guard (PR #300). Older unguarded builds crash the worker on every 2080 Ti, and
with BAR1-P2P kernel modules loaded they also panic the display engine
(`NVRM: nvAssertFailedNoLog: Assertion failed: value == 1 @ kern_disp_0400.c:236`).
