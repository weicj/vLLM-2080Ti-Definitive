<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-def-title.png)

Language: English | [简体中文](README.zh-CN.md)

The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs,
including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.

This hardware-focused fork maintains the SM75 patches, launcher profiles, and
validation evidence needed to reproduce these Turing inference stacks. It is
based on upstream vLLM. Retain both the upstream license and attribution to
`github.com/weicj` when redistributing a derivative.

For usage feedback, feature requests, and community discussion, join the
[Discord community](https://discord.gg/VFqVVySdMS).

Current version **v0.3.8**. The default image is based on the official vLLM 0.34.0 image with CUDA 13.0. [Image versions and digests](PROJECT_RELEASE.env)

Starting with 0.3.x, deployments use Docker. Native builds are available in the [0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

Release history: [CHANGELOG.md](CHANGELOG.md)

## 💡 Primary GPU Architecture

The runtime targets the full NVIDIA Turing GPU family (SM75, CUDA compute
capability 7.5). Choose a tested Profile as a starting point based on VRAM
per GPU and the number of cards.

- **16 GiB per GPU** includes Tesla T10, Tesla T4, and Quadro RTX 5000. The
  supported capacities are `2x16G`, `4x16G`, and `8x16G`; see the
  [Profile guide](profiles/README.md) for model-first routes.
- **24 GiB per GPU** includes TITAN RTX, Quadro RTX 6000, and the 24 GiB Tesla T40.
  For a dual-GPU 2080 Ti 22 GiB setup, the capacity is `2x22G`; see the
  [Profile guide](profiles/README.md).

| Metric | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| Tensor parallelism | TP2 | TP2 | TP4 |
| Total CUDA cores | 8,704 | 7,168 | 14,336 |
| Total Tensor Cores | 1,088 | 896 | 1,792 |
| Theoretical dense FP16 Tensor throughput | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| Total VRAM | 44 GiB | 32 GiB | 64 GiB |
| Theoretical total VRAM bandwidth | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Theoretical aggregate Ring All-Reduce bandwidth | 100 GB/s (NVLink NV2) | 31.5 GB/s (PCIe 3.0 x16 P2P) | 63.0 GB/s (PCIe 3.0 x16 P2P) |
| Qwen3.8-27B total All-Reduce traffic per decoded token | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| Link transfer time lower bound per token | 26.2 µs | 83.2 µs | 124.8 µs |
| FP16 reduction arithmetic lower bound per token | 23 ns | 29 ns | 43 ns |
| Recommended configurations | [Profile guide](profiles/README.md) | [Profile guide](profiles/README.md) | [Profile guide](profiles/README.md) |

## 🧠 Supported Models

### <img src="docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

**v0.3.8 · 2026-12-26 · 2 × / 4 × T10 · Automatic KV**

- **2 × T10 NVFP4** · Multimodal (`text+image`) profiles remove `KV_CACHE_MIB` and use automatic KV sizing: 1 × 1M, 2 × 750K, 4 × 375K and 8 × 170K with NVFP4 KV; 1 × 900K with FP8 KV.
- **4 × T10 NVFP4** · Multimodal profiles with automatic KV: TP2 × PP2 at 4 × 1M and 8 × 512K; TP4 at 2 × 1M, 4 × 512K and 8 × 256K.
- **4 × T10 FP8** · Multimodal TP2 × PP2 at 1 × 1M and 2 × 560K; TP4 at 1 × 1M. Automatic KV replaces the previous fixed FP8 KV budgets.
- **INT4 and INT8** · INT4 profiles use automatic KV sizing with staged FlashInfer prefill. INT8 Coder393 profiles use the Humming W8A8 engine and were retested on v0.3.8: TP4 at 1 × 262K keeps its fixed 1,408 MiB KV budget, while TP2 × PP2 uses automatic KV sizing with a 31/21 layer split at 2 × 750K (requires the Humming epilogue fix in the repo Dockerfile).

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Target KV | Input | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **1 × 1,048,576** | 1 | 1,109 / 191 | 1,080 / 192 | — |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **2 × 750,000** | 2 | 1,037 / 193 | 1,002 / 192 | 363 |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **4 × 375,000** | 4 | 1,024 / 192 | 1,013 / 194 | 582 |
| 2 × T10 | NVFP4 | NVFP4 | text+image | **8 × 170,000** | 8 | 1,058 / 191 | 1,011 / 191 | 793 |
| 2 × T10 | NVFP4 | FP8 | text+image | **1 × 900,000** | 1 | 1,092 / 192 | 1,104 / 192 | — |
| 2 × T10 | INT4 (W4A8) | INT4 group32 | text+image | **1 × 1,048,576** | 1 | 2,290 / 182 | 2,473 / 183 | — |
| 2 × T10 | INT4 (W4A8) | INT4 group32 | text+image | **2 × 650,000** | 2 | 2,338 / 178 | 2,475 / 180 | 315 |
| 4 × T10 · TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | **1 × 1,048,576** | 1 | 1,280 / 109 | 1,700 / 110 | — |
| 4 × T10 · TP2 × PP2 | FP8 (W8A16) | FP8 | text+image | **2 × 560,000** | 2 | 1,337 / 110 | 1,672 / 110 | 201 |
| 4 × T10 · TP4 | FP8 (W8A16) | FP8 | text+image | **1 × 1,048,576** | 1 | 1,154 / 150 | 1,244 / 155 | — |
| 4 × T10 · TP2 × PP2 | INT8 (W8A8) | FP8 | text+image | **2 × 750,000** | 2 | 1,576 / 110 | 2,188 / 110 | 188 |
| 4 × T10 · TP4 | INT8 (W8A8) | FP8 | text+image | **1 × 262,144** | 1 | 1,278 / 151 | 1,475 / 153 | — |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **2 × 1,048,576** | 2 | 1,229 / 197 | 1,366 / 197 | 347 |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **4 × 512,000** | 4 | 1,282 / 198 | 1,354 / 201 | 572 |
| 4 × T10 · TP4 | NVFP4 | NVFP4 | text+image | **8 × 256,000** | 8 | 1,271 / 194 | 1,353 / 202 | 826 |
| 4 × T10 · TP2 × PP2 | NVFP4 | NVFP4 | text+image | **4 × 1,048,576** | 4 | 1,439 / 163 | 1,716 / 166 | 503 |
| 4 × T10 · TP2 × PP2 | NVFP4 | NVFP4 | text+image | **8 × 512,000** | 8 | 1,530 / 164 | 1,766 / 166 | 721 |

· **Runtime** · Benchmarks use Launcher fast mode and decode CUDA Graphs. NVFP4/FP8/INT4/INT8 rows use `vllm-2080ti:0.3.8-vllm0.34.0`; the repository Dockerfile applies `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` and installs the generic `vllm_sm75_wint8` backend (`docker/sm75/runtime/w_int8/`). NVFP4 uses Humming W4A16/W4A4, FP8 weights use Marlin W8A16 on SM75, INT4 uses Humming W4A8 and fused RMSNorm (the Muse fractional-Q4 `libw4a8.so` fast path), and INT8 dispatches eligible SM75 compressed-tensors W8A8 layers to the generic backend with Humming W8A8 as fallback (`VLLM_SM75_WINT8_LINEAR=auto`; set `off` to force Humming). The table rows retain the v0.3.8 Humming baseline numbers; the generic backend comparison and Muse INT4 test-image regression are in the [benchmark reference](docs/muse-glimmer-benchmarks.md#sm75-generic-w8a8w4a8-backend-comparison). [Benchmark releases, scheduler settings and provenance](docs/muse-glimmer-benchmarks.md)

· **KV and inputs** · Every v0.3.8 Muse profile accepts text and images. The Muse vision MLP is tensor-parallel sharded across TP ranks; low-memory 2 × T10 and FP8 TP4 profiles set `SKIP_MM_PROFILING=1` to avoid the multimodal profiling peak while keeping the vision tower active at inference. 2 × T10 shares 1,048,576 native positions across its concurrency lanes, so its single-stream maximum is 1 × 1M while multi-stream routes use 2 × 750K, 4 × 375K and 8 × 170K. Images are capped at 512 tokens via `MM_PROCESSOR_KWARGS`. Automatic KV allocation can overshoot its reported fit on the TP2 × PP2 pipeline (0.15–0.49 GiB per stage), and 8-stream profiles need extra CUDA-graph headroom. All TP2 × PP2 automatic-KV profiles therefore use `GPU_UTIL=0.92`, except the 8 × 512K profile which uses `0.90` and the INT8 2 × 750K profile which uses `0.91`; the 2 × T10 8 × 170K profile uses `0.93`, the FP8 TP4 1 × 1M profile uses `0.92`, the 4 × T10 TP4 NVFP4 profiles use `0.90` for DFlash2 graph-capture headroom, and the remaining automatic-KV profiles use `0.94`. INT8 TP2 × PP2 uses automatic KV with a 31/21 layer split at `GPU_UTIL=0.91`, loading 10.57/10.65 GiB per stage with a 3.18 GiB KV pool; INT8 TP4 keeps a fixed 1,408 MiB KV budget at `GPU_UTIL=0.94`. INT4 uses group32 INT4 KV for global attention and FP16 KV for sliding windows, with FlashInfer prefill staging.

· **Speculative decoding** · Every row uses its matching DFlash2 assistant with up to seven draft tokens and FP16 draft KV.

· **Throughput** · Values are prefill / decode in tok/s. 4K/128 is the median of three sequential runs; 32K/512 is one run; both are single-stream. The last column reports concurrent decode for 128 input and 8,096 output tokens per request at the profile concurrency. Tests use synthetic continuation and disabled prefix caching; scheduler settings and full methods are in the [benchmark reference](docs/muse-glimmer-benchmarks.md). [Muse-Glimmer profiles](profiles/muse15-30b/README.md)

**Model cards** · [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [Firworks FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [Coder393 INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

</details>

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>View benchmark results</summary>

| KV precision | KV placement | Message type | Decoding | Context | Benchmark concurrency | 4K/128 | 32K/512 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NVFP4 | GPU | text | AR | **1 x 368K** | 1 | 3281 / 34.6 | 4971 / 33.5 |
| NVFP4 | GPU | text | AR | **2 x 180K** | 1 | 3343 / 35.1 | 4997 / 33.9 |
| NVFP4 | GPU | text | AR | **2 x 180K** | 2 | 3808 / 69.9 | 3454 / 67.5 |
| NVFP4 | GPU | text | MTP/3 | **1 x 210K** | 1 | 3315 / 76.0 | 5034 / 50.0 |
| NVFP4 | GPU | text + image | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| FP8 | GPU | text + image | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| FP8 | host RAM | text + image | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| FP8 | host RAM | text + image | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

· **Runtime** · Tests use this repository's dedicated v0.3.6 NemoChonk runtime, with the Humming, FlashQLA, FlashInfer and FULL_AND_PIECEWISE CUDA Graph integration maintained by this fork. The 1 × 368K device-KV and 2 × 500K host-KV presets are experimental. [Test environment and provenance](profiles/nemochonk-nano/README.md)

· **KV and inputs** · The six profiles include five GPU-KV routes and one pinned host-KV route. Throughput tests use text prompts, with separate text and image quality checks.

· **Speculative decoding** · MTP/3 uses three speculative tokens with FP16 draft attention KV. AR rows use autoregressive decoding. Tests use high-acceptance synthetic continuation. Actual decode throughput depends on acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. Concurrent prefill counts all input tokens through the last first-token response. Concurrent decode reports aggregate throughput over the shared decode window. [Profiles and benchmark method](profiles/nemochonk-nano/README.md)

**Model card** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) |
| 2 x T10 16G | INT4 | **1 x 420K** | 1 | 5396 / 363 | 4237 / 356 |
| 2 x T10 16G | _NVFP4_<sup>&#42;</sup> | **1 x 208K** | 1 | 5334 / 312 | 4683 / 307 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 6739 / 364 | 5758 / 357 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 5377 / 630 | 4842 / 623 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 4591 / 790 | 4091 / 676 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup> (TP2 × PP2, MTP3 + FP8 draft) | **3 x 1M** | 3 | 4597 / 303 | 5708 / 298 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup> (TP2 × PP2, MTP3 + FP8 draft) | **4 x 800K** | 4 | 5137 / 375 | 6010 / 367 |
| 4 x T10 16G | _NVFP4_<sup>&#42;</sup> (TP2 × PP2, MTP3 + FP8 draft) | **8 x 400K** | 8 | 6212 / 613 | 6535 / 217 |
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |
| 4 x T10 16G | FP8 (TP2 × PP2, MTP3) | **1 x 1M** | 1 | 4762 / 138 | 6682 / 135 |
| 4 x T10 16G | FP8 (TP2 × PP2, MTP3) | **2 x 560K** | 2 | 6174 / 210 | 4871 / 206 |
| 4 x T10 16G | FP8 (TP2 × PP2, MTP3) | **4 x 280K** | 4 | 4962 / 380 | 4782 / 368 |
| 4 x T10 16G | FP8 (TP2 × PP2, DFlash2 incremental) | **1 x 1M** | 1 | 5964 / 300 | 7233 / 292 |
| 4 x T10 16G | FP8 (TP2 × PP2, DFlash2 incremental) | **2 x 560K** | 2 | 5856 / 518 | 4927 / 508 |

· **Test versions** · T10 DCP2 results use v0.3.5-post4. The TP2 × PP2 routes use v0.3.7-post3 with runtime image `vllm-2080ti:0.3.7-post3-vllm0.34.0` and fast-mode SM75 QSA/GDN/PCIe tuning without HC sequence parallelism (the runtime restricts HC-SP to PP1); the FP8 DFlash2 incremental routes additionally overlay with `docker/sm75/patches/qwen4/dflash2-pp2.patch`. The 2 × 2080 Ti community result uses v0.3.5-post4.

· **KV and inputs** · The \* marks NVFP4 KV paired with NVFP4 weights; the NVFP4 TP2 × PP2 routes load their MTP draft from the sibling FP8 checkpoint, while their target KV remains NVFP4. The FP8 TP2 × PP2 routes pair FP8 KV with FP8 weights; MTP uses the checkpoint's own MTP weights, while incremental DFlash2 profiles use DFlash2 n=7 with FP16 draft KV. All other routes use FP8 KV, including the NVFP4-weight DCP2 routes. All profiles enable text and image input; the TP2 × PP2 routes cap image processing at 50,176 pixels. Throughput tests use text prompts.

· **Speculative decoding** · The DCP2 routes enable DFlash2 speculative decoding (`n=7`) and use high-acceptance synthetic continuation. The TP2 × PP2 MTP routes use three draft tokens: FP8 uses the checkpoint's MTP weights with a 21/19 partition; NVFP4 weights + NVFP4 KV use the FP8 checkpoint's MTP draft with a 22/18 partition. NVFP4 MTP profiles cover 3 × 1M, 4 × 800K, and 8 × 400K (the eight-stream profile uses GPU utilization 0.95 to fit 3.2M KV tokens); FP8 MTP profiles cover 1 × 1M, 2 × 560K, and 4 × 280K (the four-stream profile uses 1,024-token chunks to keep the tuned peak spread under 3%). Incremental FP8 + FP8 KV DFlash2 profiles cover 1 × 1M and 2 × 560K and require the PP2 runtime patch; 4 × 280K DFlash2 failed KV admission, and NVFP4 + NVFP4 KV DFlash2 profiles were not promoted because the 3 × 1M candidate did not fit KV and the 2 × 1M candidate exceeded the 3% four-card memory-gap limit. MTP raises decode throughput over autoregressive decoding, and tuned kernels raise prefill throughput substantially; a 4K prompt has no cross-stage overlap with a 4,096-token chunk budget. With 2,048 or 1,024 tokens per chunk, the same prompt spans two or four chunks, and PP0 and PP1 can work on different queued chunks. Real-task decode throughput depends on draft acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. On T10, each request uses the input and output token counts in the column headers. Single-stream results use engine timings. Concurrent prefill divides total input tokens by the time from first dispatch until every request receives its first token. Concurrent decode reports aggregate throughput over the shared decode window.

· **Memory balance** · The TP2 × PP2 routes use balanced 21/19 or 22/18 decoder layer partitions; startup and peak GPU memory across the four cards stays within 3% (exact readings and KV capacities are in the Qwen4 profile README).

**Model cards** · [AutoRound INT4](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

· **Runtime** · The 2 × 2080 Ti results use v0.2.1. The 4 × T10 results use v0.3.0.

· **KV and inputs** · The 4 × T10 FP8 weight profiles at 1 × 262K and 1 × 240K use FP16 KV. The NVFP4 4 × 220K profile uses TQK8V4 KV. Other profiles use FP8 KV. The 2 × 2080 Ti and 4 × T10 1 × 240K profiles enable text and image input. Other profiles are text-only. All throughput requests use text prompts.

· **Speculative decoding** · Tests enable DFlash2 speculative decoding (`n=7`) and use high-acceptance synthetic continuation. Decode throughput in real tasks depends on draft acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. Concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [Unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **Runtime** · The experimental preset was benchmarked on v0.3.5-post2 with SM75 GDN and paged QSA optimizations enabled and Prefix Cache disabled. [Retest configuration](profiles/qwen38-flash-next/README.md)

· **KV and inputs** · The profile uses FP8 KV and enables text and image input. Throughput tests use text prompts.

· **Speculative decoding** · Tests enable DFlash2 speculative decoding (`n=7`) and use high-acceptance synthetic continuation. Decode throughput in real tasks depends on draft acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. Concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [NVIDIA NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

</details>

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>View benchmark results</summary>

| Hardware | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

· **Runtime** · Tests use v0.3.0.

· **KV and inputs** · All profiles use FP8 KV. The 2 × 176K profile on 2 × T10 is text-only. The other profiles enable text and image input and use one image per benchmark request.

· **Speculative decoding** · The table uses DFlash2 speculative decoding (`n=7`) and high-acceptance synthetic continuation. DSpark tests in the Profile guides also use high-acceptance continuation. Decode throughput in real tasks depends on draft acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. Concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2)

</details>

## 🧪 Experimental Features

### GGUF

These profiles test how much context and throughput fit on SM75 GPUs when serving Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 Coder with low-bit GGUF weights in vLLM. [Qwen3.8 Flash Next guide](profiles/qwen38-flash-next/README.md) · [DeepSeek V4.1 Flash 1017 Coder guide](profiles/deepseek-v41-flash-1017/README.md)

### Activation steering

Per-request control vectors via `vllm_xargs` for Muse-Glimmer, Qwen4Exp, and NemoChonk, with GGUF/NPY/PT vector loading, CUDA-graph-safe buffers, prefix-cache isolation, and refusal-direction fitting/capture tooling. [Activation steering guide](docs/activation-steering.md) · [Issue #335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335)

### Qwen4-35B-A3B Experimental Features

- **MoE Top-K and Token Alpha**. The Launcher lets you test different routed expert counts and optional Token Alpha calibration. [Profiles, throughput and quality results](docs/qwen4-35b-a3b-2xt10-benchmarks.md#experimental-routed-expert-count)
- **Loop mode** runs the same Qwen4 weights for three passes. The experiment measures whether this improves output quality and what it costs in throughput and KV memory. [Loop profiles and results](profiles/qwen4-35b-a3b/README.md)
- **DCP1** disables decode context sharding on four T10s to measure the trade-off between decode speed and context capacity compared with DCP2. [DCP1 profiles and results](profiles/qwen4-35b-a3b/README.md)
- **DSpine2** adds Tencent's Qwen4-35B-A3B-DSpine2-b8 draft model to the four-T10 FP8 route. On the same benchmark it accepted more Python and Chinese prose tokens per step than DFlash2, but its decode throughput remained below DFlash2; it is experimental. [DSpine2 comparison](docs/qwen4-35b-a3b-4xt10-experiments.md)

## 🚀 Build And Launch

Clone the repository.

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### Build

Run the default build from the repository root. It requires Linux x86-64, Docker, BuildKit and Buildx.

```bash
./build.sh
```

Build the dedicated NemoChonk image with `./build.sh --with-nemochonk`.

For releases with a successful image publication, GHCR provides the default image. Build locally for development checkouts and local patches.

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

To fetch the base through a Docker Hub mirror, prefix the build command with `VLLM_DOCKER_MIRROR=docker.m.daocloud.io`. The mirror must serve the selected digest. GitHub sources and Python packages use their own download locations.

### Launch

Launcher is a runtime parameter orchestrator, not only a TUI. It selects the image, KV route, speculative decoding and compatibility parameters for the selected model and profile. It also manages GPU/DP/TP/PP topology, network scope, health checks, smoke tests and service shutdown. You can launch interactively or use the non-interactive command line.

```bash
./launcher.sh
```

Interactive TTY runs now open the mouse-aware bilingual **Launcher console** by
default: model and hierarchical route-profile browsers (with a Show all toggle), GPU selection with a DP/TP/PP
layout picker, live monitor with whole-service peaks and live in-flight request
rows, concurrent chat windows, multi-instance switching
and details from the sidebar with per-instance gateways and scoped resource usage, a
System workspace for editable runtime/log/cache paths, appearance/language UI
preferences, built-in Help (detailed launcher operations guide) and About
(project/author/runtime info) pages, a Benchmark workspace for configurable
per-model thinking modes and temperature with checkbox-selected test sets,
separate body/thinking decode measurements, standard single-session 4K/128 and
32K/512 repeats, concurrent 4Kpp/4Ktg common-repeat decode when the service
allows more than one stream, a warned long-context 16K–1M 256-token
stability ladder with a full-context ceiling level,
and Code/Scientific computing/English Sci-Fi/Chinese Novel real tasks (chosen for predictable,
high-acceptance continuation) with engine-step and speculative-acceptance
annotations, a results bar chart with a lower left-to-right prefill/decode bar panel and a
detailed text report, update and JIT cache management
(delete/clear/bind/reuse by SHA),
startup update auto-checks with release
notes, eleven color themes (default `dark`, plus an ANSI-only `tty` palette), and complete keyboard-only
navigation. The console launches services with live metrics enabled
(`DISABLE_LOG_STATS=0`) so speed indicators work; turn it off in Settings → Service for
benchmark-matched runs. Use `./launcher.sh --classic` for the numbered classic
menu below, or `./launcher.sh --console` to force the console from scripts.

[Launcher console](docs/launcher-console.md) · [Classic interactive guide](docs/interactive-launch.md) · [Non-interactive launch](docs/non-interactive-launch.md) · [CLI monitor](docs/launcher-monitor.md)

![Launcher Console home workspace](docs/assets/launcher-console-home.png)

Simulated **Monitor** workspace preview of four concurrent Muse NVFP4 streams (illustrative speeds, not a benchmark capture):

![Simulated Launcher Console Monitor workspace with four concurrent decodes](docs/assets/launcher-console-monitor.png)

Press `M` in the classic menu, or run `./launcher.sh --monitor`, to open the
read-only CLI monitor. It shows each running route's live prefill/decode
throughput, recent completed requests reconstructed from `/metrics` counter
deltas, filled multi-row decode/prefill waveforms, per-slot context progress
bars with p/d speeds, KV/prefix cache statistics and latency telemetry. Start the
service with `DISABLE_LOG_STATS=0` (or
`--set DISABLE_LOG_STATS=0`) to expose live metrics.

To launch Muse NVFP4 on two T10s without the interactive menu, pass the checkpoint, profile and GPU topology in one command.

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 MODE=fast \
NON_INTERACTIVE=1 ./launcher.sh
```

### Update

`./update.sh` fast-forwards the tracking branch of a Git checkout or checks for a stable 0.3.x release for an archive installation. It preserves local caches, virtual environments, logs and `profiles/local`. `./update.sh --check [--json]` reports local/remote versions, Git state and GitHub release name/notes/URL without updating; `--yes`, `--build`, `--no-build` and `--help` support non-interactive use. The console checks once at startup by default (toggle with `A` in System → Update), shows release notes before asking to update, and runs the same flow with streamed logs. Run `./build.sh --with-nemochonk` after updating when NemoChonk is needed. Pull the matching GHCR image again when using GHCR.

## 🧭 Profiles

The [Profile Guide](profiles/README.md) explains the layout and route fields.

Qwen and Muse models with multiple weight variants use `profiles/<hardware>/<model>/<weight>/`.
The launcher selects the startup mode and defaults to `MODE=fast`. The launcher or profile can also set the mode explicitly.

Available modes:

- `normal`: stable daily deployment mode.
- `fast`: higher-performance mode for validated routes; this is the default mode.
- `aggressive`: highest-performance mode with increased quality risk.
- `safe`: conservative fallback for troubleshooting and compatibility.

The profile selects only route parameters. The launcher owns GPU selection,
port, target and draft model paths, chat template, and reasoning defaults.

## 🛠️ Hardware Target

- Two RTX 2080 Ti 22 GB GPUs connected by NVLink
- Two 16 GiB Tesla T10 GPUs over PCIe (TP=2 profiles)
- Four 16 GiB Tesla T10 GPUs over PCIe (TP=4 profiles)
- Eight 16 GiB Tesla T10 GPUs over PCIe (TP=8 profiles)
- NVIDIA Turing / SM75, with validated tensor parallel sizes 2, 4 and 8

Other Turing cards need independent validation for VRAM capacity, PCIe/NVLink
topology, model head dimensions, KV-cache dtype, and CUDA Graph behavior.

## ❓ Hardware Q&A

**What GPU interconnect is required?**

NVLink is recommended. PCIe P2P is the baseline requirement, but narrow PCIe
links without NVLink are not a proven substitute for the validated topology.
Confirm P2P and benchmark the actual host topology before treating it as a
deployment route.

**Does the host need a strong CPU or a lot of RAM?**

A high-end CPU is not required, but modern single-core performance and low
platform latency matter. More RAM mainly helps builds, downloads, and compile
cache. Very old CPU platforms can lower decode throughput even when the GPUs
are unchanged.

**Can 11 GB and 22 GB Turing cards be mixed?**

Not for the documented 27B/35B TP=2 routes. Tensor parallelism is effectively
limited by the smaller rank. Better alternatives are paired high-VRAM TU102
cards, such as TITAN RTX, Quadro RTX 6000, or Quadro RTX 8000, with NVLink or
confirmed PCIe P2P and a separate profile validation.

**Which CUDA and PyTorch versions apply?**

Serving requires Python 3, the NVIDIA Container Toolkit and a compatible driver. The default image ships PyTorch 2.14.0 with CUDA 13.0. The NemoChonk image ships PyTorch 2.14.0 with CUDA 13.2. Each profile guide identifies the runtime used for its benchmarks.

**What other hardware risks matter?**

Cooling, stable power delivery, and enough SSD capacity for weights and compile
caches. Thermal throttling can look like a software performance regression,
particularly during long prefill and repeated CUDA Graph/AOT compilation.

## 🔗 Related Project

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox): companion
  toolbox for dual-2080-Ti model routes, benchmark summaries, model notes, and
  operational guidance. This repository focuses on the patched vLLM runtime.

## 🙏 Credits And Upstream Projects

This repository is a hardware-focused fork of
vLLM, licensed under Apache-2.0. It provides SM75 runtime patches, launch
profiles, and validation notes. [Upstream vLLM](https://github.com/vllm-project/vllm)

Acceleration components used or integrated by this runtime include:

- [vLLM](https://github.com/vllm-project/vllm): base inference engine and
  serving stack.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): attention,
  sampling, and quantized kernel paths used by vLLM.
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA): upstream Gated
  DeltaNet / Qwen hybrid linear-attention implementation.
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75):
  SM70/SM75 adaptation used by the validated Qwen prefill route.
- TurboQuant, Marlin, CUTLASS, Triton, and related vLLM kernels.

Inkling 2 Mini support backports the upstream model implementation and uses
the SM75 port by lvb-s. [Upstream implementation](https://github.com/vllm-project/vllm/pull/69028) ·
[Community SM75 port](https://github.com/lvb-s/vllm-inkling-sm75)

Upstream updates are re-evaluated within the SM75-specific scope of this fork.
