<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-def-title.png)

Language: English | [简体中文](README.zh-CN.md)

The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs,
including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.

This hardware-focused fork maintains the SM75 patches, launcher profiles, and
validation evidence needed to reproduce these Turing inference stacks. It is
based on upstream vLLM; retain the upstream license and attribution to
`github.com/weicj` in derivatives.

[Discord community](https://discord.gg/VFqVVySdMS) · Latest version **v0.3.8**
(default image: official vLLM 0.34.0 base, CUDA 13.0;
[versions and digests](PROJECT_RELEASE.env)) · [CHANGELOG](CHANGELOG.md).
0.3.x deployments use Docker; native builds remain in the
[0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

## 💡 Primary GPU Architecture

Targets NVIDIA Turing (SM75, compute capability 7.5) with validated TP sizes 2, 4
and 8.

- **16 GiB per GPU** (Tesla T10/T4, Quadro RTX 5000): `2x16G`, `4x16G`, `8x16G`.
- **24 GiB per GPU** (TITAN RTX, Quadro RTX 6000, 24 GiB Tesla T40), plus 22 GiB
  modded 2080 Ti cards: dual 2080 Ti is `2x22G`; quad 2080 Ti is `4x22G` (TP4
  across two NVLink islands, requiring BAR1 P2P kernel modules and
  `NCCL_P2P_LEVEL=SYS`).
- Pick a tested route in the [Profile guide](profiles/README.md).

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

<details>
<summary>Benchmarks</summary>

#### INT4 (W4A8)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | INT4 group32 | **1M** | 1 | 2,401 / 180 | 2,484 / 179 | — |
| 2 × T10 | TP2 | INT4 group32 | **2 × 650K** | 2 | 2,338 / 178 | 2,475 / 180 | 315 |
| 2 × T10 | TP2 | FP8 | **2 × 262K** | 2 | 2,297 / 198 | 2,418 / 199 | 349 |

#### NVFP4

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | NVFP4 | **1M** | 1 | 1,109 / 191 | 1,080 / 192 | — |
| 2 × T10 | TP2 | NVFP4 | **2 × 750K** | 2 | 1,037 / 193 | 1,002 / 192 | 363 |
| 2 × T10 | TP2 | NVFP4 | **4 × 375K** | 4 | 1,024 / 192 | 1,013 / 194 | 582 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,058 / 191 | 1,011 / 191 | 793 |
| 2 × T10 | TP2 | FP8 | **1 × 900K** | 1 | 1,311 / 192 | 1,311 / 196 | — |
| 4 × T10 | TP4 | NVFP4 | **2 × 1M** | 2 | 1,229 / 197 | 1,366 / 197 | 347 |
| 4 × T10 | TP4 | NVFP4 | **4 × 512K** | 4 | 1,282 / 198 | 1,354 / 201 | 572 |
| 4 × T10 | TP4 | NVFP4 | **8 × 256K** | 8 | 1,271 / 194 | 1,353 / 202 | 826 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **4 × 1M** | 4 | 1,439 / 163 | 1,716 / 166 | 503 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **8 × 512K** | 8 | 1,530 / 164 | 1,766 / 166 | 721 |

#### FP8 (W8A16)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **1M** | 1 | 1,280 / 109 | 1,700 / 110 | — |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 560K** | 2 | 1,337 / 110 | 1,672 / 110 | 201 |
| 4 × T10 | TP4 | FP8 | **1M** | 1 | 1,154 / 150 | 1,244 / 155 | — |

#### INT8 (W8A8)

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 750K** | 2 | 1,576 / 110 | 2,188 / 110 | 188 |
| 4 × T10 | TP4 | FP8 | **1 × 262K** | 1 | 1,287 / 152 | 1,428 / 154 | — |

· **Runtime** · `vllm-2080ti:0.3.8-vllm0.34.0`, Launcher fast mode and decode CUDA Graphs.

· **KV and inputs** · KV precision is shown per row. All profiles accept text+image and use the checkpoint's default image tokenization.

· **Speculative decoding** · Every row uses DFlash2 (n=7) with FP16 draft KV. Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario. 4K/128 is the median of three sequential runs; 32K/512 is one run; both are single-stream. Tests disable prefix caching. The final column reports N-way concurrent decode for 128 input / 8,096 output per request at profile concurrency.

**Model cards** · [Meta NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [Meta INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [Firworks FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · [Coder393 INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8) · [Profiles & methods](profiles/muse15-30b/README.md)

</details>

**v0.3.8 highlights:**

- **Self-developed SM75 W4A8 kernel:** local `w4a8.cu` / `libw4a8.so` path plus the model-agnostic `sm75_wint8` operator; against v0.3.7-post3, 2 × T10 Muse INT4 prefill rises 1,349 → 2,290 tok/s at 4K/128 (1.70×) and 1,267 → 2,473 tok/s at 32K/512 (1.95×), with 32K/512 decode 98 → 183 tok/s (1.87×) and 4K/128 decode 158 → 182 tok/s.
- **Long-context prefill:** segmented FlashInfer prefill lifts 2 × T10 INT4 1 × 1M 128K/16 cold prefill from 175.3 to **1,712.1 tok/s (9.77×)**, and 256K/16 reaches 1,225.2 tok/s.
- **Automatic KV sizing:** replaces fixed `KV_CACHE_MIB` and raises per-stream 2 × T10 context: NVFP4 single 600K → 1M (1.75×) and dual 2 × 260K → 2 × 750K (2.88×), INT4 single 900K → 1M (1.17×) and dual 2 × 360K → 2 × 650K (1.81×), FP8 KV single 320K → 900K (2.81×); 3.1–3.4 GiB KV pool, with startup tokens INT4 1 × 1M 1,561,356, 2 × 650K 1,381,687 and FP8 KV 2 × 262K 873,434.
- **DFlash prefetch:** opt-in exact `seq_lens` prefetch adds +20.5% at 4K/128 and +25.1% at 32K/512 in A/B (`VLLM_DFLASH_PREP_SEQ_LENS=1`, off by default; adapted from @lepoulet1).
- **Image tokenization:** all routes raise the per-image limit from 512 to the checkpoint default 4,096 tokens, substantially improving visual recognition accuracy.
- **Vision MLP sharding:** TP2 cuts 2 × T10 per-GPU model loading by 1.41 GiB (−11.7%), from 12.09 to 10.68 GiB; TP4 cuts 4 × T10 FP8 loading from 12.68 to 10.58 GiB.

See [Muse benchmarks](docs/muse-glimmer-benchmarks.md) for details.

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>Benchmarks</summary>

| KV precision | KV placement | Decoding | Context | Benchmark concurrency | 4K/128 | 32K/512 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NVFP4 | GPU | AR | **1 x 368K**\* | 1 | 3281 / 34.6 | 4971 / 33.5 |
| NVFP4 | GPU | AR | **2 x 180K**\* | 1 | 3343 / 35.1 | 4997 / 33.9 |
| NVFP4 | GPU | AR | **2 x 180K**\* | 2 | 3808 / 69.9 | 3454 / 67.5 |
| NVFP4 | GPU | MTP/3 | **1 x 210K**\* | 1 | 3315 / 76.0 | 5034 / 50.0 |
| NVFP4 | GPU | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| FP8 | GPU | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| FP8 | host RAM | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| FP8 | host RAM | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

\* Text-only profile; all other profiles support text+image.

· **Runtime** · v0.3.6 runtime with Humming, FlashQLA, FlashInfer and FULL_AND_PIECEWISE CUDA Graphs.

· **KV and inputs** · Six profiles cover five GPU-KV routes and one pinned host-KV route; throughput tests use text prompts.

· **Speculative decoding** · MTP/3 uses three speculative tokens with FP16 draft attention KV; AR rows are autoregressive. Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario. Each request uses the 4K/128 or 32K/512 input/output counts in the headers. Concurrent prefill counts all input tokens through the last first-token response; concurrent decode reports aggregate throughput over the shared decode window.

**Model card** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Profile & methods](profiles/nemochonk-nano/README.md)

</details>

**v0.3.8 highlights:**

- **Staged sparse-MQA prefill:** raises 4 × T10 116,972-token NVFP4 prefill from 2,105 to **3,392 tok/s (+61.1%)**.
- **Long FP8 context:** raises 46,803-token FP8 prefill from 2,272 to **4,738 tok/s (+108.5%)**.
- **2 × 180K budget:** with Prefix Cache enabled, 608 MiB per GPU reports 366,625 KV tokens (up from 347,852 at 576 MiB).
- **Experimental 1 × 368K budget:** 640 MiB per GPU reports 406,309 KV tokens.
- **Host-KV fixes:** host-KV CUDA graph capture and output variation are fixed (#341, #342).

See [NemoChonk profiles](profiles/nemochonk-nano/README.md) for details.

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>Benchmarks</summary>

#### INT4

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 x T10 16G | TP2 | FP8 | DFlash2 (n=7) | **1 x 420K** | 1 | 5396 / 363 | 4237 / 356 |

#### NVFP4

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | FP8 | DFlash2 (n=7) | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 1M** | 1 | [6199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR29) |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **2 x 524K** | 2 | [6509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR31) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [9502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) | [7978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) | [6168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 950K** | 2 | [3907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) | [4676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 650K** | 3 | [5438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) | [5433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 490K** | 4 | [5937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) | [5825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) |
| 2 x T10 16G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 208K** | 1 | 5334 / 312 | 4683 / 307 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | 6739 / 364 | 5758 / 357 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 524K** | 2 | 5377 / 630 | 4842 / 623 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **4 x 262K** | 4 | 4591 / 790 | 4091 / 676 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **3 x 1M** | 3 | 4597 / 303 | 5708 / 298 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **4 x 800K** | 4 | 5137 / 375 | 6010 / 367 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **8 x 400K** | 8 | 6212 / 613 | 6535 / 217 |

#### FP8

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [6886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) | [6148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) | [6144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 700K** | 2 | [4100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) | [4604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 470K** | 3 | [6185 / 1021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) | [6602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 350K** | 4 | [6063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) | [5811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **1 x 1M** | 1 | 4762 / 138 | 6682 / 135 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **2 x 560K** | 2 | 6174 / 210 | 4871 / 206 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **4 x 280K** | 4 | 4962 / 380 | 4782 / 368 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) incremental | **1 x 1M** | 1 | 5964 / 300 | 7233 / 292 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) incremental | **2 x 560K** | 2 | 5856 / 518 | 4927 / 508 |

· **Test versions** · v0.3.5-post4 for 2 × 2080 Ti and T10 DCP2; v0.3.7-post3 for TP2 × PP2; 4 × 2080 Ti and 2 × 2080 Ti NVFP4-KV rows are contributor reference measurements from [@JohnieBraaf](https://github.com/JohnieBraaf) in [PR #302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302) on v0.3.5-post8, not independently re-measured. FP8 DFlash2 routes also apply `docker/sm75/patches/qwen4/dflash2-pp2.patch`.

· **KV and inputs** · All profiles accept text+image (TP2 × PP2 caps images at 50,176 pixels; NVFP4-KV routes keep the launcher's four-image prompt limit); throughput tests use text prompts. 4 × 2080 Ti routes require BAR1 P2P kernel modules and `NCCL_P2P_LEVEL=SYS`.

· **Speculative decoding** · MTP/3 uses three draft tokens; DFlash2 uses n=7 (incremental routes require the PP2 patch above). Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario. On T10, each request uses the header input/output counts, and single-stream results use engine timings. Concurrent prefill divides total input tokens by the time from first dispatch until every request receives its first token; concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [AutoRound INT4](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Profile & methods](profiles/qwen4-35b-a3b/README.md)

</details>

**v0.3.8 highlights:** Adds experimental DSpine2 draft support with a 131,072-token single-stream route.

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>Benchmarks</summary>

#### NVFP4

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 4 | 1585 / 797 | 1540 / 711 |

#### FP8

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | TP4 | **1 x 262K**\* | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | TP4 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | TP4 | **2 x 220K**\* | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | TP4 | **2 x 220K**\* | 2 | 1670 / 385 | 1487 / 355 |

\* Text-only profile; all other rows support text+image.

· **Runtime** · v0.2.1 (2 × 2080 Ti), v0.3.0 (4 × T10).

· **KV and inputs** · KV is FP16 on 4 × T10 FP8 1 × 262K/240K, TQK8V4 on 4 × T10 NVFP4, and FP8 elsewhere. Throughput tests use text prompts.

· **Speculative decoding** · Tests use DFlash2 (n=7). Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [Unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) · [Qwen FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) · [Profile & methods](profiles/qwen38-27b/README.md)

</details>

**v0.3.8 highlights:**

- No model-specific runtime or profile changes; the rows above are carried forward unchanged.

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>Benchmarks</summary>

#### NVFP4

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | TP8 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | TP8 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **Runtime** · Experimental v0.3.5-post2 route with SM75 GDN and paged QSA optimizations enabled and Prefix Cache disabled.

· **KV and inputs** · FP8 KV; text+image input; throughput tests use text prompts.

· **Speculative decoding** · Tests use DFlash2 (n=7). Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [NVIDIA NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · [DFlash2 draft](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6) · [Profile & methods](profiles/qwen38-flash-next/README.md)

</details>

**v0.3.8 highlights:**

- No model-specific runtime or profile changes in v0.3.8; the experimental rows above are carried forward unchanged.

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>Benchmarks</summary>

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | TP2 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | TP2 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | TP2 | **2 x 176K**\* | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | TP4 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | TP4 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | TP4 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

\* Text-only profile; all other profiles support text+image and benchmark with one image per request.

· **Runtime** · v0.3.0.

· **KV and inputs** · All profiles use FP8 KV; multimodal benchmark requests include one image per request.

· **Speculative decoding** · Tests use DFlash2 (n=7). DSpark tests in the profile guides also use high-acceptance continuation. Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

**Model cards** · [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash2 BF16 draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [Profile & methods](profiles/inkling-2-mini/README.md)

</details>

**v0.3.8 highlights:**

- `INKLING_PREFIX_TILE` is now a validated route key (`VLLM_INKLING_PREFIX_TILE`, default `16384`) for full-attention prefix prefill.
- The Launcher and Nemo override patch forward the same value, and no throughput change is claimed for unchanged profiles.

## 🧪 Experimental Features

- **GGUF** — low-bit Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 Coder routes: [Qwen guide](profiles/qwen38-flash-next/README.md) · [DeepSeek guide](profiles/deepseek-v41-flash-1017/README.md).
- **Activation steering** — per-request control vectors via `vllm_xargs` for Muse-Glimmer, Qwen4Exp and NemoChonk: [guide](docs/activation-steering.md) · [issue #335](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/335).
- **SWA next-turn prefix retention** — opt-in reuse of sliding-window KV tails across conversation turns, adapted from lepoulet1's SM75 fork: [guide](docs/non-interactive-launch.md#swa-next-turn-prefix-retention).
- **Qwen4-35B-A3B** — MoE Top-K / Token Alpha ([results](docs/qwen4-35b-a3b-2xt10-benchmarks.md#experimental-routed-expert-count)), loop mode, DCP1 and DSpine2 draft: [profiles](profiles/qwen4-35b-a3b/README.md) · [experiments](docs/qwen4-35b-a3b-4xt10-experiments.md).

## 🚀 Build And Launch

Clone the repository.

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### Build

Requires Linux x86-64, Docker, BuildKit and Buildx.

```bash
./build.sh
```

For NemoChonk, run `./build.sh --with-nemochonk`. Pull the GHCR image for
published releases, or build locally for local patches.

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

For a Docker Hub mirror of the base image, prefix the build with
`VLLM_DOCKER_MIRROR=docker.m.daocloud.io`.

### Launch

Launcher selects the image and route, manages GPU/DP/TP/PP topology, health
checks, smoke tests and shutdown, and runs interactively or non-interactively.

```bash
./launcher.sh
```

Interactive TTY runs open the bilingual, mouse-aware **Launcher console**:
profile browser, GPU/layout picker, live monitor, concurrent chat, benchmark
workspace, update/JIT cache tools, settings, eleven themes and built-in help.
Use `./launcher.sh --classic` for the numbered menu or `./launcher.sh --console`
to force the console from scripts. See the [Launcher console guide](docs/launcher-console.md) · [classic guide](docs/interactive-launch.md) · [non-interactive launch](docs/non-interactive-launch.md).

![Launcher Console home workspace](docs/assets/launcher-console-home.png)

**Monitor** workspace preview: four concurrent Muse NVFP4 streams (simulated speeds):

![Launcher Console Monitor workspace with four concurrent decodes](docs/assets/launcher-console-monitor.png)

Run `./launcher.sh --monitor` for the read-only CLI monitor; start services with `DISABLE_LOG_STATS=0` to expose live metrics. [CLI monitor guide](docs/launcher-monitor.md)

Non-interactive Muse NVFP4 launch on two T10s:

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 MODE=fast \
NON_INTERACTIVE=1 ./launcher.sh
```

### Update

`./update.sh` updates Git checkouts and 0.3.x archives while keeping caches,
virtual environments, logs and `profiles/local`. `--check [--json]` reports
status without updating; `--yes`, `--build`, `--no-build` and `--help` support
scripts. The console auto-checks at startup. Rebuild with
`./build.sh --with-nemochonk` when using NemoChonk, or pull the matching GHCR
image when using GHCR.

## 🧭 Profiles

See the [Profile guide](profiles/README.md) for layout and route fields.
Multi-weight Qwen and Muse models use `profiles/<hardware>/<model>/<weight>/`.

Modes: `normal` (stable daily), `fast` (default, tuned), `aggressive` (fastest,
higher quality risk) and `safe` (conservative fallback). Profiles select route
parameters only; the launcher owns GPU selection, port, model paths, chat
template and reasoning defaults.

## ❓ Q&A

<details>
<summary>Why do benchmark speeds use high-draft-acceptance synthetic continuation?</summary>

Profile numbers use continuous repetition with high draft acceptance to
establish a reproducible, apples-to-apples throughput ceiling across models,
quantizations and activation paths. Real-task throughput varies widely with
prompt style, output format and task difficulty — even the same requirement can
produce very different draft acceptance in English and Chinese — so this fixed
synthetic baseline isolates the runtime's full-draft throughput.

Profile numbers are measured with shipped production configurations — MTP
`k=3–4` or DFlash2 `n=7` where applicable, plus the documented KV and activation
settings — not benchmark-gaming setups such as widening MTP to width 16 or using
other low-verification-cost non-production settings.

To see how real workloads sit relative to that synthetic ceiling, use the
[Launcher benchmark workspace](docs/launcher-console.md#benchmark), which runs
code, scientific computing, English sci-fi and Chinese prose tasks.

</details>

<details>
<summary>Why does DFlash2 use n=7 while MTP uses only k=3?</summary>

Use **MTP `k=3–4`** where native MTP is available and **DFlash2 `n=7`** (`b=8`:
one anchor plus seven candidates) where a DFlash2 draft is shipped. Shipped
routes follow these defaults: Qwen4 TP2 × PP2 and NemoChonk use MTP/3,
Qwen3.8-27B uses MTP/3 or MTP/4, and DFlash2 routes use `n=7`.

The depths differ because the draft mechanisms differ. MTP drafts tokens
sequentially, so each extra token adds another draft/verify step and acceptance
plateaus at `k=3–4`. DFlash2 verifies a block of candidate positions in
parallel; its selector/Markov-style design keeps the marginal cost of extra
candidates relatively flat, so lowering `n` rarely gives a perceptible speedup
and usually reduces real-task throughput. Accordingly, `DFlash2 n=7` is the
model-native block width, not a benchmark-only setting: both the Qwen4 and
Qwen3.8 draft checkpoints declare `block_size: 8`, matching the official
[DFlash2](https://inco.ai/blog/dflash2/) and Qwen3.8 vLLM guidance of seven
candidates per block. The two settings also count different things: MTP `k`
counts sequential draft tokens per step, while DFlash2 `n` counts candidates in
a parallel verified block (`block_size = n + 1`). The depths look different
because they describe different trade-offs, not inconsistent tuning.

Measured depth sweeps across `n=1 / 3 / 5 / 7` bear this out:

- **Qwen4 FP8 (4 × T10), Python decode:** `80.4 → 140.5 → 155.9 → 193.1 tok/s`
- **Qwen4 FP8 (4 × T10), Chinese prose:** `59.6 → 65.7 → 61.6 → 64.7 tok/s`
  (`n=3` saturates; `n=7` remains near peak)
- **Qwen3.8 FP8 (1 × 170HX), 32K/512 synthetic decode:**
  `70.0 → 132.5 → 198.2 → 261.3 tok/s`

See the [speculative decoding reference](docs/speculative-decoding.md) for the
full depth sweeps, tables and chart.

</details>

<details>
<summary>How do weight, KV and activation precision trade off quality and speed?</summary>

For comparable implementations and calibration, quality generally follows
**FP16 > FP8 > INT8 > NVFP4 > INT4**, while higher precision demands more VRAM,
memory bandwidth and compute.

- **Weights and activations:** INT8-activation paths (`W4A8`/`W8A8`) use Turing
  integer acceleration for substantially faster prefill, but typically trail
  FP16-activation paths (`NVFP4 W4A16`, `FP8 W8A16`, `INT8 W8A16`) in output
  quality; the exact gap depends on the checkpoint, calibration data, quantizer
  and task. Prefer `W4A16` or `W8A16` for quality-sensitive work, and use a
  model-native `W4A8`/`W8A8` route (such as `Muse INT4`) when throughput takes
  priority and quality fits the task.
- **KV cache:** **FP8 KV** is the recommended default for quality/speed balance.
  For context- or capacity-constrained workloads, **NVFP4 KV** or **INT4 KV** is
  available where supported (Qwen4 NVFP4 KV, Muse INT4 KV).
- **Quality evaluation:** KLD and PPL results depend on the reference model,
  checkpoint, quantizer and evaluation set. Refer to the
  [public Qwen3.8-27B NVFP4/INT4 quality and speed comparison](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/192)
  and each model or quantization card for published measurements.

</details>

<details>
<summary>Which Turing GPUs can use the repository profiles?</summary>

The repository targets multi-GPU Turing systems with two or more cards of at
least 16 GB each, matched to the profile's memory tier and TP/PP topology:

- **`Nx16G` profiles:** Tesla T10/T4, Quadro RTX 6000 and other 16 GB+ Turing
  cards.
- **`2x22G` profiles:** 2080 Ti 22 GB, TITAN RTX and RTX 8000 (which can also
  run `2x16G` profiles when capacity fits).

On non-reference cards, run a smoke test and a short benchmark before
deployment.

</details>

<details>
<summary>What GPU interconnect is required?</summary>

**PCIe P2P** is the supported baseline, and **NVLink** is recommended for the
best prefill, multi-stream and high-concurrency throughput.

Before selecting a profile, verify that P2P is active on your host and benchmark
the actual topology. If the machine has neither PCIe P2P nor NVLink, see the
next answer.

</details>

<details>
<summary>Can I run without PCIe P2P or NVLink, and what is the performance cost?</summary>

Yes. The runtime adapts GPU-to-GPU communication to the best path available on
the host.

On modern CPU platforms, low-concurrency decode with or without a direct GPU
link is usually within measurement noise. Full-speed PCIe P2P or NVLink still
pays off under heavier traffic — prefill, large-batch or high-concurrency
serving and multi-instance workloads benefit noticeably, and direct links reduce
host CPU overhead.

Achievable throughput depends on host topology, so smoke-test and benchmark the
actual link before production deployment.

</details>

<details>
<summary>What CPU and system RAM are required?</summary>

Host requirements are modest for standard models, while newer N-gram/PLE
architectures (Qwen4, DeepSeek) should have **at least 32 GB of system RAM**.

- **CPU:** Modern single-core performance and low platform latency matter most,
  as they affect scheduling and prefill.
- **General RAM:** Extra host memory mainly helps builds, downloads and compile
  caches.
- **Model-dependent RAM (N-gram/PLE):** Models such as Qwen4 and DeepSeek keep
  N-gram lookup data in host memory; keeping as much of that data in RAM as
  possible gives the best performance. The direct-SSD read path lowers the RAM
  requirement significantly, but the lookup table still needs a RAM cache
  region, so 32 GB+ is recommended. DDR3 or newer is sufficient — memory
  generation is not the primary bottleneck, though faster memory helps lookup
  and scheduling latency.

</details>

<details>
<summary>Can 11 GB and 22 GB cards be mixed?</summary>

No for the documented 27B/35B TP=2 routes. Tensor parallelism requires matched
cards and is bounded by the smaller rank, so use paired high-VRAM TU102 cards.

</details>

<details>
<summary>Which CUDA and PyTorch versions are needed?</summary>

The host needs **Python 3**, **NVIDIA Container Toolkit** and a compatible
NVIDIA driver. PyTorch and CUDA versions are provided by the container image:

- **Default image:** PyTorch 2.14.0 with CUDA 13.0
- **NemoChonk image:** PyTorch 2.14.0 with CUDA 13.2

</details>

<details>
<summary>What about thermals and storage?</summary>

Maintain stable cooling and power delivery for sustained multi-GPU loads, and
reserve enough SSD space for model weights and compile caches.

</details>

## 🔗 Related Project

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox) — companion
  routes, benchmark summaries and operational notes.

## 🙏 Credits And Upstream Projects

This repository is a hardware-focused fork of [vLLM](https://github.com/vllm-project/vllm)
under Apache-2.0. It integrates [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA),
[weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75),
TurboQuant, Marlin, CUTLASS, Triton and related vLLM kernels.

Inkling 2 Mini support backports the
[upstream implementation](https://github.com/vllm-project/vllm/pull/69028) and
uses the [lvb-s SM75 port](https://github.com/lvb-s/vllm-inkling-sm75).
