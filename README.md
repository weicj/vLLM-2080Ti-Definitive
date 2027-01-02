<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-def-title.png)

Language: English | [简体中文](README.zh-CN.md)

The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs, including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.
This hardware-focused fork maintains the SM75 patches, launcher profiles, and validation evidence needed to reproduce these Turing inference stacks.

Stable: [v0.3.10](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.10) ([CHANGELOG](CHANGELOG.md)) | Dev: [v0.3.11-dev158](https://github.com/weicj/vLLM-2080Ti-Definitive/tree/dev)

Current releases use Docker. Default image: official vLLM 0.34.0 base, CUDA 13.0 ([release metadata and digests](PROJECT_RELEASE.env)).

It is based on upstream vLLM; retain the upstream license and attribution to `github.com/weicj` in derivatives.
[Join Discord community](https://discord.gg/VFqVVySdMS).

## 💡 Primary GPU Architecture

Targets NVIDIA Turing (SM75, compute capability 7.5) with validated TP sizes 2, 4
and 8.

- **16 GiB per GPU** (Tesla T10/T4, Quadro RTX 5000): `2x16G`, `4x16G`, `8x16G`.
- **24 GiB per GPU** (TITAN RTX, Quadro RTX 6000, 24 GiB Tesla T40), plus 22 GiB
  modded 2080 Ti cards: dual 2080 Ti is `2x22G`; quad 2080 Ti is `4x22G` (TP4
  across two NVLink islands, requiring BAR1 P2P kernel modules and
  `NCCL_P2P_LEVEL=SYS`).

## 🧠 Supported Models

Detailed model cards and test methods are in the [Profile guide](profiles/README.md).

### <img src="docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

Version **0.3.11** provides four quality tiers. On 2 × T10 with INT4 weights, the reference real-task body decode speeds are (2 × 350K FP8 KV, DFlash2 speculative decoding (n=7), FP16 draft KV, greedy single request, median of 3 runs):

| Task | Quality | Normal | Fast | Aggressive |
| --- | ---: | ---: | ---: | ---: |
| Code | 171.73 tok/s | 190.61 tok/s | 201.45 tok/s | 222.09 tok/s |
| Scientific computing | 174.14 tok/s | 193.66 tok/s | 204.80 tok/s | 211.93 tok/s |
| English Sci-Fi | 72.96 tok/s | 80.88 tok/s | 85.54 tok/s | 92.38 tok/s |
| Chinese Novel | 43.06 tok/s | 47.89 tok/s | 50.60 tok/s | 54.18 tok/s |
| Step time | 38.34 ms | 34.50 ms | 32.63 ms | 30.83 ms |
| Average speedup | 1.00× | 1.11× | 1.17× | 1.26× |

See the [Muse-Glimmer 1.5 30B profile guide](profiles/muse15-30b/README.md) for details.

<details>
<summary>Preset configurations</summary>

#### INT4(W4A8)-Aggressive

All three tuning switches (W4A8 output-gate merge, DFlash plan-ahead, and
Triton non-causal split-K) on the existing 2 × 350K / 3 × 220K FP8-KV routes,
plus 4 × 350K / 8 × 170K NVFP4-KV variants for higher concurrency: about
+22–30% decode; greedy trajectories may differ on open-ended tasks, and
NVFP4 KV trades KV precision and prefill throughput for concurrency.

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 350K** | 2 | 2,132 / 256 | 2,270 / 257 | 442 |
| 2 × T10 | TP2 | FP8 | **3 × 220K** | 3 | 2,306 / 257 | 2,297 / 259 | 453 |
| 2 × T10 | TP2 | NVFP4 | **4 × 350K** | 4 | 1,171 / 225 | 568 / 162 | 563 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,160 / 225 | 571 / 161 | 875 |

#### INT4(W4A8)-Fast

W4A8 output-gate merge + DFlash plan-ahead (split-K off): the 2 × 350K FP8-KV
profile keeps outputs byte-identical to baseline with about +17–20% decode;
4 × 350K / 8 × 170K NVFP4-KV variants support higher concurrency and trade KV
precision and prefill throughput. Extra consumed memory is +0.50 GiB/GPU.

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 350K** | 2 | 2,288 / 240 | 2,269 / 243 | 428 |
| 2 × T10 | TP2 | NVFP4 | **4 × 350K** | 4 | 1,197 / 214 | 571 / 156 | 550 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,154 / 214 | 570 / 156 | 859 |

#### INT4(W4A8)-Normal

Default INT4 tier: DFlash plan-ahead only; preserves every existing context
budget and keeps outputs byte-identical. About +11–14% decode.

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | INT4 group32 | **1M** | 1 | 2,549 / 227 | 2,293 / 186 | — |
| 2 × T10 | TP2 | INT4 group32 | **2 × 500K** | 2 | 2,556 / 222 | 2,297 / 183 | 343 |
| 2 × T10 | TP2 | FP8 | **2 × 400K** | 2 | 2,584 / 231 | 2,293 / 205 | 377 |
| 2 × T10 | TP2 | INT4 group32 | **4 × 220K** | 4 | 2,551 / 228 | 2,288 / 179 | 459 |
| 2 × 2080Ti 22G | TP2 | INT4 group32 | **3 × 1M** | 3 | — | — | — |

#### INT4(W4A8)-Quality

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | FP8 | **2 × 400K** | 2 | 2,579 / 203 | 2,292 / 206 | 381 |

#### NVFP4(W4A16)-Quality

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | TP2 | NVFP4 | **1M** | 1 | 1,396 / 198 | 1,262 / 200 | — |
| 2 × T10 | TP2 | NVFP4 | **2 × 750K** | 2 | 1,330 / 198 | 1,186 / 199 | 374 |
| 2 × T10 | TP2 | NVFP4 | **4 × 375K** | 4 | 1,328 / 199 | 1,177 / 200 | 592 |
| 2 × T10 | TP2 | NVFP4 | **8 × 170K** | 8 | 1,331 / 199 | 1,185 / 195 | 797 |
| 2 × T10 | TP2 | FP8 | **1 × 900K** | 1 | 1,395 / 196 | 1,305 / 198 | — |
| 4 × T10 | TP4 | NVFP4 | **2 × 1M** | 2 | 1,457 / 222 | 1,384 / 231 | 411 |
| 4 × T10 | TP4 | NVFP4 | **4 × 512K** | 4 | 1,458 / 221 | 1,386 / 231 | 679 |
| 4 × T10 | TP4 | NVFP4 | **8 × 256K** | 8 | 1,454 / 221 | 1,387 / 231 | 915 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **4 × 1M** | 4 | 1,637 / 169 | 1,720 / 172 | 516 |
| 4 × T10 | TP2 × PP2 | NVFP4 | **8 × 512K** | 8 | 1,661 / 169 | 1,782 / 170 | 713 |

#### FP8(W8A16)-Quality

| Hardware | Topology | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | FP8 | **1M** | 1 | 1,512 / 111 | 1,697 / 112 | — |
| 4 × T10 | TP2 × PP2 | FP8 | **2 × 560K** | 2 | 1,513 / 113 | 1,708 / 114 | 206 |
| 4 × T10 | TP4 | FP8 | **1M** | 1 | 1,318 / 167 | 1,267 / 171 | — |

#### INT8(W8A8)-Quality

| Hardware | Topology | Linear kernel | Target KV | Context | Conc. | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 × T10 | TP2 × PP2 | Humming (default) | FP8 | **2 × 500K** | 2 | 2,058 / 111 | 2,252 / 112 | 205 |
| 4 × T10 | TP2 × PP2 | SM75 W8A8 per-warp | FP8 | **2 × 500K** | 2 | 2,138 / 113 | 2,341 / 114 | 207 |
| 4 × T10 | TP4 | Humming (default) | FP8 | **1 × 262K** | 1 | 1,569 / 167 | 1,502 / 173 | — |
| 4 × T10 | TP4 | SM75 W8A8 per-warp | FP8 | **1 × 262K** | 1 | 1,668 / 162 | 1,593 / 166 | — |

· **Runtime** · The 2026-12-31 T10 16G full-profile retest used `vllm-2080ti:0.3.9-vllm0.34.0`; the 2027-01-02 INT4 tier rows were retested on 2 × T10 16G with the SM75 runtime patches behind #425/#426/#427, Launcher fast mode and decode CUDA Graphs.

· **KV and inputs** · KV precision is shown per row. All profiles accept text+image and use the checkpoint's default image tokenization.

· **INT8 kernels** · Default INT8 profiles use Humming; the `-wint8` profile variants select the self-developed SM75 W8A8 per-warp kernel (`VLLM_SM75_WINT8_LINEAR=force`). Both are W8A8 routes.

· **Speculative decoding** · Every row uses DFlash2 (n=7) with FP16 draft KV. Muse supports widths up to n=15 (`block_size: 16`), but the n=7 vs n=15 study found n=7 faster end to end with equivalent quality under official sampling settings, so shipped profiles keep n=7; see the [DFlash2 width comparison](docs/muse-glimmer-dflash2-width.md). Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window. INT4 tier 4K/128 decode values come from the 2027-01-02 retest; 32K/512 and N-way values retain the earlier benchmark run.

· **Tier notes** · `normal/` is the default INT4 tier; `fast/` adds the W4A8 output-gate merge (+0.50 GiB/GPU, 2 × 350K); `aggressive/` adds split-K and may change greedy trajectories. Switches, memory accounting and the controlled real-task ablation are covered in the model profile guide below.

· **2080Ti 22G** · The 2 × 2080Ti 22G 3 × 1M INT4 profile is available in the profile guide; benchmark results are not shown yet.

· **Profile guide** · Full model card, benchmark method and launch profiles: [Muse-Glimmer 1.5 30B profile guide](profiles/muse15-30b/README.md).

</details>

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

<details>
<summary>Preset configurations</summary>

#### MXFP8 / MXFP4 (W8A16 / W4A16)

| KV precision | KV placement | Decoding | Context | Conc. | 4K/128 | 32K/512 | N-way concurrent decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | GPU | AR | **1 x 368K**\*† | 1 | 4,295 / 32 | 5,257 / 29 | — |
| NVFP4 | GPU | AR | **2 x 180K**\* | 2 | 4,258 / 33 | 5,238 / 30 | 69 |
| NVFP4 | GPU | MTP/3 | **1 x 210K**\* | 1 | 4,244 / 54 | 5,243 / 46 | — |
| NVFP4 | GPU | MTP/3 | **1 x 72K** | 1 | 4,492 / 57 | 5,731 / 46 | — |
| FP8 | GPU | MTP/3 | **1 x 56K** | 1 | 4,506 / 51 | 5,730 / 45 | — |
| FP8 | host RAM | MTP/3 | **2 x 500K**† | 2 | 4,034 / 44 | 5,559 / 27 | 48 |

\* Text-only profile; all other profiles support text+image.
† Experimental route.

· **Runtime** · `vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217` (vLLM 0.36.0rc1.dev217 base) with Humming, FlashQLA, FlashInfer and FULL_AND_PIECEWISE CUDA Graphs.

· **KV and inputs** · Six profiles cover five GPU-KV routes and one pinned host-KV route; throughput tests use text prompts.

· **Speculative decoding** · MTP/3 uses three speculative tokens with FP16 draft attention KV; AR rows are autoregressive. Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

· **Profile guide** · Full model card, benchmark method and launch profiles: [NemoChonk-Nano-95B-A7B-Preview profile guide](profiles/nemochonk-nano/README.md).

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen4-35B-A3B

<details>
<summary>Preset configurations</summary>

#### INT4 (W4A16)

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 x T10 16G | TP2 | FP8 | DFlash2 (n=7) | **1 x 420K** | 1 | 5,154 / 363 | 4,369 / 353 | — |

#### NVFP4 (W4A16)

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | FP8 | DFlash2 (n=7) | **2 x 512K** | 1 | [6261 / 434](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | [5710 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249) | — |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 1M** | 1 | [6199 / 374.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR28) | [6350 / 360.0](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR29) | — |
| 2 x 2080Ti 22G | TP2 | NVFP4 | DFlash2 (n=7) | **2 x 524K** | 2 | [6509 / 626.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR30) | [6148 / 614.5](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-661ac38a642509cbef2bd0df9fe43d3d98fb165e39e54bfd966493c6af8fa07aR31) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [9502 / 462](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) | [7978 / 452](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR100) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6923 / 441](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) | [6168 / 430](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR101) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 950K** | 2 | [3907 / 827](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) | [4676 / 727](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR102) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 650K** | 3 | [5438 / 992](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) | [5433 / 850](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR103) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 490K** | 4 | [5937 / 983](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) | [5825 / 813](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR104) | — |
| 2 x T10 16G | TP2 | NVFP4 | DFlash2 (n=7) | **1 x 208K** | 1 | 4,989 / 293 | 4,449 / 306 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | 6,201 / 326 | 5,386 / 319 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 524K** | 2 | 6,296 / 350 | 5,391 / 342 | 629 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **4 x 262K** | 4 | 6,300 / 352 | 5,407 / 348 | 750 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **3 x 1M** | 3 | 4,794 / 143 | 7,124 / 141 | 362 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **4 x 800K** | 4 | 4,781 / 143 | 7,119 / 140 | 439 |
| 4 x T10 16G | TP2 × PP2 | NVFP4 | MTP/3 (FP8 draft) | **8 x 400K** | 8 | 4,759 / 145 | 7,119 / 142 | 247 |

#### FP8 (W8A16)

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 524K** | 1 | [6886 / 431](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) | [6148 / 420](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR105) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **1 x 1M** | 1 | [6865 / 435](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) | [6144 / 422](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR106) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **2 x 700K** | 2 | [4100 / 810](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) | [4604 / 714](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR107) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **3 x 470K** | 3 | [6185 / 1021](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) | [6602 / 870](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR108) | — |
| 4 x 2080Ti 22G | TP4 | FP8 | DFlash2 (n=7) | **4 x 350K** | 4 | [6063 / 982](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) | [5811 / 809](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302/files#diff-bc23cc0e596098c31d39174a6f7bc96192e426444bcd061f603eff960805ac6dR109) | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **1 x 850K** | 1 | 6,241 / 355 | 5,394 / 348 | — |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **2 x 360K** | 2 | 6,264 / 358 | 5,374 / 354 | 629 |
| 4 x T10 16G | TP4 | FP8 | DFlash2 (n=7) | **3 x 200K** | 3 | 6,286 / 355 | 5,402 / 349 | 797 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **1 x 1M** | 1 | 4,741 / 139 | 6,578 / 136 | — |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **2 x 560K** | 2 | 4,715 / 141 | 6,523 / 138 | 262 |
| 4 x T10 16G | TP2 × PP2 | FP8 | MTP/3 | **4 x 280K** | 4 | 5,315 / 147 | 6,091 / 143 | 445 |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) incremental | **1 x 1M** | 1 | 5,898 / 290 | 7,087 / 281 | — |
| 4 x T10 16G | TP2 × PP2 | FP8 | DFlash2 (n=7) incremental | **2 x 560K** | 2 | 5,881 / 292 | 7,098 / 283 | 482 |

#### Quality (NVFP4 W4A16)

| Hardware | Topology | Target KV | Speculative | Context | Conc. | 4K/128 Throughput | 32K/512 Throughput | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 x T10 16G | TP4 | FP16 | DFlash2 (n=7) | **2 x 262K** | 2 | 3,825 / 330 | 3,414 / 351 | 636 |

· **Test versions** · T10 16G rows use the 2026-12-31 0.3.9 full-profile retest (`vllm-2080ti:0.3.9-vllm0.34.0`).

· **KV and inputs** · All profiles accept text+image (TP2 × PP2 caps images at 50,176 pixels; NVFP4-KV routes keep the launcher's four-image prompt limit); throughput tests use text prompts. 4 × 2080 Ti routes require BAR1 P2P kernel modules and `NCCL_P2P_LEVEL=SYS`.

· **Speculative decoding** · MTP/3 uses three draft tokens; DFlash2 uses n=7. Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

· **Profile guide** · Full model card, benchmark method and launch profiles: [Qwen4-35B-A3B profile guide](profiles/qwen4-35b-a3b/README.md).

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-27B

<details>
<summary>Preset configurations</summary>

#### NVFP4 (W4A16)

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | TP2 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | TP4 | **4 x 220K**\* | 4 | 1585 / 797 | 1540 / 711 |

#### FP8 (W8A16)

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

· **Profile guide** · Full model card, benchmark method and launch profiles: [Qwen3.8-27B profile guide](profiles/qwen38-27b/README.md).

</details>

### <img src="docs/assets/qwen-mark.png" width="20" height="20" alt="" /> Qwen3.8-Flash-Next

<details>
<summary>Preset configurations</summary>

#### NVFP4 (W4A16)

| Hardware | Topology | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | TP8 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | TP8 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

· **Runtime** · Experimental v0.3.5-post2 route with SM75 GDN and paged QSA optimizations enabled and Prefix Cache disabled.

· **KV and inputs** · FP8 KV; text+image input; throughput tests use text prompts.

· **Speculative decoding** · Tests use DFlash2 (n=7). Real-task decode depends on draft acceptance.

· **Throughput** · Values are prefill / decode tok/s. Tests use high-acceptance synthetic continuation (high draft-token hit rate), so decode figures reflect that high-hit-rate scenario; concurrent decode reports aggregate throughput over the shared decode window.

· **Profile guide** · Full model card, benchmark method and launch profiles: [Qwen3.8-Flash-Next profile guide](profiles/qwen38-flash-next/README.md).

</details>

### <img src="docs/assets/thinking-machines-mark.png" width="20" height="20" alt="" /> Inkling 2 Mini

<details>
<summary>Preset configurations</summary>

#### NVFP4 (W4A16)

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

· **Profile guide** · Full model card, benchmark method and launch profiles: [Inkling 2 Mini profile guide](profiles/inkling-2-mini/README.md).

</details>

## 🧪 Experimental Features

- **Activation steering (control vectors)** — per-request control vectors via `vllm_xargs` for Muse-Glimmer, Qwen4Exp and NemoChonk: [guide](docs/activation-steering.md).
- **SWA next-turn prefix retention** — opt-in reuse of sliding-window KV tails across conversation turns, adapted from lepoulet1's SM75 fork: [guide](docs/non-interactive-launch.md#swa-next-turn-prefix-retention).
- **Qwen4-35B-A3B** — MoE Top-K / Token Alpha, loop mode, DCP1 and DSpine2 draft: [profiles](profiles/qwen4-35b-a3b/README.md).
- **GGUF** — low-bit Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 Coder routes: [Qwen guide](profiles/qwen38-flash-next/README.md) · [DeepSeek guide](profiles/deepseek-v41-flash-1017/README.md).

## 🚀 Build And Launch

Clone the repository or use a release archive from [GitHub Releases](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/latest).

```bash
git clone --branch main https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

Use `--branch dev` to track development builds, or check out a
release tag for a fixed release.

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

Runtime images carry a runtime-content fingerprint. When the exact version
tag is missing, Launcher and Console automatically reuse a local image whose
runtime fingerprint matches the current SM75 build context, base image and
upstream version, so version bumps from Launcher, Console or documentation
changes do not require rebuilding. Build again only when `docker/sm75`,
`tools/flashqla_sm75_patches`, the base image or the upstream version changes.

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

**Thinking history** in **Settings → Chat** controls which earlier assistant
thoughts the model sees. Qwen4 MoE and Muse-Glimmer default to `off`, which
keeps tool calls and results, current-turn reasoning and prefix caching.
See [launcher options](docs/non-interactive-launch.md#thinking-history) and
[cache reuse across 12 tool calls](docs/thinking-history-prefix-cache.md).

![Launcher Console home workspace](docs/assets/launcher-console-home.png)

**Monitor** workspace preview: four concurrent Muse NVFP4 streams:

![Launcher Console Monitor workspace with four concurrent decodes](docs/assets/launcher-console-monitor.png)

Run `./launcher.sh --monitor` for the read-only CLI monitor; the launcher enables live metrics by default (`LIVE_METRICS=1`). [CLI monitor guide](docs/launcher-monitor.md)

Non-interactive Muse NVFP4 launch on two T10s:

```bash
MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4 \
SPECULATIVE_MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
PROFILE=muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
GPU_DEVICES=0,1 TP_SIZE=2 PP_SIZE=1 GRAPH_POLICY=auto \
NON_INTERACTIVE=1 ./launcher.sh
```

### Update

`./update.sh` updates Git checkouts and source archives while keeping caches,
virtual environments, logs and `profiles/local`. The default `stable` channel
checks and updates the latest official GitHub release; `--dev`
(`--channel dev`) tracks the repository development branch (`dev`, override
with `UPDATE_DEV_REF`) before it is released. `--check [--json]` reports status
without updating; `--yes`, `--build`, `--no-build` and `--help` support
scripts. The console auto-checks at startup and lets you switch between Stable
and Dev in the Update panel (or with `S` / `D`). Rebuild with
`./build.sh --with-nemochonk` when using NemoChonk, or pull the matching GHCR
image when using GHCR.

## 🧭 Profiles

See the [Profile guide](profiles/README.md) for layout and route fields.
Multi-weight Qwen and Muse models use `profiles/<model>/<weight>/<hardware>/<topology>/`.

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

## 🔗 Related Projects

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox) — companion
  routes, benchmark summaries and operational notes.
- [vLLM-2080Ti-Rust](https://github.com/cebeh0/vLLM-2080Ti-Rust) — Rust adaptation.
- [VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) — 2 × T10
  Muse decode performance optimizations.

## 🙏 Credits And Upstream Projects

This repository is a hardware-focused fork of [vLLM](https://github.com/vllm-project/vllm)
under Apache-2.0. It integrates [FlashInfer](https://github.com/flashinfer-ai/flashinfer),
[QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA),
[weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75),
TurboQuant, Marlin, CUTLASS, Triton and related vLLM kernels.
