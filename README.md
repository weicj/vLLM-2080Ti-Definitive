<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-2080ti-definitive-title.jpeg)

Language: English | [简体中文](README.zh-CN.md)

The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs,
including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.

This hardware-focused fork maintains the SM75 patches, launcher profiles, and
validation evidence needed to reproduce these Turing inference stacks. It is
based on upstream vLLM. Retain both the upstream license and attribution to
`github.com/weicj` when redistributing a derivative.

For usage feedback, feature requests, and community discussion, join the
[Discord community](https://discord.gg/VFqVVySdMS).

![Single-request throughput demo from 0.2.x](docs/assets/vllmspeed_dflash.gif)

**v0.3.7** builds on the vLLM 0.34.0 and CUDA 13.0 base from v0.3.5-post8. The default image adds Muse-Glimmer 1.5 INT4 and NVFP4 support. NemoChonk uses a separate vLLM 0.36.0rc1.dev217 image with CUDA 13.2. Both base images are pinned by digest. [Versions and images](PROJECT_RELEASE.env)

Starting with 0.3.x, deployments use Docker. Native builds are available in the [0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

The Launcher prefers Humming on SM75 for Qwen4-35B-A3B, Qwen3.8-27B,
and Qwen3.6-35B-A3B. Kernel selection falls back per layer when a weight
format or shape is unsupported. On SM75, Humming's indexed NVFP4 expert
kernel applies routing weights in FP32 before writing its FP16 results.
Set `VLLM_SM75_PREFER_HUMMING=0` to restore the previous selection.

Release history: [CHANGELOG.md](CHANGELOG.md)

## 💡 Primary GPU Architecture

The runtime targets the full NVIDIA Turing GPU family (SM75, CUDA compute
capability 7.5). Choose a tested Profile as a starting point based on VRAM
per GPU and the number of cards.

- **16 GiB per GPU** includes Tesla T10, Tesla T4, and Quadro RTX 5000. Use the
  T10 Profile guide for your card count. [2 x T10](profiles/2xT10/README.md) · [4 x T10](profiles/4xT10/README.md) · [8 x T10](profiles/8xT10/README.md)
- **24 GiB per GPU** includes TITAN RTX, Quadro RTX 6000, and the 24 GiB Tesla T40.
  For a dual-GPU setup, start with the [2 x 2080 Ti Profile guide](profiles/2x2080Ti/README.md).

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
| Recommended configurations | [Profile guide](profiles/2x2080Ti/README.md) | [Profile guide](profiles/2xT10/README.md) | [Profile guide](profiles/4xT10/README.md) |

## ⚡ Highlights

### <img src="docs/assets/mistralai-mark.svg" width="20" height="20" alt="" /> NemoChonk-Nano-95B-A7B-Preview

**v0.3.7 optional image** · v0.3.6 preview measurements · 4 × T10 · PP4 · MXFP8 + MXFP4 weights

- **Context capacity** · Up to 368K with text-only NVFP4 KV and autoregressive decoding, or 210K with MTP/3. Image and text support reaches 72K with NVFP4 KV.
- **Prefill and decode** · The NVFP4 image-and-text MTP/3 profile reaches 5400 / 44 tok/s at 32K/512. The experimental FP8 host-KV profile supports two 500K streams and reaches 4609 / 62.6 tok/s in the same concurrent test.

<details>
<summary>View benchmark results</summary>

All rows use MXFP8 + MXFP4 weights and PP4 on 4 × T10.

| Hardware | KV precision | KV placement | Inputs | Decoding | Context | Benchmark concurrency | 4K/128 | 32K/512 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | NVFP4 | GPU | text | AR | **1 x 368K** | 1 | 3281 / 34.6 | 4971 / 33.5 |
| 4 x T10 16G | NVFP4 | GPU | text | AR | **2 x 180K** | 1 | 3343 / 35.1 | 4997 / 33.9 |
| 4 x T10 16G | NVFP4 | GPU | text | AR | **2 x 180K** | 2 | 3808 / 69.9 | 3454 / 67.5 |
| 4 x T10 16G | NVFP4 | GPU | text | MTP/3 | **1 x 210K** | 1 | 3315 / 76.0 | 5034 / 50.0 |
| 4 x T10 16G | NVFP4 | GPU | text + image | MTP/3 | **1 x 72K** | 1 | 2514 / 72.7 | 5400 / 44.0 |
| 4 x T10 16G | FP8 | GPU | text + image | MTP/3 | **1 x 56K** | 1 | 3199 / 73.9 | 5393 / 41.2 |
| 4 x T10 16G | FP8 | host RAM | text + image | MTP/3 | **2 x 500K** | 1 | 2076 / 47.0 | 4664 / 34.1 |
| 4 x T10 16G | FP8 | host RAM | text + image | MTP/3 | **2 x 500K** | 2 | 2991 / 83.8 | 4609 / 62.6 |

· **Runtime** · Tests use the v0.3.6 preview environment based on vLLM `0.36.0rc1.dev217`, PP4, Humming, FlashQLA, FlashInfer, and FULL_AND_PIECEWISE CUDA graphs. The host-KV results use experimental indexer and prefill fixes; integrated runtime validation is pending.

· **KV and inputs** · The six profiles include five GPU-KV routes and one pinned host-KV route. Throughput tests use text prompts, with separate text and image quality checks.

· **Speculative decoding** · MTP/3 uses three speculative tokens with FP16 draft attention KV. AR rows use autoregressive decoding. Tests use high-acceptance synthetic continuation. Actual decode throughput depends on acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. Concurrent prefill counts all input tokens through the last first-token response. Concurrent decode reports aggregate throughput over the shared decode window. [Profiles and benchmark method](profiles/4xT10/nemochonk-nano/README.md)

**Model card** · [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

</details>

### <img src="docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B

**New in v0.3.7** · 2 × / 4 × T10 · Text and images · DFlash2

On two 16 GiB T10s, official NVFP4 weights with FP8 KV offer a 320K context and 972 tok/s prefill at 32K input. For longer contexts or concurrent use, NVFP4 KV offers 600K for one request or 260K each for two. Official INT4 weights have separate two- and four-card profiles.

**Model cards** · [NemoChonk-style NVFP4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [INT4 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Target KV | Draft tokens | Context | Benchmark concurrency | 4K/128 | 32K/512 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2 × T10 | NVFP4 | FP8 | 7 | **1 × 320K** | 1 | 1,031 / 160.6 | 972 / 161.7 |
| 2 × T10 | NVFP4 | NVFP4 | 7 | **1 × 600K** | 1 | 754 / 160.6 | 447 / 127.2 |
| 2 × T10 | NVFP4 | NVFP4 | 7 | **2 × 260K** | 2 | 710 / 304.3 | 434 / 197.6 |
| 2 × T10 | INT4 | FP8 | 7 | **1 × 262K** | 1 | 1,184 / 267.3 | 1,093 / 301.3 |
| 2 × T10 | INT4 | INT4 group32 | 7 | **1 × 1,048K** | 1 | 922 / 225.0 | 377 / 89.8 |
| 4 × T10 | INT4 | FP8 | 7 | **2 × 259K** | 2 | 1,440 / 492.9 | 1,421 / 540.7 |
| 4 × T10 | INT4 | INT4 group32 | 7 | **2 × 1,048K** | 1 | 1,249 / 228.2 | 641 / 90.7 |

Throughput is prefill / decode in tok/s, aggregated for concurrent runs. The INT4 group32 KV rows retain measurements from the earlier Muse validation runtime. The other rows use the v0.3.7 default image. Context is the configured limit. Tests use high-acceptance synthetic text continuation with prefix caching disabled. Image quality is checked separately.

The shipped Muse profiles use DFlash2/7. The INT4 table rows retain historical measurements from an earlier draft-length setting. They are archival reference values, not fresh DFlash2/7 throughput claims.

[2 × T10 NVFP4](profiles/2xT10/muse15-30b/nvfp4/README.md) · [2 × T10 INT4](profiles/2xT10/muse15-30b/int4/README.md) · [4 × T10 INT4](profiles/4xT10/muse15-30b/int4/README.md)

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
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 7080 / 366 | 5995 / 356 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6123 / 587 | 6019 / 595 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 6030 / 723 | 6065 / 738 |

· **Test versions** · T10 results use v0.3.5-post4. The 2 × 2080 Ti community result uses v0.3.5-post4.

· **KV and inputs** · The \* marks NVFP4 KV. The other rows use FP8 KV. All profiles enable text and image input. Throughput tests use text prompts.

· **Speculative decoding** · Tests enable DFlash2 speculative decoding (`n=7`) and use high-acceptance synthetic continuation. Decode throughput in real tasks depends on draft acceptance.

· **Throughput** · Throughput is prefill / decode in tok/s. On T10, each request uses the input and output token counts in the column headers. Single-stream results use engine timings. Concurrent prefill divides total input tokens by the time from first dispatch until every request receives its first token. Concurrent decode reports aggregate throughput over the shared decode window.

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

· **Runtime** · Tests use v0.3.5-post2 with SM75 GDN and paged QSA optimizations enabled. [Retest configuration](profiles/8xT10/qwen38-flash-next/README.md)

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

## Experimental Features

### GGUF

These profiles test how much context and throughput fit on SM75 GPUs when serving Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 Coder with low-bit GGUF weights in vLLM. [Qwen3.8 Flash Next guide](profiles/experimental/qwen38-flash-next-gguf/README.md) · [DeepSeek V4.1 Flash 1017 Coder guide](profiles/experimental/deepseek-v41-flash-1017/README.md)

### Qwen4-35B-A3B Experimental Features

- **MoE Top-K and Token Alpha**. The Launcher lets you test different routed expert counts and optional Token Alpha calibration. [Profiles, throughput and quality results](profiles/2xT10/qwen4-35b-a3b/README.md#experimental-routed-expert-count)
- **Loop mode** runs the same Qwen4 weights for three passes. The experiment measures whether this improves output quality and what it costs in throughput and KV memory. [Loop profiles and results](profiles/experimental/qwen4-35b-a3b-loop/README.md)
- **DCP1** disables decode context sharding on four T10s to measure the trade-off between decode speed and context capacity compared with DCP2. [DCP1 profiles and results](profiles/experimental/qwen4-35b-a3b-dcp1/README.md)

## 🚀 Build And Launch

Clone the repository.

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### Build locally

Choose the command for your models from the repository root. Each command builds one image. Building requires Linux x86-64, Docker, BuildKit and Buildx. Serving also requires Python 3, the NVIDIA Container Toolkit and a driver compatible with the selected CUDA version.

| Models | Build command | Upstream vLLM | PyTorch / CUDA |
| --- | --- | --- | --- |
| Qwen, Inkling 2, Muse-Glimmer, Flash Next GGUF, DeepSeek V4.1 | `./build.sh` | 0.34.0 | 2.14.0 / 13.0 |
| NemoChonk Nano | `./build.sh --with-nemochonk` | 0.36.0rc1.dev217 | 2.14.0 / 13.2 |

Each invocation builds the target shown in one row. `./build.sh` builds the default vLLM 0.34.0 image and `./build.sh --with-nemochonk` builds the separate NemoChonk nightly image. The second command leaves the default image unchanged. Build both images when the same host will serve both model families.

Launcher selects the local image by model. Use `--print-config` to check the image, upstream version and arguments. For custom tags, use `VLLM_DOCKER_IMAGE` for the default image and `VLLM_NEMO_DOCKER_IMAGE` for NemoChonk. Run `unset VLLM_DOCKER_IMAGE VLLM_NEMO_DOCKER_IMAGE` to return to automatic local tag selection.

To fetch the base through a Docker Hub mirror, prefix the build command with `VLLM_DOCKER_MIRROR=docker.m.daocloud.io`. The mirror must serve the selected digest. GitHub sources and Python packages use their own download locations.

### Pull a prebuilt GHCR image

For releases with a successful image publication, GHCR provides the default image. Use the local build above for development checkouts and local patches. These commands select the image in the current terminal after a successful pull.

```bash
image="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$image" && export VLLM_DOCKER_IMAGE="$image"
```

### Update and launch

`./update.sh` fast-forwards the tracking branch of a Git checkout or checks for a stable 0.3.x release for an archive installation. It preserves local caches, virtual environments, logs and `profiles/local`, and offers to build the default image. After updating, run `./build.sh --with-nemochonk` for NemoChonk or repeat the pull above for GHCR.

Start and manage the service.

```bash
./launcher.sh
```

The interactive launcher selects target and DFlash draft checkpoints, applies a
profile, configures GPU and TP/PP topology, chooses the launch mode and network
settings, starts the service with health and smoke checks, and stops a running
service.

Choose **Profile → Edit current runtime parameters → PLE placement** to set
`auto`, `ram`, or `ssd`. Qwen4 35B-A3B defaults to `auto` and uses pinned
RAM when the Engram table leaves at least 32 GiB of available system memory.
It reads the table from SSD on demand when less memory is available. Qwen
Flash Next defaults to SSD. Use `--ple-placement` for automated launches.

![launcher.sh interactive main menu from 0.2.x](docs/assets/launcher-main-menu.png)

For automated deployment, pass the configuration non-interactively:

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

Use `./launcher.sh --print-config` to preview a route. See the
[non-interactive launch guide](docs/non-interactive-launch.md) for automation.

## 🧭 Profiles

The [Profile Guide](profiles/README.md) explains the layout and route fields.

Qwen models with multiple weight variants use `profiles/<hardware>/<model>/<weight>/`.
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

The default image ships PyTorch 2.14.0 with CUDA 13.0. The NemoChonk image ships PyTorch 2.14.0 with CUDA 13.2. Each profile guide identifies the runtime used for its benchmarks.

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
