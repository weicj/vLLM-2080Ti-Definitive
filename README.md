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

Current version is `v0.3.4-post1` on branch `0.3.x`, based on the official
vLLM Docker image `vllm/vllm-openai:v0.34.0`. [Upstream release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

This repository maintains the SM75 patches, FlashQLA extension, launcher,
and hardware profiles.

Starting with 0.3.x, deployments use Docker. Native builds are available in the [0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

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

### Qwen4-35B-A3B

v0.3.4 focuses on improving Qwen4's long-context performance. On **4 × T10 with NVFP4**, a single request with **100K input tokens and 512 output tokens** went from **1,506 to 2,700 tok/s prefill (+79%)** and **205 to 245 tok/s decode (+20%)**. Compared with the same profile at 4K/128, the 100K run loses about **12% prefill** and **18% decode** throughput.

| Hardware | Weights | Context | Benchmark concurrency | 4K input throughput | 32K input throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 1M** | 1 | 3226 / 417 | 2454 / 328 |
| 2 x 2080Ti 22G | NVFP4 | **2 x 524K** | 2 | — / 701 | — / 579 |
| 2 x 2080Ti 22G | NVFP4 | **3 x 300K** | 3 | — / 883 | — / 731 |
| 2 x 2080Ti 22G | NVFP4 | **4 x 262K** | 4 | — / 637 | — / 539 |
| 2 x T10 16G | INT4 | **1 x 426K** | 1 | 2149 / 356 | 1744 / 319 |
| 2 x T10 16G | INT4 | **2 x 164K** | 2 | 2218 / 545 | 2029 / 515 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 3082 / 298 | 2751 / 266 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 2522 / 516 | 2586 / 464 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 3399 / 612 | 3101 / 564 |
| 4 x T10 16G | FP8 | **1 x 393K** | 1 | 3058 / 273 | 2788 / 249 |
| 4 x T10 16G | FP8 | **2 x 151K** | 2 | 2443 / 480 | 2570 / 438 |

### Qwen3.8-27B

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

### Qwen3.8-Flash-Next

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 2281 / 263 | 1744 / 242 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2174 / 504 | 1715 / 443 |

### Inkling 2 Mini

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | NVFP4 + MXFP8 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | NVFP4 + MXFP8 | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | NVFP4 + MXFP8 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | NVFP4 + MXFP8 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | NVFP4 + MXFP8 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

### Experimental GGUF

#### Qwen3.8-Flash-Next

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 x T10 16G | UD-Q2_0 GGUF | **1 x 262K** | 1 | 1196 / 161 | 1007 / 150 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 1 | 1233 / 146 | 1055 / 138 |
| 4 x T10 16G | ISTA Coder IQ1_M GGUF | **3 x 262K** | 3 | 1217 / 202 | 1028 / 190 |

#### DeepSeek V4.1 Flash 1017 Coder

| Hardware | Weights | Context | Decoding | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | AR (default) | 1 | 1,085 / 40 | 956 / 37 |
| 8 x T10 16G | ISTA Coder IQ2_XXS GGUF | **2 x 1M** | DSpark `n=7` | 1 | 579 / 69 | 472 / 63 |

[DeepSeek Profile](profiles/8xT10/deepseek-v41-flash-1017/README.md)

### Benchmark notes

Throughput is reported as prefill / decode in tok/s. Concurrent decode counts total throughput over the shared decode window.
The Qwen4 T10 rows use 4K/128 and 32K/512. AutoRound INT4 was tested on v0.3.4 with the patch included in v0.3.4-post1. The dual-2080 Ti Qwen4 results come from community testing with NVLink. The single-stream runs generated 128 tokens at both input lengths. The concurrent runs used prefix caching and report average aggregate decode. Context values are configured limits. The attempted full-length 1M run timed out. [Community benchmark](https://www.bilibili.com/opus/1278196741390204982) · [Dual-2080 Ti profiles](profiles/2x2080Ti/README.md#qwen4-35b-a3b)
Qwen and Inkling use DFlash2 (`n=7`). The project's DFlash2 and DSpark benchmarks use high-acceptance synthetic continuation inputs.
Actual decode throughput depends on draft acceptance for the task.
The experimental native vLLM DeepSeek profile passed the dual-stream 1M startup capacity check. Its benchmark prompts reached 32K.

## 🚀 Build And Launch

1. Clone the 0.3.x branch and build the Docker image.

   ```bash
   git clone --branch 0.3.x https://github.com/weicj/vLLM-2080Ti-Definitive.git
   cd vLLM-2080Ti-Definitive
   ./build.sh
   ```

   To fetch the same digest-pinned base through a Docker Hub mirror, set
   `VLLM_DOCKER_MIRROR`. GitHub and Python package downloads use their own
   sources.

   ```bash
   VLLM_DOCKER_MIRROR=docker.m.daocloud.io ./build.sh
   ```

   The Docker build takes the Torch and CUDA stack from the upstream release
   image. The
   [image lock](PROJECT_RELEASE.env) pins the official linux/amd64 image by
   digest. The build applies the SM75 patches, compiles FlashQLA, and includes
   Qwen4 35B-A3B, Inkling 2 Mini, Qwen Flash Next, and DeepSeek V4.1 Coder support.

   Building the image requires Docker with BuildKit and the Buildx plugin.
   Running it requires NVIDIA Container Toolkit and a host driver compatible
   with CUDA 13.0. The image provides the Python,
   PyTorch, and CUDA user-space dependencies.

2. Run `./update.sh` to update. Git checkouts fast-forward their tracking
   branch. Archive installs look for a stable 0.3.x release. The updater
   preserves local caches, virtual environments, logs, and `profiles/local`,
   and offers to run `build.sh` after updating.

3. Start and manage the service:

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

Models with multiple weight variants use `profiles/<hardware>/<model>/<weight>/`.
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

The 0.3.x image supplies CUDA 13.0 and PyTorch. The host needs a compatible
NVIDIA driver, Docker, the NVIDIA Container Toolkit, and Python 3. The
profile guides record the exact versions used for their benchmarks.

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

Inkling 2 Mini support backports the upstream model implementation to vLLM v0.34.0
and uses the SM75 port by lvb-s. [Upstream implementation](https://github.com/vllm-project/vllm/pull/69028) ·
[Community SM75 port](https://github.com/lvb-s/vllm-inkling-sm75)

Upstream updates are re-evaluated within the SM75-specific scope of this fork.
