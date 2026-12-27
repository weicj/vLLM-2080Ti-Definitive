# Changelog

This changelog tracks releases of vLLM 2080 Ti Definitive Edition separately from upstream vLLM releases.

## v0.3.8

2026-12-26

Release image `vllm-2080ti:0.3.8-vllm0.34.0`, integrating PRs #331, #332,
#333, #334, #336, #337, #338, #339, #340, #341, #342, #343, #345 and #347.

### Muse-Glimmer 1.5 30B

- **Muse INT4 long-context prefill speedup:** segmented FlashInfer prefill
  splits prefixes above `MUSE_INT4_FLASHINFER_STAGING_MIB` into bounded chunks
  and merges float32 base-2 LSE states. On 2 × T10 the 1 × 1M profile raises
  128K/16 cold prefill from 175.3 to 1,712.1 tok/s (9.77×), and 256K/16 reaches
  1,225.2 tok/s, while 4K/32K stay within run-to-run noise.
- Automatic KV sizing replaces fixed `KV_CACHE_MIB` budgets across NVFP4,
  FP8, INT4 and INT8 routes. All shipped Muse routes support text and images
  (text-only presets removed), with images capped at 512 tokens and
  `SKIP_MM_PROFILING=1` on low-memory routes.
  - 2 × T10 NVFP4 KV: 1 × 1M, 2 × 750K, 4 × 375K, 8 × 170K; FP8 KV: 1 × 900K.
  - 4 × T10 NVFP4 KV: TP2 × PP2 4 × 1M, 8 × 512K; TP4 2 × 1M, 4 × 512K,
    8 × 256K.
  - 4 × T10 FP8 TP2 × PP2: 1 × 1M, 2 × 560K; TP4: 1 × 1M.
  Auto-KV routes use `GPU_UTIL=0.90–0.94` as documented in
  [Muse profiles](profiles/muse15-30b/README.md).
- Tensor-parallel vision MLP sharding lowers per-GPU model loading from 12.09
  to 10.68 GiB on 2 × T10 and 12.68 to 10.58 GiB on 4 × T10 FP8 TP4.
- Adds the model-agnostic SM75 W4/W8 × INT8 activation operator
  (`sm75_wint8`, default `auto`). Eligible W4 layers promote automatically;
  W8 stays on Humming unless forced. Forced generic W8 measured 2.7–3.9%
  slower than Humming, so shipped Muse INT8 profiles keep Humming.
- INT8 Coder393 routes use Humming W8A8 with the SM75 epilogue-scale fix;
  TP2 × PP2 adds a 31/21 layer split with automatic KV at 0.91 (1,512,735
  tokens, 2 × 750K), while TP4 keeps a fixed 1,408 MiB KV budget. Both passed
  image-card and 65,158-token retrieval checks.
- Adds FlashInfer FA2 64-row Q tiling for packed query lengths 65–128 with
  128-dim heads and 1-byte KV. Muse FP8-KV decode improves 1.6–2.9% across
  tested contexts, with token-identical outputs and unchanged non-target
  shapes. A versioned header include invalidates stale host JIT caches.
- Adds Muse INT4 W4A8 FP8-KV 2 × 262K TP2
  (`profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env`):
  873,434 startup KV tokens; roughly +7–12% decode versus INT4 group32
  2 × 650K, 128K/16 cold prefill at 1,696.20 tok/s, matched continuations and
  text/image checks.
- Adds an opt-in DFlash exact `seq_lens` prefetch for FlashInfer metadata
  (`VLLM_DFLASH_PREP_SEQ_LENS=0|1|2`, default `0` off). On 2 × T10 Muse INT4
  it matched baseline token IDs across all 12 token-level parity cases (cold,
  cached, multi-turn, streaming and post-abort; mode 2 verification passed)
  and raised single-stream decode by 20.5% at 4K/128 and 25.1% at 32K/512 in
  a fixed-token A/B with no prefill regression. The fork's 3D split-KV
  non-causal attention variant was not integrated because it changed greedy
  output on multi-turn prompts and added no gain over the prefetch; see
  [Muse-Glimmer benchmark results](docs/muse-glimmer-benchmarks.md#dflash-prep-seq-lens)
  for the cached-prompt comparison and the pre-existing baseline cold-vs-cached
  greedy difference.
- Adds opt-in SWA next-turn KV retention for prefix-cached multi-turn requests
  (`VLLM_SWA_NEXT_TURN_RETENTION=1`, off by default, skipped for EAGLE/MTP).
  In a Muse INT4 2 × T10 test, turn-2 cached tokens rose 6,848 → 7,040 and
  mean turn total time fell 0.615 → 0.545 s; multi-turn greedy outputs may
  diverge after shared prefixes because cached and recomputed KV paths are not
  numerically identical. See [launch guide](docs/non-interactive-launch.md#swa-next-turn-prefix-retention).
- Muse INT4 group32 decode uses SM75 MMA split-KV; inactive quantized vision
  tower weights are skipped and the quantized DFlash2 residual is kept in
  FP32. Details: [benchmarks](docs/muse-glimmer-benchmarks.md) ·
  [profiles](profiles/muse15-30b/README.md).

### NemoChonk

- SM75 sparse MQA prefill splits long contexts into bounded staged FlashInfer
  FA2 segments for FP8 and NVFP4 KV and merges outputs by natural-log LSE.
  `NEMO_FLASHINFER_STAGING_MIB` is now the per-segment scratch budget;
  `NEMO_INDEXER_PREFILL_MAX_TOKENS` remains the single-tile threshold with
  tiled query batching. On 4 × T10, 116,972-token NVFP4 prefill rose
  2,105 → 3,392 tok/s and 46,803-token FP8 rose 2,272 → 4,738 tok/s.
- Fixes SM75 host-KV CUDA graph capture and output variation (#341, #342).
  [NemoChonk profiles](profiles/nemochonk-nano/README.md)

### Qwen4

- Adds the experimental DSpine2 SM75 route (#331), tuned TP2 × PP2 and TP4
  MTP/DFlash2 profiles with NVFP4 KV (#333), and a scheduler guard for
  stripped multimodal encoder payloads (#347).

### Inkling 2 Mini

- Adds the `INKLING_PREFIX_TILE` route key (`VLLM_INKLING_PREFIX_TILE`,
  default `16384`) for full-attention prefix prefill. The Launcher validates
  and forwards it, all shipped Inkling profiles default to `16384`, and the
  Nemo override patch matches the same behavior. See
  [Inkling profiles](profiles/inkling-2-mini/README.md).

### Launcher

The Launcher received a systemic overhaul rather than a series of patch-level
changes. Interactive startup now defaults to a new full-screen, mouse-aware,
bilingual **Launcher Console** (`tools/launcher_console*.py`,
`tools/launcher_ui.py`), while the classic numbered menu remains available via
`--classic`. The console, classic menu, non-interactive CLI, `--print-config`
and `--set` share one state file, profile schema and startup path, so settings
and route decisions no longer diverge between entry points.

- **Workspace-based console:** replaces the flat menu flow with dedicated
  Home, Models, Profiles, GPU, Settings, Benchmark, System, Monitor, Chat and
  Instance pages. Adds model-browser path discovery, live filtering,
  deterministic `--snapshot` rendering, mouse/keyboard navigation, themes,
  multi-instance management, in-console update and JIT-cache controls. Console
  launches enable live metrics (`DISABLE_LOG_STATS=0`) for speed indicators by
  default; settings can restore benchmark-matched behavior.
- **Unified topology and service lifecycle:** DP is selected before TP/PP with
  `GPU count = DP × TP × PP`, peer-access checks and rank-layout display
  (#339). Service stop is scoped to the selected instance and cleans up its
  orphan workers (#336). The read-only `--monitor` / `--monitor-once` dashboard
  surfaces live prefill/decode throughput, KV allocation and prefix-cache
  state (#338).
- **Centralized runtime policy:** Prefix Cache moves from per-route fields to a
  global Launcher setting inherited by profiles (#340); profile aliases and
  `INKLING_PREFIX_TILE` validation/forwarding live in the Launcher. Prefix
  retention flags and activation-steering options (#337) use the same launch
  and environment-forwarding path. See the
  [Launcher Console guide](docs/launcher-console.md).

### Other changes

- Reorganizes SM75 Docker build inputs into `docker/sm75/patches/` and
  `docker/sm75/runtime/`, normalizes the Nemo override directory, and adds a
  build-input guide; `Dockerfile` and `Dockerfile.nemo` remain the
  authoritative patch-order manifests. See [SM75 build inputs](docker/sm75/README.md).
- Moves profiles into the `profiles/<model>/<quantization>/<hardware>/<topology>/`
  layout with per-model guides; old Muse filenames remain resolvable through
  Launcher aliases. Release metadata moves to `VERSION=0.3.8` and
  `PROJECT_RELEASE.env` release `0.3.8`.
- SWA next-turn KV retention, FlashInfer 64-row Q tiling, DFlash exact
  `seq_lens` prefetch, and the Muse INT4 W4A8 FP8-KV profile are adapted from
  [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)
  commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7` (Apache-2.0).

## v0.3.7-post3

2026-12-23

- Adds four-T10 Muse-Glimmer 1.5 30B DFlash2/7 text-and-image profiles. FP8 weights with FP8 KV support TP2 × PP2 at 1 × 1,048,576 and 2 × 525K, and TP4 at 1 × 180K. NVFP4 weights with NVFP4 KV add TP2 × PP2 at 4 × 1,048,576 and 8 × 500K.
- Passes Muse DFlash2 auxiliary hidden states between pipeline stages and enables FP8 KV speculative verification during SM75 FlashInfer decode graph capture. [Muse-Glimmer profiles and benchmark results](profiles/muse15-30b/README.md) · [PR #329](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/329)
- Extends the optional Launcher startup benchmark with a 128-input/8,096-output test at the configured concurrency. It reports prefill and shared decode throughput when more than one request can run. [PR #330](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/330)

## v0.3.7-post2

2026-12-22

- Muse INT4 uses Humming W4A8 and fused RMSNorm. With two concurrent 32K/512 requests on 2 × T10 and the same scheduler settings, Muse INT4 prefill rises from **948 to 1,101 tok/s (+16.2%)**, and aggregate decode rises from **138 to 148 tok/s (+6.8%)** compared with post1.
- When new requests are prefilling alongside decode, Launcher uses 128-token chunks and schedules prefill every four steps by default to reduce interruptions in ongoing generation.
- Launcher reports the disk KV limitation before starting Muse text and image routes.

## v0.3.7-post1

2026-12-21

- Adds Muse-Glimmer SM75 embedding, RMSNorm and decode kernels adapted from
  finty1k0's PR #318. The default image now includes the kernels used by every
  Muse profile.
- Keeps NemoChonk on a separate nightly image built with `./build.sh --with-nemochonk`.
- Selects Humming for Muse NVFP4 W4A16 and W4A4 linear layers and FlashInfer
  FA2 for NVFP4 KV. The dual-stream TP2 profile uses a 2,048-token prefill
  batch to fit the two-T10 memory budget.
- Adds four-T10 Muse NVFP4 KV profiles and stages eligible INT4 KV prefill
  batches for FlashInfer on dual T10. [Muse-Glimmer profiles](profiles/muse15-30b/README.md)

## v0.3.7

### Muse-Glimmer 1.5 30B

- Adds text and image support with DFlash2/7 and automatic reasoning parsing for NVFP4 and fractional INT4 weights.
- On 2 × T10, NVFP4 weights support 320K with FP8 KV, or 600K single-stream and 2 × 260K with NVFP4 KV. [NVFP4 profiles and measurements](docs/muse-glimmer-benchmarks.md#2xt10--nvfp4)
- INT4 weights support FP8 KV or group-32 INT4 KV for global attention with FP16 KV for sliding windows. [2 × T10 INT4 profiles](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7/profiles/2xT10/muse15-30b/int4/README.md) · [4 × T10 INT4 profiles](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.7/profiles/4xT10/muse15-30b/int4/README.md)

### Build and launcher

- `./build.sh` builds the default SM75 image with vLLM 0.34.0 and CUDA 13.0 for Qwen4, Qwen3.8, Inkling 2 and Muse-Glimmer. NemoChonk Nano has a dedicated nightly image built with `./build.sh --with-nemochonk`.
- Docker mirror builds use the pinned digest for the selected target. Launcher displays the image and runtime version and honors `VLLM_NEMO_DOCKER_IMAGE` for custom NemoChonk builds.

### Credits

- Thanks to [@finty1k0](https://github.com/finty1k0) for the packed NVFP4 embedding implementation adapted for Muse-Glimmer on dual Tesla T10s. [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)
- Thanks to upstream vLLM, the NemoChonk implementation team and the contributors to PRs #300, #306, #307, #309, #310 and #312.

## v0.3.6

- Moves the runtime and test baseline to the official vLLM nightly
  `0.36.0rc1.dev217` (CUDA 13.2), pinned to the upstream image digest and
  commit. Updates SM75 runtime patches for the nightly APIs.
  [Upstream commit](https://github.com/vllm-project/vllm/commit/124544149d2b97548cbac09ded95dbe51da9255f)
- Adds a technology preview of the official NemoChonk-Nano-95B-A7B-Preview
  MXFP8/MXFP4 checkpoint on four 16 GiB Tesla T10 GPUs using PP4.
  Supports Humming quantized weights, FlashQLA and FlashInfer prefill,
  FULL_AND_PIECEWISE CUDA graphs, FP8 and NVFP4 target KV, and MTP/3.
- Adds five GPU-KV profiles covering 368K single-stream and 2 × 180K
  autoregressive text, 210K MTP text, 72K NVFP4 MTP text/image, and 56K
  FP8 MTP text/image. Fixes FP16 overflow in the SM75 vision encoder.
  A sixth experimental FP8 MTP text/image profile uses pinned host KV
  for two 500K streams. The latter passed capacity, standard throughput,
  concurrent throughput, and six text/image checks with experimental
  runtime overlays; validation on the integrated runtime remains pending.
  [Profiles and benchmarks](profiles/nemochonk-nano/README.md)
- Defaults NemoChonk chat to the Mistral reasoning parser, which keeps
  `[THINK]` blocks out of the answer content in both chat response modes.
- Restores browser access in Launcher LAN mode by default, including
  CORS and Private Network Access preflights. Advanced options allow
  restricting the origin list or disabling cross-origin access.
  [Launcher configuration](docs/non-interactive-launch.md)

NemoChonk model support builds on the upstream vLLM implementation and
Mistral AI's official preview checkpoint.
[Upstream implementation](https://github.com/vllm-project/vllm/pull/75326) ·
[Model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

## v0.3.5-post8

- Guards Qwen4 symmetric-memory collectives and direct DCP workspace creation
  on SM75 with a multicast capability check.
  [#300](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/300) · [#314](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/314)
- Adds opt-in GDN prefill warp tuning and direct reads from packed GDN
  verification inputs on SM75.
  [#306](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/306) · [#307](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/307)
- Pins the Qwen4 Engram table at its exact size and retains prompt state across
  reply block boundaries for GPU prefix caching.
  [#309](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/309) · [#310](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/310)
- Fixes SM75 Humming NVFP4 gate/up overflow and clears the GEMM1 output
  before CUDA graph replay. [#312](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/312)

## v0.3.5-post7

- Adds opt-in GPU prefix caching for the Qwen4-35B-A3B NVFP4 KV profile.
  The Launcher defaults to four images per request and lets users adjust the limit.
  Legacy Launcher state with the forced one-image limit migrates to the new default.
  [#305](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/305) · [Profile and validation](docs/qwen4-35b-a3b-2xt10-benchmarks.md#nvfp4-kv-capacity-and-throughput)

## v0.3.5-post6

- Adds experimental Qwen4-35B-A3B MoE Top-K controls in the Launcher and optional
  Token Alpha calibration on SM75. Includes Top-4 and Top-16 presets for 2 × T10
  with NVFP4 weights and NVFP4 KV. The checkpoint defaults to Top-8.
  [#304](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304) · [Profiles and benchmarks](docs/qwen4-35b-a3b-2xt10-benchmarks.md#experimental-routed-expert-count)

## v0.3.5-post5

- Qwen4 stability fixes from [#299](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/299).

## v0.3.5-post4

- Prefers Humming kernels on SM75 for Qwen4-35B-A3B, Qwen3.8-27B, and
  Qwen3.6-35B-A3B where the weight format and layer support them. Compatible
  kernels remain available through automatic selection.
- Prevents NVFP4 expert GEMM2 overflow on the SM75 Humming path by applying
  the global scale and routing weights in FP32 before writing FP16 results.
- Updates the dual RTX 2080 Ti Qwen4-35B-A3B community benchmark to
  v0.3.5-post4. The latest report measures 6,261 / 434 tok/s at 4K/128 and
  5,710 / 435 tok/s at 32K/512 with the 2 × 512K NVFP4 profile, which
  reported 1,042,962 startup GPU KV tokens.
  [Community benchmark](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/275#issuecomment-7575046249)

## v0.3.5-post3

- Adds Qwen4-35B-A3B NVFP4 KV support and a profile for 2 × T10.
  The validated 208,896-token window supports text and images with DFlash2 n=7.
  [Profile and benchmarks](docs/qwen4-35b-a3b-2xt10-benchmarks.md#nvfp4-kv-capacity-and-throughput)
## v0.3.5-post2

- Speeds up Qwen4-35B-A3B DFlash2 decode beyond its sliding window. At
  32K/512, single-stream decode rises from 316 to 350 tok/s with FP8 and
  from 322 to 360 tok/s with NVFP4 on 4 × T10. On 2 × T10, AutoRound INT4
  rises from 323 to 356 tok/s. Four-card dual-stream decode rises by
  8–9% across both weight formats at 32K/512. [#291](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/291)
- Enables the tuned Qwen4 prefill path for eligible NVFP4 TP2 setups.
  On 2 × T10, prefill rises from 2,621 to 5,206 tok/s at 4K/128 and
  from 2,440 to 4,158 tok/s at 32K/512. [#294](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/294)
- Repairs SM75 ModelOpt FP8 weight loading and adds opt-in GDN packing
  kernels. Thanks to @cghgoe for the fixes and optimizations. [#290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290) · [#293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293)

## v0.3.5-post1

- Fixes an SM75 NVFP4 Marlin MoE overflow by applying the global scale and
  router weight in FP32 before conversion to FP16. Thanks to @jemitoburt
  for the report, reproducer, and RTX 2080 Ti validation. [#286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286)
- Adds prebuilt SM75 Docker images published to GHCR from GitHub Releases.
  Thanks to @Arondight for the publishing workflow. [#280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280)

## v0.3.5

- Improves Qwen4-35B-A3B long-context and concurrent throughput. On 4 × T10
  with FP8 weights, 32K/512 single-stream prefill rises 105% and dual-stream
  prefill rises 126%. [v0.3.4-post1 benchmarks](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.4-post1/profiles/4xT10/README.md#qwen4-35b-a3b) · [v0.3.5 benchmarks](profiles/qwen4-35b-a3b/README.md)
- Expands the four-card FP8 profile lineup to 1 × 850K, 2 × 360K, and
  3 × 200K. [Qwen4 profiles](profiles/qwen4-35b-a3b/README.md)
- Speeds up the 2 × T10 AutoRound INT4 420K profile to 4,985 tok/s prefill
  at 4K/128. [Qwen4 profiles](profiles/qwen4-35b-a3b/README.md)
- Adds experimental Looped Qwen4 to the Launcher and groups experimental
  presets in a dedicated menu. [Experimental profiles](profiles/README.md) · [LoopedQwen by Jason Titus](https://github.com/jasontitus/loopedqwen)

Earlier dual RTX 2080 Ti Qwen4 profile validation was provided by Discord
user `t_h_e_c_h_e_f` and Bilibili user **小田切十三**. [Community benchmark](https://www.bilibili.com/opus/1278196741390204982)

## v0.3.4-post1

- Adds Qwen4-35B-A3B AutoRound INT4 support for 2 × T10 16 GiB with
  Marlin, FP8 KV, DFlash2 (n=7), and text and image inputs.
- Adds profiles for one 426,000-token conversation or two concurrent
  164,000-token conversations. At 32K/512, the profiles reach 1,744.88 /
  319.95 and 2,029.98 / 515.35 tok/s in prefill / decode, respectively.
  Context limits are verified against the startup KV pool. [Qwen4 profiles](profiles/qwen4-35b-a3b/README.md)
- The launcher detects AutoRound weights and filters Qwen4 profiles by
  the detected quantization.

## v0.3.4

- Tunes Qwen4 35B-A3B sparse index selection for SM75. Long prefill
  distributes query rows across two or four tensor-parallel ranks. Decode
  uses smaller score tiles, and single-request DFlash2 verification can
  split its query rows across a two-rank decode context group.
- Improves Qwen4 long-context performance. On 4 × T10 with NVFP4, a single
  request with 100K input tokens and 512 output tokens went from 1,506.43 to
  2,700.39 tok/s in prefill (+79.3%) and from 205.25 to 245.86 tok/s in decode
  (+19.8%). Compared with the same profile at 4K/128, the 100K run loses
  about 12% prefill and 18% decode throughput.
- Defaults to a fixed KV cache for Qwen GDN MoE on SM75 TP2 to address the
  Qwen3.6-35B-A3B FP8 262K startup failure. [#277](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/277)
- Selects LBNHC for Qwen3.8-27B TP2 × PP1 with DFlash2 and FP8 KV so FlashInfer
  can split packed KV pages. The launcher also resolves the layout for Qwen4,
  Flash Next, and Inkling profiles and honors explicit overrides. [#278](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/278)

## v0.3.3

- Falls back to NCCL shared memory when a Docker launch cannot verify GPU peer
  access within TP groups or between adjacent PP stages.
- Adapts Qwen4 35B-A3B to the vLLM v0.34.0 Docker runtime, including native
  chat rendering, reasoning, tool-call parsing, and FP16 execution on SM75
  with NVFP4 or FP8 weights and Marlin.
- Adds Qwen4 DFlash2/7 profiles for 2xT10 NVFP4 and 4xT10 NVFP4 or FP8.
  They use FP8 target KV, FP16 draft KV, and capture the pre-attention
  HyperConnection mix expected by the RadixArk draft.
- The 4xT10 NVFP4 profiles size the startup KV pool for 1 × 1,048,576,
  2 × 524,288, or 4 × 262,144 tokens. DCP=2 shards the long attention history.
  The extensible KV cache preserves the packed layout when rebuilding layer views.
- Adds automatic Qwen4 Engram placement. The launcher uses pinned RAM when
  loading the table leaves at least 32 GiB available and supports explicit
  RAM or SSD placement.

## v0.3.2

- Adds an experimental native vLLM DeepSeek V4.1 Flash 1017 Coder IQ2_XXS GGUF
  profile for 8 × T10 with TP8 + EP8, NVFP4/MXFP8/FP8 mixed KV, FP8 Marlin
  projections, sparse MLA, and piecewise CUDA Graph. Startup validation confirmed
  capacity for two 1,048,576-token sequences. The experiment guide records AR and
  experimental DSpark `n=7` benchmarks with prompts up to 32K.
- Restores the reference MXFP8 activation rounding before the grouped
  attention output projection and adds the SM75 sparse MLA, Indexer, Engram,
  grouped-prefill, and DeepSeek loader integration used by the profile.
- Adds CUDA IPC P2P checks before multi-GPU startup. Failed TP checks fall back
  to NCCL shared memory while preserving custom all-reduce where the topology
  remains valid.
- Fixes prefix-cache handling for DeepSeek, Inkling 2 Mini, and Qwen Flash
  Next. Validates Qwen Flash Next GGUF with TP2 × PP2 on four T10s.
- Records DeepSeek cache validation and output quality checks in the [DeepSeek V4.1 guide](profiles/deepseek-v41-flash-1017/README.md).

## v0.3.1

- Adds Qwen3.8 Flash Next profiles for eight T10s with NVFP4 and four T10s with
  experimental UD-Q2_0 and ISTA GSQ-RCO Coder IQ1_M GGUF. All profiles use
  DFlash2 with seven draft tokens, DCP=2, and FP8 KV. UD-Q2_0 offers one
  262,144-token slot. IQ1_M offers three 262,144-token slots, and NVFP4
  offers three 240,000-token slots.
- Adds a launcher PLE placement setting for SSD direct reads and pinned host
  memory. SSD is the default.
- Adds experimental Flash Next GGUF options for QSA active KV in pinned RAM
  or GPU-first overflow, routed-expert RAM placement, and GPU caching for
  repeatedly routed experts during single-token decode.
- Adds a Docker base-image mirror option that retains the official AMD64 digest.
- Excludes `profiles/local` from the official profile matrix check.

## v0.3.0

- Adds an experimental Docker runtime based on the official vLLM v0.34.0
  release image with the SM75 FlashQLA prefill extension, FlashInfer FP8 KV
  compatibility, and a fixed KV cache default for local Qwen GDN on SM75 TP2.
- Removes the bundled vLLM source tree and native build tooling from 0.3.x.
  The build, launcher, and update commands manage Docker deployments. Native
  source builds are available in the 0.2.x release line.
- Uses FlashInfer for TurboQuant prefill on SM75. Records Docker results for
  the 2xT10 Qwen3.8-27B-INT4 MTP/3 profiles with FP8, TQK8V4 and TQ4NC KV.
- Validates the shipped 4xT10 throughput profiles on the Docker runtime.
  Uses BLHNC pages and batched DFlash verification for TurboQuant and unit
  cache scales for unquantized compressed-tensors KV.
- Groups TP4 Qwen DFlash2 target layers independently of the draft layer
  count to recover usable KV capacity on SM75.
- Includes Inkling 2 Mini support in the default Docker build, using the
  upstream model implementation and lvb-s's SM75 port. Adapts image
  preprocessing and vision profiling to vLLM v0.34.0, and adds DFlash2/7
  draft support.
- Records Inkling 2 Mini AR, DFlash2/7 and DSpark/7 profile results in the
  hardware guides for T10 and dual RTX 2080 Ti. The dual 2080 Ti results
  cover one to four concurrent image requests per route and use the
  patched runtime extracted from the Docker image.
- Uses repeated `1 2 3 4` continuation for launcher startup benchmarks and
  reports failed benchmark requests in the startup performance log.
- Renames the Qwen3.8-27B and Qwen3.6-35B profile directories to `qwen38-27b`
  and `qwen36-35b`. The launcher resolves the previous paths. The hardware
  guides report the current Docker measurements and test environment.

## v0.2.2-post3 - 2026-10-01

Patch release following `v0.2.2-post2`.

### Optional local SSD prefix KV persistence (#243)

Adds experimental, opt-in prefix KV persistence on local SSD through the
launcher, with checkpoint fingerprints and stable hashes for reuse across
restarts. Cache recovery was validated after a host reboot on 4xT10 and after
service restarts on dual RTX 2080 Ti MTP4 and DFlash2 routes.

### Hybrid Mamba prefix-cache correctness (#241)

Restricts fine-grained Mamba prefix hits to backends that can restore their
recurrent state, including for Mooncake Store; GDN/FlashQLA uses block-aligned
hits while FlashKDA retains supported fine-grained reuse. The growing-prefix
reproducer passed 40/40 checks on both 4xT10 and dual RTX 2080 Ti routes.

### Launcher interaction and GPU topology (#244)

Adds confirmed Esc cancellation during startup, wraparound menu navigation,
separate histories of up to 10 local target and draft directories, and
topology-aware TP grouping and PP stage ordering with P2P checks.

## v0.2.2-post2 - 2026-09-26

Patch release following `v0.2.2-post1`. This release further strengthens
DFlash2 prefix-cache replay and target-state handling.

### DFlash2 prefix cache and target state

- Retains DFlash2 target replay state across prefix-cache reuse and alternating
  prefill/decode requests, so reusable target state is not lost between turns.
- Restores the configured target Mamba speculative state pages for DFlash2 and
  DSpark while keeping draft KV pages in their independent pools.
- Accounts for the resident replay and hashed-boundary pages together with the
  target speculative pages in Mamba align mode, keeping target block tables and
  KV capacity consistent during speculative replay.
- Adds regression coverage for prefix-cache replay and DFlash target state
  sizing and accounting.

## v0.2.2-post1 - 2026-09-26

Patch release following `v0.2.2`, based on the latest `main` runtime.

### DFlash and hybrid Mamba correctness

- Keeps requests that already emitted decode tokens active while a later request
  continues chunked prefill, preventing unnecessary decode pauses.
- Stops reserving speculative Mamba state pages for DFlash2 and DSpark target
  KV, while retaining the resident replay state required by align mode.
- Preserves hashed Mamba align boundary state across decode and releases only
  obsolete unhashed blocks, keeping DFlash target prefix-cache entries reusable.
- Preserves restored-token accounting through the following DFlash decode step.

### Profiles and validation

- Adds four validated 2xT10 Qwen3.8-27B INT4 W4A16 MTP3 routes covering FP8 KV,
  TQ4NC, TQK8V4, text-only, and text-image serving.
- Adds focused scheduler, KV sizing, and prefix-cache regression coverage for
  the repaired paths.

## v0.2.2 - 2026-09-25

Incremental release from the validated `v0.2.1` SM75 serving snapshot
(`b296055efd`) through the current `main` branch. This release focuses on
correctness and reproducibility for Qwen3.8 hybrid Mamba serving on Turing
GPUs, and introduces the published runtime identity `vllm-def-cu130`.

### Prefix caching and speculative decoding

- Reuses DFlash2 target KV across prefix-cache hits and retires replaced
  hashed Mamba states at aligned prefill boundaries.
- Fixes FP8 KV hybrid prefix hits when the Mamba block size equals the hash
  block size, including the 1648-token SM75 route.
- Preserves request-row boundaries and hardens FULL-graph padding during
  speculative replay.
- Keeps SM75 DFlash2 tensor-parallel reductions in one scale domain.

### MTP, GDN, and TurboQuant correctness

- Prevents late prefills from pausing active MTP decode and preserves exact
  verifier KV when a late prefill joins an MTP batch.
- Fixes the hybrid-Mamba prefill barrier livelock and adds explicit alignment
  limits and tail-cohort coverage.
- Stabilizes TurboQuant verifier logits across late prefills and fails closed
  when adaptive query boundaries cannot be honored.
- Partitions stateful Qwen GDN forward execution and fixes SM75 GDN/DFlash
  speculative quality regressions.

### SM75 runtime and launcher

- Prevents unsupported CUTLASS FP8 dispatch on SM75 by selecting the supported
  fallback path.
- Adds safer FULL-graph padding and trace controls for the SM75 runtime.
- Makes the launcher load the model's generation configuration by default.
- Synchronizes renamed validated profile references and refreshes the shipped
- Adds the validated 4xT10 W8A16 FP8KV DFlash2 text-only route at 2x220K.
- Keeps FlashInfer MTP draft metadata correct across metadata rebuilds and
  preserves eager MTP execution for the SM75 compatibility path.

## v0.2.1 - 2026-09-19

Stable release for the CUDA 13 / PyTorch 2.13 SM75 line.

- Promotes the validated SM75 serving routes and profile set from the RC.

## v0.2.1-RC1 - 2026-09-18

Release candidate for the CUDA 13 / PyTorch 2.13 SM75 line.

- Adds validated DFlash2 routes, fused Triton grouped convolution, stable SM75
  FlashInfer FA2 graph buffers, and live metadata refresh for FULL graph replay.
- Fixes concurrent speculative graph sizing, automatic prefill alignment,
  independent target/draft KV pools, and concurrent MTP FA2 execution.
- Generalizes qualified PCIe custom all-reduce to 2–16 GPUs and improves the
  CUDA 13 Torch/Triton mirror build path.
- Converges profiles on validated routes, requires explicit KV precision, and
  removes unsupported concurrency presets.
- Moves profiles to a flat hardware/model/weight route layout and makes `fast`
  the launcher default startup mode.

## v0.2.1-pre4 - 2026-09-14

Nightly-alignment candidate based on upstream `b23433088b`
(`v0.29.1rc0-33`).

- Adopts upstream replacements for previously local runtime fixes and retains
  only the SM75-specific FlashQLA, TurboQuant, parser, and rendezvous paths.
- Keeps `humming-kernels[cu13]==0.1.13` for INT6/AutoRound loading.

## v0.2.1-pre3 - 2026-08-27

Validated true-concurrency candidate for dual RTX 2080 Ti.

- Adds packed-varlen FlashQLA, prefill batch alignment, bounded TurboQuant
  wrapper caching, and long-context workspace handling.
- Improves reasoning/tool parsing, Mamba/offload boundaries, GPU selection, and
  single-node process rendezvous.
- Validates the documented NVFP4 concurrency route and the associated parser,
  serving, TurboQuant, offload, and FlashQLA paths.

## v0.2.1-pre2 - 2026-08-21

First validated preview based on upstream vLLM `v0.27.1`.

- Adds Qwen3.8 FP8/NVFP4 profiles, TP/PP launcher selection, stricter preflight
  checks, and the required SM75 FlashInfer/FlashQLA compatibility paths.
- Ports the validated reasoning, tool-call, CUDA Graph, and TurboQuant fixes to
  the newer runtime architecture.
- Validates the documented dual-2080-Ti TP=2 routes; broader PP and additional
  long-context routes remained experimental.

## v0.2.1-pre

Initial CUDA 13.0, PyTorch 2.13, Python 3.12, and SM75 migration snapshot based
on upstream vLLM `v0.27.1`.

Thanks to upstream vLLM and its contributors. Fork release and validation work
is maintained by [@weicj](https://github.com/weicj), with contributions from
the project community.
