# Changelog

This changelog tracks releases of vLLM 2080 Ti Definitive Edition separately from upstream vLLM releases.

## v0.3.8

2026-12-26

- Integrates the 14 open PRs #331, #332, #333, #334, #336, #337, #338, #339, #340, #341, #342, #343, #345 and #347 into the `vllm-2080ti:0.3.8-vllm0.34.0` release image.
- Adds a model-agnostic SM75 W4/W8 × INT8 activation operator (`docker/sm75/runtime/w_int8/`, `vllm_sm75_wint8`, `libsm75_wint8.so`) with a thin Humming integration (`docker/sm75/patches/humming/sm75-wint8.patch`, `VLLM_SM75_WINT8_LINEAR=auto|force|off`, explicit `--quantization sm75_wint8`). The integration pass supports symmetric compressed-tensors W8 (`int-quantized`) and offset-binary W4 (`pack-quantized`) with channel/group/tensor scales and falls back to Humming for unsupported schemas; default `auto` promotes only eligible W4 layers and leaves W8 (`int-quantized`) layers on Humming unless forced or selected explicitly. Follow-up optimization adds a per-channel activation-quantizer fast path, 8-chunk prefetch and direct code stores; standalone tests cover 340 W4/W8 shape/group/bias/CUDA-Graph cases plus vLLM linear and default-dispatch checks. Forced generic W8 on Muse INT8 TP4 (T10s 8, 9, 12, 13, FP8 KV, matched controls) measured 1,285.13 / 137.91 tok/s at 4K/128 and 1,435.75 / 140.48 at 32K/512 versus 1,320.28 / 143.56 and 1,477.88 / 145.34 for Humming (2.7–2.9% slower prefill, 3.3–3.9% slower decode), so shipped Muse INT8 profiles keep the Humming route by default; final default `auto` validation on Muse INT8 TP4 (T10s 6–9, FP8 KV) measured 1,317.77 / 151.39 tok/s at 4K/128 and 1,452.18 / 153.06 at 32K/512 with no generic W8 dispatch and passing image-card/continuation probes. Muse INT4 test-image regression on T10s 8–9 measured 2,508.28 / 180.03 at 4K/128 and 2,487.50 / 179.86 at 32K/512 versus baseline 2,439.53 / 178.05 and 2,457.83 / 180.47 with the same 1,561,356 startup KV tokens; image-card and continuation checks passed.
- SM75 FlashInfer FA2 selects 64-row Q tiles for packed query lengths 65–128 with 128-dim heads and 1-byte (FP8/FP4) KV via `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch`, adapted from `lepoulet1/VLLM-SM75-lepoulet` commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7` (Apache-2.0). The Dockerfile also uses a versioned header include so existing host JIT caches rebuild affected modules. Matched 2 × T10 Muse-Glimmer FP8-KV DFlash2/7 runs measured decode 186.21 → 189.24 tok/s (+1.63%) at 4K/128, 189.00 → 193.24 (+2.24%) at 4K/512, 187.88 → 193.35 (+2.91%) at 4K/1024 and 189.02 → 193.74 (+2.49%) at 32K/512; prefill stayed within run-to-run noise, full token outputs matched on fixed and natural prompts, and direct probes kept non-target shapes unchanged. Details in [Muse-Glimmer benchmark results](docs/muse-glimmer-benchmarks.md).
- Muse-Glimmer 1.5 30B removes fixed `KV_CACHE_MIB` budgets from its NVFP4, FP8 and INT4 profiles and the INT8 TP2 × PP2 profile and lets vLLM size the GPU KV cache from available memory. All shipped NVFP4/FP8/INT4/INT8 profiles accept text and images; the previous text-only presets are removed.
  - The Muse vision MLP is tensor-parallel sharded across TP ranks (`vision-mlp-tp.patch`), reducing per-GPU model loading from 12.09 GiB to 10.68 GiB on 2 × T10 and from 12.68 GiB to 10.58 GiB on 4 × T10 FP8 TP4. Low-memory multimodal profiles set the new route profile key `SKIP_MM_PROFILING=1` to avoid the multimodal profiling peak while keeping the vision tower active at inference. Images are capped at 512 tokens via `MM_PROCESSOR_KWARGS`.
  - 2 × T10 TP2 NVFP4 KV (text and image): 1 × 1M, 2 × 750K, 4 × 375K and 8 × 170K; FP8 KV (text and image): 1 × 900K. The native model limit is 1,048,576 positions; the earlier 2M-token 2 × 1M/4 × 512K/8 × 256K presets required text-only execution and are replaced.
  - 4 × T10 NVFP4 KV (text and image): TP2 × PP2 at 4 × 1M and 8 × 512K; TP4 at 2 × 1M, 4 × 512K and 8 × 256K.
  - 4 × T10 FP8 weights and KV (text and image): TP2 × PP2 at 1 × 1M and 2 × 560K; TP4 at 1 × 1M.
  - Automatic-KV profiles use `GPU_UTIL=0.94` unless headroom is needed: `0.93` for the 2 × T10 8 × 170K profile, `0.92` for the TP2 × PP2 4 × 1M and FP8 profiles and the FP8 TP4 1 × 1M profile, `0.91` for the INT8 TP2 × PP2 2 × 750K profile, and `0.90` for the TP2 × PP2 8 × 512K profile and all three 4 × T10 TP4 NVFP4 profiles.
  - INT4 profiles use automatic KV sizing with the staged FlashInfer prefill budget. INT8 Coder393 profiles select vLLM's Humming W8A8 engine (`QUANTIZATION=humming`), with an SM75 Humming epilogue patch that applies channel scales before narrowing INT32 accumulators to FP16; the Dockerfile applies `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` so the v0.3.8 image includes the fix and avoids the unpatched INT8 TP2 × PP2 output collapse. Both INT8 profiles were retested on 4 × T10; TP2 × PP2 adds a 31/21 layer split, automatic KV sizing at `GPU_UTIL=0.91` (10.57/10.65 GiB per stage, 3.18 GiB KV, 1,512,735 tokens) and 2 × 750K context, while TP4 keeps its fixed 1,408 MiB KV budget, and both profiles passed image-card, semantic and 65,158-token natural-filler chat retrieval checks at their configured concurrency.
  - Image-card OCR/color/shape smoke checks passed on 2 × T10 NVFP4/INT4 and 4 × T10 FP8 TP4 routes. Measured startup capacities and launcher-standard 4K/128, 32K/512 and full-concurrency 128/8096 results are recorded in [Muse-Glimmer benchmark results](docs/muse-glimmer-benchmarks.md) and [Muse-Glimmer profiles](profiles/muse15-30b/README.md).
- Qwen4 adds the experimental DSpine2 SM75 route (#331), tuned TP2 × PP2 and TP4 profiles with MTP/DFlash2 and NVFP4 KV (#333), and a scheduler guard for stripped multimodal encoder payloads (#347).
- Launcher stops only the selected service (#336), adds a read-only CLI throughput monitor and allocated KV display on the home service status (#338), adds DP selection before TP/PP layout (#339), inherits the global Prefix Cache setting (#340), and adds general per-request activation steering via `vllm_xargs` (#337).
- Muse and NemoChonk runtime fixes skip inactive quantized Muse vision tower weights (#334), keep the quantized DFlash2 draft residual in FP32 (#343), accelerate Muse INT4 group32 decode with SM75 MMA split-KV (#345), validate the original Muse Coder393 INT8 W8A8 4 × T10 profiles (#332) and retest them with the Humming engine and SM75 epilogue scale fix, and fix NemoChonk SM75 host KV CUDA graph capture and output variation (#341, #342).
- Adds the `INKLING_PREFIX_TILE` route profile key for Inkling 2 Mini, with all shipped Inkling profiles defaulting to `16384`. The SM75 attention patch reads `VLLM_INKLING_PREFIX_TILE` (positive integer, default `16384`) to configure full-attention prefix prefill tiles; the launcher validates and forwards the resolved value to the container, including `--set` overrides, and the Nemo override patch keeps identical behavior.
- NemoChonk SM75 sparse MQA prefill splits contexts that exceed `NEMO_FLASHINFER_STAGING_MIB` into bounded staged FlashInfer FA2 segments for both FP8 and NVFP4 KV and merges partial outputs by natural-log LSE; the setting is now the per-segment scratch budget. The SM75 indexer keeps `NEMO_INDEXER_PREFILL_MAX_TOKENS` as the single-tile threshold and batches queries across bounded score tiles for longer contexts. On 4 × T10, 116,972-token NVFP4 prefill rose from 2,105 to 3,392 tok/s and 46,803-token FP8 from 2,272 to 4,738 tok/s.
- Muse INT4 segmented FlashInfer prefill splits prefixes above `MUSE_INT4_FLASHINFER_STAGING_MIB` into bounded chunks and merges float32 base-2 LSE online-softmax states; on 2 × T10 the 1 × 1M profile raised 128K/16 cold prefill from 175.3 to 1,712.1 tok/s (9.77×) while 4K/32K stayed within run-to-run noise.
- Adds opt-in SWA next-turn KV retention for prefix-cached multi-turn requests (`docker/sm75/patches/kv_cache/swa-next-turn-retention.patch`, `VLLM_SWA_NEXT_TURN_RETENTION=1`, global launcher options `--prefix-cache-retention-interval` and `--prefix-cache-next-turn-retention`; off by default, requires prefix caching, skipped for EAGLE/MTP). Adapted from [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7` under Apache-2.0. On Superserver T10s 6–7 with Muse-Glimmer 1.5 30B INT4 TP2, DFlash2/7, fast mode, prefix caching enabled, retention interval 17,920 and greedy decoding over three seeds, turn-2 prompt-cache reuse rose from 6,848 to 7,040 tokens on a 7,094-token prompt (uncached 246 → 54) and turn-3 reuse from 7,040 to 7,104 tokens; mean turn total was 0.615 → 0.545 s (turn 2) and 0.382 → 0.320 s (turn 3), while two cold 150-token decode cases measured 159.9 vs 160.5 tok/s. Turn-1 and decode outputs were token-identical; multi-turn greedy responses diverged after shared prefixes because cached and recomputed KV paths are not numerically identical. Adds `tests/standalone_tests/test_swa_next_turn_retention.py` and `tests/standalone_tests/launcher_prefix_cache_retention.sh`.
- Adds the Muse-Glimmer INT4 W4A8 FP8-KV 2 × 262K TP2 profile (`profiles/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env`; `KV_CACHE_DTYPE=fp8`, `GPU_UTIL=0.91`, `MAX_BATCHED_TOKENS=1024`, `MAX_NUM_SEQS=2`, `SKIP_MM_PROFILING=1`, DFlash2/7), adapted from [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) commit `7851c990` (Apache-2.0) to the repository route schema and automatic KV sizing. On T10s 10–11 with `vllm-2080ti:0.3.8-agent-muse-int4` built from the review worktree, it allocated 873,434 startup KV tokens (3.33× 262,144; launcher admission check passed) and passed text and image-card OCR/color/shape smoke checks. Matched against the shipped `dflash2-int4kv-2x650K-text-image.env` route on the same T10s and method (fast mode, DFlash2/7, FP16 draft KV, prefix caching disabled, 512/1 scheduler, synthetic ` 1 2 3 4` continuation, `tools/profile_request.py`), FP8 KV measured 2,396.41 / 195.51 tok/s at 4K/128 (three-run median), 2,474.94 / 189.76 at 32K/512 and 339.89 tok/s 2-way concurrent decode versus 2,400.60 / 178.97, 2,489.34 / 176.73 and 304.23 for INT4 group32 KV (startup 1,381,687 tokens). The FP8-KV route also passed 128K/16 cold prefill at 1,696.20 tok/s (77.27 s TTFT), whereas the 2 × 650K baseline OOM'd at that length with its shipped 0.91 utilization. All measured continuations matched and zero KV preemptions were recorded.
- Release metadata moves to `VERSION=0.3.8` and `PROJECT_RELEASE.env` release `0.3.8`; old Muse profile filenames remain resolvable through launcher aliases.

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
