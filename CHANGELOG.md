# Changelog

This changelog tracks releases of vLLM 2080 Ti Definitive Edition separately from upstream vLLM releases.

## v0.3.11

2027-01-02

Release image `vllm-2080ti:0.3.11-vllm0.34.0`, integrating PRs #412, #413,
#414, #415, #417, #418, #419, #420, #422, #423, #424, #425, #426, #427,
#428, #429, #431, #433, #434, #436, #437, #438, #439, #440, #441, #442,
#443, #444, #445, #446, #447, #448, #449, #450, #452, #453, #454, #455,
#456, #457, #460 and #461.
Optional NemoChonk image `vllm-2080ti:0.3.11-nemo-vllm0.36.0rc1.dev217`.

### Muse-Glimmer 1.5 30B

- **Tiered INT4 W4A8 profiles:** reorganizes all Muse profiles first by quality
  tier and then by quantization under
  `profiles/muse15-30b/{quality,normal,fast,aggressive}/`, without removing any
  existing profile. `quality/` holds the all-off baselines for INT4 W4A8,
  NVFP4 W4A16, INT8 W8A8 and FP8 W8A16; `normal/` is the default INT4 tier
  with DFlash plan-ahead only: on the validated 2 × 16G profiles (2 × 400K,
  2 × 500K, 1 × 1M and 4 × 220K) it has bit-identical output and about
  +11–14% decode, while the 2x22G 3 × 1M profile uses the same tier and switch
  set but still needs 22 GiB hardware validation; `fast/` adds the W4A8
  output-gate merge on a 2 × 350K
  budget (bit-identical output, about +17–20% decode, +0.50 GiB/GPU, 723,434
  startup KV tokens); `aggressive/` enables all three switches on the existing
  2 × 350K and 3 × 220K routes (about +22–30% decode, trajectory changes
  possible on some open-ended tasks). Both `fast/` and `aggressive/` also add
  4 × 350K (4-way) and 8 × 170K (8-way) NVFP4-KV profiles for higher
  concurrency. Legacy flat profile paths still resolve,
  and profile validation, launcher metadata and console ranking/docs were
  updated.
- **DFlash plan-ahead:** adds opt-in single-request FlashInfer `fa2`
  verification schedule planning via `VLLM_DFLASH_PREP_SEQ_LENS=1`, with mode
  `2` verifying reused plans against exact lengths. It applies to CUDA-graph
  steps where draft tokens fit within one KV page, keeps outputs
  bit-identical and adds fail-closed bounds, slot-upload event tracking,
  layout invalidation and non-CUDA-graph fallback handling; measured decode
  gain is about +11–14%, with lazy ~2 MiB GPU + 2 MiB pinned host per active
  wrapper. The environment default remains `0`. (PR #426, split from #416)
- **Opt-in W4A8 output-gate merge:** adds
  `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1` (default off) to merge the W4A8 output
  gate into `qkv_proj`. The default stays off because the first-forward
  `torch.cat` costs ~0.50 GiB/GPU in allocator fragments and reduces FP8 KV
  capacity by about 16.7% on 2 × T10; merged gate metadata is cleared after
  merging. (PR #425, split from #416)
- **Opt-in Triton non-causal split-K:** adds
  `VLLM_TRITON_NONCAUSAL_SPLITK=1` (default off) for the Triton
  unified-attention 3D split-K path on uniformly non-causal multi-token
  queries; split-K merging can change low-order FP16 rounding and greedy
  trajectories on some open-ended tasks. (PR #427, split from #416)
- **W4A8 runtime hardening and staged prefill pool:** retains a bounded
  high-water staged FlashInfer prefill wrapper pool across batch sizes;
  W4A8 fused guards now return `cudaErrorInvalidValue` instead of aborting,
  reject overlapping buffers and null flags, validate GEMM shapes, and pass
  explicit stream IDs through quantize/GEMM paths. (PRs #414, #418)
- **Inference-mode quant cache:** `fractional_q4` and SM75 WINT8 activation
  caches handle inference tensors without per-call `_version` exceptions,
  reuse only explicit `qkv_proj`/`output_gate_proj` pairs within the same
  forward context with per-workspace generation/stream keys, and clear on
  fallback/prequant paths. (PR #413)

### Qwen4

- **QSA paged kernel validation:** validates output shape, page size, cache
  alignment/strides and base-pointer alignment in the SM75 QSA paged kernel;
  zero-row calls return before cache checks. (PR #422)
- **QSA hot-path guards:** caches SM75/platform/env capability checks and
  deterministic top-k fallback failures, and logs decode capture/eager routes
  once. (PR #415)
- **KV calibration validation:** caches KV calibration hooks, validates loaded
  scales and checks the calibration prepare path once per layer. (PR #417)
- **Environment precedence:** explicit Qwen4/Muse environment overrides win
  over launcher-injected defaults; empty exported values are treated as unset
  and not forwarded; Flash Next keeps explicit
  `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`; Muse staging uses the effective
  resolved value. (PR #420)

### Sampling and runtime safety

- **Sampler list limits:** rejects overly long `allowed_token_ids`,
  `logit_bias`, `stop_token_ids` and related sampler lists with HTTP 400 before
  they can terminate the engine, on both default and Nemo sampling paths.
  (PRs #412, #423)
- **Trace replay limits:** rejects oversized trace replay token lists before
  request processing. (PR #419)

### Launcher and console

- **Runtime image reuse by content fingerprint:** `build.sh` labels runtime
  images with a fingerprint of the SM75 build context, base image and
  upstream version. When the current version tag is missing, Launcher and
  Console automatically reuse a local image with the same runtime
  fingerprint instead of prompting for a rebuild; host-only version bumps no
  longer require rebuilding. Images built before the label existed are
  matched through a legacy version ledger, and explicit
  `VLLM_DOCKER_IMAGE`/`VLLM_NEMO_DOCKER_IMAGE` overrides still win.
- **Muse tool-call parser default:** with `ENABLE_AUTO_TOOL_CHOICE=1` and no
  explicit `TOOL_CALL_PARSER`, Muse Glimmer now defaults to `muse_glimmer`
  (Qwen4 keeps `qwen4`, other families keep `qwen3_xml`); the menu follows
  the family, stale defaults are replaced without overwriting a saved custom
  parser, and explicit overrides still win. (PR #429, contributed by
  @cebeh0)
- **Saved profile schema:** accepts saved runtime-policy keys
  (`SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, `LIVE_METRICS`,
  `QWEN4_SM75_DEFAULT_KV_SCALES`,
  `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`) and `QWEN4_LOOP=1` user
  profiles, with matching validation and schema tests. (PR #424)
- **Console improvements:** shows three randomized chat prompts per window,
  paginates expanded chat windows, adds chat code/HTML block copy and Chat
  temperature/model-aware thinking controls, improves chat presets, monitor
  cadence and instance ports, shows DP replica notices and instance
  management labels, drops stale profile state on load, and shows objective
  host-memory availability.
- **Chat HTML benchmark prompts and local export:** replaces the simple Chat
  suggestions with 48 popular frontend HTML benchmark prompts (711 rainy-night
  store, sakura station, voxel pagoda, pelican bike, bottle sea, fishing
  harbour, floating train station, cloud railway bridge, glass peacock, snow
  globe, undersea city and more) shown as short labels; clicking a candidate sends the
  complete single-file HTML prompt immediately. Code/HTML blocks expose Copy
  and Save (also `Y`/`S`, even when collapsed); Save writes local
  `.html`/`.svg`/language-appropriate files to the Chat export directory in
  System → Runtime & paths (defaults to the active instance log directory,
  `run-logs` for the main instance, matching benchmark reports;
  `LAUNCHER_CHAT_SAVE_DIR` as an environment fallback). The Chat top bar now
  offers Change prompts and Clear all, and monitor sampling/polling is smoother
  with single failure tolerance.
- **Opt-in repetition penalty:** adds `REPETITION_PENALTY` /
  `--repetition-penalty` (default off; the bare flag enables `1.05`, custom
  values are accepted) forwarded to vLLM as an `--override-generation-config`
  default while explicit per-request sampling still wins. (PR #460)
- **Thinking history controls:** shares thinking-history policy controls
  between Console and Launcher and defaults thinking history off for Qwen4 MoE
  and Muse through the runtime `thinking-history.patch`. (PR #461)
- **Documentation:** root READMEs organize Muse presets by weight type and
  quality tier, show the 0.3.11 four-tier real-task result table above the
  profile tables, and link each model's card to its own profile guide; channel
  links were simplified. (PRs #454, #455, #456, #457)

### Other changes

- **Repository and CI governance:** enforces contributor PR target branches,
  validates pull-request merge refs, requires runtime-quality evidence for
  runtime/profile changes, adds automatic development-version sync, and
  cleans up integrated topic branches after 24 hours.
- Adds standalone tests covering sampler list limits, W4A8 alias/shape/flag
  guards, activation-cache reuse, DFlash plan-ahead fallbacks, Muse profile
  tiers and legacy aliases, saved profile schema, and console behavior.

### Credits

- Thanks to @cebeh0 for the default-image sampler list-limits guard
  (PR #412) and the Muse Glimmer tool-call parser fix (PR #429), and to
  @coolio986 for the original Muse INT4 DFlash2 decode work (PR #416), split
  into PRs #425, #426 and #427.

## v0.3.10

2027-01-01

Release image `vllm-2080ti:0.3.10-vllm0.34.0`, integrating PRs #393, #401,
#402, #403, #404, #405, #406, #407, #408, #409, #410 and #411.
Optional NemoChonk image `vllm-2080ti:0.3.10-nemo-vllm0.36.0rc1.dev217`.

### Qwen4

- **Calibrated FP8 KV scales enabled by default:** all Qwen4 `fp8`/`fp8_e4m3`
  routes now select bundled per-layer scale files by checkpoint identity
  (`config.json` sha256 with model/quantization fallback), covering
  Qwen4-35B-A3B FP8, NVFP4-RadixArk and W4A16-AutoRound checkpoints. Explicit
  `VLLM_SM75_KV_SCALE_FILE` overrides the default, and
  `QWEN4_SM75_DEFAULT_KV_SCALES=0` disables it; unrecognized checkpoints still
  warn, and FP16 KV quality routes ignore scale injection. Adds opt-in
  `VLLM_SM75_KV_CALIBRATE_OUT` collection and `tools/build_qwen4_kv_scales.py`;
  calibration and scale injection are mutually exclusive, and calibration is
  TP-only (`DP_SIZE=1`, `PP_SIZE=1`). Looped routes use the base checkpoint's
  bundled scales.
- **Qwen3.8-Flash-Next FP8 KV scales:** the bundled manifest covers both the
  `Qwen3.8-Flash-Next-NVFP4-NVIDIA` checkpoint
  (`qwen38-flash-next-nvfp4-nvidia.json`, 12 QSA layers calibrated on
  8 × T10 / TP8 / FP8 KV) and the GGUF profiles' shared base config
  (`qwen38-flash-next-gguf.json`), which inherits the NVFP4-NVIDIA scales as a
  base-model baseline; exact GGUF weights were not separately calibrated.
  Both are selected by checkpoint identity, and explicit
  `VLLM_SM75_KV_SCALE_FILE` overrides them.
- **Opt-in SM75 WMMA QSA decode indexer:** adds
  `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1` (default off, with Triton retained as
  the fallback) for Qwen4 SM75 tuning routes with FP16 `(4, 128)` query and
  1–8 decode rows; unsupported shapes keep Triton, safety diagnostics force it
  off, and non-SM75 compatibility suppresses it. Launcher exposes
  `QWEN4_QSA_INDEXER_DECODE_WMMA=0|1` in the Qwen4 MoE runtime menu with a
  dependency on `QWEN4_SM75_TUNING`: enabling WMMA enables tuning,
  `QWEN4_SM75_TUNING=0` disables WMMA, and ineligible routes keep WMMA off.
  On 0.3.10-dev1, 64K decode rises 4.0–5.1% across INT4 TP2, FP8 TP4 and NVFP4
  TP2, with prefill and short-context decode within noise; production
  `/v1/chat/completions` needle/math probes pass ON/OFF with bit-identical
  needle hashes. Ported from PR #292.
- **HC-SP restricted to PP1:** `QWEN4_HC_SP=1` now fails fast on PP>1 and
  Launcher only enables HC-SP on validated PP1 routes.
- **KV-precision comparison:** records matched FP8 KV (with bundled calibrated
  scales) versus NVFP4 KV on RadixArk NVFP4 weights: NVFP4 KV is 7.0–7.6%
  faster at 32K prefill while FP8 KV decode is about 4.2–4.6% higher; the
  existing 208K NVFP4-KV profile remains the deployment preset.

### Muse-Glimmer 1.5 30B

- **INT4 3 × 1M image route:** updates the 2 × 2080 Ti 22G TP2 profile to
  `GPU_UTIL=0.88`; benchmark results for this profile are not published yet.

### Launcher and console

- **Profiles as route references:** removes `MODEL_FAMILY`, `MODEL_VARIANT` and
  `QUANTIZATION` from all 127 shipped profiles and derives them from
  `MODEL_DIR` (`config.json`, GGUF metadata, `hf_quant_config.json`,
  `params.json`) through the shared `tools/launcher_model_metadata.py`.
  Explicit CLI/environment overrides still win, legacy profile metadata is a
  fallback only, and mismatches no longer reject launchable routes. The console
  derives checkpoint metadata, replaces stale legacy profile values on reload,
  ignores model-specific fields from cross-family profiles, and omits derived
  metadata when saving profiles.
- **Host memory check:** Launcher now warns instead of blocking startup when
  free host memory is below the estimate.
- **Stable and dev update channels:** `update.sh` defaults to the latest stable
  GitHub release and adds `--dev` / `--channel dev` tracking of the repository
  dev branch with its `VERSION` and recent commits. The console exposes a
  Stable/Dev selector (`S` / `D`), persists the choice, and supports archive
  and Git updates for both channels.
- **Profile schema updates:** updates validation and schema expectations for
  metadata-free profiles, dev-version README links and Muse INT4 `GPU_UTIL`
  changes.

### Other changes

- Adds SM75 WMMA QSA decode-indexer parity/fallback tests plus launcher and
  Qwen4 KV-scale tooling tests.

### Credits

- Thanks to @cghgoe for the original SM75 WMMA QSA decode indexer (PR #292)
  and to @coolio986 for the Muse INT4 3 × 1M profile update (PR #409).

## v0.3.9

2026-12-31

Release image `vllm-2080ti:0.3.9-vllm0.34.0`, integrating PRs #349, #350, #351,
#352, #353, #354, #356, #357, #358, #359, #360, #361, #362, #363, #364, #366,
#367, #368, #369, #370, #371, #373, #374, #375, #376, #377, #378, #379, #380,
#381, #382, #383, #386, #387, #388, #389, #390, #392, #394, #395, #396, #397, #398, #399 and #400.
Optional NemoChonk image `vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217`.

### Muse-Glimmer 1.5 30B

- **Concurrent staged INT4 prefill:** removes the two-request cap on staged
  FlashInfer FA2 prefill so any concurrent prefill batch admitted by the
  scheduler can use the staged path, with per-batch wrapper and workspace
  sizing and OOM fallback. On the four-stream INT4 route, 4K/128 prefill rises
  1,584.94 → 2,438.13 tok/s (+53.8%) and 32K/512 prefill 468.91 → 2,441.45
  tok/s, with matching decode throughput. The validated four-stream
  full-context stress run completes without OOM or queued requests.
- **SM75 W4A8 decode kernel:** small-batch MMA tuning for M 1–64 lowers
  kernel latency 15–30% at M 16/64 with bit-identical outputs and logprobs.
  Standard 2 × T10 end-to-end throughput stays within ±1%. Activation scratch
  buffers are isolated per CUDA stream, and workspace, tail-scale and TP peer
  checks are hardened.
- **INT4 FP8-KV long context:** the route extends from 2 × 262K to 2 × 400K
  with 877,872 startup KV tokens.

### Qwen4

- **Deterministic QSA indexer top-k (quality fix):** the image now bundles a
  graph-safe, host-sync-free canonicalizer that fixes `persistent_topk` tie-order
  non-determinism. Repeated 2,069/473/pad198 probes are bit-exact, and
  decode argmax flips fall from 105/256 to 0/256 in the 2,069-token,
  64-step test.
- **SM75 QSA prefill kernels:** enabled by default on tuned TP4 routes, with
  explicit user overrides preserved. On FP8 DCP2 3 × 200K, prefill rises
  4,210.5 → 4,776.0 tok/s (+13.4%) at 130,560 tokens and 4,027.4 → 4,533.3
  tok/s (+12.6%) at 199,872 tokens. Wall time for three concurrent ~200K
  requests falls 159.67 → 132.66 s (−16.9%). All eight needle requests pass,
  and warm 4K prefill is at parity.
- **FP16-KV DCP2 quality route:** FP16 main KV is eligible for the Qwen4 SM75
  tuning preset on the validated NVFP4-weight TP4/PP1/DCP2 route, with
  `float16`/`fp16`/`auto` KV and the `BLNHC` layout accepted. Capacity rises
  from 403,000 to 732,130 startup KV tokens (1.82×), supporting 2 × 262,144
  context. Against the DCP1/200K baseline, 4K/128 prefill/decode changes from
  3,209/358 to 3,825/330 tok/s and 32K/512 from 2,889/351 to 3,414/351 tok/s.
  QSA prefill switches default to 0/0 on this route; enabling both gives
  5,394/351 and 5,219/352 tok/s.
- **KV precision and quantization:** adds unified FP8 KV scale validation and
  a warning for uncalibrated scales, FP16 main-KV dtype checks for QSA, and
  opt-in Humming W4A8 support for AutoRound checkpoints.

### SM75 runtime and kernels

- **DFlash rejection sampling:** computes the residual distribution in FP32,
  fixing cases where concentrated draft probabilities could sample a token
  outside target support.
- **Automatic FlashInfer PCIe IPC all-reduce:** selects the IPC path on
  multi-GPU SM75 TP routes that pass P2P, custom all-reduce and rank-order
  checks, falling back to NCCL on failure. This covers Muse W8A8/NVFP4,
  Qwen4, Qwen3.5/3.8 and other SM75 multi-GPU TP routes. Explicit
  `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0/1` settings take precedence. The
  Qwen3.8 2 × 220K prefix-cache route keeps NCCL.
- **Generic W8A8 per-warp kernel:** a 4 × 2 warp-tiled CTA path for M ≥ 256
  raises forced generic W8A8 prefill by 8.8% at 4K/128 and 8.4% at 32K/512
  versus the shipped generic kernel, with decode up 0.9% / 0.2% and
  bit-identical token IDs and logprobs. It is opt-in via
  `VLLM_SM75_WINT8_LINEAR=force` or `--quantization sm75_wint8`; `auto`
  keeps W8 on Humming. The two Muse INT8 routes now ship `-wint8` profile
  variants selecting this kernel; against the Humming defaults in the
  same-session retest, TP2 × PP2 gains about 4% prefill and 1% decode, while
  TP4 gains about 6% prefill and gives back about 3–4% decode.
- **Humming Stream-K FP16 reduction:** deterministic accumulation ordering
  now applies across SM75 Humming routes (Muse, Qwen4, NemoChonk and others),
  so greedy logprobs no longer depend on CTA completion order.
- **Checkpoint loading:** adds generic compressed-tensors fused NVFP4A16 MoE
  support, improves ModelOpt/compressed-tensors detection (including Qwen4
  Swift NVFP4 checkpoints), and fixes plain FP16/BF16 layer initialization in
  Humming's unquantized fallback.

### Prefix cache

- **Experimental SSD prefix cache:** `KV_DISK_CACHE_SCOPE` adds `full`,
  `auto[window]`, `fixed:N` and `ratio:R` policies to bound persisted and
  looked-up prefix lengths, with aligned SWA and Mamba boundaries. Checkpoint
  content fingerprints are cached across restarts. Restart probes reuse 2,304
  prompt tokens on Qwen4-35B-A3B-W4A16 (6/6 filesystem chunk hits) and
  2,944/2,368 tokens on Muse INT4.
- **Multimodal disk KV:** keeps the Muse image encoder budget at 4,096 tokens
  instead of 76,800 under the local CPU offload connector, fixing the startup
  OOM; the restart image probe reuses all 320 cached prompt tokens.

### Launcher

Runtime policy settings are handled consistently across the CLI, environment,
console and saved state, with legacy presets retained.

- **SM75/mainline GPU compatibility mode:** Launcher probes selected GPU
  compute capabilities. Pure SM75 GPUs keep the native SM75 runtime; non-SM75,
  mixed SM75/non-SM75, pre-SM75 or unknown selections automatically fall back
  to vLLM mainline compatibility settings using the same repository image.
  SM75-only settings remain saved but are not applied, KV precision resolves
  to `auto`, and startup warnings list the ignored keys. SM75-only routes
  (DeepSeek V4.1 GGUF, NemoChonk, Qwen Flash-Next, Looped Qwen4) fail early
  with a clear message. The console disables SM75-only fields and hides
  SM75-only routes in Profile Guide; `--force-sm75-features` /
  `FORCE_SM75_FEATURES=1` or the confirmed console switch forces SM75 features
  on non-SM75 GPUs with an explicit risk warning.
- **Profile Guide (`W`):** builds a serving configuration from a target model,
  concurrency, speculative decoding, KV precision, image budget, prefill chunk
  and context; starts the service, retries conservatively on KV allocation
  failure, reduces `GPU_UTIL` in 0.02 steps on CUDA OOM, and offers to save the
  result as a user profile.
- **Preflight:** read-only `--preflight` and `--preflight-json` checks cover
  checkpoints and drafts, profiles, writable paths, ports, runtime images, GPU
  compatibility and memory, and disk KV fingerprints. Failed checks exit 1.
- **Instance presets:** save, list, export, import and delete complete service
  configurations as JSON, with legacy state import. Precedence is CLI >
  environment > instance preset > profile/default.
- **KV oversubscription:** `--allow-kv-oversubscription` changes admission
  only, remains off by default, and still requires enough KV capacity for one
  full-context request.
- **Console and runtime controls:** expose disk prefix-cache scope, CUDA graph
  memory profiling, SWA next-turn prefix retention and FlashInfer speculative
  `seq_lens` prefetch; the console can build a missing runtime image through
  `build.sh`.
- **Monitor:** prefers `vllm:prefill_computed_tokens` for live prefill
  throughput, excluding cached, decode and recomputed tokens.

### Other changes

- Adds paired quality and timing checks, prefill throughput and needle
  verification, an SM75 kernel architecture and resource audit, and a DCP2
  stability comparison harness.

### Credits

- Thanks to the upstream vLLM contributors for the FP32 rejection-sampling
  fix in vllm-project/vllm#65176 and to the SM75 community for the reference
  work this runtime builds on.

## v0.3.8

2026-12-28

Release image `vllm-2080ti:0.3.8-vllm0.34.0`, integrating PRs #302, #331, #332,
#333, #334, #336, #337, #338, #339, #340, #341, #342, #343, #345 and #347.

### Muse-Glimmer 1.5 30B

- **Self-developed SM75 W4A8 kernel:** local `w4a8.cu` / `libw4a8.so` path
  for Muse fractional-Q4, plus the model-agnostic `sm75_wint8` W4/W8 × INT8
  operator (default `auto`; eligible W4 promotes, shipped W8 stays on Humming).
  On 2 × T10 Muse INT4, 4K/128 prefill rises 1,349 → 2,290 tok/s (1.70×) and
  32K/512 prefill 1,267 → 2,473 tok/s (1.95×), with 32K decode 98 → 183 tok/s
  vs v0.3.7-post3.
- **INT4 long-context prefill and decode:** segmented FlashInfer prefill with
  FP32 base-2 LSE merging lifts 2 × T10 1 × 1M 128K/16 cold prefill
  175.3 → 1,712.1 tok/s (9.77×); decode adds SM75 MMA split-KV,
  inactive-vision-weight skipping, FP32 DFlash2 residual and TP vision-MLP
  sharding (loading 12.09 → 10.68 GiB on 2 × T10).
- **FlashInfer 64-row Q tile (`MuseTileQ`):** +1.6–2.9% FP8-KV decode with
  token parity (adapted from @lepoulet1).
- **DFlash exact `seq_lens` prefetch:** opt-in `VLLM_DFLASH_PREP_SEQ_LENS=1`
  (default `0`; `2` verifies parity), +20.5% / +25.1% INT4 decode at 4K/128 and
  32K/512 with token parity (thanks @lepoulet1; the fork's 3D split-KV variant
  was not picked).
- **SWA next-turn KV retention:** opt-in `VLLM_SWA_NEXT_TURN_RETENTION=1`,
  turn-2 cached tokens 6,848 → 7,040 and turn time 0.615 → 0.545 s (thanks
  @lepoulet1).
- **Profiles:** automatic KV replaces fixed `KV_CACHE_MIB` across NVFP4, FP8,
  INT4 and INT8; adds 4 × T10 TP4 routes and the INT4 FP8-KV 2 × 262K TP2
  route adapted from @lepoulet1 (873,434 KV tokens, +7–12% decode vs group32
  2 × 650K); all routes use checkpoint-default image tokenization (512-token
  cap raised from 512 to 4,096 tokens). INT8 Coder393 keeps Humming W8A8 with the SM75 epilogue-scale
  fix.
  [Profiles](profiles/muse15-30b/README.md).

### NemoChonk

- **Staged sparse MQA prefill:** bounded FlashInfer FA2 segments with
  natural-log LSE merging lift 4 × T10 116,972-token NVFP4 prefill
  2,105 → 3,392 tok/s and 46,803-token FP8 prefill 2,272 → 4,738 tok/s.
- **Fixes and profiles:** SM75 host-KV CUDA graph capture and output variation
  fixed (#341, #342); 2 × 180K budget 576 → 608 MiB and experimental 1 × 368K
  budget 640 MiB. [Profiles](profiles/nemochonk-nano/README.md).

### Qwen4

- Adds the experimental DSpine2 SM75 route (#331) and a scheduler guard for
  stripped multimodal encoder payloads (#347).
- **Profiles:** adds 10 × 4 × 2080 Ti TP4 profiles and 2 × 2 × 2080 Ti
  NVFP4-KV routes with contributor reference performance (PR #302, thanks
  @JohnieBraaf), plus tuned 4 × T10 TP2 × PP2 and TP4 MTP/DFlash2 profiles
  (#333).

### Inkling 2 Mini

- Adds `INKLING_PREFIX_TILE` (`VLLM_INKLING_PREFIX_TILE`, default `16384`)
  across profiles, Launcher forwarding and the Nemo override patch.

### Activation steering

- **Per-request control vectors:** adds experimental activation steering for
  Muse-Glimmer, Qwen4Exp and NemoChonk through `vllm_xargs`
  (`activation_steering` and `activation_steering_scale`), without restarting
  the engine; requests in the same batch can use different vectors and scales
  (#335, #337).
- **Registry, formats and Launcher:** loads per-layer or broadcast directions
  from llama.cpp control-vector GGUF, `.npy`, and `.pt`/`.pth` files through
  `VLLM_ACTIVATION_STEERING_VECTORS` or the Launcher advanced switch, with
  CUDA Graph support and prefix-cache isolation. NemoChonk steering is built
  into the optional `--with-nemochonk` image; draft models are not steered.
- **Capture and fitting:** adds residual capture and
  `tools/fit_activation_steering.py` for fitting refusal directions. See the
  [activation-steering guide](docs/activation-steering.md).

### Launcher

Interactive startup defaults to the bilingual **Launcher Console** (`--classic`
keeps the numbered menu); console, menu, CLI, `--print-config` and `--set`
share one state, schema and startup path.

- **Console:** multi-page workspace, model discovery, live filtering,
  `--snapshot`, themes, multi-instance and update/JIT-cache controls.
- **Topology, lifecycle and monitor:** DP-first (`DP × TP × PP`) with peer
  checks (#339), instance-scoped stop and orphan cleanup (#336), live
  `--monitor` throughput/KV stats (#338).
- **Runtime policy:** global Prefix Cache inherited by profiles (#340); aliases,
  `INKLING_PREFIX_TILE` and prefix retention share one launch path. See the
  [Launcher Console guide](docs/launcher-console.md).

### Other changes

- Reorganizes SM75 build inputs into `docker/sm75/patches/` and `runtime/` and
  normalizes the Nemo override directory. See [SM75 build inputs](docker/sm75/README.md).
- Moves profiles to the model-first layout with legacy path aliases; updates
  `VERSION` and `PROJECT_RELEASE.env` to `0.3.8`.
- Repins the vLLM 0.34.0 base image to the same linux/amd64 digest on Docker
  Hub after the previous ECR Public digest was removed upstream.

### Credits

- Thanks to @JohnieBraaf (PR #302), @finty1k0 (PR #318), @luciertanner
  (PR #336), @coolio986 (PR #343) and @qqkane (PR #345).
- Thanks to @lepoulet1 for the SM75 reference work, to the lvb-s SM75 port,
  upstream vLLM, and the NemoChonk implementation team and contributors to
  PRs #300, #306, #307, #309, #310 and #312.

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
- On 2 × T10, NVFP4 weights support 320K with FP8 KV, or 600K single-stream and 2 × 260K with NVFP4 KV. NVFP4 profiles are available in the profile docs.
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
  [#305](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/305) · [Profile](profiles/qwen4-35b-a3b/README.md)

## v0.3.5-post6

- Adds experimental Qwen4-35B-A3B MoE Top-K controls in the Launcher and optional
  Token Alpha calibration on SM75. Includes Top-4 and Top-16 presets for 2 × T10
  with NVFP4 weights and NVFP4 KV. The checkpoint defaults to Top-8.
  [#304](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304) · [Profiles](profiles/qwen4-35b-a3b/README.md)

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
  [Profile](profiles/qwen4-35b-a3b/README.md)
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
