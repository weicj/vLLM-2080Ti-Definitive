# Non-Interactive Launch

Build the default image with `./build.sh` or the NemoChonk image with `./build.sh --with-nemochonk`. Supply the profile path relative to `profiles/`. Use `--print-config` to check the selected image and upstream version.

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-INT4 \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --mode fast \
  --gpu-devices 0,1 \
  --tp-size 2 \
  --pp-size 1 \
  --print-config
```

`--mode` is optional and defaults to `fast`. A profile without `MODE` keeps
the launcher selection; an explicit profile `MODE=normal` or `MODE=fast` may
override it. The `--mode` presets are separate from the Muse quality-tier
directories (`profiles/muse15-30b/{quality,normal,fast,aggressive}/`).

Useful options include `--model-dir`, `--speculative-model`, `--profile`,
`--mode`, `--gpu-devices`, `--dp-size`, `--tp-size`, `--pp-size`, `--port`,
`--start-timeout`, and `--print-config`. Use `--set KEY=VALUE` for advanced
launcher/runtime settings. Do not add Prefix Cache, Mamba cache, GPU, DP size, port, or
model-path fields to a profile; the validator rejects them.

Use `--preflight` after resolving a configuration to run read-only host checks
before starting Docker or loading a model: checkpoint and draft visibility,
profile readability, writable log/state/runtime paths, TCP port availability,
runtime image presence, selected GPU visibility/SM75/memory state, and disk KV
storage/fingerprint checks. It exits with status `1` if any check fails.
`--preflight-json` emits the same report as one JSON object for scripts and CI;
warnings are reported but do not fail the command.

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-INT4 \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 \
  --port 8000 --preflight
```

Prefix Cache is a global launcher setting and defaults to enabled. Use
`--set DISABLE_PREFIX_CACHING=1` to turn it off. Routes that require Prefix
Cache to be disabled are listed under **Experimental profiles**.

`--dp-size` defaults to `1` and is passed to vLLM as `--data-parallel-size`
when it is greater than `1`. The launcher requires
`DP_SIZE × TP_SIZE × PP_SIZE` to equal the selected GPU count. For example,
four GPUs with `--dp-size 2` accept only `--tp-size 2 --pp-size 1` or
`--tp-size 1 --pp-size 2`. Individual profiles may constrain the layout;
Muse and Qwen4 TP2×PP2 profiles require DP1.

The profile library is a validation matrix, not a promise that every filename
fits every machine. Capacity and performance are promoted only after the
external audit records startup, 4K/128, 32K/512, concurrency, and image
correctness evidence.

Select `--service-scope lan` (local + LAN) to serve browser clients on the local network. Cross-origin requests and Private Network Access preflights are allowed by default in LAN mode. Under **Advanced options**, API allowed origins can be left empty to use the scope default, set to a JSON array of allowed origins, or set to `[]` to disable cross-origin access. For LLM Speed Chat, a restricted example is `--api-allowed-origins '["https://weicj.github.io"]'`. Each origin uses the scheme, host and optional port, without a URL path. Local-only mode defaults to `[]`. If the browser prompts for Local Network Access, grant it to the client site.

## Instance presets

Route profiles under `profiles/` ship with the repository and only carry route
fields. An **instance preset** is a user-owned snapshot of the complete service
configuration: model and draft paths, served name, port/scope/CORS endpoint,
GPU topology, route/profile fields and global chat/tool/reasoning/prefix-cache
defaults. Presets are saved outside the repository in
`${XDG_CONFIG_HOME:-~/.config}/vllm-2080ti/instance-presets` by default, so they
stay private to the user and are never shipped or committed. Set
`LAUNCHER_INSTANCE_PRESET_DIR` to place them elsewhere.

```bash
# Save the resolved configuration (model path, endpoint, GPUs, profile, chat defaults)
./launcher.sh \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --profile muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --served-name muse-500k --port 8000 --service-scope lan \
  --gpu-devices 0,1 --mode fast \
  --save-instance-preset muse-2x500k

# One-command switch/launch from the saved preset (CLI/env still override preset values)
./launcher.sh --instance-preset muse-2x500k
./launcher.sh --instance-preset muse-2x500k --port 8010 --print-config

# Inspect, export, import under a new name, and delete presets
./launcher.sh --list-instance-presets
./launcher.sh --export-instance-preset muse-2x650k /path/to/muse-2x650k.json
./launcher.sh --import-instance-preset /path/to/muse-2x650k.json \
  --instance-preset-name muse-copy
./launcher.sh --delete-instance-preset muse-copy
```

Precedence is CLI > environment > instance preset > profile/default. A preset
is self-contained: if a route profile it references is not present in the
current `PROFILE_DIR`, the launcher warns and keeps the saved field values.
Files are JSON (`vllm-2080ti.instance-preset/v1`) and are parsed without
executing shell code; legacy shell `start-manager.state` snapshots can also be
imported with `--import-instance-preset`. Machine-local launcher paths
(`LOG_DIR`, `STATE_FILE`, `RUNTIME_ROOT`, `PROFILE_DIR`, `TEMPLATE_DIR`) and
shell-control variables are not stored in presets. `--save-instance-preset`
saves and exits without starting a service.

## Prefill scheduling

In **Edit current runtime parameters → Advanced options → Prefill scheduling**, the launcher
defaults to a 128-token prefill cap per request when requests compete and a
prefill interval of 4 scheduler steps alongside decode. A request with no
other running or queued requests can use the full batch budget. An explicit
prefill cap in a profile takes precedence over the launcher default. CLI
and environment settings can override the profile across model families.

Use `--long-prefill-token-threshold 128 --prefill-schedule-interval 4` to
set both values explicitly. A threshold of `0` disables the cap. An interval
of `1` allows prefill every step. A longer interval gives active decode more
steps while new prompts wait longer for their first token. The scheduler
can relax the interval when requests back up.

## KV cache oversubscription

By default the launcher requires the startup KV pool to admit the configured
worst case, `MAX_NUM_SEQS × MAX_MODEL_LEN` tokens, and vLLM reserves the full
input sequence length before admitting a request (`--scheduler-reserve-full-isl`,
on by default in vLLM 0.34.0). This prevents long prompts from queuing behind a
KV pool that can never hold them at full context.

Enable `--allow-kv-oversubscription` (or `ALLOW_KV_OVERSUBSCRIPTION=1`, or
`--set ALLOW_KV_OVERSUBSCRIPTION=1`; the classic Advanced options and Launcher
console Service settings expose the same toggle) to bypass only the launcher
worst-case multi-stream admission failure and pass `--no-scheduler-reserve-full-isl`
to vLLM. The startup KV pool must still hold at least one full `MAX_MODEL_LEN`
context; oversubscription never permits a pool smaller than a single request's
configured context. vLLM then admits requests against current KV availability
instead of charging every request's full context up front. For example, a
2M-token KV pool can serve `MAX_NUM_SEQS=8` with `MAX_MODEL_LEN=1048576` while
the active requests' combined live KV stays within capacity; streams whose
combined context exceeds the pool wait and may be preempted and recomputed,
so admission does not guarantee completion.

This is not a capacity increase: it changes admission only. Leave headroom for
prefill activations and verify the live KV sum under the target workload. The
default remains off.

## SM75/mainline GPU compatibility

When every selected GPU reports SM75, the launcher keeps the native SM75
runtime and settings. Non-SM75, mixed SM75/non-SM75, pre-SM75 and unknown
selections automatically fall back to vLLM mainline compatibility mode using
the same repository image: SM75-only settings stay saved but are not applied,
KV precision resolves to `auto`, and startup warnings list the ignored keys.
SM75-only routes such as DeepSeek V4.1 GGUF, NemoChonk, Qwen Flash-Next and
Looped Qwen4 fail early with a clear error. `--force-sm75-features` or
`FORCE_SM75_FEATURES=1` (also available as the confirmed console switch) forces
SM75 features on non-SM75 GPUs at your own risk; launcher hard guards still
apply.

## Generic SM75 W8A8 linear path

`VLLM_SM75_WINT8_LINEAR=auto` (default) keeps shipped W8 routes on Humming;
`force` selects the generic SM75 W8A8 kernel and `off` disables it. The
`--quantization sm75_wint8` override selects the same path explicitly. The
shipped Muse INT8 `-wint8` profiles set `VLLM_SM75_WINT8_LINEAR=force`. W8A8 is
lossy compared with the Humming default, so these profile variants are opt-in.

## SM75 FlashInfer PCIe all-reduce

On SM75 multi-GPU routes, custom all-reduce is enabled by default and FlashInfer's
PCIe IPC all-reduce is selected automatically when all of the following hold:
`TP_SIZE > 1`, `NCCL_P2P_DISABLE` is not `1`, custom all-reduce is not disabled
(`CUSTOM_ALL_REDUCE_MODE=off` or `DISABLE_CUSTOM_ALL_REDUCE=1`), all selected
GPUs report compute capability 7.5, the launcher's GPU rank-order check succeeds,
and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` is not set explicitly. This policy
is model-family independent and applies to Qwen4, Qwen3.5/3.8, Muse, DeepSeek and
other SM75 routes. TP1 x PP-only layouts are not changed.

An explicit `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` or `1` always wins. At
startup the launcher still verifies P2P access across every TP pair and adjacent
PP pair; on failure it falls back to NCCL shared-memory transport, forces
`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0`, and adds
`--disable-custom-all-reduce`. `--print-config` reports the selected mode under
`Custom all-reduce`. The Qwen3.8 2x220K prefix-cache route is intentionally
excluded and keeps NCCL.

## FlashInfer speculative seq_lens prefetch

The SM75 image includes an opt-in FlashInfer metadata prefetch adapted from
[lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)
(Apache-2.0, commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7`,
`docker/sm75/patches/dflash/0001-dflash-prep-seq-lens.patch`). It is available to
any speculative route whose target uses the FlashInfer attention backend, not
only Muse DFlash2. `VLLM_DFLASH_PREP_SEQ_LENS=0|1|2` defaults to `0` (off):
mode `1` reuses exact `seq_lens` copied to the host on a side stream; mode `2`
also verifies every reused value against the original synchronous read and raises
on a mismatch. New, finished or preempted requests, prefill batches, pipeline or
data parallelism, PCP and adaptive verification keep the original synchronous
path.

Modes `1` and `2` also plan ahead while a single request is decoding: FlashInfer
schedules are prepared for every KV page count the next step can have, and the
GPU selects the right one, so the CPU does not wait for the running step
(`docker/sm75/patches/dflash/0003-plan-ahead.patch`). Mode `2` compares each
selected schedule with one made from the real length. It applies to FlashInfer
`fa2` verification with CUDA graphs when the draft-token count is within one KV
page; other steps read the exact lengths as before.

Enable it with `--vllm-dflash-prep-seq-lens 1` (or
`--set VLLM_DFLASH_PREP_SEQ_LENS=2` for verification). The launcher rejects
values other than `0`, `1`, or `2` and passes the exported variable to the
container. `--print-config` reports it under `FlashInfer spec prefetch`.
Plan-ahead applies to the default SM75 image; the NemoChonk image
(`--with-nemochonk`) does not apply the DFlash patches and does not support
this option.

## Muse profile tiers

Muse profiles are grouped first by tier and then by quantization under
`profiles/muse15-30b/{quality,normal,fast,aggressive}/<quantization>/`:

- `quality/` keeps all three tuning switches off as the baseline reference for
  every Muse quantization: INT4 W4A8 (including the 2×400K, FP8-KV reference),
  NVFP4 W4A16, INT8 W8A8, and FP8 W8A16. Only this tier ships for NVFP4, INT8,
  and FP8; users can opt in to the switches themselves with `--set`/exported
  environment variables or a local profile under the desired tier.
- `normal/` is the default 0.3.11 tier. It enables only DFlash plan-ahead
  (`VLLM_DFLASH_PREP_SEQ_LENS=1`), keeps the existing context budgets, has
  bit-exact outputs, and adds about 11–14% decode throughput. Its lazy
  plan-ahead buffers cost about 2 MiB GPU + 2 MiB pinned host per active
  wrapper at runtime. Currently shipped only for INT4 W4A8.
- `fast/` enables the W4A8 output-gate merge
  (`VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1`) and plan-ahead with split-K off; it
  costs about 0.50 GiB/GPU, uses a smaller 2×350K context budget, and keeps
  outputs bit-exact while adding about 17–20% decode throughput. The
  NVFP4-KV variants use 4×350K or 8×170K for higher concurrency at lower KV
  precision and prefill throughput. Currently shipped only for INT4 W4A8.
- `aggressive/` enables all three switches, including Triton non-causal
  split-K (`VLLM_TRITON_NONCAUSAL_SPLITK=1`). Split-K can change low-order
  FP16 rounding and greedy trajectories on some open-ended tasks; these
  profiles are opt-in for maximum decode speed. The NVFP4-KV variants use
  4×350K or 8×170K for higher concurrency. Currently shipped only for
  INT4 W4A8 (2×350K and 3×220K FP8 KV, plus 4×350K and 8×170K NVFP4 KV).

The launcher accepts these as route-profile keys, or through `--set KEY=VALUE`
or the environment, validates `0`/`1` (and `0`/`1`/`2` for
`VLLM_DFLASH_PREP_SEQ_LENS`), and forwards them to the container.
`--print-config` reports the merge gate and split-K values. The environment
defaults are `0`; the `normal/`, `fast/`, and `aggressive/` tiers set the
switches explicitly, while `quality/` relies on those defaults. All three
switches require the SM75 runtime image patches; without them the variables
are ignored.

## Repetition penalty

The launcher leaves repetition penalty off by default, so model generation
defaults are unchanged unless explicitly enabled. This is a global launcher
setting, not a route-profile field, and works for all model families:

- `--repetition-penalty` (bare) or `REPETITION_PENALTY=1` enables the launcher
  default `1.05`.
- `--repetition-penalty 1.1` (or `REPETITION_PENALTY=1.1`) sets a custom value;
  accepted finite values are in `(1.0, 2.0]`.
- `--no-repetition-penalty`, `--set REPETITION_PENALTY=0`, `1.0`, or an empty
  value disables it. The exact string `1` selects `1.05`, while `1.0` disables the override.

When enabled, the launcher passes
`--override-generation-config '{"repetition_penalty": <value>}'`, which acts as
the server default for requests that omit `repetition_penalty`; an explicit
per-request `repetition_penalty` still wins. `--print-config` shows the
resolved value (`off` or the number).

## SWA next-turn prefix retention

Prefix caching normally reuses only the full-attention KV blocks of a completed
prompt; sliding-window KV blocks are freed when the request ends, so the next
turn of the same conversation recomputes the window. The SM75 image includes
an opt-in patch adapted from lepoulet1's
[VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet)
(Apache-2.0, commit `7851c990bcb4c087ba85b056b4084b5dc32e12e7`,
`docker/sm75/patches/kv_cache/swa-next-turn-retention.patch`). Before a
request releases its blocks, the patch caches the sliding-window tail and
refreshes the prefix checkpoints at the recently-used end of the free queue.

This is a global launcher setting, not a route-profile field, and it is off
by default. It requires prefix caching and applies to sliding-window attention
groups; EAGLE/MTP speculative decoding (`use_eagle` groups) skips it, while
DFlash2 on Muse INT4/FP8 remains supported. It is available for SWA routes
such as Muse; hybrid full-attention/linear-attention routes without SWA layers
(such as Qwen4 and Qwen3.5/3.8) are unaffected. Enable it with
`--prefix-cache-next-turn-retention 1` (or
`--set PREFIX_CACHE_NEXT_TURN_RETENTION=1`); the launcher exports
`VLLM_SWA_NEXT_TURN_RETENTION=1` to the container. Use
`--prefix-cache-retention-interval N` (or
`--set PREFIX_CACHE_RETENTION_INTERVAL=N`) to set the checkpoint interval;
use a non-negative multiple of the block size (`0` keeps semantic
checkpoints). The launcher rejects next-turn retention when prefix caching is
disabled and rejects a non-numeric interval.

```bash
./launcher.sh \
  --profile muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
  --gpu-devices 6,7 --tp-size 2 --mode fast \
  --prefix-cache-retention-interval 17920 \
  --prefix-cache-next-turn-retention 1 \
  --print-config
```

Validate the effect with `--print-config`: it reports `Prefix retention:
next-turn on, interval 17920` and adds `--env VLLM_SWA_NEXT_TURN_RETENTION=1`
to the server command. Without `--print-config`, the same command starts the
service.

On a same-PCIe-switch 2 × T10 pair with Muse-Glimmer 1.5 30B INT4 (TP2, DFlash2/7,
`dflash2-int4kv-1x1M-text-image.env`, fast mode, greedy decoding, retention
interval 17,920, three seeds), enabling next-turn retention on the same
patched image raised turn-2 prefix-cache reuse from 6,848 to 7,040 tokens on
a 7,094-token prompt (uncached 246 → 54, −78.0%; cached share 96.5% → 99.2%)
and turn-3 reuse from 7,040 to 7,104 tokens (uncached 97–98 → 33–34). Mean
turn total fell from 0.615 s to 0.545 s (turn 2) and from 0.382 s to 0.320 s
(turn 3); two cold 150-token decode cases measured 159.9 vs 160.5 tok/s,
within noise. The baseline image with retention off also produced 6,848/246
and 7,040/98 cache counts and token-identical outputs to the patched image
with retention off. The 200-token turn-1 and decode outputs matched
token-for-token; multi-turn greedy outputs shared 24–26 turn-2 prefix tokens
and then diverged because cached and recomputed KV paths are not numerically
identical. This is an opt-in option, not a default profile setting. The
launcher console exposes it under **Cache** as **SWA next-turn prefix
retention** together with the retention interval.

## Thinking history

The launcher defaults to **`off` for Qwen4 MoE and Muse-Glimmer**. This
removes explicit reasoning from previous assistant messages, including earlier
tool steps in the same user turn. The current response can still use reasoning.

`off` leaves prefix caching enabled if it was already on. Matching tool calls
and results can still be reused. With `last`, replacing a previous thought
can shorten the matching prefix. See the [12-turn cache and latency comparison](thinking-history-prefix-cache.md)
for all four policies on Qwen4 and Muse.

| Launcher routes | Default | Other choices |
| --- | --- | --- |
| Qwen4-35B-A3B, Muse-Glimmer | `off` | `native`, `last`, `adaptive` |
| Qwen3.6, Qwen3.8, Flash Next, Inkling 2, DeepSeek V4.1 | `native` | `off`, `last`, `adaptive` |
| NemoChonk (separate image) | Unchanged | History filter unavailable |

Add `--thinking-history native` to restore the checkpoint's behavior. The
equivalent setting is `--set THINKING_HISTORY=native`. Check `history=` in
`--print-config`, then restart the service. Save explicit choices in an
instance preset. Keep them out of route profiles. **Upgrading from an older
image** requires `./build.sh` for all policies except `native`, including the
new default on Qwen4 MoE and Muse. Preflight checks for image support.

| Policy | What reaches the model's chat encoder |
| --- | --- |
| `native` | Original history, subject to the checkpoint's own template rules. |
| `off` (Disabled) | All assistant messages without their explicit reasoning fields. |
| `last` (Keep Last) | Only the latest nonempty assistant thought, even if repetitive. |
| `adaptive` (experimental) | All thoughts except those dominated by short, exact loops. |

The filter runs before model-specific chat rendering. It removes only
`reasoning` and `reasoning_content` from assistant messages. It keeps visible
content (including literal `<think>` text), tool calls, arguments, IDs and
results. It has no effect if the client sends only visible text. The model's
template can still drop thoughts. In Qwen4-35B-A3B, `preserve_thinking=false`
alone keeps tool-step reasoning after the last user message. The Muse-Glimmer
1.5 template reads explicit reasoning without consulting that flag.

Adaptive checks fields of at least 512 characters at the start, 25%, 50% and
75%. It looks for eight consecutive copies of a 1–64 character unit containing
a letter or digit. If non-overlapping copies of that eight-repeat block cover
at least half the field, both thinking fields on that message are removed.
It can miss near-repeats or drop legitimate repetitions. Check multi-step
accuracy and prefix-cache reuse on your workload. These policies do not change
`enable_thinking` or `reasoning_effort` and cannot stop a loop already generating.

## Looped Qwen4

Select a Qwen4-35B-A3B loop profile and set the path to
`ckpt_best_alesha_v3.safetensors` under **Edit current runtime parameters →
Looped Qwen4**. The launcher accepts `--qwen4-loop-adapter FILE` for the same
setting. Use `--qwen4-loop 1` or `--qwen4-loop 0` to override the picked
profile's switch. When enabling the loop on an existing profile, select a
context and concurrency within the loop profile's tested KV budget.
[Download the v3 adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/blob/main/v1_step40/ckpt_best_alesha_v3.safetensors) · [LoopedQwen by Jason Titus](https://github.com/jasontitus/loopedqwen)

```bash
./launcher.sh \
  --profile qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --qwen4-loop-adapter /path/to/ckpt_best_alesha_v3.safetensors \
  --gpu-devices 0,1,2,3 --tp-size 4 --pp-size 1 \
  --print-config
```

## Qwen Flash Next PLE placement

`--ple-placement ssd` (default) reads PLE rows on demand from the checkpoint.
Linux may serve these reads from its page cache. `--ple-placement ram` loads
the PLE table into pinned host memory. Set `PLE_PLACEMENT` to `ssd` or `ram`
for the same behavior through the environment. Use `--print-config` to check
the selected mode.

## Experimental Flash Next GGUF host memory

The Launcher runtime menu and CLI accept four options. All default to zero.

| Option | Placement |
| --- | --- |
| `--gguf-qsa-cpu-gib` | Pinned RAM limit per GPU for active QSA K/V. A positive value moves the QSA K/V pool to RAM. Index pages, recurrent state, and draft KV stay on the GPU. |
| `--gguf-qsa-gpu-mib` | With a positive QSA RAM limit, reserve this many MiB of the fixed KV GPU budget for QSA. Free GPU blocks are allocated first and subsequent blocks use pinned RAM. The reservation must be even. |
| `--gguf-expert-cpu-gib` | Pinned RAM limit per GPU for complete routed-expert projection banks. CUDA stages the selected packed weights for single-token decode. |
| `--gguf-expert-cache-slots` | GPU cache slots per RAM-backed expert projection. Repeatedly routed experts are promoted during single-token decode. Cold reads use the RAM backing. |

A positive `--gguf-qsa-cpu-gib` moves only active QSA K/V to RAM. Set
`--gguf-qsa-gpu-mib` as well to enable GPU-first overflow. Leave both at zero
to keep all KV on the GPU.

QSA overflow maps both memory regions at startup. Live blocks keep the same
address until released and the scheduler reuses free GPU blocks first. The
GPU reservation counts toward `--kv-cache-mib`. KV overflow requires CUDA
host NUMA virtual memory support. Each device allocates its own host backing.
Use `--print-config` to check the requested budgets before starting.

## Experimental SSD Prefix Cache

The launcher can opt into vLLM's built-in `OffloadingConnector` with a CPU
staging tier and a filesystem tier. This stores completed prefix KV blocks on
disk without a separate cache daemon. Keep the directory on persistent storage
and use the same model path, KV precision, block layout, and parallel settings
after restarting. The CPU staging allocation uses host RAM; it is not GPU KV
capacity. On each launch, the launcher hashes every file in the target and
local draft checkpoints before loading the model. The content digest selects
a separate disk namespace, so replacing weights at the same path cannot load
old KV. This adds one full checkpoint read to startup; old namespaces must be
removed manually to reclaim space. Clear the cache after changing to an
incompatible runtime. Disk caching requires local checkpoint directories;
do not modify checkpoint files while the launcher starts or the service runs.

The filesystem tier does not evict old files or enforce a disk quota. Use a
dedicated volume with sufficient free space, monitor its usage, and clear stale
cache data while the service is stopped. `KV_DISK_CPU_BYTES` limits only host
RAM staging. The launcher fixes `PYTHONHASHSEED=0` when disk caching is enabled
and rejects another value, so block hashes stay stable across restarts.

The connector adds a fixed per-step scheduler/worker cost during prefill that is
not proportional to the bytes stored. In a community Muse-Glimmer 1.5 30B NVFP4
probe (text+image, FP8 KV, DFlash2/7, 2 × RTX 2080Ti 22 GB, 64,000-token
prompt), cold prefill took about 36 s with the connector in `full`,
`fixed:32768`, and `auto` modes, versus about 16 s without it; the scope policy
reduced disk bytes and restart reuse scope, not cold prefill time. Idle free
VRAM was also lower with the connector (~0.69 GB/card versus ~1.42 GB/card
without in that probe), so reserve GPU memory headroom when sizing KV budgets.

With host IPC enabled (for example `ipc: host` in Docker Compose), the CPU
staging tier maps `/dev/shm/vllm_offload_<engine_id>.mmap` (plus per-rank shard
suffixes when applicable), sized from the staging allocation. A normal engine
shutdown unlinks it, but an abrupt container restart or kill can leave the old
`engine_id` file behind; each restart allocates a new one, so `/dev/shm` can
grow by gigabytes per restart. After stopping the service, check `/dev/shm` and
remove stale `vllm_offload_*.mmap` files manually only while no running engine
uses them. Do not delete mmap files of a live engine.

The checkpoint content fingerprint is cached under
`.cache/checkpoint-fingerprints` by default. A cached digest is reused only
after the resolved target/draft roots, the full checkpoint file set, and every
file's device/inode/size/mtime/ctime identity match; any change or corrupt
entry triggers a full re-hash. Set `CHECKPOINT_FINGERPRINT_CACHE_DIR` to move
the cache or `CHECKPOINT_FINGERPRINT_CACHE=0` to disable it.

Disk KV caching supports Muse-Glimmer text and image routes. vLLM 0.34.0
treated the in-engine OffloadingConnector `kv_role: kv_both` role as a
disaggregated KV consumer, which made the disabled (`limit=0`) video modality
look like an embedding-only modality and inflated the encoder budget from 4,096
to 76,800 tokens, causing startup encoder profiling to run out of memory. The
shared runtime patch excludes `OffloadingConnector` from that consumer check,
so the encoder budget stays at 4,096 tokens. See
[issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324) and
[vllm-project/vllm#76843](https://github.com/vllm-project/vllm/issues/76843).
On a 2 × T10 host, a Muse-Glimmer-1.5-30B-INT4 probe after
restart reused 2,944 and 2,368 prompt tokens (677/677 filesystem chunk hits,
180,244,480 bytes read back) with the encoder budget at 4,096 tokens and no
startup OOM. A separate image-prompt probe of the same route with an image
plus short text (342 prompt tokens, 164 image tokens) created 320 cache tokens
and 29 MiB across 113 files on its first run. After restarting with the same
disk-cache directory, the same image prompt completed with HTTP 200,
`cached_tokens=320`, and `created_cache_tokens=0`, again with the encoder
budget at 4,096 tokens and no startup OOM.

### Prefix scope policy

The disk tier keys every chunk by its content-addressed block-hash chain, so a
reused prompt prefix is already shareable regardless of the tail. The scope
policy controls how much of each prompt is persisted and looked up:

| Setting | Meaning |
| --- | --- |
| `full` (or `all`, default) | Cache the full prompt prefix (vLLM's upstream behavior). |
| `KV_DISK_CACHE_SCOPE=auto` (opt-in) | Compare each prompt with the last `auto:<window>` completed prompt prefills (default window `30`) and use their longest common token prefix. If the shared prefix is shorter than `KV_DISK_CACHE_MIN_TOKENS` (default `512`), fall back to `KV_DISK_CACHE_RATIO` of the prompt. |
| `auto:<window>` | Same automatic policy with a custom recent-prefill window, from 1 to 64. |
| `fixed:<tokens>` or plain `<tokens>` | Cache only the first N prompt tokens. |
| `ratio:<fraction>` or `ratio:<percent>` | Cache the first fraction of the prompt; `KV_DISK_CACHE_RATIO` is the default fraction (`75` or `75%` means `0.75`). |

The selected cap is clamped to the prompt and aligned down to the connector
hash stride and every KV-cache group's chunk alignment (including SWA and
Mamba groups), and the scope boundary is retained as a sparse SWA/Mamba store
checkpoint, so lookups at the stored boundary still hit after a restart. When
legacy EAGLE/MTP draft groups (without lookahead hashes) are present, lookup
keeps vLLM's next-token proof-chunk check, so the served hit is conservatively
one alignment unit below the selected cap (and may round down further for
coarser mixed-group chunks); the store retains a dense SWA tail inside the cap
so that reduced boundary and its proof chunk are available, and a prompt whose
next token differs at the proof position drops the unverified tail instead of
reusing stale draft KV. `full` remains the default and keeps upstream behavior.
The `auto` comparison history is in-memory per engine process (at most 64
completed prompt prefills; `auto:<window>` inspects at most the newest 64), is
not persisted across restarts, and is not shared between connector instances;
the first request after restart therefore uses the ratio fallback. A prompt is
recorded only after its full prefill completes; aborted, failed, ignored, or
partial requests are not recorded. The policy is
designed for agent workloads where every request shares a stable system prompt
and changes only the trailing context: the first request warms the cache (using
the ratio fallback), and later requests narrow persistence and lookup to the
shared system-prefix boundary. Because a growing multi-turn conversation can
persist its newest tail only on the following turn, use `full` when immediate
tail persistence matters, or use a fixed token count when the shared prefix
length is known.

The launcher console exposes the directory at **System → paths → Disk KV cache
directory** and the three scope fields under **Settings → Cache**. They are persisted
in launcher state and can also be passed with `--set`.

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-AWQ-INT4 \
  --gpu-devices 0,1,2,3 --tp-size 4 \
  --set KV_DISK_CACHE_DIR=/path/to/ssd-cache \
  --set KV_DISK_CPU_BYTES=4294967296 \
  --set KV_DISK_CACHE_SCOPE=auto \
  --set KV_DISK_CACHE_RATIO=75 \
  --set KV_DISK_CACHE_MIN_TOKENS=512 \
  --print-config
```

Remove `--print-config` to start the service. This option requires prefix
caching and sets a stable `PYTHONHASHSEED`. Before stopping the service, wait
for `vllm:kv_offload_tiering_active_cascade_jobs` to return to zero. Compare
`vllm:external_prefix_cache_hits_total` and the filesystem tier's
`vllm:kv_offload_tiering_chunk_hits_total` and
`vllm:kv_offload_tiering_read_bytes_total` after restarting.

Validated on a 2 × T10 host with the opt-in `auto` scope after a
service restart: Qwen4-35B-A3B-W4A16 reused 2,304 prompt tokens on both probe
requests (6/6 filesystem chunk hits).
