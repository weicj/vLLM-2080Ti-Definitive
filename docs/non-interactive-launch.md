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
override it. There are no `fast/` or `normal/` profile directories.

Useful options include `--model-dir`, `--speculative-model`, `--profile`,
`--mode`, `--gpu-devices`, `--dp-size`, `--tp-size`, `--pp-size`, `--port`,
`--start-timeout`, and `--print-config`. Use `--set KEY=VALUE` for advanced
launcher/runtime settings. Do not add Prefix Cache, Mamba cache, GPU, DP size, port, or
model-path fields to a profile; the validator rejects them.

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

Disk KV caching is unavailable for Muse-Glimmer text and image routes on
vLLM 0.34.0. The OffloadingConnector `kv_role: kv_both` role makes vLLM treat
the disabled (`limit=0`) video modality as an embedding-only modality and
inflates the encoder budget from 4,096 to 76,800 tokens, causing startup encoder
profiling to run out of memory. The launcher rejects this combination; disable
disk KV or use a text-only route until upstream vLLM fixes it.
See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)
and [vllm-project/vllm#76843](https://github.com/vllm-project/vllm/issues/76843).

```bash
./launcher.sh \
  --model-dir /path/to/Qwen3.8-27B-AWQ-INT4 \
  --gpu-devices 0,1,2,3 --tp-size 4 \
  --set KV_DISK_CACHE_DIR=/path/to/ssd-cache \
  --set KV_DISK_CPU_BYTES=4294967296 \
  --print-config
```

Remove `--print-config` to start the service. This option requires prefix
caching and sets a stable `PYTHONHASHSEED`. Before stopping the service, wait
for `vllm:kv_offload_tiering_active_cascade_jobs` to return to zero. Compare
`vllm:external_prefix_cache_hits_total` and the filesystem tier's
`vllm:kv_offload_tiering_chunk_hits_total` and
`vllm:kv_offload_tiering_read_bytes_total` after restarting.
