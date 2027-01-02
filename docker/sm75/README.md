# SM75 Docker build inputs

[简体中文](README.zh-CN.md)

This directory holds the build inputs for the SM75 runtime images. `Dockerfile`
is the default image and `Dockerfile.nemo` is the optional NemoChonk image.
Both files are the authoritative manifests for which patch is applied, to
which source tree, and in what order.

## Layout

| Path | Contents |
| --- | --- |
| `Dockerfile`, `Dockerfile.nemo` | Image stages and explicit patch order. |
| `patches/chat/` | Thinking-history renderer patches applied after shared patches and before runtime modules. |
| `patches/shared/` | Ordered shared vLLM patches applied to site-packages; the filenames keep the `0001`–`0019` order. |
| `patches/humming/` | Humming kernel patches, the final SM75 INT8 epilogue fix, and `sm75-wint8.patch` (generic SM75 W4/W8 INT8 linear registration and dispatch). |
| `patches/kv_cache/` | Prefix-cache patches; `swa-next-turn-retention.patch` adds opt-in SWA next-turn KV retention (`VLLM_SWA_NEXT_TURN_RETENTION`, off by default). |
| `patches/sampling/` | `sampler-list-limits.patch` refuses requests with more token ids than the worker's sampler has room for, instead of letting them end the engine; `sampler-list-limits-nemo.patch` refuses sampler token lists larger than the vLLM 0.36 Nemo worker's fixed buffers; `trace-replay-max-len.patch` rejects trace replay token lists longer than the model's maximum context length. |
| `patches/<model>/` | Model-specific patches for `muse`, `qwen4`, `qwen-flash`, `nemo`, `deepseek-v41`, `inkling`, `marlin` and `steering`. Variant subdirectories (`qwen4/dspine2`, `qwen-flash/gguf`, `nemo/overrides`) preserve their own groups. |
| `runtime/<model>/` | Build-time sources, CUDA files, Python modules and build scripts copied into the image. `runtime/w_int8/` is the model-agnostic SM75 W4/W8 x INT8 linear operator (`vllm_sm75_wint8` package plus `sm75_wint8.py` vLLM glue). |
| `flashqla-LICENSE` | Upstream license for the FlashQLA sources. |

Patch files and runtime sources are kept separate: only `patches/` contains
`.patch` files, and only `runtime/` contains sources and build helpers.

## Default image apply order

1. Build and install the shared FlashQLA prefill extension.
2. Apply `patches/shared/*.patch` in filename order.
3. Install Inkling sources and apply `patches/inkling/*`, then
   `patches/humming/humming-nvfp4-gemm2.patch`. The Inkling attention patch
   reads `VLLM_INKLING_PREFIX_TILE` (positive integer, default `16384`) to
   bound full-attention prefix prefill tiles.
4. Build the GGUF plugin with `patches/qwen-flash/gguf/` patches.
5. Install the Qwen-Flash runtime and apply `patches/qwen-flash/runtime.patch`;
   `install-gguf.sh` applies the remaining GGUF patches from
   `patches/qwen-flash/gguf/`.
6. Apply `patches/deepseek-v41/` runtime, performance, prefix-cache and dspark
   patches and install `runtime/deepseek-v41/` modules.
7. Apply the Qwen4 patches in the `Dockerfile` order with
   `runtime/qwen4/` sources and `build-sm75.py`, then apply the DSpine2 patch
   and install `runtime/qwen4/dspine2/`.
8. Build and install Marlin with `patches/marlin/epilogue.patch` and apply
   `patches/marlin/runtime.patch`.
9. Install Muse runtime modules from `runtime/muse/` and apply the Muse vLLM
   patches from `patches/muse/` in `Dockerfile` order; the FlashInfer tile-Q
   patch in the same directory is applied separately in step 14.
10. Apply the Muse runtime patches (`fast-runtime`, `dflash-pipeline`,
    `int4-g32-gqa-mma`, `w4a8-runtime`) and run `runtime/muse/build.sh`.
11. Apply `patches/steering/activation-steering.patch` and
    `patches/sampling/trace-replay-max-len.patch`.
12. Apply `patches/humming/humming-int8-epilogue-scale.patch`.
13. Apply `patches/humming/sm75-wint8.patch` and run
    `runtime/w_int8/build.sh`, installing `vllm_sm75_wint8` (with
    `libsm75_wint8.so`) and `sm75_wint8.py` into the default-runtime image.
14. Apply `patches/muse/flashinfer-fp8-verify-tile-q.patch` to FlashInfer's
    `scheduler.cuh` and point the FA2 `batch_prefill.cu` and
    `batch_prefill_paged.cu` includes at a versioned copy of the patched
    header (`scheduler_muse_tileq_v1.cuh`). On SM75 this selects
    `cta_tile_q=64` for packed query lengths 65–128 with 128-dim heads and
    1-byte (FP8/FP4) KV, and the versioned include invalidates existing host
    JIT objects for the affected modules. Adapted from
    `lepoulet1/VLLM-SM75-lepoulet` commit
    `7851c990bcb4c087ba85b056b4084b5dc32e12e7` (`07-attn-glimmer.patch`,
    Apache-2.0). `Dockerfile.nemo` does not include this default-runtime
    FlashInfer layer.
15. Apply `patches/kv_cache/swa-next-turn-retention.patch` to the installed
    vLLM sources.
16. The same DFlash patch stage applies `patches/dflash/0003-plan-ahead.patch`
    after `0001`/`0002`; it is opt-in through `VLLM_DFLASH_PREP_SEQ_LENS=1|2`
    (default `0`). See `docs/non-interactive-launch.md`.
17. The same DFlash patch stage also applies
    `patches/dflash/0004-triton-split-k-non-causal.patch`, allowing the
    Triton unified-attention 3D split-K path for uniformly non-causal
    multi-token queries (for example DFlash verification) when explicitly
    enabled with `VLLM_TRITON_NONCAUSAL_SPLITK=1` (default `0`). Other
    non-causal Triton callers are unchanged by default; the split-K merge can
    change low-order FP16 rounding compared with the non-split path.
18. The default image also applies `patches/muse/w4a8-merge-output-gate.patch`.
    Merging is opt-in through `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1` (default
    `0`): the first-forward `torch.cat` can leave allocator fragments while
    other weights pin old segments and reduce the KV-cache budget on 16 GiB
    T10 profiles. Keep it off until load-time weight layout packing replaces
    the forward-time merge.
19. Apply `patches/sampling/sampler-list-limits.patch` to the installed vLLM
    sources, as the last step. `Dockerfile.nemo` does not include it.

## SM75 generic W4/W8 INT8 backend

`runtime/w_int8/` provides a model-agnostic SM75 operator for affine W4
(nibble-packed) and signed W8 weights with dynamic per-token INT8
activations, plus a thin vLLM glue module. On the default SM75 image,
`sm75-wint8.patch` lets eligible FP16 Humming linear layers in SM75
compressed-tensors checkpoints dispatch to this operator after Phase 1 weight
loading and before Humming's opaque transform. This integration pass handles
symmetric W8 (`int-quantized`) and symmetric offset-binary W4
(`pack-quantized`) with channel, group, or tensor scales and dynamic per-token
INT8 activations. Unsupported schemas fall back to upstream Humming unchanged.

`VLLM_SM75_WINT8_LINEAR=auto` (default) promotes only eligible W4
(`pack-quantized`) layers so existing W8A8 Humming routes are not regressed;
W8 (`int-quantized`) layers stay on Humming unless
`VLLM_SM75_WINT8_LINEAR=force` or the explicit `--quantization sm75_wint8`
config is used. `VLLM_SM75_WINT8_LINEAR=off` forces the upstream Humming path
on the Humming config, and the explicit `--quantization sm75_wint8` config
forces the generic path for eligible layers. The generic
activation-quantization kernel uses per-channel fast paths, chunk prefetch,
and direct code stores. Muse fractional-Q4 checkpoints keep their
existing `libw4a8.so` fused W4A8 Muse fast path; the generic operator also
exposes W4A8 through its Python API.
`Dockerfile.nemo` does not include this default-image Muse/generic runtime
stage or the step-14 FlashInfer tile-Q layer.

`Dockerfile.nemo` reuses the shared and model patch sets with its own base
image and overrides: shared filenames found in `patches/nemo/overrides/` replace
the corresponding shared patch, and `patches/nemo/overrides/` also supplies the
Nemo/Inkling override patches. Keep `Dockerfile` and `Dockerfile.nemo` in sync
when moving or renaming patches. The Nemo override copy of
`inkling-runtime.patch` keeps the same `VLLM_INKLING_PREFIX_TILE` behavior as
the Inkling patch.

When adding a patch, preserve the unified-diff content exactly (including
context whitespace), place it under the matching `patches/` group, and add it
to the appropriate `RUN` block with an explicit mount. Build helpers that need
a patch file outside their runtime directory receive its path explicitly (for
example `MARLIN_EPILOGUE_PATCH` and the third argument to `install-gguf.sh`).

## NemoChonk SM75 prefill runtime

`runtime/nemo/sm75_prefill.py` implements the FlashInfer FA2 sparse-MQA
prefill path on Turing. `VLLM_NEMO_FLASHINFER_STAGING_MIB` (default 32 MiB for
FP8/FP16 KV and 64 MiB for NVFP4 KV) is the per-segment FP16 K/V scratch budget
(1 KiB per context token). Contexts up to the budget stage the full context
once; longer contexts are split into bounded segments for both FP8 and NVFP4.
Each segment gathers paged rows, runs FlashInfer sparse MQA, and returns
natural-log LSE; the runtime merges partial outputs with LSE in FP32. A single
staging buffer is reused across requests in a prefill batch, and queries with
no selected pages in a segment are skipped. The `prefill` and `nvfp4` Nemo
patches wire the metadata/dtype/rows gates to this segmented path and keep the
Triton or selected-page fallbacks for unsupported shapes.

`runtime/nemo/sm75_indexer.py` reads `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS`
(default 32,768) as the single-tile grouped-prefill threshold. Longer contexts
stream exact top-k over 131,072-token score tiles with a bounded 4 MiB score
workspace and grouped query batches instead of single-row batches. The
standalone `tests/standalone_tests/nemo_segmented_prefill.py` exercises the
LSE merge helper and segmented prefill parity for FP16, FP8 and NVFP4 KV.

## Sampling validation

`patches/sampling/trace-replay-max-len.patch` rejects trace replay token lists
longer than the model's maximum context length. The default image applies it
in the steering stage (step 11); `Dockerfile.nemo` applies the same patch in
its final stage so NemoChonk sampling has the guard too.
