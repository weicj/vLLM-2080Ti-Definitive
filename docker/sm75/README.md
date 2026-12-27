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
| `patches/shared/` | Ordered shared vLLM patches applied to site-packages; the filenames keep the `0001`–`0019` order. |
| `patches/humming/` | Humming kernel patches, including the final SM75 INT8 epilogue fix. |
| `patches/<model>/` | Model-specific patches for `muse`, `qwen4`, `qwen-flash`, `nemo`, `deepseek-v41`, `inkling`, `marlin` and `steering`. Variant subdirectories (`qwen4/dspine2`, `qwen-flash/gguf`, `nemo/overrides`) preserve their own groups. |
| `runtime/<model>/` | Build-time sources, CUDA files, Python modules and build scripts copied into the image. |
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
9. Install Muse runtime modules from `runtime/muse/` and apply
   `patches/muse/*.patch` in `Dockerfile` order.
10. Apply the Muse runtime patches (`fast-runtime`, `dflash-pipeline`,
    `int4-g32-gqa-mma`, `w4a8-runtime`) and run `runtime/muse/build.sh`.
11. Apply `patches/steering/activation-steering.patch`.
12. Apply `patches/humming/humming-int8-epilogue-scale.patch` as the final
    default-runtime layer.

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
