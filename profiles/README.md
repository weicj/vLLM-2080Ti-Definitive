# Profile Guide

Language: English | [简体中文](README.zh-CN.md)

Inkling profiles are stored as `profiles/<hardware>/inkling-2-mini/<route>.env`.
Muse uses `muse15-30b/<weights>/` directories. Qwen profiles with multiple weight variants use `profiles/<hardware>/<model>/<weights>/<route>.env`. Four-T10 Muse and Qwen4 profiles place each route under `tp2pp2/` or `tp4/` below the weights directory.
Select a hardware guide for model weights, Profile files, and benchmarks.

Experimental profiles use `profiles/experimental/<experiment>/<hardware>/<weights>/<route>.env`.
In the Launcher, open **Profile preset → Experimental profiles**.

- [2xT10](2xT10/README.md)
- [4xT10](4xT10/README.md)
- [2x2080Ti](2x2080Ti/README.md)
- [8xT10](8xT10/README.md)
- [Experimental profiles](experimental/README.md)

`./launcher.sh` selects the model, GPU topology, port, chat template, reasoning,
and mode. The default mode is `fast`. Use `MODEL_DIR` for target weights and
`SPECULATIVE_MODEL` for a DFlash draft. Preview the resolved route with
`./launcher.sh --print-config`. [Non-interactive launch](../docs/non-interactive-launch.md)

Set `PER_REQUEST_SPEC_DECODE_METRICS=none|summary|detailed` in the launcher to
control per-request speculative decoding metrics.

## Profile format

The filename follows `<decoder>-<kv>-<concurrency>x<context>-<message>.env`.
Four-T10 Muse and Qwen4 profiles are split first by weight format, then by topology with `tp2pp2/` or `tp4/` subdirectories.
Muse pipeline profiles can set `MUSE_PP_LAYER_PARTITION` to two comma-separated positive decoder layer counts totaling 52, for example `29,23`.
Qwen4 TP2 × PP2 profiles set `QWEN4_PARALLEL=tp2pp2` and a `QWEN4_PP_LAYER_PARTITION` of two comma-separated positive decoder layer counts totaling 40, for example `21,19` or `22,18`. Qwen4 NVFP4 KV TP2 × PP2 profiles use MTP with the FP8 checkpoint as draft (`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`); a relative draft path is resolved against the NVFP4 target directory's parent when it already exists, otherwise override `SPECULATIVE_MODEL` with the absolute FP8 checkpoint path. In fast mode the launcher enables the SM75 tuned QSA/GDN/PCIe kernel environment for TP2 × PP2 without `--enable-hc-sp`, because HC sequence parallelism is restricted to PP1 in the runtime; the FP8 four-stream MTP profile uses 1,024-token chunks to keep the tuned four-card peak spread below 3%. Qwen4 FP8 KV TP2 × PP2 incremental DFlash2 profiles use `SPECULATIVE_METHOD=dflash`, `SPECULATIVE_TOKENS=7`, and `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2`; they require the `docker/sm75/qwen4/dflash2-pp2.patch` runtime patch and keep `QWEN4_PP_LAYER_PARTITION` in `20,20`, `21,19`, `22,18`, or `23,17` so auxiliary capture layers stay on ordered PP stages.
Match the filename to the route values. The context label uses decimal thousands, so
`MAX_MODEL_LEN=262144` appears as `262K`. Set `SPECULATIVE_METHOD` to
`none`, `mtp`, `dflash`, or `dspark` and set `SPECULATIVE_TOKENS` to the
draft length. DSpark loads its draft from the official Inkling checkpoint.

Use one `KEY=value` per line. Required fields are `MODEL_FAMILY`,
`MODEL_VARIANT`, `QUANTIZATION`, `KV_CACHE_DTYPE`, `MAX_MODEL_LEN`,
`GPU_UTIL`, `MAX_NUM_SEQS`, `MESSAGE_TYPE`, `SPECULATIVE_METHOD`, and
`SPECULATIVE_TOKENS`. [Example Profile](2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env)

The launcher selects the KV page layout and displays it in `--print-config`.
Existing `VLLM_KV_CACHE_LAYOUT` overrides still take precedence.
Dual RTX 2080 Ti Inkling DSpark profiles explicitly select `LBNHC`.

Validate local Profiles with `bash tools/validate_profiles.sh`.
The validator also lists supported optional fields. [Validator](../tools/validate_profiles.sh)

Flash Next profiles set the fixed device KV budget with `KV_CACHE_MIB` per GPU.
PLE placement is a launcher setting.
