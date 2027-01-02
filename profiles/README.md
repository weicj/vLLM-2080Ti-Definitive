# Profile Guide

Language: English | [简体中文](README.zh-CN.md)

Profile files are organized by model, quantization, hardware capacity, and
topology. Experimental routes add an `experimental/` level under each model,
fidelity-first routes such as Qwen4 add a `quality/` level, and Muse routes
are grouped first by tier (`quality/`, `normal/`, `fast/`, `aggressive/`) and
then by quantization (`<model>/<tier>/<quantization>/...`):

```text
profiles/
├── qwen4-35b-a3b/
│   ├── int4_w4a16/
│   │   └── 2x16G/
│   │       └── tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/
│   │   │   └── tp2/
│   │   ├── 2x22G/
│   │   │   └── tp2/
│   │   ├── 4x16G/
│   │   │   ├── tp2pp2/
│   │   │   └── tp4/
│   │   └── 4x22G/
│   │       └── tp4/
│   ├── fp8_w8a16/
│   │   ├── 4x16G/
│   │   │   ├── tp2pp2/
│   │   │   └── tp4/
│   │   └── 4x22G/
│   │       └── tp4/
│   ├── experimental/
│       ├── nvfp4_w4a16/
│       │   ├── 2x16G/
│       │   │   └── tp2/
│       │   └── 4x16G/
│       │       └── tp4/
│       └── fp8_w8a16/
│           └── 4x16G/
│               └── tp4/
│   └── quality/
│       └── nvfp4_w4a16/
│           └── 4x16G/
│               └── tp4/
├── qwen38-27b/
│   ├── int4_w4a16/
│   │   └── 2x16G/
│   │       └── tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x22G/
│   │   │   └── tp2/
│   │   └── 4x16G/
│   │       └── tp4/
│   └── fp8_w8a16/
│       ├── 2x22G/
│       │   └── tp2/
│       └── 4x16G/
│           └── tp4/
├── qwen36-35b/
│   └── fp8_w8a16/
│       └── 2x22G/
│           └── tp2/
├── inkling-2-mini/
│   └── inkling2/
│       ├── 2x16G/
│       │   └── tp2/
│       ├── 2x22G/
│       │   └── tp2/
│       └── 4x16G/
│           └── tp4/
├── muse15-30b/
│   ├── quality/
│   │   ├── int4_w4a8/
│   │   │   └── 2x16G/tp2/
│   │   ├── nvfp4_w4a16/
│   │   │   ├── 2x16G/tp2/
│   │   │   └── 4x16G/
│   │   │       ├── tp2pp2/
│   │   │       └── tp4/
│   │   ├── int8_w8a8/
│   │   │   └── 4x16G/
│   │   │       ├── tp2pp2/
│   │   │       └── tp4/
│   │   └── fp8_w8a16/
│   │       └── 4x16G/
│   │           ├── tp2pp2/
│   │           └── tp4/
│   ├── normal/
│   │   └── int4_w4a8/
│   │       ├── 2x16G/tp2/
│   │       └── 2x22G/tp2/
│   ├── fast/
│   │   └── int4_w4a8/2x16G/tp2/
│   └── aggressive/
│       └── int4_w4a8/2x16G/tp2/
├── nemochonk-nano/
│   ├── mxfp8_mxfp4/
│   │   └── 4x16G/
│   │       └── pp4/
│   └── experimental/
│       └── mxfp8_mxfp4/
│           └── 4x16G/
│               └── pp4/
├── qwen38-flash-next/
│   └── experimental/
│       ├── nvfp4_w4a16/
│       │   └── 8x16G/
│       │       └── tp8/
│       ├── gguf_iq1_m_coder/
│       │   └── 4x16G/
│       │       └── tp4/
│       └── gguf_ud_q2_0/
│           └── 4x16G/
│               └── tp4/
└── deepseek-v41-flash-1017/
    └── experimental/
        └── gguf_iq2_xxs/
            └── 8x16G/
                └── tp8/
```

Each leaf directory holds route `.env` files; experimental routes also set
`EXPERIMENTAL=1`.

Each model has an overall guide with its weights, layout, routes, and benchmark
notes under `profiles/<model>/README.md` (and `README.zh-CN.md`).

- **Model**: the model directory, such as `qwen4-35b-a3b`, `qwen38-27b`,
  `muse15-30b`, or `nemochonk-nano`.
- **Quantization**: the checkpoint weight format and runtime weight/activation
  scheme, such as `int4_w4a8`, `nvfp4_w4a16`, `fp8_w8a16`, `int4_w4a16`,
  `int8_w8a8`, `mxfp8_mxfp4`, `inkling2`, or `gguf_iq2_xxs`. KV cache precision
  remains a route parameter (`KV_CACHE_DTYPE`) and is also encoded in the route
  filename.
- **Hardware capacity**: `<count>x<per-GPU capacity>G`. `2x22G` and `4x22G`
  are two and four 22 GiB RTX 2080 Ti cards; `2x16G`, `4x16G`, and `8x16G` are
  2, 4, and 8 × 16 GiB Tesla T10 cards. Four-card 2080 Ti TP4 profiles span
  two NVLink islands and require BAR1 P2P kernel modules plus
  `NCCL_P2P_LEVEL=SYS`; the 2x22G profiles stay inside one bridge and need
  neither.
- **Topology**: tensor/pipeline layout, such as `tp2`, `tp4`, `tp8`, `tp2pp2`,
  or `pp4`.
- **Kernel variant suffix**: a `-wint8` suffix on a Muse INT8 route selects the
  self-developed SM75 W8A8 per-warp kernel (`VLLM_SM75_WINT8_LINEAR=force`);
  the same route without the suffix uses the default Humming kernel.

Select a model guide for model weights, Profile files, and benchmarks:

| Model | Quantizations | Hardware and topology |
| --- | --- | --- |
| [Qwen4 35B-A3B](qwen4-35b-a3b/README.md) | INT4 W4A16, NVFP4 W4A16, FP8 W8A16 | 2x22G TP2; 4x22G TP4; 2x16G TP2; 4x16G TP4 / TP2 × PP2 |
| [Qwen3.8-27B](qwen38-27b/README.md) | INT4 W4A16, NVFP4 W4A16, FP8 W8A16 | 2x22G TP2; 2x16G TP2; 4x16G TP4 |
| [Qwen3.6-35B-A3B](qwen36-35b/README.md) | FP8 W8A16 | 2x22G TP2 |
| [Inkling 2 Mini](inkling-2-mini/README.md) | NVFP4 W4A16 | 2x22G TP2; 2x16G TP2; 4x16G TP4 |
| [Muse-Glimmer 1.5 30B](muse15-30b/README.md) | INT4 W4A8, NVFP4 W4A16, INT8 W8A8, FP8 W8A16 | 2x22G TP2; 2x16G TP2; 4x16G TP4 / TP2 × PP2 |
| [NemoChonk Nano 95B](nemochonk-nano/README.md) | MXFP8 W8A16 / MXFP4 W4A16 | 4x16G PP4 |
| [Qwen3.8 Flash Next](qwen38-flash-next/README.md) | GGUF IQ1_M Coder, GGUF UD-Q2_0, NVFP4 W4A16 | 8x16G TP8; 4x16G TP4 |
| [DeepSeek V4.1 Flash 1017 Coder](deepseek-v41-flash-1017/README.md) | GGUF IQ2_XXS | 8x16G TP8 |

Experimental routes live under `profiles/<model>/experimental/`. Their Profile
files also set `EXPERIMENTAL=1`, and their model guide marks the corresponding
sections and routes as experimental. In the classic Launcher, open
**Profile preset → Experimental profiles**; the Launcher Console shows them in
the model hierarchy.

Fidelity-first routes such as Qwen4 live under `profiles/<model>/quality/`.
They keep the same profile format but trade throughput and context capacity for
lower numerical drift (for example FP16 target KV on Qwen4). Regular routes
remain the default for maximum context and throughput and stay selectable; when
a quality route matches the model family, quantization, and GPU count, the
Launcher Console auto-apply prefers it as the quality-first default. The
validator enforces the allowed KV precision for the Qwen4 quality subtree.

Muse routes use tier-first paths,
`profiles/muse15-30b/{quality,normal,fast,aggressive}/<quantization>/`.
`quality/` is the all-off baseline tier for every Muse quantization (INT4
W4A8, NVFP4 W4A16, INT8 W8A8, and FP8 W8A16) and includes the 2×400K INT4
reference profile. Only INT4 W4A8 ships validated `normal/`, `fast/`, and
`aggressive/` profiles: `normal/` enables only DFlash plan-ahead
(`VLLM_DFLASH_PREP_SEQ_LENS=1`), preserving the original context budgets with
bit-exact outputs; `fast/` enables the W4A8 output-gate merge and plan-ahead
(about +0.50 GiB/GPU, paired with a smaller context budget); `aggressive/`
enables all three switches including Triton non-causal split-K. Both `fast/`
and `aggressive/` also ship 4×350K and 8×170K NVFP4-KV variants for higher
concurrency at lower KV precision and prefill throughput. Split-K can change
low-order FP16 rounding and therefore greedy trajectories on some open-ended
tasks. For NVFP4, INT8, and FP8 Muse routes only the `quality/`
baseline is shipped; users can opt in to these switches with `--set`/exported
environment variables or a local profile under the desired tier. These
switches require the SM75 runtime image with the matching patches; without
them, the profile runs with the original path and the switches are ignored.

The Launcher also resolves legacy hardware-first paths and historical profile
filenames in saved state and scripts to the new layout, including the
per-model `experimental/` directory. New scripts and state should use the new
paths.

`./launcher.sh` selects the model, GPU topology, port, chat template, reasoning,
and mode. The default mode is `fast`. Use `MODEL_DIR` for target weights and
`SPECULATIVE_MODEL` for a DFlash draft. Preview the resolved route with
`./launcher.sh --print-config`. [Non-interactive launch](../docs/non-interactive-launch.md)

Set `PER_REQUEST_SPEC_DECODE_METRICS=none|summary|detailed` in the launcher to
control per-request speculative decoding metrics.

## Profile format

The filename follows `<decoder>-<kv>-<concurrency>x<context>-<message>.env`.
The directory encodes the model, quantization, hardware capacity, and topology;
the filename encodes the runtime route. For example,
`qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env` is a
four-T10 TP2 × PP2 FP8 route with MTP/3 and FP8 KV.
Muse pipeline profiles can set `MUSE_PP_LAYER_PARTITION` to two comma-separated positive decoder layer counts totaling 52, for example `29,23`.
Qwen4 TP2 × PP2 profiles set `QWEN4_PARALLEL=tp2pp2` and a `QWEN4_PP_LAYER_PARTITION` of two comma-separated positive decoder layer counts totaling 40, for example `21,19` or `22,18`. Qwen4 NVFP4 KV TP2 × PP2 profiles use MTP with the FP8 checkpoint as draft (`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`); a relative draft path is resolved against the NVFP4 target directory's parent when it already exists, otherwise override `SPECULATIVE_MODEL` with the absolute FP8 checkpoint path. In fast mode the launcher enables the SM75 tuned QSA/GDN/PCIe kernel environment for TP2 × PP2 without `--enable-hc-sp`, because HC sequence parallelism is restricted to PP1 in the runtime and forcing `QWEN4_HC_SP=1` on PP>1 fails fast; the FP8 four-stream MTP profile uses 1,024-token chunks to keep the tuned four-card peak spread below 3%. Qwen4 FP8 KV TP2 × PP2 incremental DFlash2 profiles use `SPECULATIVE_METHOD=dflash`, `SPECULATIVE_TOKENS=7`, and `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2`; they require the `docker/sm75/patches/qwen4/dflash2-pp2.patch` runtime patch and keep `QWEN4_PP_LAYER_PARTITION` in `20,20`, `21,19`, `22,18`, or `23,17` so auxiliary capture layers stay on ordered PP stages.
Match the filename to the route values. The context label uses decimal thousands, so
`MAX_MODEL_LEN=262144` appears as `262K`. Set `SPECULATIVE_METHOD` to
`none`, `mtp`, `dflash`, or `dspark` and set `SPECULATIVE_TOKENS` to the
draft length. DSpark loads its draft from the official Inkling checkpoint.

A Profile is a context and memory reference for a route, not a hard model
metadata constraint. Checkpoint properties (`MODEL_FAMILY`, `MODEL_VARIANT`,
`QUANTIZATION`) are derived from `MODEL_DIR` (`config.json`, GGUF metadata, and
`hf_quant_config.json`/`params.json` when available). Explicit CLI/environment
overrides win; legacy values in a Profile are used only as a fallback when
checkpoint metadata is unavailable, and a metadata mismatch does not reject a
route that the runtime can start.

Use one `KEY=value` per line. Required fields are `KV_CACHE_DTYPE`,
`MAX_MODEL_LEN`, `GPU_UTIL`, `MAX_NUM_SEQS`, `MESSAGE_TYPE`,
`SPECULATIVE_METHOD`, and `SPECULATIVE_TOKENS`. The legacy metadata keys
`MODEL_FAMILY`, `MODEL_VARIANT`, and `QUANTIZATION` remain optional for local
Profiles. [Example Profile](qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env)

Muse profiles may set `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE` and
`VLLM_TRITON_NONCAUSAL_SPLITK` to `0` or `1`, and
`VLLM_DFLASH_PREP_SEQ_LENS` to `0`, `1`, or `2`; the environment defaults are
`0`, while the shipped `normal/` profiles set plan-ahead to `1`, `fast/` sets
merge gate and plan-ahead, and `aggressive/` sets all three. Non-INT4 Muse
profiles ship only the `quality/` baseline with switches off.

The launcher selects the KV page layout and displays it in `--print-config`.
Existing `VLLM_KV_CACHE_LAYOUT` overrides still take precedence.
Dual RTX 2080 Ti Inkling DSpark profiles explicitly select `LBNHC`.

Validate local Profiles with `bash tools/validate_profiles.sh`.
The validator also lists supported optional fields and checks the directory
shape. [Validator](../tools/validate_profiles.sh)

Flash Next profiles set the fixed device KV budget with `KV_CACHE_MIB` per GPU.
PLE placement is a launcher setting.
