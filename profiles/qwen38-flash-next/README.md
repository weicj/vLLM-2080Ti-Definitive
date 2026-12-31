# Qwen3.8 Flash Next

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/qwen38-flash-next/
└── experimental/
    ├── nvfp4_w4a16/
    │   └── 8x16G/
    │       └── tp8/
    ├── gguf_iq1_m_coder/
    │   └── 4x16G/
    │       └── tp4/
    └── gguf_ud_q2_0/
        └── 4x16G/
            └── tp4/
```

## Experimental

All routes for this model live under `profiles/qwen38-flash-next/experimental/` and set `EXPERIMENTAL=1`.

### gguf_iq1_m_coder

Weights [ISTA Coder IQ1_M and vision projector](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43) · Config/tokenizer [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · DFlash2 draft [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 throughput | 32K/512 throughput |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-3x262K-text-image.env](experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env) | FP8 | DFlash2/7 | 3 × 262,144 | 786,432 | 1 | 1233.53 / 146.46 | 1055.65 / 138.44 |
| [dflash2-fp8kv-3x262K-text-image.env](experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env) | FP8 | DFlash2/7 | 3 × 262,144 | 786,432 | 3 | 1217.15 / 202.51 | 1028.36 / 190.07 |

Experimental TP4 × PP1 profile with DCP=2, FP8 E4M3 KV, DFlash2 n=7, 2,048-token prefill chunks and FULL decode CUDA Graph. 4K/128 is a three-run median; 32K/512 is one run.

### gguf_ud_q2_0

Weights [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q2_0) · Config/tokenizer [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · DFlash2 draft [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 throughput | 32K/512 throughput |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x262K-text-image.env](experimental/gguf_ud_q2_0/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 1 × 262,144 | 262,144 | 1 | 1196.30 / 161.95 | 1007.15 / 150.51 |

Experimental TP4 × PP1 profile with DCP=2, FP8 E4M3 KV, DFlash2 n=7, 2,048-token prefill chunks and FULL decode CUDA Graph. 4K/128 is a three-run median; 32K/512 is one run.

### nvfp4_w4a16

Weights [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · DFlash2 draft [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 8x16G

tested on 8xT10.

| Profile | Target KV | Speculative | Context | Startup GPU KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-3x240K-text-image.env](experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env) | FP8 | DFlash2/7 | 3 × 240,000 | 720,000 | 1 | 3080.72 / 257.24 | 2292.20 / 233.78 |
| [dflash2-fp8kv-3x240K-text-image.env](experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env) | FP8 | DFlash2/7 | 3 × 240,000 | 720,000 | 3 | 2848.51 / 498.36 | 2245.93 / 445.77 |

Experimental TP8 × PP1 profile with DCP=2, PCIe P2P, Marlin W4A16 experts, FP8 E4M3 KV, DFlash2 n=7 and a 3,200 MiB KV budget per GPU. Launch with `--set DISABLE_PREFIX_CACHING=1` to retain all three 240,000-token slots.

## Notes

### GGUF profiles

- Set `MODEL_DIR` to the original model's local config and tokenizer directory, `GGUF_FILE` to the first downloaded GGUF shard, and `GGUF_MM_PROJ` to the BF16 vision projector. All three paths are available in the interactive runtime menu.
- Prefix Cache can be enabled for Flash Next GGUF with the standard KV allocator; the four-T10 UD-Q2_0 test validated 2 × 8,192 tokens with 1,250 MiB of KV per GPU.
- The vLLM v0.34.0 SM75 development image used additional GGUF kernels, SSD PLE, and FULL decode CUDA Graph; prefill chunks are 2,048 tokens. IQ1_M uses separate KV page pools with a 4,096 MiB KV budget per GPU.
- The v0.3.1 release image confirmed the startup KV capacities and passed an image smoke test for each profile. Throughput is prefill / decode in tok/s using the Launcher text continuation sequence with 100% draft acceptance. Concurrent decode measures total throughput over the shared decode window.

### NVFP4 profile

- Select this preset from **Experimental profiles**. The table uses compact KV allocation with the global Prefix Cache setting disabled. With Prefix Cache enabled on v0.3.7-post3, the same 3,200 MiB per GPU reported 642,352 KV tokens, or an estimated 2.68 requests at 240,000 tokens each; FULL decode CUDA Graphs started successfully, and a second request with the same system prompt hit 15,360 of 15,630 input tokens.
- Measured on a Docker image built from v0.3.5-post2 (vLLM v0.34.0, CUDA 13.0) with SM75 GDN and paged QSA optimizations. On that runtime, reproduce by exporting these values before starting Launcher in fast mode and passing them through to Docker:

```bash
export VLLM_QWEN4_SM75_TUNING=1
export VLLM_QWEN4_SM75_GDN_WARPS=2
export VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1
export VLLM_SM75_QSA_ATTN_CUDA=1
```

- Current launcher default and architecture limit: for the `qwen4` (`Qwen4ExpForConditionalGeneration` / `qwen4_exp`) family, the launcher now injects `VLLM_SM75_QSA_ATTN_CUDA=1` and `VLLM_SM75_QSA_INDEXER_CUBLAS=1` by default even though `QWEN4_SM75_TUNING` is never set for this family; explicit `=0` for either flag (`--set` or exported env) restores the Triton fallback. For Qwen3.8-Flash-Next the QSA attention WMMA kernel is effective; the indexer cuBLAS flag is currently a no-op because the runtime `tune_sm75` gate only accepts `Qwen4MoeForConditionalGeneration`. Extending indexer cuBLAS to `Qwen4Exp` requires a separate runtime/vLLM source change and new measurements. No new Qwen3.8-Flash-Next runtime A/B was run for this default-injection change.
- The GPU KV pool reports 720,000 tokens at startup with CPU and SSD KV offload disabled. Throughput runs used the launcher's repeated `1 2 3 4` sequence and verified all output token IDs. Throughput is in tok/s. For three simultaneous requests, prefill ends at the last first token and decode uses the shared decode window. At each concurrency, 4K/128 reports the median of three runs and 32K/512 reports one run.

### FP8 KV calibration

- Qwen3.8-Flash-Next is in the `qwen4` model family and shares the Qwen4 SM75 calibrated FP8 KV scale path. With the default `QWEN4_SM75_DEFAULT_KV_SCALES=1`, the launcher injects a bundled per-layer scale file when the checkpoint matches the bundled manifest.
- The bundled NVFP4 checkpoint entry is `qwen38-flash-next-nvfp4-nvidia.json` for `Qwen3.8-Flash-Next-NVFP4-NVIDIA` (config sha256 `deef67a61f3311faf051b23dc4192f442c7fee4f9cd2f38cbcbe4da55c763a80`), with 12 QSA layers calibrated on 8xT10 / TP8 / FP8 KV using the repository calibration prompt set.
- The GGUF profiles use the shared Qwen3.8-Flash-Next GGUF base config (`c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca`) across several weight quantizations. With the default `QWEN4_SM75_DEFAULT_KV_SCALES=1`, they inject bundled `qwen38-flash-next-gguf.json`, which inherits the Qwen3.8-Flash-Next-NVFP4-NVIDIA calibrated scales as a shared base-model baseline; exact GGUF weights were not separately calibrated. Explicit `VLLM_SM75_KV_SCALE_FILE=<absolute host path>.json` overrides it (to calibrate exact GGUF weights, run eager (`GRAPH_POLICY=eager`) with `KV_CACHE_DTYPE=fp8` and `VLLM_SM75_KV_CALIBRATE_OUT=<absolute host path>.json`, convert with `python3 tools/build_qwen4_kv_scales.py --raw <raw.json> --out <scales.json> --expected-layers 12 --expected-tp-world <calibration TP world>`, then serve with the explicit file). Calibration runs require `DP_SIZE=1` and `PP_SIZE=1` (TP-only); PP>1/DP>1 would let multiple rank-0 writers overwrite the shared output file with partial layers and is rejected; `QWEN4_SM75_DEFAULT_KV_SCALES=0` disables the bundled default.
- Explicit `VLLM_SM75_KV_SCALE_FILE` overrides the bundled default; `QWEN4_SM75_DEFAULT_KV_SCALES=0` disables it. Scale injection applies only to FP8 KV (`fp8`/`fp8_e4m3`); FP16 KV ignores it. Calibration and scale injection are mutually exclusive. Calibrated FP8 KV still has residual differences from FP16; FP16 KV remains the quality-first route.
