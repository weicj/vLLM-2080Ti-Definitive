# Qwen4 35B-A3B benchmark reference · 2 × T10

[简体中文](qwen4-35b-a3b-2xt10-benchmarks.zh-CN.md) · [Profile](../profiles/qwen4-35b-a3b/README.md)

### GDN prefill warp count

For the AutoRound INT4 route in fast mode, export `VLLM_QWEN4_SM75_GDN_WARPS=8` before starting the launcher to try a larger GDN prefill thread block. The SM75 tuning default is 2 warps. The setting controls the block shape of the existing FP32 recurrence.

On post6, with FP8 target KV, FP16 draft KV, DFlash2 n=7, a single stream and prefix caching disabled, 8 warps raised 4K/128 prefill from 4,925 to 5,212 tok/s on a code prompt and from 4,905 to 5,185 tok/s on a Chinese prose prompt. These are medians of three interleaved runs for each setting. On the post7 extension, 2, 4 and 8 warps produced bit-identical outputs, final states and checkpoints across the tested SM75 prefill shapes.

## Experimental Humming route for AutoRound INT4

The shipped AutoRound profile selects `QUANTIZATION=compressed-tensors` (W4A16). As an opt-in experiment, `--set QUANTIZATION=humming` selects vLLM's Humming engine for the same checkpoint. Selecting Humming does not by itself make the route W4A8: without an input-quantization override, the checkpoint runs Humming W4A16 using its own input schema.

| `QUANTIZATION` | `VLLM_HUMMING_INPUT_QUANT_CONFIG` | Resulting route |
| --- | --- | --- |
| `compressed-tensors` (shipped profile) | unset | compressed-tensors W4A16 |
| `humming` | unset | Humming W4A16 (checkpoint input schema; opt-in, not the measured W4A8 route) |
| `humming` | `{"dtype":"int8"}` | Humming W4A8 (measured opt-in route) |

`VLLM_HUMMING_INPUT_QUANT_CONFIG` accepts either a JSON object or a path to a JSON file; `dtype` is an alias for `a_dtype`. When using a file path, place the file under a path the launcher bind-mounts into the container (for example `$HF_HOME` or the read-only model/draft directory); arbitrary host paths, including the repository root, are not mounted by `tools/docker_runtime.sh`. Only `{"dtype":"int8"}` was benchmarked; other input schemas are untested and must pass Humming's compatibility checks. The opt-in DFlash2 path requires SM75 (compute capability 7.5), TP2/PP1, fast mode, FP8 or NVFP4 target KV, DFlash2 with `SPECULATIVE_TOKENS <= 7`, P2P/custom all-reduce enabled, the `qwen4-35b-a3b/int4_w4a16/2x16G/tp2` profile (or equivalent overrides), and the unquantized-fallback initialization fix from #350. No shipped profile or default changes.

```bash
export VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'
./launcher.sh --model-dir /path/to/Qwen4-35B-A3B-W4A16-AutoRound \
  --profile qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env \
  --speculative-model /path/to/Qwen4-35B-A3B-DFlash2 \
  --gpu-devices 6,7 --tp-size 2 --pp-size 1 --mode fast --port 18802 \
  --set DISABLE_PREFIX_CACHING=1 --set QUANTIZATION=humming
```

On a same-PCIe-switch 2 × T10 pair with the patched runtime, paired persistent medians against the default compressed-tensors W4A16 route were:

| Case | W4A16 baseline | Humming + int8 input | Delta |
| --- | ---: | ---: | ---: |
| 4K/128 prefill (6 runs) | 4,921.4 tok/s | 5,505.6 tok/s | +11.9% |
| 4K/128 decode (6 runs) | 361.9 tok/s | 355.7 tok/s | -1.7% |
| 32K/512 prefill (3 runs) | 4,412.7 tok/s | 4,509.8 tok/s | +2.2% |
| 32K/512 decode (3 runs) | 360.8 tok/s | 353.9 tok/s | -1.9% |

Both routes reached READY, generated coherent greedy completions with matching repeated text, and loaded about 11.24 GiB per rank. The benefit is modest (+12% prefill at 4K/128, +2% at 32K/512, about 2% lower decode) and open-ended sample outputs can differ from W4A16, so this route remains strictly opt-in.

## NVFP4 KV capacity and throughput

The FP8 KV control and near-full-window image test below used the v0.3.5-post3 Marlin runtime.

This profile uses TP2, DCP1, FP16 compute, DFlash2 n=7, and FULL decode CUDA Graph. The target's long-range QSA K/V uses E2M1 values and an E4M3 scale per 16 elements. Each 256-element vector occupies 144 bytes, 43.75% less than with FP8 data. The draft uses FP16 KV.

The profile keeps KV on the GPU, with separate pools for long-range QSA history and bounded model state. The tested configuration uses RAM for Engram. The 208,896-token window includes both input and generation. The Launcher defaults to four images per request with a 50,176-pixel processing cap per image. Change the count under **Profile manager → Edit current runtime parameters → Message type** or with `--set MM_IMAGE_LIMIT=N`.

This NVFP4 KV profile follows the global Launcher **Prefix cache** setting, which defaults to enabled. This route rejects disk KV with either prefix-cache setting. On 2 × T10, a repeated 33,000-token text request reused 32,256 tokens with identical greedy output. A repeated 204,250-token request with four images at the start reused 202,752 tokens and returned the same answer. A separate 205,000-token text request recorded zero cache hits on repeat, with identical greedy output. The cause of that miss remains undetermined. The 208,896-token window applies with either cache setting.

At this window size, the complete GPU KV allocation was 1.03 GiB per GPU. An FP8 KV control with the same independent pools and settings allocated 1.47 GiB per GPU at startup. NVFP4 saved 453 MiB per GPU (30.1% of the total KV allocation).

| Test | FP8 KV | NVFP4 KV |
| --- | ---: | ---: |
| 4K/128 | 5,008 / 323 | 5,018 / 309 |
| 32K/512 | 4,215 / 319 | 4,448 / 304 |

Values are prefill / decode in tok/s. All runs used the same two T10s under one PCIe switch, NVFP4 weights, a 208,896-token window, DFlash2 n=7 and 2,048-token chunks with the vLLM v0.34.0-based runtime. Text and image input was enabled. Throughput uses single-stream high-acceptance synthetic text continuation, with a three-run median for 4K/128 and one measured run for 32K/512. The optimized path reuses the short QSA prefill and reduces the unpacking work in paged prefill and decode.

A separate request with 204,004 input tokens, including 49 image tokens, correctly identified the color of a shape and retrieved a code placed in the middle of the text with both KV precisions.

```bash
./build.sh
./launcher.sh --profile qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env \
  --gpu-devices 0,1 --tp-size 2 --ple-placement ram \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2
```

### Experimental routed expert count

Both experimental presets use RadixArk NVFP4 weights, NVFP4 target KV, DFlash2 n=7 with FP16 draft KV, and Token Alpha calibration. Select them under **Profile manager → Apply profile preset → Experimental profiles**.

| Profile | Startup GPU KV tokens | 4K/128 throughput | 32K/512 throughput | 100K/512 throughput |
| --- | ---: | ---: | ---: | ---: |
| Default Top-8 | 208,896 | 5,355 / 314 | 4,695 / 307 | 4,389 / 292 |
| [dflash2-nvfp4kv-1x208K-top4-text-image.env](../profiles/qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env) | 208,896 | 5,882 / 312 | 5,096 / 308 | 4,749 / 292 |
| [dflash2-nvfp4kv-1x208K-top16-text-image.env](../profiles/qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env) | 208,896 | 4,681 / 284 | 4,146 / 274 | 3,893 / 261 |

Values are prefill / decode in tok/s. These measurements used post5, TP2 on the same two T10s, Humming MoE and single-stream synthetic continuation. Both calibrated runs used the Top-K patch. The 4K result is the median of three measured runs. The 32K and 100K results each use one warmed measurement. [Benchmark details](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304)

#### Reasoning-quality test

The five routing choices were also compared on the same 250-question set. The set contains AIME25, GSM8K, CRUXEval-O, BIG-Bench Hard logic, BFCL v4 simple Python tool-call JSON, and MMMLU PT-BR. Each configuration sampled one response per question with high reasoning effort, temperature 0.6, top-p 0.95, sampling top-k 20, a fixed per-question seed, and an 8,192-token completion limit. The test used the same RadixArk NVFP4 weights, NVFP4 target KV, TP2, Humming MoE, DFlash2 n=7, and FP16 draft KV as the profiles. Scores use exact numeric answers, Python literals, options, or JSON function calls as appropriate.

| Routing | Correct | Mean completion tokens |
| --- | ---: | ---: |
| Checkpoint Top-8 | 227/250 (90.8%) | 866 |
| Top-4 | 204/250 (81.6%) | 1,441 |
| Top-4 + Token Alpha | 207/250 (82.8%) | 1,112 |
| Top-16 | 229/250 (91.6%) | 845 |
| Top-16 + Token Alpha | 228/250 (91.2%) | 751 |

Compared with checkpoint Top-8, calibrated Top-4 scored 8.0 percentage points lower (paired 95% CI −12.4 to −3.6). Calibrated Top-16 scored 0.4 percentage points higher (−2.4 to +3.2). At the same expert count, calibration changed accuracy by +1.2 percentage points for Top-4 (−3.2 to +5.6) and −0.4 for Top-16 (−3.6 to +2.4). The original 210-question experiment reported larger gains on SGLang with FP8 KV and an RTX PRO 6000. [Test method and paired results](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/304#2t10-reasoning-quality) · [Original SGLang report](https://github.com/sgl-project/sglang/issues/57122)

In the interactive launcher, open **Profile manager → Edit current runtime parameters → Qwen4 routed experts**. Pick an expert count, then select `none` or `token_alpha`. Choose **Checkpoint default** to restore Top-8 for this checkpoint. The launch summary shows the selection before startup.

For a scripted launch, use the following complete JSON value to try Top-4 with Token Alpha calibration. The `--set` option replaces the entire `ADDITIONAL_CONFIG_JSON`, so include any other settings your launch uses in this object. The interactive menu merges its Qwen4 selection into the existing object. [Paper](https://arxiv.org/abs/2612.13386)

```bash
--set 'ADDITIONAL_CONFIG_JSON={"qwen4_moe":{"top_k":4,"norm_calibration":"token_alpha"},"gdn_prefill_backend":"flashqla_legacy"}'
```

The checkpoint supplies the default Top-8 and the reference for calibration. Choose `"norm_calibration":"none"` to compare the same expert count with standard renormalization. The option applies to the Qwen4 SM75 target and requires EPLB and routed-expert return to be disabled.
