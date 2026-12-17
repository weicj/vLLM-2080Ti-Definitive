# Qwen4 35B-A3B · 2xT10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Weights [AutoRound INT4 W4A16](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Draft capture reference](https://github.com/incoai/splash/pull/951)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [AutoRound INT4](int4/dflash2-fp8kv-1x420K-text-image.env) | 1 × 420,000 | text+image | 440,086 | 5396.99 / 363.72 | 4237.53 / 356.92 |
| [NVFP4 weights with NVFP4 KV](nvfp4/dflash2-nvfp4kv-1x208K-text-image.env) | 1 × 208,896 | text+image | 208,896 | 5334.73 / 312.50 | 4683.23 / 308.00 |

Both profiles were tested on v0.3.5-post4 with 2 × T10 16 GiB under one PCIe switch. Tests use P2P, DFlash2 n=7, FP16 draft KV, RAM Engram, and FULL decode CUDA Graph. AutoRound INT4 uses FP8 target KV and 4,096-token chunks. The NVFP4 KV profile uses 2,048-token chunks.

Both profiles passed image QA. Throughput uses high-acceptance synthetic text continuation, with a median of three 4K/128 runs and one warmed 32K/512 run. The KV capacity comes from the startup logs.

The earlier v0.3.5 dual-stream 200K test reported 398,437 startup KV tokens at 0.97 GPU utilization. Two 200K requests require 400,000.

## AutoRound INT4 shard verification and recovery

A damaged local copy of the AutoRound checkpoint produced corrupted output on 2× T10. Its second weight shard contained non-finite FP16 scales in layer 22, expert 149. The corresponding scales in the publisher's shard are finite.

Run the checker from the repository root with the local checkpoint directory.

```bash
python3 tools/check_qwen4_autoround.py /path/to/Qwen4-35B-A3B-W4A16-AutoRound
```

The checker verifies the four main weight shards and eleven FP8 Engram shards against the publisher's SHA-256 hashes. If any fail, stop the service using this directory and rerun with `--repair`. This needs `curl` and temporary space for the failed shards. The tool verifies each downloaded file before replacing files in the checkpoint directory. Set `HF_ENDPOINT` to use a mirror.

```bash
python3 tools/check_qwen4_autoround.py /path/to/Qwen4-35B-A3B-W4A16-AutoRound --repair
```

Repair recognizes the published indexes from `996e6ed` and `4ffea36`. Their main weight and Engram shards have identical hashes. The separate MTP shard and tokenizer are outside this check. [Published AutoRound snapshot](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound/tree/4ffea364993cef666baef2e9255edf9dbc5bb695)

## NVFP4 KV capacity and throughput

The FP8 KV control and near-full-window image test below used the v0.3.5-post3 Marlin runtime.

This profile uses TP2, DCP1, FP16 compute, DFlash2 n=7, and FULL decode CUDA Graph. The target's long-range QSA K/V uses E2M1 values and an E4M3 scale per 16 elements. Each 256-element vector occupies 144 bytes, 43.75% less than with FP8 data. The draft uses FP16 KV.

The profile keeps KV on the GPU, with separate pools for long-range QSA history and bounded model state. The tested configuration uses RAM for Engram. The 208,896-token window includes both input and generation. The Launcher defaults to four images per request with a 50,176-pixel processing cap per image. Change the count under **Profile manager → Edit current runtime parameters → Message type** or with `--set MM_IMAGE_LIMIT=N`.

Enable GPU prefix caching under **Prefix cache** in the same menu or with `--enable-prefix-caching`. It is opt-in because cache misses reduce prefill throughput. This route rejects disk KV with either prefix-cache setting. On 2 × T10, a repeated 33,000-token text request reused 32,256 tokens with identical greedy output. A repeated 204,250-token request with four images at the start reused 202,752 tokens and returned the same answer. A separate 205,000-token text request recorded zero cache hits on repeat, with identical greedy output. The cause of that miss remains undetermined. The 208,896-token window applies with either cache setting.

At this window size, the complete GPU KV allocation was 1.03 GiB per GPU. An FP8 KV control with the same independent pools and settings allocated 1.47 GiB per GPU at startup. NVFP4 saved 453 MiB per GPU (30.1% of the total KV allocation).

| Test | FP8 KV | NVFP4 KV |
| --- | ---: | ---: |
| 4K/128 | 5,008 / 323 | 5,018 / 309 |
| 32K/512 | 4,215 / 319 | 4,448 / 304 |

Values are prefill / decode in tok/s. All runs used the same two T10s under one PCIe switch, NVFP4 weights, a 208,896-token window, DFlash2 n=7 and 2,048-token chunks with the vLLM v0.34.0-based runtime. Text and image input was enabled. Throughput uses single-stream high-acceptance synthetic text continuation, with a three-run median for 4K/128 and one measured run for 32K/512. The optimized path reuses the short QSA prefill and reduces the unpacking work in paged prefill and decode.

A separate request with 204,004 input tokens, including 49 image tokens, correctly identified the color of a shape and retrieved a code placed in the middle of the text with both KV precisions.

```bash
./build.sh
./launcher.sh --profile 2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env \
  --gpu-devices 0,1 --tp-size 2 --ple-placement ram \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4 \
  --speculative-model /path/to/Qwen4-35B-A3B-Dflash2
```

### Experimental routed expert count

Both experimental presets use RadixArk NVFP4 weights, NVFP4 target KV, DFlash2 n=7 with FP16 draft KV, and Token Alpha calibration. Select them under **Profile manager → Apply profile preset → Experimental profiles**.

| Profile | Startup GPU KV tokens | 4K/128 throughput | 32K/512 throughput | 100K/512 throughput |
| --- | ---: | ---: | ---: | ---: |
| Default Top-8 | 208,896 | 5,355 / 314 | 4,695 / 307 | 4,389 / 292 |
| [Top-4 + Token Alpha](../../experimental/qwen4-moe-topk/2xT10/nvfp4/dflash2-nvfp4kv-1x208K-top4-text-image.env) | 208,896 | 5,882 / 312 | 5,096 / 308 | 4,749 / 292 |
| [Top-16 + Token Alpha](../../experimental/qwen4-moe-topk/2xT10/nvfp4/dflash2-nvfp4kv-1x208K-top16-text-image.env) | 208,896 | 4,681 / 284 | 4,146 / 274 | 3,893 / 261 |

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
