# Muse-Glimmer 1.5 30B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/muse15-30b/
├── int4_w4a8/
│   ├── 2x16G/
│   │   └── tp2/
│   └── 2x22G/
│       └── tp2/
├── nvfp4_w4a16/
│   ├── 2x16G/
│   │   └── tp2/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
├── int8_w8a8/
│   └── 4x16G/
│       ├── tp2pp2/
│       └── tp4/
└── fp8_w8a16/
    └── 4x16G/
        ├── tp2pp2/
        └── tp4/
```

## int4_w4a8

Weights [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-1x1M-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,561,356 | 2,290.12 / 181.97 | 2,472.57 / 182.78 | — |
| [dflash2-int4kv-2x650K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 2 × 650,000 | 1,308,349 | 2,337.94 / 177.87 | 2,474.87 / 180.01 | 314.56 |
| [dflash2-int4kv-4x262K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 4 × 262,144 | 1,077,111 | 2,438.13 / 180.23 | 2,441.45 / 182.30 | 469.02 |
| [dflash2-fp8kv-2x400K-text-image.env](int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | DFlash2/7 | text+image | 2 × 400,000 | 908,714 | 2,301.11 / 198.61 | 2,439.45 / 197.23 | 348.23 |

W4A8 language projections with dynamic per-token INT8 activations, INT4 group32 KV in global layers or FP8 KV, automatic KV sizing and text-and-image input. The four-stream 4 × 262K profile uses `GPU_UTIL=0.89`; it was validated with a 16 MiB Launcher staging budget and enables staged INT4 FlashInfer FA2 prefill. Its 4 × 262K throughput and full-context staged-path check were measured on a pre-release test image built from the development tree (updated `int4_fi_prefill.py` on top of `vllm-2080ti:0.3.8-vllm0.34.0`), not on the previously published final image until rebuilt. The profile was renamed from `dflash2-fp8kv-2x262K-text-image.env` to `dflash2-fp8kv-2x400K-text-image.env`; saved launcher state, `--profile-file` and scripts using the old route name resolve to the new profile (the earlier 2 × 262K measurements and cold-prefill result are retained in the [benchmark reference](../../docs/muse-glimmer-benchmarks.md#2xt10--int4)). The FP8-KV 2 × 400K preset follows [lepoulet1/VLLM-SM75-lepoulet](https://github.com/lepoulet1/VLLM-SM75-lepoulet) (`7851c990`, Apache-2.0), adapted to this repository's route schema and automatic KV sizing. 4K/128 is a three-run median, 32K/512 is one run, and the last column is N-way concurrent decode. The FP8-KV profile passed a two-stream full-context stress check (399,900-token prompts with 16 output tokens each; both HTTP 200, no OOM or preemption) and a 1280×960 image-card check (1,532 image tokens) that read both OCR strings and all colors and identified the triangle and rectangle, but described the blue circle as "oval" (a strict "circle" word match fails, as on the earlier 2 × 262K probe); the INT4 group32 2 × 650K baseline passed 4K/32K/concurrency, a full-context 2 × 650K stress check at `GPU_UTIL=0.90`, and the strict small image-card check, while both routes passed text checks (see the [benchmark reference](../../docs/muse-glimmer-benchmarks.md#2xt10--int4)).

With prefix caching enabled and the opt-in SWA next-turn retention (global launcher settings `--prefix-cache-retention-interval 17920 --prefix-cache-next-turn-retention 1`), the 1x1M route retained 7,040 of 7,094 turn-2 prompt tokens and 7,104 of 7,137–7,138 turn-3 prompt tokens in a 2xT10 greedy multi-turn test, reducing uncached turn-2 tokens from 246 to 54; see the [launch guide](../../docs/non-interactive-launch.md#swa-next-turn-prefix-retention). The option is off by default.

DFlash routes also accept the opt-in `VLLM_DFLASH_PREP_SEQ_LENS` flag (`0` off by default, `1` reuse exact prefetched `seq_lens`, `2` verify every reuse). On the 2 × T10 INT4 route, mode 1 matched baseline token IDs in all 12 parity cases and raised decode by 20.5% at 4K/128 and 25.1% at 32K/512 in a fixed-token A/B without a prefill regression; enable it with `--set VLLM_DFLASH_PREP_SEQ_LENS=1`. Method, cached-prompt behavior and the rejected 3D-attention variant are documented in [DFlash exact seq_lens prefetch](../../docs/muse-glimmer-benchmarks.md#dflash-prep-seq-lens).

A separate 2 × T10 check of DFlash2 `n=15` against the shipped `n=7` on Launcher real tasks, GSM8K and HumanEval is documented in [Muse-Glimmer DFlash2 speculative width](../../docs/muse-glimmer-dflash2-width.md); `n=7` remains the shipped default.

### 2x22G

tested on 2x2080Ti 22 GiB (reported 3 × 1M profile).

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-int4kv-3x1M-text-image.env](int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env) | INT4 group32 | DFlash2/7 | text+image | 3 × 1,000,000 | 3,105,272 | 3,599.73 / 258.30 | 3,121.66 / 261.99 | 516.57 |

The 2 × 2080 Ti 22 GiB three-stream profile uses `MAX_BATCHED_TOKENS=2048` and `GPU_UTIL=0.92`; the reported startup KV pool is 3,105,272 tokens (3.11× 1,000,000), which passes the 3 × 1,000,000 admission check. The reference numbers were measured with prefix caching enabled and unique benchmark prefixes: 4K/128 and 32K/512 are single-stream prefill / decode tok/s, and the final column is 3-way 128/8096 aggregate decode tok/s (shared decode interval). Image smoke passed. The profile is included from that 2 × 2080 Ti 22 GiB report; full-context 3 × 1M stress was not part of the report.

## nvfp4_w4a16

Weights [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · DFlash2 assistant [Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

### 2x16G

tested on 2xT10.

| Profile | Target KV | Speculative | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | DFlash2/7 | text+image | 1 × 1,048,576 | 1,659,521 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 2 × 750,000 | 1,694,699 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 4 × 375,000 | 1,620,501 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | DFlash2/7 | text+image | 8 × 170,000 | 1,392,617 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env) | FP8 | DFlash2/7 | text+image | 1 × 900,000 | 1,016,025 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |

NVFP4 weights with NVFP4 or FP8 target KV, DFlash2/7, FP16 draft KV and automatic KV sizing on 2 × T10. 4K/128 and 32K/512 are single-stream; the last column is N-way concurrent decode.

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | Scheduler (tokens / step) | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-4x1M-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 4 × 1,048,576 | 4,541,838 | 256 / 1 | 1,438.55 / 162.58 | 1,715.63 / 166.04 | 502.62 |
| [dflash2-nvfp4kv-8x512K-text-image.env](nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env) | NVFP4 | DFlash2/7 | TP2 × PP2 | text+image | 8 × 512,000 | 4,131,877 | 128 / 4 | 1,530.48 / 164.42 | 1,766.00 / 166.14 | 721.07 |
| [dflash2-nvfp4kv-2x1M-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 2 × 1,048,576 | 4,099,284 | — | 1,229.40 / 196.58 | 1,366.50 / 196.77 | 347.41 |
| [dflash2-nvfp4kv-4x512K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 4 × 512,000 | 3,885,972 | — | 1,281.62 / 197.99 | 1,353.96 / 201.43 | 571.83 |
| [dflash2-nvfp4kv-8x256K-text-image.env](nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env) | NVFP4 | DFlash2/7 | TP4 | text+image | 8 × 256,000 | 3,530,452 | — | 1,270.79 / 194.34 | 1,352.81 / 202.29 | 825.87 |

TP2 × PP2 and TP4 NVFP4 routes with DFlash2/7, FP16 draft KV and FULL decode CUDA Graphs. 4K/128 and 32K/512 are single-stream; the last column is N-way concurrent decode.

## int8_w8a8

Checkpoint and bundled draft [Muse-Glimmer-1.5-30B-Coder393-EfficientThink INT8](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/tree/c1d003d164cdfd63707f16b9da961f2ce5015018/INT8)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-2x750K-text-image.env](int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | 2 × 750,000 | 1,512,735 | 1,576.15 / 110.42 | 2,187.74 / 110.49 | 187.56 |
| [dflash2-fp8kv-1x262K-text-image.env](int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | TP4 | 1 × 262,144 | 948,782 | 1,287.13 / 152.03 | 1,427.61 / 154.44 | — |

Coder393-EfficientThink INT8 checkpoint served with the v0.3.8 W8A8 path (`QUANTIZATION=humming`; default `VLLM_SM75_WINT8_LINEAR=auto` keeps W8A8 layers on the Humming engine, while only eligible W4 `pack-quantized` layers auto-promote to the generic `vllm_sm75_wint8` backend; `force` or explicit `--quantization sm75_wint8` opts W8 layers into the generic path, and `off` forces Humming), FP8 target KV, DFlash2/7 and FULL decode CUDA Graphs; requires the Humming epilogue patch in the repository Dockerfile. TP2 × PP2 uses a 31/21 layer split with automatic KV sizing at `GPU_UTIL=0.91`; TP4 now uses automatic KV sizing at `GPU_UTIL=0.93` (948,782 tokens, 3.62× 262,144). The table rows above record the v0.3.8 Humming baseline. A follow-up optimization pass on the generic backend measured forced W8 at 1,285.13 / 137.91 tok/s at 4K/128 and 1,435.75 / 140.48 at 32K/512 on a matched same-PCIe-switch 4 × T10 set versus 1,320.28 / 143.56 and 1,477.88 / 145.34 for the matched Humming control (2.7–2.9% slower prefill, 3.3–3.9% slower decode), so shipped W8A8 profiles keep the Humming engine by default. 4K/128 is the median of three warmed synthetic continuation runs. An image-card OCR/color/shape check passed on both profiles, and a 65,158-token natural-filler archive-key retrieval check passed at the configured concurrency (one TP4 stream, two TP2 × PP2 streams). The [benchmark reference](../../docs/muse-glimmer-benchmarks.md#sm75-generic-w8a8w4a8-backend-comparison) records the full comparison and Muse INT4 test-image regression results.

## fp8_w8a16

Weights [Firworks Muse-Glimmer-1.5-30B-fp8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) · DFlash2 assistant [Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Parallelism | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 1 × 1,048,576 | 1,351,229 | 1,279.98 / 108.77 | 1,700.39 / 110.16 | — |
| [dflash2-fp8kv-2x560K-text-image.env](fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env) | FP8 | DFlash2/7 | TP2 × PP2 | text+image | 2 × 560,000 | 1,283,030 | 1,337.19 / 109.86 | 1,672.24 / 110.07 | 201.17 |
| [dflash2-fp8kv-1x1M-text-image.env](fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env) | FP8 | DFlash2/7 | TP4 | text+image | 1 × 1,048,576 | 1,067,528 | 1,153.82 / 150.18 | 1,244.45 / 154.59 | — |

Firworks W8A16 weights with Meta's BF16 DFlash2 assistant on TP2 × PP2 and TP4, with automatic KV sizing. 4K/128 and 32K/512 are single-stream; the 2 × 560K row reports N-way concurrent decode for its two-stream 128/8096 lane.

## Notes

### General

- All v0.3.8 NVFP4, FP8-KV, INT4 and INT8 routes are multimodal (`MESSAGE_TYPE=text+image`); NVFP4, FP8-KV, INT4 and INT8 routes all use automatic KV sizing (`KV_CACHE_MIB` removed): INT8 TP2 × PP2 at `GPU_UTIL=0.91` and TP4 at `GPU_UTIL=0.93` (948,782 tokens, 3.62× 262,144). Images use the checkpoint's default tokenization (`max_image_tokens` 4096 in `processor_config.json`; v0.3.8 removed the earlier 512-token profile override to preserve detail). On the 1280×960 image card (1,532 image tokens), the INT4 FP8-KV 2 × 400K route read both OCR strings and all colors and identified the triangle and rectangle, but called the blue circle "oval"; a strict shape-word check for "circle" therefore fails, as it did on the earlier 2 × 262K route. Startup KV capacity was 908,714 tokens. The native model context is 1,048,576 tokens (`max_position_embeddings`).
- On tight 16 GiB `SKIP_MM_PROFILING=1` routes, very high-resolution or multi-image prompts can restore a per-image cap via Launcher Console (`Max image tokens per image`) or `--set MM_PROCESSOR_KWARGS='{"images_kwargs":{"max_image_tokens":512}}'` if vision activations approach OOM; v0.3.8 ships no cap by default.
- Disk KV caching (`KV_DISK_CACHE_DIR`) supports Muse-Glimmer text and image routes. The v0.3.8 image excludes the in-engine `OffloadingConnector` from vLLM's disaggregated KV-consumer check, keeping the multimodal encoder budget at 4,096 tokens instead of the inflated 76,800 that caused startup OOM ([issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324)).
- The Muse vision MLP is tensor-parallel sharded: on 2 × T10 it reduces model loading from 12.09 GiB to 10.68 GiB per GPU and raises automatic KV capacity above 3.2 GiB; on 4 × T10 FP8 TP4 1 × 1M it loads 10.58 GiB per GPU instead of 12.68 GiB and admits 1M tokens with the vision tower active (`SKIP_MM_PROFILING=1`, `GPU_UTIL=0.92`).
- The v0.3.8 rows use the final `vllm-2080ti:0.3.8-vllm0.34.0` image on Tesla T10s with Launcher fast mode, prefix caching disabled, synthetic continuation, and the standard launcher benchmark lanes: three sequential 4K/128 runs (median), one 32K/512 run, and one full-concurrency 128/8096 run at the profile concurrency. The INT8 rows use the `v0.3.8` image built from the repository Dockerfile, which includes `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`. 4K/128 and 32K/512 are single-stream; the last column is N-way concurrent decode. All rows use `--long-prefill-token-threshold 512 --prefill-schedule-interval 1` unless noted. The 2 × T10 single-stream profiles set `MAX_BATCHED_TOKENS=1024` and its multi-stream profiles set 512; 4 × T10 profiles set 1024 except the TP4 NVFP4 profiles, which set 2048. Startup KV capacity comes from the engine allocation and admission check. [Benchmark method and historical results](../../docs/muse-glimmer-benchmarks.md)

### 2x16G profiles

- These profiles use TP2 on 2 × 16 GiB T10, DFlash2/7, FP16 draft KV and decode CUDA Graphs. The single request stays at 1 × 1M (native 1,048,576-token context), while multi-stream profiles use 2 × 750K, 4 × 375K, 8 × 170K and the INT4 2 × 650K and 4 × 262K routes; FP8 KV uses 1 × 900K, and the INT4 FP8-KV profile uses 2 × 400K.
- INT4 language projections use Humming W4A8 with dynamic per-token INT8 activations; NVFP4 weights use Humming W4A16 and W4A4. INT4 stores group32 KV in global layers and FP16 KV in sliding-window layers; eligible prefill batches stage KV pages in FP16 for FlashInfer within the Launcher-level `MUSE_INT4_FLASHINFER_STAGING_MIB` setting (not stored in route profiles; 32 MiB default at TP2 holds 4,096 FP16 pages, or 65,536 tokens, per chunk). The four-stream 4 × 262K profile was validated with 16 MiB (2,048 pages / 32,768 tokens) to keep runtime headroom at `GPU_UTIL=0.89`; set that value in Launcher if you need the same headroom. Prefixes longer than the staging budget are split into page chunks within the same budget, run through FlashInfer and merged with float32 base-2 LSE online softmax (non-causal prefix chunks plus one causal final chunk per request); decode and ineligible batches use Triton for those layers. The staged path supports any concurrent prefill batch admitted by the scheduler and sizes the shared FlashInfer float workspace and per-wrapper int workspace from `workspace_size()` for the active plan shapes instead of fixed allocations, growing plan slots on demand (falling back to the 64 MiB float / 8 MiB int defaults when the query is unavailable). Concurrency is left to the profile's `MAX_NUM_SEQS` and `GPU_UTIL` rather than a runtime sequence-count cap. The four-stream 4 × 262K profile therefore uses staged FlashInfer FA2 prefill. Staged prefill requires automatic KV sizing or an explicit `KV_CACHE_MIB` of at most 2048 MiB with one sequence or 1792 MiB with multiple sequences; larger explicit budgets keep the Triton INT4 path. The INT4 FP8-KV profile selects `KV_CACHE_DTYPE=fp8` and uses the native FlashInfer FP8 prefill path instead of INT4 staging.
- INT4 group32 KV profiles use automatic KV sizing: `GPU_UTIL=0.92` yields 1,561,356 startup KV tokens for 1 × 1M (1.49×), and `GPU_UTIL=0.90` yields 1,308,349 tokens for 2 × 650K (2.01× 650,000). The 2 × 650K profile previously used `GPU_UTIL=0.91` (1,381,687 tokens) but OOM'd during a 64K/256 request in DFlash2 hidden-state staging; `0.90` adds prefill headroom and passed full-context 2-way concurrency. The four-stream 4 × 262K profile uses `GPU_UTIL=0.89` and allocates 1,077,111 startup KV tokens (4.11× 262,144); it passed full-context four-way concurrency. The INT4 FP8-KV 2 × 400K profile uses automatic KV sizing at `GPU_UTIL=0.91` and allocates 908,714 startup KV tokens (2.27× 400,000); an early 2 × 262K version at `GPU_UTIL=0.94` over-allocated 1,007,175 tokens and OOM'd on the first 4K prefill, so the route uses the dual-stream headroom choice. To experiment on GPUs with more free VRAM, add `--set MUSE_INT4_FLASHINFER_STAGING_MIB=64` (or use Launcher → Settings → Cache) and verify with `--print-config`; native builds can set `VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB`. The value is a Launcher-level per-chunk FP16 staging budget, default 32 MiB, and is not stored in route profiles; the four-stream 4 × 262K profile was validated with 16 MiB.
- The NVFP4, FP8-KV and INT4 rows set `SKIP_MM_PROFILING=1` to avoid the multimodal profiling peak while keeping the vision tower active at inference. The 8 × 170K row uses `GPU_UTIL=0.925` for 8-stream CUDA-graph and prefill headroom; other automatic-KV NVFP4/FP8 TP2 rows use 0.94, and INT4 rows use 0.92 (1 × 1M), 0.90 (2 × 650K), 0.89 (4 × 262K) and 0.91 (FP8-KV 2 × 400K). The strict small image-card OCR/color/shape smoke check passes on the multimodal NVFP4 and INT4 profiles; on the 1280×960 card (1,532 image tokens) the INT4 FP8-KV 2 × 400K route read both OCR strings and all colors and identified the triangle and rectangle, but described the blue circle as "oval" (a strict "circle" word match fails, as on the earlier 2 × 262K probe). The INT4 FP8-KV 2 × 400K route and its INT4-KV baseline comparison were revalidated on the final image; see the [benchmark reference](../../docs/muse-glimmer-benchmarks.md#2xt10--int4).

### 4x16G FP8 and NVFP4 profiles

- FP8 uses Firworks W8A16 weights and Meta's BF16 DFlash2 assistant; NVFP4 uses Meta's NVFP4 weights and matching DFlash2 assistant. The v0.3.8 profiles remove fixed KV budgets, accept text and images with default image tokenization, and use `GPU_UTIL=0.92` for TP2 × PP2 pipeline KV and CUDA-graph headroom, 0.90 for 8 × 512K and 0.90 for all TP4 NVFP4 profiles; the FP8 TP4 1 × 1M profile uses `SKIP_MM_PROFILING=1` and 0.92.
- The 4 × 1M NVFP4 profile uses a 32/20 layer split with a 256-token concurrent prefill cap every scheduler step; the 8 × 512K profile uses a 31/21 split and the launcher defaults of a 128-token cap every four steps. Both use text-and-image inputs and `GPU_UTIL=0.92` (4 × 1M) or 0.90 (8 × 512K). The vision MLP is tensor-parallel sharded across two TP ranks on TP2 × PP2, lowering PP0 model loading and raising FP8 TP2 × PP2 startup capacity; on NVFP4 TP2 × PP2 routes the second pipeline stage still sets the shared KV token limit. All TP4 NVFP4 runs use same-PCIe-switch 4 × T10 sets, DFlash2/7 with FP16 draft KV, `FULL_DECODE_ONLY` decode CUDA Graphs, prefix caching disabled, text-and-image inputs, a 512-token prefill cap every scheduler step, and 0.90 GPU utilization for DFlash2 graph-capture headroom.
- FP8 v0.3.8 runs used same-PCIe-switch T10 sets for TP2 × PP2 and TP4, Launcher fast mode, DFlash2/7 with FP16 draft KV, `FULL_DECODE_ONLY` decode CUDA Graphs, prefix caching disabled, text-and-image inputs, and a 512-token prefill cap every scheduler step. TP4 1 × 1M loads 10.58 GiB per GPU and admits 1,067,528 KV tokens (1.02×). The image-card OCR/color/shape smoke check passes on the multimodal FP8 TP4 route; the NVFP4 tables retain historical fixed-budget runs in the [benchmark reference](../../docs/muse-glimmer-benchmarks.md).

### 4x16G INT8 profiles

- The Coder393-EfficientThink checkpoint uses per-channel INT8 weights and dynamic per-token INT8 activations for quantized language-model projections. Use the `INT8` directory as the target checkpoint and `INT8/DFlash-2` as the draft.
- The v0.3.8 image (vLLM 0.34.0, CUDA 13.0) built from the repository Dockerfile includes the Humming epilogue patch `docker/sm75/patches/humming/humming-int8-epilogue-scale.patch` and selects Humming via `QUANTIZATION=humming`. On SM75 the patch applies per-channel weight scales to INT32 accumulators in FP32 before narrowing to FP16; an unpatched image collapses INT8 TP2 × PP2 output. The default image also installs the generic `vllm_sm75_wint8` backend (`docker/sm75/runtime/w_int8/`); default `VLLM_SM75_WINT8_LINEAR=auto` only auto-promotes eligible W4 layers, keeping W8A8 on Humming, while `force` or `--quantization sm75_wint8` opts W8 into the generic path and `off` forces upstream Humming on the Humming config. Unsupported schemas keep the Humming fallback. Tests used same-PCIe-switch T10 sets for TP4 and TP2 × PP2, FP8 target KV, FP16 draft KV, DFlash2/7 and `FULL_DECODE_ONLY` graphs. TP4 uses automatic KV sizing at `GPU_UTIL=0.93` (948,782 tokens, 3.62× 262,144; `GPU_UTIL=0.94` also passed at 995,328 tokens, and 0.93 keeps one-step headroom). TP2 × PP2 uses automatic KV sizing at `GPU_UTIL=0.91` and a 31/21 layer split; its PP0/PP1 model loading is 10.57/10.65 GiB per GPU and the KV pool is 3.18 GiB (1,512,735 tokens, 2.02× 750K). The 31/21 split gave the highest KV capacity in the partition sweep, and `GPU_UTIL=0.91` leaves activation headroom after `0.92` failed during warm-up.
- Throughput is the median of three warmed synthetic continuation runs per length with prefix caching disabled. Every measured request matched the expected token sequence; input and output lengths are per request and throughput is aggregate tok/s. Concurrent decode uses the full shared decode window; context limits come from startup KV allocation and admission. [Benchmark helper](../../tools/profile_request.py)
- An image-card OCR/color/shape check passed on both profiles; the 65,158-token natural-filler retrieval check passed for one TP4 stream and two concurrent TP2 × PP2 streams. Throughput and probe server logs recorded zero KV preemptions. The retrieval check used `/v1/chat/completions` with `reasoning_effort=low` and `include_reasoning=false` and required the requested key in the final answer field.

## Setup

Download the Coder393-EfficientThink INT8 checkpoint and bundled draft:

```bash
hf download nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink \
  --revision c1d003d164cdfd63707f16b9da961f2ce5015018 \
  --include 'INT8/*' --local-dir ./models/Muse-Coder393
```

## Launch

Run `./build.sh` first for the NVFP4, FP8 and INT8 routes; INT4 profiles use the same build and need the matching INT4 checkpoint and assistant. The v0.3.8 image applies the Humming epilogue patch (`docker/sm75/patches/humming/humming-int8-epilogue-scale.patch`) and installs the generic SM75 W8A8/W4A8 operator (`docker/sm75/runtime/w_int8/`) in `docker/sm75/Dockerfile`, so the default build includes the INT8 fix and generic dispatch. The same default image applies `docker/sm75/patches/muse/flashinfer-fp8-verify-tile-q.patch` to select 64-row SM75 FlashInfer FA2 Q tiles for 128-row FP8 verification steps (see the [benchmark reference](../../docs/muse-glimmer-benchmarks.md)). Muse fractional-Q4 checkpoints keep their existing `libw4a8.so` W4A8 fast path.

Multimodal NVFP4 1 × 1M on 2 × T10:

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

FP8 on 4 × T10 (TP2 × PP2, then TP4):

```bash
./launcher.sh --profile muse15-30b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

```bash
./launcher.sh --profile muse15-30b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env \
  --model-dir /path/to/Firworks-Muse-Glimmer-1.5-30B-fp8 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

NVFP4 on 4 × T10 (TP2 × PP2, then TP4):

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

With `dflash2-nvfp4kv-4x1M-text-image.env`, pass `--long-prefill-token-threshold 256 --prefill-schedule-interval 1` to reproduce the four-stream benchmark scheduler settings.

```bash
./launcher.sh --profile muse15-30b/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

INT8 Coder393 TP2 × PP2 (select the TP4 profile for a single stream):

```bash
profile=muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env
model_dir="$PWD/models/Muse-Coder393/INT8"
./launcher.sh --profile "$profile" --model-dir "$model_dir" \
  --speculative-model "$model_dir/DFlash-2" --gpu-devices 0,1,2,3 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --long-prefill-token-threshold 512 \
  --prefill-schedule-interval 1
```

## quality

The `quality/` tree holds fidelity-first routes. They are not the default
maximum-context routes; the Launcher Console auto-apply prefers a matching
quality route as the quality-first default while the regular routes remain
selectable for maximum context and throughput.

### 2x16G

| Profile | Target KV | Draft KV | Speculative | Concurrency × context per request |
| --- | --- | --- | --- | ---: |
| [dflash2-fp8kv-2x400K-text-image.env](quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env) | FP8 | FP16 | DFlash2/7 | 2 × 400,000 |

INT4 weights with FP8 target KV and FP16 draft KV. INT4 KV and hybrid KV
routes are intentionally excluded from the quality tree.
