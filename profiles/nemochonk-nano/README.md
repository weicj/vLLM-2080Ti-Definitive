# NemoChonk Nano 95B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/nemochonk-nano/
├── mxfp8_mxfp4/
│   └── 4x16G/
│       └── pp4/
└── experimental/
    └── mxfp8_mxfp4/
        └── 4x16G/
            └── pp4/
```

## mxfp8_mxfp4

Weights [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Benchmark KV budget per GPU | Startup KV tokens | Concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 576 MiB | 363,461 | 1 | 3,343 / 35.1 | 4,997 / 33.9 |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 576 MiB | 363,461 | 2 | 3,808 / 69.9 | 3,454 / 67.5 |
| [mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | NVFP4 | MTP/3 | 1 × 210,000 | 576 MiB | 218,115 | 1 | 3,315 / 76.0 | 5,034 / 50.0 |
| [mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | NVFP4 | MTP/3 | 1 × 72,000 | 256 MiB | 78,620 | 1 | 2,514 / 72.7 | 5,400 / 44.0 |
| [mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | FP8 | MTP/3 | 1 × 56,000 | 256 MiB | 60,307 | 1 | 3,199 / 73.9 | 5,393 / 41.2 |

Run `./build.sh --with-nemochonk` and select a PP4 profile in Launcher. The table retains v0.3.6 preview measurements; v0.3.8 revalidated these routes with the fast-prefill settings in Notes.

## Experimental

The routes below live under `profiles/nemochonk-nano/experimental/` and set `EXPERIMENTAL=1`.

### mxfp8_mxfp4

Weights [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Benchmark KV budget per GPU | Startup KV tokens | Concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env](experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | NVFP4 | AR | 1 × 368,000 | 576 MiB | 373,935 | 1 | 3,281 / 34.6 | 4,971 / 33.5 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 1 | 2,076 / 47.0 | 4,664 / 34.1 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 2,991 / 83.8 | 4,609 / 62.6 |

Experimental 1 × 368K GPU-KV and 2 × 500K host-KV routes; select the host-KV preset from **Experimental profiles**. See Notes for v0.3.8 revalidation and host-memory details.

## Notes

All profiles use the official MXFP8/MXFP4 checkpoint on 4 × 16 GiB Tesla T10 in PP4. Humming runs quantized linear and MoE layers; CUDA Graphs capture 1,024-token PIECEWISE prefill and FULL decode. MTP/3 uses three speculative tokens with FP16 draft attention KV. NVFP4 and FP8 refer to target sparse MQA KV; DSA indexers use FP16, prefill uses FlashQLA GDP, and sparse MQA uses FlashInfer FA2 on supported shapes.

### Fast prefill settings

- 4×T10 profiles set a per-GPU FlashInfer KV staging budget of 32 MiB for FP8 and 64 MiB for NVFP4. This temporary FP16 scratch buffer uses 1 KiB per context token for NemoChonk and is now a per-segment budget: contexts longer than the budget run as bounded segments for both FP8 and NVFP4 sparse MQA. Each segment gathers its paged KV rows into the scratch buffer, runs FlashInfer FA2 sparse MQA, and merges partial outputs with natural-log LSE; short contexts that fit the budget keep the single-stage path. One reusable staging buffer is shared across the requests in a prefill batch.
- The GPU-resident SM75 indexer reads `NEMO_INDEXER_PREFILL_MAX_TOKENS` (default 32,768) as the context-token threshold for its one-shot grouped prefill path. Longer contexts stream exact top-k over fixed-width score tiles with a bounded 4 MiB score workspace and larger grouped query batches, so they no longer fall back to single-row batches; the environment variable and launcher override remain valid.
- Higher staging budgets reduce the number of segments and LSE merges on long prompts when GPUs have more headroom. The budget bounds the FP16 K/V scratch tensor (plus the request merge accumulator), and CUDA Graph capture and other workspaces also need spare VRAM. Both settings are independent of the model context limit, persistent KV allocation, and concurrent prefill scheduling.
- To experiment in Launcher, add `--set NEMO_FLASHINFER_STAGING_MIB=128 --set NEMO_INDEXER_PREFILL_MAX_TOKENS=131072`. Overrides take precedence over the profile; use `--print-config` to see effective values. Runtime defaults without a profile value or override are 32 MiB for FP16/FP8, 64 MiB for NVFP4, and 32,768 tokens for the indexer. Native builds can set `VLLM_NEMO_FLASHINFER_STAGING_MIB` and `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS` before starting vLLM.

### Test notes

- Launcher defaults to the Mistral reasoning parser. The chat API returns the answer in `content` and the parsed thinking in `reasoning`; send `include_reasoning: false` to return only the answer.
- **Host memory recommendation**: use at least 64 GiB of system RAM, and prefer 128 GiB when running other services on the same host. The KV budget is 4 GiB of pinned RAM per PP stage, up to 16 GiB total. The benchmark allocated about 10.9 GiB of pinned KV on a host with about 189 GiB of usable RAM.
- Select the host-KV preset from **Experimental profiles**. Table measurements used the global **Prefix cache** setting disabled. The tested container ran additional indexer and FlashQLA/GDP overlays on the preview image, completed graph capture, produced the expected benchmark tokens, and passed all six text/image quality checks. The startup concurrency estimate was 2.51×.
- The integrated image reproduced a host-KV PIECEWISE capture failure before the [#341 fix](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/341). With the fix, all four PP ranks captured and replayed `FULL_AND_PIECEWISE` graphs with Prefix Cache enabled and disabled. With the cache enabled, each of two concurrent text requests hit 31,104 of 31,836 tokens and the repeated image prefix hit 5,760 of 6,613 tokens. The longest smoke input was 31,839 tokens. The 2 × 500K setting remains experimental.
- With device NVFP4 KV and Prefix Cache enabled on the integrated image, the 2 × 180K autoregressive preset reported 347,852 KV tokens at the historical 576 MiB budget. The updated 608 MiB budget reported 366,625 tokens, completed PIECEWISE and FULL graph capture, and hit 31,616 of 31,836 tokens in each of two concurrent requests. The experimental 1 × 368K preset now uses 640 MiB per GPU. On 4 × T10 with Prefix Cache enabled, the startup run reported 406,309 KV tokens, completed graph capture on all four ranks, and passed the launcher smoke request. The table retains the historical 576 MiB cache-off throughput measurement.
- With device FP8 KV and Prefix Cache enabled, the 1 × 56K MTP/3 preset reported 56,811 KV tokens, completed PIECEWISE and FULL graph capture, and hit 14,976 of 15,636 text tokens and 5,760 of 6,613 image-prefix tokens. Cold and warm runs of the same text request generated identical token IDs.
- Tests used 4 × 16 GiB Tesla T10, NVIDIA driver 615.71.09, and the v0.3.6 NemoChonk preview runtime; its pinned vLLM 0.36.0rc1.dev217 base is part of the runtime provenance. Startup capacity uses the engine's KV pool estimate. The fixed budget is independent of GPU utilization. The host-backed FP8 profile uses up to 4 GiB of pinned host RAM per pipeline stage for KV.
- Staging benchmarks on 4 × T10 PP4 compared the `vllm-2080ti:0.3.8` parent-commit image with the v0.3.8 segmented runtime (prefix caching disabled; `bench_chat` streaming with `max_tokens=1`, whose TTFT falls back to total latency). On the NVFP4 210K profile: 4K (3,923 tokens) 2,835 → 2,859 tok/s, 32K (30,235 tokens) 4,900 → 4,901 tok/s, and 116,972 tokens 2,105 → 3,392 tok/s (+61.1%, one run each). On the FP8 56K profile: 4K 2,966 → 2,908 tok/s (median of five runs including the warm-up ramp; steady fifth run +0.3%), 8K (8,210 tokens) 4,117 → 4,067 tok/s (prefill -1.2%), 32K 5,130 → 5,137 tok/s (+0.1%), and 46,803 tokens 2,272 → 4,738 tok/s (+108.5%, one run each). Long-context filler probes on both profiles returned `PINEAPPLE`.
- Final-image revalidation on `vllm-2080ti:0.3.8-nemo-vllm0.36.0rc1.dev217` with `tools/profile_request.py` completions (prefix caching disabled, synthetic ` 1 2 3 4`): NVFP4 210K 116,972-token prefill 3,441 tok/s; FP8 56K 46,803-token prefill 5,018 tok/s; the 2 × 180K 608 MiB preset reported 383,076 KV tokens (2.13×) and 68.4 tok/s two-way 128/8096 aggregate decode; the experimental 2 × 500K host-KV preset reported 1,257,206 KV tokens (2.51×), completed graph capture, and passed text and image-card checks (including OCR `K7P`). All exact-token continuation requests matched with zero preemptions.
- Throughput is in tok/s with prefix caching disabled. Requests use 4,096/128 or 32,768/512 input/output tokens. Single-stream tests use high-acceptance `1 2 3 4` continuation, with a three-run median at 4K/128 and one run at 32K/512. Concurrent prefill divides total input tokens by the time until both requests receive their first token; concurrent decode measures aggregate throughput during the common decode window, trimmed by 10% at each end up to 250 ms. Concurrent results use three-run medians.
- Image quality checks cover a text question, solid-color cards at 480/512 pixels, and two-color shapes at both sizes. On SM75 the last vision FFN keeps the residual in FP32 through RMSNorm, then converts it to FP16.

[Upstream vLLM model support](https://github.com/vllm-project/vllm/pull/75326)
