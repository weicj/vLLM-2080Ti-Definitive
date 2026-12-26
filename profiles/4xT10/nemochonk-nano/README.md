# NemoChonk Nano 95B · 4×T10

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile Guide](../README.md)

From the v0.3.7 repository root, run `./build.sh --with-nemochonk` and select a PP4 profile in Launcher. The table retains measurements from the v0.3.6 preview.

All profiles use the official MXFP8/MXFP4 checkpoint on 4 × 16 GiB Tesla T10 in PP4. Humming runs quantized linear and MoE layers. CUDA Graphs capture PIECEWISE prefill at 1,024 tokens and FULL decode. MTP/3 enables three speculative tokens and uses FP16 draft attention KV. [Official checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

| Profile | Context | KV budget per GPU | Startup KV tokens | Concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 · text · AR](nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | 1 × 368,000 | 576 MiB | 373,935 | 1 | 3,281 / 34.6 | 4,971 / 33.5 |
| [NVFP4 · text · AR](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 1 | 3,343 / 35.1 | 4,997 / 33.9 |
| [NVFP4 · text · AR](nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | 2 × 180,000 | 576 MiB | 363,461 | 2 | 3,808 / 69.9 | 3,454 / 67.5 |
| [NVFP4 · text · MTP/3](mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | 1 × 210,000 | 576 MiB | 218,115 | 1 | 3,315 / 76.0 | 5,034 / 50.0 |
| [NVFP4 · text and image · MTP/3](mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | 1 × 72,000 | 256 MiB | 78,620 | 1 | 2,514 / 72.7 | 5,400 / 44.0 |
| [FP8 · text and image · MTP/3](mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | 1 × 56,000 | 256 MiB | 60,307 | 1 | 3,199 / 73.9 | 5,393 / 41.2 |
| [FP8 · text and image · MTP/3 · host KV (experimental)](mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 1 | 2,076 / 47.0 | 4,664 / 34.1 |
| [FP8 · text and image · MTP/3 · host KV (experimental)](mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 2,991 / 83.8 | 4,609 / 62.6 |

## Fast prefill settings

The 4×T10 profiles set a per-GPU FlashInfer full-context KV staging budget of 32 MiB for FP8 and 64 MiB for NVFP4. This temporary FP16 buffer uses 1 KiB per context token for NemoChonk. The GPU-resident SM75 indexer has a separate fast prefill limit of 32,768 context tokens. Longer contexts use the existing fallback for each path.

Higher values can improve long-prompt prefill on GPUs with more headroom. The staging budget covers the FP16 K/V tensor, and CUDA Graph capture and other workspaces also need spare VRAM. Both settings are independent of the model context limit, persistent KV allocation, and concurrent prefill scheduling.

To experiment in Launcher, add `--set NEMO_FLASHINFER_STAGING_MIB=128 --set NEMO_INDEXER_PREFILL_MAX_TOKENS=131072` to your launch arguments. These overrides take precedence over the profile. Use `--print-config` to see the effective values. Without a profile value or override, the runtime defaults are 32 MiB for FP16/FP8, 64 MiB for NVFP4, and 32,768 tokens for the indexer. Native builds with these patches can set `VLLM_NEMO_FLASHINFER_STAGING_MIB` and `VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS` before starting vLLM.

## Test notes

- Launcher defaults to the Mistral reasoning parser. The chat API returns the answer in `content` and the parsed thinking in `reasoning`. Send `include_reasoning: false` to return only the answer.
- **Host memory recommendation** · Use at least 64 GiB of system RAM. Prefer 128 GiB when running other services on the same host. The KV budget is 4 GiB of pinned RAM per PP stage, up to 16 GiB in total. The benchmark allocated about 10.9 GiB of pinned KV on a host with about 189 GiB of usable RAM. The RAM recommendation includes headroom for model loading, CPU offload, and runtime overhead.
- The host-KV results are experimental. The tested container ran additional indexer and FlashQLA/GDP overlays on the preview image, completed graph capture, produced the expected benchmark tokens and passed all six text/image quality checks. The startup concurrency estimate was 2.51×. Validation on the integrated runtime remains pending.
- The tests used 4 × 16 GiB Tesla T10, NVIDIA driver 615.71.09, and this repository's v0.3.6 NemoChonk preview runtime. Its pinned vLLM 0.36.0rc1.dev217 base is part of the runtime provenance. Startup capacity uses the engine's KV pool estimate. The fixed budget is independent of GPU utilization. The host-backed FP8 profile uses up to 4 GiB of pinned host RAM per pipeline stage for KV.
- Throughput is in tok/s with prefix caching disabled. Each request uses 4,096/128 or 32,768/512 input/output tokens. The launcher single-stream benchmark uses high-acceptance `1 2 3 4` continuation, with a three-run median at 4K/128 and one run at 32K/512. Concurrent prefill divides total input tokens by the time until both requests receive their first token. Concurrent decode measures aggregate throughput during the common decode window, trimmed by 10% at each end up to 250 ms. Concurrent results use three-run medians.
- Image quality checks cover a text question, solid-color cards at 480/512 pixels, and two-color shapes at both sizes. On SM75 the last vision FFN keeps the residual in FP32 through RMSNorm, then converts it to FP16.
- NVFP4 and FP8 refer to target sparse MQA KV. DSA indexers use FP16. Prefill uses FlashQLA GDP and FlashInfer FA2 for sparse MQA on supported shapes.

[Upstream vLLM model support](https://github.com/vllm-project/vllm/pull/75326)
