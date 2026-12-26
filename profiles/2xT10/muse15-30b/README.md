# Muse-Glimmer 1.5 30B · 2 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

These profiles use TP2 on 2 × 16 GiB T10, DFlash2/7, FP16 draft KV, and decode CUDA Graphs. The v0.3.8 NVFP4 and FP8-KV profiles use automatic KV sizing (`KV_CACHE_MIB` removed) and text-only inputs; the INT4 profiles retain text-and-image inputs and fixed KV budgets. On 2 × T10, text-and-image automatic profiling loads 12.09 GiB per GPU and leaves only 0.73 GiB of KV cache, which cannot admit the large-context routes; the text-only profiles skip the inactive vision tower, load 8.75 GiB per GPU, and expose 4.66–4.87 GiB of KV cache. Use the [4 × T10 profiles](../../4xT10/muse15-30b/README.md) for text-and-image Muse serving.

INT4 language projections use Humming W4A8 with dynamic per-token INT8 activations. NVFP4 weights use Humming W4A16 and W4A4. INT4 profiles store group32 KV in the global layers; eligible prefill batches stage their KV pages in FP16 for FlashInfer, and the fixed 2,048/1,792 MiB budgets keep that path enabled. Long-context prefill and decode use Triton for those layers. Sliding-window layers use FP16 KV.

| Profile | Weights | Target KV | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way 128/8096 prefill / shared decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x1M-text-only.env](nvfp4/dflash2-fp8kv-1x1M-text-only.env) | NVFP4 | FP8 | text-only | 1 × 1,048,576 | 1,501,186 | 1,141.27 / 189.69 | 1,128.43 / 196.60 | — |
| [dflash2-nvfp4kv-2x1M-text-only.env](nvfp4/dflash2-nvfp4kv-2x1M-text-only.env) | NVFP4 | NVFP4 | text-only | 2 × 1,048,576 | 2,411,480 | 1,130.17 / 189.91 | 1,110.86 / 194.65 | 414.92 / 369.97 |
| [dflash2-nvfp4kv-4x512K-text-only.env](nvfp4/dflash2-nvfp4kv-4x512K-text-only.env) | NVFP4 | NVFP4 | text-only | 4 × 512,000 | 2,281,597 | 1,134.12 / 189.54 | 1,098.23 / 194.92 | 729.58 / 586.91 |
| [dflash2-nvfp4kv-8x256K-text-only.env](nvfp4/dflash2-nvfp4kv-8x256K-text-only.env) | NVFP4 | NVFP4 | text-only | 8 × 256,000 | 2,162,067 | 1,063.12 / 194.82 | 1,082.62 / 195.97 | 834.83 / 800.38 |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 1 × 900,000 | 965,414 | 1,256.97 / 174.38 | 1,250.90 / 176.19 | — |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 2 × 360,000 | 769,909 | 1,183.24 / 171.66 | 1,261.23 / 177.12 | 537.62 / 336.10 |

## Launch

The example launches an NVFP4 text-only profile. For INT4, run `./build.sh` and select an INT4 profile with the matching checkpoint and assistant.

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1M-text-only.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role inflates the multimodal encoder budget and causes startup OOM. See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

The v0.3.8 rows use the `vllm-2080ti:0.3.8-vllm0.34.0` image on Superserver Tesla T10s with Launcher fast mode, prefix caching disabled, synthetic continuation, and the standard launcher benchmark lanes: three sequential 4K/128 runs (median), one 32K/512 run, and one full-concurrency 128/8096 run at the profile concurrency. The 4K/128 and 32K/512 columns are single-stream; the last column is aggregate prefill / shared decode. All rows use a 512-token prefill cap every scheduler step. The 8 × 256K profile uses `GPU_UTIL=0.92` for CUDA-graph headroom; the other rows use `0.94`. INT4 rows keep their 2,048/1,792 MiB KV budgets and remain text-and-image; see the historical [benchmark reference](../../../docs/muse-glimmer-benchmarks.md#2xt10--int4) for the earlier W4A8 comparison. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
