# Muse-Glimmer 1.5 30B · 2 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) · [INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [INT4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

These profiles use TP2 on 2 × 16 GiB T10, DFlash2/7, FP16 draft KV, and decode CUDA Graphs. All v0.3.8 NVFP4 and FP8-KV profiles are multimodal (`MESSAGE_TYPE=text+image`) and use automatic KV sizing (`KV_CACHE_MIB` removed); the INT4 profiles retain text-and-image inputs and fixed KV budgets. The Muse vision MLP is tensor-parallel sharded across the two TP ranks, reducing model loading from 12.09 GiB to 10.68 GiB per GPU and raising automatic KV capacity above 3.2 GiB. The native model context is 1,048,576 tokens (`max_position_embeddings`), so a single request stays at 1 × 1M while multi-stream profiles use 2 × 750K, 4 × 375K and 8 × 170K; FP8 KV uses 1 × 900K. Images are capped at 512 tokens via `MM_PROCESSOR_KWARGS`.

INT4 language projections use Humming W4A8 with dynamic per-token INT8 activations. NVFP4 weights use Humming W4A16 and W4A4. INT4 profiles store group32 KV in the global layers; eligible prefill batches stage their KV pages in FP16 for FlashInfer, and the fixed 2,048/1,792 MiB budgets keep that path enabled. Long-context prefill and decode use Triton for those layers. Sliding-window layers use FP16 KV.

| Profile | Weights | Target KV | Input | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-1x1M-text-image.env](nvfp4/dflash2-nvfp4kv-1x1M-text-image.env) | NVFP4 | NVFP4 | text+image | 1 × 1,048,576 | 1,659,521 | 1,108.74 / 190.59 | 1,080.08 / 191.52 | — |
| [dflash2-nvfp4kv-2x750K-text-image.env](nvfp4/dflash2-nvfp4kv-2x750K-text-image.env) | NVFP4 | NVFP4 | text+image | 2 × 750,000 | 1,694,699 | 1,037.30 / 193.34 | 1,002.05 / 192.44 | 362.81 |
| [dflash2-nvfp4kv-4x375K-text-image.env](nvfp4/dflash2-nvfp4kv-4x375K-text-image.env) | NVFP4 | NVFP4 | text+image | 4 × 375,000 | 1,620,501 | 1,024.18 / 192.50 | 1,012.54 / 193.61 | 582.07 |
| [dflash2-nvfp4kv-8x170K-text-image.env](nvfp4/dflash2-nvfp4kv-8x170K-text-image.env) | NVFP4 | NVFP4 | text+image | 8 × 170,000 | 1,429,527 | 1,058.25 / 190.53 | 1,011.04 / 191.32 | 792.59 |
| [dflash2-fp8kv-1x900K-text-image.env](nvfp4/dflash2-fp8kv-1x900K-text-image.env) | NVFP4 | FP8 | text+image | 1 × 900,000 | 1,016,025 | 1,092.49 / 191.69 | 1,104.28 / 192.35 | — |
| [dflash2-int4kv-1x900K-text-image.env](int4/dflash2-int4kv-1x900K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 1 × 900,000 | 965,414 | 1,254.09 / 174.56 | 1,262.93 / 174.41 | — |
| [dflash2-int4kv-2x360K-text-image.env](int4/dflash2-int4kv-2x360K-text-image.env) | INT4 (W4A8) | INT4 group32 | text+image | 2 × 360,000 | 769,909 | 1,203.94 / 172.33 | 1,250.02 / 169.76 | 317.46 |

## Launch

The example launches the multimodal NVFP4 1 × 1M profile. For INT4, run `./build.sh` and select an INT4 profile with the matching checkpoint and assistant.

```bash
./build.sh
./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x1M-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 \
  --long-prefill-token-threshold 512 --prefill-schedule-interval 1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role inflates the multimodal encoder budget and causes startup OOM. See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

The v0.3.8 rows use the `vllm-2080ti:0.3.8-vllm0.34.0` image on Superserver Tesla T10s with Launcher fast mode, prefix caching disabled, synthetic continuation, and the standard launcher benchmark lanes: three sequential 4K/128 runs (median), one 32K/512 run, and one full-concurrency 128/8096 run at the profile concurrency. The 4K/128 and 32K/512 columns are single-stream; the last column is N-way concurrent decode. All rows use `--long-prefill-token-threshold 512 --prefill-schedule-interval 1`; single-stream profiles set `MAX_BATCHED_TOKENS=1024`, multi-stream profiles set 512. The NVFP4 and FP8-KV rows set `SKIP_MM_PROFILING=1` to avoid the multimodal profiling peak while keeping the vision tower active at inference. The 8 × 170K row uses `GPU_UTIL=0.93` for 8-stream CUDA-graph headroom; the other automatic-KV rows use `0.94`. INT4 rows keep their 2,048/1,792 MiB KV budgets and text-and-image inputs; see the historical [benchmark reference](../../../docs/muse-glimmer-benchmarks.md#2xt10--int4) for the earlier W4A8 comparison. Startup KV capacity comes from the engine allocation and admission check. The image-card OCR/color/shape smoke check passes on the multimodal NVFP4 and INT4 profiles.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
