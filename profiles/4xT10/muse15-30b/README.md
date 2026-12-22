# Muse-Glimmer 1.5 30B · 4 × T10

English · [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [NVFP4 DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

All profiles use TP4 on 4 × 16 GiB T10, with text and image inputs, DFlash2/7, FP16 draft KV, and decode CUDA Graphs.

| Profile | Weights | Target KV | Concurrency × context per request | Startup KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [dflash2-nvfp4kv-2x1048K-text-image.env](nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env) | NVFP4 | NVFP4 | 2 × 1,048,576 | 2,327,459 | 1,393.65 / 349.44 | 1,312.84 / 338.14 |
| [dflash2-nvfp4kv-4x500K-text-image.env](nvfp4/dflash2-nvfp4kv-4x500K-text-image.env) | NVFP4 | NVFP4 | 4 × 500,000 | 2,217,312 | 1,465.32 / 569.61 | 1,388.05 / 550.18 |

## Launch

```bash
./build.sh
./launcher.sh --profile 4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1,2,3 --tp-size 4 --mode fast \
  --set DISABLE_PREFIX_CACHING=1
```

Disk KV caching (`KV_DISK_CACHE_DIR`) is rejected for Muse-Glimmer text and
image routes on vLLM 0.34.0 because the OffloadingConnector `kv_both` role
inflates the multimodal encoder budget and causes startup OOM.
See [issue #324](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/324).

Measured on v0.3.7-post1 with synthetic text continuation at the listed concurrency and prefix caching disabled. Input/output lengths are per request, and throughput is aggregate tok/s. Startup KV capacity comes from the engine allocation and admission check.

[Benchmark method and historical results](../../../docs/muse-glimmer-benchmarks.md)
