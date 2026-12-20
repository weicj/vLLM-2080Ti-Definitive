# <img src="../../../docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B NVFP4 · 2 × T10

Language · English | [简体中文](README.zh-CN.md)

[Back to 2 × T10 profiles](../README.md)

The official NVFP4 checkpoint runs with TP2 on two 16 GiB Tesla T10s using the v0.3.7 build based on vLLM 0.34.0. All three presets enable text and image inputs, DFlash2 with up to seven proposals, and decode CUDA Graphs. The draft uses FP16 KV. NVFP4 target KV uses packed E2M1 values and one E4M3 scale per 16 values in the SM75 Triton attention backend. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

The KV budget is 1,408 MiB per GPU. The context limit includes input and generated tokens. Startup capacity measures the allocated KV pool. Throughput tests exercise the input lengths shown in the table.

| Profile | Prefill token budget | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 KV · 1 × 600,000](dflash7-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [NVFP4 KV · 2 × 260,000](dflash7-nvfp4kv-2x260K-text-image.env) | 4,096 | 547,307 | 2 | 710 / 304.3 | 434 / 197.6 |
| [FP8 KV · 1 × 320,000](dflash7-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

Throughput is in tok/s with prefix caching disabled and distinct synthetic continuation prompts. Single-stream 4K/128 is the median of three measurements and 32K/512 uses one measured run. Concurrent results use a three-run median. Concurrent prefill measures total input tokens through the last first-token response. Concurrent decode measures output in the shared decode window, trimmed by 10% on either side up to 250 ms per side. All measured requests produced the expected token sequence and accepted every draft token on this workload.

### Earlier controlled comparison

The single-stream comparison used the same v0.3.7 image, FP8 KV, a 131,072-token context, a 2,048-token prefill budget, and DFlash2/7 with each checkpoint's official assistant.

| Weights | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| NVFP4 | 1,040 / 160.3 | 983 / 163.6 |
| Fractional INT4 | 1,211 / 167.0 | 1,133 / 168.7 |

Both FP8 KV configurations and both NVFP4 KV presets passed arithmetic, Python, and image checks with the Muse Glimmer reasoning parser. The dual-stream preset identified two different images concurrently. The 320K and 600K presets each retrieved a marked value from a 62,838-token prompt. The 600K preset also passed a streaming answer check. The packed embedding loader is based on finty1k0's contribution to vLLM 2080 Ti Definitive Edition. [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)

### Launch example

Run `./build.sh` at the repository root. Set the local paths and GPU indices below, then remove `--print-config` to start the service.

```bash
./launcher.sh --profile 2xT10/muse-glimmer-1.5-30b-nvfp4/dflash7-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast --print-config
```
