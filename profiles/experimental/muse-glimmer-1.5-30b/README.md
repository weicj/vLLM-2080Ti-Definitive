# Muse Glimmer 1.5 30B NVFP4 on two Tesla T10 GPUs

English · [简体中文](README.zh-CN.md) · [Experimental profiles](../README.md)

This experimental build pairs the 30B NVFP4 model with its 1.5 NVFP4 DFlash2 assistant. It requires two 16 GiB T10 GPUs with bidirectional peer access, TP2, PP1, a single text request, and the BLNHC FP16 KV layout. Both GPUs must be free before starting. The image uses the same pinned nightly and the shared SM75 patches as v0.3.6. Its separate build target keeps the Muse kernels out of the general image.

## Build and launch

From the repository root, set the two paths to downloaded checkpoint directories. Use the matching [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant). The runtime loads the original packed tensors, including the input embedding and output head. No FP16 checkpoint conversion is needed.

```bash
./build.sh --muse
MODEL=/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4
DRAFT=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
PROFILE=experimental/muse-glimmer-1.5-30b/2xT10/nvfp4/dflash2-fp16kv-1x16K-text-only.env
./launcher.sh --profile "$PROFILE" --model-dir "$MODEL" --speculative-model "$DRAFT" \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --mode fast \
  --set SERVED_NAME=muse-glimmer --set DISABLE_LOG_STATS=0 --print-config
```

Remove `--print-config` to serve. The default port is 8000. Use the same `VLLM_DOCKER_IMAGE` for build and launch if overriding the dedicated image tag. The first FlashInfer compilation can take several minutes.

For the long profile, change the filename to `dflash2-fp16kv-1x262K-text-only.env`. The following options are independent and default to off.

- `SM75_MUSE_LONG_QK=fp16` selects the Turing MQA path for eligible causal prefill at 16,384 KV tokens or more. Dot products accumulate in FP16. Softmax and the value product accumulate in FP32. The `fp32` setting retains FP32 dot products. Changing accumulation or chunk boundaries may change generated text even with greedy decoding. Keep `off` for the standard FlashInfer path.
- `SM75_MUSE_SWA_TAIL=1` retains eight additional 64-token cache blocks at sparse sliding-window replay boundaries for short edits to the end of the prompt. The attention window stays at 2,048 tokens.

## Validation

The 2026-12-19 host check used the pinned vLLM 0.36.0rc1.dev217+g124544149 wheel, the shared runtime patch series, the Muse patch and five freshly built CUDA libraries. The launcher-generated arguments ran in a separate Python 3.13 environment with Torch 2.14.0+cu132, FlashInfer 0.7.7, CUDA 13.0 nvcc and driver 595.91.07. The Docker build itself is unverified. The tested target was [melkorvp's NVFP4 checkpoint](https://huggingface.co/melkorvp/Muse-Glimmer-1.5-30B-Uncensored-NVFP4) at `c72f88fd96f82f6735390f3e859ca3ade585d831` with the assistant at `29586efd3008f8df8f0c6fd573ec283e3cd85e43`. Both profiles used seven draft tokens and full decode CUDA Graphs.

| Context and profile | KV MiB per GPU | Chunk | GPU KV tokens at startup | 4K/128 | 32K/512 | Java review 10,209/256 |
|---|---:|---:|---:|---:|---:|---:|
| [16,384](2xT10/nvfp4/dflash2-fp16kv-1x16K-text-only.env) | 1,280 | 5,120 | 49,672 | 1830.11 / 67.06 | exceeds context | 1691.28 / 66.12 |
| [262,144](2xT10/nvfp4/dflash2-fp16kv-1x262K-text-only.env) | 2,240 | 5,184 | 295,844 | 1827.11 / 67.05 | 1664.15 / 140.67 | 1639.04 / 66.12 |

Each pair reports prefill / decode in tokens per second. The short profile used default options. The long profile used FP16 QK and extra tail retention. KV capacity is the engine's initial estimate. The fixed-token workload repeats ` the` with temperature 0 and fresh cache salts. 4K/128 is the median of three requests. 32K/512 and the Java review each ran once. The repeated input can raise speculative acceptance substantially. Use the Java results to gauge less repetitive work. Engine prefill divides input tokens by prefill seconds. Decode divides verified output tokens after the first by decode seconds. All measured requests in this table had zero prefix hits.

```bash
python3 tests/standalone_tests/muse/benchmark.py --model muse-glimmer --context 16384
```

Use `--context 262144` for the long profile. Run on an idle endpoint with statistics enabled. The standalone launcher check runs on the host. The cache, CUDA kernel and peer exchange checks in the same directory run inside the Muse runtime with free GPUs.

## Incremental test

On the long profile, choose a UTF-8 source file of at least 262,144 tokens. Use the server's tokenizer. This sends the file to the specified endpoint. Use code you are permitted to process there. The script prints JSON metrics and retains no generated text.

```bash
python3 tests/standalone_tests/muse/long_context.py --model muse-glimmer \
  --tokenizer "$MODEL/tokenizer.json" --source /path/to/renderer.java
```

Each round adds 10,240 input tokens up to 256,000. The final increment is 4,096. Requests at 10,240, 133,120 and 260,096 tokens ask for 2,048 generated tokens. Other rounds request 16 to advance the cache. The script checks the server's cache counters and reports client decode speed in approximately 512-token segments. Use `--rounds` to shorten the run or `--pause` for a delay in seconds between requests.

In the 26-request Java trace on GPU 2 and 3, 3,326,400 input tokens were reused and 261,696 were computed. Each extension recomputed 64 old tokens. There were no preemptions or out-of-memory failures. Cooling pauses between requests are excluded from the engine timings. These are single-run results with the two long-profile options enabled.

| Input | Computed | Prefill tok/s | Decode tok/s over 2,048 tokens |
|---:|---:|---:|---:|
| 10,240 | 10,240 | 1626.55 | 55.95 |
| 133,120 | 10,304 | 1100.70 | 48.91 |
| 256,000 | 10,304 | 833.14 | short probe only |
| 260,096 | 4,160 | 806.95 | 49.88 |

The final request filled the 262,144-token window. It measured throughput and cache reuse, not answer quality or long-range recall.
