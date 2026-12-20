# <img src="../../../../docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B NVFP4 · 2 × T10

Language · English | [简体中文](README.zh-CN.md)

[Back to 2 × T10 profiles](../../README.md)

The official NVFP4 checkpoint runs with TP2 on two 16 GiB Tesla T10s using the v0.3.7 build based on vLLM 0.34.0. All three presets enable text and image inputs, DFlash2 with up to seven proposals, and decode CUDA Graphs. The draft uses FP16 KV. Muse NVFP4 linear layers use Humming in post1. NVFP4 target KV uses packed E2M1 values and one E4M3 scale per 16 values in the SM75 FlashInfer FA2 attention backend. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

The KV budget is 1,408 MiB per GPU. The context limit includes input and generated tokens. Startup capacity measures the allocated KV pool. Throughput tests exercise the input lengths shown in the table.

| Profile | Prefill token budget | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NVFP4 KV · 1 × 600,000](dflash7-nvfp4kv-1x600K-text-image.env) | 2,048 | 665,786 | 1 | 754 / 160.6 | 447 / 127.2 |
| [NVFP4 KV · 2 × 260,000](dflash7-nvfp4kv-2x260K-text-image.env) | 2,048 | 605,215 | 2 | 1,197 / 366.0 | 1,077 / 347.8 |
| [FP8 KV · 1 × 320,000](dflash7-fp8kv-1x320K-text-image.env) | 2,048 | 383,988 | 1 | 1,031 / 160.6 | 972 / 161.7 |

Throughput is in tok/s with prefix caching disabled and distinct synthetic continuation prompts. Single-stream 4K/128 is the median of three measurements and 32K/512 uses one measured run. Concurrent results use a three-run median. Concurrent prefill measures total input tokens through the last first-token response. Concurrent decode measures output in the shared decode window, trimmed by 10% on either side up to 250 ms per side. All measured requests produced the expected token sequence and accepted every draft token on this workload.

### Earlier controlled comparison

The single-stream comparison used the same v0.3.7 image, FP8 KV, a 131,072-token context, a 2,048-token prefill budget, and DFlash2/7 with each checkpoint's official assistant.

| Weights | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: |
| NVFP4 | 1,040 / 160.3 | 983 / 163.6 |
| Fractional INT4 | 1,211 / 167.0 | 1,133 / 168.7 |

Both FP8 KV configurations and both NVFP4 KV presets passed arithmetic, Python, and image checks with the Muse Glimmer reasoning parser. The dual-stream preset identified two different images concurrently. The 320K and 600K presets each retrieved a marked value from a 62,838-token prompt. The 600K preset also passed a streaming answer check. The packed embedding loader is based on finty1k0's contribution to vLLM 2080 Ti Definitive Edition. [PR #318](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/318)

### v0.3.7-post1 TP2 comparison

The original Muse validation image (`0.3.7-muse-nvfp4-final`) and the post1
optional image ran on the same two 16 GiB T10s with the profiles above.
Both used the official NVFP4 checkpoint, its DFlash2/7 assistant with
FP16 draft KV, Launcher fast mode, decode CUDA Graphs, and prefix caching
disabled. The three shipped profile files provide the target KV type, batch
limit and context settings for both images. Post1 selects Humming for the
Muse NVFP4 W4A16 and W4A4 linear layers through `kernel-config`. Muse NVFP4 KV
uses FlashInfer FA2 on SM75. The dual-stream route uses a 2,048-token prefill
batch and a 64 MiB FlashInfer workspace to fit the two-T10 memory budget.

| Profile | Startup KV tokens old → post1 | 4K/128 old → post1 | 32K/512 old → post1 |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 383,988 | 1,031.07 / 163.16 → 1,217.89 / 188.84 | 981.31 / 166.60 → 1,139.12 / 190.25 |
| NVFP4 KV · 1 × 600,000 | 665,786 | 745.34 / 161.50 → 1,220.39 / 188.70 | 445.38 / 128.32 → 1,127.49 / 191.98 |
| NVFP4 KV · 2 × 260,000 | 547,307 → 605,215 | 737.63 / 287.62 → 1,196.84 / 366.02 | 436.80 / 198.79 → 1,076.86 / 347.76 |

Each cell reports prefill / decode in tok/s. Prefill divides total input
tokens by the time from the first request submission until every request
receives its first token. Single-stream decode counts tokens after the
first emitted batch. Dual-stream decode counts both streams between the
later first batch and the earlier last batch, trimming 10% of that interval
up to 250 ms from each end. The 4K/128 results are three-run medians after
warm-up. At 32K/512, the old image used one run for single-stream profiles
and three for dual-stream. Post1 used three runs for FP8 KV and one for each
NVFP4 KV profile. All measured synthetic requests generated the expected
`1 2 3 4` continuation. Startup KV tokens are the allocated capacity.

Post1 correctly identified the color in an image on both single-stream
profiles and red and green in two concurrent requests on the dual-stream
profile. Those requests used `reasoning_effort=low` and a 256-token cap.

The post1 Humming and FlashInfer runs also measured one Python source-review request at a
time on each profile. Each request used 10,240 input tokens and a 128-token
completion cap. Throughput is the median of three runs, and the draft counts
are summed across those runs.

| Target KV profile | Prefill tok/s | Decode tok/s | Accepted / drafted |
| --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | 1,169.44 | 56.53 | 164 / 1,547 |
| NVFP4 KV · 1 × 600,000 | 1,172.78 | 60.57 | 189 / 1,358 |
| NVFP4 KV · 2 × 260,000 | 1,165.40 | 26.63 | 77 / 2,128 |

### Real tasks on post1 before Humming

This comparison used a Python LRU implementation with tests and
Chinese autumn-city prose. The model chat template produced 201 and 187
prompt tokens respectively. Both tasks used greedy sampling, the template's
default `reasoning_effort=xhigh`, and a 512-token cap. Decode includes
reasoning tokens. Some requests reached the cap while still generating
reasoning. Each row gives three-run medians after warm-up and counts
accepted drafts across those three runs.

| Target KV profile | Task | Prefill tok/s old → post1 | Decode tok/s old → post1 | Accepted / drafted old → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 811.99 → 963.66 | 75.02 → 86.25 | 1,083 / 3,150 → 1,083 / 3,150 |
| FP8 KV · 1 × 320,000 | Chinese prose | 834.75 → 983.39 | 39.74 → 60.75 | 684 / 5,964 → 903 / 4,536 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 817.64 → 949.91 | 74.16 → 95.47 | 1,047 / 3,549 → 1,089 / 3,213 |
| NVFP4 KV · 1 × 600,000 | Chinese prose | 833.64 → 973.41 | 49.40 → 56.65 | 774 / 5,313 → 762 / 5,397 |

The Chat Completions retest used the same prompts, explicit
`reasoning_effort=low`, and a 1,024-token cap. Each KV type used one fixed
pair of 16 GiB T10s across the two images. The Python requests reached the
cap while generating code. The prose requests stopped normally. Each row
gives three-run medians after warm-up, with reasoning tokens included in
decode and draft counts summed across all three runs.

| Target KV profile | Task | Prefill tok/s old → post1 | Decode tok/s old → post1 | Accepted / drafted old → post1 |
| --- | --- | ---: | ---: | ---: |
| FP8 KV · 1 × 320,000 | Python LRU | 805.25 → 962.81 | 117.79 → 135.09 | 2,517 / 3,990 → 2,499 / 4,032 |
| FP8 KV · 1 × 320,000 | Chinese prose | 805.49 → 960.65 | 32.05 → 35.14 | 903 / 13,692 → 837 / 14,910 |
| NVFP4 KV · 1 × 600,000 | Python LRU | 796.16 → 951.07 | 117.91 → 137.15 | 2,445 / 4,368 → 2,451 / 4,368 |
| NVFP4 KV · 1 × 600,000 | Chinese prose | 741.48 → 914.65 | 34.42 → 39.88 | 825 / 13,356 → 912 / 14,490 |

### Launch example

Run `./build.sh --with-muse` at the repository root to build the optional post1 decode kernels. The launch example disables prefix caching and enables stats logging to match the benchmark. Set the profile, local paths and GPU indices, then remove `--print-config` to start the service.

```bash
SM75_MUSE_TP2=1 ./launcher.sh --profile 2xT10/muse15-30b/nvfp4/dflash7-fp8kv-1x320K-text-image.env \
  --model-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --speculative-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --gpu-devices 0,1 --tp-size 2 --mode fast \
  --set DISABLE_PREFIX_CACHING=1 --set DISABLE_LOG_STATS=0 --print-config
```
