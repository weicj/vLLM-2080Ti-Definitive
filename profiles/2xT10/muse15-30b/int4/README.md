# <img src="../../../../docs/assets/meta-mark.png" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B INT4 · 2 × T10

Language: English | [简体中文](README.zh-CN.md)

[Back to 2 × T10 profiles](../../README.md)

The official INT4 checkpoint runs in TP2 on 2 × 16 GiB T10. SM75 Humming preserves the packed language weights and group parameters with FP16 activations. The target follows Meta’s KV recipe with asymmetric INT4 in groups of 32 for 13 global attention layers and FP16 for 39 layers with 2,048-token sliding windows. The official DFlash2 assistant uses FP16 KV and proposes up to 7 tokens per step. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

The single-stream and dual-stream INT4 KV routes reserve 2,304 MiB and 2,176 MiB of KV per GPU, respectively. Each image is limited to 512 image tokens. Context limits include input and generation. Capacity comes from the startup GPU KV pool and concurrency admission check. The table reports standard throughput runs, and separate sample requests check output quality.

The FP8 KV row uses the v0.3.7 default image, 2,176 MiB of KV per GPU and a 1,024-token prefill budget. Arithmetic, Python, shape recognition and image code checks passed.

| Profile | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [FP8 KV · 1 × 262,144](dflash7-fp8kv-1x262K-text-image.env) | 608,337 | 1 | 1,184 / 267.3 | 1,093 / 301.3 |
| [INT4 KV · 1 × 1,048,576](dflash7-int4kv-1x1048K-text-image.env) | 1,096,235 | 1 | 922 / 225.0 | 377 / 89.8 |
| [INT4 KV · 2 × 477,000](dflash7-int4kv-2x477K-text-image.env) | 969,958 | 1 | 915 / 229.2 | 375 / 90.4 |
| [INT4 KV · 2 × 477,000](dflash7-int4kv-2x477K-text-image.env) | 969,958 | 2 | 909 / 393.3 | 373 / 122.0 |

Both INT4 KV presets passed startup, image and text checks in v0.3.7. Their throughput figures above come from the earlier Muse validation runtime with launcher fast mode and CUDA Graphs for target and draft decoding. Arithmetic, Python, and image checks passed. The dual-stream profile identified two different images concurrently. The long single-stream profile retrieved a marker from 65,158 input tokens.

The shipped profiles use DFlash2/7. The throughput rows above are historical measurements from an earlier draft-length setting and are retained for reference. The real-task DFlash2/7 comparison is recorded in the NVFP4 profile guide.

Throughput is in tok/s with prefix caching disabled. Tests use distinct text prefixes and high-acceptance synthetic continuation. Single-stream 4K/128 uses the median of three runs and 32K/512 uses one measured run. Each concurrent result uses a three-run median. Aggregate prefill reports throughput until all requests receive their first token. Aggregate decode uses the common decode window, trimmed by 10% on either side up to 250 ms per side.
