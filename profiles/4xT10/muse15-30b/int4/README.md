# <img src="../../../../docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B INT4 · 4 × T10

Language: English | [简体中文](README.zh-CN.md)

[Back to 4 × T10 profiles](../../README.md)

The official INT4 checkpoint runs in TP4 on 4 × 16 GiB T10. SM75 Humming preserves the packed language weights and group parameters with FP16 activations. The target follows Meta’s KV recipe with asymmetric INT4 in groups of 32 for 13 global attention layers and FP16 for 39 layers with 2,048-token sliding windows. The official DFlash2 assistant uses FP16 KV and proposes up to 7 tokens per step. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

The INT4 KV presets use 92% GPU memory utilization, with 4,096-token prefill chunks for two streams and 3,072-token chunks for four streams. The FP8 KV preset reserves 4,096 MiB per GPU with a 4,096-token batch budget and a 2,048-token long-prefill threshold. Each image is limited to 1,024 image tokens. Context limits include input and generation. Capacity comes from the startup KV pool and concurrency admission check.

| Profile | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [FP8 KV · 2 × 259,000](dflash7-fp8kv-2x259K-text-image.env) | 1,076,355 | 1 | 1,497 / 279.6 | 1,428 / 301.0 |
| [FP8 KV · 2 × 259,000](dflash7-fp8kv-2x259K-text-image.env) | 1,076,355 | 2 | 1,440 / 492.9 | 1,421 / 540.7 |
| [INT4 KV · 2 × 1,048,576](dflash7-int4kv-2x1048K-text-image.env) | 2,405,047 | 1 | 1,249 / 228.2 | 641 / 90.7 |
| [INT4 KV · 2 × 1,048,576](dflash7-int4kv-2x1048K-text-image.env) | 2,405,047 | 2 | 1,187 / 467.3 | 604 / 171.8 |
| [INT4 KV · 4 × 524,288](dflash7-int4kv-4x524K-text-image.env) | 2,346,246 | 1 | 1,234 / 219.2 | 641 / 91.1 |
| [INT4 KV · 4 × 524,288](dflash7-int4kv-4x524K-text-image.env) | 2,346,246 | 4 | 1,245 / 656.2 | 630 / 226.1 |

The FP8 KV rows use the v0.3.7 default image. All three presets passed startup, arithmetic, Python and two simultaneous image checks in this image. The INT4 KV pools reported 2,475,336 tokens for two streams and 2,374,091 for four. The INT4 KV table rows retain the earlier capacity and throughput measurements taken together in Launcher fast mode with CUDA Graphs for target and draft decoding. In that run the two- and four-stream presets identified two and four distinct images concurrently.

All shipped Muse INT4 profiles use DFlash2/7. The INT4 table rows retain earlier draft-length measurements as archival reference values.

Throughput is in tok/s with prefix caching disabled. Tests use distinct text prefixes and high-acceptance synthetic continuation. Single-stream 4K/128 uses the median of three runs and 32K/512 uses one measured run. Each concurrent result uses a three-run median. Aggregate prefill reports throughput until all requests receive their first token. Aggregate decode uses the common decode window, trimmed by 10% on either side up to 250 ms per side.
