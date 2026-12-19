# <img src="../../../docs/assets/meta-mark.svg" width="20" height="20" alt="" /> Muse-Glimmer 1.5 30B INT4 · 4 × T10

Language: English | [简体中文](README.zh-CN.md)

[Back to 4 × T10 profiles](../README.md)

The official INT4 checkpoint runs in TP4 on 4 × 16 GiB T10. SM75 Humming preserves the packed language weights and group parameters with FP16 activations. The target follows Meta’s KV recipe with asymmetric INT4 in groups of 32 for 13 global attention layers and FP16 for 39 layers with 2,048-token sliding windows. The official DFlash2 assistant uses FP16 KV and proposes up to 15 tokens per step. [Model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)

Both profiles use 92% GPU memory utilization, with 4,096-token prefill chunks for two streams and 3,072-token chunks for four streams. Each image is limited to 1,024 image tokens. Context limits include input and generation. Capacity comes from the startup GPU KV pool and concurrency admission check. The table reports standard throughput runs, and separate sample requests check output quality.

| Profile | Startup KV tokens | Benchmark concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | ---: | ---: | ---: | ---: |
| [2 × 1,048,576](dflash15-int4kv-2x1048K-text-image.env) | 2,405,047 | 1 | 1,249 / 228.2 | 641 / 90.7 |
| [2 × 1,048,576](dflash15-int4kv-2x1048K-text-image.env) | 2,405,047 | 2 | 1,187 / 467.3 | 604 / 171.8 |
| [4 × 524,288](dflash15-int4kv-4x524K-text-image.env) | 2,346,246 | 1 | 1,234 / 219.2 | 641 / 91.1 |
| [4 × 524,288](dflash15-int4kv-4x524K-text-image.env) | 2,346,246 | 4 | 1,245 / 656.2 | 630 / 226.1 |

The INT4-KV measurements below come from the earlier Muse validation runtime with launcher fast mode and CUDA Graphs for target and draft decoding. Arithmetic, Python, and image checks passed. The dual- and four-stream profiles identified two and four different images concurrently.

Throughput is in tok/s with prefix caching disabled. Tests use distinct text prefixes and high-acceptance synthetic continuation. Single-stream 4K/128 uses the median of three runs and 32K/512 uses one measured run. Each concurrent result uses a three-run median. Aggregate prefill reports throughput until all requests receive their first token. Aggregate decode uses the common decode window, trimmed by 10% on either side up to 250 ms per side.
