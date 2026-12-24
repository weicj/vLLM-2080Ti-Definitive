# Qwen4 35B-A3B DSpine2

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

Experimental SM75 route for [Tencent Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) with [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8). Draft math follows Tencent's Apache-2.0 reference at `63d70e56a381c0e11c648a1a57746f9bbdb273a7`.

## 4 x T10 16 GiB

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput | 100K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [FP8](4xT10/fp8/dspine2-fp8kv-1x131K-text-only.env) | 1 × 131,072 | text-only | 213,103 | 6377.37 / 277.13 | 3280.86 / 275.20 | 2987.26 / 280.94 |

The profile requires 4 × T10 16 GiB with TP4, DCP1 and PCIe P2P under one switch, `MODE=fast`, single-sequence text-only serving, FP8 target KV, FP16 draft KV, seven greedy proposals, disabled prefix caching and FULL decode CUDA Graph. The target model is `Qwen4-35B-A3B-FP8`; select `Qwen4-35B-A3B-DSpine2-b8` (revision `e7ec19cd8be5e94168ba24c5403c9edcafe2aff4`) as the draft model, or supply it with `SPECULATIVE_MODEL`/`--speculative-model`. The route accepts context up to 131,072 tokens and rejects unsupported configurations before launch.

## Benchmark comparison

Same v0.3.7-post3 runtime, 4 × T10 16 GiB, GPUs in one PCIe P2P switch, 4,096-token chunks, FP8 target KV, FULL decode CUDA Graph, text-only single sequence, prefix caching disabled and seven greedy proposals. Synthetic continuation uses the full prompt length: 4K/128 is the median of three runs, 32K/512 and 100K/512 are one run. Warm-up runs are excluded. Synthetic outputs match the autoregressive and DFlash2 controls byte for byte.

| Workload | DSpine2 decode tok/s | DSpine2 acceptance | DFlash2 decode tok/s | DFlash2 acceptance | Autoregressive decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic 4K/128 | 277.13 | 8.00 | 378.99 | 8.00 | 76.41 |
| Synthetic 32K/512 | 275.20 | 8.00 | 382.84 | 8.00 | 75.47 |
| Synthetic 100K/512 | 280.94 | 8.00 | 390.52 | 8.00 | 75.19 |
| Python LRU | 178.60 | 4.84 | 237.87 | 4.69 | 58.05 |
| Python CSV | 176.60 | 4.77 | 205.31 | 4.03 | 78.64 |
| Python schedule | 184.28 | 4.99 | 236.05 | 4.65 | 78.65 |
| Chinese prose ferry | 77.71 | 2.04 | 82.43 | 1.56 | 77.92 |
| Chinese prose library | 69.47 | 1.83 | 85.18 | 1.62 | 77.93 |
| Chinese prose repair | 76.99 | 2.02 | 79.84 | 1.51 | 77.97 |

Python tasks returned 1,024 tokens each. The prose tasks returned 750, 720 and 678 tokens for DSpine2, and 709, 809 and 684 tokens for DFlash2. Python and prose outputs are not byte-identical across routes because target numerics differ; acceptance is reported separately from throughput. DSpine2 has higher acceptance than DFlash2 on the Python and prose tasks, but its draft overhead makes decode slower than DFlash2 on every measured workload. On Chinese prose it is close to the autoregressive route. DFlash2 remains the faster route; DSpine2 is experimental and not promoted over it.

Prefill on the DSpine2 synthetic workloads was 6377.37 tok/s at 4K/128, 3280.86 tok/s at 32K/512 and 2987.26 tok/s at 100K/512. The DFlash2 control measured 6368.27, 3308.35 and 2983.99 tok/s respectively; the autoregressive control did not enable HC sequence parallel, so its prefill is not directly comparable.

## Capacity validation

One request with 130,560 input tokens and 512 output tokens filled the 131,072-token window. It reached first token after 44.78 s, with 2915.3 tok/s prefill, 93.0 tok/s decode, acceptance 7.98 and zero preemptions. Startup allocated 213,103 KV tokens; target and draft CUDA Graphs captured successfully in about two seconds.
