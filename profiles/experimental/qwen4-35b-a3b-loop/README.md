# Looped Qwen4 35B-A3B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## 4 x T10 16 GiB

The v0.3.5-post4 experimental profiles use Looped Qwen4 v3 with three passes, FP8 target KV, FP16 draft KV, and DFlash2 n=7. Set the adapter path in the Launcher runtime menu. [Looped Qwen4 setup](../../../docs/non-interactive-launch.md#looped-qwen4)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4 Loop](4xT10/nvfp4/dflash2-fp8kv-1x500K-text-image-loop.env) | 1 × 500,000 | text+image | 709,433 | 1809.59 / 156.92 | 1682.41 / 155.65 |
| [NVFP4 Loop](4xT10/nvfp4/dflash2-fp8kv-2x245K-text-image-loop.env) | 2 × 245,000 | text+image | 588,636 | 1141.08 / 268.38 | 1300.88 / 254.60 |

Both profiles used four T10s under one PCIe switch and Humming expert kernels. Both passed image QA and synthetic text continuation at their listed concurrency. The 4K/128 column reports the median of three warmed runs. The 32K/512 column reports one warmed run.