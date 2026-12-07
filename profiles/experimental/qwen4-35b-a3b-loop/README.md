# Looped Qwen4 35B-A3B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## 4 x T10 16 GiB

v0.3.5 loop profiles use Looped Qwen4 v3 with three passes and the same FP8 target KV, FP16 draft KV and DFlash2 (n=7). Set the adapter path in the Launcher runtime menu. [Looped Qwen4 setup](../../../docs/non-interactive-launch.md#looped-qwen4)

| Profile | Context | Inputs | Startup GPU KV tokens | 4K/128 Throughput | 32K/512 Throughput |
| --- | ---: | --- | ---: | ---: | ---: |
| [NVFP4 Loop](4xT10/nvfp4/dflash2-fp8kv-1x500K-text-image-loop.env) | 1 × 500,000 | text+image | 692,452 | 1764.16 / 154.48 | 1640.13 / 146.54 |
| [NVFP4 Loop](4xT10/nvfp4/dflash2-fp8kv-2x245K-text-image-loop.env) | 2 × 245,000 | text+image | 575,909 | 1023.55 / 274.46 | 1312.57 / 254.71 |

Both profiles passed image QA and synthetic continuation at their listed concurrency on the v0.3.5 candidate runtime.
