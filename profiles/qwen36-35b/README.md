# Qwen3.6-35B-A3B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/qwen36-35b/
└── fp8_w8a16/
    └── 2x22G/
        └── tp2/
```

## fp8_w8a16

Weights [Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)

### 2x22G

tested on 2x2080Ti 22 GiB.

| Profile | Target KV | Speculative | Context | Messages | GPU KV tokens | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| [nomtp-fp16kv-1x262K-text-only.env](fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x262K-text-only.env) | FP16 | AR | 262K | text-only | 284,760 | 6690.07 / 113.63 | 5941.16 / 105.92 |
| [nomtp-fp8kv-1x221K-text-image.env](fp8_w8a16/2x22G/tp2/nomtp-fp8kv-1x221K-text-image.env) | FP8 | AR | 221K | text+image | 223,158 | 6357.56 / 110.25 | 5493.10 / 102.23 |

2 × RTX 2080 Ti 22 GiB with NVLink (NV2), TP2, tested on the 0.2.x native runtime; 0.3.x Docker validation is pending. 4K/128 is the median of three requests; 32K/512 is one run.

## Notes

- Results are from September 19, 2026 tests on the 0.2.x native runtime (`v0.2.1`) with 2 × RTX 2080 Ti 22 GB NVLink (NV2), TP2, NVIDIA driver 595.91.07, CUDA 13.0, and PyTorch `2.13.0+cu130`. These profiles carry over from 0.2.x and await 0.3.x Docker validation. [Published profile guide](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.2.2-post3/profiles/2x2080Ti/README.md)
- Throughput is in tok/s. The launcher sent one text-only request at a time with Prefix Cache disabled and excluded warm-up. Input/output lengths were 4,096/128 and 32,768/512 tokens; image understanding was checked separately.
