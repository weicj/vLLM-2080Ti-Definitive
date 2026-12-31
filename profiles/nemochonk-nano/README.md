# NemoChonk Nano 95B

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

## Layout

The leaf directories in this tree hold the route `.env` files linked in the sections below. Formal routes and `experimental/` routes share the same model tree.

```text
profiles/nemochonk-nano/
├── mxfp8_mxfp4/
│   └── 4x16G/
│       └── pp4/
└── experimental/
    └── mxfp8_mxfp4/
        └── 4x16G/
            └── pp4/
```

## mxfp8_mxfp4

Weights [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Benchmark KV budget per GPU | Startup KV tokens | Concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode | 116K prefill |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 608 MiB | 383,076 | 2 | 4,257.70 / 32.57 | 5,237.97 / 29.64 | 69.40 | 3,419.56 |
| [mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | NVFP4 | MTP/3 | 1 × 210,000 | 576 MiB | 218,115 | 1 | 4,244.14 / 54.00 | 5,242.67 / 45.99 | — | 3,430.35 |
| [mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | NVFP4 | MTP/3 | 1 × 72,000 | 256 MiB | 78,620 | 1 | 4,491.94 / 56.87 | 5,730.56 / 46.17 | — | — |
| [mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | FP8 | MTP/3 | 1 × 56,000 | 256 MiB | 60,307 | 1 | 4,506.00 / 50.94 | 5,730.22 / 44.64 | — | — |

## Experimental

### mxfp8_mxfp4

Weights [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

#### 4x16G

tested on 4xT10.

| Profile | Target KV | Speculative | Context | Benchmark KV budget per GPU | Startup KV tokens | Concurrency | 4K/128 prefill / decode | 32K/512 prefill / decode | N-way concurrent decode | 116K prefill |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env](experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | NVFP4 | AR | 1 × 368,000 | 640 MiB | 415,483 | 1 | 4,295.12 / 32.36 | 5,257.45 / 29.42 | — | 3,438.91 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 4,034.28 / 43.62 | 5,558.92 / 27.43 | 48.27 | 810.18 |

## Notes

- T10 16G profiles were tested on 2026-12-31 with `vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217` (vLLM 0.36.0rc1.dev217 base), Launcher fast mode, Prefix Cache disabled and the standard benchmark: each helper invocation follows an untimed 4K/16 `--pre-warmup`; 4K/128 is a three-run median, 32K/512 is one run, N-way is 128/8096 aggregate decode, and 116,972-token prefill is shown where it fits.
- All profiles use PP4 on 4 × T10, Humming, 1,024-token PIECEWISE prefill and FULL decode CUDA Graphs; MTP/3 uses FP16 draft attention KV.
- The experimental 2 × 500K host-KV route uses pinned host RAM (up to 4 GiB per pipeline stage; use at least 64 GiB system RAM, 128 GiB preferred).
- Run `./build.sh --with-nemochonk` and select a PP4 profile in Launcher.
