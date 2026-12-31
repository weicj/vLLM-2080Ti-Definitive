# NemoChonk Nano 95B

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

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

权重 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速 KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode | 116K prefill |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env) | NVFP4 | AR | 2 × 180,000 | 608 MiB | 383,076 | 2 | 4,257.70 / 32.57 | 5,237.97 / 29.64 | 69.40 | 3,419.56 |
| [mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env) | NVFP4 | MTP/3 | 1 × 210,000 | 576 MiB | 218,115 | 1 | 4,244.14 / 54.00 | 5,242.67 / 45.99 | — | 3,430.35 |
| [mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env) | NVFP4 | MTP/3 | 1 × 72,000 | 256 MiB | 78,620 | 1 | 4,491.94 / 56.87 | 5,730.56 / 46.17 | — | — |
| [mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env](mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env) | FP8 | MTP/3 | 1 × 56,000 | 256 MiB | 60,307 | 1 | 4,506.00 / 50.94 | 5,730.22 / 44.64 | — | — |

## 实验性

### mxfp8_mxfp4

权重 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 测速 KV 预算 / 卡 | 启动 KV token | 并发 | 4K/128 prefill / decode | 32K/512 prefill / decode | N 路并发 decode | 116K prefill |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env](experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env) | NVFP4 | AR | 1 × 368,000 | 640 MiB | 415,483 | 1 | 4,295.12 / 32.36 | 5,257.45 / 29.42 | — | 3,438.91 |
| [mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env](experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env) | FP8 | MTP/3 | 2 × 500,000 | 4,096 MiB | 1,257,206 | 2 | 4,034.28 / 43.62 | 5,558.92 / 27.43 | 48.27 | 810.18 |

## 说明

- T10 16G Profile 于 2026-12-31 使用 `vllm-2080ti:0.3.9-nemo-vllm0.36.0rc1.dev217`（vLLM 0.36.0rc1.dev217 底座）、Launcher fast 模式、关闭 Prefix Cache 与标准基准口径测试：每次 helper 调用前先发一次不计时的 4K/16 `--pre-warmup`；4K/128 取三次中位数，32K/512 测一次，N 路为 128/8096 合计 decode，116,972-token prefill 在适用行展示。
- 所有 Profile 使用 4 × T10 PP4、Humming、1,024-token PIECEWISE prefill 与 FULL decode CUDA Graph；MTP/3 使用 FP16 草稿 attention KV。
- 实验性 2 × 500K 主存 KV 路线使用锁页系统内存（每流水级最多 4 GiB；建议至少 64 GiB 系统内存，128 GiB 更佳）。
- 执行 `./build.sh --with-nemochonk` 后在 Launcher 中选择 PP4 Profile。
