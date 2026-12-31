# Qwen3.8 Flash Next

[English](README.md) · 简体中文

[返回 Profile 指南](../README.zh-CN.md)

## 目录结构

目录树末级目录存放下文表格链接的路线 `.env` 文件；正式路线与 `experimental/` 实验性路线统一位于同一模型目录树中。

```text
profiles/qwen38-flash-next/
└── experimental/
    ├── nvfp4_w4a16/
    │   └── 8x16G/
    │       └── tp8/
    ├── gguf_iq1_m_coder/
    │   └── 4x16G/
    │       └── tp4/
    └── gguf_ud_q2_0/
        └── 4x16G/
            └── tp4/
```

## 实验性

该模型的全部路线位于 `profiles/qwen38-flash-next/experimental/`，均设置 `EXPERIMENTAL=1`。

### gguf_iq1_m_coder

权重 [ISTA Coder IQ1_M 及视觉投影](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/bba88856f8c3c0c9e40e45f82d05e228b814ac43) · 配置与 tokenizer [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · DFlash2 草稿 [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-3x262K-text-image.env](experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env) | FP8 | DFlash2/7 | 3 × 262,144 | 786,432 | 1 | 1233.53 / 146.46 | 1055.65 / 138.44 |
| [dflash2-fp8kv-3x262K-text-image.env](experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env) | FP8 | DFlash2/7 | 3 × 262,144 | 786,432 | 3 | 1217.15 / 202.51 | 1028.36 / 190.07 |

实验性 TP4 × PP1 Profile，使用 DCP=2、FP8 E4M3 KV、DFlash2 七草稿、2,048-token 预填充分块和 FULL 解码 CUDA Graph。4K/128 取三轮中位数；32K/512 测一轮。

### gguf_ud_q2_0

权重 [UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q2_0) · 配置与 tokenizer [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · DFlash2 草稿 [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 4x16G

在 4xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-1x262K-text-image.env](experimental/gguf_ud_q2_0/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env) | FP8 | DFlash2/7 | 1 × 262,144 | 262,144 | 1 | 1196.30 / 161.95 | 1007.15 / 150.51 |

实验性 TP4 × PP1 Profile，使用 DCP=2、FP8 E4M3 KV、DFlash2 七草稿、2,048-token 预填充分块和 FULL 解码 CUDA Graph。4K/128 取三轮中位数；32K/512 测一轮。

### nvfp4_w4a16

权重 [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) · DFlash2 草稿 [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

#### 8x16G

在 8xT10 上测试。

| Profile | 目标 KV | 投机解码 | 上下文 | 启动 GPU KV token 数 | 测速并发 | 4K/128 prefill / decode | 32K/512 prefill / decode |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [dflash2-fp8kv-3x240K-text-image.env](experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env) | FP8 | DFlash2/7 | 3 × 240,000 | 720,000 | 1 | 3080.72 / 257.24 | 2292.20 / 233.78 |
| [dflash2-fp8kv-3x240K-text-image.env](experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env) | FP8 | DFlash2/7 | 3 × 240,000 | 720,000 | 3 | 2848.51 / 498.36 | 2245.93 / 445.77 |

实验性 TP8 × PP1 Profile，使用 DCP=2、PCIe P2P、Marlin W4A16 专家、FP8 E4M3 KV、DFlash2 七草稿及每卡 3,200 MiB KV 预算。启动时使用 `--set DISABLE_PREFIX_CACHING=1` 可保留三路各 240,000 token。

## 说明

### GGUF 配置

- 将原始模型的本地配置和 tokenizer 目录设为 `MODEL_DIR`，`GGUF_FILE` 指向下载的首个 GGUF 分片，`GGUF_MM_PROJ` 指向 BF16 视觉投影。三项路径均可在交互运行时菜单设置。
- Flash Next GGUF 可在 Launcher 打开 Prefix Cache，使用常规 KV 分配；四卡 UD-Q2_0 在每卡 1,250 MiB 的 KV 预算下通过 2 × 8,192 token 容量检查。
- vLLM v0.34.0 SM75 开发镜像使用额外 GGUF 算子、SSD 直读 PLE 和 FULL 解码 CUDA Graph；预填充分块为 2,048 token。IQ1_M 使用独立 KV 页池，每卡 KV 预算为 4,096 MiB。
- v0.3.1 发布镜像复核了启动 KV 容量，各 Profile 均通过图文冒烟。吞吐按预填充 / 解码显示，单位为 tok/s，测试使用 Launcher 纯文本续写序列，草稿接受率 100%。并发解码统计共同解码窗口内的总吞吐。

### NVFP4 配置

- 此档位于 Launcher 的 **Experimental profiles** 菜单。表中数据使用全局 Prefix Cache 关闭时的紧凑 KV 分配。在 v0.3.7-post3 上开启 Prefix Cache 后，同样的 3,200 MiB/卡预算报告 642,352 个 KV token，即每路 240,000 token 时启动估算为 2.68 路；FULL decode CUDA Graph 正常启动，第二条请求使用相同系统提示，15,630 个输入 token 中命中 15,360 个。
- 使用从 v0.3.5-post2 构建的 Docker 镜像复测，基线为 vLLM v0.34.0、CUDA 13.0，启用 SM75 GDN 和分页 QSA 优化。在该运行时上复测时，以 fast 模式启动 Launcher 前导出以下变量，并确保 Docker 进程继承这些变量：

```bash
export VLLM_QWEN4_SM75_TUNING=1
export VLLM_QWEN4_SM75_GDN_WARPS=2
export VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1
export VLLM_SM75_QSA_ATTN_CUDA=1
```

- 当前 Launcher 默认值与架构限制：对于 `qwen4`（`Qwen4ExpForConditionalGeneration` / `qwen4_exp`）家族，Launcher 现在即使从未为该家族设置 `QWEN4_SM75_TUNING`，也默认注入 `VLLM_SM75_QSA_ATTN_CUDA=1` 和 `VLLM_SM75_QSA_INDEXER_CUBLAS=1`；对任一 flag 显式设为 `=0`（`--set` 或导出环境变量）可回退 Triton。Qwen3.8-Flash-Next 实际生效的是 QSA attention WMMA 内核；indexer cuBLAS flag 目前是 no-op，因为运行时 `tune_sm75` gate 只接受 `Qwen4MoeForConditionalGeneration`。若要把 indexer cuBLAS 推广到 `Qwen4Exp`，需要单独的运行时/vLLM 源码改动与新实测。本次默认注入改动没有新跑 Qwen3.8-Flash-Next 运行时 A/B。
- 启动时 GPU KV 池报告 720,000 token，CPU 和 SSD KV 回落关闭。吞吐测试使用 Launcher 重复序列 `1 2 3 4`，输出均通过逐 token 校验。吞吐单位为 tok/s。三路同时发起时，预填充计至最后一路首 token，解码统计共同解码窗口。每个并发档的 4K/128 取三轮中位数，32K/512 测一轮。

### FP8 KV 校准

- Qwen3.8-Flash-Next 属于 `qwen4` 模型家族，与 Qwen4 共用 SM75 校准 FP8 KV scale 路径。默认 `QWEN4_SM75_DEFAULT_KV_SCALES=1` 时，只要 checkpoint 匹配镜像内置 manifest，Launcher 就会注入对应的逐层 scale 文件。
- 内置 NVFP4 checkpoint 条目为 `qwen38-flash-next-nvfp4-nvidia.json`，对应 `Qwen3.8-Flash-Next-NVFP4-NVIDIA`（config sha256 `deef67a61f3311faf051b23dc4192f442c7fee4f9cd2f38cbcbe4da55c763a80`），在 8xT10 / TP8 / FP8 KV 上使用仓库校准提示集标定了 12 个 QSA 层。
- GGUF Profile 使用共享的 Qwen3.8-Flash-Next GGUF 基础配置（sha256 `c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca`），涵盖多种权重量化。默认 `QWEN4_SM75_DEFAULT_KV_SCALES=1` 会注入内置的 `qwen38-flash-next-gguf.json`，它沿用 Qwen3.8-Flash-Next-NVFP4-NVIDIA 校准 scale 作为共享基座基线；精确 GGUF 权重未单独标定。显式设置 `VLLM_SM75_KV_SCALE_FILE=<绝对主机路径>.json` 可覆盖（若要标定精确 GGUF 权重：以 eager（`GRAPH_POLICY=eager`）与 `KV_CACHE_DTYPE=fp8`、`VLLM_SM75_KV_CALIBRATE_OUT=<绝对主机路径>.json` 运行，用 `python3 tools/build_qwen4_kv_scales.py --raw <raw.json> --out <scales.json> --expected-layers 12 --expected-tp-world <校准 TP world>` 转换，再以显式文件启动）。校准仅支持 `DP_SIZE=1`、`PP_SIZE=1`（TP-only）；PP>1/DP>1 会让多个 rank-0 写入者用局部层覆盖同一输出文件，因此会被拒绝；`QWEN4_SM75_DEFAULT_KV_SCALES=0` 可关闭内置默认。
- 显式 `VLLM_SM75_KV_SCALE_FILE` 会覆盖内置默认值；`QWEN4_SM75_DEFAULT_KV_SCALES=0` 可关闭默认注入。scale 注入仅适用于 FP8 KV（`fp8`/`fp8_e4m3`），FP16 KV 不会注入；校准与 scale 注入互斥。校准后的 FP8 KV 与 FP16 仍有残余差异，FP16 KV 仍是质量优先路线。
