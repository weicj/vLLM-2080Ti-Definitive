# Profile 指南

语言：[English](README.md) | 简体中文

Profile 文件按模型、量化、硬件容量和拓扑组织；实验性路线在各自模型目录下增加 `experimental/` 层级，Qwen4 等质量优先路线增加 `quality/` 层级，Muse 则先按档位（`quality/`、`normal/`、`fast/`、`aggressive/`）、再按量化类型组织（`<模型>/<档位>/<量化类型>/...`）：

```text
profiles/
├── qwen4-35b-a3b/
│   ├── int4_w4a16/
│   │   └── 2x16G/
│   │       └── tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x16G/
│   │   │   └── tp2/
│   │   ├── 2x22G/
│   │   │   └── tp2/
│   │   ├── 4x16G/
│   │   │   ├── tp2pp2/
│   │   │   └── tp4/
│   │   └── 4x22G/
│   │       └── tp4/
│   ├── fp8_w8a16/
│   │   ├── 4x16G/
│   │   │   ├── tp2pp2/
│   │   │   └── tp4/
│   │   └── 4x22G/
│   │       └── tp4/
│   ├── experimental/
│       ├── nvfp4_w4a16/
│       │   ├── 2x16G/
│       │   │   └── tp2/
│       │   └── 4x16G/
│       │       └── tp4/
│       └── fp8_w8a16/
│           └── 4x16G/
│               └── tp4/
│   └── quality/
│       └── nvfp4_w4a16/
│           └── 4x16G/
│               └── tp4/
├── qwen38-27b/
│   ├── int4_w4a16/
│   │   └── 2x16G/
│   │       └── tp2/
│   ├── nvfp4_w4a16/
│   │   ├── 2x22G/
│   │   │   └── tp2/
│   │   └── 4x16G/
│   │       └── tp4/
│   └── fp8_w8a16/
│       ├── 2x22G/
│       │   └── tp2/
│       └── 4x16G/
│           └── tp4/
├── qwen36-35b/
│   └── fp8_w8a16/
│       └── 2x22G/
│           └── tp2/
├── inkling-2-mini/
│   └── inkling2/
│       ├── 2x16G/
│       │   └── tp2/
│       ├── 2x22G/
│       │   └── tp2/
│       └── 4x16G/
│           └── tp4/
├── muse15-30b/
│   ├── quality/
│   │   ├── int4_w4a8/
│   │   │   └── 2x16G/tp2/
│   │   ├── nvfp4_w4a16/
│   │   │   ├── 2x16G/tp2/
│   │   │   └── 4x16G/
│   │   │       ├── tp2pp2/
│   │   │       └── tp4/
│   │   ├── int8_w8a8/
│   │   │   └── 4x16G/
│   │   │       ├── tp2pp2/
│   │   │       └── tp4/
│   │   └── fp8_w8a16/
│   │       └── 4x16G/
│   │           ├── tp2pp2/
│   │           └── tp4/
│   ├── normal/
│   │   └── int4_w4a8/
│   │       ├── 2x16G/tp2/
│   │       └── 2x22G/tp2/
│   ├── fast/
│   │   └── int4_w4a8/2x16G/tp2/
│   └── aggressive/
│       └── int4_w4a8/2x16G/tp2/
├── nemochonk-nano/
│   ├── mxfp8_mxfp4/
│   │   └── 4x16G/
│   │       └── pp4/
│   └── experimental/
│       └── mxfp8_mxfp4/
│           └── 4x16G/
│               └── pp4/
├── qwen38-flash-next/
│   └── experimental/
│       ├── nvfp4_w4a16/
│       │   └── 8x16G/
│       │       └── tp8/
│       ├── gguf_iq1_m_coder/
│       │   └── 4x16G/
│       │       └── tp4/
│       └── gguf_ud_q2_0/
│           └── 4x16G/
│               └── tp4/
└── deepseek-v41-flash-1017/
    └── experimental/
        └── gguf_iq2_xxs/
            └── 8x16G/
                └── tp8/
```

目录树末级目录存放路线 `.env` 文件；实验性路线同时设置 `EXPERIMENTAL=1`。

每个模型在 `profiles/<模型>/README.md`（以及 `README.zh-CN.md`）提供一个总体指南，汇总权重、目录布局、路线和吞吐数据。

- **模型**：模型目录名，例如 `qwen4-35b-a3b`、`qwen38-27b`、`muse15-30b` 或 `nemochonk-nano`。
- **量化**：检查点权重格式及运行时权重/激活方案，例如 `int4_w4a8`、`nvfp4_w4a16`、`fp8_w8a16`、`int4_w4a16`、`int8_w8a8`、`mxfp8_mxfp4`、`inkling2` 或 `gguf_iq2_xxs`。KV cache 精度仍是路线参数（`KV_CACHE_DTYPE`），并继续编码在路线文件名中。
- **硬件容量**：`<卡数>x<每卡容量>G`。`2x22G` 与 `4x22G` 分别表示两张和四张 22 GiB RTX 2080 Ti；`2x16G`、`4x16G` 和 `8x16G` 分别表示 2、4、8 张 16 GiB Tesla T10。四卡 2080 Ti TP4 配置跨两个 NVLink 岛，需要 BAR1 P2P 内核模块和 `NCCL_P2P_LEVEL=SYS`；2x22G 配置位于单个桥内，无需上述设置。
- **拓扑**：张量并行/流水线并行布局，例如 `tp2`、`tp4`、`tp8`、`tp2pp2` 或 `pp4`。
- **Kernel 变体后缀**：Muse INT8 路线文件名带 `-wint8` 后缀时显式使用
  `VLLM_SM75_WINT8_LINEAR=force` 自研 SM75 W8A8 per-warp kernel；不带后缀的同档路线使用默认 Humming kernel。

选择对应模型指南查看模型权重、Profile 文件和基准数据：

| 模型 | 量化 | 硬件与拓扑 |
| --- | --- | --- |
| [Qwen4 35B-A3B](qwen4-35b-a3b/README.zh-CN.md) | INT4 W4A16、NVFP4 W4A16、FP8 W8A16 | 2x22G TP2；4x22G TP4；2x16G TP2；4x16G TP4 / TP2 × PP2 |
| [Qwen3.8-27B](qwen38-27b/README.zh-CN.md) | INT4 W4A16、NVFP4 W4A16、FP8 W8A16 | 2x22G TP2；2x16G TP2；4x16G TP4 |
| [Qwen3.6-35B-A3B](qwen36-35b/README.zh-CN.md) | FP8 W8A16 | 2x22G TP2 |
| [Inkling 2 Mini](inkling-2-mini/README.zh-CN.md) | NVFP4 W4A16 | 2x22G TP2；2x16G TP2；4x16G TP4 |
| [Muse-Glimmer 1.5 30B](muse15-30b/README.zh-CN.md) | INT4 W4A8、NVFP4 W4A16、INT8 W8A8、FP8 W8A16 | 2x22G TP2；2x16G TP2；4x16G TP4 / TP2 × PP2 |
| [NemoChonk Nano 95B](nemochonk-nano/README.zh-CN.md) | MXFP8 W8A16 / MXFP4 W4A16 | 4x16G PP4 |
| [Qwen3.8 Flash Next](qwen38-flash-next/README.zh-CN.md) | GGUF IQ1_M Coder、GGUF UD-Q2_0、NVFP4 W4A16 | 8x16G TP8；4x16G TP4 |
| [DeepSeek V4.1 Flash 1017 Coder](deepseek-v41-flash-1017/README.zh-CN.md) | GGUF IQ2_XXS | 8x16G TP8 |

实验档放在 `profiles/<模型>/experimental/` 下。其 Profile 文件同时设置 `EXPERIMENTAL=1`，对应模型指南将相关章节和路线标为实验性。经典 Launcher 在 **Profile preset → Experimental profiles** 中选择；Launcher Console 在模型层级中显示它们。

Qwen4 等质量优先路由放在 `profiles/<模型>/quality/` 下。它们沿用相同 Profile 格式，但用更低的吞吐和上下文容量换取更小的数值漂移（例如 Qwen4 使用 FP16 主 KV）。常规路由保留给最大上下文与吞吐场景并仍可选择；当 quality 路由匹配模型家族、量化和 GPU 数量时，Launcher Console 的自动匹配会优先选用它作为质量优先默认。校验脚本会检查 Qwen4 quality 子树允许的 KV 精度。

Muse 路由采用档位优先路径 `profiles/muse15-30b/{quality,normal,fast,aggressive}/<量化类型>/`。`quality/` 是所有 Muse 量化（INT4 W4A8、NVFP4 W4A16、INT8 W8A8、FP8 W8A16）的全关基线档，并包含 INT4 2×400K 参考 Profile。只有 INT4 W4A8 随仓提供已验证的 `normal/`、`fast/`、`aggressive/` Profile：`normal/` 只开启 DFlash 提前规划（`VLLM_DFLASH_PREP_SEQ_LENS=1`），保住原有上下文预算且输出逐字节一致；`fast/` 开启 W4A8 输出门控合并和提前规划（约增加 0.50 GiB/GPU，配合更小的上下文预算）；`aggressive/` 三个开关全开，包含 Triton 非因果 split-K，split-K 可能改变低位 FP16 舍入，从而在部分开放题上改变贪心轨迹。`fast/` 与 `aggressive/` 还提供 4×350K 和 8×170K NVFP4 KV 变体，以较低 KV 精度与 prefill 吞吐换取更高并发。NVFP4、INT8、FP8 等 Muse 量化目前只随仓提供 `quality/` 基线档；需要时可通过 `--set`/环境变量或所需档位下的本地 Profile 自行开启这些开关。这些开关需要带对应补丁的 SM75 运行时镜像；未包含补丁时 Profile 仍可启动，开关会被忽略并按原路径运行。

Launcher 也会把旧版按硬件优先的路径和历史 Profile 文件名（保存在状态文件或脚本中）解析到新目录结构（含各模型下的 `experimental/` 目录）。新脚本和状态应使用新路径。

通过 `./launcher.sh` 选择模型、GPU 拓扑、端口、聊天模板、思考设置和模式，默认模式为
`fast`。主模型权重使用 `MODEL_DIR`，DFlash 草稿使用 `SPECULATIVE_MODEL`。
可用 `./launcher.sh --print-config` 预览生效参数。[非交互启动说明](../docs/non-interactive-launch.zh-CN.md)

在 launcher 中设置 `PER_REQUEST_SPEC_DECODE_METRICS=none|summary|detailed`，选择逐请求投机解码指标的详细程度。

## Profile 格式

文件名为 `<解码类型>-<KV 精度>-<并发数>x<每路上下文>-<消息类型>.env`。
目录编码模型、量化、硬件容量和拓扑，文件名编码运行时路线。例如
`qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env` 是四卡 T10 TP2 × PP2、MTP/3、FP8 KV 路线。
Muse 流水线 Profile 可用 `MUSE_PP_LAYER_PARTITION` 设置两个阶段的解码层数，例如 `29,23`。两个正整数用逗号分隔，总和必须为 52。
Qwen4 TP2 × PP2 Profile 设置 `QWEN4_PARALLEL=tp2pp2`，并用 `QWEN4_PP_LAYER_PARTITION` 设置两个阶段的解码层数。两个正整数用逗号分隔，总和必须为 40，例如 `21,19` 或 `22,18`。Qwen4 NVFP4 KV TP2 × PP2 档使用 MTP，草稿权重来自 FP8 检查点（`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`）；相对草稿路径会在 NVFP4 目标目录的父目录下解析，若该目录不存在，请用 `SPECULATIVE_MODEL` 覆盖为 FP8 检查点的绝对路径。Fast 模式下 Launcher 会为 TP2 × PP2 启用 SM75 tuned QSA/GDN/PCIe 内核环境但不传入 `--enable-hc-sp`，因为运行时将 HC sequence parallelism 限定在 PP1，且在 PP>1 强制 `QWEN4_HC_SP=1` 会快速失败；FP8 四路 MTP 档使用 1,024 token 分块以保持 tuned 四卡峰值差低于 3%。Qwen4 FP8 KV TP2 × PP2 的 DFlash2 增量档使用 `SPECULATIVE_METHOD=dflash`、`SPECULATIVE_TOKENS=7` 和 `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2`，需要 `docker/sm75/patches/qwen4/dflash2-pp2.patch` 运行时补丁，并把 `QWEN4_PP_LAYER_PARTITION` 保持在 `20,20`、`21,19`、`22,18` 或 `23,17`，以保证辅助捕获层按顺序分布在各 PP 阶段。
上下文按十进制千位标记，例如 `MAX_MODEL_LEN=262144` 写作 `262K`。
`SPECULATIVE_METHOD` 可选 `none`、`mtp`、`dflash` 或 `dspark`，草稿长度由
`SPECULATIVE_TOKENS` 设置。DSpark 从 Inkling 官方权重目录加载草稿。

Profile 是路线的上下文与显存预算参考，不是模型元数据的硬约束。检查点属性
（`MODEL_FAMILY`、`MODEL_VARIANT`、`QUANTIZATION`）由 Launcher 从 `MODEL_DIR`
（`config.json`、GGUF 元数据，以及可用的 `hf_quant_config.json`/`params.json`）
自动推导。显式 CLI/环境变量覆盖优先；Profile 中的旧式元数据字段仅在无法读取检查点
元数据时作为回退，元数据不一致不会拒绝运行时能够启动的路线。

每行写一个 `KEY=value`。必填字段为 `KV_CACHE_DTYPE`、`MAX_MODEL_LEN`、
`GPU_UTIL`、`MAX_NUM_SEQS`、`MESSAGE_TYPE`、`SPECULATIVE_METHOD` 和
`SPECULATIVE_TOKENS`。旧式元数据字段 `MODEL_FAMILY`、`MODEL_VARIANT`、
`QUANTIZATION` 仍作为本地 Profile 的可选字段保留。
[Profile 示例](qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env)

Muse Profile 可设置 `VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE` 和
`VLLM_TRITON_NONCAUSAL_SPLITK` 为 `0` 或 `1`，以及
`VLLM_DFLASH_PREP_SEQ_LENS` 为 `0`、`1` 或 `2`；环境变量默认值均为 `0`，而随仓发布的 `normal/` 档将提前规划设为 `1`，`fast/` 档开启合并门控和提前规划，`aggressive/` 档三个开关全开。
非 INT4 的 Muse Profile 仅随仓提供全关开关的 `quality/` 基线档。

Launcher 自动选择 KV 页布局，可用 `--print-config` 查看。已有的
`VLLM_KV_CACHE_LAYOUT` 显式设置依然优先。双 RTX 2080 Ti 的 Inkling DSpark 档显式指定 `LBNHC`。

运行 `bash tools/validate_profiles.sh` 校验本地 Profile。可选字段和目录结构也由脚本检查。[校验脚本](../tools/validate_profiles.sh)

Flash Next 的 `KV_CACHE_MIB` 表示每卡固定的显存 KV 预算。PLE 放置由 launcher 设置。
