# Profile 指南

语言：[English](README.md) | 简体中文

Inkling 的 Profile 位于 `profiles/<硬件>/inkling-2-mini/<路线>.env`。
Muse 使用 `muse15-30b/<权重类型>/` 目录。Qwen 多权重档使用 `profiles/<硬件>/<模型>/<权重>/<路线>.env`。四卡 T10 的 Muse 与 Qwen4 Profile 在各权重目录下按拓扑放入 `tp2pp2/` 或 `tp4/` 子目录。
模型权重、配置文件和吞吐数据见硬件指南。

实验档使用 `profiles/experimental/<实验模型>/<硬件>/<量化>/<路线>.env`。
在 Launcher 的 **Profile preset → Experimental profiles** 中选择。

- [2xT10](2xT10/README.zh-CN.md)
- [4xT10](4xT10/README.zh-CN.md)
- [2x2080Ti](2x2080Ti/README.zh-CN.md)
- [8xT10](8xT10/README.zh-CN.md)
- [实验 Profile](experimental/README.zh-CN.md)

通过 `./launcher.sh` 选择模型、GPU 拓扑、端口、聊天模板、思考设置和模式，默认模式为
`fast`。主模型权重使用 `MODEL_DIR`，DFlash 草稿使用 `SPECULATIVE_MODEL`。
可用 `./launcher.sh --print-config` 预览生效参数。[非交互启动说明](../docs/non-interactive-launch.zh-CN.md)

在 launcher 中设置 `PER_REQUEST_SPEC_DECODE_METRICS=none|summary|detailed`，选择逐请求投机解码指标的详细程度。

## Profile 格式

文件名为 `<解码类型>-<KV 精度>-<并发数>x<每路上下文>-<消息类型>.env`，与配置值对应。
四卡 T10 的 Muse 和 Qwen4 Profile 先按权重类型分目录，再按拓扑使用 `tp2pp2/` 和 `tp4/` 子目录。
Muse 流水线 Profile 可用 `MUSE_PP_LAYER_PARTITION` 设置两个阶段的解码层数，例如 `29,23`。两个正整数用逗号分隔，总和必须为 52。
Qwen4 TP2 × PP2 Profile 设置 `QWEN4_PARALLEL=tp2pp2`，并用 `QWEN4_PP_LAYER_PARTITION` 设置两个阶段的解码层数。两个正整数用逗号分隔，总和必须为 40，例如 `21,19` 或 `22,18`。Qwen4 NVFP4 KV TP2 × PP2 档使用 MTP，草稿权重来自 FP8 检查点（`SPECULATIVE_MODEL=Qwen4-35B-A3B-FP8`）；相对草稿路径会在 NVFP4 目标目录的父目录下解析，若该目录不存在，请用 `SPECULATIVE_MODEL` 覆盖为 FP8 检查点的绝对路径。Fast 模式下 Launcher 会为 TP2 × PP2 启用 SM75 tuned QSA/GDN/PCIe 内核环境但不传入 `--enable-hc-sp`，因为运行时将 HC sequence parallelism 限定在 PP1；FP8 四路 MTP 档使用 1,024 token 分块以保持 tuned 四卡峰值差低于 3%。Qwen4 FP8 KV TP2 × PP2 的 DFlash2 增量档使用 `SPECULATIVE_METHOD=dflash`、`SPECULATIVE_TOKENS=7` 和 `SPECULATIVE_MODEL=Qwen4-35B-A3B-DFlash2`，需要 `docker/sm75/qwen4/dflash2-pp2.patch` 运行时补丁，并把 `QWEN4_PP_LAYER_PARTITION` 保持在 `20,20`、`21,19`、`22,18` 或 `23,17`，以保证辅助捕获层按顺序分布在各 PP 阶段。
上下文按十进制千位标记，例如 `MAX_MODEL_LEN=262144` 写作 `262K`。
`SPECULATIVE_METHOD` 可选 `none`、`mtp`、`dflash` 或 `dspark`，草稿长度由
`SPECULATIVE_TOKENS` 设置。DSpark 从 Inkling 官方权重目录加载草稿。

每行写一个 `KEY=value`。必填字段为 `MODEL_FAMILY`、`MODEL_VARIANT`、
`QUANTIZATION`、`KV_CACHE_DTYPE`、`MAX_MODEL_LEN`、`GPU_UTIL`、
`MAX_NUM_SEQS`、`MESSAGE_TYPE`、`SPECULATIVE_METHOD` 和
`SPECULATIVE_TOKENS`。[Profile 示例](2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env)

Launcher 自动选择 KV 页布局，可用 `--print-config` 查看。已有的
`VLLM_KV_CACHE_LAYOUT` 显式设置依然优先。双 RTX 2080 Ti 的 Inkling DSpark 档显式指定 `LBNHC`。

运行 `bash tools/validate_profiles.sh` 校验本地 Profile。可选字段也由脚本列出。[校验脚本](../tools/validate_profiles.sh)

Flash Next 的 `KV_CACHE_MIB` 表示每卡固定的显存 KV 预算。PLE 放置由 launcher 设置。
