# 交互式 Launcher

在仓库根目录运行 `./launcher.sh`。交互式 TTY 默认进入支持鼠标的中英双语
[Launcher 控制台](launcher-console.zh-CN.md)；控制台与经典菜单共用同一份本地状态
文件，并把 Profile 作为可编辑的路线预设使用。使用 `./launcher.sh --classic`（或
`LAUNCHER_CLASSIC=1`）进入下面描述的经典数字菜单；脚本中强制进入控制台可用
`./launcher.sh --console`。

## 经典主菜单

1. 选择主模型权重和可选的 DFlash 草稿权重。
2. 应用 Profile，选择 chat template，编辑运行参数。
3. 选择 GPU，先选择 DP 大小（默认 1），再为每个 DP 副本选择 TP/PP 拓扑。Launcher 会检查 P2P，并显示 rank 布局。所选 GPU 数必须等于 `DP × TP × PP`：四卡在 DP1 下可选 TP1×PP4、TP2×PP2 或 TP4×PP1；选择 DP2 后只能选 TP1×PP2 或 TP2×PP1；DP4 使用 TP1×PP1。
4. 打开运行策略菜单。跨模型运行策略使用显式轴：`SAFETY_DIAGNOSTICS`、`GRAPH_POLICY` 与 `LIVE_METRICS`（默认开启）。Qwen4 MoE（`qwen4_moe`）运行子菜单显示 `QWEN4_SM75_TUNING`、`QWEN4_HC_SP`、仅限 Qwen4 MoE 的 opt-in `QWEN4_QSA_INDEXER_DECODE_WMMA`（默认 `0`）和 `QWEN4_SM75_DEFAULT_KV_SCALES`；Qwen4/Qwen3.8-Flash-Next（`qwen4`）只显示校准 FP8 KV scale 项。在符合 tuning 条件的路线上，开启 `QWEN4_QSA_INDEXER_DECODE_WMMA` 会自动把 `QWEN4_SM75_TUNING` 置为 `1`，将 `QWEN4_SM75_TUNING` 设为 `0` 会自动关闭该开关；不符合条件的路线会关闭 WMMA 并保留 Triton 回退，而不是启动失败。WMMA opt-in 仅在 `QWEN4_SM75_TUNING` 解析为开启时生效，否则（例如直接设置 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`）运行时保持 Triton 回退。在 SM75 上 Launcher 会转发 `VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`（显式设置优先），非 Qwen4 模型会拒绝 `QWEN4_QSA_INDEXER_DECODE_WMMA=1`。HC-SP 仅限 PP1，在 TP2×PP2 或任何 PP>1 路线强制开启会在启动前快速失败，因为运行时拒绝 PP!=1 的 `--enable-hc-sp`；校准 FP8 KV 默认注入可在该菜单关闭，或用 `--set QWEN4_SM75_DEFAULT_KV_SCALES=0` 关闭。旧 `MODE`（`fast`、`normal`、`safe`、`aggressive`）仍可作为兼容预设映射到显式字段，显式字段优先；`VLLM_AGGRESSIVE_ALLOWLIST` 已移除，出现即报错。
5. 设置 API 端口。
6. 选择 `local only` 或 `local + LAN`。LAN 模式默认启用浏览器 CORS 和 Private Network Access 预检。
7. 查看帮助。
8. 启动服务。Launcher 等待 `/health`，发送 smoke 请求，并输出 API 地址和日志路径。
9. 停止 Launcher 记录的服务。
- 按 `M` 打开只读 CLI 监控台，查看当前运行路线的吞吐与最近速度，详见 [Launcher CLI 监控台](launcher-monitor.zh-CN.md)。

Profile manager 将路线参数和部署参数分开。Profile 负责模型类型、权重类型、KV 精度、上下文、批次和投机解码。GPU、DP/TP/PP 拓扑、端口、模型路径、模板、reasoning 默认值和服务范围由 Launcher 管理。

## 运行参数

Profile manager 可以编辑 chat template、reasoning、重复惩罚（默认关闭）、tool calling、prefix cache、PLE 放置、投机解码、显存 KV 预算和高级运行时变量。PLE 放置支持 `auto`、`ram` 和 `ssd`。Qwen4 默认使用 `auto`，Qwen Flash Next 默认使用 `ssd`。

在支持此控制项的标准镜像路线中，在 **Reasoning defaults → Thinking history** 中选择
[保留哪些历史思考](non-interactive-launch.zh-CN.md#历史思考)。Qwen4 MoE 和 Muse-Glimmer
默认选择 Disabled，Qwen3.6、Qwen3.8、Flash Next、Inkling 2 和 DeepSeek V4.1 默认选择 Native。NemoChonk 使用独立镜像，不提供此控制项。
Disabled（`off`）过滤历史思考字段，保留工具记录，当前轮思考和前缀缓存仍可使用。
参见[连续工具调用的缓存实测](thinking-history-prefix-cache.zh-CN.md)。

NemoChonk 使用 `./build.sh --with-nemochonk` 构建的 nightly 镜像。其它模型仍使用默认镜像。测试自定义 NemoChonk 镜像时设置 `VLLM_NEMO_DOCKER_IMAGE`。

## 常用命令

预览路线而不启动服务。

```bash
./launcher.sh --print-config
```

不进入菜单直接启动路线。

```bash
./launcher.sh \
  --model-dir /path/to/model \
  --profile qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env \
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --graph-policy default
```

[非交互启动说明](non-interactive-launch.zh-CN.md) 介绍自动化、局域网访问、磁盘 KV 和实验性的主存配置。

不进入主菜单也可以直接打开监控台：

```bash
./launcher.sh --monitor
```

也可以直接打开全屏控制台（`--console` 后的参数会转发给控制台）：

```bash
./launcher.sh --console --lang zh --page chat
```

Launcher 默认开启实时指标（`LIVE_METRICS=1`，暴露 `/metrics`）；设置
`LIVE_METRICS=0`（或已弃用的 `DISABLE_LOG_STATS=1`）会传入 `--disable-log-stats`。
开启时监控台读取 `/metrics`，统计关闭时会给出提示。`--mode` 仍作为已弃用的兼容预设，
旧 `MODE` 值会映射到显式字段，显式字段优先。
