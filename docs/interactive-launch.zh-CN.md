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
4. 选择启动模式。已验证 Profile 默认使用 `fast`，另外提供 `normal`、`safe` 和 `aggressive`。
5. 设置 API 端口。
6. 选择 `local only` 或 `local + LAN`。LAN 模式默认启用浏览器 CORS 和 Private Network Access 预检。
7. 查看帮助。
8. 启动服务。Launcher 等待 `/health`，发送 smoke 请求，并输出 API 地址和日志路径。
9. 停止 Launcher 记录的服务。
- 按 `M` 打开只读 CLI 监控台，查看当前运行路线的吞吐与最近速度，详见 [Launcher CLI 监控台](launcher-monitor.zh-CN.md)。

Profile manager 将路线参数和部署参数分开。Profile 负责模型类型、权重类型、KV 精度、上下文、批次和投机解码。GPU、DP/TP/PP 拓扑、端口、模型路径、模板、reasoning 默认值和服务范围由 Launcher 管理。

## 运行参数

Profile manager 可以编辑 chat template、reasoning、tool calling、prefix cache、PLE 放置、投机解码、显存 KV 预算和高级运行时变量。PLE 放置支持 `auto`、`ram` 和 `ssd`。Qwen4 默认使用 `auto`，Qwen Flash Next 默认使用 `ssd`。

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
  --gpu-devices 0,1 --tp-size 2 --pp-size 1 --mode fast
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

服务以 `DISABLE_LOG_STATS=0` 启动时，监控台会读取 `/metrics`。Launcher 的
`fast`、`normal` 和 `aggressive` 模式默认设置 `DISABLE_LOG_STATS=1` 以保持已验证
运行路线不变；这种情况下监控台会在界面中给出提示。
