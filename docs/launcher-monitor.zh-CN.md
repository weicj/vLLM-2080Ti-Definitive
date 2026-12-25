# Launcher CLI 监控台

`launcher.sh` 内置只读的全屏终端监控台，用于观察 Launcher 管理的运行中 vLLM
路线。在交互式主菜单按 `M` 打开，或直接运行：

```bash
./launcher.sh --monitor
```

监控台只依赖 Python 标准库，项目虚拟环境或系统 Python 3.10–3.14 都可以运行。它不会启动、
停止、重启或修改服务；按 `q` 或 `Esc` 退出后服务继续运行。

## 界面预览

示意布局，示例数值仅用于展示（非基准测试结果）：

```text
 VLLM 2080 Ti  ·  LIVE MONITOR                                              ● LIVE 1/1   06:58:09
 ──────────────────────────────────────────────────────────────────────────────────────────────────
  ▸ 1 example-route           ↓   123  ↑  1.2k ●                             :8000 · TP2xPP1 · fast
 ╭─ THROUGHPUT ──────────────────────── decode tok/s ─╮ ╭─ ENGINE ────────────────────────────────╮
 │ ▗█  ▟▀▙ ▟▀▙   ▟█                             tok/s │ │ ● LIVE  PID 4242                        │
 │  █   ▄▛  ▄▛  ▟▘█                 ● LIVE · decoding │ │ Running  2     Waiting  1               │
 │  █  ▟▘▄ ▄ █ ▄▀▀█▘            prefill 1,234.5 tok/s │ │ KV cache    ████████▌░░░░░░░░░░░  42.3% │
 │ ▀▀▀ ▀▀▀ ▝▀▘ ▀ ▝▀▘              total 1,357.9 tok/s │ │ Prefix hit  ████████████▉░░░░░  71.2%   │
 │ PREFILL  ██████████▊░░░    1,234.5 tok/s           │ │ Req/s  3.21    Completed  1,042         │
 │ DECODE   ██████████▊░░░      123.4 tok/s           │ │ TTFT  123.4 ms    ITL  12.3 ms          │
 │ LAST 60s  ▅▆▆▆▆▇▇███▅▆▆▆▇▇▇██▅▆▆▆▇▇▇██▅▆▆▆▆▇▇███▅▆ │ │ Avg req  prompt 1,000  gen 256          │
 ╰────────────────────────────────────────────────────╯ ╰─────────────────────────────────────────╯

 ╭─ RECENT SPEEDS ───────────────────────────────────────────────────── newest first · 6 samples ─╮
 │   TIME         PREFILL      DECODE       TOTAL   RUN/WAIT     KV%    REQ/S   PREFIX            │
 │ ────────────────────────────────────────────────────────────────────────────────────────────── │
 │ ▸ 06:58:08     1,234.5       123.4     1,357.9        2/1     42%     3.21      71%            │
 │   06:58:07     1,180.2       118.0     1,298.2        2/1     41%     3.00      70%            │
 │   06:58:06     1,100.0       112.0     1,212.0        1/0     40%     2.80      69%            │
 │   06:58:05       980.0       105.0     1,085.0        1/0     38%     2.50      68%            │
 │   06:58:04       860.0        99.0       959.0        1/0     36%     2.20      67%            │
 │   06:58:03       720.0        90.0       810.0        1/0     34%     1.80      66%            │
 │                                                                                                │
 │                                                                                                │
 ╰────────────────────────────────────────────────────────────────────────────────────────────────╯
  q quit  ·  ↑↓/tab route  ·  space freeze  ·  r refresh  ·  ? help         read-only  ·  0.5s poll
```

## 显示内容

- **路线栏**：通过 `run-logs/*.pid` 和 `start-manager.state` 发现的全部运行中
  Launcher 路线。每个标签显示实时 decode（`↓`）与 prefill（`↑`）吞吐；多条路线
  还会显示合计值，当前选中的路线高亮显示。
- **吞吐面板**：带动效的 decode tok/s、按近期峰值缩放的 prefill/decode 条形图，
  以及 60 秒合计吞吐 sparkline。
- **引擎面板**：Running/Waiting、KV cache 使用率、Prefix cache 命中率、
  requests/s、已完成请求数、TTFT、ITL、平均 prompt/generation token 数、
  并行布局、启动模式和日志文件。
- **最近速度**：按最新在前显示最近样本，包括时间、prefill、decode、total、
  run/wait、KV%、req/s 和 prefix 命中率；最新一行高亮并在数秒内淡出。
- **服务状态**：连接中、实时、日志回退、统计已关闭、metrics 不可达，以及没有
  运行服务时的空状态。

监控台默认每 0.5 秒拉取一次 `/metrics`，以 12 FPS 刷新画面。终端尺寸变化会自动
重排：宽终端使用双栏布局，窄终端改为纵向堆叠。遵守 `NO_COLOR`，颜色从
truecolor 回退到 256 色；非 UTF-8 终端自动切换为 ASCII 字符集。

## 启用实时统计

监控台从 `http://127.0.0.1:<port>/metrics` 读取 vLLM 的 Prometheus 指标。只有
开启引擎统计日志时，vLLM 才会暴露这些指标。Launcher 的 `fast`、`normal` 和
`aggressive` 模式默认设置 `DISABLE_LOG_STATS=1`，以保持已验证性能路线不变，因此
这样启动且正在运行的服务会显示 **METRICS OFF** 和启动提示。

需要查看实时监控时，请在启动服务时开启统计：

```bash
# 非交互启动：显式传入 Launcher 参数
./launcher.sh --profile ... --set DISABLE_LOG_STATS=0 ...
```

也可以在环境中设置 `DISABLE_LOG_STATS=0`，或在交互式运行参数中把
**Disable log stats** 切换为关闭后再启动。当 `/metrics` 无法访问时，监控台还会
尝试从服务日志的 vLLM 吞吐统计行回退读取；如果统计日志也被关闭，则两个来源都
不存在。

监控台不会修改 Launcher 的默认运行参数或基准测试路线。

## 按键

| 按键 | 操作 |
| --- | --- |
| `q`、`Esc`、`Ctrl+C` | 退出并回到 Launcher，服务继续运行 |
| `↑` / `↓` / `Tab` | 切换路线 |
| `1`..`9` | 跳转到指定路线 |
| `Space` | 冻结 / 恢复实时轮询 |
| `r` | 立即刷新 |
| `?` | 打开或关闭屏内帮助 |

## 命令与选项

```bash
# 打开交互式监控台
./launcher.sh --monitor

# 输出一次快照（标准输出非 TTY 时自动使用纯文本）
./launcher.sh --monitor-once

# 调整轮询间隔（秒）
LAUNCHER_MONITOR_INTERVAL=1 ./launcher.sh --monitor

# 直接调用工具，便于日志或文档生成固定尺寸快照
python3 tools/launcher_monitor.py --once --plain --width 100 --height 30
python3 tools/launcher_monitor.py --help
```

需要带模型/Profile 浏览器、拓扑选择、多并发对话和内置监控页的全屏交互式入口，
请使用 [Launcher 控制台](launcher-console.zh-CN.md)；`--monitor` 仍保留为轻量只读
监控台。

`tools/launcher_monitor.py` 支持 `--log-dir`、`--state-file`、`--interval`、
`--fps`、`--once`、`--plain`、`--color auto|always|never`、`--width` 和
`--height`。`--width` 与 `--height` 只作用于快照（`--once` 或非 TTY 输出）。
通过 Launcher 入口启动时，`--log-dir` 与 `--state-file` 固定为当前 Launcher
使用的路径。
