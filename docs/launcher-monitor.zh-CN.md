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
 │ DECODE ↓ 123.4 tok/s              peak 160.0 tok/s │ │ Cache  cached 640 · hits 710/1.0k       │
 │                                                    │ │ Req/s  3.21    Completed  1,042         │
 │                    ▁▁▁▁▁▂▂▂▂▃▃▃▃▄▄▄▄▅▅▅▅▆▆▆▆▇▇▇▇▇█ │ │ TTFT  123 ms    ITL  12.3 ms            │
 │ ▄▄▄▅▅▅▅▆▆▆▆▇▇▇▇███████████████████████████████████ │ │ Avg req  prompt 1,000  gen 256          │
 │ ██████████████████████████████████████████████████ │ │ TP2xPP1 · fast · vllm-example-route-…   │
 │ PREFILL ↑ 1,234.5 tok/s         peak 1,600.0 tok/s │ │ Slots 2/4   591 blk · 832 tok · float16 │
 │                                                    │ │ S1 ▋░░░░░░░░░░░   5% 866/16k P617 D61.7 │
 │ ▁▁▁▁▁▁▂▂▂▂▂▂▂▂▂▂▂▂▃▃▃▃▃▃▃▃▃▃▃▄▄▄▄▄▄▄▄▄▄▅▅▅▅▅▅▅▅▅▅▅ │ │ S2 ▋░░░░░░░░░░░   5% 866/16k P617 D61.7 │
 │ ██████████████████████████████████████████████████ │ │                                         │
 ╰────────────────────────────────────────────────────╯ ╰─────────────────────────────────────────╯

 ╭─ RECENT REQUESTS ────────────────────────────────────────────────────── newest first · 2 reqs ─╮
 │   TIME      STATUS      PROMPT  CACHED  PREFILL  OUTPUT   DECODE    TTFT    TOOK               │
 │ ▸ 06:58:08  Done           866     128      324   3,859      176   549ms   22.4s               │
 │   06:58:06  Max tok x2     512       0      410   1,024      120   300ms   8.20s               │
 │                                                                                                │
 │                                                                                                │
 │                                                                                                │
 │                                                                                                │
 │ SINCE 06:57  read 866 prompt @ 324 tok/s (128 cached)  ·  wrote 19,296 out @ 176 tok/s         │
 ╰────────────────────────────────────────────────────────────────────────────────────────────────╯
  q quit  ·  ↑↓/tab route  ·  space freeze  ·  r refresh  ·  ? help         read-only  ·  0.5s poll
```

## 显示内容

- **路线栏**：通过 `run-logs/*.pid` 和 `start-manager.state` 发现的全部运行中
  Launcher 路线。每个标签显示实时 decode（`↓`）与 prefill（`↑`）吞吐；多条路线
  还会显示合计值，当前选中的路线高亮显示。
- **吞吐面板**：带动效的 decode tok/s，以及最近 60 个采样点的填充式多行 decode（`↓`）
  与 prefill（`↑`）波形，各自标注当前值和峰值 tok/s（窄布局回退为紧凑 sparkline）。
- **引擎面板**：Running/Waiting、KV cache 使用率、Prefix cache 命中率、复用 token 与
  前缀命中/查询计数、缓存几何（块数、块大小、dtype、前缀缓存开关）、requests/s、
  已完成请求数、TTFT、ITL、平均 prompt/generation token 数、并行布局、启动模式和
  日志文件。高度允许时还显示 **Slots**（`S1`、`S2`…）及各槽位上下文进度条和
  prefill/decode 速度；槽位容量跟随 `MAX_NUM_SEQS`，活跃槽位跟随服务 running 请求数。
- **最近请求**：按最新在前显示已完成请求（或计数器差值活动窗口），包括时间、
  结束状态、输入/复用 token 数、prefill tok/s、输出 token 数、decode tok/s、
  TTFT 和总耗时，并在底部显示自指标起点以来的累计行（加权 prefill/decode
  速度）。vLLM 的 Prometheus 端点只暴露聚合计数器/直方图，不提供逐请求轨迹，
  因此这些行由两次轮询之间的计数器差值重建；同一轮询内完成的多个请求会合并为
  一行并显示 `xN` 计数与平均值。日志回退模式没有逐请求行。
- **服务状态**：连接中、实时、日志回退、统计已关闭、metrics 不可达，以及没有
  运行服务时的空状态。

监控台默认每 0.5 秒拉取一次 `/metrics`，以 12 FPS 刷新画面。终端尺寸变化会自动
重排：宽终端使用双栏布局，窄终端改为纵向堆叠。遵守 `NO_COLOR`，颜色从
truecolor 回退到 256 色时会在 xterm-256 色立方与灰阶渐变中取最接近的颜色（避免深色
主题变成灰色底）；非 UTF-8 终端自动切换为 ASCII 字符集。

实时 prefill 吞吐优先读取运行时的 `vllm:prefill_computed_tokens` 计数器：它按每个
引擎步进调度的 prompt 预填充 token 数递增（不含前缀缓存命中的 prompt token 与 decode
token；抢占后重新计算的 prompt token 会再次计入），因此长 prompt 在预填充过程中即可
看到实时 prefill 速度。运行时不提供该指标时回退到 `vllm:prompt_tokens`（该计数在
请求产生首个 token 时才更新）。

## 启用实时统计

监控台从 `http://127.0.0.1:<port>/metrics` 读取 vLLM 的 Prometheus 指标。只有
开启引擎统计日志时，vLLM 才会暴露这些指标。Launcher 默认开启实时指标
（`LIVE_METRICS=1`），新启动的路线会暴露 `/metrics`；以 `LIVE_METRICS=0`
（或已弃用的 `DISABLE_LOG_STATS=1`）启动的服务会显示 **METRICS OFF** 和提示。
旧 `MODE` 值作为兼容预设映射到显式字段，显式字段优先。

需要查看实时监控时，请在启动服务时开启统计：

```bash
# 非交互启动：显式传入 Launcher 参数
./launcher.sh --profile ... --set LIVE_METRICS=1 ...
```

`LIVE_METRICS=1` 为默认值；设置 `LIVE_METRICS=0` 或 `--no-live-metrics` 会传入
`--disable-log-stats`。已弃用的 `DISABLE_LOG_STATS=0|1` 别名仍可读取，但与
`LIVE_METRICS` 冲突会立即报错。当 `/metrics` 无法访问时，监控台还会尝试从服务
日志的 vLLM 吞吐统计行回退读取；如果统计日志也被关闭，则两个来源都不存在。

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
