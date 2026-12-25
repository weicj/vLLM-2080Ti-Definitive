# Launcher CLI Monitor

`launcher.sh` includes a read-only, full-screen terminal dashboard for running
Launcher-managed vLLM routes. Open it from the interactive main menu with `M`,
or start it directly:

```bash
./launcher.sh --monitor
```

It uses only the Python standard library, so it works with either the project
virtual environment or system Python 3.10–3.14. It never starts, stops, restarts, or
changes a service; press `q` or `Esc` to return and the service keeps running.

## Preview

Schematic layout; sample values are illustrative only:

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

## What it shows

- **Route strip**: every running Launcher route, discovered from
  `run-logs/*.pid` and `start-manager.state`. Each chip shows live decode
  (`↓`) and prefill (`↑`) throughput; multiple routes also show a combined
  total. The selected route is highlighted.
- **Throughput panel**: animated decode tok/s, prefill and decode bars relative
  to their recent peaks, and a 60-second combined sparkline.
- **Engine panel**: running/waiting requests, KV-cache usage, prefix-cache hit
  rate, requests/s, completed requests, TTFT, ITL, average prompt/generation
  tokens, parallel layout, mode and log file.
- **Recent speeds**: newest-first samples with time, prefill, decode, total,
  run/wait, KV%, req/s and prefix hit. The newest row is highlighted and fades.
- **Service states**: connecting, live, log-stream fallback, metrics disabled,
  unreachable metrics, and an empty state when no service is running.

The dashboard polls `/metrics` every 0.5 s by default and repaints at 12 FPS.
Terminal size changes are handled automatically; it uses a two-column layout on
wide terminals and stacks panels on narrow ones. `NO_COLOR` is respected, and
color depth falls back from truecolor to 256 colors; non-UTF-8 terminals get an
ASCII glyph set.

## Enabling live metrics

The monitor reads vLLM Prometheus counters from
`http://127.0.0.1:<port>/metrics`. vLLM exposes those counters only when engine
statistics logging is enabled. Launcher's `fast`, `normal` and `aggressive`
modes default to `DISABLE_LOG_STATS=1` to match the published performance
routes, so an already-running service started that way shows **METRICS OFF**
with a reminder.

Start the service with statistics enabled when you want the live dashboard:

```bash
# Non-interactive: pass the launcher key explicitly
./launcher.sh --profile ... --set DISABLE_LOG_STATS=0 ...
```

or set `DISABLE_LOG_STATS=0` in the environment, or toggle **Disable log stats**
off in the interactive runtime parameters before starting. The monitor also
falls back to vLLM's throughput lines in the service log when `/metrics` is not
readable; if statistics logging is disabled, neither source exists.

The monitor does not change Launcher's default runtime parameters or benchmark
routes.

## Keys

| Key | Action |
| --- | --- |
| `q`, `Esc`, `Ctrl+C` | Quit to Launcher; the service keeps running |
| `↑` / `↓` / `Tab` | Switch route |
| `1`..`9` | Jump to route |
| `Space` | Freeze / resume live polling |
| `r` | Refresh immediately |
| `?` | Toggle the in-screen help |

## Commands and options

```bash
# Interactive dashboard
./launcher.sh --monitor

# One snapshot (plain text when stdout is not a TTY)
./launcher.sh --monitor-once

# Poll interval (seconds)
LAUNCHER_MONITOR_INTERVAL=1 ./launcher.sh --monitor

# Direct tool options, e.g. deterministic snapshots for logs/docs
python3 tools/launcher_monitor.py --once --plain --width 100 --height 30
python3 tools/launcher_monitor.py --help
```

For the full-screen interactive Launcher with model/profile browsers, topology
selection, concurrent chat and an embedded monitor page, see the
[Launcher console](launcher-console.md). `--monitor` remains the lightweight
read-only monitor.

`tools/launcher_monitor.py` accepts `--log-dir`, `--state-file`, `--interval`,
`--fps`, `--once`, `--plain`, `--color auto|always|never`, `--width` and
`--height`. `--width` and `--height` apply to snapshots (`--once` or non-TTY
output). The Launcher wrapper fixes `--log-dir` and `--state-file` to the active
Launcher paths.
