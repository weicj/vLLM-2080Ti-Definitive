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

## What it shows

- **Route strip**: every running Launcher route, discovered from
  `run-logs/*.pid` and `start-manager.state`. Each chip shows live decode
  (`↓`) and prefill (`↑`) throughput; multiple routes also show a combined
  total. The selected route is highlighted.
- **Throughput panel**: animated decode tok/s plus filled multi-row decode
  (`↓`) and prefill (`↑`) waveforms over the last 60 samples, each labelled with
  its current and peak tok/s (narrow layouts fall back to a compact sparkline).
- **Engine panel**: running/waiting requests, KV-cache usage, prefix-cache hit
  rate, cached-token and prefix-hit/query counters, cache geometry (blocks,
  block size, dtype, prefix-cache state), requests/s, completed requests, TTFT,
  ITL, average prompt/generation tokens, parallel layout, mode and log file.
  When height permits it also shows **Slots** (`S1`, `S2`, …) with per-slot
  context-size progress bars and prefill/decode tok/s; slot capacity follows
  `MAX_NUM_SEQS` and active slots follow the server's running request count.
- **Recent requests**: newest-first completed requests (or counter-delta
  activity windows) with time, finish status, prompt/cached tokens, prefill
  tok/s, output tokens, decode tok/s, TTFT and total duration, plus a footer
  totals line with weighted prefill/decode speeds since metrics start.
  vLLM's Prometheus endpoint only exposes aggregate counters/histograms, not
  per-request traces, so rows are reconstructed from counter deltas between
  polls; requests finishing in the same poll are grouped with an `xN` count
  and averaged values. The log-stream fallback has no per-request rows.
- **Service states**: connecting, live, log-stream fallback, metrics disabled,
  unreachable metrics, and an empty state when no service is running.

The dashboard polls `/metrics` every 0.5 s by default and repaints at 12 FPS.
Terminal size changes are handled automatically; it uses a two-column layout on
wide terminals and stacks panels on narrow ones. `NO_COLOR` is respected, and
color depth falls back from truecolor to 256 colors using the nearest xterm-256
cube/grayscale-ramp color (so dark custom themes stay dark); non-UTF-8 terminals
get an ASCII glyph set.

Live prefill throughput prefers the runtime's `vllm:prefill_computed_tokens`
counter, which advances on every engine step by the prompt tokens scheduled for
prefill compute (cached prompt tokens and decode tokens are excluded, and
recomputed prompt tokens after preemption are counted again), so long prompts
show prefill speed while they are still prefilling. On runtimes without that
metric the monitor falls back to `vllm:prompt_tokens` (which updates when the
request emits its first token).

## Enabling live metrics

The monitor reads vLLM Prometheus counters from
`http://127.0.0.1:<port>/metrics`. vLLM exposes those counters only when engine
statistics logging is enabled. Launcher enables live metrics by default
(`LIVE_METRICS=1`), so newly started routes expose `/metrics`; a service started
with `LIVE_METRICS=0` (or the deprecated `DISABLE_LOG_STATS=1`) shows
**METRICS OFF** with a reminder. Legacy `MODE` values are compatibility presets
mapped onto the explicit fields; explicit fields win.

Start the service with statistics enabled when you want the live dashboard:

```bash
# Non-interactive: pass the launcher key explicitly
./launcher.sh --profile ... --set LIVE_METRICS=1 ...
```

`LIVE_METRICS=1` is the default; set `LIVE_METRICS=0` or
`--no-live-metrics` to pass `--disable-log-stats`. The deprecated
`DISABLE_LOG_STATS=0|1` alias is still read but conflicts with `LIVE_METRICS`
fail fast. The monitor also falls back to vLLM's throughput lines in the
service log when `/metrics` is not readable; if statistics logging is disabled,
neither source exists.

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
