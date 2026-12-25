# Launcher Console

The Launcher Console is the full-screen, mouse-aware interactive Launcher. It
shares the Launcher state file, route profiles and non-interactive startup path
with the classic numbered menu, so every configuration you edit here is also
visible to `./launcher.sh --print-config` and `--set`.

Run it from the repository root:

```bash
./launcher.sh                 # interactive TTY: console by default
./launcher.sh --console       # force the console (also --tui)
./launcher.sh --classic       # numbered classic menu
./launcher.sh --monitor       # read-only CLI monitor
```

Arguments after `--console` are forwarded to the console:

```bash
./launcher.sh --console --lang zh --page chat
./launcher.sh --console --snapshot --width 110 --height 32 --page home
./launcher.sh --console --theme mint --fps 20
```

`--snapshot` renders one deterministic frame and exits; it needs no TTY and is
handy for screenshots, smoke checks and documentation. Other CLI options:
`--root`, `--log-dir`, `--state-file`, `--profile-dir`, `--template-dir`,
`--ui-state`, `--color auto|always|never`, `--theme` (any of `aurora`, `mint`,
`ember`, `nord`, `tokyo`, `gruvbox`, `rose`, `ocean`, `amber`), and `--page
home|models|profiles|topology|settings|monitor|chat|instances|cache|update`.
Environment overrides: `LAUNCHER_UI_LANG=en|zh`,
`LAUNCHER_UI_STATE=<json>`, `LAUNCHER_CONSOLE_PYTHON=<python>`,
`LAUNCHER_CLASSIC=1`, `LAUNCHER_INSTANCE_FILE=<json>`,
`LAUNCHER_JIT_CACHE_DIR=<dir>`, `LAUNCHER_JIT_META_FILE=<json>`.

Only the Python standard library is required. The console works with the
project `.venv` or system Python 3 and falls back to ASCII glyphs on non-UTF-8
terminals. It needs at least a `72 × 18` terminal cell area.

## Interaction model

- **Mouse**: click sidebar pages, instance cards, cards, buttons, chips, list
  rows, filters and chat panes. The wheel scrolls lists, previews, monitor
  samples, help, update logs and chat message panes. Double-click a model folder
  to use it, a normal folder to enter it, or a route profile to apply it.
- **Keyboard-only workflow**: every mouse interaction also has a keyboard route.
  `1`–`9` open pages 1–9 (`Home`, `Models`, `Profiles`, `Topology`, `Settings`,
  `Monitor`, `Chat`, `Instances`, `JIT Cache`), `0` opens `Update`; `Tab` /
  `Shift-Tab` switch pages; `L` switches Chinese/English; `F2` cycles all nine
  color themes (`T` does the same outside the Instances page, where `T`/`P`
  restarts the active instance); `F3`/`F4` cycle the active instance from any
  page; `?` or `F1` opens help; `Ctrl+C` exits immediately; `Esc` leaves text
  input or closes a dialog. `q` quits when no text field is active. List rows,
  tabs and chips use arrows/`PgUp`/`PgDn`/`Enter`, filters use `/`, buttons use
  their letter shortcut (shown in the footer/help), and dialogs use
  arrows/`Tab`/`Enter`/`Esc` or digit shortcuts.
- **Editing**: `Enter` confirms/sends; `Esc` cancels/leaves input; `Ctrl+U`
  clears a field; `Ctrl+J` inserts a newline in chat; bracketed paste and UTF-8
  text (including Chinese) work in every input.
- **Dialogs**: input, choice, confirm, message and launch log dialogs dim the
  page behind them and support both mouse and keyboard. Message buttons can be
  selected with `←/→`/`Tab` or digits `1`–`9` and confirmed with `Enter`;
  confirm dialogs accept `Enter`/`Esc` or `y`/`n`.

The UI language defaults to the saved preference, then `LAUNCHER_UI_LANG`, then
the system locale (`auto`). Language, theme, thought preview line count, chat
preferences, recent model folders and auto-launch preferences are stored in
`~/.config/vllm-2080ti/launcher-console.json` (or under `$XDG_CONFIG_HOME`).

## Pages

### Home

Overview of readiness, running service and launch actions, plus a clickable
configuration summary (target/draft model, profile, topology, runtime).

- `S` starts the service, `X` stops it, `C` opens Chat, `M` opens Monitor,
  `V` toggles live metrics, and `R` refreshes GPUs.
- Arrow keys move the focused action; `Enter` or `Space` activates it.
- Starting while a service is already running asks for confirmation, then stops
  the old service and launches the new one in the background.
- Launch runs `launcher.sh --non-interactive` in a background thread. A live log
  dialog streams launcher output. `Esc` hides the dialog while launch continues;
  the Home hero button reopens it. On success the console discovers the service
  through the existing monitor bridge and can switch straight to Chat.
- Starting requires a valid target model directory and GPU/DP/TP/PP topology.
  Missing pieces open a short dialog with a shortcut to the right page.
- **Live metrics** (`DISABLE_LOG_STATS=0`): on by default in the console so
  monitor and chat speed indicators have data. Toggle it off in Home, Settings
  or Appearance when you need the published benchmark route unchanged
  (`DISABLE_LOG_STATS=1`).

### Models

A read-only checkpoint browser replacing long path typing.

- Starts from the current target/draft parent, `run-logs/model-*-history`, or a
  conventional `~/models` / `workspace/models` folder.
- Breadcrumb, `Up`, `Home`, `Models root`, `Recent`, manual path dialog and a
  live filter. `Target`/`Draft` switches which slot you are editing.
- Keyboard: `D` toggles target/draft, `U` or `Enter` uses the selected folder /
  current folder, `B`/`←` goes up, `H` goes home, `G` goes to the models root,
  `R` opens recent folders, `M` opens the manual path dialog, `C` clears the
  draft model, `/` focuses the filter and `X` clears it.
- Lists folders with detected checkpoints (`config.json` or `.gguf`) badged with
  detected family/quantization; the preview pane shows architecture, native
  context, checkpoint/GGUF file details.
- `Enter` enters a folder (or applies a model when the selected row is a model
  if you use the details button); toolbar `Use this folder` / details `Use as
  target` / `Use as draft` applies the selected model. Double-click uses a model
  directly, double-click enters a normal folder.
- Selecting a target updates `MODEL_DIR`, `SERVED_NAME`, `MODEL_FAMILY` and
  `QUANTIZATION`, then auto-applies the best matching route profile when
  Auto-apply matching profile is enabled.
- Model detection mirrors Launcher's family/quantization rules and remains
  read-only; Launcher still performs all validation before start.

### Profiles

Route profile browser filtered to the selected model family and quantization.

- Search filter (`/` or click), `M` toggles matching-only vs all families, `↑↓`
  select, `Enter` or double-click applies, preview scrolls with the wheel or
  `[` / `]`.
- Shows route fields, topology hint, match score and active state.
- `Save current as profile…` writes a schema-complete `.env` under
  `<profile-dir>/<family>/user/` (required route fields get safe defaults), then
  makes it active (`S`). `Clear profile` (`C`) removes profile-owned keys while
  preserving launcher-owned settings and explicit edits; `R` refreshes the
  profile list.
- Current profile and matching information is persistent in the shared state
  file.

### Topology

GPU and parallel layout picker using the DP support merged from the DP layout
work.

- Toggle GPUs in the Compute GPUs list with the mouse, focus a GPU row with
  `[` / `]` and toggle it with `G`, or edit `GPU_DEVICES` manually (`M`). `R`
  refreshes from `nvidia-smi`. The focused GPU row is highlighted separately
  from selected GPUs.
- Select `DP` (valid divisors of the selected GPU count) and a matching
  `TP × PP` layout; the invariant `DP × TP × PP = selected GPUs` is enforced.
  `D` cycles DP, `P` cycles TP/PP, arrow keys cycle DP/layout too.
- The rank layout card prints the same zero-based DP/PP/TP groups as
  `format_tp_rank_groups` in `launcher.sh`.
- `Topology recommendation` calls `tools/recommend_gpu_topology.py` (`O`),
  applies the recommended device order when valid, and keeps the current order
  with a warning if probing is unavailable.
- If `nvidia-smi` is unavailable, devices already in `GPU_DEVICES` remain
  selectable and manual entry still works.

### Settings

Category browser with clickable fields. The categories are MECE by function,
with a dedicated model-specific category at the top of the sidebar:

- **Model-specific** (top of the sidebar, highlighted with the info color and a
  `◆` marker): options that only exist for one architecture and do not belong to
  a functional group — for example Qwen4 loop/adapter/MoE top-k/calibration and
  GGUF QSA/expert/file settings. It is filtered by the selected model family;
  with no model selected it shows a “Select a model first” hint, and for a
  family without exclusive options it explains that its model-only settings stay
  in their functional groups.
- **Runtime**: mode, port, served name, scope, vLLM optimization level
  (`-O0`..`-O3`, plus default), prefill schedule interval, attention backend,
  model variant, quantization, context, GPU utilization, max sequences, max
  batched tokens, long-prefill threshold, PLE placement, Mamba cache mode,
  activation steering (toggle, vectors file/JSON, capture prefix), message type
  (`text-only`/`text+image`), YaRN and multimodal processor kwargs.
- **KV**: KV precision (including `nvfp4`, `fp8_ds_mla`, `nvfp4_ds_mla`,
  TurboQuant and int4/int8 variants), KV MiB/layout, decode context parallel
  (`DECODE_CONTEXT_PARALLEL_SIZE`, shown only for families that support it),
  prefix caching, hybrid KV manager toggle, disk KV cache directory and CPU
  staging bytes.
- **Speculative**: speculative method (`none`/`mtp`/`dflash`/`dflash2`/`dspark`),
  tokens, draft path (opens the draft model browser), draft sampling method,
  attention backend/KV precision, draft TP size, local argmax reduction and
  per-request speculative metrics.
- **Parallel**: Qwen4 layout/layer partition (validated to total 40), Muse
  layout/layer partition (validated to 52), NemoChonk layout/layer partition
  (validated to 4×40), custom all-reduce mode/disable, and decode context
  parallel sizing when supported.
- **Chat**: chat template preset/file, reasoning mode/parser, auto tool choice,
  tool call parser/plugin, strict tool calling, prompt token details, default
  template kwargs and multimodal image limit.
- **Service**: startup timeout, smoke test skip, eager/no-async/NVML/CUDA
  toggles, long-context allowance, log stats, API allowed origins, compilation
  and additional config JSON, multimodal limit JSON, CUDA device order, profile
  and template directories.
- **Appearance**: language, theme, thought preview lines, auto-match profiles,
  auto-open chat after launch, live metrics (`DISABLE_LOG_STATS`).
- **Advanced (all keys)**: every current state/profile key, with booleans
  toggled directly and other values edited as text.

Model-only settings that belong to a functional group (for example
`NEMO_KV_GPU_MIB` in **KV**, or `QWEN4_PARALLEL` / `MUSE_PARALLEL` in
**Parallel**) stay in that group, are sorted to the head, and get the same
special info tint, `◆ MODEL` badge and leading marker. Fields unsupported by
the selected family are hidden instead of being shown disabled.

Keyboard: `↑↓`/`PgUp`/`PgDn` move fields, `←→` switch categories, `Enter` or
`Space` edits, and the mouse wheel scrolls. The left sidebar marks
functional groups that currently contain model-specific fields with a `◆`.
- Toggles apply immediately. Choices open a dialog (with a **Custom…** option for
  free-form values). Integer/decimal inputs validate before saving. Every change
  is saved to the shared Launcher state file; path directories and launcher
  configuration keys (including newer keys such as `ACTIVATION_STEERING_*` and
  `QWEN4_*` when present in the state/profile) are passed via `--set` to the
  non-interactive start path.

### Monitor

The console monitor reads `MonitorController` (the same `/metrics` and log
fallback used by the standalone monitor) and adds mouse interaction:

- Route chips, large decode/prefill numbers, status pulse, request/KV/prefix/
  latency telemetry, 60-second prefill/decode sparklines, KV/prefix bars,
  newest-first recent samples, and engine/log details.
- `←`/`→` switch routes, `Space`/`F` freezes/resumes, `R` refreshes, mouse
  clicks and wheel work. `↑↓`/`PgUp`/`PgDn` scroll recent samples and `C` opens
  Chat. Freeze keeps the last sample on screen while polling pauses.
- Missing metrics show `METRICS OFF` / `STATS OFF` hints with the log fallback
  when available; `--monitor` and `--monitor-once` remain available unchanged.

### Chat

A multi-window chatbot designed for the Launcher's concurrency setting.

- The number of chat windows follows `MAX_NUM_SEQS` from the current profile or
  state (clamped to 1–12; set it in Settings/Runtime or a profile). Each window
  keeps independent history, input buffer, folding state, scrolling and stats.
- **Top strip** shows overall service prefill/decode throughput from `/metrics`
  (with live/frozen status and KV/prefix/request telemetry), active slot count,
  and a per-slot chip strip showing each window's decode (`↓`) and prefill (`↑`)
  speed.
- **Each pane** shows its own phase (`Connecting`/`Prefilling`/`Streaming`/
  `Done`/`Cancelled`/`Error`), current decode tok/s, estimated prefill tok/s,
  TTFT, token count and a `Send`/`Stop` button (`Clear` in wide panes; the top
  strip also has `Clear`, `Expand all`, `Collapse all`).
- Requests use the OpenAI-compatible `POST /v1/chat/completions` streaming API
  (`stream: true`, `stream_options.include_usage=true`). The model field uses
  `SERVED_NAME`/route display name. `Enter` sends, `Ctrl+J` inserts a newline,
  `Tab`/`Shift-Tab` or `←`/`→` switches windows (Tab while editing moves to the
  next input; when not editing it switches the focused window), `↑↓`/`PgUp`/
  `PgDn` or the mouse wheel scrolls, `Esc` leaves input, `X` stops generation,
  `C` clears the focused window, and `A`/`Z` expand/collapse all foldable
  blocks. `[` / `]` move the block focus between foldable blocks and `Space` or
  `E` toggles the focused block; the focused block is tinted and marked `▸`.
- **Thought chains**: `reasoning_content` / `reasoning` deltas and inline
  `<think>…</think>` blocks render in a muted block. By default only the first N
  lines are shown (`Appearance → Thought preview lines`, default 4) with a
  `… K more` hint; click the header or preview to expand/collapse all lines.
- **Code and HTML**: fenced code blocks (```lang) and raw multi-line HTML
  (`<html>`, `<div>`, `<script>`, …) collapse into a compact window showing the
  label, line count and size plus two preview lines; click to expand. Ordinary
  Markdown (headings, lists, quotes, bold, inline code, links) renders with
  styled inline segments.
- Speed numbers come from `/metrics` for the service and from streamed tokens
  for each window (usage tokens are used when the server returns them). Start a
  service with live metrics enabled (default in the console) to populate the
  top service numbers.
- Chat is available once the monitor discovers the running service on its port;
  without a service the page shows a shortcut back to Home.
- With multiple instances, a selector bar appears at the top of Monitor and
  Chat; click a chip or press `F3`/`F4` to switch the active instance
  (Monitor/Chat always follow the active instance).

### Instances

Multi-instance manager for running several models side by side on the same
machine (for example two GPUs for Qwen4 and two for Muse on a six-GPU host).

- The sidebar bottom always lists instances with running/stopped dots, port,
  GPUs and model; clicking a row selects it, `+` creates a new one, and the
  bottom chips open JIT Cache / Update. `F3`/`F4` switch instances globally.
- Each instance owns its state/log directory under
  `<log-dir>/instances/<id>/` and persists its metadata in
  `launcher-instances.json` next to the console UI state (`LAUNCHER_INSTANCE_FILE`
  overrides the path). The `main` instance stores its state at the shared
  `start-manager.state` and cannot be deleted.
- The page shows the instance list, a gateway/API card (served model name, port,
  scope, local/LAN OpenAI endpoints, health, PID, GPUs and a ready `curl`
  example) and a VRAM/memory breakdown (per-GPU used/total/utilization and
  owner instances, host RAM, GPU memory budget, configured KV, process RSS and
  disk KV CPU staging).
- Keyboard: `↑↓`/`←→` select active instance, `N` new (clones the current
  configuration, auto-assigns a free port and free GPUs), `R` rename, `D`
  delete (confirm), `S` start, `X` stop, `T`/`P` restart, `F` refresh, `C`
  chat, `M` monitor.
- New instances clone the active model/profile/settings; launching checks port
  and GPU conflicts against running/launching instances before starting. The
  existing JIT cache binding runs automatically after a successful launch.

### JIT Cache

JIT cache manager keyed by SHA:

- Scans `.cache/vllm-docker-*`, `torchinductor-cache` and `triton-cache` (or
  `LAUNCHER_JIT_CACHE_DIR`) and records SHA, size, file count, component sizes,
  path, model/profile and timestamps. Metadata is stored in `jit-caches.json`
  beside the console UI state (`LAUNCHER_JIT_META_FILE` overrides).
- Click a row or use `↑↓`/`PgUp`/`PgDn` to inspect; `Enter`/double-click or `U`
  reuses its bound launch configuration (restores the full snapshot, including
  model/profile/topology/port/settings); `B` binds the active configuration to
  the selected cache; `D`/`X` deletes one bundle after confirmation; `C` clears
  all bundles after confirmation; `R` rescans. Successful launches also bind
  the launched configuration automatically (see “Cache bound to last launched
  configuration”).
- Empty directories are ignored as bundles; deletion is restricted to the
  managed cache roots.

### Update (runtime update)

Runs `./update.sh` from the console without leaving the TUI:

- Checks local/remote versions and Git state asynchronously via
  `./update.sh --check --json`, shows branch/commit/dirty/upstream/behind info
  and reports update availability or errors.
- `C` checks, `U` updates (confirm), `B` updates and rebuilds (`--build`),
  `R` rebuilds via the build flag, and `PgUp`/`PgDn` or the mouse wheel scroll
  the streamed log. The log card streams stdout/stderr lines with error/warn
  coloring and a spinner while running; toasts report success/failure.
- `./update.sh` supports `--check`, `--json`, `--yes`/`-y`, `--build`,
  `--no-build` and `--help`, preserves local caches/logs/venvs/profiles/local,
  and uses `REMOTE_RELEASE_API` (supports `file://` for offline tests) for
  archive installs. `--build` with no update rebuilds the current tree;
  non-interactive prompts accept defaults unless `--yes`/`--no-build` is given.

## State, startup and safety

- The console edits the shared `start-manager.state` (`launcher_state_version=2`)
  and never keeps a private configuration copy. Top-level topology uses
  `GPU_DEVICES`, `DP_SIZE`, `TP_SIZE`, `PP_SIZE`; route profile fields are
  overridden through `--set` only when explicitly edited.
- Launch and stop still run through `launcher.sh`: the console spawns
  `launcher.sh --non-interactive …` in a background thread, streams output to
  the launch dialog, and calls the Launcher stop helper (`stop_pid_file`) for
  the selected route. It does not invent Docker commands or bypass startup
  smoke/health checks.
- Paths (`MODEL_DIR`, `PROFILE_DIR`, `TEMPLATE_DIR`, `LOG_DIR`, `STATE_FILE`,
  `RUNTIME_ROOT`) are passed via command-line flags/environment rather than
  `--set`.
- Local state and logs remain in their existing locations; no generated files
  from the console are needed in git.
- Console-only metadata (`launcher-instances.json`, `jit-caches.json`, and the
  per-instance state/log directories) lives under the same UI state / log
  directories as the console and is intentionally git-ignored.

## Verification

```bash
bash tests/standalone_tests/launcher_console.sh
python3 tests/standalone_tests/test_launcher_console.py
bash tests/standalone_tests/launcher_cli_monitor.sh
python3 tests/standalone_tests/test_launcher_monitor.py
python3 tests/standalone_tests/launcher_interactive.py
bash tools/validate_profiles.sh
```

The console test suite covers UI primitives (wide characters, parser,
mouse/wheel/paste, text editing, colors), nine complete color themes,
state/profile/model/topology helpers, chat SSE parsing plus
cancellation/error handling, foldable thought/code/HTML rendering, bilingual
page snapshots, model/profile/settings/topology mouse and modal flows,
model-specific settings filtering/coloring, multi-instance creation/ports/
switching/lifecycle, JIT cache bind/reuse/delete/clear, update.sh check JSON /
UpdateManager streaming, keyboard-only flows (including block folding, message
dialog navigation and instance switching), live monitor + concurrent chat
against a fake vLLM endpoint, background launch success/failure, and a PTY test
for mouse navigation, language switching, help and clean Ctrl+C exit.

## Related docs

- [Launcher CLI monitor](launcher-monitor.md)
- [Interactive Launcher (classic menu)](interactive-launch.md)
- [Non-interactive launch](non-interactive-launch.md)
