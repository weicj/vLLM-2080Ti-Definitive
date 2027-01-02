# Launcher Console

The Launcher Console is the full-screen, mouse-aware interactive Launcher. It
shares the Launcher state file, route profiles and non-interactive startup path
with the classic numbered menu, so every configuration you edit here is also
visible to `./launcher.sh --print-config` and `--set`.

![Launcher Console home workspace](assets/launcher-console-home.png)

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
`--ui-state`, `--color auto|always|never`, `--theme` (any of `dark`, `aurora`,
`mint`, `ember`, `nord`, `tokyo`, `gruvbox`, `rose`, `ocean`, `amber`, `tty`),
and `--page
home|models|profiles|topology|settings|monitor|chat|benchmark|system`. The legacy
`instances`, `cache` and `update` values are still accepted as deep links
(`cache` opens System → JIT Cache; `update` opens System → Update).
`dark` is the default theme; `tty` uses the basic 16-color ANSI palette with
plain SGR codes (no truecolor or 256-color escapes) for minimal terminals.
Environment overrides: `LAUNCHER_UI_LANG=en|zh`,
`LAUNCHER_UI_STATE=<json>`, `LAUNCHER_CONSOLE_PYTHON=<python>`,
`LAUNCHER_CLASSIC=1`, `LAUNCHER_INSTANCE_FILE=<json>`,
`LAUNCHER_JIT_CACHE_DIR=<dir>`, `LAUNCHER_JIT_META_FILE=<json>`,
`LAUNCHER_CHAT_SAVE_DIR=<dir>`.
Path choices made in System → Runtime & paths are remembered in the console
UI state (`paths`) and restored on later launches; `LAUNCHER_JIT_CACHE_DIR`
also sets the runtime cache root used by the Docker wrapper.

Only the Python standard library is required. The console works with the
project `.venv` or system Python 3 and falls back to ASCII glyphs on non-UTF-8
terminals. It needs at least a `72 × 18` terminal cell area.

## Interaction model

- **Mouse**: click sidebar pages, instance rows, cards, buttons, chips, list
  rows, filters and chat panes. The wheel scrolls lists, previews, monitor
  request tables, help, update logs and chat message panes. Double-click a model folder
  to use it, a normal folder to enter it, or a route profile to apply it.
- **Keyboard-only workflow**: every mouse interaction also has a keyboard route.
  `1`–`9` open the workspace pages (`Home`, `Models`, `GPU`, `Profiles`,
  `Settings`, `Monitor`, `Chat`, `Benchmark`, `System`), `8` opens Benchmark,
  `9` opens System, and `0` opens
  System → Update; `Tab` /
  `Shift-Tab` switch pages; `L` switches Chinese/English; `F2` cycles all eleven
  color themes (`T` does the same outside the Instances page, where `T`/`P`
  restarts the active instance); `F3`/`F4` switch the active instance from any
  page (as do the sidebar instance rows); `?` or `F1` opens help; `Ctrl+C`
  or `q` (when no text field is active) opens a quit confirmation: `Enter`/`y`
  exits and `Esc`/`n` cancels while leaving a running service untouched.
  `Esc` always returns to the parent menu level
  (input → content → category → sidebar) or closes a dialog. Inside the chat
  input, `←`/`→` keep moving the text cursor while editing. List rows, tabs
  and chips use arrows/`PgUp`/`PgDn`/
  `Enter`, filters use `/`, buttons use their letter shortcut (shown in the
  footer/help), and dialogs use arrows/`Tab`/`Enter`/`Esc` or digit shortcuts.
  Only one pane shows a selection highlight at a time. In Settings and System,
  `←` and `Esc` move one level up (`content → category → sidebar navigation`)
  and `→` moves one level down (`sidebar → category → content`); `↑↓` moves inside the
  focused pane, and `Enter`/`Space` opens the focused item.
- **Editing**: `Enter` confirms/sends; `Esc` cancels/leaves input; `Ctrl+U`
  clears a field; `Ctrl+J` inserts a newline in chat; bracketed paste and UTF-8
  text (including Chinese) work in every input.
- **Dialogs**: input, choice, confirm, message, release-notes and launch log
  dialogs dim the page behind them and support both mouse and keyboard. Benchmark
  result charts use `y`/`Enter` to save the text report and `n`/`Esc` to close.
  Message
  and release-notes buttons can be selected with `←/→`/`Tab` or digits `1`–`9`
  and confirmed with `Enter`; release notes scroll with `↑↓`/`PgUp`/`PgDn` or
  the wheel; launch logs scroll with `↑↓`/`PgUp`/`PgDn`/`Home`/`End`, the
  wheel, or a draggable scrollbar (all visible scrollbars can be dragged with
  the mouse); confirm dialogs accept `Enter`/`Esc` or `y`/`n`.

The UI language defaults to the saved preference, then `LAUNCHER_UI_LANG`, then
the system locale (`auto`). Language, theme, thought preview line count, chat
preferences, recent model folders and auto-launch preferences are stored in
`~/.config/vllm-2080ti/launcher-console.json` (or under `$XDG_CONFIG_HOME`).

## Pages

### Home

Overview of readiness, running service and launch actions, plus a clickable
configuration summary (target/draft model, profile, topology, runtime).

- `Q` opens the quit confirmation, `C` opens Chat, `M` opens Monitor, `V`
  toggles live metrics, and `R` refreshes GPUs. The footer lists these
  shortcuts including `Q quit` on the same row.
- Starting, stopping and restarting the service deliberately have no
  single-key shortcuts: use the on-screen action buttons (or focus one with
  the arrow keys and press `Enter`/`Space`).
- Arrow keys move the focused action; `Enter` or `Space` activates it.
- Starting while a service is already running asks for confirmation, then stops
  the old service and launches the new one in the background.
- Launch runs `launcher.sh --non-interactive` in a background thread. A live log
  dialog streams launcher output. `Esc` hides the dialog while launch continues;
  the Home hero button reopens it. While startup is still running, the dialog
  offers **Cancel launch** (and the `X` shortcut): the console terminates the
  launcher process group, stops any PID/container files created by that launch
  through the Launcher stop helper, keeps the log visible, and marks the launch
  as cancelled (`rc 130`, or `131` if cleanup could not stop everything). On
  success the console discovers the service
  through the existing monitor bridge and can switch straight to Chat.
- Starting requires a valid target model directory and GPU/DP/TP/PP topology.
  Missing pieces open a short dialog with a shortcut to the right page.
- **Runtime image build**: when `build.sh` is present, the console inspects the
  active Docker runtime image (`VLLM_DOCKER_IMAGE`, or the NemoChonk image for
  that family) in the background. Home → Readiness shows whether the image is
  present. On the first interactive open with a missing image, the console
  offers **Build image** / **Later** (it never starts a build without
  confirmation). Home replaces **Start service** with **Build image** until the
  image exists; pressing Start while it is still missing opens the same prompt.
  The build runs `./build.sh` (or `./build.sh --with-nemochonk` for NemoChonk)
  in a background thread with a scrollable log dialog: `X` cancels the build,
  `Esc` hides the dialog, and a successful build offers **Start service**.
- **Live metrics** (`DISABLE_LOG_STATS=0`): on by default in the console so
  monitor and chat speed indicators have data. Toggle it off in Home or
  Settings → Service when you need the published benchmark route unchanged
  (`DISABLE_LOG_STATS=1`).
- Once a service is running, the Home hero and **Service** card show the
  allocated KV-cache token total parsed from the startup log or live metrics.
  When available they also include the maximum concurrency at the configured
  context, block count × block size, KV dtype and prefix-cache state.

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
- Selecting a target updates `MODEL_DIR` and `SERVED_NAME` and derives
  `MODEL_FAMILY`, `MODEL_VARIANT`, and `QUANTIZATION` from the checkpoint
  (`config.json`/GGUF metadata). Saved Profiles describe context/route settings
  and omit derived metadata; legacy Profile metadata does not override the
  selected checkpoint. When Auto-apply matching profile is enabled, the console
  recommends and applies the best matching route Profile; a mismatched Profile
  can still be applied as a context reference.
- Directory settings such as **Disk KV cache directory** (System → Runtime &
  paths, also editable under Settings → Cache) and the **Profile**,
  **Template**, **Log**, **Chat export** and **JIT cache** directories
  (System → Runtime & paths) open the directory browser
  (`Select directory — <field>`): `Enter` opens the highlighted folder, `U` or
  `Use this folder` chooses the current folder, `M` opens the manual path
  dialog (missing folders are created), and `Esc` cancels back.
- File settings such as **Chat template file**, **GGUF file**, **GGUF
  multimodal projector**, **Looped Qwen4 adapter** and **Tool parser plugin**
  open the shared browser in file mode (`Select file — <field>`). It lists
  folders and files together (`▸` folders, `◆` files with size); `Enter` opens
  a folder or selects the highlighted file, `U` / `Use file` chooses it, `M`
  opens a validated manual path dialog, `/` filters, and `Esc` cancels.
- Model detection mirrors Launcher's family/quantization rules and remains
  read-only; Launcher still performs all validation before start.

### Profiles

Route profile browser filtered to the selected model family and quantization.
It opens in a directory hierarchy (folders first, then `.env` profiles) so
large profile sets stay browsable.

- In hierarchy view, `Enter`, double-click or `→` opens the highlighted folder;
  on a profile, `Enter` or double-click applies it. `←`/`Backspace`/`B` goes up
  one folder (`Esc` goes up first, then leaves the content), `G` jumps to the
  profile root, and the list header shows the current breadcrumb and item
  count. Folder previews summarize the folder and offer `Open folder`; profile
  previews show route fields, topology hint, match score and active state.
- `Show all` (`A`) flattens the browser into the ranked list of every profile
  (matching-only is cleared, the search filter still applies); the same button
  then reads `Folders` and returns to the hierarchy. In hierarchy view the
  search filter (`/` or click) and `M` matching-only keep folders that contain
  matching descendants.
- `↑↓` select, preview scrolls with the wheel or `[` / `]`.
- `Save current as profile…` writes a schema-complete `.env` under
  `<profile-dir>/<family>/user/` (required route fields get safe defaults), then
  makes it active (`S`). `Clear profile` (`C`) removes profile-owned keys while
  preserving launcher-owned settings and explicit edits; `R` refreshes the
  profile list. Switching to a profile/model of another family drops
  incompatible model-specific settings (for example `QWEN4_*`, `MUSE_*`,
  `NEMO_*`, `GGUF_*` and `DECODE_CONTEXT_PARALLEL_SIZE`) from the state and
  from future `--set` arguments, even if they were previously edited.
- `Guide` (`W`) opens a step-by-step profile wizard for the selected target
  model: concurrency (`MAX_NUM_SEQS`), speculative decoding (AR, or DFlash2 /
  DSpine2 / DSpark / MTP with their default prediction counts 7/7/7/3 and a
  draft model when needed), KV precision, multimodal input and per-image token
  budget (defaults to the model's maximum, for example 4096 on Muse), prefill
  chunk size (`MAX_BATCHED_TOKENS`, default 2048), automatic KV allocation or a
  fixed `KV_CACHE_MIB`, `GPU_UTIL` (default 0.9, must be strictly below 1.0;
  values such as 0.9999999 are accepted), single-session context (default
  262144), and automatic allocation fallback. Fallback either prefers
  concurrency (keeps `MAX_NUM_SEQS`, lowers context) or prefers context (keeps
  `MAX_MODEL_LEN`, lowers concurrency), rounding the available KV token
  capacity down conservatively first. If startup fails with GPU out of memory
  (for example during CUDA graph capture), the wizard lowers `GPU_UTIL` in
  0.02 steps (floor 0.50, up to 5 retries) and retries before applying the
  KV-capacity adjustment. The wizard starts the service
  with the generated values; if startup fails it retries the conservative
  configuration, and when the service passes it offers to save the profile
  with an editable default name such as
  `dflash2-fp8kv-2x262K-text-image.env` (context labels use decimal thousands,
  so 262144 is written as 262K).
- The **Profile guide** button sits on its own highlighted row below the
  profile actions so the wizard entry stays prominent in both English and
  Chinese.
- Current profile and matching information is persistent in the shared state
  file.

### GPU selection

The **GPU** workspace selects compute GPUs and their parallel layout (DP × TP ×
PP) using the DP support merged from the DP layout work.

- Toggle GPUs in the Compute GPUs list with the mouse, focus a GPU row with
  `[` / `]` and toggle it with `G`, or edit `GPU_DEVICES` manually (`M`).
  While this workspace or the Instances page is visible, live GPU memory and
  utilisation from `nvidia-smi` refresh in the background without blocking
  input; `R` forces an immediate refresh. The focused GPU row is highlighted
  separately from selected GPUs.
- Select `DP` (valid divisors of the selected GPU count) and a matching
  `TP × PP` layout; the invariant `DP × TP × PP = selected GPUs` is enforced.
  `D` cycles DP, `P` cycles TP/PP, arrow keys cycle DP/layout too.
- Selecting `DP > 1` for the first time shows a confirmation notice: vLLM's
  concurrency limit and KV cache capacity are per replica, so actual total
  concurrency and KV capacity scale by the replica count. Divide the target
  total concurrency by the replica count when setting the limit. Profiles
  shipped with the repository work in DP mode without manual splitting
  (actual concurrency and available KV space are multiplied by the DP count);
  use the multi-instance mode at the bottom left for service isolation. The
  notice can be suppressed with its checkbox.
- The rank layout card prints the same zero-based DP/PP/TP groups as
  `format_tp_rank_groups` in `launcher.sh`, one DP/PP group per row so PP
  groups read vertically.
- `Topology recommendation` calls `tools/recommend_gpu_topology.py` (`O`),
  applies the recommended device order when valid, and keeps the current order
  with a warning if probing is unavailable.
- If `nvidia-smi` is unavailable, devices already in `GPU_DEVICES` remain
  selectable and manual entry still works.

### Settings

Category browser with clickable fields. The categories are MECE by function;
model-specific options are the last category at the bottom of the secondary
menu and are displayed like every other category (no special highlight — the
right pane already names the selected model family):

- **Runtime**: launch mode, vLLM optimization level (`-O0`..`-O3`, plus
  default), attention backend, model variant, quantization, PLE placement,
  and model-family-gated backend preferences: SM75 prefer Humming
  (`VLLM_SM75_PREFER_HUMMING`, off selects Marlin for Qwen SM75 families) and
  DeepSeek GGUF Marlin (`DEEPSEEK_MARLIN`, DeepSeek V4.1).
- **Endpoint**: API port, served model name, service scope (`local`/`lan`) and
  allowed API origins.
- **Context & batching**: context tokens (`MAX_MODEL_LEN`), YaRN context
  scaling, GPU memory utilization, max concurrent sequences, max batched
  tokens, long-prefill threshold, prefill schedule interval, and the SM75
  indexer fast prefill limit in tokens for NemoChonk. `MAX_MODEL_LEN` and YaRN
  sit next to each other.
- **Cache**: KV precision (including `nvfp4`, `fp8_ds_mla`, `nvfp4_ds_mla`,
  TurboQuant and int4/int8 variants), KV MiB/layout, decode context parallel
  (`DECODE_CONTEXT_PARALLEL_SIZE`, shown only for families that support it),
  prefix caching (a single canonical `ENABLE_PREFIX_CACHING` toggle; legacy
  `DISABLE_PREFIX_CACHING` state is migrated instead of shown as a conflicting
  second switch), prefix retention interval, SWA next-turn prefix retention,
  hybrid KV manager toggle, Mamba cache mode, disk KV cache
  directory (opens the directory browser), CPU staging bytes, disk prefix scope
  (`auto`/`full`/`fixed:N`/`ratio:R`), auto fallback ratio and minimum shared
  tokens, and the FlashInfer full-context KV staging budget in MiB for
  NemoChonk and Muse INT4 KV. The Muse INT4 staging budget is a Launcher-level
  setting saved in Launcher state/instance presets, not in route profiles.
- **Speculative**: speculative method (`none`/`mtp`/`dflash`/`dflash2`/`dspark`),
  tokens, draft path (opens the draft model browser), draft sampling method,
  attention backend/KV precision, draft TP size, local argmax reduction,
  FlashInfer speculative `seq_lens` prefetch (`VLLM_DFLASH_PREP_SEQ_LENS`) and
  per-request speculative metrics.
- **Parallel**: Qwen4 layout/layer partition (validated to total 40), Muse
  layout/layer partition (validated to 52), NemoChonk layout/layer partition
  (validated to 4×40), custom all-reduce mode (`auto`/`off`), decode context
  parallel sizing when supported, and NCCL P2P level (`NCCL_P2P_LEVEL`). This is the only custom all-reduce control
  in the UI; a legacy `DISABLE_CUSTOM_ALL_REDUCE` state value is migrated to
  `CUSTOM_ALL_REDUCE_MODE=off` instead of being exposed as a conflicting
  second toggle.
- **Chat**: chat template preset/file, reasoning mode/parser, repetition
  penalty ([`REPETITION_PENALTY`](non-interactive-launch.md#repetition-penalty),
  enter `0` for off (default), `1` for 1.05 or a custom value such as `1.1`), auto tool choice, tool call
  parser/plugin, strict tool calling and prompt token details.
- **Multimodal**: message type (`text-only`/`text+image`), max images per
  request (`MM_IMAGE_LIMIT`), max image tokens per image (the
  `images_kwargs.max_image_tokens` value inside `MM_PROCESSOR_KWARGS`, shown for
  Muse-family models), processor kwargs JSON and limits JSON.
- **Service**: live metrics (`DISABLE_LOG_STATS`), eager/no-async toggles,
  long-context allowance, compilation and additional config JSON. Live metrics
  is a runtime service toggle, so it lives in Settings instead of System.
- **Activation steering**: steering toggle, vectors file/JSON and capture
  prefix.
- **Advanced (all keys)**: every current state/profile key compatible with the
  selected model family, with booleans toggled directly and other values
  edited as text. Model-specific keys belonging to other architectures are
  hidden, matching the functional categories. Its first row opens the custom
  `KEY=VALUE` override editor; `A` opens the same editor from any Settings
  category. Overrides are passed with `--set`, and `VLLM_*` overrides are
  forwarded into the runtime container.
- **Model-specific** (bottom of the sidebar, normal styling): options that only
  exist for one architecture and do not belong to a functional group — for
  example Qwen4 loop/adapter/MoE top-k/calibration and GGUF QSA/expert/file
  settings. It is filtered by the selected model family; with no model selected
  it shows a “Select a model first” hint, and for a family without exclusive
  options it explains that its model-only settings stay in their functional
  groups.

In the standard image, open **Settings → Chat** and choose [Thinking history](non-interactive-launch.md#thinking-history)
to control which previous assistant thoughts reach the encoder. Qwen4 MoE and
Muse-Glimmer default to `off`. Other standard-image routes default to `native`.
NemoChonk uses its separate image and does not expose this control.
With `off`, tool records remain available, the current response can still use
reasoning and matching prefixes can still be cached. See the
[continuous tool-call measurements](thinking-history-prefix-cache.md).

Model-only settings that belong to a functional group (for example
`NEMO_KV_GPU_MIB` in **KV**, or `QWEN4_PARALLEL` / `MUSE_PARALLEL` in
**Parallel**) stay in that group, are sorted to the head, and get the same
special info tint, `◆ MODEL` badge and leading marker. Fields unsupported by
the selected family are hidden instead of being shown disabled; stale values
from a previously selected family are removed when switching profiles/models.

The right pane names the selected category, and empty values show **Default**
rather than “No value set”. Keyboard: only the focused pane is highlighted.
`←` moves up (`content → category → sidebar`), `→` moves down (`sidebar →
category → content`), `↑↓`/`PgUp`/`PgDn` move fields or categories inside the
focused pane, `Enter` or `Space` edits, and the mouse wheel scrolls. Numeric
fields also expose
clickable `<` / `>` buttons and accept `-`/`+`,
`[`/`]` or `<`/`>` on the focused field (and inside the edit dialog) to step
along proportional ladders: powers of two for `MAX_MODEL_LEN`, `4×2^k` /
`3×2^k` for `MAX_BATCHED_TOKENS`, and similar ladders for batch, KV, GGUF,
speculative and timeout settings; `Enter` still opens exact input.
- Toggles apply immediately. Choices open a dialog (with a **Custom…** option for
  free-form values). Integer/decimal inputs validate before saving. Every change
  is saved to the shared Launcher state file; path directories and launcher
  configuration keys (including newer keys such as `ACTIVATION_STEERING_*` and
  `QWEN4_*` when present in the state/profile) are passed via `--set` to the
  non-interactive start path.

### Benchmark

![Launcher Console Benchmark workspace](assets/launcher-console-benchmark.png)

The **Benchmark** workspace sits between Chat and System and opens with `8`.
It runs
throughput measurements against the active service's OpenAI-compatible
endpoint. The Test setup area lists the four test sets with a checkbox on the
left; Standard, Concurrent and Real tasks are checked by default while
Long-context stability stays unchecked. Start a run with `[ Start test ]`
below the list; the Thinking, Temp and (when the service allows concurrent
streams) Concurrency controls share that same row and wrap to the next row
only on narrow terminals, with Chart and Cancel below. Checking Long-context
stability opens a warning confirmation because the full ladder can take a long
time; unchecking it needs no confirmation. Temperature is adjustable
from `0` to `2` in `0.1` steps (default `0`)
with `,`/`.` or the Temp `-`/`+` buttons. The Thinking selector follows model
capabilities: models that can disable thinking offer `off`/`on` through
`chat_template_kwargs.enable_thinking`; Muse models cannot disable thinking and
offer `reasoning_effort` levels `low`/`medium`/`high`/`xhigh` with `low` as the
minimum and default. Cycle allowed modes with `[`/`]` or the Thinking `-`/`+`
buttons. Start a service first; without an active endpoint the page explains
how to start one from Home. Measurements run in a background thread, so
switching pages does not stop the run, and each finished test is logged
immediately in the Progress & results card.
Progress logs, row labels, notes, the results modal and the saved report are
localized at render time from the active UI language, so switching languages
while a run or results modal is open updates the benchmark data immediately.

1. **Standard single-session repeat** (`/v1/completions`, repeated
   `1 2 3 4` sequence with unique prefixes): 4K/128 runs one warm-up plus three
   measured samples and reports their median; 32K/512 reports one run after
   warm-up. This matches the repository profile benchmark protocol and uses the
   selected temperature; raw completions are not changed by the chat thinking
   selector. Prefill is timed from response headers to the first token (engine
   per-request TTFT when available).
2. **Concurrent common-repeat decode**: 4Kpp/4Ktg per stream with the same
   repeated sequence at the selected temperature. It runs only when the service
   allows at least two concurrent sequences (`MAX_NUM_SEQS >= 2`); with
   `MAX_NUM_SEQS=1` the group is disabled and the row is marked skipped. The
   stream count is adjustable with `+`/`-` and clamped to
   `min(MAX_NUM_SEQS, 16)` (range 2–16). Prefill is total input throughput until
   the last stream receives its first token, timed from response headers;
   decode uses the shared decode
   window, with the chart bar showing the average per stream and the small
   annotation showing the aggregate.
3. **Real tasks**: chat completions for **Code**, **Scientific computing**,
   **English Sci-Fi** and **Chinese Novel** (Chinese prose). Prompts are built from
   realistic task context up to ~2K input tokens, output is capped at 16K
   tokens and may stop early on EOS. Requests use the selected temperature and
   ask for reasoning output (`include_reasoning=true`). Prompts require a clean
   task-native body: raw Python source code only for the code task, LaTeX math
   only for scientific computing, English prose only for the English Sci-Fi scene,
   and Chinese prose only for the Chinese Novel scene. The tasks are concrete and
   predictable for speculative decoding: an LRU cache module, an
   integration-by-parts calculation, a simple lunar maintenance robot scene, and
   a short spring-park encounter with a clear sequence of events. Each request
   uses a unique
   `cache_salt` for cache isolation, so no visible run tag is injected into
   the prompt. When thinking is
   enabled, reasoning/content deltas are timed separately: the chart bar
   reports body decode speed and the small annotation reports the
   thinking-chain speed; reasoning-token counts come from streaming
   `completion_tokens_details` when available. Prefill is timed from response
   headers to the first streamed reasoning or content token by default, and
   real tasks additionally replay the exact rendered chat prompt token IDs
   through a one-token uncached `/v1/completions` request (unique `cache_salt`)
   so chat-template, tokenization and parser setup are excluded; if the
   service returns per-request timing metrics, engine TTFT
   (`metrics.time_to_first_token_ms`) is used instead, and response-header
   timing is the fallback when replay is unavailable. This keeps real-task
   prefill speed comparable with the repeat tests. The probe records actual
   prompt/completion tokens from the stream usage. When the service reports
   speculative-decoding metrics, each real-task row records the draft
   acceptance rate and mean acceptance length: the chart annotates `accept
   N%` next to the real-task prefill value, and the report lists all four rates
   plus the mean acceptance length per row.
4. **Long-context stability**: raw `/v1/completions` requests with the repeated
   `1 2 3 4` sequence and 256-token continuations at `16K/256`, `32K/256`,
   `64K/256`, `128K/256`, `256K/256`, `512K/256` and `1M/256`, stopping at the
   service context limit (`MAX_MODEL_LEN`, or the tokenizer's `max_model_len`
   when the snapshot has no limit). When the limit falls between ladder steps
   (for example a 370K context), the last level fills the remaining context as
   `370K/256` using `context - 256` input tokens, matching the "full context"
   case. Every level uses a unique prefix at the selected temperature and
   records actual prompt/completion tokens, prefill/decode throughput, engine
   step time and full-context notes. If the context limit cannot be determined
   the group is skipped with an explicit note.

For the repeat groups, concurrent decode and long-context levels, one engine step time (the
mean interval between consecutive streamed decode chunks, calibrated by
`metrics.speculative_decoding.num_spec_steps` when available) is recorded for
each row. The chart shows it immediately to the right of prefill as `engine
N ms`, and the report includes it in the summary, result notes and per-run
4K/128 details.

Keys and buttons: `R` or `[ Start test ]` runs the checked test sets (an empty
selection shows a warning); `S`/`C`/`W`/`G` toggle Standard / Concurrent /
Real tasks / Long-context stability; checking Long-context opens the warning
confirmation (`Enter` enables, `Esc` cancels); `+`/`-` adjust the concurrent stream count,
`[`/`]` cycle thinking modes, `,`/`.` adjust temperature, `X` cancels the active
run and `V` reopens the last chart. `Esc`/`←` returns to sidebar navigation. A
failed row is recorded with its error and does not stop the remaining groups.

When the run completes, the bar-chart dialog appears top-to-bottom: each bar
represents body/content decode speed (`tok/s`), with prefill, repeat
engine-step time (`engine N ms`), real-task acceptance (`accept N%`) and, when
thinking is enabled, thinking-chain speed annotated in dim text below the bar.
Selected long-context levels additionally appear in a separate lower panel with
paired prefill and decode bars ordered left to right by input length (each
series scaled to its own peak), and their input-length labels along the bottom
axis.
The
dialog asks whether to save an overall text report:
`[ Save text report ]` (or `y`) writes
`<log-dir>/benchmark-report-YYYYMMDD-HHMMSS.md` containing CPU, memory, GPU
devices, PCIe generation/width and theoretical one-way bandwidth, the
`nvidia-smi topo -m` interconnect matrix and NVLink status, project/runtime
versions, model/profile/runtime parameters, temperature and thinking mode,
start/finish time and duration, the full result table including body and
thinking decode speeds, engine-step times, speculative draft acceptance and
mean acceptance length, long-context rows and summary (and individual 4K/128 samples), and an overall
assessment with protocol notes; `[ Close ]` (or `n`/`Esc`) closes without
writing a file.

### System (Runtime & paths, Startup & runtime, Appearance & UI, Update, JIT cache, Help, About)

Environment and maintenance tasks live in their own **System** workspace
(`9`, or `0` to jump straight to Update), separate from model-service Settings.
It has seven panels with the same category-focus navigation as Settings:

- **Runtime & paths**: console/launcher runtime paths and tool directories.
  - **Profile directory**, **Template directory**, **Log directory**,
    **Chat export directory**, **Disk KV cache directory** and **JIT cache
    directory** are editable:
    `Enter` opens the directory browser (`U`
    chooses the current folder, `M` opens the manual path dialog and can create
    missing folders). Changes are saved under `paths` in the console UI state
    and restored on the next launch.
  - Changing **Log directory** relocates the console state file and the
    per-instance log/state directories used by later launches; existing log
    files are not moved automatically.
  - Changing **JIT cache directory** updates the cache scanner and is forwarded
    to `launcher.sh` as `LAUNCHER_JIT_CACHE_DIR`, so the Docker wrapper writes
    new `vllm-docker-*`, `vllm`, `torchinductor`, `triton` and `flashinfer`
    caches under that root. Existing cache bundles are not moved automatically.
  - **Chat export directory** sets where the Chat `Save` button writes `.html`,
    `.svg` and code files. It defaults to the active instance log directory
    (`run-logs` for the main instance, matching the benchmark report save
    directory); `LAUNCHER_CHAT_SAVE_DIR` supplies an environment fallback.
    The saved value is used for new saves immediately and after restart.
  - **Runtime root**, **Tools directory** (`RUNTIME_ROOT/tools`), **State file**,
    **JIT metadata file**, **Console UI state** and **Instance registry** are
    shown read-only because they are managed by the runtime; activating a
    read-only row shows an explanatory toast.
- **Startup & runtime**: launcher/container options that do not change the model
  serving path — startup timeout (`START_TIMEOUT`), skip startup smoke test
  (`SKIP_STARTUP_SMOKE`) and CUDA device order (`CUDA_DEVICE_ORDER`).
- **Appearance & UI**: console-only preferences — language, color theme, thought
  preview lines, monitor sampling interval (default 0.5 s, custom
  `0.1`–`10` seconds), auto-apply matching profile and open chat after launch. These
  are stored in the console UI state file (`launcher-console.json`), not in
  service profiles or `start-manager.state`, so they never affect model-serving
  parameters. Theme/language shortcuts (`L`, `T`, `F2`) still work from any
  page.
- **Update (runtime update)**: runs `./update.sh` without leaving the TUI.
  - On startup the console automatically checks once for updates by default
    (`update_auto_check` in the UI state; toggle with `A` or the
    `Auto-check: ON/OFF` button, persisted across launches).
  - The default **Stable** channel checks and updates the latest official
    GitHub release. The **Dev** channel tracks the repository development branch
    (`dev` by default) even before it is released. Switch channels with the
    `Stable` / `Dev` buttons in the Update panel or `S` / `D`; the choice is
    persisted as `update_channel` in the UI state, switching triggers a check,
    and the active channel is shown in the summary and confirmation dialog.
  - Checks use `./update.sh --check --json --channel <channel>` asynchronously and show
    branch/commit/dirty/upstream/behind info plus release metadata
    (`release_name`, `release_notes`, `release_url`; text mode also prints
    `Release notes:`).
  - When a newer version is found, a **release notes** dialog opens first
    showing the release name, URL and notes. Scroll with `↑↓`/`PgUp`/`PgDn` or
    the wheel; choose `[ Later ]` or `[ Update… ]` with `←/→`/`Tab` or digits
    `1`/`2` (`Update…` is selected by default). `Update…` opens the update
    confirmation dialog; `Enter` starts, `Esc` closes.
  - `C` checks, `U` updates (confirm), `B` updates and rebuilds (`--build`),
    `R` rebuilds, `N` reopens release notes, `A` toggles startup auto-check,
    `S` selects Stable, `D` selects Dev,
    and `PgUp`/`PgDn` or the mouse wheel scroll the streamed log. The log card
    streams stdout/stderr lines with error/warn coloring and a spinner while
    running; toasts report success/failure.
  - `./update.sh` supports `--channel stable|dev` (shorthands `--stable`,
    `--dev`), `--check`, `--json`, `--yes`/`-y`, `--build`, `--no-build` and
    `--help`, preserves local caches/logs/venvs/profiles/local, and uses
    `REMOTE_RELEASE_API` (supports `file://` for offline tests) for stable
    archive installs, `REMOTE_DEV_VERSION_URL` / `REMOTE_DEV_COMMIT_API` /
    `UPDATE_DEV_REF` for the development channel, and `REMOTE_REPO` for
    archives (Git checkouts switch to the stable tag or fast-forward the
    development branch). `--build` with no update rebuilds the current tree;
    non-interactive prompts accept defaults unless `--yes`/`--no-build` is given.
- **JIT Cache**: JIT cache manager keyed by SHA. Scans
  `.cache/vllm-docker-*`, `torchinductor-cache` and `triton-cache` (or
  `LAUNCHER_JIT_CACHE_DIR`) and records SHA, size, file count, component sizes,
  path, model/profile and timestamps; metadata lives in `jit-caches.json`
  beside the console UI state (`LAUNCHER_JIT_META_FILE` overrides). Click a row
  or use `↑↓`/`PgUp`/`PgDn` to inspect; `Enter`/double-click or `U` reuses its
  bound launch configuration; `B` binds the active configuration; `D`/`X`
  deletes one bundle after confirmation; `C` clears all after confirmation; `R`
  rescans. Empty directories are ignored as bundles; deletion is restricted to
  managed cache roots. Successful launches bind the launched configuration
  automatically (see “Cache bound to last launched configuration”).
- **Help**: the complete in-console launcher operations guide, organized into
  eleven sections covering the overview, navigation and global keys, service
  lifecycle, models/profiles/GPU, Settings, Monitor, Chat, the Benchmark
  workspace, the System workspace, instances/CLI, and
  files/safety/troubleshooting. Scroll with
  `↑↓`, `PgUp`/`PgDn`, `Home`/`End`, the mouse wheel or the draggable
  scrollbar; `←`/`Esc` returns to the category list. `?` or `F1` still opens
  the compact quick-help overlay from any page.
- **About**: project identity and runtime metadata read from
  `PROJECT_RELEASE.env` and `VERSION`: project name, version/fork release,
  author (`github.com/weicj`), repository URL, Apache License 2.0, upstream
  vLLM version and commit, runtime image and identity, hardware target,
  console components, documentation list, state/runtime paths, and the
  attribution note for derivatives. Uses the same scrolling keys as Help.

### Monitor

![Simulated Launcher Console Monitor workspace with four concurrent Muse NVFP4 decodes](assets/launcher-console-monitor.png)

*Simulated preview of four concurrent Muse NVFP4 streams with illustrative speeds.*

The console monitor reads `MonitorController` (the same `/metrics` and log
fallback used by the standalone monitor) and adds mouse interaction:

- Route chips and, at wide widths, a large animated decode tok/s numeral with
  prefill, TTFT, ITL, req/s and running/waiting telemetry beside it; narrower
  widths use a compact two-line summary that selects the telemetry that fits
  instead of clipping it. Below are session totals
  (requests, prompt/cached/output tokens, start time) and a compact line with
  model, layout, mode, profile, API and PID. Engine KV-cache/prefix details
  live in the Slots & cache card below instead of being repeated here.
- **Throughput waveforms**: filled multi-row decode (`↓`) and prefill (`↑`)
  waveforms over the last 60 samples, each with its current and peak tok/s
  (llm-visuals-style block fill). The peak is the maximum observed for the
  whole current service session (it resets only when the service PID changes),
  not just the last-60s window shown by the history subtitle. Samples are resampled/stretched to the full
  inner width of the card, so the chart adapts when the terminal is resized
  instead of staying right-aligned in a fixed-width block; narrow layouts fall
  back to a compact sparkline when space is insufficient.
  Live prefill speed prefers `vllm:prefill_computed_tokens`, incremented each
  engine step by prompt tokens scheduled for prefill compute (cached prompt and
  decode tokens excluded; recomputed tokens counted again), so long prompts
  show speed before the first token; older runtimes fall back to
  `vllm:prompt_tokens`.
- **Slots & cache**: expanded per-slot rows (`S1`, `S2`, …) with context tokens
  and a progress bar (`context / MAX_MODEL_LEN`), prefixed prefill/decode
  speeds, each slot's share of the engine KV-cache pool, and prefix reuse from
  chat usage (`—` when the server does not report per-slot cached tokens). A
  compact footer summarizes engine KV-cache usage and token counts, prefix-hit
  rate/counters, cached tokens and cache geometry (`block`, dtype, prefix cache
  on/off). Concurrent chat windows on the active route feed their per-slot
  context, cache fields and p/d speeds; otherwise active slots follow the
  server's running request count and capacity follows `MAX_NUM_SEQS`.
- **Recent requests**: newest-first in-flight and completed requests with time, finish
  status, prompt/cached tokens, prefill tok/s, output tokens, decode tok/s,
  TTFT and total duration, plus a footer totals line (requests and weighted
  prefill/decode speeds since metrics start). Optional columns are dropped
  according to the available width, remaining columns expand so headers and
  values stay aligned, totals wrap across up to three lines, and a gap is
  reserved before the scrollbar. vLLM's Prometheus endpoint only
  exposes aggregate counters/histograms, not per-request traces, so completed
  rows are reconstructed from counter deltas between polls, while in-flight
  requests stay pinned at the top as `Running` / `Prefill` rows and update
  live: console chat streams use exact streamed tokens/timing, and other active
  requests are inferred from the running gauge and accumulated throughput.
  Completed requests finishing in the same poll are grouped with an `xN` count
  and averaged values, and replace their active rows. When `/metrics`
  is unavailable the table explains that per-request stats need that endpoint.
- `←`/`→` switch routes, `Space`/`F` freezes/resumes, `R` refreshes, mouse
  clicks and wheel work. `↑↓`/`PgUp`/`PgDn`, wheel and the draggable scrollbar
  scroll recent requests; `C` opens Chat. Freeze keeps the last snapshot on
  screen while polling and GPU sampling pause.
- The top-right `Fullscreen` button (or `Ctrl+F`) expands Monitor to the whole
  terminal without the sidebar/header/footer; `Exit full`, `Ctrl+F`, or `Esc`
  returns to the normal workspace. Switching pages also leaves fullscreen.
- Missing metrics show `METRICS OFF` / `STATS OFF` hints with the log fallback
  when available; `--monitor` and `--monitor-once` remain available unchanged.

### Chat

A multi-window chatbot designed for the Launcher's concurrency setting.

- The number of chat windows follows `MAX_NUM_SEQS` from the current profile or
  state (clamped to 1–32; set it in Settings/Runtime or a profile). Up to 8
  windows are expanded per page; when there are more, the page buttons (and
  moving `Tab`/`←`/`→` across a page boundary) switch pages. Each window keeps
  independent history, input buffer, folding state, scrolling and stats.
- **Top strip** shows overall service prefill/decode throughput from `/metrics`
  (with live/frozen status and KV/prefix/request telemetry), active slot count
  and, when concurrency exceeds 8, the current window range with page buttons.
- **Sampling controls** in the top card show temperature (`0`–`2` in `0.1`
  steps, default `0.7`) and the model-aware thinking mode. Toggle-capable
  models switch `chat_template_kwargs.enable_thinking` between `off` and `on`
  (default `on`); Muse/Glimmer models cannot disable thinking and use
  `reasoning_effort` levels `low`/`medium`/`high`/`xhigh` (default `low`).
  Changes are saved in the console UI state and apply to new Chat requests.
- **Each pane** shows its own phase (`Connecting`/`Prefilling`/`Streaming`/
  `Done`/`Cancelled`/`Error`), current decode tok/s, estimated prefill tok/s,
  TTFT, token count and a `Send`/`Stop` button at the right of the input row
  (`Clear` sits at the pane's top-right; the top strip has `Change prompts`,
  `Clear all`, `Expand all`, `Collapse all`. `Change prompts` reshuffles the
  visible windows' empty-state prompt candidates in one click without
  switching pages; `Clear all` clears every window and asks you to stop active
  streams first).
- **Empty windows** show up to 3 clickable short labels from 48 built-in
  frontend benchmark prompts (711 rainy-night store, sakura station, voxel
  pagoda, pelican on a bike, bottle sea, fishing harbour, floating train
  station, cloud railway bridge, glass peacock, snow globe, undersea city and
  more); each time
  you switch to Chat the prompts are randomly drawn and distributed across the
  visible windows without repeats. Clicking a candidate sends its complete
  single-file HTML prompt immediately (no extra confirmation or manual Send).
- Requests use the OpenAI-compatible `POST /v1/chat/completions` streaming API
  (`stream: true`, `stream_options.include_usage=true`, vLLM extension
  `return_token_ids=true`). Per-window decode speed counts the actual generated
  tokens in each streamed delta, so speculative decoding chunks that contain
  multiple tokens are not under-counted; servers that omit `token_ids` fall
  back to one token per visible delta. The model field uses
  `SERVED_NAME`/route display name. `Enter` sends, `Ctrl+J` inserts a newline,
  `Tab`/`Shift-Tab` or `←`/`→` switches windows (Tab while editing moves to the
  next input; when not editing it switches the focused window), `↑↓`/`PgUp`/
  `PgDn` or the mouse wheel scrolls, `Esc` leaves input, `X` stops generation,
  `C` clears the focused window, and `A`/`Z` expand/collapse all foldable
  blocks. `[` / `]` move the block focus between foldable blocks and `Space` or
  `E` toggles the focused block; the focused block is tinted and marked `▸`.
- **Thought chains**: `reasoning_content` / `reasoning` deltas and inline
  `<think>…</think>` blocks render in a muted block. By default only the latest N
  lines are shown (`System → Appearance & UI → Thought preview lines`, default 4)
  with a `… K earlier` hint, so the preview keeps scrolling while streaming;
  click the header or preview to expand/collapse all lines.
- **Code and HTML**: fenced code blocks (```lang) and raw multi-line HTML
  (`<html>`, `<div>`, `<script>`, …) collapse into a compact window showing the
  label, line count and size plus two preview lines (the latest two while the
  block is still streaming); click to expand. The block header shows
  right-aligned `Copy` and `Save` buttons once the response has finished
  generating (also `Y` to copy and `S` to save, even while collapsed; the
  buttons are hidden while the response is still streaming). `Copy` copies the
  full code/HTML content to the
  clipboard via terminal OSC 52, with local clipboard-tool fallback when
    available; `Save` writes a local `.html`/`.svg`/language-appropriate file
    under the **Chat export directory** configured in System → Runtime & paths
    (default: the active instance log directory, `run-logs` for the main
    instance and the same directory as benchmark reports;
    `$LAUNCHER_CHAT_SAVE_DIR` works as an environment fallback) and shows the
    saved path. Ordinary
  Markdown (headings, lists, quotes, bold, inline code, links) renders with
  styled inline segments.
- Speed numbers come from `/metrics` for the service and from streamed tokens
  for each window (usage tokens are used when the server returns them). Start a
  service with live metrics enabled (default in the console) to populate the
  top service numbers.
- Chat is available once the monitor discovers the running service on its port;
  without a service the page shows a shortcut back to Home.
- The top-right `Fullscreen` button (or `Ctrl+F`) expands Chat to the whole
  terminal; `Exit full`, `Ctrl+F`, or `Esc` returns to the normal workspace
  (while editing, `Esc` exits fullscreen first, then leaves the input on the
  next press).
- Monitor and Chat always follow the active instance. Switch it from the
  sidebar instance panel or with `F3`/`F4`; there is no duplicate selector bar.

### Instance details

Multi-instance support for running several models side by side on the same
machine (for example two GPUs for Qwen4 and two for Muse on a six-GPU host).
Instances are not a Workspace nav page: the bottom-left panel is the switcher,
and the header instance chip (or the `INSTANCES` header in the sidebar) opens
the details page for the active instance. The header is separated from the
instance rows; double-clicking an instance row also opens the management page.

- The sidebar bottom lists instances with running/stopped dots, port, GPUs and
  model; clicking a row switches the active instance without leaving the
  current page, double-clicking a row opens the Instances management page,
  `+` creates a new one, and `F3`/`F4` cycle instances globally.
  Update and JIT Cache both live in the System workspace (`9`, or `0` for
  Update).
- Each instance owns its state/log directory under
  `<log-dir>/instances/<id>/` and persists its metadata in
  `launcher-instances.json` next to the console UI state (`LAUNCHER_INSTANCE_FILE`
  overrides the path). The `main` instance stores its state at the shared
  `start-manager.state` and cannot be deleted.
- The compact details page shows only the active instance: a gateway/API card
  (served model name, port, scope, local/LAN OpenAI endpoints, health, PID,
  GPUs and a ready `curl` example) and an instance-scoped resource card: only
  the GPUs assigned to this instance (used/total/utilization), this instance's
  CPU share and RSS memory, GPU memory budget, configured KV and disk KV CPU
  staging. Other instances' GPUs and whole-host memory are not listed here.
- Keyboard: `N` new (clones the current configuration, auto-assigns a free port
  and free GPUs), `R` rename, `D` delete (confirm), `T`/`P` restart, `F`
  refresh, `C` chat, `M` monitor, `Q` quit (confirm); start and stop use the
  on-screen buttons. `F3`/`F4` switch instances.
- New instances clone the active model/profile/settings; launching checks port
  and GPU conflicts against running/launching instances before starting. The
  existing JIT cache binding runs automatically after a successful launch.
  Instance ports are kept unique: existing duplicates are reconciled to
  `8000`, `8001`, `8002`, … on startup, and new instances take the next free
  port in that range.
- The Instances card also has **Save preset**, **Load preset** and **Import
  preset** buttons. Presets are user-owned full-configuration snapshots saved
  outside the repository under
  `${XDG_CONFIG_HOME:-~/.config}/vllm-2080ti/instance-presets` (or the
  directory next to a custom `LAUNCHER_UI_STATE`; `LAUNCHER_INSTANCE_PRESET_DIR`
  overrides it). They include model/draft paths, served name, endpoint
  port/scope/CORS settings, GPU topology, route/profile values and global
  chat/tool/reasoning/prefix-cache defaults. Loading a preset applies it to the
  active instance configuration; if that instance is running the console asks
  for confirmation and the service must be restarted to use the new settings.
  Importing a JSON preset file stores it under its saved name and loads it
  immediately. Saving/loading uses the same JSON format and files as
  `launcher.sh --instance-preset` / `--save-instance-preset`.

## State, startup and safety

- The console edits the shared `start-manager.state` (`launcher_state_version=2`)
  and never keeps a private configuration copy. Top-level topology uses
  `GPU_DEVICES`, `DP_SIZE`, `TP_SIZE`, `PP_SIZE`; route profile fields are
  overridden through `--set` only when explicitly edited.
- Launch and stop still run through `launcher.sh`: the console spawns
  `launcher.sh --non-interactive …` in a background thread, streams output to
  the scrollable launch dialog (wheel, keyboard and draggable scrollbar), and
  calls the Launcher stop helper (`stop_pid_file`) for the selected route. It
  does not invent Docker commands or bypass startup smoke/health checks.
  Cancelling an in-flight launch kills the launch process group and stops only
  PID/container files created after that launch started; pre-existing services
  and the launch log are preserved.
- Paths (`MODEL_DIR`, `PROFILE_DIR`, `TEMPLATE_DIR`, `LOG_DIR`, `STATE_FILE`,
  `RUNTIME_ROOT`) are passed via command-line flags/environment rather than
  `--set`; the editable System paths (`PROFILE_DIR`, `TEMPLATE_DIR`, `LOG_DIR`,
  `STATE_FILE`, `JIT_CACHE_DIR`) are persisted as console overrides and
  exported to launches (`JIT_CACHE_DIR` via `LAUNCHER_JIT_CACHE_DIR`).
- Default state/log locations stay in place unless changed from System; no
  generated files from the console are needed in git.
- Console-only metadata (`launcher-instances.json`, `jit-caches.json`, and the
  per-instance state/log directories) lives under the same UI state / log
  directories as the console and is intentionally git-ignored.
- Instance presets are stored separately from repository profiles and console
  instance metadata; they are never shipped with the repository. The preset
  store is shared with the non-interactive launcher through
  `LAUNCHER_INSTANCE_PRESET_DIR` and defaults to the user config directory.

## Verification

```bash
bash tests/standalone_tests/launcher_console.sh
bash tests/standalone_tests/launcher_instance_presets.sh
python3 tests/standalone_tests/test_launcher_console.py
bash tests/standalone_tests/launcher_cli_monitor.sh
python3 tests/standalone_tests/test_launcher_monitor.py
python3 tests/standalone_tests/launcher_interactive.py
bash tools/validate_profiles.sh
```

The console test suite covers UI primitives (wide characters, parser,
mouse/wheel/paste, text editing, colors), eleven complete color themes (including
the default `dark` theme and the ANSI-only `tty` palette),
state/profile/model/topology helpers, chat SSE parsing plus
cancellation/error handling, foldable thought/code/HTML rendering, bilingual
page snapshots, model/profile/settings/topology mouse and modal flows,
model-family detection (NemoChonk, Muse/Qwen DFlash assistants),
model-specific settings filtering/coloring, multi-instance creation/ports/
switching/lifecycle, user instance-preset save/load/import and CLI round-trips,
JIT cache bind/reuse/delete/clear, update.sh stable/dev channel checks and
archive/Git updates / release notes / UpdateManager streaming, startup
auto-check and release-notes
dialogs, runtime image detection and in-console build prompt/log/cancel flow,
single-focus nav/category/content keyboard navigation, the shared
directory and file browser for path/file settings, hierarchical Profiles view
with Show all, cross-family profile switching that clears stale model-specific
keys, scrollable launch logs with keyboard/wheel and draggable scrollbar
support, launch cancellation with process-group cleanup, editable System paths
with restart persistence, System → Appearance & UI preferences, System → Help and
  About pages with scrolling, benchmark engine/report tests for all groups
  (configurable temperature, per-model thinking choices, body/thinking split,
  MAX_NUM_SEQS=1 concurrent skip, concurrent average-per-stream chart,
  long-context ceiling/full-context ladder, checkbox selection/warning and the
  lower left-to-right prefill/decode bar panel)
and the Benchmark workspace results dialog, single prefix-cache
toggle migration,
keyboard-only flows (including block folding, message dialog navigation and
instance switching), live monitor + concurrent chat
against a fake vLLM endpoint, monitor waveforms/slots/cache, whole-service
session peaks and live in-flight request rows, and 256-color theme
mapping, background launch success/failure/cancel, stable/dev update channel
selection/persistence and archive/Git channel updates, and a PTY test
for mouse navigation, language switching, help and clean Ctrl+C confirmation
exit, plus responsive monitor layout checks across terminal sizes.

## Related docs

- [Launcher CLI monitor](launcher-monitor.md)
- [Interactive Launcher (classic menu)](interactive-launch.md)
- [Non-interactive launch](non-interactive-launch.md)
