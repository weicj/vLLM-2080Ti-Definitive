#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

bash -n "$ROOT/launcher.sh"
python3 -m py_compile \
  "$ROOT/tools/launcher_ui.py" \
  "$ROOT/tools/launcher_console_data.py" \
  "$ROOT/tools/launcher_console.py" \
  "$ROOT/tools/launcher_console_pages.py"

if command -v setsid >/dev/null 2>&1; then
  help_out=$(setsid "$ROOT/launcher.sh" --help </dev/null 2>&1)
else
  help_out=$(timeout 5 "$ROOT/launcher.sh" --help </dev/null 2>&1 || true)
fi
grep -q -- '--console' <<<"$help_out"
grep -q -- '--classic' <<<"$help_out"
grep -q 'M. Live monitor' <<<"$help_out"

bash -c '
  set -euo pipefail
  source "$1/launcher.sh"
  init_config_registry
  parse_launcher_args --console --page chat --lang zh
  [[ "$CONSOLE_MODE" == 1 ]]
  [[ "${CONSOLE_ARGS[*]}" == "--page chat --lang zh" ]]
  CONSOLE_MODE=0
  CONSOLE_ARGS=()
  LAUNCHER_CLASSIC=0
  parse_launcher_args --classic
  [[ "$LAUNCHER_CLASSIC" == 1 ]]
' _ "$ROOT"

mkdir -p "$TMP/logs"
snapshot=$(
  LAUNCHER_CONSOLE_GPU_SPEC="0:RTX 2080 Ti:11264:512:cap=7.5,1:RTX 2080 Ti:11264:256:cap=7.5" \
  LAUNCHER_UI_STATE="$TMP/ui.json" \
  LOG_DIR="$TMP/logs" \
  STATE_FILE="$TMP/logs/start-manager.state" \
  "$ROOT/launcher.sh" --console --snapshot --width 100 --height 28 --lang zh --page home 2>&1
)
grep -q '启动总览' <<<"$snapshot"
grep -q 'TOPOLOGY\|并行拓扑\|模型' <<<"$snapshot"

profile_snapshot=$(
  LAUNCHER_CONSOLE_GPU_SPEC="0:RTX 2080 Ti:11264:512:cap=7.5,1:RTX 2080 Ti:11264:256:cap=7.5" \
  LAUNCHER_UI_STATE="$TMP/ui.json" \
  LOG_DIR="$TMP/logs" \
  STATE_FILE="$TMP/logs/start-manager.state" \
  "$ROOT/launcher.sh" --console --snapshot --width 100 --height 28 --lang en --page topology 2>&1
)
grep -q 'Data parallel (DP)' <<<"$profile_snapshot"
grep -q 'DP1' <<<"$profile_snapshot"

echo "launcher_console_ok"
