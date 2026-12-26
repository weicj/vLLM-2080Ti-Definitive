#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

bash -n "$ROOT/launcher.sh"
bash -n "$ROOT/tools/validate_profiles.sh"
python3 -m py_compile "$ROOT/tools/launcher_monitor.py"

if command -v setsid >/dev/null 2>&1; then
  help_out=$(setsid "$ROOT/launcher.sh" --help </dev/null 2>&1)
else
  help_out=$(timeout 5 "$ROOT/launcher.sh" --help </dev/null 2>&1 || true)
fi
grep -q 'M. Live monitor' <<<"$help_out"
grep -q -- '--monitor' <<<"$help_out"

snapshot=$(LOG_DIR="$TMP" "$ROOT/launcher.sh" --monitor-once </dev/null 2>&1)
grep -q 'LIVE MONITOR' <<<"$snapshot"
grep -q 'No managed service is running' <<<"$snapshot"

bash -c '
  set -euo pipefail
  source "$1/launcher.sh"
  init_config_registry
  parse_launcher_args --monitor-once
  [[ "$MONITOR_MODE" == 1 && "$MONITOR_ONCE" == 1 ]]
  [[ "$(main_menu_item_text 10)" == "M. Live monitor" ]]
  MONITOR_ONCE=0
  parse_launcher_args --monitor
  [[ "$MONITOR_MODE" == 1 && "$MONITOR_ONCE" == 0 ]]
' _ "$ROOT"

echo "launcher_cli_monitor_ok"
