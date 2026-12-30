#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

MODEL="$TMP/Test Model"
mkdir -p "$MODEL"
cat > "$MODEL/config.json" <<'JSON'
{
  "model_type": "qwen3_5",
  "architectures": ["Qwen3_5ForCausalLM"],
  "max_position_embeddings": 131072,
  "quantization_config": {"quant_method": "fp8"}
}
JSON

PROFILE="qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env"
PRESETS="$TMP/presets"
export LAUNCHER_INSTANCE_PRESET_DIR="$PRESETS"

bash -n "$ROOT/launcher.sh"

out=$(
  "$ROOT/launcher.sh" \
    --model-dir "$MODEL" \
    --profile "$PROFILE" \
    --served-name preset-test \
    --port 8123 \
    --service-scope lan \
    --gpu-devices 0,1 \
    --mode fast \
    --set REASONING_MODE=on \
    --save-instance-preset "CLI Muse"
)
grep -q "Saved instance preset 'CLI Muse'" <<<"$out"
[[ -f "$PRESETS/CLI-Muse.json" ]]

python3 - "$PRESETS/CLI-Muse.json" "$MODEL" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert payload["schema"] == "vllm-2080ti.instance-preset"
values = payload["values"]
assert values["MODEL_DIR"] == sys.argv[2]
assert values["SERVED_NAME"] == "preset-test"
assert values["PORT"] == "8123"
assert values["SERVICE_SCOPE"] == "lan"
assert values["GPU_DEVICES"] == "0,1"
assert values["REASONING_MODE"] == "on"
assert "LOG_DIR" not in values
assert "STATE_FILE" not in values
PY

list_out=$("$ROOT/launcher.sh" --list-instance-presets)
grep -q "CLI Muse" <<<"$list_out"
grep -q ":8123 (lan)" <<<"$list_out"

config_out=$("$ROOT/launcher.sh" --instance-preset "CLI Muse" --port 9333 --print-config)
grep -q "Port: *9333" <<<"$config_out"
grep -q "Scope: *lan" <<<"$config_out"
grep -q "Served name: *preset-test" <<<"$config_out"
grep -q "Spec decode: *mtp/3" <<<"$config_out"

env_out=$(PORT=9444 "$ROOT/launcher.sh" --instance-preset "CLI Muse" --print-config)
grep -q "Port: *9444" <<<"$env_out"

missing_dir="$TMP/empty-profiles"
mkdir -p "$missing_dir"
fallback_out=$(
  PROFILE_DIR="$missing_dir" "$ROOT/launcher.sh" --instance-preset "CLI Muse" --print-config 2>&1
)
grep -q "WARNING: Instance preset 'CLI Muse' references unavailable profile" <<<"$fallback_out"
grep -q "Port: *8123" <<<"$fallback_out"
grep -q "Spec decode: *mtp/3" <<<"$fallback_out"

export_out="$TMP/exported-cli.json"
"$ROOT/launcher.sh" --export-instance-preset "CLI Muse" "$export_out" >/dev/null
[[ -f "$export_out" ]]
"$ROOT/launcher.sh" --import-instance-preset "$export_out" --instance-preset-name "Imported CLI" >/dev/null
[[ -f "$PRESETS/Imported-CLI.json" ]]
"$ROOT/launcher.sh" --list-instance-presets | grep -q "Imported CLI"

# Saved presets live outside the repository by default.
XDG_CONFIG_HOME="$TMP/xdg"
export XDG_CONFIG_HOME
unset LAUNCHER_INSTANCE_PRESET_DIR
default_out=$(
  "$ROOT/launcher.sh" \
    --model-dir "$MODEL" \
    --served-name default-dir-test \
    --port 8125 \
    --gpu-devices 0 \
    --save-instance-preset "Default Dir"
)
grep -q "$XDG_CONFIG_HOME/vllm-2080ti/instance-presets/Default-Dir.json" <<<"$default_out"
[[ -f "$XDG_CONFIG_HOME/vllm-2080ti/instance-presets/Default-Dir.json" ]]
case "$XDG_CONFIG_HOME/vllm-2080ti/instance-presets" in
  "$ROOT"/*) echo "preset was created inside the repository" >&2; exit 1 ;;
esac

export LAUNCHER_INSTANCE_PRESET_DIR="$PRESETS"
"$ROOT/launcher.sh" --delete-instance-preset "Imported CLI" >/dev/null
if "$ROOT/launcher.sh" --list-instance-presets | grep -q "Imported CLI"; then
  echo "deleted preset still listed" >&2
  exit 1
fi

# Reject dangerous shell-control keys in imported preset files.
cat > "$TMP/bad.json" <<'JSON'
{"schema":"vllm-2080ti.instance-preset","version":1,"name":"bad","values":{"MODEL_DIR":"/x","LD_PRELOAD":"/tmp/evil.so"}}
JSON
if "$ROOT/launcher.sh" --import-instance-preset "$TMP/bad.json" >/dev/null 2>&1; then
  echo "unsafe preset import was accepted" >&2
  exit 1
fi

echo "launcher_instance_presets_ok"
