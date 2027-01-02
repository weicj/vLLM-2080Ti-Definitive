#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../launcher.sh
source "$ROOT/launcher.sh"

(
  parse_launcher_args --preflight
  [[ "${PREFLIGHT:-0}" == "1" ]]
  [[ "${NON_INTERACTIVE:-0}" == "1" ]]
  [[ "${PREFLIGHT_JSON:-0}" != "1" ]]
)

(
  parse_launcher_args --preflight-json
  [[ "${PREFLIGHT:-0}" == "1" ]]
  [[ "${PREFLIGHT_JSON:-0}" == "1" ]]
  [[ "${NON_INTERACTIVE:-0}" == "1" ]]
)

fixture_dir=$(mktemp -d)
trap 'rm -rf -- "$fixture_dir"' EXIT
mkdir -p "$fixture_dir/model" "$fixture_dir/logs" "$fixture_dir/runtime" "$fixture_dir/bin"
printf '{}\n' > "$fixture_dir/model/config.json"
cat > "$fixture_dir/bin/docker" <<'SH'
#!/bin/sh
if [ "$3" = --format ]; then
  echo "${HISTORY_SUPPORT:-1}"
fi
SH
cat > "$fixture_dir/bin/nvidia-smi" <<'SH'
#!/bin/sh
printf '0, GPU-aaaa, Tesla T10, 7.5, 16384, 16000, 0, 0\n'
printf '1, GPU-bbbb, Tesla T10, 7.5, 16384, 16000, 0, 0\n'
SH
chmod +x "$fixture_dir/bin/docker" "$fixture_dir/bin/nvidia-smi"
port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)

export PATH="$fixture_dir/bin:$PATH"
export VLLM_DOCKER_COMMAND="$fixture_dir/bin/docker"

common_args=(
  --non-interactive
  --log-dir "$fixture_dir/logs"
  --state-file "$fixture_dir/logs/state"
  --runtime-root "$fixture_dir/runtime"
  --model-dir "$fixture_dir/model"
  --profile muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env
  --gpu-devices 0,1
  --port "$port"
)

cd "$ROOT"
json_report=$(./launcher.sh --preflight-json "${common_args[@]}")
python3 - "$json_report" <<'PY'
import json
import sys

report = json.loads(sys.argv[1])
assert report["tool"] == "launcher_preflight", report
assert report["ok"] is True, report
assert report["summary"]["fail"] == 0, report
checks = {item["id"]: item for item in report["checks"]}
assert checks["port.available"]["status"] == "pass", checks["port.available"]
assert checks["runtime.image"]["status"] == "pass", checks["runtime.image"]
assert checks["gpu.devices"]["status"] == "pass", checks["gpu.devices"]
assert checks["disk_kv.config"]["status"] == "pass", checks["disk_kv.config"]
PY

if old_report=$(HISTORY_SUPPORT=0 ./launcher.sh --preflight-json "${common_args[@]}"); then
  echo "Muse should reject a runtime missing the default history filter" >&2
  exit 1
fi
grep -q -- '--thinking-history native' <<<"$old_report"
HISTORY_SUPPORT=0 ./launcher.sh --preflight-json "${common_args[@]}" --thinking-history native >/dev/null

text_report=$(./launcher.sh --preflight "${common_args[@]}")
grep -q 'Launch summary:' <<<"$text_report"
grep -q 'Preflight result: PASS' <<<"$text_report"

busy_port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
python3 - "$busy_port" <<'PY' &
import socket
import sys
import time

listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(("127.0.0.1", int(sys.argv[1])))
listener.listen(1)
time.sleep(30)
PY
listener_pid=$!
trap 'kill "$listener_pid" 2>/dev/null || true; rm -rf -- "$fixture_dir"' EXIT
python3 - "$busy_port" <<'PY'
import socket
import sys
import time

deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0:
            break
    time.sleep(0.05)
else:
    raise SystemExit("busy port listener did not start")
PY
set +e
failed_json=$(./launcher.sh --preflight-json "${common_args[@]}" --port "$busy_port")
failed_rc=$?
set -e
[[ "$failed_rc" == "1" ]]
python3 - "$failed_json" <<'PY'
import json
import sys

report = json.loads(sys.argv[1])
assert report["ok"] is False, report
checks = {item["id"]: item for item in report["checks"]}
assert checks["port.available"]["status"] == "fail", checks["port.available"]
PY

echo "launcher_preflight_ok"
