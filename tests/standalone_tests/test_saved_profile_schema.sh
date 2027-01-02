#!/usr/bin/env bash
# Launcher-saved profiles must pass the route-profile schema validator.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -a -- "$ROOT/profiles" "$tmp/profiles"

src=$(find "$tmp/profiles" -name '*.env' -path '*qwen4*' -print -quit)
mkdir -p "$tmp/profiles/qwen4-35b-a3b/user"
target="$tmp/profiles/qwen4-35b-a3b/user/saved-test.env"
cp "$src" "$target"
cat >> "$target" <<'EOF'
SAFETY_DIAGNOSTICS=0
GRAPH_POLICY=auto
LIVE_METRICS=1
QWEN4_SM75_DEFAULT_KV_SCALES=1
VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
EOF

out=$(PROFILE_DIR="$tmp/profiles" bash "$ROOT/tools/validate_profiles.sh")
grep -Fq "profile_validation_ok" <<<"$out"

sed -i 's/^GRAPH_POLICY=.*/GRAPH_POLICY=bogus/' "$target"
if bad_out=$(PROFILE_DIR="$tmp/profiles" bash "$ROOT/tools/validate_profiles.sh" 2>&1); then
  echo "invalid GRAPH_POLICY was accepted" >&2
  exit 1
fi
grep -Fq "GRAPH_POLICY must be" <<<"$bad_out"
echo "saved_profile_schema_ok"
