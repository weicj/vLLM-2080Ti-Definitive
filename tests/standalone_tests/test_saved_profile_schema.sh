#!/usr/bin/env bash
# Launcher-saved profiles must pass the route-profile schema validator.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -a -- "$ROOT/profiles" "$tmp/profiles"

src="$ROOT/profiles/qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env"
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

# QWEN4_LOOP=1 is saved to <family>/user and must load again unchanged.
grep -Fxq "QWEN4_LOOP=1" "$target"

# The same looped settings remain invalid when placed on an unsupported
# official route; the route restriction must not be dropped globally.
mkdir -p "$tmp/profiles/qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2"
official_bad="$tmp/profiles/qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/bad-loop.env"
cp "$src" "$official_bad"
if route_out=$(PROFILE_DIR="$tmp/profiles" bash "$ROOT/tools/validate_profiles.sh" 2>&1); then
  echo "looped Qwen4 on an unsupported official route was accepted" >&2
  exit 1
fi
grep -Fq "Looped Qwen4 requires a T10 INT4, NVFP4 or FP8 route" <<<"$route_out"
rm -f -- "$official_bad"

sed -i 's/^GRAPH_POLICY=.*/GRAPH_POLICY=bogus/' "$target"
if bad_out=$(PROFILE_DIR="$tmp/profiles" bash "$ROOT/tools/validate_profiles.sh" 2>&1); then
  echo "invalid GRAPH_POLICY was accepted" >&2
  exit 1
fi
grep -Fq "GRAPH_POLICY must be" <<<"$bad_out"
echo "saved_profile_schema_ok"
