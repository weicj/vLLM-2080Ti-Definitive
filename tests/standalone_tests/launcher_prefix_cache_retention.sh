#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../launcher.sh
source "$ROOT/launcher.sh"

fail() {
  printf 'launcher_prefix_cache_retention: %s\n' "$*" >&2
  exit 1
}

if profile_key_is_allowed PREFIX_CACHE_RETENTION_INTERVAL; then
  fail "PREFIX_CACHE_RETENTION_INTERVAL must not be allowed in route profiles"
fi
if profile_key_is_allowed PREFIX_CACHE_NEXT_TURN_RETENTION; then
  fail "PREFIX_CACHE_NEXT_TURN_RETENTION must not be allowed in route profiles"
fi

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/model" "$tmp/hf"
printf '%s\n' '{"model_type":"muse_glimmer"}' > "$tmp/model/config.json"
MODEL_DIR=$tmp/model
SERVED_NAME=test-model
PORT=18000
GPU_UTIL=0.9
MAX_MODEL_LEN=4096
MAX_BATCHED_TOKENS=1024
MAX_NUM_SEQS=1
MODE=fast
MODEL_FAMILY=muse_glimmer
GGUF_FILE=

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING PREFIX_CACHE_RETENTION_INTERVAL
  unset PREFIX_CACHE_NEXT_TURN_RETENTION VLLM_SWA_NEXT_TURN_RETENTION
  apply_prefix_cache_defaults
  [[ "$(current_prefix_cache_next_turn_label)" == off ]] ||
    fail "next-turn retention must default off"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  ! grep -Fxq -- '--prefix-cache-retention-interval' <<<"$args" ||
    fail "default Muse route must not set a retention interval"
)

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING PREFIX_CACHE_RETENTION_INTERVAL
  unset PREFIX_CACHE_NEXT_TURN_RETENTION VLLM_SWA_NEXT_TURN_RETENTION
  PREFIX_CACHE_RETENTION_INTERVAL=17920
  PREFIX_CACHE_NEXT_TURN_RETENTION=1
  apply_prefix_cache_defaults
  [[ "$VLLM_SWA_NEXT_TURN_RETENTION" == "1" ]] ||
    fail "next-turn retention must export VLLM_SWA_NEXT_TURN_RETENTION=1"
  [[ "$(current_prefix_cache_next_turn_label)" == on ]] ||
    fail "enabled next-turn retention label"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--prefix-cache-retention-interval' <<<"$args" |
    grep -Fxq '17920' || fail "explicit retention interval not forwarded"
  HF_HOME=$tmp/hf HF_HUB_CACHE=$tmp/hf docker_runtime_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SWA_NEXT_TURN_RETENTION' <<<"$opts" ||
    fail "VLLM_SWA_NEXT_TURN_RETENTION must be forwarded to docker"
)

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING PREFIX_CACHE_RETENTION_INTERVAL
  unset PREFIX_CACHE_NEXT_TURN_RETENTION VLLM_SWA_NEXT_TURN_RETENTION
  PREFIX_CACHE_RETENTION_INTERVAL=not-a-number
  if apply_prefix_cache_defaults >/dev/null 2>&1; then
    fail "invalid retention interval must be rejected"
  fi
)

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING PREFIX_CACHE_RETENTION_INTERVAL
  unset PREFIX_CACHE_NEXT_TURN_RETENTION VLLM_SWA_NEXT_TURN_RETENTION
  ENABLE_PREFIX_CACHING=0
  PREFIX_CACHE_NEXT_TURN_RETENTION=1
  if apply_prefix_cache_defaults >/dev/null 2>&1; then
    fail "next-turn retention requires prefix caching"
  fi
)

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING PREFIX_CACHE_RETENTION_INTERVAL
  unset PREFIX_CACHE_NEXT_TURN_RETENTION VLLM_SWA_NEXT_TURN_RETENTION
  MODEL_FAMILY=deepseek_v41
  apply_prefix_cache_defaults
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--no-swa-bounded-replay' <<<"$args" ||
    fail "DeepSeek V4.1 must keep bounded replay disabled"
  grep -A1 -Fx -- '--prefix-cache-retention-interval' <<<"$args" |
    grep -Fxq "$MAX_BATCHED_TOKENS" ||
    fail "DeepSeek V4.1 default retention interval changed"
)

echo "launcher_prefix_cache_retention_ok"
