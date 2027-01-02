#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ "$(basename "$SCRIPT_DIR")" == "launcher" && -d "$SCRIPT_DIR/../profiles" ]]; then
  MANAGER_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
else
  MANAGER_ROOT="$SCRIPT_DIR"
fi
PROJECT_ROOT="$MANAGER_ROOT"
PROJECT_RELEASE_FILE=${PROJECT_RELEASE_FILE:-"$MANAGER_ROOT/PROJECT_RELEASE.env"}
# shellcheck source=/dev/null
source "$PROJECT_RELEASE_FILE"
# Keep an explicit image override separate from the default selected by the
# shared runtime helper. NemoChonk can then opt into its nightly image without
# changing the default 0.34 image used by every other model family.
REQUESTED_VLLM_DOCKER_IMAGE=${VLLM_DOCKER_IMAGE:-}
# shellcheck source=tools/docker_runtime.sh
source "$MANAGER_ROOT/tools/docker_runtime.sh"
DEFAULT_VLLM_DOCKER_IMAGE=$VLLM_DOCKER_IMAGE
DEFAULT_DOCKER_RUNTIME_IDENTITY=$DOCKER_RUNTIME_IDENTITY
DEFAULT_DOCKER_VLLM_VERSION=$DOCKER_VLLM_VERSION
RUNTIME_ROOT=${RUNTIME_ROOT:-"$MANAGER_ROOT"}
PROFILE_DIR=${PROFILE_DIR:-"$MANAGER_ROOT/profiles"}
TEMPLATE_DIR=${TEMPLATE_DIR:-"$PROFILE_DIR/templates"}
LOG_DIR=${LOG_DIR:-"$MANAGER_ROOT/run-logs"}
STATE_FILE=${STATE_FILE:-"$LOG_DIR/start-manager.state"}
INSTANCE_PRESET_HELPER="$MANAGER_ROOT/tools/launcher_presets.py"
INSTANCE_PRESET_LOAD=${INSTANCE_PRESET_LOAD:-}
INSTANCE_PRESET_SAVE=${INSTANCE_PRESET_SAVE:-}
INSTANCE_PRESET_LIST=${INSTANCE_PRESET_LIST:-0}
INSTANCE_PRESET_DELETE=${INSTANCE_PRESET_DELETE:-}
INSTANCE_PRESET_EXPORT_NAME=${INSTANCE_PRESET_EXPORT_NAME:-}
INSTANCE_PRESET_EXPORT_PATH=${INSTANCE_PRESET_EXPORT_PATH:-}
INSTANCE_PRESET_IMPORT=${INSTANCE_PRESET_IMPORT:-}
INSTANCE_PRESET_NAME=${INSTANCE_PRESET_NAME:-}
MODEL_HISTORY_LIMIT=10
STAMP=$(date +%Y%m%d-%H%M%S)
VERSION=${VERSION:-$FORK_RELEASE}
MTP_K=${MTP_K:-0}
MENU_DIGIT_TIMEOUT=${LAUNCHER_MENU_DIGIT_TIMEOUT:-0.8}
DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD=128
DEFAULT_PREFILL_SCHEDULE_INTERVAL=4
DEFAULT_REPETITION_PENALTY=1.05
HF_OFFICIAL_ENDPOINT=${HF_OFFICIAL_ENDPOINT:-https://huggingface.co}
HF_MIRROR_ENDPOINT=${HF_MIRROR_ENDPOINT:-https://hf-mirror.com}
HF_ROUTE_PROBE_MODEL=${HF_ROUTE_PROBE_MODEL:-openai-community/gpt2}
HF_PREFLIGHT_SAMPLE_TIMEOUT_SECONDS=${HF_PREFLIGHT_SAMPLE_TIMEOUT_SECONDS:-${BUILD_PREFLIGHT_SAMPLE_TIMEOUT_SECONDS:-5}}
HF_ACTIVE_ENDPOINT=${HF_ACTIVE_ENDPOINT:-}
HF_ROUTE_MODE_ACTIVE=${HF_ROUTE_MODE_ACTIVE:-}
MONITOR_MODE=${MONITOR_MODE:-0}
MONITOR_ONCE=${MONITOR_ONCE:-0}
CONSOLE_MODE=${CONSOLE_MODE:-0}
LAUNCHER_CLASSIC=${LAUNCHER_CLASSIC:-0}
QUANTIZATION_USER_SELECTED=${QUANTIZATION_USER_SELECTED:-0}
CONSOLE_ARGS=()

# ---------------------------------------------------------------------------
# Central launch runtime policy (explicit axes + legacy MODE presets)
#
# Runtime behavior is controlled by explicit fields (env / --set / flags):
#   SAFETY_DIAGNOSTICS=0|1   hard safety gate (default 0). 1 = eager/no graph,
#                            no speculation, FP16 KV, no compilation config,
#                            no quantized KV, no prefix/disk cache, no steering,
#                            local-only scope, no custom/lossy kernels.
#   GRAPH_POLICY=eager|default|auto|piecewise|full_decode_only|full_and_piecewise
#                            (default auto: route-recommended graphs matching the
#                            previous default fast behavior; explicit values
#                            override the route default where supported, else
#                            fail fast).
#   QWEN4_SM75_TUNING=auto|0|1 (default auto: Qwen4+SM75 tuned-kernel preset
#                            (VLLM_QWEN4_SM75_TUNING=1 and companions) where the
#                            route conditions allow; 0 disables; 1 requires a
#                            supported Qwen4 SM75 route).
#   QWEN4_HC_SP=auto|0|1    (default auto: Qwen4 HyperConnection sequence
#                            parallelism (--enable-hc-sp) on the validated
#                            PP1 condition only; 1 requires that PP1 route and
#                            fails fast on PP>1 because the runtime rejects
#                            --enable-hc-sp when PP!=1; 0 disables).
#   QWEN4_QSA_INDEXER_DECODE_WMMA=0|1 (default 0: opt-in SM75 WMMA QSA decode
#                            indexer; on a tuning-eligible route 1 automatically
#                            enables QWEN4_SM75_TUNING=1, while ineligible routes
#                            keep the Triton fallback; forwards
#                            VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1 for Qwen4 MoE
#                            SM75 runs unless an explicit env/--set overrides
#                            it; QWEN4_SM75_TUNING=0 automatically disables it).
#   QWEN4_SM75_DEFAULT_KV_SCALES=0|1 (default 1: inject the bundled per-layer
#                            calibrated FP8 KV scale file matching the Qwen4-
#                            family checkpoint selected in MODEL_DIR; 0
#                            disables the default injection and serves
#                            uncalibrated FP8 KV unless an explicit scale file
#                            is supplied).
#   LIVE_METRICS=0|1         (default 1: engine stats enabled, exposes
#                            Prometheus /metrics; 0 passes --disable-log-stats).
# Legacy MODE (safe|normal|fast|aggressive, plus stable/speed aliases) is a
# compatibility preset that only fills explicit fields that were not supplied
# directly: --mode/--set/env MODE is deprecated and warned about.
# VLLM_AGGRESSIVE_ALLOWLIST is removed: if present it is an explicit error.
# ---------------------------------------------------------------------------
CANONICAL_LAUNCH_MODES=(safe normal fast aggressive)
GRAPH_POLICY_VALUES=(eager default auto piecewise full_decode_only full_and_piecewise)
TRISTATE_VALUES=(auto 0 1)
RUNTIME_POLICY_FIELDS=(SAFETY_DIAGNOSTICS GRAPH_POLICY QWEN4_SM75_TUNING QWEN4_HC_SP QWEN4_QSA_INDEXER_DECODE_WMMA QWEN4_SM75_DEFAULT_KV_SCALES LIVE_METRICS)
# Keys derived from explicit policy fields (never persisted, never read from
# inherited env as user intent; only CLI/--set overrides win).
MODE_DERIVED_KEYS=(
  ENFORCE_EAGER
  DISABLE_LOG_STATS
  SPECULATIVE_ATTENTION_BACKEND
  SPECULATIVE_KV_CACHE_DTYPE
  PER_REQUEST_SPEC_DECODE_METRICS
  QWEN4_SM75_TUNING
)
LEGACY_MODE_SOURCE=""
LEGACY_MODE_VALUE=""

mode_is_canonical() {
  case "${1:-}" in
    safe|normal|fast|aggressive) return 0 ;;
    *) return 1 ;;
  esac
}

# Legacy aliases are accepted for old state files / scripts, but the caller
# is warned and the alias is normalized to its canonical tier.
normalize_mode_value() {
  local value=${1:-}
  case "$value" in
    "") printf 'fast\n' ;;
    stable)
      printf 'WARNING: MODE=stable is a legacy alias; use SAFETY_DIAGNOSTICS=1 or --mode safe.\n' >&2
      printf 'safe\n'
      ;;
    speed|speedup)
      printf 'WARNING: MODE=%s is a legacy alias; use the explicit fields (GRAPH_POLICY=default QWEN4_SM75_TUNING=0 QWEN4_HC_SP=0) or --mode normal.\n' "$value" >&2
      printf 'normal\n'
      ;;
    safe|normal|fast|aggressive) printf '%s\n' "$value" ;;
    *)
      printf 'ERROR: invalid MODE=%s (legacy presets: safe, normal, fast or aggressive).\n' "$value" >&2
      return 1
      ;;
  esac
}

normalize_mode() {
  local normalized
  normalized=$(normalize_mode_value "${MODE:-}") || return 1
  MODE=$normalized
}

mode_is_safe() {
  runtime_policy_bool SAFETY_DIAGNOSTICS 0
}

mode_is_aggressive() {
  [[ "${MODE:-}" == aggressive ]]
}

runtime_policy_bool() {
  local key=$1 default=${2:-0} value
  value=$(normalize_bool "${!key:-$default}" 2>/dev/null || true)
  [[ -n "$value" ]] || value=$default
  [[ "$value" == 1 ]]
}

# Raw "was this key supplied directly (not just defaulted)?" helpers.
runtime_policy_cli_set() {
  local key=$1
  [[ -n "${CONFIG_OVERRIDE_SOURCE[$key]:-}" && "${CONFIG_OVERRIDE_SOURCE[$key]}" != env ]]
}

runtime_policy_explicit() {
  local key=$1
  if [[ -n "${CONFIG_OVERRIDE_SOURCE[$key]:-}" ]]; then
    [[ -z "${CONFIG_OVERRIDE_UNSET[$key]:-}" ]] || return 1
    [[ -n "${!key:-}" ]]
    return
  fi
  [[ -n "${!key:-}" ]]
}

# Normalized explicit-field value; empty means unset.
runtime_policy_value() {
  printf '%s\n' "${!1:-}"
}

runtime_policy_tristate_valid() {
  case "${1:-}" in
    auto|0|1) return 0 ;;
    *) return 1 ;;
  esac
}

rt_bool01() {
  case "${1:-}" in
    1) printf '1\n' ;;
    *) printf '0\n' ;;
  esac
}

runtime_policy_tri_enabled() {
  local key=$1
  case "${!key:-auto}" in
    1) return 0 ;;
    0) return 1 ;;
    auto) return 0 ;;
    *) return 1 ;;
  esac
}

# In-process legacy preset application (used by profiles / saved state, which
# are loaded after CLI/env overrides). A legacy mode never overwrites an
# explicit explicit field; it fills only the axes that are still unset, and
# records whether it was used.
runtime_policy_apply_legacy_mode() {
  local mode=$1 source=${2:-legacy} normalized
  [[ -n "$mode" ]] || return 0
  if [[ -n "${CONFIG_OVERRIDE_SOURCE[MODE]:-}" && "$source" == MODE ]]; then
    source=${CONFIG_OVERRIDE_SOURCE[MODE]}
  fi
  normalized=$(normalize_mode_value "$mode") || return 1
  local safety=0 graph=auto tuning=auto hcsp=auto
  case "$normalized" in
    safe)
      safety=1; graph=eager; tuning=0; hcsp=0 ;;
    normal)
      safety=0; graph=default; tuning=0; hcsp=0 ;;
    fast)
      safety=0; graph=auto; tuning=auto; hcsp=auto ;;
    aggressive)
      safety=0; graph=auto; tuning=auto; hcsp=1 ;;
  esac
  local filled=()
  # A legacy preset fills only axes that are still unset; an explicit value
  # from CLI/--set or a non-empty env variable wins. A previous preset value
  # (CONFIG_OVERRIDE_SOURCE=preset) may be replaced by a newer MODE.
  local src
  src=${CONFIG_OVERRIDE_SOURCE[SAFETY_DIAGNOSTICS]:-}
  if [[ -z "${SAFETY_DIAGNOSTICS:-}" ]]; then
    SAFETY_DIAGNOSTICS=$safety; filled+=(SAFETY_DIAGNOSTICS=$safety)
  fi
  src=${CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]:-}
  if [[ -z "$src" || "$src" == preset ]]; then
    GRAPH_POLICY=$graph; filled+=(GRAPH_POLICY=$graph)
  fi
  src=${CONFIG_OVERRIDE_SOURCE[QWEN4_SM75_TUNING]:-}
  if [[ -z "$src" || "$src" == preset ]]; then
    QWEN4_SM75_TUNING=$tuning; filled+=(QWEN4_SM75_TUNING=$tuning)
  fi
  src=${CONFIG_OVERRIDE_SOURCE[QWEN4_HC_SP]:-}
  if [[ -z "$src" || "$src" == preset ]]; then
    QWEN4_HC_SP=$hcsp; filled+=(QWEN4_HC_SP=$hcsp)
  fi
  CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]=preset
  CONFIG_OVERRIDE_SOURCE[QWEN4_SM75_TUNING]=preset
  CONFIG_OVERRIDE_SOURCE[QWEN4_HC_SP]=preset
  CONFIG_OVERRIDE_SOURCE[SAFETY_DIAGNOSTICS]=preset
  export SAFETY_DIAGNOSTICS GRAPH_POLICY QWEN4_SM75_TUNING QWEN4_HC_SP
  LEGACY_MODE_SOURCE=$source
  LEGACY_MODE_VALUE=$normalized
  if [[ "$normalized" != fast || "$source" == cli || "$source" == env ]]; then
    echo "WARNING: legacy MODE=$mode ($source) is deprecated; mapped to ${filled[*]:-explicit fields (preset ignored)}. Use SAFETY_DIAGNOSTICS/GRAPH_POLICY/QWEN4_SM75_TUNING/QWEN4_HC_SP directly." >&2
  fi
  MODE=$normalized
  return 0
}

# Active graph policy (never empty after apply_runtime_policy; defaults auto).
graph_policy_value() {
  local value=${GRAPH_POLICY:-}
  [[ -n "$value" ]] || value=auto
  printf '%s\n' "$value"
}

graph_policy_is_explicit_override() {
  case "$(graph_policy_value)" in
    piecewise|full_decode_only|full_and_piecewise) return 0 ;;
    *) return 1 ;;
  esac
}

# Feature predicates now depend on SAFETY_DIAGNOSTICS only (not MODE).
mode_allows_fast_features() {
  ! mode_is_safe
}

mode_allows_graph_compilation() {
  ! mode_is_safe
}

mode_allows_speculative() {
  ! mode_is_safe
}

mode_allows_quantized_kv() {
  ! mode_is_safe
}

# VLLM_AGGRESSIVE_ALLOWLIST was removed. If present, fail loudly and name the
# replacement fields instead of silently ignoring or honoring it.
validate_aggressive_allowlist() {
  if [[ -n "${VLLM_AGGRESSIVE_ALLOWLIST:-}" ]]; then
    echo "ERROR: VLLM_AGGRESSIVE_ALLOWLIST was removed; use QWEN4_HC_SP=1 (Qwen4 HC-SP) or GRAPH_POLICY=full_decode_only." >&2
    return 1
  fi
  return 0
}
migrate_legacy_aggressive_allowlist() {
  validate_aggressive_allowlist
}

mode_unknown_warn() {
  echo "WARNING: MODE=${MODE:-} is a legacy preset value; use explicit SAFETY_DIAGNOSTICS/GRAPH_POLICY/QWEN4_SM75_TUNING/QWEN4_HC_SP fields." >&2
}

banner() {
  cat <<EOF
============================================================
 $PROJECT_NAME v$VERSION
 Service manager
 Runtime: $DOCKER_RUNTIME_IDENTITY
 Author: $PROJECT_AUTHOR
============================================================
EOF
}

pid_is_running() {
  local pid=${1:-}
  [[ -n "$pid" && -d "/proc/$pid" ]]
}

pid_file_service_name() {
  local pid_file=$1
  local name
  name=$(basename "$pid_file" .pid)
  name=${name#vllm-}
  printf '%s\n' "$name"
}

current_service_info() {
  local pid_file pid name

  if [[ -n "${LAST_PID_FILE:-}" && -f "${LAST_PID_FILE:-}" ]]; then
    pid=$(cat "$LAST_PID_FILE" 2>/dev/null || true)
    if pid_is_running "$pid"; then
      name=$(pid_file_service_name "$LAST_PID_FILE")
      printf '%s\t%s\t%s\n' "$LAST_PID_FILE" "$pid" "$name"
      return 0
    fi
  fi

  [[ -d "$LOG_DIR" ]] || return 1
  while IFS= read -r pid_file; do
    [[ -n "$pid_file" ]] || continue
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if pid_is_running "$pid"; then
      name=$(pid_file_service_name "$pid_file")
      printf '%s\t%s\t%s\n' "$pid_file" "$pid" "$name"
      return 0
    fi
  done < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.pid' -print 2>/dev/null | sort)
  return 1
}

pid_arg_value() {
  local pid=$1
  local flag=$2
  local part want_next=0

  [[ -r "/proc/$pid/cmdline" ]] || return 1
  while IFS= read -r -d '' part; do
    if (( want_next )); then
      printf '%s\n' "$part"
      return 0
    fi
    if [[ "$part" == "$flag" ]]; then
      want_next=1
    fi
  done <"/proc/$pid/cmdline"
  return 1
}

pid_has_arg() {
  local pid=$1
  local flag=$2
  local part

  [[ -r "/proc/$pid/cmdline" ]] || return 1
  while IFS= read -r -d '' part; do
    [[ "$part" == "$flag" ]] && return 0
  done <"/proc/$pid/cmdline"
  return 1
}

pid_prefix_cache_label() {
  local pid=$1
  if pid_has_arg "$pid" --no-enable-prefix-caching; then
    printf 'disabled\n'
  elif pid_has_arg "$pid" --enable-prefix-caching; then
    printf 'enabled\n'
  else
    printf 'auto\n'
  fi
}

pid_prompt_details_label() {
  local pid=$1
  if pid_has_arg "$pid" --enable-prompt-tokens-details; then
    printf 'enabled\n'
  else
    printf 'disabled\n'
  fi
}

service_api_root() {
  local pid_file=$1
  local pid=$2
  local api port

  if [[ -n "${LAST_API_LOCAL:-}" && "$pid_file" == "${LAST_PID_FILE:-}" ]]; then
    api=${LAST_API_LOCAL%/}
    printf '%s\n' "${api%/v1}"
    return 0
  fi

  port=$(pid_arg_value "$pid" --port 2>/dev/null || true)
  port=${port:-${PORT:-8000}}
  printf 'http://127.0.0.1:%s\n' "$port"
}

service_log_file() {
  local pid_file=$1
  local name=$2
  local log_file

  if [[ -n "${LAST_LOG_FILE:-}" && -f "${LAST_LOG_FILE:-}" && "$pid_file" == "${LAST_PID_FILE:-}" ]]; then
    printf '%s\n' "$LAST_LOG_FILE"
    return 0
  fi

  log_file=$(
    find "$LOG_DIR" -maxdepth 1 -type f -name "vllm-${name}-*.log" -printf '%T@ %p\n' 2>/dev/null |
      sort -nr |
      awk 'NR == 1 { $1=""; sub(/^ /, ""); print }'
  )
  [[ -n "$log_file" ]] || return 1
  printf '%s\n' "$log_file"
}

kv_cache_total_tokens_from_log() {
  local log_file=$1
  local total

  [[ -f "$log_file" ]] || return 1
  total=$(sed -n 's/.*GPU KV cache size:[[:space:]]*\([0-9,]\+\) tokens.*/\1/p' "$log_file" | tail -n 1)
  total=${total//,/}
  [[ "$total" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "$total"
}

validate_configured_kv_concurrency() {
  local log_file=$1
  local max_num_seqs=${MAX_NUM_SEQS:-1}
  local max_model_len=${MAX_MODEL_LEN:-0}
  local total required allow_oversubscription

  if [[ ! "$max_num_seqs" =~ ^[1-9][0-9]*$ ]]; then
    return 0
  fi
  allow_oversubscription=$(normalize_bool "${ALLOW_KV_OVERSUBSCRIPTION:-0}")
  if (( max_num_seqs <= 1 )) && [[ "$allow_oversubscription" != "1" ]]; then
    return 0
  fi
  if [[ ! "$max_model_len" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: cannot validate KV concurrency: invalid MAX_MODEL_LEN=$max_model_len" >&2
    return 1
  fi
  total=$(kv_cache_total_tokens_from_log "$log_file" 2>/dev/null || true)
  if [[ ! "$total" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: cannot validate KV concurrency: GPU KV token capacity is missing from the startup log." >&2
    return 1
  fi

  required=$((max_num_seqs * max_model_len))
  if (( total < required )); then
    if [[ "$allow_oversubscription" == "1" ]]; then
      if (( total < max_model_len )); then
        echo "ERROR: configured MAX_MODEL_LEN cannot be admitted by the allocated GPU KV cache." >&2
        echo "  GPU KV tokens: $total" >&2
        echo "  Required:      $max_model_len (one full context)" >&2
        echo "  Oversubscription relaxes only the MAX_NUM_SEQS x MAX_MODEL_LEN concurrency check." >&2
        return 1
      fi
      echo "KV concurrency check: oversubscription enabled ($total tokens < $max_num_seqs x $max_model_len = $required); requests may queue or preempt when the KV pool is full."
      return 0
    fi
    echo "ERROR: configured concurrency cannot be admitted by the allocated GPU KV cache." >&2
    echo "  GPU KV tokens: $total" >&2
    echo "  Required:      $max_num_seqs x $max_model_len = $required" >&2
    echo "  Reduce MAX_MODEL_LEN or MAX_NUM_SEQS, or increase available KV capacity." >&2
    return 1
  fi

  echo "KV concurrency check: OK ($total tokens >= $max_num_seqs x $max_model_len = $required)"
}

kv_cache_usage_ratio_from_metrics() {
  local api_root=$1
  local metrics ratio

  metrics=$(curl -fsS --max-time 2 "${api_root%/}/metrics" 2>/dev/null || true)
  [[ -n "$metrics" ]] || return 1
  ratio=$(
    awk '
      /^#/ { next }
      $1 ~ /^vllm:kv_cache_usage_perc(\{|$)/ { print $NF; exit }
      $1 ~ /^vllm:gpu_cache_usage_perc(\{|$)/ { print $NF; exit }
    ' <<<"$metrics"
  )
  [[ "$ratio" =~ ^[0-9]+([.][0-9]+)?$ ]] || return 1
  printf '%s\n' "$ratio"
}

render_kv_cache_status() {
  local pid_file=$1
  local pid=$2
  local name=$3
  local label_width=${4:-8}
  local api_root log_file total ratio used pct

  api_root=$(service_api_root "$pid_file" "$pid")
  log_file=$(service_log_file "$pid_file" "$name" 2>/dev/null || true)
  if [[ -n "$log_file" ]]; then
    total=$(kv_cache_total_tokens_from_log "$log_file" 2>/dev/null || true)
  fi
  ratio=$(kv_cache_usage_ratio_from_metrics "$api_root" 2>/dev/null || true)

  if [[ -n "$total" && -n "$ratio" ]]; then
    read -r used pct < <(
      awk -v total="$total" -v ratio="$ratio" 'BEGIN {
        r = ratio + 0
        if (r > 1) {
          r = r / 100
        }
        printf "%.0f %.1f\n", total * r, r * 100
      }'
    )
    printf '  %-*s %s used | %s total tokens (%s%%)\n' "$label_width" "Cache:" "$used" "$total" "$pct"
  elif [[ -n "$total" ]]; then
    printf '  %-*s %s total tokens\n' "$label_width" "Cache:" "$total"
  elif [[ -n "$ratio" ]]; then
    pct=$(awk -v ratio="$ratio" 'BEGIN { r = ratio + 0; if (r <= 1) r *= 100; printf "%.1f", r }')
    printf '  %-*s %s%% used\n' "$label_width" "Cache:" "$pct"
  fi
}

service_has_live_kv_cache_usage() {
  local info pid_file pid name api_root ratio

  info=$(current_service_info) || return 1
  IFS=$'\t' read -r pid_file pid name <<< "$info"
  api_root=$(service_api_root "$pid_file" "$pid")
  ratio=$(kv_cache_usage_ratio_from_metrics "$api_root" 2>/dev/null || true)
  [[ -n "$ratio" ]]
}

render_service_status() {
  local info pid_file pid name api

  echo "Service status"
  if info=$(current_service_info); then
    IFS=$'\t' read -r pid_file pid name <<< "$info"
    api=${LAST_API_LAN:-${LAST_API_LOCAL:-http://127.0.0.1:${PORT:-8000}/v1}}
    printf '  Status:  RUNNING\n'
    printf '  Model:   %s\n' "${SERVED_NAME:-$name}"
    printf '  API:     %s\n' "$api"
    printf '  PID:     %s\n' "$pid"
    printf '  Prefix:  %s\n' "$(pid_prefix_cache_label "$pid")"
    printf '  Prompt details: %s\n' "$(pid_prompt_details_label "$pid")"
    render_kv_cache_status "$pid_file" "$pid" "$name" 8
  else
    printf '  Status:  STOPPED\n'
  fi
  echo
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

is_tty() {
  [[ -t 0 && -t 1 ]] || { : </dev/tty >/dev/tty; } 2>/dev/null
}

terminal_supports_in_place_update() {
  [[ "${TERM:-dumb}" != dumb ]] || return 1
  { : </dev/tty >/dev/tty; } 2>/dev/null
}

pause_enter() {
  is_tty || return 0
  read -r -p "Press Enter to continue..." _
}

normalize_bool() {
  case "${1,,}" in
    1|yes|y|true|on) echo 1 ;;
    *) echo 0 ;;
  esac
}

normalize_cudagraph_memory_profile_value() {
  case "${1,,}" in
    1|yes|y|true|on) printf '1\n' ;;
    0|no|n|false|off) printf '0\n' ;;
    *)
      echo "ERROR: VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS must be 0 or 1 (or true/false)." >&2
      return 1
      ;;
  esac
}

current_cudagraph_memory_profile_label() {
  case "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-}" in
    "") printf 'on (vLLM default)\n' ;;
    1) printf 'on\n' ;;
    0) printf 'off\n' ;;
    *) printf 'invalid (%s)\n' "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" ;;
  esac
}

read_profile_value() {
  local file=$1
  local key=$2
  awk -F= -v key="$key" '
    $1 == key {
      value = substr($0, index($0, "=") + 1)
      gsub(/^[ \t]+|[ \t]+$/, "", value)
      gsub(/^'\''|'\''$/, "", value)
      gsub(/^"|"$/, "", value)
      print value
      exit
    }
  ' "$file"
}

json_config_field() {
  local payload=$1
  local field=$2

  python3 - "$field" "$payload" <<'PY'
import json
import sys

field = sys.argv[1]
payload = sys.argv[2]

try:
    data = json.loads(payload)
except json.JSONDecodeError as exc:
    print(f"invalid speculative JSON: {exc}", file=sys.stderr)
    raise SystemExit(2)

value = data.get(field)
if value is None:
    raise SystemExit(0)
if isinstance(value, bool):
    print("1" if value else "0")
else:
    print(value)
PY
}

normalize_speculative_method_value() {
  case "${1,,}" in
    "") ;;
    none|off|disabled) echo none ;;
    mtp) echo mtp ;;
    dflash|dflash2) echo dflash ;;
    *)
      printf '%s\n' "${1,,}"
      ;;
  esac
}

infer_speculative_method_from_model_ref() {
  local ref=${1:-}
  ref=${ref,,}
  case "$ref" in
    *dflash*)
      printf 'dflash\n'
      ;;
    *dspine2*)
      printf 'dflash\n'
      ;;
  esac
}

effective_speculative_model() {
  local model

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    model=$(json_config_field "$SPECULATIVE_CONFIG" model 2>/dev/null || true)
    if [[ -n "$model" ]]; then
      printf '%s\n' "$model"
      return 0
    fi
    return 0
  fi

  model=${SPECULATIVE_MODEL:-}
  if [[ -n "$model" ]]; then
    printf '%s\n' "$model"
    return 0
  fi
}

is_dflash2_draft() {
  local draft=$1
  if [[ -r "$draft/config.json" && -n "$draft" ]]; then
    python3 - "$draft/config.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as stream:
        config = json.load(stream)
except (OSError, ValueError):
    raise SystemExit(1)

architectures = config.get("architectures") if isinstance(config, dict) else None
raise SystemExit(not (isinstance(architectures, list) and "DFlash2DraftModel" in architectures))
PY
  else
    [[ "${draft,,}" == *dflash2* ||
       "${draft,,}" == meta-models/muse-glimmer-1.5-30b-nvfp4-assistant ]]
  fi
}

is_dspine2_draft() {
  local draft=$1
  if [[ -n "$draft" && -r "$draft/config.json" ]] &&
     python3 - "$draft/config.json" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as stream:
        config = json.load(stream)
except (OSError, ValueError):
    raise SystemExit(1)

architectures = config.get("architectures") if isinstance(config, dict) else None
raise SystemExit(not (isinstance(architectures, list) and "Qwen4DSpine2DraftModel" in architectures))
PY
  then
    return 0
  fi
  [[ "${draft,,}" == *dspine2* ]]
}

is_dspine2_route() {
  local draft
  [[ "$(effective_speculative_method)" == dflash ]] || return 1
  draft=$(effective_speculative_model)
  [[ -n "$draft" ]] || return 1
  is_dspine2_draft "$draft"
}

effective_speculative_method() {
  local method model_ref

  # NOTE: this helper is intentionally a pure printer that may return 1 when
  # no method can be resolved (callers in `$(...)` rely on that). It must
  # never leave a failing status from an intermediate assignment: under
  # `set -e` a non-zero command substitution aborts the whole launcher.
  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    method=$(json_config_field "$SPECULATIVE_CONFIG" method 2>/dev/null || true)
    method=$(normalize_speculative_method_value "${method}" 2>/dev/null || true)
    if [[ -n "$method" ]]; then
      printf '%s\n' "$method"
      return 0
    fi

    model_ref=$(json_config_field "$SPECULATIVE_CONFIG" model 2>/dev/null || true)
    if [[ -n "$model_ref" ]]; then
      method=$(infer_speculative_method_from_model_ref "$model_ref" 2>/dev/null || true)
      if [[ -n "$method" ]]; then
        printf '%s\n' "$method"
        return 0
      fi
    fi
    return 0
  fi

  method=$(normalize_speculative_method_value "${SPECULATIVE_METHOD:-}" 2>/dev/null || true)
  if [[ -n "$method" ]]; then
    printf '%s\n' "$method"
    return 0
  fi

  MTP_K=${MTP_K:-0}
  if [[ "$MTP_K" =~ ^[0-9]+$ ]] && (( MTP_K > 0 )); then
    printf 'mtp\n'
  fi
  # Explicit status: the trailing conditional must not leak `false` to
  # callers under `set -e`.
  return 0
}

effective_speculative_tokens() {
  local method tokens

  method=$(effective_speculative_method)
  if [[ "$method" == "none" ]]; then
    printf '0\n'
    return 0
  fi

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    tokens=$(json_config_field "$SPECULATIVE_CONFIG" num_speculative_tokens 2>/dev/null || true)
    if [[ "$tokens" =~ ^[0-9]+$ ]] && (( tokens > 0 )); then
      printf '%s\n' "$tokens"
      return 0
    fi
    printf '0\n'
    return 0
  fi

  tokens=${SPECULATIVE_TOKENS:-}
  if [[ "$tokens" =~ ^[0-9]+$ ]] && (( tokens > 0 )); then
    printf '%s\n' "$tokens"
    return 0
  fi

  tokens=${MTP_K:-0}
  if [[ "$tokens" =~ ^[0-9]+$ ]] && (( tokens > 0 )); then
    printf '%s\n' "$tokens"
    return 0
  fi

  case "$method" in
    dflash|dspark) printf '7\n' ;;
    mtp) printf '3\n' ;;
    *) printf '0\n' ;;
  esac
}

nemochonk_prefill_capture_sizes() {
  if [[ "${PP_SIZE:-1}" == 4 && "${MAX_BATCHED_TOKENS:-}" == 1024 ]]; then
    printf '1,4,8,1024'
  else
    printf '1,4,8'
  fi
}

nemochonk_decode_capture_sizes() {
  if [[ "${PP_SIZE:-1}" == 4 && "${MAX_NUM_SEQS:-}" == 2 ]]; then
    printf '1,2'
  else
    printf '1'
  fi
}

# Normalized graph policy mode: auto -> route recommendation (previous
# default fast), default -> conservative (previous normal), eager -> no graphs.
# Explicit piecewise/full_decode_only/full_and_piecewise override the route
# default. Returns 1 when the explicit policy is not supported by the route.
graph_cudagraph_mode() {
  local tokens=${1:-$(effective_speculative_tokens)}
  local method=${2:-$(effective_speculative_method)}
  local policy
  policy=$(graph_policy_value)
  if mode_is_safe || [[ "$policy" == eager ]] || [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then
    return 0
  fi
  case "$policy" in
    piecewise) printf 'PIECEWISE\n'; return 0 ;;
    full_decode_only) printf 'FULL_DECODE_ONLY\n'; return 0 ;;
    full_and_piecewise) printf 'FULL_AND_PIECEWISE\n'; return 0 ;;
    default)
      # Conservative: prefill graphs for speculative routes only; never
      # inherit the fast-only FULL_DECODE_ONLY route defaults.
      if [[ "$tokens" =~ ^[0-9]+$ ]] && (( tokens > 0 )) || [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
        printf 'PIECEWISE\n'
      fi
      return 0
      ;;
    auto) ;;
    *)
      echo "ERROR: invalid GRAPH_POLICY=$policy." >&2
      return 1
      ;;
  esac
  # auto: route-recommended graph policy (matches previous default fast).
  # Autoregressive routes with no explicit graph policy stay on upstream
  # defaults.
  if [[ "$tokens" =~ ^[0-9]+$ ]] && (( tokens == 0 )) && [[ -z "${SPECULATIVE_CONFIG:-}" ]]; then
    return 0
  fi
  if [[ -n "${FLASH_NEXT_ROUTE:-}" || "${MODEL_FAMILY:-}" == qwen4_moe ]]; then
    printf 'FULL_DECODE_ONLY\n'
  elif [[ "${MODEL_FAMILY:-}" == qwen35 && "${TP_SIZE:-}" == 2 &&
        "${MESSAGE_TYPE:-}" == text+image && "${KV_CACHE_DTYPE:-}" == turboquant_* &&
        "$method" == mtp ]]; then
    # FULL replay on this route can corrupt generation after an image prompt.
    printf 'PIECEWISE\n'
  elif [[ "$method" == dflash && "${MODEL_VARIANT:-}" == fp8 &&
          ( "${KV_CACHE_DTYPE:-}" == fp8 || "${MESSAGE_TYPE:-}" == text+image ) ]] &&
       is_docker_tp4_t10_qwen_profile; then
    # Reserve KV space for the 2x220K and 240K routes and capture decode.
    printf 'FULL_DECODE_ONLY\n'
  fi
}

# Legacy name kept for callers/tests: route default with no graph policy
# override. Returns the auto-policy mode (ignoring explicit graph overrides).
docker_default_cudagraph_mode() {
  local saved_policy=${GRAPH_POLICY:-}
  local out=""
  GRAPH_POLICY=auto
  out=$(graph_cudagraph_mode "${1:-$(effective_speculative_tokens)}" "${2:-$(effective_speculative_method)}" 2>/dev/null || true)
  GRAPH_POLICY=$saved_policy
  printf '%s' "$out"
}

resolved_graph_mode() {
  # Effective cudagraph_mode used by build_args, or empty for upstream
  # defaults (no --compilation-config emitted).
  local mode=""
  if [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
    printf '%s\n' "$(json_config_field "$COMPILATION_CONFIG_JSON" cudagraph_mode 2>/dev/null || printf 'custom')"
    return 0
  fi
  if mode_is_safe || [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then
    printf 'eager\n'
    return 0
  fi
  mode=$(graph_cudagraph_mode) || return 1
  printf '%s\n' "${mode:-upstream_defaults}"
}

current_cudagraph_capture_label() {
  local mode
  if [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then
    printf 'disabled\n'
  elif [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
    printf 'custom\n'
  elif type -t nemochonk_prefill_capture_sizes >/dev/null 2>&1 &&
       [[ "${MODEL_FAMILY:-}" == nemochonk && ( "$(effective_speculative_method)" == mtp ||
          ( "${PP_SIZE:-1}" == 4 && -z "${NEMO_KV_GPU_MIB:-}" ) ) ]] &&
       [[ "$(graph_policy_value)" != default && "$(graph_policy_value)" != eager &&
          "$(graph_policy_value)" != piecewise && "$(graph_policy_value)" != full_decode_only &&
          "$(graph_policy_value)" != full_and_piecewise ]]; then
    printf 'FULL_AND_PIECEWISE (prefill %s; decode %s)\n' "$(nemochonk_prefill_capture_sizes)" "$(nemochonk_decode_capture_sizes)"
  else
    mode=$(graph_cudagraph_mode) || mode=""
    case "$mode" in
      FULL_DECODE_ONLY) printf 'FULL_DECODE_ONLY (up to %s requests)\n' "${MAX_NUM_SEQS:-1}" ;;
      PIECEWISE) printf 'PIECEWISE\n' ;;
      FULL_AND_PIECEWISE) printf 'FULL_AND_PIECEWISE\n' ;;
      *) printf 'upstream defaults\n' ;;
    esac
  fi
}

spec_graph_policy_label() {
  local mode=""
  if [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
    printf 'custom'
    return 0
  fi
  if mode_is_safe || [[ "${ENFORCE_EAGER:-0}" == 1 ]] || [[ "$(graph_policy_value)" == eager ]]; then
    printf 'eager'
    return 0
  fi
  mode=$(graph_cudagraph_mode) || mode=""
  printf '%s' "${mode:-upstream defaults}"
}

default_speculative_attention_backend() {
  local method
  method=$(effective_speculative_method)
  [[ "$method" == "dflash" ]] || return 0
  printf 'TRITON_ATTN\n'
}

effective_speculative_attention_backend() {
  local backend

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    backend=$(json_config_field "$SPECULATIVE_CONFIG" attention_backend 2>/dev/null || true)
    if [[ -n "$backend" ]]; then
      printf '%s\n' "$backend"
      return 0
    fi
    default_speculative_attention_backend
    return 0
  fi

  backend=${SPECULATIVE_ATTENTION_BACKEND:-}
  if [[ -n "$backend" ]]; then
    printf '%s\n' "$backend"
    return 0
  fi

  default_speculative_attention_backend
}

effective_speculative_use_local_argmax_reduction() {
  local value

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    value=$(json_config_field "$SPECULATIVE_CONFIG" use_local_argmax_reduction 2>/dev/null || true)
    case "${value,,}" in
      1|true|yes|on)
        printf '1\n'
        ;;
      *)
        printf '0\n'
        ;;
    esac
    return 0
  fi

  value=${SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:-0}
  case "${value,,}" in
    1|true|yes|on)
      printf '1\n'
      ;;
    *)
      printf '0\n'
      ;;
  esac
}

effective_speculative_draft_sample_method() {
  local value

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    value=$(json_config_field "$SPECULATIVE_CONFIG" draft_sample_method 2>/dev/null || true)
  else
    value=${SPECULATIVE_DRAFT_SAMPLE_METHOD:-}
    if [[ -z "$value" && "${SPECULATIVE_METHOD:-}" == dspark ]]; then
      value=probabilistic
    fi
  fi
  case "${value,,}" in
    greedy|probabilistic)
      printf '%s\n' "${value,,}"
      ;;
    "")
      printf 'greedy\n'
      ;;
    *)
      printf '%s\n' "${value,,}"
      ;;
  esac
}

effective_speculative_kv_cache_dtype() {
  local value

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    value=$(json_config_field "$SPECULATIVE_CONFIG" kv_cache_dtype 2>/dev/null || true)
  else
    value=${SPECULATIVE_KV_CACHE_DTYPE:-}
  fi
  printf '%s\n' "${value,,}"
}

effective_speculative_draft_tp_size() {
  local value

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    value=$(json_config_field "$SPECULATIVE_CONFIG" draft_tensor_parallel_size 2>/dev/null || true)
  else
    value=${SPECULATIVE_DRAFT_TP_SIZE:-}
  fi
  if [[ -z "$value" ]]; then
    value=${TP_SIZE:-1}
  fi
  printf '%s\n' "$value"
}

trim_url_trailing_slash() {
  local value=${1:-}
  while [[ "$value" == */ ]]; do
    value=${value%/}
  done
  printf '%s\n' "$value"
}

normalize_hf_download_route_mode() {
  case "${1,,}" in
    ""|auto)
      printf 'auto\n'
      ;;
    official)
      printf 'official\n'
      ;;
    foreign|domestic|mirror)
      printf 'mirror\n'
      ;;
    *)
      printf '%s\n' "${1,,}"
      ;;
  esac
}

dflash_repo_model_ref() {
  local method ref
  method=$(effective_speculative_method)
  [[ "$method" == "dflash" ]] || return 1
  ref=$(effective_speculative_model)
  [[ -n "$ref" ]] || return 1
  case "$ref" in
    /*|./*|../*|~/*|file://*|http://*|https://*)
      return 1
      ;;
  esac
  [[ ! -e "$ref" ]] || return 1
  [[ "$ref" == */* ]] || return 1
  printf '%s\n' "$ref"
}

measure_network_url_ms() {
  local url=$1
  local timeout_seconds=${2:-6}
  local start end elapsed
  start=$(date +%s%3N)

  if command -v curl >/dev/null 2>&1; then
    curl -L --max-time "$timeout_seconds" --connect-timeout "$timeout_seconds" \
      --fail --silent --show-error --output /dev/null "$url" >/dev/null 2>&1 || return 1
  elif command -v wget >/dev/null 2>&1; then
    wget -q --timeout="$timeout_seconds" -O /dev/null "$url" >/dev/null 2>&1 || return 1
  else
    return 1
  fi

  end=$(date +%s%3N)
  elapsed=$((end - start))
  (( elapsed > 0 )) || elapsed=1
  printf '%s\n' "$elapsed"
}

probe_hf_download_route() {
  local mode=$1
  local endpoint=$2
  local timeout_seconds=${HF_PREFLIGHT_SAMPLE_TIMEOUT_SECONDS:-5}
  local probe_model=${HF_ROUTE_PROBE_MODEL:-openai-community/gpt2}
  local probe_url sample_ms

  endpoint=$(trim_url_trailing_slash "$endpoint")
  probe_url="$endpoint/api/models/$probe_model"
  if ! sample_ms=$(measure_network_url_ms "$probe_url" "$timeout_seconds"); then
    printf 'Preflight: DFlash %-8s route unavailable at %s\n' "$mode" "$probe_url" >&2
    return 1
  fi
  printf 'Preflight: DFlash %-8s route %5sms  %s\n' "$mode" "$sample_ms" "$probe_url" >&2
  printf '%s\t%s\t%s\n' "$sample_ms" "$mode" "$endpoint"
}

configure_dflash_download_route() {
  local mode selected_line line
  local -a measurements=()

  HF_ACTIVE_ENDPOINT=""
  HF_ROUTE_MODE_ACTIVE=""

  if ! dflash_repo_model_ref >/dev/null 2>&1; then
    return 0
  fi

  if [[ -n "${HF_ENDPOINT:-}" ]]; then
    HF_ACTIVE_ENDPOINT=$(trim_url_trailing_slash "$HF_ENDPOINT")
    HF_ROUTE_MODE_ACTIVE=custom
    return 0
  fi

  mode=$(normalize_hf_download_route_mode "${HF_DOWNLOAD_ROUTE_MODE:-auto}")
  case "$mode" in
    official)
      HF_ACTIVE_ENDPOINT=$(trim_url_trailing_slash "$HF_OFFICIAL_ENDPOINT")
      HF_ROUTE_MODE_ACTIVE=official
      return 0
      ;;
    mirror)
      HF_ACTIVE_ENDPOINT=$(trim_url_trailing_slash "$HF_MIRROR_ENDPOINT")
      HF_ROUTE_MODE_ACTIVE=mirror
      return 0
      ;;
    auto)
      ;;
    *)
      echo "ERROR: HF_DOWNLOAD_ROUTE_MODE must be auto, official, mirror, foreign, or domestic." >&2
      return 1
      ;;
  esac

  line=$(probe_hf_download_route official "$HF_OFFICIAL_ENDPOINT" || true)
  [[ -n "$line" ]] && measurements+=("$line")
  line=$(probe_hf_download_route mirror "$HF_MIRROR_ENDPOINT" || true)
  [[ -n "$line" ]] && measurements+=("$line")

  if ((${#measurements[@]} == 0)); then
    HF_ACTIVE_ENDPOINT=$(trim_url_trailing_slash "$HF_OFFICIAL_ENDPOINT")
    HF_ROUTE_MODE_ACTIVE=fallback-official
    echo "Preflight: no Hugging Face route probe succeeded; falling back to $HF_ACTIVE_ENDPOINT." >&2
    return 0
  fi

  selected_line=$(printf '%s\n' "${measurements[@]}" | sort -n -k1,1 | head -n 1)
  HF_ROUTE_MODE_ACTIVE=$(printf '%s\n' "$selected_line" | awk -F '\t' '{print $2}')
  HF_ACTIVE_ENDPOINT=$(printf '%s\n' "$selected_line" | awk -F '\t' '{print $3}')
}

current_dflash_download_route_label() {
  local mode

  if [[ "$(effective_speculative_method)" != "dflash" ]]; then
    printf 'n/a\n'
    return 0
  fi

  if ! dflash_repo_model_ref >/dev/null 2>&1; then
    printf 'local path\n'
    return 0
  fi

  if [[ -n "${HF_ACTIVE_ENDPOINT:-}" ]]; then
    printf '%s (%s)\n' "${HF_ROUTE_MODE_ACTIVE:-custom}" "$HF_ACTIVE_ENDPOINT"
    return 0
  fi

  if [[ -n "${HF_ENDPOINT:-}" ]]; then
    printf 'custom (%s)\n' "$(trim_url_trailing_slash "$HF_ENDPOINT")"
    return 0
  fi

  mode=$(normalize_hf_download_route_mode "${HF_DOWNLOAD_ROUTE_MODE:-auto}")
  case "$mode" in
    auto)
      printf 'auto (official/mirror probe at launch)\n'
      ;;
    official)
      printf 'pinned official (%s)\n' "$(trim_url_trailing_slash "$HF_OFFICIAL_ENDPOINT")"
      ;;
    mirror)
      printf 'pinned mirror (%s)\n' "$(trim_url_trailing_slash "$HF_MIRROR_ENDPOINT")"
      ;;
    *)
      printf 'invalid (%s)\n' "$mode"
      ;;
  esac
}

current_speculative_label() {
  local method tokens draft_path draft_ref suffix

  method=$(effective_speculative_method)
  tokens=$(effective_speculative_tokens)

  if [[ -z "$method" || ! "$tokens" =~ ^[0-9]+$ || "$tokens" == "0" ]]; then
    printf 'disabled\n'
    return 0
  fi

  suffix=""
  if [[ "$(effective_speculative_use_local_argmax_reduction)" == "1" ]]; then
    suffix="; local-argmax"
  fi

  if [[ "$method" == "dflash" ]]; then
    draft_path=$(effective_speculative_model)
    draft_ref=$draft_path
    draft_ref=${draft_ref:-draft-not-set}
    draft_ref=${draft_ref##*/}
    if is_dspine2_draft "$draft_path"; then
      printf 'dspine2/%s (%s%s)\n' "$tokens" "$draft_ref" "$suffix"
    elif is_dflash2_draft "$draft_path"; then
      printf 'dflash2/%s (%s%s)\n' "$tokens" "$draft_ref" "$suffix"
    else
      printf 'dflash/%s (%s%s)\n' "$tokens" "$draft_ref" "$suffix"
    fi
  else
    printf '%s/%s%s\n' "$method" "$tokens" "$suffix"
  fi
}

profile_speculative_label() {
  local file=$1
  local method tokens spec_json spec_model

  method=$(normalize_speculative_method_value "$(read_profile_value "$file" SPECULATIVE_METHOD)")
  tokens=$(read_profile_value "$file" SPECULATIVE_TOKENS)
  spec_json=$(read_profile_value "$file" SPECULATIVE_CONFIG)
  spec_model=$(read_profile_value "$file" SPECULATIVE_MODEL)

  if [[ -z "$method" && -n "$spec_json" ]]; then
    method=$(normalize_speculative_method_value "$(json_config_field "$spec_json" method 2>/dev/null || true)")
  fi
  if [[ -z "$spec_model" && -n "$spec_json" ]]; then
    spec_model=$(json_config_field "$spec_json" model 2>/dev/null || true)
  fi
  if [[ -z "$tokens" && -n "$spec_json" ]]; then
    tokens=$(json_config_field "$spec_json" num_speculative_tokens 2>/dev/null || true)
  fi
  if [[ -z "$tokens" ]]; then
    tokens=$(read_profile_value "$file" MTP_K)
  fi

  if [[ -z "$method" && -n "$spec_model" ]]; then
    method=$(infer_speculative_method_from_model_ref "$spec_model")
  fi
  if [[ -z "$method" && "$tokens" =~ ^[0-9]+$ ]] && (( tokens > 0 )); then
    method=mtp
  fi

  if [[ -z "$method" || ! "$tokens" =~ ^[0-9]+$ || "$tokens" == "0" ]]; then
    printf 'off\n'
    return 0
  fi

  if [[ "$method" == "dflash" ]]; then
    if is_dspine2_draft "$spec_model" ||
       { [[ -z "$spec_model" ]] && [[ "${file,,}" == *dspine2* ]]; }; then
      printf 'dspine2:%s\n' "$tokens"
    elif is_dflash2_draft "$spec_model"; then
      printf 'dflash2:%s\n' "$tokens"
    else
      printf 'dflash:%s\n' "$tokens"
    fi
  else
    printf '%s:%s\n' "$method" "$tokens"
  fi
}

ROUTE_PROFILE_KEYS=(
  MODE
  SAFETY_DIAGNOSTICS
  GRAPH_POLICY
  QWEN4_HC_SP
  LIVE_METRICS
  QWEN4_SM75_TUNING
  QWEN4_QSA_INDEXER_DECODE_WMMA
  QWEN4_SM75_DEFAULT_KV_SCALES
  QWEN4_QSA_PREFILL
  EXPERIMENTAL
  MODEL_FAMILY
  MODEL_VARIANT
  QUANTIZATION
  KV_CACHE_DTYPE
  KV_CACHE_MIB
  MUSE_PARALLEL
  MUSE_PP_LAYER_PARTITION
  QWEN4_PARALLEL
  QWEN4_PP_LAYER_PARTITION
  NEMO_KV_GPU_MIB
  NEMO_FLASHINFER_STAGING_MIB
  NEMO_INDEXER_PREFILL_MAX_TOKENS
  INKLING_PREFIX_TILE
  NEMO_PARALLEL
  NEMO_PP_LAYER_PARTITION
  VLLM_KV_CACHE_LAYOUT
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  DECODE_CONTEXT_PARALLEL_SIZE
  NCCL_P2P_LEVEL
  ENABLE_YARN
  MAX_MODEL_LEN
  GPU_UTIL
  MAX_BATCHED_TOKENS
  MAX_NUM_SEQS
  LONG_PREFILL_TOKEN_THRESHOLD
  NO_ASYNC_SCHEDULING
  SPECULATIVE_METHOD
  SPECULATIVE_MODEL
  QWEN4_LOOP
  QWEN4_MOE_TOP_K
  QWEN4_MOE_NORM_CALIBRATION
  SPECULATIVE_TOKENS
  SPECULATIVE_DRAFT_SAMPLE_METHOD
  MESSAGE_TYPE
  MM_PROCESSOR_KWARGS
  SKIP_MM_PROFILING
  VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE
  VLLM_DFLASH_PREP_SEQ_LENS
  VLLM_TRITON_NONCAUSAL_SPLITK
  VLLM_SM75_WINT8_LINEAR
)

PROFILE_RESET_KEYS=(
  SAFETY_DIAGNOSTICS
  GRAPH_POLICY
  QWEN4_HC_SP
  LIVE_METRICS
  QWEN4_SM75_TUNING
  QWEN4_QSA_INDEXER_DECODE_WMMA
  QWEN4_SM75_DEFAULT_KV_SCALES
  QWEN4_QSA_PREFILL
  EXPERIMENTAL
  MODEL_FAMILY
  MODEL_VARIANT
  QUANTIZATION
  KV_CACHE_DTYPE
  KV_CACHE_MIB
  MUSE_PARALLEL
  MUSE_PP_LAYER_PARTITION
  QWEN4_PARALLEL
  QWEN4_PP_LAYER_PARTITION
  NEMO_KV_GPU_MIB
  NEMO_FLASHINFER_STAGING_MIB
  NEMO_INDEXER_PREFILL_MAX_TOKENS
  INKLING_PREFIX_TILE
  NEMO_PARALLEL
  NEMO_PP_LAYER_PARTITION
  VLLM_KV_CACHE_LAYOUT
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  DECODE_CONTEXT_PARALLEL_SIZE
  NCCL_P2P_LEVEL
  ENABLE_YARN
  MAX_MODEL_LEN
  GPU_UTIL
  MAX_BATCHED_TOKENS
  MAX_NUM_SEQS
  LONG_PREFILL_TOKEN_THRESHOLD
  NO_ASYNC_SCHEDULING
  SPECULATIVE_METHOD
  QWEN4_LOOP
  QWEN4_MOE_TOP_K
  QWEN4_MOE_NORM_CALIBRATION
  SPECULATIVE_TOKENS
  SPECULATIVE_DRAFT_SAMPLE_METHOD
  MESSAGE_TYPE
  MM_PROCESSOR_KWARGS
  SKIP_MM_PROFILING
  VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE
  VLLM_DFLASH_PREP_SEQ_LENS
  VLLM_TRITON_NONCAUSAL_SPLITK
  VLLM_SM75_WINT8_LINEAR
)

# Tracks the optional MODE value installed by the last profile. This lets a
# later mode-less profile preserve the launcher's current mode without
# retaining an explicit MODE from an older profile.
PROFILE_MODE_APPLIED=0
PROFILE_MODE_PREVIOUS=

NON_INTERACTIVE_CONFIG_KEYS=(
  MODEL_DIR
  SERVED_NAME
  SPECULATIVE_MODEL
  PER_REQUEST_SPEC_DECODE_METRICS
  PREFILL_SCHEDULE_INTERVAL
  PROFILE_DIR
  PROFILE
  PROFILE_FILE
  PLE_PLACEMENT
  QWEN4_LOOP_ADAPTER
  GGUF_QSA_CPU_GIB
  GGUF_QSA_GPU_MIB
  GGUF_EXPERT_CPU_GIB
  GGUF_EXPERT_CACHE_SLOTS
  GGUF_FILE
  GGUF_MM_PROJ
  MODE
  SAFETY_DIAGNOSTICS
  GRAPH_POLICY
  QWEN4_HC_SP
  LIVE_METRICS
  QWEN4_SM75_TUNING
  QWEN4_QSA_INDEXER_DECODE_WMMA
  QWEN4_SM75_DEFAULT_KV_SCALES
  FORCE_SM75_FEATURES
  OPTIMIZATION_LEVEL
  PORT
  SERVICE_SCOPE
  API_ALLOWED_ORIGINS
  GPU_DEVICES
  DP_SIZE
  TP_SIZE
  PP_SIZE
  CHAT_TEMPLATE_FILE
  CHAT_TEMPLATE_PRESET
  TEMPLATE_DIR
  REASONING_PARSER
  DEFAULT_CHAT_TEMPLATE_KWARGS
  THINKING_HISTORY
  REASONING_MODE
  REASONING_BUDGET
  REPETITION_PENALTY
  ENABLE_AUTO_TOOL_CHOICE
  TOOL_CALL_PARSER
  TOOL_PARSER_PLUGIN
  ENABLE_PREFIX_CACHING
  PREFIX_CACHE_RETENTION_INTERVAL
  PREFIX_CACHE_NEXT_TURN_RETENTION
  KV_DISK_CACHE_DIR
  KV_DISK_CPU_BYTES
  KV_DISK_CACHE_SCOPE
  KV_DISK_CACHE_RATIO
  KV_DISK_CACHE_MIN_TOKENS
  ENABLE_YARN
  ENABLE_PROMPT_TOKENS_DETAILS
  DISABLE_PREFIX_CACHING
  VLLM_ENFORCE_STRICT_TOOL_CALLING
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  VLLM_DFLASH_PREP_SEQ_LENS
  MAMBA_CACHE_MODE
  ENFORCE_EAGER
  ACTIVATION_STEERING
  ACTIVATION_STEERING_VECTORS
  ACTIVATION_STEERING_CAPTURE
  CUSTOM_ALL_REDUCE_MODE
  ALLOW_KV_OVERSUBSCRIPTION
  DISABLE_LOG_STATS
  RUNTIME_ROOT
  LOG_DIR
  STATE_FILE
  START_TIMEOUT
  MM_IMAGE_LIMIT
  MM_LIMIT_JSON
  CUDA_VISIBLE_DEVICES
  CUDA_DEVICE_ORDER
  MUSE_INT4_FLASHINFER_STAGING_MIB
)

NON_INTERACTIVE_BOOLEAN_KEYS=(
  LANGUAGE_MODEL_ONLY
  SKIP_MM_PROFILING
  ENABLE_AUTO_TOOL_CHOICE
  ENABLE_PREFIX_CACHING
  PREFIX_CACHE_NEXT_TURN_RETENTION
  REPETITION_PENALTY
  ENABLE_YARN
  ENABLE_PROMPT_TOKENS_DETAILS
  DISABLE_PREFIX_CACHING
  QWEN4_QSA_INDEXER_DECODE_WMMA
  QWEN4_SM75_DEFAULT_KV_SCALES
  VLLM_ENFORCE_STRICT_TOOL_CALLING
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  ENFORCE_EAGER
  ACTIVATION_STEERING
  NO_ASYNC_SCHEDULING
  DISABLE_HYBRID_KV_CACHE_MANAGER
  DISABLE_CUSTOM_ALL_REDUCE
  ALLOW_KV_OVERSUBSCRIPTION
  DISABLE_LOG_STATS
  VLLM_ALLOW_LONG_MAX_MODEL_LEN
  VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE
  VLLM_INT8KV_FA_CASCADE_DEQUANT
  VLLM_INT8KV_FA_CONTINUATION_DEQUANT
  VLLM_INT8KV_FA_PREFILL
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION
  FORCE_SM75_FEATURES
)

# User-facing settings that are not route-profile keys.  Instance presets
# capture these in addition to anything explicitly passed through --set so a
# saved service keeps its model paths, endpoint, topology and chat defaults.
INSTANCE_PRESET_EXTRA_KEYS=(
  MODEL_DIR
  SERVED_NAME
  SPECULATIVE_MODEL
  PER_REQUEST_SPEC_DECODE_METRICS
  PREFILL_SCHEDULE_INTERVAL
  PLE_PLACEMENT
  QWEN4_LOOP_ADAPTER
  GGUF_QSA_CPU_GIB
  GGUF_QSA_GPU_MIB
  GGUF_EXPERT_CPU_GIB
  GGUF_EXPERT_CACHE_SLOTS
  GGUF_FILE
  GGUF_MM_PROJ
  OPTIMIZATION_LEVEL
  PORT
  SERVICE_SCOPE
  API_ALLOWED_ORIGINS
  GPU_DEVICES
  TP_SIZE
  PP_SIZE
  DP_SIZE
  CHAT_TEMPLATE_FILE
  CHAT_TEMPLATE_PRESET
  REASONING_PARSER
  DEFAULT_CHAT_TEMPLATE_KWARGS
  THINKING_HISTORY
  REASONING_MODE
  REASONING_BUDGET
  REPETITION_PENALTY
  ENABLE_AUTO_TOOL_CHOICE
  TOOL_CALL_PARSER
  TOOL_PARSER_PLUGIN
  ENABLE_PREFIX_CACHING
  PREFIX_CACHE_RETENTION_INTERVAL
  PREFIX_CACHE_NEXT_TURN_RETENTION
  KV_DISK_CACHE_DIR
  KV_DISK_CPU_BYTES
  ENABLE_PROMPT_TOKENS_DETAILS
  DISABLE_PREFIX_CACHING
  VLLM_ENFORCE_STRICT_TOOL_CALLING
  MAMBA_CACHE_MODE
  ENFORCE_EAGER
  ACTIVATION_STEERING
  ACTIVATION_STEERING_VECTORS
  ACTIVATION_STEERING_CAPTURE
  CUSTOM_ALL_REDUCE_MODE
  DISABLE_LOG_STATS
  START_TIMEOUT
  MUSE_INT4_FLASHINFER_STAGING_MIB
  MM_IMAGE_LIMIT
  MM_LIMIT_JSON
  CUDA_VISIBLE_DEVICES
  CUDA_DEVICE_ORDER
  LANGUAGE_MODEL_ONLY
  DISABLE_HYBRID_KV_CACHE_MANAGER
  DISABLE_CUSTOM_ALL_REDUCE
  VLLM_ALLOW_LONG_MAX_MODEL_LEN
  VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE
  VLLM_INT8KV_FA_CASCADE_DEQUANT
  VLLM_INT8KV_FA_CONTINUATION_DEQUANT
  VLLM_INT8KV_FA_PREFILL
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION
  VLLM_DFLASH_PREP_SEQ_LENS
  SPECULATIVE_DRAFT_TP_SIZE
  SPECULATIVE_MAX_MODEL_LEN
  SPECULATIVE_ATTENTION_BACKEND
  SPECULATIVE_KV_CACHE_DTYPE
  MTP_K
  HF_OVERRIDES_JSON
  ADDITIONAL_CONFIG_JSON
  SPECULATIVE_CONFIG
  COMPILATION_CONFIG_JSON
  ATTENTION_BACKEND
  HF_ROUTE_MODE
  HF_DOWNLOAD_ROUTE_MODE
  HF_ENDPOINT
  HF_ACTIVE_ENDPOINT
  HF_OFFICIAL_ENDPOINT
  HF_MIRROR_ENDPOINT
  SKIP_STARTUP_SMOKE
  VLLM_SM75_PREFER_HUMMING
  DEEPSEEK_MARLIN
  PROFILE
  PROFILE_FILE
)

declare -A CONFIG_FLAG_TO_KEY=()
declare -A CONFIG_KNOWN_KEYS=()
declare -A CONFIG_BOOLEAN_KEYS=()
declare -A CONFIG_OVERRIDE_SOURCE=()
declare -A CONFIG_OVERRIDE_UNSET=()
CONFIG_REGISTRY_INITIALIZED=0
# Overrides that were registered from the exported environment. Mode-derived
# keys are never treated as user overrides: apply_mode recomputes them from
# MODE on every run (prevents safe<->fast stickiness).
declare -A CONFIG_ENV_OVERRIDES=()

config_key_to_flag() {
  local key=${1,,}
  key=${key//_/-}
  printf -- '--%s\n' "$key"
}

normalize_config_key() {
  local raw=${1#--}
  local key=${raw//-/_}
  key=${key^^}
  [[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || die "Invalid config key: $1"
  printf '%s\n' "$key"
}

normalize_custom_all_reduce_mode() {
  case "${1,,}" in
    ""|auto)
      printf 'auto\n'
      ;;
    off)
      printf 'off\n'
      ;;
    *)
      return 1
      ;;
  esac
}

current_custom_all_reduce_label() {
  local mode=""

  if [[ -n "${CUSTOM_ALL_REDUCE_MODE:-}" ]]; then
    mode=$(normalize_custom_all_reduce_mode "$CUSTOM_ALL_REDUCE_MODE") || {
      printf 'invalid (%s)\n' "$CUSTOM_ALL_REDUCE_MODE"
      return 0
    }
    if [[ "$mode" == off ]]; then
      printf 'off\n'
      return 0
    fi
  elif [[ "${DISABLE_CUSTOM_ALL_REDUCE:-0}" == 1 ]]; then
    printf 'off (legacy setting)\n'
    return 0
  fi
  if [[ -n "${FLASH_NEXT_ROUTE:-}" ]]; then
    if [[ "${NCCL_P2P_DISABLE:-0}" == 1 || "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}" == 0 ]]; then
      printf 'NCCL\n'
    else
      printf 'FlashInfer PCIe IPC with NCCL fallback\n'
    fi
    return 0
  fi
  if [[ "${NCCL_P2P_DISABLE:-0}" == 1 ||
        "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}" == 0 ]]; then
    if (( ${TP_SIZE:-1} > 1 )); then
      printf 'NCCL\n'
      return 0
    fi
  elif [[ "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-}" == 1 ]] ||
       docker_pcie_ipc_auto_eligible 2>/dev/null; then
    printf 'FlashInfer PCIe IPC with NCCL fallback\n'
    return 0
  fi
  if [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
    printf 'auto (P2P check, NCCL fallback)\n'
    return 0
  fi
  if [[ "$mode" == auto ]]; then
    printf 'auto (TP NVLink/XGMI + P2P)\n'
  else
    printf 'auto (legacy default)\n'
  fi
}

init_config_registry() {
  [[ "$CONFIG_REGISTRY_INITIALIZED" == "1" ]] && return 0

  local key
  for key in "${ROUTE_PROFILE_KEYS[@]}" "${NON_INTERACTIVE_CONFIG_KEYS[@]}"; do
    [[ -n "$key" ]] || continue
    CONFIG_KNOWN_KEYS["$key"]=1
    CONFIG_FLAG_TO_KEY["$(config_key_to_flag "$key")"]="$key"
  done
  for key in "${NON_INTERACTIVE_BOOLEAN_KEYS[@]}"; do
    [[ -n "$key" ]] || continue
    CONFIG_BOOLEAN_KEYS["$key"]=1
  done
  CONFIG_REGISTRY_INITIALIZED=1
}

config_key_has_override() {
  local key=$1
  [[ -n "${CONFIG_OVERRIDE_SOURCE[$key]+x}" ]]
}

mode_key_is_derived() {
  local key=$1 item
  for item in "${MODE_DERIVED_KEYS[@]}"; do
    [[ "$item" == "$key" ]] && return 0
  done
  return 1
}

mode_key_is_user_override() {
  # An explicit CLI / --set / interactive override (source != env), still set
  # (not unset via --unset), and not a mode-derived value supplied only via env.
  # QWEN4_SM75_TUNING is a real explicit axis (auto|0|1) in addition to being
  # the resolved internal flag, so an exported value is honored.
  local key=$1
  config_key_has_explicit_value "$key" || return 1
  if [[ "$key" == QWEN4_SM75_TUNING ]]; then
    return 0
  fi
  [[ "${CONFIG_OVERRIDE_SOURCE[$key]:-}" == env ]] && return 1
  if mode_key_is_derived "$key" && var_is_inherited_env "$key"; then
    return 1
  fi
  return 0
}

var_is_inherited_env() {
  # True when KEY was present in the environment this process inherited.
  local key=$1 entry
  [[ -r "/proc/$$/environ" ]] || return 1
  while IFS= read -r -d '' entry; do
    [[ "${entry%%=*}" == "$key" ]] && return 0
  done <"/proc/$$/environ"
  return 1
}

mode_override_honored() {
  local key=$1
  mode_key_is_user_override "$key"
}

mode_clear_derived_values() {
  # Reset every mode-derived setting before applying MODE so values from a
  # previous mode, profile, saved state or exported env never stick. Explicit
  # CLI/--set overrides are preserved (safe mode then overrides them).
  local key
  for key in "${MODE_DERIVED_KEYS[@]}"; do
    mode_key_is_user_override "$key" && continue
    unset "$key"
  done
}
config_key_has_explicit_value() {
  local key=$1
  if [[ -n "${SM75_GATE_SUPPRESSED_SET[$key]+x}" ]]; then
    return 1
  fi
  [[ -n "${CONFIG_OVERRIDE_SOURCE[$key]+x}" && -z "${CONFIG_OVERRIDE_UNSET[$key]+x}" ]]
}

config_key_is_boolean() {
  local key=$1
  [[ -n "${CONFIG_BOOLEAN_KEYS[$key]+x}" ]]
}

env_var_is_exported() {
  printenv "$1" >/dev/null 2>&1
}

set_config_override() {
  local key=$1
  local value=$2
  local source=${3:-cli}

  printf -v "$key" '%s' "$value"
  export "$key"
  CONFIG_OVERRIDE_SOURCE["$key"]="$source"
  unset "CONFIG_OVERRIDE_UNSET[$key]"
  unset "CONFIG_ENV_OVERRIDES[$key]"
}

unset_config_override() {
  local key=$1
  local source=${2:-cli}

  unset "$key"
  CONFIG_OVERRIDE_SOURCE["$key"]="$source"
  CONFIG_OVERRIDE_UNSET["$key"]=1
}

config_key_from_flag() {
  local flag=$1
  local key=${CONFIG_FLAG_TO_KEY[$flag]:-}
  [[ -n "$key" ]] || return 1
  printf '%s\n' "$key"
}

config_key_is_engine_internal() {
  case "$1" in
    GPU_CAPS_CACHE_*|SELECTED_GPU_CAPS_VALUE|EFFECTIVE_ARCH_MODE|\
    EFFECTIVE_GPU_ARCH_*|EFFECTIVE_GPU_CAPS_DISPLAY|\
    EFFECTIVE_SM75_FEATURES_ENABLED|SM75_GATE_*)
      return 0 ;;
  esac
  return 1
}

parse_set_assignment() {
  local assignment=$1
  local source=${2:-cli}
  local key value

  [[ "$assignment" == *=* ]] || die "--set expects KEY=VALUE."
  key=$(normalize_config_key "${assignment%%=*}")
  if config_key_is_engine_internal "$key"; then
    die "--set cannot override internal launcher key: ${key}."
  fi
  value=${assignment#*=}
  set_config_override "$key" "$value" "$source"
}

register_env_config_overrides() {
  init_config_registry

  local key previous_source
  for key in "${!CONFIG_KNOWN_KEYS[@]}"; do
    env_var_is_exported "$key" || continue
    config_key_has_override "$key" && continue
    CONFIG_OVERRIDE_SOURCE["$key"]=env
    CONFIG_ENV_OVERRIDES["$key"]=1
    case "$key" in
      QWEN4_SM75_TUNING) QWEN4_SM75_TUNING_SOURCE=env ;;
      LIVE_METRICS) LIVE_METRICS_EXPLICIT=1 ;;
    esac
    if [[ -z "${!key:-}" ]]; then
      CONFIG_OVERRIDE_UNSET["$key"]=1
    fi
  done
  # Derived keys are never user overrides when they come from the exported
  # environment: drop them so apply_runtime_policy recomputes them. Exception:
  # the legacy DISABLE_LOG_STATS env alias is still read (deprecated) to let a
  # user opt into/out of live metrics.
  for key in "${MODE_DERIVED_KEYS[@]}"; do
    [[ "${CONFIG_OVERRIDE_SOURCE[$key]:-}" == env ]] || continue
    if [[ "$key" == DISABLE_LOG_STATS ]]; then
      DISABLE_LOG_STATS_LEGACY_ENV=${DISABLE_LOG_STATS:-}
      continue
    fi
    if [[ "$key" == QWEN4_SM75_TUNING ]]; then
      # QWEN4_SM75_TUNING is an explicit axis (auto|0|1) and also the
      # resolved internal flag; do not drop an exported value.
      continue
    fi
    unset "CONFIG_OVERRIDE_SOURCE[$key]" "CONFIG_OVERRIDE_UNSET[$key]" "CONFIG_ENV_OVERRIDES[$key]"
    unset "$key" || true
  done
}

apply_launcher_path_defaults() {
  RUNTIME_ROOT=${RUNTIME_ROOT:-"$MANAGER_ROOT"}
  PROFILE_DIR=${PROFILE_DIR:-"$MANAGER_ROOT/profiles"}
  LOG_DIR=${LOG_DIR:-"$MANAGER_ROOT/run-logs"}

  if config_key_has_override PROFILE_DIR && ! config_key_has_explicit_value TEMPLATE_DIR; then
    TEMPLATE_DIR="$PROFILE_DIR/templates"
  fi
  TEMPLATE_DIR=${TEMPLATE_DIR:-"$PROFILE_DIR/templates"}

  if config_key_has_override LOG_DIR && ! config_key_has_explicit_value STATE_FILE; then
    STATE_FILE="$LOG_DIR/start-manager.state"
  fi
  STATE_FILE=${STATE_FILE:-"$LOG_DIR/start-manager.state"}
}

parse_launcher_args() {
  init_config_registry

  local arg key value
  while (($#)); do
    arg=$1
    shift
    case "$arg" in
      --non-interactive)
        NON_INTERACTIVE=1
        ;;
      --print-config)
        PRINT_CONFIG=1
        NON_INTERACTIVE=1
        ;;
      --preflight)
        PREFLIGHT=1
        NON_INTERACTIVE=1
        ;;
      --preflight-json)
        PREFLIGHT=1
        PREFLIGHT_JSON=1
        NON_INTERACTIVE=1
        ;;
      --monitor)
        MONITOR_MODE=1
        ;;
      --monitor-once)
        MONITOR_MODE=1
        MONITOR_ONCE=1
        ;;
      --console|--tui)
        CONSOLE_MODE=1
        CONSOLE_ARGS=("$@")
        break
        ;;
      --classic)
        CONSOLE_MODE=0
        LAUNCHER_CLASSIC=1
        ;;
      --instance-preset)
        (($#)) || die "--instance-preset expects NAME or PATH."
        INSTANCE_PRESET_LOAD=$1
        shift
        NON_INTERACTIVE=1
        ;;
      --instance-preset=*)
        INSTANCE_PRESET_LOAD=${arg#--instance-preset=}
        [[ -n "$INSTANCE_PRESET_LOAD" ]] || die "--instance-preset expects NAME or PATH."
        NON_INTERACTIVE=1
        ;;
      --save-instance-preset)
        (($#)) || die "--save-instance-preset expects NAME."
        INSTANCE_PRESET_SAVE=$1
        shift
        NON_INTERACTIVE=1
        ;;
      --save-instance-preset=*)
        INSTANCE_PRESET_SAVE=${arg#--save-instance-preset=}
        [[ -n "$INSTANCE_PRESET_SAVE" ]] || die "--save-instance-preset expects NAME."
        NON_INTERACTIVE=1
        ;;
      --list-instance-presets)
        INSTANCE_PRESET_LIST=1
        NON_INTERACTIVE=1
        ;;
      --delete-instance-preset)
        (($#)) || die "--delete-instance-preset expects NAME."
        INSTANCE_PRESET_DELETE=$1
        shift
        NON_INTERACTIVE=1
        ;;
      --delete-instance-preset=*)
        INSTANCE_PRESET_DELETE=${arg#--delete-instance-preset=}
        [[ -n "$INSTANCE_PRESET_DELETE" ]] || die "--delete-instance-preset expects NAME."
        NON_INTERACTIVE=1
        ;;
      --export-instance-preset)
        (($# >= 2)) || die "--export-instance-preset expects NAME and DESTINATION."
        INSTANCE_PRESET_EXPORT_NAME=$1
        INSTANCE_PRESET_EXPORT_PATH=$2
        shift 2
        NON_INTERACTIVE=1
        ;;
      --import-instance-preset)
        (($#)) || die "--import-instance-preset expects FILE."
        INSTANCE_PRESET_IMPORT=$1
        shift
        NON_INTERACTIVE=1
        ;;
      --import-instance-preset=*)
        INSTANCE_PRESET_IMPORT=${arg#--import-instance-preset=}
        [[ -n "$INSTANCE_PRESET_IMPORT" ]] || die "--import-instance-preset expects FILE."
        NON_INTERACTIVE=1
        ;;
      --instance-preset-name)
        (($#)) || die "--instance-preset-name expects NAME."
        INSTANCE_PRESET_NAME=$1
        shift
        ;;
      --instance-preset-name=*)
        INSTANCE_PRESET_NAME=${arg#--instance-preset-name=}
        ;;
      --mode)
        (($#)) || die "--mode expects safe, normal, fast, or aggressive."
        set_config_override MODE "$1" cli
        shift
        NON_INTERACTIVE=1
        ;;
      --mode=*)
        set_config_override MODE "${arg#--mode=}" cli
        NON_INTERACTIVE=1
        ;;
      --graph-policy)
        (($#)) || die "--graph-policy expects a value."
        set_config_override GRAPH_POLICY "$1" cli
        shift
        NON_INTERACTIVE=1
        ;;
      --graph-policy=*)
        set_config_override GRAPH_POLICY "${arg#--graph-policy=}" cli
        NON_INTERACTIVE=1
        ;;
      --safety-diagnostics)
        set_config_override SAFETY_DIAGNOSTICS 1 cli
        NON_INTERACTIVE=1
        ;;
      --safe-diagnostics)
        set_config_override SAFETY_DIAGNOSTICS 1 cli
        NON_INTERACTIVE=1
        ;;
      --no-safe-diagnostics)
        set_config_override SAFETY_DIAGNOSTICS 0 cli
        NON_INTERACTIVE=1
        ;;
      --no-safety-diagnostics)
        set_config_override SAFETY_DIAGNOSTICS 0 cli
        NON_INTERACTIVE=1
        ;;
      --live-metrics)
        set_config_override LIVE_METRICS 1 cli
        NON_INTERACTIVE=1
        ;;
      --no-live-metrics)
        set_config_override LIVE_METRICS 0 cli
        NON_INTERACTIVE=1
        ;;
      --no-repetition-penalty)
        set_config_override REPETITION_PENALTY 0 cli
        NON_INTERACTIVE=1
        ;;
      --force-sm75-features)
        set_config_override FORCE_SM75_FEATURES 1 cli
        NON_INTERACTIVE=1
        ;;
      --no-force-sm75-features)
        set_config_override FORCE_SM75_FEATURES 0 cli
        NON_INTERACTIVE=1
        ;;
      --set)
        (($#)) || die "--set expects KEY=VALUE."
        parse_set_assignment "$1" cli
        shift
        NON_INTERACTIVE=1
        ;;
      --set=*)
        parse_set_assignment "${arg#--set=}" cli
        NON_INTERACTIVE=1
        ;;
      --unset)
        (($#)) || die "--unset expects KEY."
        key=$(normalize_config_key "$1")
        unset_config_override "$key" cli
        shift
        NON_INTERACTIVE=1
        ;;
      --unset=*)
        key=$(normalize_config_key "${arg#--unset=}")
        unset_config_override "$key" cli
        NON_INTERACTIVE=1
        ;;
      --*=*)
        key=$(config_key_from_flag "${arg%%=*}") || die "Unknown option: ${arg%%=*}"
        value=${arg#*=}
        set_config_override "$key" "$value" cli
        NON_INTERACTIVE=1
        ;;
      --*)
        key=$(config_key_from_flag "$arg") || die "Unknown option: $arg"
        if config_key_is_boolean "$key" && { (($# == 0)) || [[ "${1:-}" == --* ]]; }; then
          value=1
        else
          (($#)) || die "Option $arg expects a value."
          value=$1
          shift
        fi
        set_config_override "$key" "$value" cli
        NON_INTERACTIVE=1
        ;;
      *)
        die "Unknown positional argument: $arg"
        ;;
    esac
  done
}

instance_preset_helper() {
  python3 "$INSTANCE_PRESET_HELPER" "$@"
}

validate_instance_preset_options() {
  local actions=0
  [[ "$INSTANCE_PRESET_LIST" == "1" ]] && actions=$((actions + 1))
  [[ -n "$INSTANCE_PRESET_DELETE" ]] && actions=$((actions + 1))
  [[ -n "$INSTANCE_PRESET_EXPORT_NAME" ]] && actions=$((actions + 1))
  [[ -n "$INSTANCE_PRESET_IMPORT" ]] && actions=$((actions + 1))
  [[ -n "$INSTANCE_PRESET_SAVE" ]] && actions=$((actions + 1))
  (( actions <= 1 )) || die "Choose only one instance preset save/import/export/list/delete action."
  if [[ -n "$INSTANCE_PRESET_NAME" && -z "$INSTANCE_PRESET_IMPORT" ]]; then
    die "--instance-preset-name is only supported with --import-instance-preset."
  fi
}

load_instance_preset() {
  local request=$1 path key value explicit_key route_key hard_override
  local -A preset_explicit=()

  if ! path=$(instance_preset_helper path "$request"); then
    echo "ERROR: Could not load instance preset: $request" >&2
    return 1
  fi

  while IFS= read -r explicit_key; do
    [[ -n "$explicit_key" ]] || continue
    preset_explicit["$explicit_key"]=1
  done < <(instance_preset_helper emit-explicit "$path")

  # Preset values are emitted as NUL-separated key/value pairs by the trusted
  # helper, so arbitrary paths and JSON values never need shell evaluation.
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    if [[ "$key" == "FORCE_SM75_FEATURES" ]]; then
      # Risk acknowledgement is per-instance, never part of a portable preset.
      continue
    fi
    if config_key_is_engine_internal "$key"; then
      continue
    fi
    if config_key_has_override "$key"; then
      continue
    fi
    hard_override=0
    if [[ "$key" == PROFILE || "$key" == PROFILE_FILE || -n "${preset_explicit[$key]+x}" ]]; then
      hard_override=1
    else
      for route_key in "${ROUTE_PROFILE_KEYS[@]}"; do
        if [[ "$key" == "$route_key" ]]; then
          hard_override=1
          break
        fi
      done
    fi
    # Presence-sensitive neutral defaults must not become explicit overrides;
    # otherwise MTP/DFlash validation would reject a valid saved route.
    case "$key:$value" in
      SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:0|SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:|SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:0|SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:|MTP_K:0|MTP_K:)
        hard_override=0
        ;;
    esac
    if (( hard_override )); then
      set_config_override "$key" "$value" preset
    else
      printf -v "$key" '%s' "$value"
      export "$key"
    fi
  done < <(instance_preset_helper emit-nul "$path")
  if ! config_key_has_override FORCE_SM75_FEATURES; then
    FORCE_SM75_FEATURES=0
  fi

  if [[ -n "${PROFILE:-}${PROFILE_FILE:-}" ]] && ! resolve_profile_file >/dev/null 2>&1; then
    echo "WARNING: Instance preset '$request' references unavailable profile '${PROFILE_FILE:-$PROFILE}'; using its saved self-contained settings." >&2
    unset PROFILE PROFILE_FILE
    unset "CONFIG_OVERRIDE_SOURCE[PROFILE]" "CONFIG_OVERRIDE_SOURCE[PROFILE_FILE]" 2>/dev/null || true
  fi
}

resolve_instance_preset_defaults() {
  MODE=${MODE:-fast}
  PORT=${PORT:-8000}
  SERVICE_SCOPE=${SERVICE_SCOPE:-local}
  START_TIMEOUT=${START_TIMEOUT:-900}
  PP_SIZE=${PP_SIZE:-1}
}

emit_instance_preset_pairs() {
  local key
  local -A seen=()
  local -a override_keys=()

  for key in \
    "${ROUTE_PROFILE_KEYS[@]}" \
    "${NON_INTERACTIVE_CONFIG_KEYS[@]}" \
    "${NON_INTERACTIVE_BOOLEAN_KEYS[@]}" \
    "${INSTANCE_PRESET_EXTRA_KEYS[@]}"; do
    [[ -n "$key" && -z "${seen[$key]:-}" ]] || continue
    [[ "$key" == "FORCE_SM75_FEATURES" ]] && continue
    config_key_is_engine_internal "$key" && continue
    seen[$key]=1
    [[ ${!key+x} ]] || continue
    if [[ -z "${!key:-}" && -z "${CONFIG_OVERRIDE_SOURCE[$key]+x}" ]]; then
      continue
    fi
    printf '%s\0%s\0' "$key" "${!key}"
  done

  if ((${#CONFIG_OVERRIDE_SOURCE[@]})); then
    mapfile -t override_keys < <(printf '%s\n' "${!CONFIG_OVERRIDE_SOURCE[@]}" | sort -u)
    for key in "${override_keys[@]}"; do
      [[ "$key" =~ ^[A-Z][A-Z0-9_]*$ ]] || continue
      [[ "$key" == "FORCE_SM75_FEATURES" ]] && continue
      config_key_is_engine_internal "$key" && continue
      [[ -z "${seen[$key]:-}" && ${!key+x} ]] || continue
      seen[$key]=1
      printf '%s\0%s\0' "$key" "${!key}"
    done
  fi
}

save_instance_preset() {
  local name=$1 explicit=""
  local -a override_keys=()
  resolve_instance_preset_defaults
  if ((${#CONFIG_OVERRIDE_SOURCE[@]})); then
    mapfile -t override_keys < <(printf '%s\n' "${!CONFIG_OVERRIDE_SOURCE[@]}" | sort -u)
    explicit=$(printf '%s\n' "${override_keys[@]}" | grep -v '^FORCE_SM75_FEATURES$' | paste -sd ' ' - || true)
  fi
  emit_instance_preset_pairs | instance_preset_helper save \
    --name "$name" \
    --launcher-version "${VERSION:-}" \
    --explicit "$explicit"
}

reset_route_profile_fields() {
  local key
  for key in "${PROFILE_RESET_KEYS[@]}"; do
    config_key_has_override "$key" && continue
    unset "$key"
  done
}

profile_key_supported_for_family() {
  local key=$1
  local family=$2
  case "$key" in
    MUSE_PARALLEL|MUSE_PP_LAYER_PARTITION)
      [[ "$family" == muse_glimmer ]]
      ;;
    QWEN4_PARALLEL|QWEN4_PP_LAYER_PARTITION)
      [[ "$family" == qwen4_moe ]]
      ;;
    QWEN4_*)
      [[ "$family" == qwen4_moe || "$family" == qwen4 ]]
      ;;
    VLLM_MUSE_*)
      [[ "$family" == muse_glimmer ]]
      ;;
    MUSE_*)
      [[ "$family" == muse_glimmer ]]
      ;;
    NEMO_*)
      [[ "$family" == nemochonk ]]
      ;;
    INKLING_*)
      [[ "$family" == inkling2 ]]
      ;;
    GGUF_*)
      [[ "$family" == qwen4 || "$family" == qwen4_moe || "$family" == deepseek_v41 ]]
      ;;
    DECODE_CONTEXT_PARALLEL_SIZE)
      [[ "$family" == qwen4_moe ]]
      ;;
    VLLM_SM75_PREFER_HUMMING)
      [[ "$family" == qwen4_moe || "$family" == qwen35 || "$family" == qwen35moe ]]
      ;;
    DEEPSEEK_MARLIN)
      [[ "$family" == deepseek_v41 ]]
      ;;
    *)
      return 0
      ;;
  esac
}

profile_reference_family() {
  local file=$1
  local family line key value
  family=$(read_profile_value "$file" MODEL_FAMILY)
  if [[ -z "$family" ]]; then
    while IFS='=' read -r key value; do
      if [[ "$key" == MODEL_FAMILY ]]; then
        family=$value
        break
      fi
    done < <(profile_path_metadata_hints "$file")
  fi
  printf '%s\n' "$family"
}

profile_key_is_allowed() {
  case "$1" in
    MODE|SAFETY_DIAGNOSTICS|GRAPH_POLICY|QWEN4_HC_SP|LIVE_METRICS|QWEN4_SM75_TUNING|QWEN4_QSA_INDEXER_DECODE_WMMA|QWEN4_SM75_DEFAULT_KV_SCALES|QWEN4_QSA_PREFILL|EXPERIMENTAL|MODEL_FAMILY|MODEL_VARIANT|QUANTIZATION|KV_CACHE_DTYPE|KV_CACHE_MIB|MUSE_PARALLEL|MUSE_PP_LAYER_PARTITION|QWEN4_PARALLEL|QWEN4_PP_LAYER_PARTITION|NEMO_KV_GPU_MIB|NEMO_PARALLEL|NEMO_PP_LAYER_PARTITION|VLLM_KV_CACHE_LAYOUT|VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS|DECODE_CONTEXT_PARALLEL_SIZE|NCCL_P2P_LEVEL|ENABLE_YARN|MAX_MODEL_LEN|GPU_UTIL|NEMO_FLASHINFER_STAGING_MIB|NEMO_INDEXER_PREFILL_MAX_TOKENS|INKLING_PREFIX_TILE|\
MAX_BATCHED_TOKENS|MAX_NUM_SEQS|LONG_PREFILL_TOKEN_THRESHOLD|NO_ASYNC_SCHEDULING|\
SPECULATIVE_METHOD|SPECULATIVE_MODEL|SPECULATIVE_TOKENS|SPECULATIVE_DRAFT_SAMPLE_METHOD|MESSAGE_TYPE|MM_PROCESSOR_KWARGS|SKIP_MM_PROFILING|QWEN4_LOOP|QWEN4_MOE_TOP_K|QWEN4_MOE_NORM_CALIBRATION|VLLM_SM75_WINT8_LINEAR|\
VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE|VLLM_DFLASH_PREP_SEQ_LENS|VLLM_TRITON_NONCAUSAL_SPLITK)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

validate_nccl_p2p_level() {
  case "${NCCL_P2P_LEVEL:-}" in
    ""|LOC|NVL|PIX|PXB|PHB|NODE|SYS)
      return 0
      ;;
    *)
      echo "ERROR: NCCL_P2P_LEVEL must be one of LOC, NVL, PIX, PXB, PHB, NODE, SYS." >&2
      return 1
      ;;
  esac
}

derive_yarn_overrides() {
  [[ "${ENABLE_YARN:-0}" == "1" ]] || return 0

  local model_dir=${MODEL_DIR:-}
  local target_len=${MAX_MODEL_LEN:-}
  [[ -d "$model_dir" ]] || {
    echo "ERROR: ENABLE_YARN requires a local MODEL_DIR with config.json." >&2
    return 1
  }
  [[ "$target_len" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: ENABLE_YARN requires a positive MAX_MODEL_LEN." >&2
    return 1
  }

  local merged
  merged=$(python3 - "$model_dir/config.json" "$target_len" "${HF_OVERRIDES_JSON:-}" <<'PY'
import json
import sys

config_path, target_text, existing_text = sys.argv[1:]
target = int(target_text)
try:
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)
except (OSError, json.JSONDecodeError) as exc:
    raise SystemExit(f"cannot read model config for YaRN: {exc}")

text_config = config.get("text_config")
if not isinstance(text_config, dict):
    text_config = config
native = text_config.get("max_position_embeddings")
if not isinstance(native, int) or native <= 0:
    raise SystemExit("model config has no positive max_position_embeddings for YaRN")
if target <= native:
    raise SystemExit(
        f"YaRN requires MAX_MODEL_LEN ({target}) to exceed native context ({native})"
    )

factor = target / native
generated = {
    "text_config": {
        "max_position_embeddings": target,
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": native,
        },
    },
    "max_model_len": target,
}
try:
    existing = json.loads(existing_text) if existing_text else {}
except json.JSONDecodeError as exc:
    raise SystemExit(f"HF_OVERRIDES_JSON is not valid JSON: {exc}")
if not isinstance(existing, dict):
    raise SystemExit("HF_OVERRIDES_JSON must be a JSON object")

def merge(dst, src, path=()):
    for key, value in src.items():
        if key not in dst:
            dst[key] = value
        elif isinstance(dst[key], dict) and isinstance(value, dict):
            merge(dst[key], value, path + (key,))
        elif dst[key] != value:
            dotted = ".".join(path + (key,))
            raise SystemExit(f"HF_OVERRIDES_JSON conflicts with derived YaRN field: {dotted}")

merge(existing, generated)
print(json.dumps(existing, separators=(",", ":")))
PY
  ) || return 1
  HF_OVERRIDES_JSON=$merged
  export HF_OVERRIDES_JSON
}

validate_profile_keys_for_launcher() {
  local file=$1
  local key invalid=0 duplicate
  duplicate=$(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort | uniq -d)
  if [[ -n "$duplicate" ]]; then
    while IFS= read -r key; do
      [[ -n "$key" ]] || continue
      echo "ERROR: duplicate profile key $key in $file" >&2
      invalid=1
    done <<< "$duplicate"
  fi
  if sed -nE '/^[[:space:]]*($|#)/d; /^[A-Za-z_][A-Za-z0-9_]*=.*/d' "$file" | grep -q .; then
    echo "ERROR: invalid profile syntax in $file" >&2
    invalid=1
  fi
  while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    if ! profile_key_is_allowed "$key"; then
      echo "ERROR: $key is not allowed in route profile $file" >&2
      invalid=1
    fi
  done < <(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort -u)
  (( invalid == 0 ))
}

source_profile_defaults() {
  local file=$1
  [[ -f "$file" ]] || return 0
  validate_profile_keys_for_launcher "$file" || return 1

  local key value
  while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    if config_key_has_override "$key" || [[ ${!key+x} ]]; then
      continue
    fi
    value=$(read_profile_value "$file" "$key")
    printf -v "$key" '%s' "$value"
    export "$key"
  done < <(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort -u)
}

apply_profile_overrides() {
  local file=$1
  [[ -f "$file" ]] || return 0
  validate_profile_keys_for_launcher "$file" || return 1

  local key value profile_mode profile_mode_value
  local previous_family=${MODEL_FAMILY:-}
  local target_family="" profile_family="" detected_target_family=""
  reset_route_profile_fields
  target_family=${MODEL_FAMILY:-$previous_family}
  if ! config_key_has_override MODEL_FAMILY && [[ -n "${MODEL_DIR:-}" && -d "$MODEL_DIR" ]]; then
    detected_target_family=$(guess_model_family "$MODEL_DIR")
    if [[ -n "$detected_target_family" && "$detected_target_family" != qwen ]]; then
      target_family=$detected_target_family
    fi
  fi
  [[ "$target_family" == qwen ]] && target_family=""
  profile_family=$(profile_reference_family "$file")
  profile_mode=$(read_profile_value "$file" MODE)
  if [[ -n "$profile_mode" ]]; then
    profile_mode_value=$(normalize_mode_value "$profile_mode") || {
      echo "ERROR: profile $file sets an invalid MODE=$profile_mode." >&2
      return 1
    }
    profile_mode=$profile_mode_value
  fi
  if [[ -n "$profile_mode" ]] && ! config_key_has_override MODE; then
    if [[ "$PROFILE_MODE_APPLIED" != "1" ]]; then
      PROFILE_MODE_PREVIOUS=${MODE:-}
    fi
    PROFILE_MODE_LEGACY_VALUE=$profile_mode
  fi
  if [[ "$PROFILE_MODE_APPLIED" == "1" ]] && ! config_key_has_override MODE && [[ -z "$profile_mode" ]]; then
    if [[ -n "$PROFILE_MODE_PREVIOUS" ]]; then
      MODE=$PROFILE_MODE_PREVIOUS
      export MODE
    else
      unset MODE
    fi
    PROFILE_MODE_APPLIED=0
    PROFILE_MODE_PREVIOUS=
    PROFILE_MODE_LEGACY_VALUE=
  fi
  while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    [[ "$key" == MODE ]] && continue
    config_key_has_override "$key" && continue
    if [[ -n "$target_family" && -n "$profile_family" && "$target_family" != "$profile_family" ]]; then
      case "$key" in
        MODEL_FAMILY|MODEL_VARIANT|QUANTIZATION)
          # A cross-family profile is a context reference only; it must not
          # replace the selected checkpoint's model metadata.
          continue
          ;;
      esac
      if ! profile_key_supported_for_family "$key" "$target_family"; then
        continue
      fi
    fi
    value=$(read_profile_value "$file" "$key")
    if [[ "$key" == GPU_UTIL ]]; then
      value=$(docker_profile_gpu_util "$file" "$value")
    fi
    printf -v "$key" '%s' "$value"
    export "$key"
    if [[ "$key" == QUANTIZATION ]]; then
      QUANTIZATION_USER_SELECTED=0
    fi
    if [[ "$key" == MODE ]]; then
      PROFILE_MODE_APPLIED=1
    fi
  done < <(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort -u)
  # The profile loop applies the raw value; install the normalized tier so
  # print_review and the derived env agree with the profile. A profile MODE
  # is a legacy preset only: apply it to still-unset explicit axes with a
  # deprecation warning, and never export MODE to the runtime.
  if [[ -n "$profile_mode" ]] && ! config_key_has_override MODE; then
    MODE=$profile_mode
    export MODE
    runtime_policy_apply_legacy_mode "$PROFILE_MODE_LEGACY_VALUE" "profile $file" || return 1
    PROFILE_MODE_APPLIED=1
  fi
  # Profiles no longer need to carry checkpoint metadata. Fill missing legacy
  # fields from the profile path as a fallback, then let the selected MODEL_DIR
  # metadata take precedence (explicit CLI/env overrides still win).
  if [[ -z "$target_family" || -z "$profile_family" || "$target_family" == "$profile_family" ]]; then
    apply_profile_path_metadata_hints "$file"
  fi
  if [[ -z "${MODEL_FAMILY:-}" && -n "$target_family" ]]; then
    MODEL_FAMILY=$target_family
    export MODEL_FAMILY
  fi
}

translate_legacy_profile_relative() {
  local rel=$1
  local -a parts dirs non_topo
  local n old_hw model exp fname d q hw quant topo newrel

  [[ "$rel" == *.env ]] || return 1
  IFS='/' read -r -a parts <<< "$rel"
  n=${#parts[@]}
  (( n >= 3 )) || return 1

  case "${parts[0]}" in
    experimental)
      (( n >= 4 )) || return 1
      exp=${parts[1]}
      old_hw=${parts[2]}
      fname=${parts[$((n - 1))]}
      if (( n > 4 )); then
        dirs=("${parts[@]:3:$((n - 4))}")
      fi
      case "$exp" in
        qwen4-35b-a3b-dcp1|qwen4-35b-a3b-dspine2|qwen4-35b-a3b-loop|qwen4-moe-topk)
          model=qwen4-35b-a3b
          ;;
        qwen38-flash-next-gguf)
          model=qwen38-flash-next
          ;;
        *)
          model=$exp
          ;;
      esac
      ;;
    2x2080Ti|4x2080Ti|2xT10|4xT10|8xT10)
      (( n >= 3 )) || return 1
      old_hw=${parts[0]}
      model=${parts[1]}
      fname=${parts[$((n - 1))]}
      if (( n > 3 )); then
        dirs=("${parts[@]:2:$((n - 3))}")
      fi
      ;;
    *)
      return 1
      ;;
  esac

  case "$old_hw" in
    2x2080Ti) hw=2x22G ;;
    4x2080Ti) hw=4x22G ;;
    2xT10) hw=2x16G ;;
    4xT10) hw=4x16G ;;
    8xT10) hw=8x16G ;;
    *) return 1 ;;
  esac

  case "$model" in
    qwen27b) model=qwen38-27b ;;
    qwen35b) model=qwen36-35b ;;
  esac

  topo=""
  for d in "${dirs[@]}"; do
    case "$d" in
      tp2|tp4|tp8|tp2pp2|pp4) topo=$d ;;
      official) ;;
      *) non_topo+=("$d") ;;
    esac
  done

  q=${non_topo[0]:-}
  case "$model" in
    qwen4-35b-a3b)
      case "$q" in
        int4) quant=int4_w4a16 ;;
        nvfp4) quant=nvfp4_w4a16 ;;
        fp8) quant=fp8_w8a16 ;;
        *) return 1 ;;
      esac
      ;;
    qwen38-27b)
      case "$q" in
        w8a16) quant=fp8_w8a16 ;;
        w4a16)
          if [[ "$old_hw" == 2xT10 ]]; then
            quant=int4_w4a16
          else
            quant=nvfp4_w4a16
          fi
          ;;
        *) return 1 ;;
      esac
      ;;
    qwen36-35b) quant=fp8_w8a16 ;;
    inkling-2-mini) quant=inkling2 ;;
    muse15-30b)
      case "$q" in
        int4) quant=int4_w4a8 ;;
        nvfp4) quant=nvfp4_w4a16 ;;
        fp8) quant=fp8_w8a16 ;;
        int8) quant=int8_w8a8 ;;
        *) return 1 ;;
      esac
      ;;
    nemochonk-nano) quant=mxfp8_mxfp4 ;;
    qwen38-flash-next)
      case "$q" in
        nvfp4) quant=nvfp4_w4a16 ;;
        iq1-m-coder) quant=gguf_iq1_m_coder ;;
        ud-q2-0) quant=gguf_ud_q2_0 ;;
        *) return 1 ;;
      esac
      ;;
    deepseek-v41-flash-1017)
      case "$q" in
        iq2-xxs) quant=gguf_iq2_xxs ;;
        *) return 1 ;;
      esac
      ;;
    *) return 1 ;;
  esac

  if [[ -z "$topo" ]]; then
    case "$model" in
      nemochonk-nano) topo=pp4 ;;
      *)
        case "$hw" in
          2x22G|2x16G) topo=tp2 ;;
          4x16G|4x22G) topo=tp4 ;;
          8x16G) topo=tp8 ;;
          *) return 1 ;;
        esac
        ;;
    esac
  fi

  if [[ "$model" == muse15-30b ]]; then
    if [[ "$quant" == int4_w4a8 ]]; then
      for tier in normal quality fast aggressive; do
        if [[ -f "$PROFILE_DIR/$model/$tier/$quant/$hw/$topo/$fname" ]]; then
          printf '%s\n' "$model/$tier/$quant/$hw/$topo/$fname"
          return 0
        fi
      done
    elif [[ -f "$PROFILE_DIR/$model/quality/$quant/$hw/$topo/$fname" ]]; then
      printf '%s\n' "$model/quality/$quant/$hw/$topo/$fname"
      return 0
    fi
  fi

  newrel="$model/$quant/$hw/$topo/$fname"
  [[ "$newrel" != "$rel" ]] || return 1
  if [[ ! -f "$PROFILE_DIR/$newrel" && -f "$PROFILE_DIR/$model/experimental/$quant/$hw/$topo/$fname" ]]; then
    newrel="$model/experimental/$quant/$hw/$topo/$fname"
  fi
  printf '%s\n' "$newrel"
}

translate_legacy_profile_path() {
  local file=${1%.env}.env
  local rel newrel
  if [[ "$file" == "$PROFILE_DIR/"* ]]; then
    rel=${file#"$PROFILE_DIR"/}
  elif [[ "$file" == /* ]]; then
    return 1
  else
    rel=$file
  fi
  newrel=$(translate_legacy_profile_relative "$rel") || return 1
  printf '%s\n' "$PROFILE_DIR/$newrel"
}

resolve_profile_file() {
  local file renamed="" relative
  if [[ -n "${PROFILE_FILE:-}" ]]; then
    file=$PROFILE_FILE
  elif [[ -n "${PROFILE:-}" ]]; then
    file="$PROFILE_DIR/$PROFILE"
  else
    return 1
  fi
  if [[ -f "$file" ]]; then
    printf '%s\n' "$file"
    return 0
  fi
  if [[ -z "${PROFILE_FILE:-}" && -f "${file%.env}.env" ]]; then
    printf '%s\n' "${file%.env}.env"
    return 0
  fi
  if [[ -z "${PROFILE_FILE:-}" && -z "${PROFILE:-}" ]]; then
    return 1
  fi
  case "$file" in
    "$PROFILE_DIR"/muse15-30b/int4_w4a8/quality/*|"$PROFILE_DIR"/muse15-30b/int4_w4a8/normal/*|"$PROFILE_DIR"/muse15-30b/int4_w4a8/fast/*|"$PROFILE_DIR"/muse15-30b/int4_w4a8/aggressive/*)
      relative=${file#"$PROFILE_DIR"/muse15-30b/int4_w4a8/}
      tier=${relative%%/*}
      rest=${relative#*/}
      if [[ -f "$PROFILE_DIR/muse15-30b/$tier/int4_w4a8/$rest" ]]; then
        printf '%s\n' "$PROFILE_DIR/muse15-30b/$tier/int4_w4a8/$rest"
        return 0
      fi
      ;;
    "$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/*.env|"$PROFILE_DIR"/muse15-30b/int4_w4a8/2x22G/tp2/*.env)
      relative=${file#"$PROFILE_DIR"/muse15-30b/int4_w4a8/}
      if [[ -f "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/$relative" ]]; then
        printf '%s\n' "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/$relative"
        return 0
      fi
      ;;
  esac
  if local legacy; legacy=$(translate_legacy_profile_path "$file" 2>/dev/null) && [[ -f "$legacy" ]]; then
    printf '%s\n' "$legacy"
    return 0
  fi
  # Resolve old shipped profile names in saved launcher state and scripts.
  case "${file%.env}" in
    "$PROFILE_DIR"/2xT10/muse15-30b/int4/dflash7-int4kv-1x1048K-text-image)
      renamed="${file%/*}/dflash2-int4kv-1x1M-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/int4/dflash7-int4kv-2x477K-text-image)
      renamed="${file%/*}/dflash2-int4kv-2x500K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/int4/dflash2-int4kv-1x900K-text-image)
      renamed="${file%/*}/dflash2-int4kv-1x1M-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/int4/dflash2-int4kv-2x360K-text-image)
      renamed="${file%/*}/dflash2-int4kv-2x500K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash7-fp8kv-1x320K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-1x900K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash7-nvfp4kv-1x600K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-1x1M-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash7-nvfp4kv-2x260K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-2x750K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-1x900K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x600K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-1x1M-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x260K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-2x750K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x1M-text-only)
      renamed="${file%/*}/dflash2-fp8kv-1x900K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1M-text-only)
      renamed="${file%/*}/dflash2-nvfp4kv-2x750K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-4x512K-text-only)
      renamed="${file%/*}/dflash2-nvfp4kv-4x375K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-8x256K-text-only)
      renamed="${file%/*}/dflash2-nvfp4kv-8x170K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/muse15-30b/*/dflash7-*)
      renamed="${file%/*}/dflash2-${file##*/dflash7-}"
      ;;
    */4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-1x720K-text-image)
      renamed="${file%/*}/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-2x350K-text-image)
      renamed="${file%/*}/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/dflash2-fp8kv-1x180K-text-image)
      renamed="${file%/*}/tp4/dflash2-fp8kv-1x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-1x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-2x525K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-2x560K-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x180K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-1x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x1M-text-only)
      renamed="${file%/*}/dflash2-fp8kv-1x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1048K-text-image)
      renamed="${file%/*}/tp4/dflash2-nvfp4kv-2x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-4x500K-text-image)
      renamed="${file%/*}/tp4/dflash2-nvfp4kv-4x512K-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-2x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-4x512K-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-4x1M-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image)
      renamed="${file%/*}/dflash2-nvfp4kv-8x512K-text-image.env"
      ;;
    */4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-*)
      renamed="${file%/*}/tp4/${file##*/}"
      ;;
    */4xT10/muse15-30b/int8/dflash2-fp8kv-2x425K-text-image|"$PROFILE_DIR"/muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x425K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image|"$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x250K-text-image|"$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x240K-text-image|"$PROFILE_DIR"/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x230K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env"
      ;;
    "$PROFILE_DIR"/muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image)
      renamed="$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env"
      ;;
    "$PROFILE_DIR"/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x200K-text-image)
      renamed="${file%/*}/dflash2-fp16kv-2x262K-text-image.env"
      ;;
    "$PROFILE_DIR"/2x2080Ti/qwen27b/*|"$PROFILE_DIR"/2xT10/qwen27b/*|"$PROFILE_DIR"/4xT10/qwen27b/*)
      renamed=${file#"$PROFILE_DIR"/}
      renamed="$PROFILE_DIR/${renamed/\/qwen27b\//\/qwen38-27b\/}"
      ;;
    "$PROFILE_DIR"/2x2080Ti/qwen35b/*)
      renamed="$PROFILE_DIR/2x2080Ti/qwen36-35b/${file#"$PROFILE_DIR"/2x2080Ti/qwen35b/}"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-1x393K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-1x655K-text-image)
      renamed="${file%/*}/tp4/dflash2-fp8kv-1x850K-text-image.env"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-2x151K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-2x350K-text-image)
      renamed="${file%/*}/tp4/dflash2-fp8kv-2x360K-text-image.env"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-1x850K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-2x360K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/fp8/dflash2-fp8kv-3x200K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image|\
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image)
      renamed="${file%/*}/tp4/${file##*/}"
      ;;
    "$PROFILE_DIR"/2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x426K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-1x420K-text-image.env"
      ;;
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-fp8kv-pp4-1x8K-gpu-kv-text-image|\
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-fp8kv-pp4-1x33K-gpu-kv-text-image|\
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-fp8kv-pp4-1x49K-gpu-kv-text-image)
      renamed="${file%/*}/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env"
      ;;
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-fp8kv-pp4-2x524K-host-kv-text-image|\
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-fp8kv-pp4-2x500K-host-kv-text-image)
      renamed="$PROFILE_DIR/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env"
      ;;
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-nvfp4kv-pp4-1x49K-gpu-kv-text-only|\
    "$PROFILE_DIR"/4xT10/nemochonk-nano/mtp3-nvfp4kv-pp4-1x98K-gpu-kv-text-only)
      renamed="${file%/*}/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env"
      ;;
    "$PROFILE_DIR"/4xT10/nemochonk-nano/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only)
      renamed="$PROFILE_DIR/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x240K-text-image-dcp1)
      renamed="$PROFILE_DIR/qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/*/*-dcp1)
      relative=${file#"$PROFILE_DIR"/4xT10/qwen4-35b-a3b/}
      renamed="$PROFILE_DIR/experimental/qwen4-35b-a3b-dcp1/4xT10/$relative"
      ;;
    "$PROFILE_DIR"/4xT10/qwen4-35b-a3b/*/*-loop)
      relative=${file#"$PROFILE_DIR"/4xT10/qwen4-35b-a3b/}
      renamed="$PROFILE_DIR/experimental/qwen4-35b-a3b-loop/4xT10/$relative"
      ;;
    "$PROFILE_DIR"/4xT10/qwen38-flash-next/*)
      relative=${file#"$PROFILE_DIR"/4xT10/qwen38-flash-next/}
      renamed="$PROFILE_DIR/experimental/qwen38-flash-next-gguf/4xT10/$relative"
      ;;
    "$PROFILE_DIR"/8xT10/qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image)
      renamed="$PROFILE_DIR/qwen38-flash-next/experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env"
      ;;
    "$PROFILE_DIR"/8xT10/deepseek-v41-flash-1017/gguf-iq2xxs-nvfp4kv-2x1048K-text-only)
      renamed="$PROFILE_DIR/deepseek-v41-flash-1017/experimental/gguf_iq2_xxs/8x16G/tp8/${file##*/}"
      ;;
    "$PROFILE_DIR"/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x500K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-2x524K-text-image.env"
      ;;
    "$PROFILE_DIR"/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x250K-text-image)
      renamed="${file%/*}/dflash2-fp8kv-4x262K-text-image.env"
      ;;
    "$PROFILE_DIR"/2xT10/inkling-2-mini/official/*|"$PROFILE_DIR"/4xT10/inkling-2-mini/official/*)
      renamed="${file/\/inkling-2-mini\/official\//\/inkling-2-mini\/}"
      ;;
  esac
  if [[ -n "$renamed" ]]; then
    local candidate=${renamed%.env}.env
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    if local legacy; legacy=$(translate_legacy_profile_path "$candidate" 2>/dev/null) && [[ -f "$legacy" ]]; then
      printf '%s\n' "$legacy"
      return 0
    fi
  fi
  return 1
}

is_qwen4_t10_dcp2_static_kv_profile() {
  local profile_file
  [[ "${QWEN4_SM75_TUNING_RESOLVED:-0}" == 1 &&
     "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" == 2 && -z "${KV_DISK_CACHE_DIR:-}" ]] || return 1
  profile_file=$(resolve_profile_file) || return 1
  [[ "$profile_file" == "$PROFILE_DIR"/qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-@(1x850K|2x360K|3x200K)-text-image.env ||
     "$profile_file" == "$PROFILE_DIR"/qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env ]]
}

is_docker_tp4_t10_qwen_profile() {
  [[ "${TP_SIZE:-}" == 4 &&
     "${MODEL_FAMILY:-}" == qwen35 ]] || return 1
  local profile_file
  profile_file=$(resolve_profile_file) || return 1
  [[ "$profile_file" == "$PROFILE_DIR"/qwen38-27b/*/4x16G/tp4/* ]]
}

docker_t10_220k_prefix_cache() {
  local profile_file=${1:-}
  if [[ -z "$profile_file" ]]; then
    profile_file=$(resolve_profile_file) || return 1
  fi
  [[ "$profile_file" == "$PROFILE_DIR"/qwen38-27b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env &&
     "$(current_prefix_cache_label)" == enabled ]]
}

docker_profile_gpu_util() {
  local file=$1 value=$2 route
  if [[ "$file" == "$PROFILE_DIR"/qwen38-27b/*/4x16G/tp4/* ]]; then
    route=${file#"$PROFILE_DIR"/qwen38-27b/}
    case "${route}:$value" in
      fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x240K-text-image.env:0.96|fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x240K-text-image.env:0.965)
        value=0.96
        [[ "$(current_prefix_cache_label)" == enabled ]] && value=0.965
        ;;
      fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env:0.9[46]|fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env:0.948)
        value=0.94
        docker_t10_220k_prefix_cache "$file" && value=0.948
        ;;
      # Leave space for prefill workspaces beside the fixed KV cache.
      *:0.96) value=0.94 ;;
    esac
  fi
  printf '%s\n' "$value"
}

load_manager_state() {
  [[ -f "$STATE_FILE" ]] || return 0
  local key launcher_state_version=1
  local -A prefill_overrides=()
  for key in LONG_PREFILL_TOKEN_THRESHOLD PREFILL_SCHEDULE_INTERVAL THINKING_HISTORY \
    MUSE_INT4_FLASHINFER_STAGING_MIB NEMO_FLASHINFER_STAGING_MIB NEMO_INDEXER_PREFILL_MAX_TOKENS \
    INKLING_PREFIX_TILE REPETITION_PENALTY "${MODE_DERIVED_KEYS[@]}" \
    "${RUNTIME_POLICY_FIELDS[@]}" ALLOW_KV_OVERSUBSCRIPTION FORCE_SM75_FEATURES; do
    config_key_has_override "$key" || continue
    prefill_overrides["$key"]=${!key-}
  done
  # Decode the state file without executing it.  State is user-writable data,
  # not a shell script; only keys the launcher itself persists may be loaded.
  local -A saved=()
  local value
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    saved["$key"]=$value
  done < <(sm75_read_state_pairs "$STATE_FILE")
  # Migrate the short-lived Qwen4-only key from the first rollout. Keep an
  # explicit new key authoritative when both are present.
  if [[ -z "${saved[THINKING_HISTORY]+x}" &&
        -n "${saved[QWEN4_THINKING_HISTORY]+x}" ]]; then
    saved[THINKING_HISTORY]=${saved[QWEN4_THINKING_HISTORY]}
  fi
  unset 'saved[QWEN4_THINKING_HISTORY]'
  init_config_registry
  local extra_key allowed
  for key in "${!saved[@]}"; do
    if [[ "$key" == "launcher_state_version" ||
          "$key" == "QUANTIZATION_USER_SELECTED" ||
          "$key" == LAST_* ]]; then
      allowed=1
    elif [[ -n "${CONFIG_KNOWN_KEYS[$key]+x}" ]]; then
      allowed=1
    else
      allowed=0
      for extra_key in "${INSTANCE_PRESET_EXTRA_KEYS[@]}"; do
        if [[ "$extra_key" == "$key" ]]; then
          allowed=1
          break
        fi
      done
    fi
    (( allowed )) || continue
    printf -v "$key" '%s' "${saved[$key]}"
  done
  for key in "${!prefill_overrides[@]}"; do
    if config_key_has_explicit_value "$key"; then
      printf -v "$key" '%s' "${prefill_overrides[$key]}"
    else
      unset "$key"
    fi
  done
  # Derived values are never restored from saved state: they are recomputed
  # from the explicit runtime axes. Explicit CLI/--set overrides still win.
  for key in "${MODE_DERIVED_KEYS[@]}"; do
    config_key_has_override "$key" && continue
    unset "$key"
  done
  # New state files no longer write MODE; old state files wrote MODE as a
  # legacy preset. Apply it only to axes not supplied directly.
  if [[ -n "${MODE:-}" ]]; then
    local _saved_legacy_mode=$MODE
    unset MODE || true
    runtime_policy_apply_legacy_mode "$_saved_legacy_mode" "state" || true
  fi
  if [[ "$launcher_state_version" == 1 &&
        "${MODEL_FAMILY:-}" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 &&
        "${MM_IMAGE_LIMIT:-}" == 1 &&
        "${MM_LIMIT_JSON:-}" == '{"image":1,"video":0,"audio":0}' ]]; then
    # The previous launcher forced this pair of values when starting NVFP4 KV.
    unset MM_IMAGE_LIMIT
  fi
}

save_manager_state() {
  local saved_dp_size=${DP_SIZE:-} saved_tp_size=${TP_SIZE:-} saved_pp_size=${PP_SIZE:-}
  local _sm75_inactive_tp2pp2=0
  if [[ "${MUSE_PARALLEL:-}" == tp2pp2 || "${QWEN4_PARALLEL:-}" == tp2pp2 ]]; then
    _sm75_inactive_tp2pp2=1
  fi
  local -a _sm75_state_keys=()
  local -A _sm75_state_values=()
  local -A _sm75_state_present=()
  local -A _sm75_state_exported=()
  local _sm75_state_key
  if [[ "${SM75_GATE_APPLIED:-0}" == "1" && ${#SM75_GATE_CHANGED_KEYS[@]} -gt 0 ]]; then
    for _sm75_state_key in "${SM75_GATE_CHANGED_KEYS[@]}"; do
      _sm75_state_keys+=("$_sm75_state_key")
      if declare -p "$_sm75_state_key" >/dev/null 2>&1; then
        local _sm75_decl
        _sm75_decl=$(declare -p "$_sm75_state_key" 2>/dev/null || true)
        _sm75_state_present["$_sm75_state_key"]=1
        _sm75_state_values["$_sm75_state_key"]=${!_sm75_state_key}
        if [[ "$_sm75_decl" == "declare -x"* ]]; then
          _sm75_state_exported["$_sm75_state_key"]=1
        else
          _sm75_state_exported["$_sm75_state_key"]=0
        fi
      else
        _sm75_state_present["$_sm75_state_key"]=0
        _sm75_state_exported["$_sm75_state_key"]=0
      fi
      if [[ "${SM75_GATE_SAVED_PRESENT[$_sm75_state_key]:-0}" == "1" ]]; then
        printf -v "$_sm75_state_key" '%s' "${SM75_GATE_SAVED_VALUES[$_sm75_state_key]}"
      else
        unset "$_sm75_state_key" || true
      fi
    done
  fi
  if (( _sm75_inactive_tp2pp2 )); then
    # Other profiles should fall back to the selected GPU count after a restart.
    saved_dp_size=""
    saved_tp_size=""
    saved_pp_size=""
  fi
  mkdir -p "$LOG_DIR"
  {
    printf 'launcher_state_version=2\n'
    printf 'MODEL_DIR=%q\n' "${MODEL_DIR:-}"
    printf 'PROFILE_DIR=%q\n' "${PROFILE_DIR:-}"
    printf 'TEMPLATE_DIR=%q\n' "${TEMPLATE_DIR:-}"
    printf 'PROFILE=%q\n' "${PROFILE:-}"
    printf 'MODEL_FAMILY=%q\n' "${MODEL_FAMILY:-}"
    printf 'MODEL_VARIANT=%q\n' "${MODEL_VARIANT:-}"
    printf 'SERVED_NAME=%q\n' "${SERVED_NAME:-}"
    printf 'GPU_DEVICES=%q\n' "${GPU_DEVICES:-}"
    printf 'DP_SIZE=%q\n' "$saved_dp_size"
    printf 'TP_SIZE=%q\n' "$saved_tp_size"
    printf 'PP_SIZE=%q\n' "$saved_pp_size"
    printf 'QUANTIZATION=%q\n' "${QUANTIZATION:-}"
    printf 'QUANTIZATION_USER_SELECTED=%q\n' "${QUANTIZATION_USER_SELECTED:-0}"
    printf 'KV_CACHE_MIB=%q\n' "${KV_CACHE_MIB:-}"
    printf 'MUSE_PARALLEL=%q\n' "${MUSE_PARALLEL:-}"
    printf 'MUSE_PP_LAYER_PARTITION=%q\n' "${MUSE_PP_LAYER_PARTITION:-}"
    printf 'QWEN4_PARALLEL=%q\n' "${QWEN4_PARALLEL:-}"
    printf 'QWEN4_PP_LAYER_PARTITION=%q\n' "${QWEN4_PP_LAYER_PARTITION:-}"
    printf 'MUSE_INT4_FLASHINFER_STAGING_MIB=%q\n' "${MUSE_INT4_FLASHINFER_STAGING_MIB:-}"
    printf 'NEMO_KV_GPU_MIB=%q\n' "${NEMO_KV_GPU_MIB:-}"
    printf 'NEMO_FLASHINFER_STAGING_MIB=%q\n' "${NEMO_FLASHINFER_STAGING_MIB:-}"
    printf 'NEMO_INDEXER_PREFILL_MAX_TOKENS=%q\n' "${NEMO_INDEXER_PREFILL_MAX_TOKENS:-}"
    printf 'INKLING_PREFIX_TILE=%q\n' "${INKLING_PREFIX_TILE:-}"
    printf 'NEMO_PARALLEL=%q\n' "${NEMO_PARALLEL:-}"
    printf 'NEMO_PP_LAYER_PARTITION=%q\n' "${NEMO_PP_LAYER_PARTITION:-}"
    printf 'KV_CACHE_DTYPE=%q\n' "${KV_CACHE_DTYPE:-}"
    printf 'VLLM_KV_CACHE_LAYOUT=%q\n' "${VLLM_KV_CACHE_LAYOUT:-}"
    printf 'VLLM_SM75_WINT8_LINEAR=%q\n' "${VLLM_SM75_WINT8_LINEAR:-}"
    printf 'DECODE_CONTEXT_PARALLEL_SIZE=%q\n' "${DECODE_CONTEXT_PARALLEL_SIZE:-}"
    printf 'NCCL_P2P_LEVEL=%q\n' "${NCCL_P2P_LEVEL:-}"
    printf 'MAMBA_CACHE_MODE=%q\n' "${MAMBA_CACHE_MODE:-}"
    printf 'ENABLE_PREFIX_CACHING=%q\n' "${ENABLE_PREFIX_CACHING:-1}"
    printf 'KV_DISK_CACHE_DIR=%q\n' "${KV_DISK_CACHE_DIR:-}"
    printf 'KV_DISK_CPU_BYTES=%q\n' "${KV_DISK_CPU_BYTES:-}"
    printf 'KV_DISK_CACHE_SCOPE=%q\n' "${KV_DISK_CACHE_SCOPE:-}"
    printf 'KV_DISK_CACHE_RATIO=%q\n' "${KV_DISK_CACHE_RATIO:-}"
    printf 'KV_DISK_CACHE_MIN_TOKENS=%q\n' "${KV_DISK_CACHE_MIN_TOKENS:-}"
    printf 'ENABLE_PROMPT_TOKENS_DETAILS=%q\n' "${ENABLE_PROMPT_TOKENS_DETAILS:-1}"
    printf 'MAX_MODEL_LEN=%q\n' "${MAX_MODEL_LEN:-}"
    printf 'GPU_UTIL=%q\n' "${GPU_UTIL:-}"
    printf 'MAX_BATCHED_TOKENS=%q\n' "${MAX_BATCHED_TOKENS:-}"
    printf 'MAX_NUM_SEQS=%q\n' "${MAX_NUM_SEQS:-}"
    printf 'LONG_PREFILL_TOKEN_THRESHOLD=%q\n' "${LONG_PREFILL_TOKEN_THRESHOLD:-}"
    printf 'PREFILL_SCHEDULE_INTERVAL=%q\n' "${PREFILL_SCHEDULE_INTERVAL:-}"
    printf 'OPTIMIZATION_LEVEL=%q\n' "${OPTIMIZATION_LEVEL:-}"
    printf 'MTP_K=%q\n' "${MTP_K:-}"
    printf 'SPECULATIVE_METHOD=%q\n' "${SPECULATIVE_METHOD:-}"
    printf 'SPECULATIVE_MODEL=%q\n' "${SPECULATIVE_MODEL:-}"
    printf 'SPECULATIVE_TOKENS=%q\n' "${SPECULATIVE_TOKENS:-}"
    printf 'SPECULATIVE_DRAFT_TP_SIZE=%q\n' "${SPECULATIVE_DRAFT_TP_SIZE:-}"
    printf 'SPECULATIVE_MAX_MODEL_LEN=%q\n' "${SPECULATIVE_MAX_MODEL_LEN:-}"
    printf 'SPECULATIVE_ATTENTION_BACKEND=%q\n' "${SPECULATIVE_ATTENTION_BACKEND:-}"
    printf 'SPECULATIVE_KV_CACHE_DTYPE=%q\n' "${SPECULATIVE_KV_CACHE_DTYPE:-}"
    printf 'SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=%q\n' "${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}"
    printf 'SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=%q\n' "${SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:-0}"
    printf 'SPECULATIVE_DRAFT_SAMPLE_METHOD=%q\n' "${SPECULATIVE_DRAFT_SAMPLE_METHOD:-greedy}"
    printf 'PLE_PLACEMENT=%q\n' "${PLE_PLACEMENT:-}"
    printf 'QWEN4_LOOP=%q\n' "${QWEN4_LOOP:-0}"
    printf 'QWEN4_MOE_TOP_K=%q\n' "${QWEN4_MOE_TOP_K:-}"
    printf 'QWEN4_MOE_NORM_CALIBRATION=%q\n' "${QWEN4_MOE_NORM_CALIBRATION:-}"
    printf 'QWEN4_LOOP_ADAPTER=%q\n' "${QWEN4_LOOP_ADAPTER:-}"
    printf 'GGUF_QSA_CPU_GIB=%q\n' "${GGUF_QSA_CPU_GIB:-0}"
    printf 'GGUF_QSA_GPU_MIB=%q\n' "${GGUF_QSA_GPU_MIB:-0}"
    printf 'GGUF_EXPERT_CPU_GIB=%q\n' "${GGUF_EXPERT_CPU_GIB:-0}"
    printf 'GGUF_EXPERT_CACHE_SLOTS=%q\n' "${GGUF_EXPERT_CACHE_SLOTS:-0}"
    printf 'GGUF_FILE=%q\n' "${GGUF_FILE:-}"
    printf 'GGUF_MM_PROJ=%q\n' "${GGUF_MM_PROJ:-}"
    printf 'PER_REQUEST_SPEC_DECODE_METRICS=%q\n' "${PER_REQUEST_SPEC_DECODE_METRICS:-}"
    printf 'MESSAGE_TYPE=%q\n' "${MESSAGE_TYPE:-}"
    printf 'MM_LIMIT_JSON=%q\n' "${MM_LIMIT_JSON:-}"
    printf 'MM_IMAGE_LIMIT=%q\n' "${MM_IMAGE_LIMIT:-}"
    printf 'MM_PROCESSOR_KWARGS=%q\n' "${MM_PROCESSOR_KWARGS:-}"
    printf 'LANGUAGE_MODEL_ONLY=%q\n' "${LANGUAGE_MODEL_ONLY:-}"
    printf 'SKIP_MM_PROFILING=%q\n' "${SKIP_MM_PROFILING:-}"
    printf 'HF_OVERRIDES_JSON=%q\n' "${HF_OVERRIDES_JSON:-}"
    printf 'ADDITIONAL_CONFIG_JSON=%q\n' "${ADDITIONAL_CONFIG_JSON:-}"
    printf 'SPECULATIVE_CONFIG=%q\n' "${SPECULATIVE_CONFIG:-}"
    printf 'COMPILATION_CONFIG_JSON=%q\n' "${COMPILATION_CONFIG_JSON:-}"
    printf 'CHAT_TEMPLATE_FILE=%q\n' "${CHAT_TEMPLATE_FILE:-}"
    printf 'CHAT_TEMPLATE_PRESET=%q\n' "${CHAT_TEMPLATE_PRESET:-}"
    printf 'ATTENTION_BACKEND=%q\n' "${ATTENTION_BACKEND:-}"
    printf 'REASONING_MODE=%q\n' "${REASONING_MODE:-}"
    printf 'REASONING_PARSER=%q\n' "${REASONING_PARSER:-}"
    printf 'THINKING_HISTORY=%q\n' "${THINKING_HISTORY:-}"
    printf 'DEFAULT_CHAT_TEMPLATE_KWARGS=%q\n' "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}"
    printf 'REPETITION_PENALTY=%q\n' "${REPETITION_PENALTY:-}"
    printf 'ENABLE_AUTO_TOOL_CHOICE=%q\n' "${ENABLE_AUTO_TOOL_CHOICE:-0}"
    printf 'TOOL_CALL_PARSER=%q\n' "${TOOL_CALL_PARSER:-}"
    printf 'TOOL_PARSER_PLUGIN=%q\n' "${TOOL_PARSER_PLUGIN:-}"
    printf 'VLLM_ENFORCE_STRICT_TOOL_CALLING=%q\n' "${VLLM_ENFORCE_STRICT_TOOL_CALLING:-}"
    printf 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=%q\n' "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-}"
    printf 'VLLM_DFLASH_PREP_SEQ_LENS=%q\n' "${VLLM_DFLASH_PREP_SEQ_LENS:-}"
    printf 'VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=%q\n' "${VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE:-}"
    printf 'VLLM_TRITON_NONCAUSAL_SPLITK=%q\n' "${VLLM_TRITON_NONCAUSAL_SPLITK:-}"
    # Mode-derived values (ENFORCE_EAGER / DISABLE_LOG_STATS) are not saved:
    # they are recomputed by apply_mode from MODE on every run.
    printf 'ACTIVATION_STEERING=%q\n' "${ACTIVATION_STEERING:-}"
    printf 'ACTIVATION_STEERING_VECTORS=%q\n' "${ACTIVATION_STEERING_VECTORS:-}"
    printf 'ACTIVATION_STEERING_CAPTURE=%q\n' "${ACTIVATION_STEERING_CAPTURE:-}"
    printf 'NO_ASYNC_SCHEDULING=%q\n' "${NO_ASYNC_SCHEDULING:-}"
    printf 'DISABLE_HYBRID_KV_CACHE_MANAGER=%q\n' "${DISABLE_HYBRID_KV_CACHE_MANAGER:-}"
    printf 'DISABLE_PREFIX_CACHING=%q\n' "${DISABLE_PREFIX_CACHING:-}"
    printf 'CUSTOM_ALL_REDUCE_MODE=%q\n' "${CUSTOM_ALL_REDUCE_MODE:-}"
    printf 'DISABLE_CUSTOM_ALL_REDUCE=%q\n' "${DISABLE_CUSTOM_ALL_REDUCE:-}"
    printf 'ALLOW_KV_OVERSUBSCRIPTION=%q\n' "${ALLOW_KV_OVERSUBSCRIPTION:-0}"
    printf 'SAFETY_DIAGNOSTICS=%q\n' "${SAFETY_DIAGNOSTICS:-0}"
    printf 'GRAPH_POLICY=%q\n' "${GRAPH_POLICY:-auto}"
    printf 'QWEN4_HC_SP=%q\n' "${QWEN4_HC_SP:-auto}"
    printf 'LIVE_METRICS=%q\n' "${LIVE_METRICS:-1}"
    printf 'QWEN4_SM75_TUNING=%q\n' "${QWEN4_SM75_TUNING:-auto}"
    printf 'QWEN4_QSA_INDEXER_DECODE_WMMA=%q\n' "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}"
    printf 'QWEN4_SM75_DEFAULT_KV_SCALES=%q\n' "${QWEN4_SM75_DEFAULT_KV_SCALES:-1}"
    printf 'FORCE_SM75_FEATURES=%q\n' "${FORCE_SM75_FEATURES:-0}"
    printf 'PORT=%q\n' "${PORT:-8000}"
    printf 'SERVICE_SCOPE=%q\n' "${SERVICE_SCOPE:-local}"
    printf 'API_ALLOWED_ORIGINS=%q\n' "${API_ALLOWED_ORIGINS:-}"
    printf 'LAST_PID_FILE=%q\n' "${LAST_PID_FILE:-}"
    printf 'LAST_LOG_FILE=%q\n' "${LAST_LOG_FILE:-}"
    printf 'LAST_API_LOCAL=%q\n' "${LAST_API_LOCAL:-}"
    printf 'LAST_API_LAN=%q\n' "${LAST_API_LAN:-}"
    printf 'LAST_SMOKE_OUTPUT=%q\n' "${LAST_SMOKE_OUTPUT:-}"
    printf 'LAST_PERF_STATUS=%q\n' "${LAST_PERF_STATUS:-}"
    printf 'LAST_PERF_NOTE=%q\n' "${LAST_PERF_NOTE:-}"
    printf 'LAST_PERF_LABEL=%q\n' "${LAST_PERF_LABEL:-}"
    printf 'LAST_PERF_PREFILL_MEAN=%q\n' "${LAST_PERF_PREFILL_MEAN:-}"
    printf 'LAST_PERF_PREFILL_MEDIAN=%q\n' "${LAST_PERF_PREFILL_MEDIAN:-}"
    printf 'LAST_PERF_DECODE_MEAN=%q\n' "${LAST_PERF_DECODE_MEAN:-}"
    printf 'LAST_PERF_DECODE_MEDIAN=%q\n' "${LAST_PERF_DECODE_MEDIAN:-}"
    printf 'LAST_PERF_SAMPLES=%q\n' "${LAST_PERF_SAMPLES:-}"
    printf 'LAST_PERF_LONG_PREFILL=%q\n' "${LAST_PERF_LONG_PREFILL:-}"
    printf 'LAST_PERF_LONG_DECODE=%q\n' "${LAST_PERF_LONG_DECODE:-}"
    printf 'LAST_PERF_CONCURRENCY=%q\n' "${LAST_PERF_CONCURRENCY:-}"
    printf 'LAST_PERF_CONCURRENCY_PREFILL=%q\n' "${LAST_PERF_CONCURRENCY_PREFILL:-}"
    printf 'LAST_PERF_CONCURRENCY_DECODE=%q\n' "${LAST_PERF_CONCURRENCY_DECODE:-}"
    printf 'LAST_PERF_CONCURRENCY_WINDOW=%q\n' "${LAST_PERF_CONCURRENCY_WINDOW:-}"
    printf 'LAST_PERF_CONCURRENCY_NOTE=%q\n' "${LAST_PERF_CONCURRENCY_NOTE:-}"
  } > "$STATE_FILE.tmp"
  # save_manager_state() does not have a printf line for every advanced
  # SM75/fork key. Keep the saved originals for keys the fixed template did
  # not emit so a compatibility launch never discards them. Append before the
  # atomic rename so a failure cannot leave a partial or non-atomic state file.
  if [[ "${SM75_GATE_APPLIED:-0}" == "1" ]] && ((${#SM75_GATE_CHANGED_KEYS[@]} > 0)); then
    for _sm75_state_key in "${SM75_GATE_CHANGED_KEYS[@]}"; do
      [[ "${SM75_GATE_SAVED_PRESENT[$_sm75_state_key]:-0}" == "1" ]] || continue
      if grep -q "^${_sm75_state_key}=" "$STATE_FILE.tmp"; then
        continue
      fi
      printf '%s=%q\n' "$_sm75_state_key" "${SM75_GATE_SAVED_VALUES[$_sm75_state_key]}" >> "$STATE_FILE.tmp"
    done
  fi
  mv -f -- "$STATE_FILE.tmp" "$STATE_FILE"
  for _sm75_state_key in "${_sm75_state_keys[@]}"; do
    if [[ "${_sm75_state_present[$_sm75_state_key]:-0}" == "1" ]]; then
      printf -v "$_sm75_state_key" '%s' "${_sm75_state_values[$_sm75_state_key]}"
      if [[ "${_sm75_state_exported[$_sm75_state_key]:-0}" == "1" ]]; then
        export "$_sm75_state_key" || true
      else
        export -n "$_sm75_state_key" 2>/dev/null || true
      fi
    else
      unset "$_sm75_state_key" || true
    fi
  done
}

list_profiles() {
  [[ -d "$PROFILE_DIR" ]] || return 0
  find "$PROFILE_DIR" -type f -name '*.env' -printf '%P\n' | sort
}

list_profiles_for_model() {
  # Profiles are context/route references, not a model-metadata allowlist. Show
  # every profile so an operator can reuse any context budget that fits; the
  # launcher derives actual model family/quantization from MODEL_DIR at launch.
  list_profiles
}

model_families_match() {
  local requested=${1:-}
  local profile=${2:-}

  [[ -z "$requested" || -z "$profile" || "$requested" == "$profile" ]] && return 0
  # Keep user profiles written before architecture-specific Qwen families
  # selectable, while all newly shipped profiles use an exact family.
  [[ "$profile" == "qwen" && "$requested" == qwen* ]] && return 0
  [[ "$requested" == "qwen" && "$profile" == qwen* ]] && return 0
  [[ "$requested" == "gemma" && "$profile" == gemma* ]] && return 0
  return 1
}

profile_family_dir() {
  if [[ -n "${PROFILE:-}" && "$PROFILE" == */* ]]; then
    local profile_file selected=$PROFILE first
    if profile_file=$(PROFILE_FILE= resolve_profile_file); then
      selected=${profile_file#"$PROFILE_DIR"/}
    fi
    first=${selected%%/*}
    case "$first" in
      2x2080Ti|4x2080Ti|2xT10|4xT10|8xT10) ;;
      *)
        printf '%s\n' "$first"
        return 0
        ;;
    esac
  fi
  case "${MODEL_FAMILY:-}" in
    gemma*) echo gemma31b ;;
    qwen4_moe) echo qwen4-35b-a3b ;;
    qwen4) echo qwen38-flash-next ;;
    qwen35moe)
      if [[ "${MODEL_DIR,,} ${SERVED_NAME,,}" == *35b* ]]; then
        echo qwen36-35b
      else
        echo qwen38-27b
      fi
      ;;
    qwen35|qwen|"") echo qwen38-27b ;;
    inkling2) echo inkling-2-mini ;;
    nemochonk) echo nemochonk-nano ;;
    deepseek_v41) echo deepseek-v41-flash-1017 ;;
    *)
      printf '%s\n' "${MODEL_FAMILY//[^A-Za-z0-9_.-]/-}"
      ;;
  esac
}

sanitize_profile_name() {
  local name=$1
  name=${name%.env}
  name=$(printf '%s' "$name" | sed -E 's/[^A-Za-z0-9_.-]+/-/g; s/^-+//; s/-+$//')
  [[ -n "$name" ]] || name="user-profile"
  printf '%s\n' "$name"
}

write_profile_entry() {
  local file=$1
  local key=$2
  local value=${3:-}
  [[ -n "$value" ]] || return 0
  value=${value//\'/}
  printf "%s='%s'\n" "$key" "$value" >> "$file"
}

list_template_presets() {
  [[ -d "$TEMPLATE_DIR" ]] || return 0
  find "$TEMPLATE_DIR" -type f \( -name '*.jinja' -o -name '*.jinja2' -o -name '*.txt' \) -printf '%P\n' |
    sort
}

resolve_template_file() {
  local template=${1:-}
  [[ -n "$template" ]] || return 1
  if [[ -f "$template" ]]; then
    printf '%s\n' "$template"
    return 0
  fi
  if [[ -f "$TEMPLATE_DIR/$template" ]]; then
    printf '%s\n' "$TEMPLATE_DIR/$template"
    return 0
  fi
  return 1
}

current_template_label() {
  if [[ -n "${CHAT_TEMPLATE_PRESET:-}" ]]; then
    printf '%s\n' "$CHAT_TEMPLATE_PRESET"
  elif [[ -n "${CHAT_TEMPLATE_FILE:-}" ]]; then
    printf '%s\n' "$CHAT_TEMPLATE_FILE"
  else
    printf 'model default'
  fi
}

current_reasoning_label() {
  local label="template default"
  if [[ -n "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}" ]]; then
    case "${DEFAULT_CHAT_TEMPLATE_KWARGS//[[:space:]]/}" in
      *'"enable_thinking":false'*|*"\"enable_thinking\":false"*)
        label="thinking off"
        ;;
      *'"enable_thinking":true'*|*"\"enable_thinking\":true"*)
        label="thinking on"
        ;;
      *)
        label="custom kwargs"
        ;;
    esac
  fi
  if [[ -n "${REASONING_PARSER:-}" ]]; then
    label+=" / parser=$REASONING_PARSER"
  fi
  local history_policy
  history_policy=$(effective_thinking_history)
  if [[ -n "$history_policy" ]]; then
    label+=" / history=$history_policy"
  fi
  printf '%s\n' "$label"
}

reasoning_parser_is_disabled() {
  case "${REASONING_PARSER:-}" in
    off|none|disabled|disable)
      return 0
      ;;
  esac
  return 1
}

default_qwen_reasoning_parser_applies() {
  local model_dir_l served_l profile_l

  [[ "${MODEL_FAMILY:-}" == qwen* ]] || return 1

  model_dir_l=${MODEL_DIR,,}
  served_l=${SERVED_NAME,,}
  profile_l=${PROFILE:-}
  profile_l=${profile_l,,}
  case "${MODEL_FAMILY:-}" in
    qwen35|qwen35moe|qwen4)
      return 0
      ;;
  esac
  case "$profile_l" in
    */qwen38-27b/*|*/qwen27b/*|*/qwen36-35b/*|*/qwen35b/*)
      return 0
      ;;
  esac
  case "$model_dir_l $served_l" in
    *qwen3*|*qwen-3*|*qwen_3*|*qwopus3*|*qwen36*)
      return 0
      ;;
  esac
  return 1
}

family_tool_call_parser() {
  case "${MODEL_FAMILY:-}" in
    qwen4_moe) echo qwen4 ;;
    muse_glimmer) echo muse_glimmer ;;
    *) echo qwen3_xml ;;
  esac
}

clear_stale_family_tool_parser() {
  if config_key_has_explicit_value TOOL_CALL_PARSER ||
    [[ "${TOOL_CALL_PARSER:-}" == "$(family_tool_call_parser)" ]]; then
    return 0
  fi
  case "${MODEL_FAMILY:-}:${TOOL_CALL_PARSER:-}" in
    # The default of a family selected before does not fit this one.
    *:qwen3_xml|*:qwen4|*:muse_glimmer) TOOL_CALL_PARSER="" ;;
  esac
}

apply_family_tool_parser_default() {
  if config_key_has_explicit_value TOOL_CALL_PARSER; then
    return 0
  fi
  clear_stale_family_tool_parser
  TOOL_CALL_PARSER=${TOOL_CALL_PARSER:-$(family_tool_call_parser)}
}

apply_family_reasoning_defaults() {
  # Qwen3/Qwen3.5 tokenizer configs do not always advertise the parser.
  # Keep request thinking defaults template-driven, but make response parsing
  # explicit so thinking text is not returned as normal content.
  if config_key_has_explicit_value REASONING_PARSER; then
    return 0
  fi
  if reasoning_parser_is_disabled; then
    return 0
  fi
  if [[ "$MODEL_FAMILY" == qwen4_moe ]]; then
    REASONING_PARSER=qwen4
  elif default_qwen_reasoning_parser_applies; then
    case "${REASONING_PARSER:-}" in
      qwen4|mistral|muse_glimmer) REASONING_PARSER="" ;;
    esac
    REASONING_PARSER=${REASONING_PARSER:-qwen3}
  elif [[ "$MODEL_FAMILY" == nemochonk ]]; then
    # Parse Mistral [THINK]/[/THINK] markers before emitting chat content.
    REASONING_PARSER=mistral
  elif [[ "$MODEL_FAMILY" == muse_glimmer ]]; then
    REASONING_PARSER=muse_glimmer
  elif [[ "$MODEL_FAMILY" == inkling2 ]]; then
    REASONING_PARSER=inkling
  elif [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
    REASONING_PARSER=deepseek_v41
  elif [[ "${REASONING_PARSER:-}" == qwen3 || "${REASONING_PARSER:-}" == inkling ||
          "${REASONING_PARSER:-}" == deepseek_v41 || "${REASONING_PARSER:-}" == qwen4 ||
          "${REASONING_PARSER:-}" == mistral || "${REASONING_PARSER:-}" == muse_glimmer ]]; then
    REASONING_PARSER=""
  fi
}

apply_prefix_cache_defaults() {
  ENABLE_PREFIX_CACHING=$(normalize_bool "${ENABLE_PREFIX_CACHING:-1}")
  ENABLE_PROMPT_TOKENS_DETAILS=$(normalize_bool "${ENABLE_PROMPT_TOKENS_DETAILS:-1}")
  if [[ -n "${DISABLE_PREFIX_CACHING:-}" ]]; then
    DISABLE_PREFIX_CACHING=$(normalize_bool "$DISABLE_PREFIX_CACHING")
  fi

  if [[ "${DISABLE_PREFIX_CACHING:-0}" == "1" ]]; then
    ENABLE_PREFIX_CACHING=0
  fi

  if [[ -n "${PREFIX_CACHE_RETENTION_INTERVAL:-}" ]]; then
    if [[ ! "$PREFIX_CACHE_RETENTION_INTERVAL" =~ ^(0|[1-9][0-9]*)$ ]]; then
      echo "ERROR: PREFIX_CACHE_RETENTION_INTERVAL must be a non-negative integer." >&2
      return 1
    fi
  fi
  if [[ -n "${PREFIX_CACHE_NEXT_TURN_RETENTION:-}" ]] && sm75_features_enabled; then
    PREFIX_CACHE_NEXT_TURN_RETENTION=$(normalize_bool "$PREFIX_CACHE_NEXT_TURN_RETENTION")
    if [[ "$PREFIX_CACHE_NEXT_TURN_RETENTION" == "1" ]]; then
      if [[ "$(current_prefix_cache_label)" != enabled ]]; then
        echo "ERROR: PREFIX_CACHE_NEXT_TURN_RETENTION=1 requires prefix caching to be enabled." >&2
        return 1
      fi
      VLLM_SWA_NEXT_TURN_RETENTION=1
    else
      VLLM_SWA_NEXT_TURN_RETENTION=0
    fi
    export VLLM_SWA_NEXT_TURN_RETENTION
  fi

  if config_key_has_explicit_value MAMBA_CACHE_MODE; then
    return 0
  fi

  if [[ "$(current_prefix_cache_label)" == enabled && "$MODEL_FAMILY" == qwen* ]]; then
    MAMBA_CACHE_MODE=${MAMBA_CACHE_MODE:-align}
  elif [[ "${MAMBA_CACHE_MODE:-}" == "align" ]]; then
    # align is only injected as the Qwen prefix-cache default. Clear it when
    # the current route no longer uses that default to avoid stale state bleed.
    MAMBA_CACHE_MODE=""
  fi
}

default_mm_image_limit() {
  if [[ "${MODEL_FAMILY:-}" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then
    printf '4\n'
  else
    printf '64\n'
  fi
}

normalize_mm_image_limit() {
  local value=${1:-$(default_mm_image_limit)}
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: MM_IMAGE_LIMIT must be a positive integer." >&2
    return 1
  }
  printf '%s\n' "$value"
}

normalize_message_type_defaults() {
  if config_key_has_explicit_value MESSAGE_TYPE; then
    MESSAGE_TYPE=${MESSAGE_TYPE:-text-only}
  elif [[ "${MESSAGE_TYPE:-}" == "text+image" || -n "${MM_LIMIT_JSON:-}" || "${LANGUAGE_MODEL_ONLY:-1}" == "0" ]]; then
    MESSAGE_TYPE=text+image
  else
    MESSAGE_TYPE=text-only
  fi

  if [[ "$MESSAGE_TYPE" == "text+image" ]]; then
    if ! config_key_has_explicit_value MM_LIMIT_JSON; then
      # Migrate the old generated one-image state value. Non-default JSON is
      # retained as the advanced override unless the user explicitly changes it.
      if config_key_has_explicit_value MM_IMAGE_LIMIT ||
         [[ -z "${MM_LIMIT_JSON:-}" ||
            "${MM_LIMIT_JSON:-}" == '{"image":1,"video":0,"audio":0}' ]]; then
        MM_IMAGE_LIMIT=$(normalize_mm_image_limit "${MM_IMAGE_LIMIT:-}") || return 1
        MM_LIMIT_JSON=$(printf '{"image":%s,"video":0,"audio":0}' "$MM_IMAGE_LIMIT")
      fi
    fi
    if ! config_key_has_explicit_value LANGUAGE_MODEL_ONLY; then
      LANGUAGE_MODEL_ONLY=0
    fi
    if ! config_key_has_explicit_value SKIP_MM_PROFILING; then
      SKIP_MM_PROFILING=$(normalize_bool "${SKIP_MM_PROFILING:-0}")
    fi
  else
    if ! config_key_has_explicit_value MM_LIMIT_JSON; then
      MM_LIMIT_JSON=""
    fi
    if ! config_key_has_explicit_value MM_IMAGE_LIMIT; then
      MM_IMAGE_LIMIT=""
    fi
    if ! config_key_has_explicit_value LANGUAGE_MODEL_ONLY; then
      LANGUAGE_MODEL_ONLY=1
    fi
    if ! config_key_has_explicit_value SKIP_MM_PROFILING; then
      SKIP_MM_PROFILING=1
    fi
  fi
}

current_tool_calling_label() {
  local label plugin_label

  if [[ "${ENABLE_AUTO_TOOL_CHOICE:-0}" == "1" ]]; then
    label="auto"
    if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
      label+=" / parser=$TOOL_CALL_PARSER"
    else
      label+=" / parser=<unset>"
    fi
  else
    label="off"
    if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
      label+=" / parser=$TOOL_CALL_PARSER"
    fi
  fi

  if [[ -n "${TOOL_PARSER_PLUGIN:-}" ]]; then
    plugin_label=${TOOL_PARSER_PLUGIN##*/}
    label+=" / plugin=$plugin_label"
  fi

  printf '%s\n' "$label"
}

current_prefix_cache_label() {
  if [[ "$(normalize_bool "${DISABLE_PREFIX_CACHING:-0}")" == 1 ||
        "$(normalize_bool "${ENABLE_PREFIX_CACHING:-1}")" != 1 ]]; then
    printf 'disabled'
  else
    printf 'enabled'
  fi
}

current_prefix_cache_next_turn_label() {
  if ! sm75_features_enabled 2>/dev/null; then
    printf 'off\n'
    return 0
  fi
  local value=${PREFIX_CACHE_NEXT_TURN_RETENTION:-${VLLM_SWA_NEXT_TURN_RETENTION:-0}}
  if [[ "$(normalize_bool "$value")" == 1 ]]; then
    printf 'on'
  else
    printf 'off'
  fi
}

current_repetition_penalty_label() {
  # The classic menu renders before build_args, including after state restore.
  local REPETITION_PENALTY=${REPETITION_PENALTY:-} RESOLVED_REPETITION_PENALTY
  if ! validate_repetition_penalty 2>/dev/null; then
    printf 'invalid\n'
    return 0
  fi
  if [[ -n "${RESOLVED_REPETITION_PENALTY:-}" ]]; then
    printf '%s\n' "$RESOLVED_REPETITION_PENALTY"
  else
    printf 'off\n'
  fi
}

current_activation_steering_label() {
  local vectors capture

  if ! sm75_features_enabled 2>/dev/null; then
    printf 'off\n'
    return 0
  fi
  if [[ -z "${ACTIVATION_STEERING:-}" ]]; then
    if [[ -z "${ACTIVATION_STEERING_VECTORS:-}${ACTIVATION_STEERING_CAPTURE:-}${VLLM_ACTIVATION_STEERING_VECTORS:-}${VLLM_ACTIVATION_STEERING_CAPTURE:-}" ]]; then
      printf 'off\n'
      return 0
    fi
  elif [[ "$(normalize_bool "$ACTIVATION_STEERING")" != 1 ]]; then
    printf 'off\n'
    return 0
  fi

  vectors=${ACTIVATION_STEERING_VECTORS:-${VLLM_ACTIVATION_STEERING_VECTORS:-}}
  case "$vectors" in
    "") vectors=unset ;;
    \{*) vectors="inline JSON" ;;
  esac
  capture=${ACTIVATION_STEERING_CAPTURE:-${VLLM_ACTIVATION_STEERING_CAPTURE:-}}
  if [[ -n "$capture" ]]; then
    printf 'on (vectors: %s, capture: %s)\n' "$vectors" "$capture"
  else
    printf 'on (vectors: %s)\n' "$vectors"
  fi
}

format_disk_kv_ratio_percent() {
  local raw=${1:-75}
  python3 - "$raw" <<'PY'
import sys

text = sys.argv[1].strip()
try:
    if text.endswith("%"):
        value = float(text[:-1])
    else:
        value = float(text)
        if value <= 1.0:
            value *= 100.0
    print(f"{value:g}%")
except ValueError:
    print(text)
PY
}

validate_disk_kv_cache_config() {
  [[ -n "${KV_DISK_CACHE_DIR:-}" ]] || return 0
  if [[ "${MODEL_FAMILY:-}" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then
    echo "ERROR: Disk KV cache is unavailable with Qwen4 NVFP4 KV." >&2
    return 1
  fi
  if [[ "$KV_DISK_CACHE_DIR" != /* ]]; then
    echo "ERROR: KV_DISK_CACHE_DIR must be an absolute path." >&2
    return 1
  fi
  if [[ ! "${KV_DISK_CPU_BYTES:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: KV_DISK_CPU_BYTES must be a positive byte count." >&2
    return 1
  fi
  local disk_scope=${KV_DISK_CACHE_SCOPE:-full}
  local disk_ratio=${KV_DISK_CACHE_RATIO:-75}
  local disk_min_tokens=${KV_DISK_CACHE_MIN_TOKENS:-512}
  if ! python3 - "$disk_scope" "$disk_ratio" "$disk_min_tokens" <<'PY'
import sys

scope, ratio_text, min_tokens_text = sys.argv[1:]
scope = scope.strip().lower() or "full"
valid_scope = scope in {"full", "all", "auto"}
if scope.startswith("auto:"):
    raw = scope.split(":", 1)[1]
    valid_scope = raw.isdigit() and 1 <= int(raw) <= 64
elif scope.startswith("fixed:"):
    raw = scope.split(":", 1)[1]
    valid_scope = raw.isdigit() and int(raw) > 0
elif scope.isdigit():
    valid_scope = int(scope) > 0
elif scope.startswith("ratio:"):
    raw = scope.split(":", 1)[1].strip()
    percent = raw.endswith("%")
    if percent:
        raw = raw[:-1]
    try:
        value = float(raw)
        valid_scope = 0 < (value / 100 if percent else value) <= 1 or (
            not percent and 1 < value <= 100
        )
    except ValueError:
        valid_scope = False
try:
    ratio_raw = ratio_text.strip()
    ratio_percent = ratio_raw.endswith("%")
    if ratio_percent:
        ratio_raw = ratio_raw[:-1]
    ratio = float(ratio_raw)
    if ratio_percent or ratio > 1:
        ratio /= 100
    valid_ratio = 0 < ratio <= 1
except ValueError:
    valid_ratio = False
valid_min = min_tokens_text.isdigit() and int(min_tokens_text) > 0
raise SystemExit(0 if valid_scope and valid_ratio and valid_min else 1)
PY
  then
    echo "ERROR: Invalid disk KV cache scope/ratio/min-tokens (scope=$disk_scope ratio=$disk_ratio min_tokens=$disk_min_tokens)." >&2
    return 1
  fi
  if [[ "${MODEL_FAMILY:-}" == deepseek_v41 || -n "${FLASH_NEXT_ROUTE:-}" ||
        "$(current_prefix_cache_label)" != enabled ]]; then
    echo "ERROR: Disk KV cache requires prefix caching to be enabled." >&2
    return 1
  fi
  if [[ "${PYTHONHASHSEED:-0}" != "0" ]]; then
    echo "ERROR: Disk KV cache requires PYTHONHASHSEED=0 across restarts." >&2
    return 1
  fi
}

disk_kv_transfer_config() {
  if [[ -z "${DISK_KV_CHECKPOINT_FINGERPRINT:-}" ]]; then
    echo "ERROR: Disk KV cache checkpoint fingerprint is missing." >&2
    return 1
  fi
  python3 - "$KV_DISK_CACHE_DIR" "$KV_DISK_CPU_BYTES" \
    "$DISK_KV_CHECKPOINT_FINGERPRINT" \
    "${KV_DISK_CACHE_SCOPE:-full}" "${KV_DISK_CACHE_RATIO:-75}" \
    "${KV_DISK_CACHE_MIN_TOKENS:-512}" <<'PY'
import json
import os
import sys

root_dir, cpu_bytes, fingerprint, scope, ratio_text, min_tokens = sys.argv[1:]
ratio_raw = ratio_text.strip()
ratio_percent = ratio_raw.endswith("%")
if ratio_percent:
    ratio_raw = ratio_raw[:-1]
ratio = float(ratio_raw)
if ratio_percent or ratio > 1.0:
    ratio /= 100.0
print(json.dumps({
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
        "cpu_bytes_to_use": int(cpu_bytes),
        "spec_name": "TieringOffloadingSpec",
        "prefix_cache_scope": scope,
        "prefix_cache_ratio": ratio,
        "prefix_cache_min_tokens": int(min_tokens),
        "secondary_tiers": [{
            "type": "fs",
            "root_dir": os.path.join(root_dir, f"checkpoint-{fingerprint}"),
        }],
    },
}, separators=(",", ":")))
PY
}

prepare_disk_kv_checkpoint_fingerprint() {
  DISK_KV_CHECKPOINT_FINGERPRINT=""
  [[ -n "${KV_DISK_CACHE_DIR:-}" ]] || return 0

  local method draft_checkpoint=""
  method=$(effective_speculative_method)
  if [[ "$method" != none && "$method" != mtp && -n "$method" ]]; then
    draft_checkpoint=$(effective_speculative_model)
  fi
  local -a fingerprint_args=("$MODEL_DIR" "$draft_checkpoint")
  if [[ "${CHECKPOINT_FINGERPRINT_CACHE:-1}" != 0 ]]; then
    local cache_dir=${CHECKPOINT_FINGERPRINT_CACHE_DIR:-"${RUNTIME_ROOT:-$MANAGER_ROOT}/.cache/checkpoint-fingerprints"}
    fingerprint_args+=(--cache-dir "$cache_dir")
  fi
  DISK_KV_CHECKPOINT_FINGERPRINT=$(
    python3 "$PROJECT_ROOT/tools/checkpoint_fingerprint.py" \
      "${fingerprint_args[@]}"
  ) || return 1
}

current_tq_diagnostics_label() {
  if [[ "${KV_CACHE_DTYPE:-}" != turboquant_* ]]; then
    printf 'n/a'
    return 0
  fi
  printf 'FORCE_DECODE_SDPA=%s, FORCE_CONTINUATION_SDPA=%s, MAX_KV_SPLITS=%s, K8V4_FP8_FORMAT=%s' \
    "${VLLM_TURBOQUANT_FORCE_DECODE_SDPA:-0}" \
    "${VLLM_TURBOQUANT_FORCE_CONTINUATION_SDPA:-0}" \
    "${VLLM_TURBOQUANT_MAX_KV_SPLITS:-auto}" \
    "${VLLM_TURBOQUANT_K8V4_FP8_FORMAT:-auto}"
}

gpu_device_count() {
  local devices=${1:-}
  local count=0 part
  devices=${devices// /}
  [[ -n "$devices" ]] || {
    echo 0
    return 0
  }
  IFS=',' read -r -a parts <<< "$devices"
  for part in "${parts[@]}"; do
    [[ -n "$part" ]] && count=$((count + 1))
  done
  echo "$count"
}

gpu_devices_to_indices() {
  local devices=$1
  local token line gpu_index gpu_uuid matched resolved=""
  local -a parts=() mappings=()

  command -v nvidia-smi >/dev/null 2>&1 || return 1
  mapfile -t mappings < <(
    nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null
  )
  ((${#mappings[@]} > 0)) || return 1

  IFS=',' read -r -a parts <<< "$devices"
  ((${#parts[@]} > 0)) || return 1
  for token in "${parts[@]}"; do
    token=${token//[[:space:]]/}
    [[ -n "$token" ]] || return 1
    matched=""
    for line in "${mappings[@]}"; do
      gpu_index=${line%%,*}
      gpu_uuid=${line#*,}
      gpu_index=${gpu_index//[[:space:]]/}
      gpu_uuid=${gpu_uuid//[[:space:]]/}
      if [[ "$token" == "$gpu_index" || "$token" == "$gpu_uuid" ]]; then
        matched=$gpu_index
        break
      fi
    done
    [[ -n "$matched" ]] || return 1
    [[ ",$resolved," != *",$matched,"* ]] || return 1
    if [[ -n "$resolved" ]]; then
      resolved+=",$matched"
    else
      resolved=$matched
    fi
  done
  printf '%s\n' "$resolved"
}

gpu_device_order_matches_selection() {
  local selected=$1
  local ordered=$2

  python3 - "$selected" "$ordered" <<'PY'
import sys


def parse(value: str) -> list[str]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts or any(not part.isdigit() for part in parts):
        raise ValueError
    return parts


try:
    selected = parse(sys.argv[1])
    ordered = parse(sys.argv[2])
except ValueError:
    raise SystemExit(1)

if len(ordered) != len(set(ordered)) or sorted(selected) != sorted(ordered):
    raise SystemExit(1)
PY
}

format_tp_rank_groups() {
  local devices=${1:-}
  local tp_size=${2:-1}
  local dp_size=${3:-1}
  local -a parts=()
  local index group_index=0 per_dp_count pp_count dp_index pp_index
  local group="" output="" label

  [[ "$tp_size" =~ ^[1-9][0-9]*$ && "$dp_size" =~ ^[1-9][0-9]*$ ]] || return 1
  IFS=',' read -r -a parts <<< "${devices// /}"
  ((${#parts[@]} > 0 && ${#parts[@]} % (dp_size * tp_size) == 0)) || return 1
  per_dp_count=$((${#parts[@]} / dp_size))
  pp_count=$((per_dp_count / tp_size))

  for index in "${!parts[@]}"; do
    if [[ -n "$group" ]]; then
      group+=",${parts[$index]}"
    else
      group=${parts[$index]}
    fi
    if (( (index + 1) % tp_size == 0 )); then
      [[ -n "$output" ]] && output+="  "
      if (( dp_size > 1 )); then
        dp_index=$((group_index / pp_count))
        pp_index=$((group_index % pp_count))
        if (( pp_count > 1 )); then
          label="DP${dp_index} PP${pp_index}"
        else
          label="DP${dp_index}"
        fi
        output+="${label}(TP${tp_size})=[$group]"
      elif (( pp_count > 1 )); then
        output+="PP${group_index}(TP${tp_size})=[$group]"
      else
        output+="TP0=[$group]"
      fi
      group=""
      ((group_index += 1))
    fi
  done
  printf '%s\n' "$output"
}

list_dp_sizes_for_gpu_count() {
  local count=$1 dp

  [[ "$count" =~ ^[1-9][0-9]*$ ]] || return 1
  for ((dp = 1; dp <= count; dp++)); do
    (( count % dp == 0 )) || continue
    printf '%s\n' "$dp"
  done
}

list_tp_pp_layout_options() {
  local count=$1 dp_size=${2:-1} per_replica tp pp

  [[ "$count" =~ ^[1-9][0-9]*$ && "$dp_size" =~ ^[1-9][0-9]*$ ]] || return 1
  (( count % dp_size == 0 )) || return 1
  per_replica=$((count / dp_size))
  for ((tp = 1; tp <= per_replica; tp++)); do
    (( per_replica % tp == 0 )) || continue
    pp=$((per_replica / tp))
    printf 'TP%s x PP%s\n' "$tp" "$pp"
  done
}

is_on_sm75_gpu_set() {
  selected_gpu_compute_caps || return 1
  local cap
  [[ -n "${SELECTED_GPU_CAPS_VALUE:-}" ]] || return 1
  while IFS= read -r cap || [[ -n "$cap" ]]; do
    [[ -n "$cap" ]] || continue
    [[ "$cap" == "7.5" ]] || return 1
  done <<< "$SELECTED_GPU_CAPS_VALUE"
  return 0
}

# ---------------------------------------------------------------------------
# SM75 / mainline-compatibility architecture policy (Phase 1)
# ---------------------------------------------------------------------------
# Only user intent is persisted (FORCE_SM75_FEATURES=0|1).  The effective arch
# mode is derived from the selected GPUs and never written back over saved
# per-instance SM75 values; apply_non_sm75_compat_gate() only changes in-memory
# launcher variables, and save_manager_state() swaps the saved originals back
# while writing state.
declare -gA SM75_GATE_SAVED_VALUES=()
declare -gA SM75_GATE_SAVED_PRESENT=()
declare -gA SM75_GATE_SAVED_EXPORTED=()
declare -gA SM75_GATE_SUPPRESSED_SET=()
SM75_GATE_CHANGED_KEYS=()
SM75_GATE_SUPPRESSED_KEYS=()
SM75_GATE_APPLIED=0
GPU_CAPS_CACHE_KEY="__unset__"
GPU_CAPS_CACHE_VALUE=""
GPU_CAPS_CACHE_OK=1
SELECTED_GPU_CAPS_VALUE=""
EFFECTIVE_GPU_ARCH_CLASS=""
EFFECTIVE_GPU_ARCH_MIXED=0
EFFECTIVE_GPU_CAPS_DISPLAY=""
EFFECTIVE_ARCH_MODE=""
EFFECTIVE_SM75_FEATURES_ENABLED=1

selected_gpu_compute_caps() {
  local devices raw cap out="" expected=0 count=0
  devices=${GPU_DEVICES:-}
  if [[ -z "$devices" ]]; then
    devices=$(detect_default_gpu_devices 2>/dev/null || true)
  fi
  if [[ "${GPU_CAPS_CACHE_KEY:-__unset__}" == "$devices" && "$devices" != "__unset__" ]]; then
    if [[ "${GPU_CAPS_CACHE_OK:-1}" == "0" && -n "${GPU_CAPS_CACHE_VALUE:-}" ]]; then
      SELECTED_GPU_CAPS_VALUE=${GPU_CAPS_CACHE_VALUE:-}
      return 0
    fi
    GPU_CAPS_CACHE_KEY="__unset__"
    GPU_CAPS_CACHE_VALUE=""
    GPU_CAPS_CACHE_OK=1
    SELECTED_GPU_CAPS_VALUE=""
    return 1
  fi
  expected=$(gpu_device_count "$devices" 2>/dev/null || printf '0')
  if [[ -z "$devices" || "$expected" -le 0 ]]; then
    GPU_CAPS_CACHE_KEY="__unset__"
    SELECTED_GPU_CAPS_VALUE=""
    GPU_CAPS_CACHE_OK=1
    return 1
  fi
  if ! raw=$(nvidia-smi --id="$devices" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null); then
    # Never cache a failed probe; a transient nvidia-smi error must not pin
    # this process to compatibility mode forever.
    GPU_CAPS_CACHE_KEY="__unset__"
    SELECTED_GPU_CAPS_VALUE=""
    GPU_CAPS_CACHE_OK=1
    return 1
  fi
  if [[ -n "$raw" ]]; then
    local -a caps=()
    local _bad_probe=0
    while IFS= read -r cap || [[ -n "$cap" ]]; do
      cap=${cap%$'\r'}
      cap=${cap#"${cap%%[![:space:]]*}"}
      cap=${cap%"${cap##*[![:space:]]}"}
      [[ -n "$cap" ]] || continue
      if [[ "$cap" =~ ^[0-9]+\.[0-9]+$ ]]; then
        caps+=("$cap")
        continue
      fi
      if [[ "$cap" == *","* || "$cap" == *$'\t'* ]]; then
        # --query-gpu=compute_cap --format=csv,noheader emits one value per
        # line.  Never guess a capability out of a malformed/multi-column row.
        _bad_probe=1
        break
      fi
      # Non-numeric single tokens such as N/A flow through as unknown class;
      # the whole selection then fails closed to compatibility mode.
      caps+=("$cap")
    done <<< "$raw"
    if (( _bad_probe )); then
      GPU_CAPS_CACHE_KEY="__unset__"
      SELECTED_GPU_CAPS_VALUE=""
      GPU_CAPS_CACHE_OK=1
      return 1
    fi
    count=${#caps[@]}
    if (( count != expected )); then
      # Partial/ambiguous query output is unsafe to interpret as all-native
      # SM75; treat the whole selection as unknown compatibility mode.
      GPU_CAPS_CACHE_KEY="__unset__"
      SELECTED_GPU_CAPS_VALUE=""
      GPU_CAPS_CACHE_OK=1
      return 1
    fi
    for cap in "${caps[@]}"; do
      out+="${cap}"$'\n'
    done
  fi
  if [[ -z "$out" ]]; then
    GPU_CAPS_CACHE_KEY="__unset__"
    SELECTED_GPU_CAPS_VALUE=""
    GPU_CAPS_CACHE_OK=1
    return 1
  fi
  GPU_CAPS_CACHE_KEY=$devices
  GPU_CAPS_CACHE_VALUE=$out
  SELECTED_GPU_CAPS_VALUE=$out
  GPU_CAPS_CACHE_OK=0
  return 0
}

classify_selected_gpu_arch() {
  local caps=${SELECTED_GPU_CAPS_VALUE:-} cap major minor
  local seen_sm75=0 seen_non=0 seen_legacy=0 seen_unknown=0
  while IFS= read -r cap || [[ -n "$cap" ]]; do
    [[ -n "$cap" ]] || continue
    if [[ "$cap" == "7.5" ]]; then
      seen_sm75=1
    elif [[ "$cap" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      major=$((10#${BASH_REMATCH[1]}))
      minor=$((10#${BASH_REMATCH[2]}))
      if (( major > 7 || (major == 7 && minor > 5) )); then
        seen_non=1
      elif (( major < 7 || (major == 7 && minor < 5) )); then
        seen_legacy=1
      else
        # Numerically 7.5 but not the exact canonical string (e.g. 7.05/7.50):
        # fail closed instead of claiming native SM75.
        seen_unknown=1
      fi
    else
      seen_unknown=1
    fi
  done <<< "$caps"
  if (( seen_legacy )); then
    EFFECTIVE_GPU_ARCH_CLASS=unsupported_legacy
  elif (( seen_non )); then
    EFFECTIVE_GPU_ARCH_CLASS=non_sm75
  elif (( seen_unknown )); then
    EFFECTIVE_GPU_ARCH_CLASS=unknown
  elif (( seen_sm75 )); then
    EFFECTIVE_GPU_ARCH_CLASS=sm75
  else
    EFFECTIVE_GPU_ARCH_CLASS=unknown
  fi
  local kinds=0
  (( seen_sm75 )) && kinds=$((kinds + 1))
  (( seen_non )) && kinds=$((kinds + 1))
  (( seen_legacy )) && kinds=$((kinds + 1))
  (( seen_unknown )) && kinds=$((kinds + 1))
  if (( kinds > 1 )); then
    EFFECTIVE_GPU_ARCH_MIXED=1
  else
    EFFECTIVE_GPU_ARCH_MIXED=0
  fi
  EFFECTIVE_GPU_CAPS_DISPLAY=$(printf '%s' "$caps" | awk 'NF { printf "%s%s", sep, $0; sep="," }')
}

resolve_effective_arch_mode() {
  # Never trust cache variables supplied by --set/presets/env or a previous
  # probe; run the authoritative probe and check its success status.
  GPU_CAPS_CACHE_KEY="__unset__"
  GPU_CAPS_CACHE_VALUE=""
  GPU_CAPS_CACHE_OK=1
  SELECTED_GPU_CAPS_VALUE=""
  if ! selected_gpu_compute_caps; then
    SELECTED_GPU_CAPS_VALUE=""
  fi
  classify_selected_gpu_arch
  FORCE_SM75_FEATURES=${FORCE_SM75_FEATURES:-0}
  case "${FORCE_SM75_FEATURES}" in
    1|true|yes|on) FORCE_SM75_FEATURES=1 ;;
    *) FORCE_SM75_FEATURES=0 ;;
  esac
  case "${EFFECTIVE_GPU_ARCH_CLASS}" in
    sm75)
      # Pure SM75 is native mode; never keep a stale forced flag.
      FORCE_SM75_FEATURES=0
      EFFECTIVE_ARCH_MODE=sm75_native
      EFFECTIVE_SM75_FEATURES_ENABLED=1
      ;;
    non_sm75|unsupported_legacy|unknown)
      if [[ "$FORCE_SM75_FEATURES" == 1 ]]; then
        EFFECTIVE_ARCH_MODE=sm75_forced
        EFFECTIVE_SM75_FEATURES_ENABLED=1
      else
        EFFECTIVE_ARCH_MODE=mainline_compat
        EFFECTIVE_SM75_FEATURES_ENABLED=0
      fi
      ;;
    *)
      EFFECTIVE_GPU_ARCH_CLASS=unknown
      if [[ "$FORCE_SM75_FEATURES" == 1 ]]; then
        EFFECTIVE_ARCH_MODE=sm75_forced
        EFFECTIVE_SM75_FEATURES_ENABLED=1
      else
        EFFECTIVE_ARCH_MODE=mainline_compat
        EFFECTIVE_SM75_FEATURES_ENABLED=0
      fi
      ;;
  esac
  export EFFECTIVE_ARCH_MODE EFFECTIVE_GPU_ARCH_CLASS EFFECTIVE_GPU_ARCH_MIXED
}

sm75_features_enabled() {
  # Direct callers / unit tests that never run the launch gate keep the legacy
  # SM75 behavior; the authoritative gate below is always applied in the main
  # launch flows.
  if [[ "${SM75_GATE_APPLIED:-0}" != "1" ]]; then
    return 0
  fi
  [[ "${EFFECTIVE_SM75_FEATURES_ENABLED:-0}" == "1" ]]
}

detect_gpu_arch_class() {
  resolve_effective_arch_mode
  printf '%s\n' "$EFFECTIVE_GPU_ARCH_CLASS"
}

_sm75_key_is_sm75_only() {
  case "$1" in
    QWEN4_SM75_TUNING|QWEN4_HC_SP|VLLM_SM75_PREFER_HUMMING|DEEPSEEK_MARLIN|\
    PLE_PLACEMENT|VLLM_KV_CACHE_LAYOUT|PREFIX_CACHE_RETENTION_INTERVAL|\
    PREFIX_CACHE_NEXT_TURN_RETENTION|ACTIVATION_STEERING|\
    ACTIVATION_STEERING_VECTORS|ACTIVATION_STEERING_CAPTURE|\
    DECODE_CONTEXT_PARALLEL_SIZE|VLLM_DFLASH_PREP_SEQ_LENS|\
    VLLM_TRITON_NONCAUSAL_SPLITK|\
    VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC|VLLM_SPARSE_INDEXER_MAX_LOGITS_MB|\
    VLLM_USE_BREAKABLE_CUDAGRAPH|SPECULATIVE_DRAFT_SAMPLE_METHOD|\
    SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH|SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION)
      return 0 ;;
    QWEN4_*|MUSE_*|NEMO_*|INKLING_*|GGUF_*|VLLM_SM75_*|VLLM_QWEN4_*|\
    VLLM_MUSE_*|VLLM_NEMO_*|VLLM_INKLING_*|VLLM_TURBOQUANT_*|VLLM_DFLASH_*|\
    VLLM_SWA_*|VLLM_ACTIVATION_*|VLLM_QWEN_AUDIT_*|VLLM_INT8KV_*|PREFIX_CACHE_*)
      return 0 ;;
  esac
  return 1
}

restore_sm75_gate_memory() {
  local key
  if [[ "${SM75_GATE_APPLIED:-0}" != "1" && ${#SM75_GATE_CHANGED_KEYS[@]} -eq 0 ]]; then
    return 0
  fi
  for key in "${SM75_GATE_CHANGED_KEYS[@]}"; do
    if [[ "${SM75_GATE_SAVED_PRESENT[$key]:-0}" == "1" ]]; then
      printf -v "$key" '%s' "${SM75_GATE_SAVED_VALUES[$key]}"
      if [[ "${SM75_GATE_SAVED_EXPORTED[$key]:-0}" == "1" ]]; then
        export "$key"
      else
        export -n "$key" 2>/dev/null || true
      fi
    else
      unset "$key" || true
    fi
  done
  SM75_GATE_CHANGED_KEYS=()
  SM75_GATE_SUPPRESSED_KEYS=()
  SM75_GATE_SAVED_VALUES=()
  SM75_GATE_SAVED_PRESENT=()
  SM75_GATE_SAVED_EXPORTED=()
  SM75_GATE_SUPPRESSED_SET=()
  SM75_GATE_APPLIED=0
}

_sm75_gate_apply() {
  local key=$1 new_value=$2 orig="" was_defined=0 decl=""
  if declare -p "$key" >/dev/null 2>&1; then
    was_defined=1
    orig=${!key}
    decl=$(declare -p "$key" 2>/dev/null || true)
  fi
  if [[ "$new_value" == "__UNSET__" ]]; then
    (( was_defined )) || return 0
    if [[ -z "${SM75_GATE_SAVED_PRESENT[$key]+x}" ]]; then
      SM75_GATE_SAVED_PRESENT[$key]=1
      SM75_GATE_SAVED_VALUES[$key]=$orig
      if [[ "$decl" == "declare -x"* ]]; then
        SM75_GATE_SAVED_EXPORTED[$key]=1
      else
        SM75_GATE_SAVED_EXPORTED[$key]=0
      fi
      SM75_GATE_CHANGED_KEYS+=("$key")
    fi
    [[ -n "$orig" ]] && SM75_GATE_SUPPRESSED_KEYS+=("$key")
    SM75_GATE_SUPPRESSED_SET["$key"]=1
    unset "$key" || true
    return 0
  fi
  if (( was_defined )) && [[ "$orig" == "$new_value" ]]; then
    return 0
  fi
  if [[ -z "${SM75_GATE_SAVED_PRESENT[$key]+x}" ]]; then
    if (( was_defined )); then
      SM75_GATE_SAVED_PRESENT[$key]=1
      SM75_GATE_SAVED_VALUES[$key]=$orig
      if [[ "$decl" == "declare -x"* ]]; then
        SM75_GATE_SAVED_EXPORTED[$key]=1
      else
        SM75_GATE_SAVED_EXPORTED[$key]=0
      fi
    else
      SM75_GATE_SAVED_PRESENT[$key]=0
      SM75_GATE_SAVED_VALUES[$key]=""
      SM75_GATE_SAVED_EXPORTED[$key]=0
    fi
    SM75_GATE_CHANGED_KEYS+=("$key")
  fi
  [[ -n "$orig" && "$orig" != "$new_value" ]] && SM75_GATE_SUPPRESSED_KEYS+=("$key")
  printf -v "$key" '%s' "$new_value"
  export "$key" || true
}

_sm75_gate_normalize_generic_fields() {
  local key value lower
  key=KV_CACHE_DTYPE
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    case "$value" in
      ""|auto|fp16|float16|bfloat16|fp8|fp8_e4m3|fp8_e5m2) ;;
      *) _sm75_gate_apply "$key" auto ;;
    esac
  fi
  key=SPECULATIVE_METHOD
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    case "$value" in
      ""|none|mtp) ;;
      *)
        _sm75_gate_apply "$key" none
        _sm75_gate_apply SPECULATIVE_TOKENS 0
        _sm75_gate_apply SPECULATIVE_MODEL ""
        ;;
    esac
  else
    local dflash_key
    for dflash_key in \
      SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH \
      SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION \
      SPECULATIVE_DRAFT_SAMPLE_METHOD \
      SPECULATIVE_ATTENTION_BACKEND \
      SPECULATIVE_DRAFT_TP_SIZE \
      SPECULATIVE_MAX_MODEL_LEN \
      SPECULATIVE_KV_CACHE_DTYPE; do
      if declare -p "$dflash_key" >/dev/null 2>&1; then
        _sm75_gate_apply "$dflash_key" "__UNSET__"
      fi
    done
  fi
  key=SPECULATIVE_KV_CACHE_DTYPE
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    case "$value" in
      ""|auto|float16|fp8) ;;
      *) _sm75_gate_apply "$key" auto ;;
    esac
  fi
  key=QUANTIZATION
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    lower=${value,,}
    case "$lower" in
      humming|fractional_q4|sm75_wint8|inkling2)
        _sm75_gate_apply "$key" ""
        ;;
      esac
  fi
  key=ATTENTION_BACKEND
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    lower=${value,,}
    case "$lower" in
      *flashqla*|*sm75*) _sm75_gate_apply "$key" "__UNSET__" ;;
    esac
  fi
  key=SPECULATIVE_METHOD
  if declare -p "$key" >/dev/null 2>&1; then
    value=${!key}
    case "$value" in
      ""|none|mtp)
        local dflash_key
        for dflash_key in \
          SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH \
          SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION \
          SPECULATIVE_DRAFT_SAMPLE_METHOD \
          SPECULATIVE_ATTENTION_BACKEND \
          SPECULATIVE_DRAFT_TP_SIZE \
          SPECULATIVE_MAX_MODEL_LEN \
          SPECULATIVE_KV_CACHE_DTYPE; do
          if declare -p "$dflash_key" >/dev/null 2>&1; then
            _sm75_gate_apply "$dflash_key" "__UNSET__"
          fi
        done
        if [[ "$value" == "" || "$value" == none ]] &&
           declare -p SPECULATIVE_MODEL >/dev/null 2>&1; then
          _sm75_gate_apply SPECULATIVE_MODEL "__UNSET__"
        fi
        ;;
    esac
  fi
  if declare -p SPECULATIVE_CONFIG >/dev/null 2>&1; then
    if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
      _sm75_gate_apply SPECULATIVE_CONFIG "__UNSET__"
    fi
  fi
  local json_key json_value json_cleaned
  for json_key in ADDITIONAL_CONFIG_JSON COMPILATION_CONFIG_JSON HF_OVERRIDES_JSON; do
    declare -p "$json_key" >/dev/null 2>&1 || continue
    json_value=${!json_key}
    [[ -n "$json_value" ]] || continue
    json_cleaned=$(python3 - "$json_value" <<'PY'
import json
import sys

raw = sys.argv[1]
try:
    parsed = json.loads(raw)
except Exception:
    print(raw)
    raise SystemExit(0)
if not isinstance(parsed, (dict, list)):
    print(raw)
    raise SystemExit(0)

drop = object()


def clean(item):
    if isinstance(item, dict):
        result = {}
        for key, value in item.items():
            lowered = str(key).lower()
            if lowered in {"qwen4_loop_adapter", "qwen4_moe", "use_breakable_cudagraph"} or "sm75" in lowered:
                continue
            if lowered == "gdn_prefill_backend" and str(value).lower() == "flashqla_legacy":
                continue
            cleaned = clean(value)
            if cleaned is not drop:
                result[key] = cleaned
        return result
    if isinstance(item, list):
        return [value for value in (clean(child) for child in item) if value is not drop]
    if isinstance(item, str):
        lowered = item.lower()
        if lowered == "flashqla_legacy" or lowered.startswith("vllm_sm75"):
            return drop
    return item


sanitized = clean(parsed)
if sanitized == parsed:
    print(raw)
else:
    print(json.dumps(sanitized) if sanitized else "")
PY
) || {
      _sm75_gate_apply "$json_key" "__UNSET__"
      continue
    }
    if [[ "$json_cleaned" != "$json_value" ]]; then
      _sm75_gate_apply "$json_key" "$json_cleaned"
    fi
  done
}

_sm75_state_preserve_key() {
  local key=$1 value=$2
  if [[ -z "${SM75_GATE_SAVED_PRESENT[$key]+x}" ]]; then
    SM75_GATE_CHANGED_KEYS+=("$key")
    SM75_GATE_SAVED_EXPORTED[$key]=0
  fi
  SM75_GATE_SAVED_PRESENT[$key]=1
  SM75_GATE_SAVED_VALUES[$key]=$value
  if [[ -n "$value" ]]; then
    SM75_GATE_SUPPRESSED_KEYS+=("$key")
  fi
}

sm75_read_state_pairs() {
  # Non-executing decoder for the shell-quoted state file (%q and shlex
  # quoting).  Never source untrusted state from print/preflight paths.
  python3 - "$1" <<'PY'
import re
import shlex
import sys

path = sys.argv[1]


def decode_ansi_c(body: str) -> str:
    simple = {
        "a": "\a",
        "b": "\b",
        "e": "\x1b",
        "E": "\x1b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "v": "\v",
        "\\": "\\",
        "'": "'",
        '"': '"',
    }
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out += ch.encode("utf-8", "surrogateescape")
            i += 1
            continue
        i += 1
        if i >= len(body):
            out += b"\\"
            break
        code = body[i]
        i += 1
        if code in simple:
            out += simple[code].encode("utf-8")
        elif code in "01234567":
            digits = code
            while i < len(body) and len(digits) < 3 and body[i] in "01234567":
                digits += body[i]
                i += 1
            out.append(int(digits, 8) & 0xFF)
        elif code == "x":
            digits = ""
            while i < len(body) and len(digits) < 2 and body[i] in "0123456789abcdefABCDEF":
                digits += body[i]
                i += 1
            if not digits:
                out += b"\\x"
                continue
            out.append(int(digits, 16))
        elif code == "u" and i + 4 <= len(body):
            try:
                out += chr(int(body[i : i + 4], 16)).encode("utf-8", "surrogatepass")
            except ValueError:
                out += b"\\u"
                continue
            i += 4
        elif code == "U" and i + 8 <= len(body):
            try:
                out += chr(int(body[i : i + 8], 16)).encode("utf-8", "surrogatepass")
            except ValueError:
                out += b"\\U"
                continue
            i += 8
        elif code == "c" and i < len(body):
            out.append(ord(body[i]) & 0x1F)
            i += 1
        else:
            out += ("\\" + code).encode("utf-8", "surrogateescape")
    return bytes(out).decode("utf-8", "surrogateescape")


def decode(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if text.startswith("$'") and text.endswith("'") and len(text) >= 3:
        return decode_ansi_c(text[2:-1])
    try:
        parts = shlex.split(text, posix=True)
        return parts[0] if parts else ""
    except ValueError:
        if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
            return text[1:-1]
        return text


try:
    with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="\n") as stream:
        for line in stream:
            match = re.match(
                r"^(launcher_state_version|[A-Z][A-Z0-9_]*)=(.*)$",
                line.rstrip("\n"),
            )
            if not match:
                continue
            key, raw = match.groups()
            sys.stdout.buffer.write(key.encode("ascii"))
            sys.stdout.buffer.write(b"\0")
            sys.stdout.buffer.write(decode(raw).encode("utf-8", "surrogateescape"))
            sys.stdout.buffer.write(b"\0")
except OSError:
    pass
PY
}

_sm75_load_state_originals() {
  local state_file=${STATE_FILE:-}
  [[ -f "$state_file" ]] || return 0
  local -A old=()
  local key value
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    old["$key"]=$value
  done < <(sm75_read_state_pairs "$state_file")
  for key in "${!old[@]}"; do
    if _sm75_key_is_sm75_only "$key"; then
      _sm75_state_preserve_key "$key" "${old[$key]}"
    fi
  done
  local old_kv=${old[KV_CACHE_DTYPE]-}
  case "$old_kv" in
    ""|auto|fp16|float16|bfloat16|fp8|fp8_e4m3|fp8_e5m2) ;;
    *) _sm75_state_preserve_key KV_CACHE_DTYPE "$old_kv" ;;
  esac
  local old_quant=${old[QUANTIZATION]-}
  case "${old_quant,,}" in
    humming|fractional_q4|sm75_wint8|inkling2)
      _sm75_state_preserve_key QUANTIZATION "$old_quant"
      ;;
  esac
  local old_method=${old[SPECULATIVE_METHOD]-}
  case "$old_method" in
    ""|none|mtp) ;;
    *)
      _sm75_state_preserve_key SPECULATIVE_METHOD "$old_method"
      [[ -n "${old[SPECULATIVE_TOKENS]+x}" ]] && _sm75_state_preserve_key SPECULATIVE_TOKENS "${old[SPECULATIVE_TOKENS]}"
      [[ -n "${old[SPECULATIVE_MODEL]+x}" ]] && _sm75_state_preserve_key SPECULATIVE_MODEL "${old[SPECULATIVE_MODEL]}"
      [[ -n "${old[SPECULATIVE_KV_CACHE_DTYPE]+x}" ]] && _sm75_state_preserve_key SPECULATIVE_KV_CACHE_DTYPE "${old[SPECULATIVE_KV_CACHE_DTYPE]}"
      ;;
  esac
  local old_spec_kv=${old[SPECULATIVE_KV_CACHE_DTYPE]-}
  case "$old_spec_kv" in
    ""|auto|float16|fp8) ;;
    *) _sm75_state_preserve_key SPECULATIVE_KV_CACHE_DTYPE "$old_spec_kv" ;;
  esac
  if [[ -n "${old[SPECULATIVE_CONFIG]+x}" && -n "${old[SPECULATIVE_CONFIG]}" ]]; then
    _sm75_state_preserve_key SPECULATIVE_CONFIG "${old[SPECULATIVE_CONFIG]}"
  fi
  # Console/non-interactive compatibility launches pass fallback values for
  # fields they cannot forward.  Preserve every old DFlash/draft field from the
  # state file, including the three generic ones not classified SM75-only.
  for key in \
    SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH \
    SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION \
    SPECULATIVE_DRAFT_SAMPLE_METHOD \
    SPECULATIVE_ATTENTION_BACKEND \
    SPECULATIVE_DRAFT_TP_SIZE \
    SPECULATIVE_MAX_MODEL_LEN; do
    if [[ -n "${old[$key]+x}" && -n "${old[$key]}" ]]; then
      _sm75_state_preserve_key "$key" "${old[$key]}"
    fi
  done
  local old_attention=${old[ATTENTION_BACKEND]-}
  case "${old_attention,,}" in
    *flashqla*|*sm75*)
      _sm75_state_preserve_key ATTENTION_BACKEND "$old_attention"
      ;;
  esac
  local old_config_key old_config_value
  for old_config_key in ADDITIONAL_CONFIG_JSON HF_OVERRIDES_JSON COMPILATION_CONFIG_JSON; do
    old_config_value=${old[$old_config_key]-}
    [[ -n "$old_config_value" ]] || continue
    if python3 - "$old_config_value" <<'PY'
import json
import sys

raw = sys.argv[1]
tokens = (
    "flashqla_legacy",
    "qwen4_loop_adapter",
    "qwen4_moe",
    "vllm_sm75",
    "sm75_",
    "use_breakable_cudagraph",
)
try:
    parsed = json.loads(raw)
except Exception:
    lowered = raw.lower()
    raise SystemExit(0 if any(token in lowered for token in tokens) else 1)

forbidden_keys = {"qwen4_loop_adapter", "qwen4_moe", "use_breakable_cudagraph"}


def has_forbidden(item):
    if isinstance(item, dict):
        for key, value in item.items():
            lowered = str(key).lower()
            if lowered in forbidden_keys or "sm75" in lowered:
                return True
            if lowered == "gdn_prefill_backend" and str(value).lower() == "flashqla_legacy":
                return True
            if has_forbidden(value):
                return True
        return False
    if isinstance(item, list):
        return any(has_forbidden(value) for value in item)
    if isinstance(item, str):
        lowered = item.lower()
        return lowered == "flashqla_legacy" or lowered.startswith("vllm_sm75")
    return False


raise SystemExit(0 if has_forbidden(parsed) else 1)
PY
    then
      _sm75_state_preserve_key "$old_config_key" "$old_config_value"
    fi
  done
}

_sm75_gate_fail_unsupported_route() {
  local route=$1
  if [[ "${EFFECTIVE_ARCH_MODE:-}" == "sm75_forced" ]]; then
    echo "ERROR: $route cannot run on the selected GPU: it relies on SM75-only kernels/loaders/formats that are unavailable even with forced SM75 feature settings." >&2
  else
    echo "ERROR: Non-SM75 mainline compatibility mode cannot run $route: it relies on SM75-only kernels/loaders/formats." >&2
    echo "       Use an SM75 GPU; forced SM75 features are also blocked for this route." >&2
  fi
  return 1
}

sm75_ignored_settings_label() {
  if ((${#SM75_GATE_SUPPRESSED_KEYS[@]})); then
    printf '%s\n' "${SM75_GATE_SUPPRESSED_KEYS[@]}" | sort -u | paste -sd' ' -
  else
    printf 'none'
  fi
}

sm75_compat_route_guard() {
  [[ "${SM75_GATE_APPLIED:-0}" == "1" ]] || return 0
  local family_lower=${MODEL_FAMILY:-}
  local variant_lower=${MODEL_VARIANT:-}
  family_lower=${family_lower,,}
  variant_lower=${variant_lower,,}
  case "${EFFECTIVE_ARCH_MODE:-}" in
    mainline_compat|sm75_forced) ;;
    *) return 0 ;;
  esac
  case "${MODEL_FAMILY:-}" in
    deepseek_v41)
      _sm75_gate_fail_unsupported_route "DeepSeek V4.1 GGUF (deepseek_v41_gguf loader)" || return 1
      ;;
    nemochonk)
      _sm75_gate_fail_unsupported_route "NemoChonk (Humming/Mistral fork runtime)" || return 1
      ;;
  esac
  if [[ -n "${FLASH_NEXT_ROUTE:-}" ||
        "$family_lower" == *flash*next* ||
        "$variant_lower" == *flash*next* ]]; then
    _sm75_gate_fail_unsupported_route "Qwen3.8 Flash-Next (vllm_sm75_flash_next)" || return 1
  fi
  if [[ "${QWEN4_LOOP:-0}" == "1" ]]; then
    _sm75_gate_fail_unsupported_route "Looped Qwen4 adapter" || return 1
  fi
  if [[ "${EFFECTIVE_ARCH_MODE:-}" == "sm75_forced" &&
        -n "${ADDITIONAL_CONFIG_JSON:-}" ]]; then
    if python3 - "$ADDITIONAL_CONFIG_JSON" <<'PY'
import json
import sys

try:
    config = json.loads(sys.argv[1])
except ValueError:
    raise SystemExit(1)


def has_loop_adapter(item):
    if isinstance(item, dict):
        if "qwen4_loop_adapter" in item:
            return True
        return any(has_loop_adapter(value) for value in item.values())
    if isinstance(item, list):
        return any(has_loop_adapter(value) for value in item)
    return False


raise SystemExit(0 if has_loop_adapter(config) else 1)
PY
    then
      _sm75_gate_fail_unsupported_route "Looped Qwen4 adapter (raw additional config)" || return 1
    fi
  fi
  return 0
}

apply_non_sm75_compat_gate() {
  local key
  local -A seen=()
  local -a candidates=()
  restore_sm75_gate_memory
  resolve_effective_arch_mode
  SM75_GATE_APPLIED=1
  if [[ "$EFFECTIVE_ARCH_MODE" == "sm75_native" ]]; then
    return 0
  fi
  if [[ "$EFFECTIVE_ARCH_MODE" == "sm75_forced" ]]; then
    echo "WARNING: FORCE_SM75_FEATURES=1 on non-SM75 GPUs (class=${EFFECTIVE_GPU_ARCH_CLASS}, caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}). SM75 features are forced; compatibility and quality risks are yours." >&2
    if [[ "${EFFECTIVE_GPU_ARCH_CLASS}" == "unsupported_legacy" ]]; then
      echo "WARNING: selected GPU is older than SM75; SM75 kernels are likely to fail." >&2
    fi
    sm75_compat_route_guard || return 1
    return 0
  fi
  if [[ "${EFFECTIVE_GPU_ARCH_CLASS}" == "unsupported_legacy" ]]; then
    echo "WARNING: selected GPU is older than SM75 (caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}); mainline compatibility mode is active and the route may fail." >&2
  elif [[ "${EFFECTIVE_GPU_ARCH_MIXED}" == "1" ]]; then
    echo "WARNING: mixed SM75 and non-SM75 GPUs (caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}); the whole instance uses mainline compatibility mode." >&2
  elif [[ "${EFFECTIVE_GPU_ARCH_CLASS}" == "non_sm75" ]]; then
    echo "WARNING: non-SM75 GPUs selected (caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}); applying vLLM mainline compatibility settings (repository image is still used)." >&2
  else
    echo "WARNING: GPU compute capability unknown (caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}); treating as non-SM75 mainline compatibility for safety." >&2
  fi
  # Strong SM75-only loaders/formats fail early with a clear message.
  sm75_compat_route_guard || return 1
  # Neutralize explicit SM75 only axes that otherwise fail validation.
  for key in QWEN4_SM75_TUNING QWEN4_HC_SP VLLM_SM75_PREFER_HUMMING DEEPSEEK_MARLIN; do
    if declare -p "$key" >/dev/null 2>&1; then
      _sm75_gate_apply "$key" 0
    fi
  done
  # Suppress every other SM75-only route/env setting in memory.
  candidates=(
    "${ROUTE_PROFILE_KEYS[@]}" "${NON_INTERACTIVE_CONFIG_KEYS[@]}"
    "${INSTANCE_PRESET_EXTRA_KEYS[@]}"
    VLLM_SM75_QSA_INDEXER_CUBLAS VLLM_SM75_QSA_ATTN_CUDA
    VLLM_SM75_QSA_INDEXER_DECODE_WMMA
    VLLM_SM75_QSA_GDN_WARPS VLLM_QWEN4_SM75_GDN_WARPS
    VLLM_SM75_SPEC_SYNC_MODE
  )
  while IFS= read -r key; do
    [[ -n "$key" ]] && candidates+=("$key")
  done < <(compgen -e || true)
  for key in "${candidates[@]}"; do
    [[ -n "$key" ]] || continue
    [[ -n "${seen[$key]+x}" ]] && continue
    seen[$key]=1
    case "$key" in
      FORCE_SM75_FEATURES|QWEN4_SM75_TUNING|QWEN4_HC_SP|VLLM_SM75_PREFER_HUMMING|DEEPSEEK_MARLIN)
        continue ;;
      NEMO_DOCKER_BASE_IMAGE|*_DOCKER_BASE_IMAGE|*_DOCKER_IMAGE)
        continue ;;
    esac
    _sm75_key_is_sm75_only "$key" || continue
    _sm75_gate_apply "$key" "__UNSET__"
  done
  _sm75_gate_normalize_generic_fields
  _sm75_load_state_originals
  if ((${#SM75_GATE_SUPPRESSED_KEYS[@]})); then
    local joined
    joined=$(printf '%s\n' "${SM75_GATE_SUPPRESSED_KEYS[@]}" | sort -u | paste -sd, -)
    echo "SM75 compatibility: saved-but-ignored settings: ${joined%,}" >&2
  fi
  return 0
}

recommend_gpu_rank_order() {
  local devices=$1
  local tp_size=$2
  local pp_size=$3
  local dp_size=${4:-1}
  local helper="$MANAGER_ROOT/tools/recommend_gpu_topology.py"

  [[ -f "$helper" ]] || return 1
  python3 "$helper" --devices "$devices" --tp-size "$tp_size" \
    --pp-size "$pp_size" --dp-size "$dp_size"
}

model_history_file() {
  case "$1" in
    target|draft) printf '%s/model-%s-history\n' "$LOG_DIR" "$1" ;;
    *) return 1 ;;
  esac
}

record_model_history() {
  local kind=$1 path=$2 file tmp entry existing duplicate count=0
  local -a kept=()
  [[ -d "$path" && "$path" != *$'\n'* ]] || path=""
  file=$(model_history_file "$kind") || return 1
  [[ -n "$path" || -f "$file" ]] || return 0
  mkdir -p "$LOG_DIR"
  tmp=$(mktemp "${file}.XXXXXX") || return 1
  if [[ -n "$path" ]]; then
    printf '%s\n' "$path" > "$tmp"
    kept+=("$path")
    count=1
  fi
  if [[ -f "$file" ]]; then
    while IFS= read -r entry && (( count < MODEL_HISTORY_LIMIT )); do
      [[ -n "$entry" && "$entry" != *$'\n'* && -d "$entry" ]] || continue
      duplicate=0
      for existing in "${kept[@]}"; do
        [[ "$entry" == "$existing" ]] && { duplicate=1; break; }
      done
      (( duplicate == 0 )) || continue
      printf '%s\n' "$entry" >> "$tmp"
      kept+=("$entry")
      count=$((count + 1))
    done < "$file"
  fi
  mv -f -- "$tmp" "$file"
}

select_model_path() {
  local kind=$1 label=$2 default=${3:-} required=$4
  local file entry selected
  local -a choices=("Enter another path")
  record_model_history "$kind" "$default" || true
  file=$(model_history_file "$kind") || return 1
  if [[ -f "$file" ]]; then
    while IFS= read -r entry; do
      [[ -n "$entry" && -d "$entry" ]] && choices+=("$entry")
    done < "$file"
  fi
  if ((${#choices[@]} > 1)); then
    [[ "$required" == 0 ]] && choices+=("Clear draft model")
    selected=$(menu_select "$label (recent directories)" "${default:-Enter another path}" "${choices[@]}") || return 1
    case "$selected" in
      "Clear draft model") printf '\n'; return 0 ;;
      "Enter another path") ;;
      *) record_model_history "$kind" "$selected" || true; printf '%s\n' "$selected"; return 0 ;;
    esac
  fi
  case "$required" in
    1) selected=$(prompt_required_dir "$label" "$default") || return 1 ;;
    2)
      while true; do
        selected=$(prompt_default "$label" "$default") || return 1
        [[ -n "$selected" ]] && break
        is_tty || return 1
        echo "Draft model path or repository is required." >/dev/tty
      done
      ;;
    *) selected=$(prompt_optional "$label" "$default") || return 1 ;;
  esac
  record_model_history "$kind" "$selected" || true
  printf '%s\n' "$selected"
}

qwen4_mtp_draft() {
  local draft=$1
  [[ -r "$draft/config.json" ]] || return 1
  [[ "$(model_family_from_config "$draft" 2>/dev/null)" == qwen4_moe ]] || return 1

  python3 - "$draft/config.json" <<'PY_MTP'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
text = config.get("text_config") or config
mtp = text.get("mtp") or {}
layers = text.get("mtp_num_hidden_layers") or mtp.get("num_hidden_layers")
raise SystemExit(not (type(layers) is int and layers > 0))
PY_MTP
}

resolve_relative_speculative_model() {
  local draft=${SPECULATIVE_MODEL:-} parent
  [[ -n "$draft" && "$draft" != /* && ! -d "$draft" ]] || return 0
  parent=$(dirname "$MODEL_DIR")
  [[ -d "$parent/$draft" ]] || return 0
  SPECULATIVE_MODEL="$parent/$draft"
  export SPECULATIVE_MODEL
}

select_dp_layout() {
  local devices=$1
  local count dp option selected default=""
  local -a options=()

  count=$(gpu_device_count "$devices")
  (( count > 0 )) || return 1
  while IFS= read -r dp; do
    [[ -n "$dp" ]] || continue
    option="DP${dp}"
    options+=("$option")
    if [[ "${DP_SIZE:-1}" == "$dp" ]]; then
      default=$option
    fi
  done < <(list_dp_sizes_for_gpu_count "$count")
  ((${#options[@]} > 0)) || return 1
  default=${default:-DP1}
  selected=$(menu_select "DP size" "$default" "${options[@]}") || return 1
  [[ "$selected" =~ ^DP([0-9]+)$ ]] || return 1
  DP_SIZE=${BASH_REMATCH[1]}
}

select_tp_pp_layout() {
  local devices=$1
  local dp_size=${DP_SIZE:-1}
  local count per_replica option selected default=""
  local -a options=()

  count=$(gpu_device_count "$devices")
  (( count > 0 )) || return 1
  [[ "$dp_size" =~ ^[1-9][0-9]*$ ]] || return 1
  (( count % dp_size == 0 )) || {
    echo "ERROR: selected GPU count ($count) is not divisible by DP size ($dp_size)." >&2
    return 1
  }
  per_replica=$((count / dp_size))
  mapfile -t options < <(list_tp_pp_layout_options "$count" "$dp_size")
  ((${#options[@]} > 0)) || return 1
  for option in "${options[@]}"; do
    if [[ "$option" == "TP${TP_SIZE:-} x PP${PP_SIZE:-1}" ]]; then
      default=$option
      break
    fi
  done
  default=${default:-"TP${per_replica} x PP1"}
  selected=$(menu_select "TP / PP layout" "$default" "${options[@]}") || return 1
  [[ "$selected" =~ ^TP([0-9]+)[[:space:]]x[[:space:]]PP([0-9]+)$ ]] || return 1

  TP_SIZE=${BASH_REMATCH[1]}
  PP_SIZE=${BASH_REMATCH[2]}
}

confirm_gpu_rank_order() {
  local selected_devices=$1
  local recommendation recommended_devices topology_summary answer

  recommended_devices=$selected_devices
  topology_summary="Topology probe unavailable; preserving the selected order."
  if recommendation=$(recommend_gpu_rank_order "$selected_devices" "$TP_SIZE" "$PP_SIZE" "${DP_SIZE:-1}" 2>&1); then
    recommended_devices=$(json_config_field "$recommendation" ordered_devices 2>/dev/null || true)
    topology_summary=$(json_config_field "$recommendation" summary 2>/dev/null || true)
    if ! gpu_device_order_matches_selection "$selected_devices" "$recommended_devices"; then
      recommended_devices=$selected_devices
      topology_summary="Topology recommendation was invalid; preserving the selected order."
    fi
  elif [[ -n "$recommendation" ]]; then
    topology_summary="${recommendation//$'\n'/ }; preserving the selected order."
  fi

  if ! is_tty; then
    GPU_DEVICES=$recommended_devices
    return 0
  fi

  while true; do
    if is_tty; then
      clear >/dev/tty
      {
        banner
        echo "GPU rank recommendation"
        echo
        echo "Selected GPUs:    $selected_devices"
        echo "Parallel layout:  DP${DP_SIZE:-1} x TP${TP_SIZE} x PP${PP_SIZE}"
        echo "Recommended rank: $recommended_devices"
        echo
        printf '%s\n' "$topology_summary"
        echo
        echo "Press Enter to accept the recommendation, or type a comma-separated"
        echo "rank order using exactly the selected GPUs. Esc cancels."
        echo
      } >/dev/tty
    fi

    answer=$(read_line_with_esc "Rank order [$recommended_devices]: ") || return 1
    answer=${answer:-$recommended_devices}
    if gpu_device_order_matches_selection "$selected_devices" "$answer"; then
      GPU_DEVICES=${answer// /}
      return 0
    fi
    echo "Rank order must contain every selected GPU exactly once." >/dev/tty
    sleep 1
  done
}

configure_gpu_parallel_layout() {
  local selected_devices=$1
  if [[ "${QWEN4_PARALLEL:-}" == tp2pp2 ]]; then
    if [[ "$(gpu_device_count "$selected_devices")" != 4 ]]; then
      echo "ERROR: This Qwen4 TP2 x PP2 profile requires four GPUs." >&2
      return 1
    fi
    DP_SIZE=1
    TP_SIZE=2
    PP_SIZE=2
  elif [[ "${MUSE_PARALLEL:-}" == tp2pp2 ]]; then
    if [[ "$(gpu_device_count "$selected_devices")" != 4 ]]; then
      echo "ERROR: This Muse TP2 x PP2 profile requires four GPUs." >&2
      return 1
    fi
    DP_SIZE=1
    TP_SIZE=2
    PP_SIZE=2
  else
    select_dp_layout "$selected_devices" || return 1
    select_tp_pp_layout "$selected_devices" || return 1
  fi
  confirm_gpu_rank_order "$selected_devices" || return 1
}

list_nvidia_gpus() {
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null |
    awk -F, '
      {
        idx = $1
        name = substr($0, index($0, ",") + 1)
        gsub(/^[ \t]+|[ \t]+$/, "", idx)
        gsub(/^[ \t]+|[ \t]+$/, "", name)
        if (idx != "" && name != "") {
          print idx "\t" name
        }
      }
    '
}

warn_display_gpu_occupancy() {
  local devices=${GPU_DEVICES:-}
  local device pids pid comm args found=0

  command -v fuser >/dev/null 2>&1 || return 0
  devices=${devices// /}
  [[ -n "$devices" ]] || return 0

  IFS=',' read -r -a parts <<< "$devices"
  for device in "${parts[@]}"; do
    [[ "$device" =~ ^[0-9]+$ && -e "/dev/nvidia${device}" ]] || continue
    pids=$(fuser "/dev/nvidia${device}" 2>/dev/null || true)
    [[ -n "$pids" ]] || continue
    for pid in $pids; do
      [[ "$pid" =~ ^[0-9]+$ ]] || continue
      comm=$(ps -p "$pid" -o comm= 2>/dev/null || true)
      args=$(ps -p "$pid" -o args= 2>/dev/null || true)
      case "$comm $args" in
        *Xorg*|*Xwayland*|*gnome-shell*|*kwin*|*plasmashell*|*Hyprland*|*sway*|*gdm*|*sddm*|*lightdm*)
          if (( found == 0 )); then
            echo
            echo "Display GPU warning"
            echo "  A desktop/display process is using one of the selected compute GPUs."
            echo "  This reduces available VRAM and can lower the maximum stable context."
            echo "  Prefer an iGPU or a non-compute display GPU for large-context profiles."
            found=1
          fi
          printf '  GPU %s: pid=%s %s\n' "$device" "$pid" "${comm:-unknown}"
          ;;
      esac
    done
  done
}

profile_summary() {
  local profile_file=$1
  [[ -f "$profile_file" ]] || return 0

  local keys=(
    SERVED_NAME
    MODE
    MODEL_FAMILY
    MODEL_VARIANT
    TP_SIZE
    PP_SIZE
    QUANTIZATION
    KV_CACHE_DTYPE
    KV_CACHE_MIB
    MUSE_PARALLEL
    MUSE_PP_LAYER_PARTITION
    QWEN4_PARALLEL
    QWEN4_PP_LAYER_PARTITION
    NEMO_FLASHINFER_STAGING_MIB
    NEMO_INDEXER_PREFILL_MAX_TOKENS
    INKLING_PREFIX_TILE
    NEMO_PP_LAYER_PARTITION
    VLLM_KV_CACHE_LAYOUT
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
    DECODE_CONTEXT_PARALLEL_SIZE
    NCCL_P2P_LEVEL
    MAX_MODEL_LEN
    GPU_UTIL
    MAX_BATCHED_TOKENS
    MAX_NUM_SEQS
    NO_ASYNC_SCHEDULING
    MTP_K
    SPECULATIVE_METHOD
    SPECULATIVE_MODEL
  SPECULATIVE_TOKENS
  SPECULATIVE_DRAFT_SAMPLE_METHOD
  SPECULATIVE_DRAFT_TP_SIZE
  SPECULATIVE_MAX_MODEL_LEN
  SPECULATIVE_ATTENTION_BACKEND
  SPECULATIVE_KV_CACHE_DTYPE
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH
    SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION
    VLLM_ALLOW_LONG_MAX_MODEL_LEN
    CUSTOM_ALL_REDUCE_MODE
    MM_LIMIT_JSON
    MM_IMAGE_LIMIT
    MM_PROCESSOR_KWARGS
    HF_OVERRIDES_JSON
  )

  local key value
  for key in "${keys[@]}"; do
    value=$(read_profile_value "$profile_file" "$key")
    [[ -n "$value" ]] || value="-"
    printf '  %-22s %s\n' "$key" "$value"
  done
}

render_menu_select_option_at_cursor() {
  local option_idx=$1
  local selected_idx=$2

  printf '\r\033[2K'
  if (( option_idx == selected_idx )); then
    printf ' > %d. %s' "$((option_idx + 1))" "${options[$option_idx]}"
  else
    printf '   %d. %s' "$((option_idx + 1))" "${options[$option_idx]}"
  fi
}

menu_select_supports_in_place_update() {
  terminal_supports_in_place_update
}

read_escape_sequence() {
  local first second
  IFS= read -rsn1 -t 0.3 first </dev/tty || return 1
  [[ "$first" == '[' || "$first" == 'O' ]] || return 1
  IFS= read -rsn1 -t 0.3 second </dev/tty || return 1
  printf '%s%s\n' "$first" "$second"
}

update_menu_select_selection() {
  local previous=$1
  local current=$2
  local previous_line=${menu_option_lines[$previous]:-}
  local current_line=${menu_option_lines[$current]:-}
  local offset

  [[ "$previous_line" =~ ^[0-9]+$ ]] || return 1
  [[ "$current_line" =~ ^[0-9]+$ ]] || return 1
  [[ "${menu_prompt_line:-}" =~ ^[0-9]+$ ]] || return 1

  offset=$((menu_prompt_line - previous_line))
  printf '\033[%sA' "$offset" >/dev/tty
  render_menu_select_option_at_cursor "$previous" -1 >/dev/tty

  offset=$((current_line - previous_line))
  if (( offset > 0 )); then
    printf '\033[%sB' "$offset" >/dev/tty
  elif (( offset < 0 )); then
    printf '\033[%sA' "$((-offset))" >/dev/tty
  fi
  render_menu_select_option_at_cursor "$current" "$current" >/dev/tty

  offset=$((menu_prompt_line - current_line))
  printf '\033[%sB\r\033[2KSelect [1-%s]: ' "$offset" "$count" >/dev/tty
}

render_menu_select() {
  local current=$1

  clear >/dev/tty 2>/dev/null || true
  banner >/dev/tty
  printf '%s\n\n' "$title" >/dev/tty
  menu_rendered_lines=0
  for i in "${!options[@]}"; do
    menu_option_lines[$i]=$menu_rendered_lines
    if (( i == current )); then
      printf ' > %d. %s\n' "$((i + 1))" "${options[$i]}" >/dev/tty
    else
      printf '   %d. %s\n' "$((i + 1))" "${options[$i]}" >/dev/tty
    fi
    menu_rendered_lines=$((menu_rendered_lines + 1))
  done
  printf '\n' >/dev/tty
  menu_rendered_lines=$((menu_rendered_lines + 1))
  if (( count >= 10 )); then
    printf '%s\n' "Use Up/Down, Enter to select. Number keys select directly. Esc returns." >/dev/tty
    menu_rendered_lines=$((menu_rendered_lines + 1))
    if [[ -n "$number_buffer" ]]; then
      printf 'Input: %s\n' "$number_buffer" >/dev/tty
      menu_rendered_lines=$((menu_rendered_lines + 1))
    fi
  else
    printf '%s\n' "Press a number to select, Enter for the highlighted item." >/dev/tty
    menu_rendered_lines=$((menu_rendered_lines + 1))
  fi
  menu_prompt_line=$menu_rendered_lines
}

menu_select() {
  local title=$1
  local default=$2
  shift
  shift
  local options=("$@")
  local count=${#options[@]}
  local idx=0
  local key next_key answer answer_rest selected_index number_buffer=""
  local previous_idx redraw_menu=1 menu_rendered_lines menu_prompt_line
  local -A menu_option_lines=()

  (( count > 0 )) || return 1
  for i in "${!options[@]}"; do
    if [[ "${options[$i]}" == "$default" ]]; then
      idx=$i
      break
    fi
  done

  if ! is_tty; then
    printf '%s\n' "${options[$idx]}"
    return 0
  fi

  while true; do
    if (( redraw_menu )); then
      render_menu_select "$idx"
      printf 'Select [1-%s]: ' "$count" >/dev/tty
      redraw_menu=0
    fi

    if (( count >= 10 )); then
      IFS= read -rsn1 key </dev/tty || true
      if [[ "$key" == $'\x04' ]]; then
        printf '\n' >/dev/tty
        return 1
      fi

      if [[ -z "$key" ]]; then
        printf '\n' >/dev/tty
        if [[ -n "$number_buffer" ]]; then
          if [[ "$number_buffer" =~ ^[0-9]+$ ]] && (( number_buffer >= 1 && number_buffer <= count )); then
            printf '%s\n' "${options[$((number_buffer - 1))]}"
            return 0
          fi
          echo "Please enter a listed number." >&2
          number_buffer=""
          sleep 1
          redraw_menu=1
          continue
        fi
        printf '%s\n' "${options[$idx]}"
        return 0
      fi

      if [[ "$key" == $'\x1b' ]]; then
        key=$(read_escape_sequence) || key=""
        if [[ -z "$key" ]]; then
          printf '\n' >/dev/tty
          return 1
        fi
        previous_idx=$idx
        case "$key" in
          "[A"|"OA") idx=$(((idx + count - 1) % count)) ;;
          "[B"|"OB") idx=$(((idx + 1) % count)) ;;
        esac
        if (( idx != previous_idx )); then
          if menu_select_supports_in_place_update; then
            update_menu_select_selection "$previous_idx" "$idx" || {
              printf '\n' >/dev/tty
              redraw_menu=1
            }
          else
            printf '\n' >/dev/tty
            redraw_menu=1
          fi
        fi
        continue
      fi

      printf '\n' >/dev/tty
      if [[ "$key" =~ ^[0-9]$ ]]; then
        number_buffer+="$key"
        if [[ "$number_buffer" =~ ^[0-9]+$ ]] \
          && (( 10#$number_buffer >= 1 && 10#$number_buffer <= count )); then
          if menu_index_prefix_exists "$number_buffer" "$count"; then
            next_key=""
            read -rsn1 -t "$MENU_DIGIT_TIMEOUT" next_key </dev/tty || true
            if [[ "$next_key" =~ ^[0-9]$ ]]; then
              number_buffer+="$next_key"
            elif [[ -z "$next_key" ]]; then
              printf '%s\n' "${options[$((10#$number_buffer - 1))]}"
              return 0
            fi
          fi
          if [[ "$number_buffer" =~ ^[0-9]+$ ]] \
            && (( 10#$number_buffer >= 1 && 10#$number_buffer <= count )) \
            && ! menu_index_prefix_exists "$number_buffer" "$count"; then
            printf '%s\n' "${options[$((10#$number_buffer - 1))]}"
            return 0
          fi
        fi
        if ! menu_index_prefix_exists "$number_buffer" "$count"; then
          echo "Please enter a listed number." >&2
          number_buffer=""
          sleep 1
        fi
        redraw_menu=1
        continue
      fi

      if [[ "$key" == $'\x7f' || "$key" == $'\b' ]]; then
        number_buffer=${number_buffer%?}
        redraw_menu=1
        continue
      fi

      answer="$number_buffer$key"
      number_buffer=""
      read -r -t 0.5 answer_rest </dev/tty || answer_rest=""
      answer="${answer}${answer_rest}"
      for i in "${!options[@]}"; do
        if [[ "${answer,,}" == "${options[$i],,}" ]]; then
          printf '%s\n' "${options[$i]}"
          return 0
        fi
      done

      echo "Please enter a listed number." >&2
      sleep 1
      redraw_menu=1
      continue
    fi

    IFS= read -rsn1 key </dev/tty || true
    if [[ "$key" == $'\x04' ]]; then
      printf '\n' >/dev/tty
      return 1
    fi

    if [[ -z "$key" ]]; then
      printf '\n' >/dev/tty
      printf '%s\n' "${options[$idx]}"
      return 0
    fi

    if [[ "$key" == $'\x1b' ]]; then
      key=$(read_escape_sequence) || key=""
      if [[ -z "$key" ]]; then
        printf '\n' >/dev/tty
        return 1
      fi
      previous_idx=$idx
      case "$key" in
        "[A"|"OA") idx=$(((idx + count - 1) % count)) ;;
        "[B"|"OB") idx=$(((idx + 1) % count)) ;;
      esac
      if (( idx != previous_idx )); then
        if menu_select_supports_in_place_update; then
          update_menu_select_selection "$previous_idx" "$idx" || {
            printf '\n' >/dev/tty
            redraw_menu=1
          }
        else
          printf '\n' >/dev/tty
          redraw_menu=1
        fi
      fi
      continue
    fi

    printf '\n' >/dev/tty
    if [[ "$key" =~ ^[0-9]$ ]]; then
      selected_index="$key"
      if (( count >= 10 && key == 1 )); then
        read -rsn1 -t "$MENU_DIGIT_TIMEOUT" answer </dev/tty || true
        if [[ "$answer" =~ ^[0-9]$ ]]; then
          selected_index="${key}${answer}"
        fi
      fi
      if (( selected_index >= 1 && selected_index <= count )); then
        printf '%s\n' "${options[$((selected_index - 1))]}"
        return 0
      fi
      echo "Please press a listed number." >&2
      sleep 1
      redraw_menu=1
      continue
    fi

    answer="$key"
    read -r -t 0.5 answer_rest </dev/tty || answer_rest=""
    answer="${answer}${answer_rest}"
    for i in "${!options[@]}"; do
      if [[ "${answer,,}" == "${options[$i],,}" ]]; then
        printf '%s\n' "${options[$i]}"
        return 0
      fi
    done
    echo "Please press a listed number." >&2
    sleep 1
    redraw_menu=1
  done
}

menu_index_prefix_exists() {
  local prefix=$1
  local max=$2
  local i

  [[ "$prefix" =~ ^[0-9]+$ ]] || return 1
  for ((i = 1; i <= max; i++)); do
    [[ "$i" == "$prefix" ]] && continue
    [[ "$i" == "$prefix"* ]] && return 0
  done
  return 1
}

read_menu_key() {
  local max=$1
  local key next selected_index

  IFS= read -rsn1 key </dev/tty || return 1
  printf '\n' >/dev/tty
  [[ -n "$key" ]] || return 1
  [[ "$key" == $'\x04' ]] && return 1
  [[ "$key" == $'\x1b' ]] && return 1

  if [[ "$key" =~ ^[0-9]$ ]]; then
    selected_index="$key"
    if (( max >= 10 && key == 1 )); then
      read -rsn1 -t 0.25 next </dev/tty || true
      if [[ "$next" =~ ^[0-9]$ ]]; then
        selected_index="${key}${next}"
      fi
    fi
    if (( selected_index >= 0 && selected_index <= max )); then
      printf '%s\n' "$selected_index"
      return 0
    fi
  fi

  printf '%s\n' "$key"
}

read_line_with_esc() {
  local prompt=$1
  local key buffer=""

  printf '%s' "$prompt" >/dev/tty
  while true; do
    IFS= read -rsn1 key </dev/tty || return 130
    case "$key" in
      $'\x1b'|$'\x04')
        printf '\n' >/dev/tty
        return 130
        ;;
      "")
        printf '\n' >/dev/tty
        printf '%s\n' "$buffer"
        return 0
        ;;
      $'\x7f'|$'\b')
        if [[ -n "$buffer" ]]; then
          buffer=${buffer%?}
          printf '\b \b' >/dev/tty
        fi
        ;;
      *)
        buffer+="$key"
        printf '%s' "$key" >/dev/tty
        ;;
    esac
  done
}

prompt_default() {
  local label=$1
  local default=$2
  local answer

  if ! is_tty; then
    printf '%s\n' "$default"
    return 0
  fi

  answer=$(read_line_with_esc "$label [$default] (Esc to cancel): ") || return 130
  if [[ -z "$answer" ]]; then
    printf '%s\n' "$default"
  else
    printf '%s\n' "$answer"
  fi
}

prompt_required_dir() {
  local label=$1
  local default=$2
  local answer path

  while true; do
    if [[ -n "$default" ]]; then
      answer=$(read_line_with_esc "$label [$default] (Esc/q to cancel): ") || return 1
    else
      answer=$(read_line_with_esc "$label [required, Esc/q to cancel]: ") || return 1
    fi
    case "${answer,,}" in
      q|quit|exit)
        return 1
        ;;
    esac
    [[ -z "$answer" && -n "$default" ]] && answer="$default"
    [[ -z "$answer" ]] && return 1

    path="$answer"
    if [[ "$path" == "~" ]]; then
      path="$HOME"
    elif [[ "$path" == "~/"* ]]; then
      path="$HOME/${path#~/}"
    fi
    if [[ -d "$path" ]]; then
      printf '%s\n' "$path"
      return 0
    fi
    echo "Directory does not exist: $path" >&2
    default="$path"
  done
}

prompt_checkpoint_dir() {
  local default=$1
  local answer path

  if ! is_tty; then
    printf '%s\n' "$default"
    return 0
  fi

  while true; do
    if [[ -n "$default" ]]; then
      answer=$(read_line_with_esc "Checkpoint directory [$default] (Esc/q to quit): ") || return 1
    else
      answer=$(read_line_with_esc "Checkpoint directory [required, Esc/q to quit]: ") || return 1
    fi

    case "${answer,,}" in
      q|quit|exit)
        echo "Start cancelled." >&2
        return 1
        ;;
    esac

    if [[ -z "$answer" && -n "$default" ]]; then
      answer="$default"
    fi
    if [[ -z "$answer" ]]; then
      echo "No checkpoint directory selected. Start cancelled." >&2
      return 1
    fi

    path="$answer"
    if [[ "$path" == "~" ]]; then
      path="$HOME"
    elif [[ "$path" == "~/"* ]]; then
      path="$HOME/${path#~/}"
    fi

    if [[ -d "$path" ]]; then
      printf '%s\n' "$path"
      return 0
    fi

    echo "Checkpoint directory does not exist: $path" >&2
    default="$path"
  done
}

prompt_choice() {
  local title=$1
  local current=$2
  shift
  shift
  menu_select "$title" "$current" "$@"
}

prompt_segmented() {
  local title=$1
  local current=$2
  shift
  shift
  local options=("$@")
  local key answer answer_rest i option

  while true; do
    printf '%s:\n' "$title" >/dev/tty
    for i in "${!options[@]}"; do
      option=${options[$i]}
      if [[ "$current" == "$option" ]]; then
        printf '  %d. [x] %s\n' "$((i + 1))" "$option" >/dev/tty
      else
        printf '  %d. [ ] %s\n' "$((i + 1))" "$option" >/dev/tty
      fi
    done
    printf 'Choose 1-%s, value, or Enter to keep: ' "${#options[@]}" >/dev/tty
    IFS= read -rsn1 key </dev/tty || true
    printf '\n' >/dev/tty
    [[ "$key" == $'\x1b' || "$key" == $'\x04' ]] && return 1
    case "${key,,}" in
      "" )
        printf '%s\n' "$current"
        return 0
        ;;
    esac

    if [[ "$key" =~ ^[0-9]$ ]] && (( key >= 1 && key <= ${#options[@]} )); then
      printf '%s\n' "${options[$((key - 1))]}"
      return 0
    fi

    if ((${#options[@]} == 2)); then
      case "${key,,}" in
        left|l)
          printf '%s\n' "${options[0]}"
          return 0
          ;;
        right|r)
          printf '%s\n' "${options[1]}"
          return 0
          ;;
      esac
    fi

    answer="$key"
    read -r -t 0.5 answer_rest </dev/tty || answer_rest=""
    answer="${answer}${answer_rest}"
    for option in "${options[@]}"; do
      if [[ "${answer,,}" == "${option,,}" ]]; then
        printf '%s\n' "$option"
        return 0
      fi
    done

    echo "Please choose a listed number, value, or Enter." >&2
  done
}

confirm_start() {
  local answer

  if ! is_tty; then
    return 0
  fi

  while true; do
    answer=$(read_line_with_esc "Start server now? [y/N]: ") || return 1
    case "$answer" in
      y|Y)
        return 0
        ;;
      n|N|"")
        echo "Start cancelled."
        return 1
        ;;
      *)
        echo "Please type y to start or n to exit."
        ;;
    esac
  done
}

show_help() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  cat <<'EOF'
This is the vLLM 2080 Ti Definitive Docker service manager.

Main menu:
  1. Model weights: choose the target checkpoint and optional DFlash draft.
  2. Profile: choose a profile directory, apply .env route presets, select a
     chat-template preset, and edit the filled runtime parameters.
  3. GPU / DP / TP / PP selection: choose target GPUs, select the DP size
     (default 1), select a valid TP x PP layout for each DP replica, then
     accept or edit the topology-aware rank recommendation.
  4. Launch mode: safe, normal, fast, or aggressive.
  5. Port: default 8000.
  6. Service scope: local only or local + LAN.
  7. Help.
  8. Start service: launch vLLM, wait for /health, run a small smoke request,
     then print API URL, served model, PID file, and log file.
  9. Stop service.
  M. Live monitor: read-only full-screen throughput dashboard for running
     services (current prefill/decode, recent speed samples, KV/prefix).
  0. Exit.

Profiles are optional. They are presets only; the current menu values are the
actual launch configuration.

Notes:
  - Runtime policy axes (cross-model): SAFETY_DIAGNOSTICS=0|1 (default 0),
    GRAPH_POLICY=eager|default|auto|piecewise|full_decode_only|full_and_piecewise
    (default auto: route-recommended graphs matching the default fast route;
    explicit piecewise/full_decode_only/full_and_piecewise override the route
    default and fail fast when the route does not support them;
    COMPILATION_CONFIG_JSON still wins over GRAPH_POLICY and conflicts fail
    fast for explicit graph policies), LIVE_METRICS=0|1 (default 1: engine
    stats enabled and /metrics exposed; 0 adds --disable-log-stats). Legacy
    DISABLE_LOG_STATS=0|1 is still read (deprecated; conflict with
    LIVE_METRICS fails fast). Aliases: --graph-policy VALUE,
    --safety-diagnostics / --no-safety-diagnostics, --live-metrics /
    --no-live-metrics, and --set KEY=VALUE.
  - Safety diagnostics (SAFETY_DIAGNOSTICS=1): hard gate forcing eager/no graph,
    FP16 KV, no speculative decoding, no compilation config, no quantized KV,
    no prefix/disk cache, no steering, local-only scope, no tuned/custom
    kernels. Explicit conflicting settings fail fast; legacy --mode safe keeps
    the historical force-with-warning compatibility.
  - Qwen4-specific axes (only apply to Qwen4 models; other models fail fast
    when forced on):
      QWEN4_SM75_TUNING=auto|0|1 (default auto: Qwen4+SM75 tuned kernels
        (VLLM_QWEN4_SM75_TUNING=1 + QSA companion env) when the route/
        topology/quantization/KV conditions match; 1 requires a supported
        route and fails fast otherwise; 0 disables).
      QWEN4_HC_SP=auto|0|1 (default auto: --enable-hc-sp on the validated Qwen4
        PP1 route only; TP2xPP2 and other PP>1 routes stay off; 1 requires a
        validated PP1 route and fails fast on PP>1 because the runtime rejects
        --enable-hc-sp when PP!=1; 0 disables).
      QWEN4_QSA_INDEXER_DECODE_WMMA=0|1 (default 0: opt-in SM75 WMMA QSA
        decode indexer; on a tuning-eligible route 1 automatically enables
        QWEN4_SM75_TUNING=1, while ineligible routes keep the Triton fallback;
        forwards VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1 unless an explicit
        env/--set overrides it; QWEN4_SM75_TUNING=0 automatically disables it).
      QWEN4_SM75_DEFAULT_KV_SCALES=0|1 (default 1: inject the bundled
        calibrated FP8 KV scale file matching the selected Qwen4-family
        checkpoint; 0 disables the bundled default and serves uncalibrated
        FP8 KV unless VLLM_SM75_KV_SCALE_FILE is set explicitly).
  - Legacy MODE presets (deprecated, warned about; explicit fields win):
      safe -> SAFETY_DIAGNOSTICS=1; normal -> GRAPH_POLICY=default,
      QWEN4_SM75_TUNING=0, QWEN4_HC_SP=0; fast -> GRAPH_POLICY=auto,
      QWEN4_SM75_TUNING=auto, QWEN4_HC_SP=auto; aggressive -> GRAPH_POLICY=auto,
      QWEN4_SM75_TUNING=auto, QWEN4_HC_SP=1. VLLM_AGGRESSIVE_ALLOWLIST was
      removed (error if present).
  - Host memory warning: startup warns but never blocks when MemAvailable is
    below 16 GiB. VLLM_MIN_MEM_AVAILABLE_GIB overrides the warning threshold
    (deprecated as a gate; set 0 to silence the warning).
  - Local + LAN enables browser CORS and Private Network Access by default.
    In Advanced options, set API allowed origins to [] to disable cross-origin
    access or a JSON list to restrict allowed sites. Empty uses the scope default.
  - Chat-template presets live under profiles/templates and are global launcher
    settings, not route-profile fields.
  - Model architecture is detected from config.json. Qwen profiles use qwen35,
    qwen35moe, qwen4, or qwen4_moe so presets can be filtered by runtime architecture.
  - Tool-calling defaults are global launcher settings. Enable automatic tool
    choice only when a matching --tool-call-parser is selected. The launcher
    enables strict tool-output constraints for automatic tool choice.
  - --thinking-history native|off|last|adaptive controls prior assistant
    reasoning. Defaults to off for Qwen4 MoE and Muse, native for other
    standard-image routes. Adaptive is experimental. Excludes NemoChonk.
  - thinking_token_budget is a per-request chat parameter in this vLLM runtime.
  - Repetition penalty is off by default. Enable it with --repetition-penalty
    (default 1.05), --repetition-penalty 1.1 (any finite value in (1.0, 2.0]),
    or REPETITION_PENALTY=1.1. Use --no-repetition-penalty or 1.0 to disable. It is
    forwarded as the server default via --override-generation-config, so a
    per-request repetition_penalty still wins.
  - text+image requires a checkpoint that actually supports vision inputs.
  - text+image defaults to 64 images per prompt (4 for Qwen4 NVFP4 KV). Set
    MM_IMAGE_LIMIT to change the bound. MM_LIMIT_JSON is the advanced override.
  - Qwen Flash Next defaults to SSD direct reads. Qwen4 35B-A3B defaults to
    auto placement, using RAM when at least 32 GiB stays available. Set
    --ple-placement to auto, ram, or ssd.
  - For Looped Qwen4, use --qwen4-loop 1 and --qwen4-loop-adapter FILE.
  - Experimental Flash Next GGUF supports --gguf-qsa-cpu-gib,
    --gguf-qsa-gpu-mib, --gguf-expert-cpu-gib, and --gguf-expert-cache-slots.
  - Non-interactive mode accepts launcher keys as --lower-kebab-case VALUE.
  - Use --set KEY=VALUE for advanced envs such as VLLM_* or compiler paths.
  - Use --unset KEY to clear inherited profile/env values and fall back to
    launcher defaults; use --set KEY= to force an empty value when allowed.
  - Prefix caching is enabled by default. --prefix-cache-retention-interval N
    sets sparse sliding-window/Mamba checkpoint spacing (multiple of the block
    size; 0 keeps semantic checkpoints). --prefix-cache-next-turn-retention 1
    opts into retaining the SWA tail window for the next turn
    (VLLM_SWA_NEXT_TURN_RETENTION=1; off by default). Both are global launcher
    settings, not route-profile fields.
  - DFlash repo IDs auto-probe Hugging Face official vs mirror at launch.
    Use HF_ENDPOINT or HF_DOWNLOAD_ROUTE_MODE=official|mirror to pin a route.
  - Non-interactive precedence is CLI > ENV > PROFILE > default.
  - KV cache oversubscription is off by default. Enabling
    --allow-kv-oversubscription (ALLOW_KV_OVERSUBSCRIPTION=1) skips the
    MAX_NUM_SEQS * MAX_MODEL_LEN startup admission check and passes
    --no-scheduler-reserve-full-isl, allowing long-context streams to queue
    and share the KV pool; requests beyond the pool can be preempted.
  - Instance presets are user-owned snapshots of the full Launcher
    configuration (model/draft paths, endpoint, GPUs, route profile and global
    chat/tool/reasoning settings); they live outside the repository in
    ${XDG_CONFIG_HOME:-~/.config}/vllm-2080ti/instance-presets (override with
    LAUNCHER_INSTANCE_PRESET_DIR). --instance-preset NAME_OR_PATH loads a
    preset and then launches; CLI options still override preset values.
    --save-instance-preset NAME saves the resolved config and exits.
    --list-instance-presets, --delete-instance-preset NAME,
    --export-instance-preset NAME FILE, and --import-instance-preset FILE
    manage and move preset files; combine import with
    --instance-preset-name NAME to store it under a new name.
  - Use --long-prefill-token-threshold to cap per-request prefill under load
    (default 128, 0 disables the cap). --prefill-schedule-interval controls
    how often prefill runs alongside decode (default 4, 1 allows every step).
  - Activation steering is off by default. Enable it from Advanced options or
    with --activation-steering 1 --activation-steering-vectors PATH (setting
    only --activation-steering-vectors also enables it; --activation-steering 0
    disables it). --activation-steering-capture PREFIX records residuals for
    fitting. Vector files must be visible inside the container (for example
    under the model directory or HF_HOME).
  - --print-config prints the final launch summary and exits without starting.
  - --preflight runs read-only host and configuration checks after resolving
    the launch configuration and exits with status 1 on any failed check.
    --preflight-json prints the same report as a single JSON object.
  - --monitor opens the read-only CLI monitor; --monitor-once prints one
    snapshot. LIVE_METRICS=1 (default) exposes /metrics; LIVE_METRICS=0 disables
    engine stats (equivalent to DISABLE_LOG_STATS=1).
  - --console (or --tui) opens the full-screen mouse-aware bilingual Launcher
    console: model/profile browsers, topology picker, live monitor and
    concurrent chat windows. Arguments after --console are passed to the
    console (for example: --console --page chat --lang zh). Interactive runs
    open the console by default; use --classic or LAUNCHER_CLASSIC=1 for the
    numbered classic menu.
EOF
  echo
  pause_enter
}

launcher_python_bin() {
  local override=$1 python_bin=""
  case "$override" in
    LAUNCHER_MONITOR_PYTHON) python_bin=${LAUNCHER_MONITOR_PYTHON:-} ;;
    LAUNCHER_CONSOLE_PYTHON) python_bin=${LAUNCHER_CONSOLE_PYTHON:-} ;;
  esac
  if [[ -z "$python_bin" ]]; then
    if [[ -x "$RUNTIME_ROOT/.venv/bin/python" ]]; then
      python_bin="$RUNTIME_ROOT/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
      python_bin=python3
    else
      echo "ERROR: python3 is required for the Launcher console." >&2
      return 1
    fi
  fi
  printf '%s\n' "$python_bin"
}

run_cli_monitor() {
  local python_bin
  python_bin=$(launcher_python_bin LAUNCHER_MONITOR_PYTHON) || return 1
  local -a monitor_args=(--log-dir "$LOG_DIR" --state-file "$STATE_FILE")
  if [[ "${MONITOR_ONCE:-0}" == "1" ]]; then
    monitor_args+=(--once)
  fi
  "$python_bin" "$MANAGER_ROOT/tools/launcher_monitor.py" "${monitor_args[@]}" "$@"
}

run_launcher_console() {
  local python_bin
  python_bin=$(launcher_python_bin LAUNCHER_CONSOLE_PYTHON) || return 1
  local -a console_args=(
    --root "$MANAGER_ROOT"
    --log-dir "$LOG_DIR"
    --state-file "$STATE_FILE"
    --profile-dir "$PROFILE_DIR"
    --template-dir "$TEMPLATE_DIR"
  )
  "$python_bin" "$MANAGER_ROOT/tools/launcher_console.py" "${console_args[@]}" "$@"
}

show_profiles() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "Profile presets:"
  echo
  local profile profile_file family variant mode kv context spec seqs
  if [[ ! -d "$PROFILE_DIR" ]]; then
    echo "No profile directory found: $PROFILE_DIR"
    echo
    pause_enter
    return 0
  fi
  while IFS= read -r profile; do
    [[ -n "$profile" ]] || continue
    profile_file="$PROFILE_DIR/$profile"
    family=$(read_profile_value "$profile_file" MODEL_FAMILY)
    variant=$(read_profile_value "$profile_file" MODEL_VARIANT)
    mode=$(read_profile_value "$profile_file" MODE)
    kv=$(read_profile_value "$profile_file" KV_CACHE_DTYPE)
    context=$(read_profile_value "$profile_file" MAX_MODEL_LEN)
    spec=$(profile_speculative_label "$profile_file")
    seqs=$(read_profile_value "$profile_file" MAX_NUM_SEQS)
    printf '  %-62s mode=%-8s family=%-7s weight=%-6s kv=%-24s ctx=%-8s spec=%-14s seqs=%s\n' \
      "$profile" "${mode:-launcher}" "${family:-auto}" "${variant:-auto}" "${kv:-fp16}" "${context:-auto}" "${spec:-off}" "${seqs:-1}"
  done < <(list_profiles)
  echo
  pause_enter
}

current_scope_label() {
  if [[ "${SERVICE_SCOPE:-local}" == "lan" ]]; then
    echo "local + LAN"
  else
    echo "local only"
  fi
}

effective_api_allowed_origins() {
  if [[ -n "${API_ALLOWED_ORIGINS:-}" ]]; then
    printf '%s\n' "$API_ALLOWED_ORIGINS"
  elif [[ "${SERVICE_SCOPE:-local}" == lan ]]; then
    printf '%s\n' '["*"]'
  else
    printf '%s\n' '[]'
  fi
}

validate_api_allowed_origins() {
  python3 - "$(effective_api_allowed_origins)" <<'PYTHON'
import json
import sys

try:
    origins = json.loads(sys.argv[1])
except json.JSONDecodeError:
    origins = None
if not isinstance(origins, list) or not all(isinstance(origin, str) for origin in origins):
    raise SystemExit("ERROR: API_ALLOWED_ORIGINS must be a JSON array of strings.")
PYTHON
}

current_profile_label() {
  if [[ -n "${PROFILE:-}" ]]; then
    echo "$PROFILE"
  else
    echo "none"
  fi
}

detect_default_gpu_devices() {
  local detected
  detected=$(
    list_nvidia_gpus 2>/dev/null |
      awk -F'\t' '
        BEGIN { sep = "" }
        tolower($2) ~ /2080[[:space:]]*ti/ {
          out = out sep $1
          sep = ","
          count++
          if (count == 2) {
            print out
            exit
          }
        }
      '
  ) || true
  if [[ -n "$detected" ]]; then
    printf '%s\n' "$detected"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    printf '%s\n' "$CUDA_VISIBLE_DEVICES"
  else
    printf '0,1\n'
  fi
}

gpu_selected() {
  local idx=$1
  local devices=",${2// /},"
  [[ "$devices" == *",$idx,"* ]]
}

render_gpu_selection_option_at_cursor() {
  local option_idx=$1
  local selected_idx=$2
  local current_line=${rows[$option_idx]}
  local gpu_idx=${current_line%%$'\t'*}
  local gpu_name=${current_line#*$'\t'}
  local mark

  if gpu_selected "$gpu_idx" "$selected_devices"; then
    mark="[x]"
  else
    mark="[ ]"
  fi
  printf '\r\033[2K'
  if (( option_idx == selected_idx )); then
    printf ' > %s GPU %s  %s' "$mark" "$gpu_idx" "$gpu_name"
  else
    printf '   %s GPU %s  %s' "$mark" "$gpu_idx" "$gpu_name"
  fi
}

gpu_selection_supports_in_place_update() {
  terminal_supports_in_place_update
}

update_gpu_selection_cursor() {
  local previous=$1
  local current=$2
  local previous_line=${gpu_option_lines[$previous]:-}
  local current_line=${gpu_option_lines[$current]:-}
  local offset

  [[ "$previous_line" =~ ^[0-9]+$ ]] || return 1
  [[ "$current_line" =~ ^[0-9]+$ ]] || return 1
  [[ "${gpu_prompt_line:-}" =~ ^[0-9]+$ ]] || return 1

  offset=$((gpu_prompt_line - previous_line))
  printf '\033[%sA' "$offset" >/dev/tty
  render_gpu_selection_option_at_cursor "$previous" -1 >/dev/tty

  offset=$((current_line - previous_line))
  if (( offset > 0 )); then
    printf '\033[%sB' "$offset" >/dev/tty
  elif (( offset < 0 )); then
    printf '\033[%sA' "$((-offset))" >/dev/tty
  fi
  render_gpu_selection_option_at_cursor "$current" "$current" >/dev/tty

  offset=$((gpu_prompt_line - current_line))
  printf '\033[%sB\r\033[2K' "$offset" >/dev/tty
}

select_gpu_devices_menu() {
  local rows=() selected_devices idx=0 key count current_line gpu_idx gpu_name new_devices mark
  local previous_idx redraw_menu=1 gpu_prompt_line
  local -A gpu_option_lines=()
  mapfile -t rows < <(list_nvidia_gpus || true)
  selected_devices=${GPU_DEVICES:-$(detect_default_gpu_devices)}

  if ((${#rows[@]} == 0)) || ! is_tty; then
    selected_devices=$(prompt_default "GPU devices / CUDA_VISIBLE_DEVICES" "$selected_devices") || return 0
    configure_gpu_parallel_layout "$selected_devices" || return 0
    save_manager_state
    return 0
  fi

  count=${#rows[@]}
  while true; do
    if (( redraw_menu )); then
      clear >/dev/tty
      {
        banner
        echo "GPU selection"
        echo
        echo "Space toggles a target GPU. C clears all. Enter continues to DP / TP / PP selection."
        echo
        gpu_option_lines=()
      for i in "${!rows[@]}"; do
        current_line=${rows[$i]}
        gpu_idx=${current_line%%$'\t'*}
        gpu_name=${current_line#*$'\t'}
        if gpu_selected "$gpu_idx" "$selected_devices"; then
          mark="[x]"
        else
          mark="[ ]"
        fi
        if (( i == idx )); then
          printf ' > %s GPU %s  %s\n' "$mark" "$gpu_idx" "$gpu_name"
        else
          printf '   %s GPU %s  %s\n' "$mark" "$gpu_idx" "$gpu_name"
        fi
          gpu_option_lines[$i]=$i
      done
      echo
      printf 'Selected: %s    GPU count: %s\n' "${selected_devices:-none}" "$(gpu_device_count "$selected_devices")"
      } >/dev/tty
      gpu_prompt_line=$((count + 2))
      redraw_menu=0
    fi

    IFS= read -rsn1 key </dev/tty || true
    if [[ "$key" == $'\x1b' ]]; then
      read -rsn2 -t 0.1 key </dev/tty || true
      [[ -z "$key" ]] && return 0
      previous_idx=$idx
      case "$key" in
        "[A") (( idx > 0 )) && idx=$((idx - 1)) ;;
        "[B") (( idx < count - 1 )) && idx=$((idx + 1)) ;;
      esac
      if (( idx != previous_idx )); then
        if gpu_selection_supports_in_place_update; then
          update_gpu_selection_cursor "$previous_idx" "$idx" || {
            printf '\n' >/dev/tty
            redraw_menu=1
          }
        else
          printf '\n' >/dev/tty
          redraw_menu=1
        fi
      fi
    elif [[ "$key" == " " ]]; then
      current_line=${rows[$idx]}
      gpu_idx=${current_line%%$'\t'*}
      if gpu_selected "$gpu_idx" "$selected_devices"; then
        new_devices=""
        IFS=',' read -r -a parts <<< "${selected_devices// /}"
        for part in "${parts[@]}"; do
          [[ -z "$part" || "$part" == "$gpu_idx" ]] && continue
          if [[ -n "$new_devices" ]]; then
            new_devices+=",$part"
          else
            new_devices="$part"
          fi
        done
        selected_devices="$new_devices"
      else
        if [[ -n "$selected_devices" ]]; then
          selected_devices+=",$gpu_idx"
        else
          selected_devices="$gpu_idx"
        fi
      fi
      redraw_menu=1
    elif [[ "$key" == "c" || "$key" == "C" ]]; then
      selected_devices=""
      redraw_menu=1
    elif [[ "$key" == "" ]]; then
      if [[ -z "$selected_devices" ]]; then
        echo "Select at least one GPU." >/dev/tty
        sleep 1
        continue
      fi
      configure_gpu_parallel_layout "$selected_devices" || return 0
      save_manager_state
      return 0
    elif [[ "$key" == "q" || "$key" == "Q" ]]; then
      return 0
    fi
  done
}

select_weight_dir() {
  local selected draft_model selected_family
  selected=$(select_model_path target "Target model checkpoint directory" "${MODEL_DIR:-}" 1) || return 0
  selected_family=$(guess_model_family "$selected")
  if [[ ( "${MUSE_PARALLEL:-}" == tp2pp2 && "$selected_family" != muse_glimmer ) ||
        ( "${QWEN4_PARALLEL:-}" == tp2pp2 && "$selected_family" != qwen4_moe ) ]]; then
    unset PROFILE PROFILE_FILE SPECULATIVE_MODEL
    reset_route_profile_fields
  fi
  MODEL_FAMILY=$selected_family
  if [[ "$MODEL_FAMILY" != qwen4_moe ]]; then
    unset QWEN4_MOE_TOP_K QWEN4_MOE_NORM_CALIBRATION
  fi
  SERVED_NAME=$(basename "$selected")
  if [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
    [[ "$selected" == "${MODEL_DIR:-}" ]] || GGUF_FILE=""
    MODEL_DIR="$selected"
    QUANTIZATION=""
    SPECULATIVE_MODEL=""
    save_manager_state
    return 0
  fi
  MODEL_DIR="$selected"
  refresh_quantization_after_model_select
  draft_model=$(select_model_path draft "Draft model path or repo (DFlash only)" "${SPECULATIVE_MODEL:-}" 0) || return 0
  SPECULATIVE_MODEL="$draft_model"
  save_manager_state
}

apply_profile_preset_menu() {
  local profiles=() experimental=() choices=("Return")
  local profile selected profile_file current="${PROFILE:-Return}"
  if [[ -n "${MODEL_FAMILY:-}" ]]; then
    mapfile -t profiles < <(list_profiles_for_model "$MODEL_FAMILY" "${QUANTIZATION:-}")
  else
    mapfile -t profiles < <(list_profiles)
  fi
  if ((${#profiles[@]} == 0)); then
    echo "No .env profiles found under $PROFILE_DIR."
    echo
    pause_enter
    return 0
  fi
  for profile in "${profiles[@]}"; do
    if [[ "$(read_profile_value "$PROFILE_DIR/$profile" EXPERIMENTAL)" == 1 ]]; then
      experimental+=("$profile")
    else
      choices+=("$profile")
    fi
  done
  if ((${#experimental[@]} > 0)); then
    choices+=("Experimental profiles")
  fi
  if profile_file=$(PROFILE_FILE= resolve_profile_file); then
    current=${profile_file#"$PROFILE_DIR"/}
  fi
  local default="$current"
  if [[ "$current" != "Return" && "$current" != "Experimental profiles" &&
        -f "$PROFILE_DIR/$current" &&
        "$(read_profile_value "$PROFILE_DIR/$current" EXPERIMENTAL)" == 1 ]]; then
    default="Experimental profiles"
  fi
  selected=$(menu_select "Profile preset" "$default" "${choices[@]}") || return 0
  if [[ "$selected" == "Experimental profiles" ]]; then
    selected=$(menu_select "Experimental profiles" "$current" "Return" "${experimental[@]}") || return 0
  fi
  case "$selected" in
    "Return")
      return 0
      ;;
  esac
  PROFILE="$selected"
  profile_file="$PROFILE_DIR/$PROFILE"
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "Applying profile preset: $PROFILE"
  echo
  profile_summary "$profile_file"
  echo
  echo "Profile applied. Use \"Edit current runtime parameters\" if you want to override fields."
  echo
  apply_profile_overrides "$profile_file"
  if [[ -n "${MODE:-}" ]]; then
    runtime_policy_apply_legacy_mode "${MODE}" "profile $profile_file" || true
    unset MODE || true
  fi
  save_manager_state
  pause_enter
}

save_current_profile_menu() {
  local family_dir profile_name safe_name target_dir target_file answer

  if ! is_tty; then
    return 0
  fi

  family_dir=$(profile_family_dir)
  target_dir="$PROFILE_DIR/$family_dir/user"

  while true; do
    profile_name=$(read_line_with_esc "New profile name [${SERVED_NAME:-user-profile}] (Esc to cancel): ") || return 0
    [[ -z "$profile_name" ]] && profile_name=${SERVED_NAME:-user-profile}
    safe_name=$(sanitize_profile_name "$profile_name")
    target_file="$target_dir/${safe_name}.env"
    if [[ -e "$target_file" ]]; then
      answer=$(read_line_with_esc "Profile exists. Overwrite $target_file? [y/N]: ") || return 0
      case "$answer" in
        y|Y) break ;;
        *) continue ;;
      esac
    else
      break
    fi
  done

  mkdir -p "$target_dir"
  : > "$target_file.tmp"
  write_profile_entry "$target_file.tmp" SAFETY_DIAGNOSTICS "${SAFETY_DIAGNOSTICS:-0}"
  write_profile_entry "$target_file.tmp" GRAPH_POLICY "${GRAPH_POLICY:-auto}"
  write_profile_entry "$target_file.tmp" QWEN4_HC_SP "${QWEN4_HC_SP:-auto}"
  write_profile_entry "$target_file.tmp" LIVE_METRICS "${LIVE_METRICS:-1}"
  write_profile_entry "$target_file.tmp" QWEN4_SM75_TUNING "${QWEN4_SM75_TUNING:-auto}"
  write_profile_entry "$target_file.tmp" QWEN4_QSA_INDEXER_DECODE_WMMA "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}"
  write_profile_entry "$target_file.tmp" QWEN4_SM75_DEFAULT_KV_SCALES "${QWEN4_SM75_DEFAULT_KV_SCALES:-1}"
  if config_key_has_override MODEL_FAMILY && [[ -n "${MODEL_FAMILY:-}" ]]; then
    write_profile_entry "$target_file.tmp" MODEL_FAMILY "$MODEL_FAMILY"
  fi
  if config_key_has_override MODEL_VARIANT && [[ -n "${MODEL_VARIANT:-}" ]]; then
    write_profile_entry "$target_file.tmp" MODEL_VARIANT "$MODEL_VARIANT"
  fi
  if { config_key_has_override QUANTIZATION || [[ "${QUANTIZATION_USER_SELECTED:-0}" == 1 ]]; } &&
     [[ -n "${QUANTIZATION:-}" ]]; then
    write_profile_entry "$target_file.tmp" QUANTIZATION "$QUANTIZATION"
  fi
  write_profile_entry "$target_file.tmp" KV_CACHE_MIB "${KV_CACHE_MIB:-}"
  write_profile_entry "$target_file.tmp" MUSE_PARALLEL "${MUSE_PARALLEL:-}"
  write_profile_entry "$target_file.tmp" MUSE_PP_LAYER_PARTITION "${MUSE_PP_LAYER_PARTITION:-}"
  write_profile_entry "$target_file.tmp" QWEN4_PARALLEL "${QWEN4_PARALLEL:-}"
  write_profile_entry "$target_file.tmp" QWEN4_PP_LAYER_PARTITION "${QWEN4_PP_LAYER_PARTITION:-}"
  write_profile_entry "$target_file.tmp" NEMO_PARALLEL "${NEMO_PARALLEL:-}"
  write_profile_entry "$target_file.tmp" NEMO_PP_LAYER_PARTITION "${NEMO_PP_LAYER_PARTITION:-}"
  write_profile_entry "$target_file.tmp" NEMO_FLASHINFER_STAGING_MIB "${NEMO_FLASHINFER_STAGING_MIB:-}"
  write_profile_entry "$target_file.tmp" NEMO_INDEXER_PREFILL_MAX_TOKENS "${NEMO_INDEXER_PREFILL_MAX_TOKENS:-}"
  if [[ "${MODEL_FAMILY:-}" == inkling2 ]]; then
    write_profile_entry "$target_file.tmp" INKLING_PREFIX_TILE "${INKLING_PREFIX_TILE:-}"
  fi
  write_profile_entry "$target_file.tmp" KV_CACHE_DTYPE "${KV_CACHE_DTYPE:-}"
  write_profile_entry "$target_file.tmp" VLLM_KV_CACHE_LAYOUT "${VLLM_KV_CACHE_LAYOUT:-}"
  if [[ -n "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-}" ]]; then
    write_profile_entry "$target_file.tmp" VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"
  fi
  write_profile_entry "$target_file.tmp" DECODE_CONTEXT_PARALLEL_SIZE "${DECODE_CONTEXT_PARALLEL_SIZE:-}"
  write_profile_entry "$target_file.tmp" NCCL_P2P_LEVEL "${NCCL_P2P_LEVEL:-}"
  write_profile_entry "$target_file.tmp" MAX_MODEL_LEN "${MAX_MODEL_LEN:-}"
  write_profile_entry "$target_file.tmp" GPU_UTIL "${GPU_UTIL:-}"
  write_profile_entry "$target_file.tmp" MAX_BATCHED_TOKENS "${MAX_BATCHED_TOKENS:-}"
  write_profile_entry "$target_file.tmp" MAX_NUM_SEQS "${MAX_NUM_SEQS:-}"
  write_profile_entry "$target_file.tmp" LONG_PREFILL_TOKEN_THRESHOLD "${LONG_PREFILL_TOKEN_THRESHOLD:-}"
  write_profile_entry "$target_file.tmp" NO_ASYNC_SCHEDULING "${NO_ASYNC_SCHEDULING:-}"
  write_profile_entry "$target_file.tmp" SPECULATIVE_METHOD "${SPECULATIVE_METHOD:-none}"
  if [[ "${QWEN4_LOOP:-0}" == 1 ]]; then
    write_profile_entry "$target_file.tmp" QWEN4_LOOP 1
  fi
  write_profile_entry "$target_file.tmp" QWEN4_MOE_TOP_K "${QWEN4_MOE_TOP_K:-}"
  write_profile_entry "$target_file.tmp" QWEN4_MOE_NORM_CALIBRATION "${QWEN4_MOE_NORM_CALIBRATION:-}"
  write_profile_entry "$target_file.tmp" SPECULATIVE_TOKENS "$(effective_speculative_tokens)"
  write_profile_entry "$target_file.tmp" SPECULATIVE_DRAFT_SAMPLE_METHOD "${SPECULATIVE_DRAFT_SAMPLE_METHOD:-}"
  write_profile_entry "$target_file.tmp" MESSAGE_TYPE "${MESSAGE_TYPE:-text-only}"
  write_profile_entry "$target_file.tmp" MM_PROCESSOR_KWARGS "${MM_PROCESSOR_KWARGS:-}"
  if [[ "$MESSAGE_TYPE" == text+image && "${SKIP_MM_PROFILING:-0}" == 1 ]]; then
    write_profile_entry "$target_file.tmp" SKIP_MM_PROFILING 1
  fi
  mv "$target_file.tmp" "$target_file"

  PROFILE="$family_dir/user/${safe_name}.env"
  save_manager_state
  echo "Saved profile: $target_file"
  echo "Runtime policy: safety=${SAFETY_DIAGNOSTICS:-0} graph=${GRAPH_POLICY:-auto} tuning=${QWEN4_SM75_TUNING:-auto} hc-sp=${QWEN4_HC_SP:-auto} live-metrics=${LIVE_METRICS:-1}"
  echo
  pause_enter
}

change_profile_dir_menu() {
  local selected_dir
  selected_dir=$(prompt_required_dir "Profile directory" "${PROFILE_DIR:-$MANAGER_ROOT/profiles}") || return 0
  PROFILE_DIR="$selected_dir"
  TEMPLATE_DIR="$PROFILE_DIR/templates"
  save_manager_state
}

change_template_dir_menu() {
  local selected_dir
  selected_dir=$(prompt_required_dir "Template directory" "${TEMPLATE_DIR:-$PROFILE_DIR/templates}") || return 0
  TEMPLATE_DIR="$selected_dir"
  save_manager_state
}

select_template_preset_menu() {
  local templates=() choices=() selected resolved
  mapfile -t templates < <(list_template_presets)
  choices=("model default")
  if ((${#templates[@]} > 0)); then
    choices+=("${templates[@]}")
  fi
  choices+=("manual path" "change template directory" "Return")

  selected=$(menu_select "Chat template preset" "$(current_template_label)" "${choices[@]}") || return 0
  case "$selected" in
    "model default")
      CHAT_TEMPLATE_PRESET=""
      CHAT_TEMPLATE_FILE=""
      save_manager_state
      ;;
    "manual path")
      CHAT_TEMPLATE_FILE=$(prompt_optional "Chat template file" "${CHAT_TEMPLATE_FILE:-}") || return 0
      CHAT_TEMPLATE_PRESET=""
      save_manager_state
      ;;
    "change template directory")
      change_template_dir_menu
      ;;
    "Return")
      return 0
      ;;
    *)
      if resolved=$(resolve_template_file "$selected"); then
        CHAT_TEMPLATE_PRESET="$selected"
        CHAT_TEMPLATE_FILE="$resolved"
        save_manager_state
      else
        echo "Template preset not found: $selected"
        echo
        pause_enter
      fi
      ;;
  esac
}

edit_reasoning_defaults_menu() {
  local selected choices=()
  choices=(
    "template default"
    "thinking on"
    "thinking off"
    "custom kwargs"
    "reasoning parser"
  )
  local history_policy
  history_policy=$(effective_thinking_history)
  if [[ -n "$history_policy" ]]; then
    choices+=("Thinking history")
  fi
  choices+=("Return")
  selected=$(menu_select "Reasoning defaults" "$(current_reasoning_label)" "${choices[@]}") || return 0
  case "$selected" in
    "template default")
      REASONING_MODE=""
      DEFAULT_CHAT_TEMPLATE_KWARGS=""
      save_manager_state
      ;;
    "thinking on")
      REASONING_MODE=on
      DEFAULT_CHAT_TEMPLATE_KWARGS='{"enable_thinking":true}'
      save_manager_state
      ;;
    "thinking off")
      REASONING_MODE=off
      DEFAULT_CHAT_TEMPLATE_KWARGS='{"enable_thinking":false}'
      save_manager_state
      ;;
    "custom kwargs")
      DEFAULT_CHAT_TEMPLATE_KWARGS=$(prompt_optional "Default chat template kwargs JSON" "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}") || return 0
      REASONING_MODE=custom
      save_manager_state
      ;;
    "Thinking history")
      local -A labels=([native]=Native [off]=Disabled [last]="Keep Last" [adaptive]="Adaptive (experimental)")
      local policy
      selected=$(menu_select "Thinking history" "${labels[$history_policy]:-Native}" \
        "${labels[native]}" "${labels[off]}" "${labels[last]}" "${labels[adaptive]}" "Return") || return 0
      for policy in "${!labels[@]}"; do
        if [[ "$selected" == "${labels[$policy]}" ]]; then
          THINKING_HISTORY=$policy
          save_manager_state
          break
        fi
      done
      ;;
    "reasoning parser")
      echo "Use off to disable the automatic parser default for diagnostics."
      REASONING_PARSER=$(prompt_optional "Reasoning parser" "${REASONING_PARSER:-}") || return 0
      save_manager_state
      ;;
    "Return")
      return 0
      ;;
  esac
}

edit_repetition_penalty_menu() {
  local old=${REPETITION_PENALTY:-} value
  echo "Use off/0/1.0 to disable, on/1 for the default ${DEFAULT_REPETITION_PENALTY}, or a number in (1.0, 2.0]."
  value=$(prompt_optional "Repetition penalty" "$old") || return 0
  REPETITION_PENALTY=$value
  if ! validate_repetition_penalty; then
    REPETITION_PENALTY=$old
    pause_enter
    return 0
  fi
  save_manager_state
}

edit_tool_calling_menu() {
  local selected choices=()
  choices=(
    "off"
    "auto tool choice"
    "tool call parser"
    "tool parser plugin"
    "Return"
  )
  selected=$(menu_select "Tool calling defaults" "$(current_tool_calling_label)" "${choices[@]}") || return 0
  case "$selected" in
    "off")
      ENABLE_AUTO_TOOL_CHOICE=0
      save_manager_state
      ;;
    "auto tool choice")
      ENABLE_AUTO_TOOL_CHOICE=1
      clear_stale_family_tool_parser
      if [[ -z "${TOOL_CALL_PARSER:-}" ]]; then
        TOOL_CALL_PARSER=$(prompt_default "Tool call parser" "$(family_tool_call_parser)") || return 0
      fi
      VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-1}
      save_manager_state
      ;;
    "tool call parser")
      TOOL_CALL_PARSER=$(prompt_optional "Tool call parser" "${TOOL_CALL_PARSER:-}") || return 0
      save_manager_state
      ;;
    "tool parser plugin")
      TOOL_PARSER_PLUGIN=$(prompt_optional "Tool parser plugin module path" "${TOOL_PARSER_PLUGIN:-}") || return 0
      save_manager_state
      ;;
    "Return")
      return 0
      ;;
  esac
}

select_profile_preset() {
  local selected choices=()

  while true; do
    if is_tty; then
      clear >/dev/tty 2>/dev/null || true
    fi
    banner
    echo "Profile manager"
    echo
    echo "Profiles are presets. Applying one fills the runtime parameters, then you"
    echo "can override every field before launching."
    echo
    printf '  Current profile dir: %s\n' "${PROFILE_DIR:-$MANAGER_ROOT/profiles}"
    printf '  Current profile:     %s\n' "$(current_profile_label)"
    printf '  Template dir:        %s\n' "${TEMPLATE_DIR:-$PROFILE_DIR/templates}"
    printf '  Chat template:       %s\n' "$(current_template_label)"
    printf '  Reasoning default:   %s\n' "$(current_reasoning_label)"
    printf '  Repetition penalty:  %s\n' "$(current_repetition_penalty_label)"
    printf '  Tool calling:        %s\n' "$(current_tool_calling_label)"
    echo

    choices=(
      "Apply profile preset"
      "Chat template preset"
      "Reasoning defaults"
      "Repetition penalty"
      "Tool calling defaults"
      "Edit current runtime parameters"
      "Save current profile"
      "Change profile directory"
      "Clear profile"
      "Show profile list"
      "Return"
    )
    selected=$(menu_select "Profile action" "Apply profile preset" "${choices[@]}") || return 0
    case "$selected" in
      "Apply profile preset")
        apply_profile_preset_menu
        ;;
      "Chat template preset")
        select_template_preset_menu
        ;;
      "Reasoning defaults")
        edit_reasoning_defaults_menu
        ;;
      "Repetition penalty")
        edit_repetition_penalty_menu
        ;;
      "Tool calling defaults")
        edit_tool_calling_menu
        ;;
      "Edit current runtime parameters")
        runtime_parameter_menu
        ;;
      "Save current profile")
        save_current_profile_menu
        ;;
      "Change profile directory")
        change_profile_dir_menu
        ;;
      "Clear profile")
        PROFILE=""
        unset MUSE_PARALLEL MUSE_PP_LAYER_PARTITION
        unset QWEN4_PARALLEL QWEN4_PP_LAYER_PARTITION
        save_manager_state
        ;;
      "Show profile list")
        show_profiles
        ;;
      "Return")
        return 0
        ;;
    esac
  done
}

prompt_optional() {
  local label=$1
  local default=${2:-}
  local answer

  if ! is_tty; then
    printf '%s\n' "$default"
    return 0
  fi

  answer=$(read_line_with_esc "$label [${default:-empty}] (type '-' to clear, Esc to cancel): ") || return 130
  if [[ "$answer" == "-" ]]; then
    printf '\n'
  elif [[ -z "$answer" ]]; then
    printf '%s\n' "$default"
  else
    printf '%s\n' "$answer"
  fi
}

prompt_toggle01() {
  local label=$1
  local default=${2:-0}
  local answer

  while true; do
    answer=$(read_line_with_esc "$label [$default] (0/1, Enter to keep, Esc to cancel): ") || return 130
    case "$answer" in
      "")
        printf '%s\n' "$default"
        return 0
        ;;
      0|1)
        printf '%s\n' "$answer"
        return 0
        ;;
      *)
        echo "Please enter 0 or 1." >&2
        ;;
    esac
  done
}

edit_activation_steering_settings() {
  local enabled vectors capture

  if ! is_tty; then
    return 0
  fi

  enabled=$(prompt_toggle01 "Enable activation steering (control vectors)" "${ACTIVATION_STEERING:-0}") || return 0
  ACTIVATION_STEERING=$enabled
  if [[ "$enabled" != 1 ]]; then
    return 0
  fi

  vectors=$(prompt_optional "Activation steering vectors file or JSON mapping (visible inside container)" \
    "${ACTIVATION_STEERING_VECTORS:-${VLLM_ACTIVATION_STEERING_VECTORS:-}}") || return 0
  if [[ -z "$vectors" ]]; then
    echo "ERROR: Activation steering requires a vectors file or JSON mapping." >&2
    pause_enter
    return 1
  fi
  ACTIVATION_STEERING_VECTORS=$vectors
  capture=$(prompt_optional "Activation steering capture prefix (optional, for fitting)" \
    "${ACTIVATION_STEERING_CAPTURE:-${VLLM_ACTIVATION_STEERING_CAPTURE:-}}") || return 0
  ACTIVATION_STEERING_CAPTURE=$capture
}

edit_advanced_parameters() {
  local answer

  if ! is_tty; then
    return 0
  fi

  answer=$(read_line_with_esc "Edit advanced optional parameters? [y/N]: ") || return 0
  case "$answer" in
    y|Y) ;;
    *) return 0 ;;
  esac

  echo
  answer=$(prompt_optional "API allowed origins JSON (empty: scope default, []: disabled)" "${API_ALLOWED_ORIGINS:-}") || return 0
  API_ALLOWED_ORIGINS=$answer validate_api_allowed_origins || return 1
  API_ALLOWED_ORIGINS=$answer
  ATTENTION_BACKEND=$(prompt_optional "Attention backend" "${ATTENTION_BACKEND:-}") || return 0
  HF_OVERRIDES_JSON=$(prompt_optional "HF overrides JSON" "${HF_OVERRIDES_JSON:-}") || return 0
  ADDITIONAL_CONFIG_JSON=$(prompt_optional "Additional config JSON" "${ADDITIONAL_CONFIG_JSON:-}") || return 0
  SPECULATIVE_METHOD=$(prompt_optional "Speculative method (empty/mtp/dflash/dflash2)" "${SPECULATIVE_METHOD:-}") || return 0
  SPECULATIVE_MODEL=$(select_model_path draft "Speculative draft model path or repo" "${SPECULATIVE_MODEL:-}" 0) || return 0
  SPECULATIVE_TOKENS=$(prompt_optional "Speculative tokens" "${SPECULATIVE_TOKENS:-}") || return 0
  SPECULATIVE_DRAFT_TP_SIZE=$(prompt_optional "Speculative draft TP size" "${SPECULATIVE_DRAFT_TP_SIZE:-}") || return 0
  SPECULATIVE_MAX_MODEL_LEN=$(prompt_optional "Speculative draft max_model_len" "${SPECULATIVE_MAX_MODEL_LEN:-}") || return 0
  SPECULATIVE_ATTENTION_BACKEND=$(prompt_optional "Speculative draft attention backend" "${SPECULATIVE_ATTENTION_BACKEND:-}") || return 0
  SPECULATIVE_KV_CACHE_DTYPE=$(prompt_optional "Speculative draft KV cache dtype" "${SPECULATIVE_KV_CACHE_DTYPE:-}") || return 0
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=$(prompt_toggle01 "Disable padded drafter batch" "${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}") || return 0
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=$(prompt_toggle01 "Use local argmax reduction" "${SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:-0}") || return 0
  SPECULATIVE_CONFIG=$(prompt_optional "Speculative config JSON" "${SPECULATIVE_CONFIG:-}") || return 0
  COMPILATION_CONFIG_JSON=$(prompt_optional "Compilation config JSON" "${COMPILATION_CONFIG_JSON:-}") || return 0
  MM_LIMIT_JSON=$(prompt_optional "Multimodal limit JSON" "${MM_LIMIT_JSON:-}") || return 0
  if [[ -n "${MM_LIMIT_JSON:-}" && "${MESSAGE_TYPE:-text-only}" == "text-only" ]]; then
    MESSAGE_TYPE=text+image
    LANGUAGE_MODEL_ONLY=0
    SKIP_MM_PROFILING=0
  fi
  LANGUAGE_MODEL_ONLY=$(prompt_toggle01 "Language-model only" "${LANGUAGE_MODEL_ONLY:-1}") || return 0
  SKIP_MM_PROFILING=$(prompt_toggle01 "Skip multimodal profiling" "${SKIP_MM_PROFILING:-1}") || return 0
  VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=$(prompt_toggle01 "Estimate CUDA graph memory before KV allocation" "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-1}") || return 0
  ENFORCE_EAGER=$(prompt_toggle01 "Enforce eager" "${ENFORCE_EAGER:-0}") || return 0
  NO_ASYNC_SCHEDULING=$(prompt_toggle01 "No async scheduling" "${NO_ASYNC_SCHEDULING:-0}") || return 0
  DISABLE_HYBRID_KV_CACHE_MANAGER=$(prompt_toggle01 "Disable hybrid KV cache manager" "${DISABLE_HYBRID_KV_CACHE_MANAGER:-0}") || return 0
  ALLOW_KV_OVERSUBSCRIPTION=$(prompt_toggle01 "Allow KV cache oversubscription" "${ALLOW_KV_OVERSUBSCRIPTION:-0}") || return 0
  DISABLE_PREFIX_CACHING=$(prompt_toggle01 "Disable prefix caching" "${DISABLE_PREFIX_CACHING:-0}") || return 0
  if [[ "${DISABLE_PREFIX_CACHING:-0}" == "1" ]]; then
    ENABLE_PREFIX_CACHING=0
    KV_DISK_CACHE_DIR=""
    KV_DISK_CPU_BYTES=""
    KV_DISK_CACHE_SCOPE=""
    KV_DISK_CACHE_RATIO=""
    KV_DISK_CACHE_MIN_TOKENS=""
  fi
  CUSTOM_ALL_REDUCE_MODE=$(prompt_optional "Custom all-reduce mode (auto/off)" "${CUSTOM_ALL_REDUCE_MODE:-auto}") || return 0
  unset DISABLE_CUSTOM_ALL_REDUCE
  local live_metrics_opt
  live_metrics_opt=$(prompt_segmented "Live metrics (Prometheus /metrics; 1=on exposes /metrics, 0=off)" "$(ui_policy_live_value)" 0 1) || return 0
  LIVE_METRICS=$live_metrics_opt
  local graph_policy_opt safety_opt
  safety_opt=$(prompt_segmented "Safety diagnostics" "$(ui_policy_safety_value)" 0 1) || return 0
  SAFETY_DIAGNOSTICS=$safety_opt
  graph_policy_opt=$(prompt_segmented "Graph policy" "$(ui_policy_graph_label)" auto eager default piecewise full_decode_only full_and_piecewise) || return 0
  GRAPH_POLICY=$graph_policy_opt
  normalize_message_type_defaults || return 1
}

edit_runtime_parameters() {
  local answer kv_choice message_choice current_message_type

  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
    banner
    echo "Runtime parameters"
    echo
    echo "Press Enter to keep the current value. Type '-' on optional fields to clear."
    echo
  fi

  MODEL_FAMILY=$(prompt_default "Model architecture (qwen35/qwen35moe/qwen4/qwen4_moe/gemma4)" "${MODEL_FAMILY:-$(guess_model_family "${MODEL_DIR:-}")}") || return 0
  MODEL_VARIANT=$(prompt_optional "Weight precision/profile variant" "${MODEL_VARIANT:-}") || return 0
  SERVED_NAME=$(prompt_default "Served model name" "${SERVED_NAME:-${MODEL_DIR:+$(basename "$MODEL_DIR")}}") || return 0
  QUANTIZATION=$(prompt_default "vLLM --quantization (empty/auto, fp8, gptq_marlin, awq_marlin, compressed-tensors, humming, quark)" "${QUANTIZATION:-$(guess_quantization "${MODEL_DIR:-}")}") || return 0
  QUANTIZATION_USER_SELECTED=1

  kv_choice=$(menu_select "KV precision" "${KV_CACHE_DTYPE:-fp16}" fp16 int8_per_token_head turboquant_k8v4 turboquant_4bit_nc) || return 0
  if [[ "$kv_choice" == "fp16" ]]; then
    KV_CACHE_DTYPE=""
  else
    KV_CACHE_DTYPE="$kv_choice"
  fi

  MAX_MODEL_LEN=$(prompt_default "Context tokens" "${MAX_MODEL_LEN:-$(default_context_tokens)}") || return 0
  GPU_UTIL=$(prompt_default "GPU memory utilization" "${GPU_UTIL:-$(default_gpu_util)}") || return 0
  MAX_BATCHED_TOKENS=$(prompt_default "Max batched tokens" "${MAX_BATCHED_TOKENS:-2048}") || return 0
  MAX_NUM_SEQS=$(prompt_default "Max concurrent sequences" "${MAX_NUM_SEQS:-1}") || return 0
  edit_prefill_settings || return 1
  edit_speculative_decode_menu

  current_message_type=${MESSAGE_TYPE:-text-only}
  [[ -n "${MM_LIMIT_JSON:-}" ]] && current_message_type=text+image
  message_choice=$(menu_select "Message type" "$current_message_type" "text-only" "text+image") || return 0
  MESSAGE_TYPE="$message_choice"
  if [[ "$MESSAGE_TYPE" == "text+image" ]]; then
    MM_IMAGE_LIMIT=$(prompt_default "Maximum images per prompt" "${MM_IMAGE_LIMIT:-$(default_mm_image_limit)}") || return 0
    MM_IMAGE_LIMIT=$(normalize_mm_image_limit "$MM_IMAGE_LIMIT") || return 1
    if ! config_key_has_explicit_value MM_LIMIT_JSON; then
      MM_LIMIT_JSON=$(printf '{"image":%s,"video":0,"audio":0}' "$MM_IMAGE_LIMIT")
    fi
    LANGUAGE_MODEL_ONLY=0
    SKIP_MM_PROFILING=0
  else
    MM_LIMIT_JSON=""
    LANGUAGE_MODEL_ONLY=1
    SKIP_MM_PROFILING=1
  fi
  edit_advanced_parameters
  normalize_message_type_defaults || return 1

  save_manager_state
}

edit_kv_precision_menu() {
  local kv_choice
  kv_choice=$(menu_select "KV precision" "${KV_CACHE_DTYPE:-fp16}" fp16 int8_per_token_head turboquant_k8v4 turboquant_4bit_nc) || return 0
  if [[ "$kv_choice" == "fp16" ]]; then
    KV_CACHE_DTYPE=""
  else
    KV_CACHE_DTYPE="$kv_choice"
  fi
  save_manager_state
}

edit_message_type_menu() {
  local current_message_type message_choice
  current_message_type=${MESSAGE_TYPE:-text-only}
  [[ -n "${MM_LIMIT_JSON:-}" ]] && current_message_type=text+image
  message_choice=$(menu_select "Message type" "$current_message_type" "text-only" "text+image") || return 0
  MESSAGE_TYPE="$message_choice"
  if [[ "$MESSAGE_TYPE" == "text+image" ]]; then
    MM_IMAGE_LIMIT=$(prompt_default "Maximum images per prompt" "${MM_IMAGE_LIMIT:-$(default_mm_image_limit)}") || return 0
    MM_IMAGE_LIMIT=$(normalize_mm_image_limit "$MM_IMAGE_LIMIT") || return 1
    if ! config_key_has_explicit_value MM_LIMIT_JSON; then
      MM_LIMIT_JSON=$(printf '{"image":%s,"video":0,"audio":0}' "$MM_IMAGE_LIMIT")
    fi
    LANGUAGE_MODEL_ONLY=0
    SKIP_MM_PROFILING=0
  else
    MM_LIMIT_JSON=""
    LANGUAGE_MODEL_ONLY=1
    SKIP_MM_PROFILING=1
  fi
  normalize_message_type_defaults || return 1
  save_manager_state
}

edit_prefix_cache_menu() {
  local choice

  choice=$(menu_select "Prefix cache" "$(current_prefix_cache_label)" enabled disabled) || return 0
  case "$choice" in
    disabled)
      DISABLE_PREFIX_CACHING=1
      ENABLE_PREFIX_CACHING=0
      KV_DISK_CACHE_DIR=""
      KV_DISK_CPU_BYTES=""
      KV_DISK_CACHE_SCOPE=""
      KV_DISK_CACHE_RATIO=""
      KV_DISK_CACHE_MIN_TOKENS=""
      ;;
    *)
      ENABLE_PREFIX_CACHING=1
      DISABLE_PREFIX_CACHING=0
      ENABLE_PROMPT_TOKENS_DETAILS=1
      ;;
  esac
  save_manager_state
}

edit_disk_kv_cache_menu() {
  local choice dir cpu_bytes scope ratio min_tokens
  local current=disabled
  [[ -n "${KV_DISK_CACHE_DIR:-}" ]] && current=enabled
  choice=$(menu_select "Disk KV cache" "$current" disabled enabled) || return 0
  if [[ "$choice" == enabled ]]; then
    normalize_message_type_defaults || return 1
    dir=$(prompt_default "SSD cache directory" "${KV_DISK_CACHE_DIR:-/mnt/nvme/vllm-kv-cache}") || return 0
    cpu_bytes=$(prompt_default "CPU staging bytes" "${KV_DISK_CPU_BYTES:-4294967296}") || return 0
    scope=$(prompt_default "Prefix cache scope (full/auto/auto:N/fixed:N/ratio:R)" "${KV_DISK_CACHE_SCOPE:-full}") || return 0
    ratio=$(prompt_default "Auto cache ratio percent" "$(format_disk_kv_ratio_percent "${KV_DISK_CACHE_RATIO:-75}")") || return 0
    min_tokens=$(prompt_default "Auto minimum shared prefix tokens" "${KV_DISK_CACHE_MIN_TOKENS:-512}") || return 0
    if ! KV_DISK_CACHE_DIR=$dir KV_DISK_CPU_BYTES=$cpu_bytes \
      KV_DISK_CACHE_SCOPE=$scope KV_DISK_CACHE_RATIO=$ratio \
      KV_DISK_CACHE_MIN_TOKENS=$min_tokens validate_disk_kv_cache_config; then
      return 1
    fi
    KV_DISK_CACHE_DIR=$dir
    KV_DISK_CPU_BYTES=$cpu_bytes
    KV_DISK_CACHE_SCOPE=$scope
    KV_DISK_CACHE_RATIO=$ratio
    KV_DISK_CACHE_MIN_TOKENS=$min_tokens
  else
    KV_DISK_CACHE_DIR=""
    KV_DISK_CPU_BYTES=""
    KV_DISK_CACHE_SCOPE=""
    KV_DISK_CACHE_RATIO=""
    KV_DISK_CACHE_MIN_TOKENS=""
  fi
  save_manager_state
}

clear_speculative_decode_settings() {
  MTP_K=0
  SPECULATIVE_METHOD=""
  SPECULATIVE_TOKENS=""
  SPECULATIVE_DRAFT_TP_SIZE=""
  SPECULATIVE_MAX_MODEL_LEN=""
  SPECULATIVE_ATTENTION_BACKEND=""
  SPECULATIVE_KV_CACHE_DTYPE=""
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=0
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=0
  SPECULATIVE_DRAFT_SAMPLE_METHOD=""
  SPECULATIVE_CONFIG=""
}

edit_spec_decode_metrics_menu() {
  local current choice

  current=${PER_REQUEST_SPEC_DECODE_METRICS:-none}
  choice=$(menu_select "Per-request speculative metrics" "$current" none summary detailed) || return 0
  PER_REQUEST_SPEC_DECODE_METRICS=$choice
  save_manager_state
}

configure_mtp_shortcut() {
  local tokens=$1

  clear_speculative_decode_settings
  SPECULATIVE_METHOD=mtp
  SPECULATIVE_TOKENS=$tokens
  MTP_K=$tokens
}

configure_dflash_shortcut() {
  local model=$1
  local tokens=$2
  local draft_tp=${3:-}
  local draft_max_model_len=${4:-}
  local attention_backend=${5:-}
  local disable_padded=${6:-0}
  local use_local_argmax=${7:-0}
  local kv_cache_dtype=${8:-}
  local draft_sample_method=${9:-greedy}

  clear_speculative_decode_settings
  SPECULATIVE_METHOD=dflash
  SPECULATIVE_MODEL=$model
  SPECULATIVE_TOKENS=$tokens
  SPECULATIVE_DRAFT_TP_SIZE=$draft_tp
  SPECULATIVE_MAX_MODEL_LEN=$draft_max_model_len
  SPECULATIVE_ATTENTION_BACKEND=$attention_backend
  SPECULATIVE_KV_CACHE_DTYPE=$kv_cache_dtype
  SPECULATIVE_DRAFT_SAMPLE_METHOD=$draft_sample_method
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=$disable_padded
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=$use_local_argmax
}

configure_speculative_json() {
  local spec_json=$1

  clear_speculative_decode_settings
  SPECULATIVE_CONFIG=$spec_json
}

edit_speculative_decode_menu() {
  local current method_choice tokens default_tokens spec_json
  local draft_model draft_tp draft_max_model_len attention_backend kv_cache_dtype disable_padded use_local_argmax draft_sample_method

  local -a methods=(disabled mtp dflash dflash2 raw-json)
  if [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
    methods=(disabled dspark raw-json)
  fi
  current=$(current_speculative_label)
  method_choice=$(menu_select "Spec decode" "$current" "${methods[@]}") || return 0

  case "$method_choice" in
    disabled)
      clear_speculative_decode_settings
      ;;
    mtp)
      default_tokens=$(effective_speculative_tokens)
      if [[ "$default_tokens" == "0" ]]; then
        default_tokens=${SPECULATIVE_TOKENS:-${MTP_K:-3}}
      fi
      tokens=$(prompt_default "MTP speculative tokens" "$default_tokens") || return 0
      configure_mtp_shortcut "$tokens"
      ;;
    dspark)
      draft_model=$(select_model_path draft "Local DeepSeek DSpark checkpoint" "$(effective_speculative_model)" 2) || return 0
      tokens=$(prompt_default "DSpark speculative tokens" "${SPECULATIVE_TOKENS:-7}") || return 0
      clear_speculative_decode_settings
      SPECULATIVE_METHOD=dspark
      SPECULATIVE_MODEL=$draft_model
      SPECULATIVE_TOKENS=$tokens
      ;;
    dflash|dflash2)
      default_tokens=$(effective_speculative_tokens)
      if [[ "$default_tokens" == "0" ]]; then
        default_tokens=${SPECULATIVE_TOKENS:-7}
      fi
      draft_model=$(select_model_path draft "DFlash2 draft model path or repo" "$(effective_speculative_model)" 2) || return 0
      tokens=$(prompt_default "DFlash speculative tokens" "$default_tokens") || return 0
      draft_tp=$(prompt_optional "DFlash draft TP size" "${SPECULATIVE_DRAFT_TP_SIZE:-}") || return 0
      draft_max_model_len=$(prompt_optional "DFlash draft max_model_len" "${SPECULATIVE_MAX_MODEL_LEN:-}") || return 0
      attention_backend=$(prompt_optional "DFlash draft attention backend" "${SPECULATIVE_ATTENTION_BACKEND:-}") || return 0
      kv_cache_dtype=$(prompt_default "DFlash draft KV cache dtype" "${SPECULATIVE_KV_CACHE_DTYPE:-float16}") || return 0
      draft_sample_method=$(menu_select "DFlash draft sample method" "$(effective_speculative_draft_sample_method)" greedy probabilistic) || return 0
      disable_padded=$(prompt_toggle01 "Disable padded drafter batch" "${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}") || return 0
      use_local_argmax=$(prompt_toggle01 "Use local argmax reduction" "${SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:-0}") || return 0
      configure_dflash_shortcut \
        "$draft_model" \
        "$tokens" \
        "$draft_tp" \
        "$draft_max_model_len" \
        "$attention_backend" \
        "$disable_padded" \
        "$use_local_argmax" \
        "$kv_cache_dtype" \
        "$draft_sample_method"
      ;;
    raw-json)
      spec_json=$(prompt_optional "Speculative config JSON" "${SPECULATIVE_CONFIG:-}") || return 0
      if [[ -n "$spec_json" ]]; then
        configure_speculative_json "$spec_json"
      else
        clear_speculative_decode_settings
      fi
      ;;
  esac
}

current_qwen4_moe_label() {
  if [[ -n "${QWEN4_MOE_TOP_K:-}" ]]; then
    printf 'Top-%s, %s\n' "$QWEN4_MOE_TOP_K" "${QWEN4_MOE_NORM_CALIBRATION:-none}"
    return 0
  fi
  if [[ -z "${ADDITIONAL_CONFIG_JSON:-}" ]]; then
    printf 'checkpoint default\n'
    return 0
  fi
  python3 - "$ADDITIONAL_CONFIG_JSON" <<'PY'
import json
import sys

try:
    config = json.loads(sys.argv[1])
    settings = config.get("qwen4_moe", {})
    top_k = settings.get("top_k")
    calibration = settings.get("norm_calibration", "none")
except (json.JSONDecodeError, AttributeError):
    print("invalid additional config")
else:
    print(f"Top-{top_k}, {calibration}" if top_k is not None else "checkpoint default")
PY
}

validate_qwen4_moe_expert_count() {
  local model_dir=$1 top_k=$2
  [[ -n "$model_dir" && -f "$model_dir/config.json" ]] || return 0
  python3 - "$model_dir/config.json" "$top_k" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as stream:
        checkpoint = json.load(stream)
except (OSError, json.JSONDecodeError) as exc:
    raise SystemExit(f"ERROR: Could not read the Qwen4 checkpoint configuration: {exc}")
if not isinstance(checkpoint, dict):
    raise SystemExit("ERROR: The Qwen4 checkpoint configuration must contain an object.")
text_config = checkpoint.get("text_config")
num_experts = (text_config if isinstance(text_config, dict) else checkpoint).get("num_experts")
if isinstance(num_experts, int) and int(sys.argv[2]) > num_experts:
    raise SystemExit(f"ERROR: The checkpoint has {num_experts} routed experts.")
PY
}

edit_qwen4_moe_menu() {
  local top_k calibration=none updated
  top_k=$(menu_select "Qwen4 routed experts per token" Return \
    "Checkpoint default" 4 8 16 "Custom count" Return) || return 0
  case "$top_k" in
    Return) return 0 ;;
    "Checkpoint default") top_k="" ;;
    "Custom count")
      top_k=$(prompt_default "Routed experts per token (positive integer)" "") || return 0
      if [[ ! "$top_k" =~ ^[1-9][0-9]*$ ]]; then
        echo "Enter a positive integer for the routed expert count."
        pause_enter
        return 0
      fi
      ;;
  esac
  if [[ -n "$top_k" ]]; then
    calibration=$(menu_select "Qwen4 Top-K norm calibration" none none token_alpha Return) || return 0
    [[ "$calibration" != Return ]] || return 0
    if ! validate_qwen4_moe_expert_count "${MODEL_DIR:-}" "$top_k"; then
      pause_enter
      return 0
    fi
  fi

  if ! updated=$(python3 - "${ADDITIONAL_CONFIG_JSON:-}" <<'PY'
import json
import sys

raw = sys.argv[1]
try:
    config = json.loads(raw or "{}")
except json.JSONDecodeError as exc:
    raise SystemExit(f"Invalid additional config JSON: {exc}")
if not isinstance(config, dict):
    raise SystemExit("Additional config JSON must contain an object.")
config.pop("qwen4_moe", None)
print(json.dumps(config) if config else "")
PY
  ); then
    pause_enter
    return 0
  fi
  ADDITIONAL_CONFIG_JSON=$updated
  unset QWEN4_MOE_TOP_K QWEN4_MOE_NORM_CALIBRATION
  if [[ -n "$top_k" ]]; then
    QWEN4_MOE_TOP_K=$top_k
    QWEN4_MOE_NORM_CALIBRATION=$calibration
  fi
  save_manager_state
}

edit_prefill_settings() {
  local threshold interval
  threshold=$(prompt_default "Concurrent prefill token limit (0 disables)" \
    "${LONG_PREFILL_TOKEN_THRESHOLD:-$DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD}") || return 1
  interval=$(prompt_default "Prefill interval in scheduler steps (1 allows every step)" \
    "${PREFILL_SCHEDULE_INTERVAL:-$DEFAULT_PREFILL_SCHEDULE_INTERVAL}") || return 1
  validate_prefill_settings "$threshold" "$interval" || { pause_enter; return 1; }
  LONG_PREFILL_TOKEN_THRESHOLD=$threshold
  PREFILL_SCHEDULE_INTERVAL=$interval
}

advanced_parameter_menu() {
  local selected threshold interval
  threshold=${LONG_PREFILL_TOKEN_THRESHOLD:-$DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD}
  interval=${PREFILL_SCHEDULE_INTERVAL:-$DEFAULT_PREFILL_SCHEDULE_INTERVAL}
  selected=$(menu_select "Advanced options" "Return" \
    "Prefill scheduling: $threshold tokens / $interval steps" \
    "Activation steering: $(current_activation_steering_label)" \
    "Other advanced parameters" "Return") || return 1
  case "$selected" in
    "Prefill scheduling:"*) edit_prefill_settings ;;
    "Activation steering:"*) edit_activation_steering_settings ;;
    "Other advanced parameters") edit_advanced_parameters ;;
  esac
}

runtime_parameter_menu() {
  local selected choices=()
  local model_family_value model_variant_value served_name_value
  local quantization_value kv_value context_value gpu_util_value
  local batch_tokens_value max_sequences_value spec_decode_value spec_metrics_value message_type_value
  local template_value reasoning_value tool_calling_value prefix_cache_value disk_kv_value
  local activation_steering_value safety_value graph_value live_value

  while true; do
    model_family_value=$(menu_value "${MODEL_FAMILY:-$(guess_model_family "${MODEL_DIR:-}")}")
    model_variant_value=$(menu_value "${MODEL_VARIANT:-}")
    served_name_value=$(menu_value "${SERVED_NAME:-}")
    quantization_value=$(menu_value "${QUANTIZATION:-auto}")
    kv_value=$(menu_value "${KV_CACHE_DTYPE:-fp16}")
    context_value=$(menu_value "${MAX_MODEL_LEN:-$(default_context_tokens)}")
    gpu_util_value=$(menu_value "${GPU_UTIL:-$(default_gpu_util)}")
    batch_tokens_value=$(menu_value "${MAX_BATCHED_TOKENS:-2048}")
    max_sequences_value=$(menu_value "${MAX_NUM_SEQS:-1}")
    spec_decode_value=$(menu_value "$(current_speculative_label)")
    spec_metrics_value=$(menu_value "${PER_REQUEST_SPEC_DECODE_METRICS:-none}")
    message_type_value=$(menu_value "${MESSAGE_TYPE:-text-only}")
    template_value=$(menu_value "$(current_template_label)")
    reasoning_value=$(menu_value "$(current_reasoning_label)")
    tool_calling_value=$(menu_value "$(current_tool_calling_label)")
    prefix_cache_value=$(menu_value "$(current_prefix_cache_label)")
    if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
      disk_kv_value=$(menu_value "${KV_DISK_CACHE_DIR} (${KV_DISK_CACHE_SCOPE:-full}, $(format_disk_kv_ratio_percent "${KV_DISK_CACHE_RATIO:-75}"))")
    else
      disk_kv_value=$(menu_value disabled)
    fi
    activation_steering_value=$(menu_value "$(current_activation_steering_label)")
    safety_value=$(menu_value "$(ui_policy_safety_label)")
    graph_value=$(menu_value "$(ui_policy_graph_label)")
    live_value=$(menu_value "$(ui_policy_live_label)")

    if is_tty; then
      clear >/dev/tty 2>/dev/null || true
    fi
    banner
    echo "Runtime parameter overrides"
    echo
    choices=("Model architecture: $model_family_value")
    choices+=(
      "Weight variant: $model_variant_value"
      "Served name: $served_name_value"
      "vLLM --quantization: $quantization_value"
      "KV precision: $kv_value"
      "Context tokens: $context_value"
      "GPU util: $gpu_util_value"
      "Batch tokens: $batch_tokens_value"
      "Max sequences: $max_sequences_value"
      "Spec decode: $spec_decode_value"
      "Spec metrics: $spec_metrics_value"
      "Message type: $message_type_value"
      "Chat template: $template_value"
      "Reasoning defaults: $reasoning_value"
      "Tool calling: $tool_calling_value"
      "Prefix cache: $prefix_cache_value"
      "Disk KV cache: $disk_kv_value"
      "Activation steering: $activation_steering_value"
      "Safety diagnostics: $safety_value"
      "Graph policy: $graph_value"
      "Live metrics (Prometheus /metrics): $live_value"
      "Advanced options"
      "Edit all fields"
      "Return"
    )
    if [[ "${MODEL_FAMILY:-}" == qwen4 && "${MODEL_VARIANT:-}" == flash-next-gguf ]]; then
      choices+=("GGUF first shard: ${GGUF_FILE:-unset}" "GGUF vision projector: ${GGUF_MM_PROJ:-unset}")
      choices+=("GGUF QSA KV on RAM: ${GGUF_QSA_CPU_GIB:-0} GiB/GPU"
        "GGUF QSA KV before spill: ${GGUF_QSA_GPU_MIB:-0} MiB/GPU"
        "GGUF expert weights on RAM: ${GGUF_EXPERT_CPU_GIB:-0} GiB/GPU"
        "GGUF hot expert slots: ${GGUF_EXPERT_CACHE_SLOTS:-0} per RAM-backed projection")
    fi
    if [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
      choices+=("GGUF first shard: ${GGUF_FILE:-unset}")
    fi
    if [[ "${MODEL_FAMILY:-}" == qwen4 || "${MODEL_FAMILY:-}" == qwen4_moe ]]; then
      choices=("PLE placement: $(requested_ple_placement)" "${choices[@]}")
    fi
    if [[ "${MODEL_FAMILY:-}" == qwen4 ]]; then
      choices+=("Qwen4 calibrated FP8 KV scales: $(ui_policy_qwen4_kvscale_label)")
    fi
    if [[ "${MODEL_FAMILY:-}" == qwen4_moe ]]; then
      choices=("Qwen4 routed experts: $(current_qwen4_moe_label)"
        "Looped Qwen4: ${QWEN4_LOOP:-0}"
        "Qwen4 SM75 tuned kernels: $(ui_policy_qwen4_tuning_label)"
        "Qwen4 HC-SP: $(ui_policy_qwen4_hcsp_label)"
        "Qwen4 WMMA decode indexer: $(ui_policy_qwen4_wmma_label)" "${choices[@]}")
    fi
    selected=$(menu_select "Runtime parameter" "Return" "${choices[@]}") || return 0
    case "$selected" in
      "GGUF first shard:"*)
        GGUF_FILE=$(prompt_optional "First GGUF shard" "${GGUF_FILE:-}") || continue
        save_manager_state
        ;;
      "GGUF vision projector:"*)
        GGUF_MM_PROJ=$(prompt_optional "GGUF vision projector" "${GGUF_MM_PROJ:-}") || continue
        save_manager_state
        ;;
      "GGUF QSA KV on RAM:"*)
        GGUF_QSA_CPU_GIB=$(prompt_default "Locked RAM budget for QSA K/V per GPU in GiB (0 keeps it on GPU)" "${GGUF_QSA_CPU_GIB:-0}") || continue
        save_manager_state
        ;;
      "GGUF QSA KV before spill:"*)
        GGUF_QSA_GPU_MIB=$(prompt_default "GPU MiB reserved for QSA K/V before spilling to RAM (even number, 0 uses RAM only)" "${GGUF_QSA_GPU_MIB:-0}") || continue
        save_manager_state
        ;;
      "GGUF expert weights on RAM:"*)
        GGUF_EXPERT_CPU_GIB=$(prompt_default "Locked RAM budget for routed experts per GPU in GiB (0 keeps them on GPU)" "${GGUF_EXPERT_CPU_GIB:-0}") || continue
        save_manager_state
        ;;
      "GGUF hot expert slots:"*)
        GGUF_EXPERT_CACHE_SLOTS=$(prompt_default "GPU cache slots per RAM-backed expert projection (0 disables caching)" "${GGUF_EXPERT_CACHE_SLOTS:-0}") || continue
        save_manager_state
        ;;
      "Qwen4 routed experts:"*)
        edit_qwen4_moe_menu
        ;;
      "Looped Qwen4:"*)
        local loop_enabled adapter
        loop_enabled=$(prompt_toggle01 "Enable three-pass Looped Qwen4" "${QWEN4_LOOP:-0}") || continue
        if [[ "$loop_enabled" == 1 ]]; then
          adapter=$(prompt_optional "Loop adapter .safetensors path" "${QWEN4_LOOP_ADAPTER:-}") || continue
          QWEN4_LOOP_ADAPTER=$adapter
        fi
        QWEN4_LOOP=$loop_enabled
        save_manager_state
        ;;
      "PLE placement:"*)
        local placement
        placement=$(menu_select "PLE placement" "$(requested_ple_placement)" auto ram ssd) || continue
        PLE_PLACEMENT=$placement
        save_manager_state
        ;;
      "Model architecture:"*)
        MODEL_FAMILY=$(prompt_default "Model architecture (qwen35/qwen35moe/qwen4/qwen4_moe/gemma4)" "${MODEL_FAMILY:-$(guess_model_family "${MODEL_DIR:-}")}") || continue
        save_manager_state
        ;;
      "Weight variant:"*)
        MODEL_VARIANT=$(prompt_optional "Weight precision/profile variant" "${MODEL_VARIANT:-}") || continue
        save_manager_state
        ;;
      "Served name:"*)
        SERVED_NAME=$(prompt_default "Served model name" "${SERVED_NAME:-${MODEL_DIR:+$(basename "$MODEL_DIR")}}") || continue
        save_manager_state
        ;;
      "vLLM --quantization:"*)
        QUANTIZATION=$(prompt_default "vLLM --quantization (empty/auto, fp8, gptq_marlin, awq_marlin, compressed-tensors, humming, quark)" "${QUANTIZATION:-$(guess_quantization "${MODEL_DIR:-}")}") || continue
        QUANTIZATION_USER_SELECTED=1
        save_manager_state
        ;;
      "KV precision:"*)
        edit_kv_precision_menu
        ;;
      "Context tokens:"*)
        MAX_MODEL_LEN=$(prompt_default "Context tokens" "${MAX_MODEL_LEN:-$(default_context_tokens)}") || continue
        save_manager_state
        ;;
      "GPU util:"*)
        GPU_UTIL=$(prompt_default "GPU memory utilization" "${GPU_UTIL:-$(default_gpu_util)}") || continue
        save_manager_state
        ;;
      "Batch tokens:"*)
        MAX_BATCHED_TOKENS=$(prompt_default "Max batched tokens" "${MAX_BATCHED_TOKENS:-2048}") || continue
        save_manager_state
        ;;
      "Max sequences:"*)
        MAX_NUM_SEQS=$(prompt_default "Max concurrent sequences" "${MAX_NUM_SEQS:-1}") || continue
        save_manager_state
        ;;
      "Spec decode:"*)
        edit_speculative_decode_menu
        save_manager_state
        ;;
      "Spec metrics:"*)
        edit_spec_decode_metrics_menu
        ;;
      "Message type:"*)
        edit_message_type_menu || continue
        ;;
      "Chat template:"*)
        select_template_preset_menu
        ;;
      "Reasoning defaults:"*)
        edit_reasoning_defaults_menu
        ;;
      "Tool calling:"*)
        edit_tool_calling_menu
        ;;
      "Prefix cache:"*)
        edit_prefix_cache_menu
        ;;
      "Disk KV cache:"*)
        edit_disk_kv_cache_menu
        ;;
      "Activation steering:"*)
        edit_activation_steering_settings || continue
        save_manager_state
        ;;
      "Safety diagnostics:"*)
        select_runtime_policy_menu || true
        ;;
      "Graph policy:"*)
        select_runtime_policy_menu || true
        ;;
      "Live metrics"*)
        select_runtime_policy_menu || true
        ;;
      "Qwen4 SM75 tuned kernels:"*|"Qwen4 HC-SP:"*|\
      "Qwen4 WMMA decode indexer:"*)
        select_qwen4_runtime_menu || true
        ;;
      "Qwen4 calibrated FP8 KV scales:"*)
        local answer
        answer=$(prompt_segmented "Qwen4 calibrated FP8 KV scales (bundled defaults for matching checkpoints)" "$(ui_policy_qwen4_kvscale_value)" 1 0) || continue
        QWEN4_SM75_DEFAULT_KV_SCALES=$answer
        save_manager_state
        ;;
      "Advanced options")
        advanced_parameter_menu || continue
        save_manager_state
        ;;
      "Edit all fields")
        edit_runtime_parameters || continue
        ;;
      "Return")
        return 0
        ;;
    esac
  done
}

# ---- interactive runtime-policy helpers -----------------------------------
ui_runtime_policy_value() { printf '%s\n' "${1:-}"; }
ui_policy_bool_label() { case "${1:-0}" in 1) printf on ;; *) printf off ;; esac; }
ui_policy_tri_label() { case "${1:-auto}" in 1) printf on ;; 0) printf off ;; *) printf auto ;; esac; }
ui_policy_graph_label() { printf '%s\n' "${GRAPH_POLICY:-auto}"; }
ui_policy_live_label() { ui_policy_bool_label "${LIVE_METRICS:-1}"; }
ui_policy_safety_label() { ui_policy_bool_label "${SAFETY_DIAGNOSTICS:-0}"; }
ui_policy_safety_value() { case "${SAFETY_DIAGNOSTICS:-0}" in 1) printf '1\n' ;; *) printf '0\n' ;; esac; }
ui_policy_live_value() { case "${LIVE_METRICS:-1}" in 1) printf '1\n' ;; *) printf '0\n' ;; esac; }
ui_policy_qwen4_tuning_value() { case "${QWEN4_SM75_TUNING:-auto}" in 1) printf '1\n' ;; 0) printf '0\n' ;; *) printf 'auto\n' ;; esac; }
ui_policy_qwen4_hcsp_value() { case "${QWEN4_HC_SP:-auto}" in 1) printf '1\n' ;; 0) printf '0\n' ;; *) printf 'auto\n' ;; esac; }
ui_policy_qwen4_wmma_value() { case "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" in 1) printf '1\n' ;; *) printf '0\n' ;; esac; }
ui_policy_qwen4_tuning_label() { ui_policy_tri_label "${QWEN4_SM75_TUNING:-auto}"; }
ui_policy_qwen4_hcsp_label() { ui_policy_tri_label "${QWEN4_HC_SP:-auto}"; }
ui_policy_qwen4_wmma_label() { ui_policy_bool_label "$(ui_policy_qwen4_wmma_value)"; }
ui_policy_qwen4_kvscale_value() { case "${QWEN4_SM75_DEFAULT_KV_SCALES:-1}" in 0) printf '0\n' ;; *) printf '1\n' ;; esac; }
ui_policy_qwen4_kvscale_label() { ui_policy_bool_label "$(ui_policy_qwen4_kvscale_value)"; }

# Legacy state/profile value normalize (also keeps state readable).
ui_policy_graph_value() { case "${1:-auto}" in auto|eager|default|piecewise|full_decode_only|full_and_piecewise) printf '%s\n' "$1" ;; *) return 1 ;; esac; }

select_runtime_policy_menu() {
  # Cross-model axes only: safety diagnostics, graph policy, live metrics.
  local choice
  while true; do
    choice=$(menu_select "Runtime policy" "Return" \
      "Safety diagnostics: $(ui_policy_safety_label)" \
      "Graph policy: $(ui_policy_graph_label)" \
      "Live metrics (Prometheus /metrics): $(ui_policy_live_label)" \
      "Return") || return 0
    case "$choice" in
      "Safety diagnostics:"*)
        local current answer
        current=$(ui_policy_safety_value)
        answer=$(prompt_segmented "Safety diagnostics (eager, FP16 KV, no spec/graphs/cache/steering)" "$current" 0 1) || continue
        if [[ "$answer" == 1 ]]; then SAFETY_DIAGNOSTICS=1; else SAFETY_DIAGNOSTICS=0; fi
        save_manager_state
        ;;
      "Graph policy:"*)
        local current=${GRAPH_POLICY:-auto} answer
        answer=$(prompt_segmented "Graph policy" "$current" auto eager default piecewise full_decode_only full_and_piecewise) || continue
        GRAPH_POLICY=$answer
        save_manager_state
        ;;
      "Live metrics"*)
        local current answer
        current=$(ui_policy_live_value)
        answer=$(prompt_segmented "Live metrics (Prometheus /metrics)" "$current" 0 1) || continue
        if [[ "$answer" == 1 ]]; then LIVE_METRICS=1; else LIVE_METRICS=0; fi
        save_manager_state
        ;;
      Return) return 0 ;;
    esac
  done
}

select_qwen4_runtime_menu() {
  # Qwen4-only model-specific items (only shown when MODEL_FAMILY=qwen4_moe).
  local choice
  while true; do
    choice=$(menu_select "Qwen4 runtime options" "Return" \
      "Qwen4 SM75 tuned kernels: $(ui_policy_qwen4_tuning_label)" \
      "Qwen4 HC-SP: $(ui_policy_qwen4_hcsp_label)" \
      "Qwen4 WMMA decode indexer: $(ui_policy_qwen4_wmma_label)" \
      "Qwen4 calibrated FP8 KV scales: $(ui_policy_qwen4_kvscale_label)" \
      "Return") || return 0
    case "$choice" in
      "Qwen4 SM75 tuned kernels:"*)
        local answer
        answer=$(prompt_segmented "Qwen4 SM75 tuned kernels (Qwen4+SM75 only; 0 also disables the WMMA decode indexer)" "$(ui_policy_qwen4_tuning_value)" auto 0 1) || continue
        case "$answer" in
          1) QWEN4_SM75_TUNING=1 ;;
          0)
            QWEN4_SM75_TUNING=0
            if [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
              QWEN4_QSA_INDEXER_DECODE_WMMA=0
              echo "QWEN4_SM75_TUNING=0 disables QWEN4_QSA_INDEXER_DECODE_WMMA." >&2
            fi
            ;;
          *)
            QWEN4_SM75_TUNING=auto
            ;;
        esac
        save_manager_state
        ;;
      "Qwen4 HC-SP:"*)
        local answer
        answer=$(prompt_segmented "Qwen4 HC-SP (PP1 only; PP>1 is rejected)" "$(ui_policy_qwen4_hcsp_value)" auto 0 1) || continue
        case "$answer" in
          1)
            QWEN4_HC_SP=1
            if [[ "${PP_SIZE:-1}" != 1 || "${QWEN4_PARALLEL:-}" == tp2pp2 ]]; then
              echo "WARNING: Qwen4 HC-SP is PP1-only; PP>1 routes fail fast at launch." >&2
              pause_enter
            fi
            ;;
          0) QWEN4_HC_SP=0 ;;
          *) QWEN4_HC_SP=auto ;;
        esac
        save_manager_state
        ;;
      "Qwen4 WMMA decode indexer:"*)
        local answer previous_tuning=${QWEN4_SM75_TUNING:-auto}
        answer=$(prompt_segmented "Qwen4 WMMA QSA decode indexer (opt-in; enabling also enables Qwen4 SM75 tuning)" "$(ui_policy_qwen4_wmma_value)" 0 1) || continue
        QWEN4_QSA_INDEXER_DECODE_WMMA=$answer
        if [[ "$answer" == 1 && "$previous_tuning" != 1 ]]; then
          qwen4_sm75_route_eligibility || true
          if [[ "${QWEN4_SM75_TUNING_ELIGIBLE:-0}" == 1 ]]; then
            QWEN4_SM75_TUNING=1
            echo "Qwen4 WMMA decode indexer requires Qwen4 SM75 tuning; enabled QWEN4_SM75_TUNING=1." >&2
          else
            echo "Qwen4 route is not SM75-tuning eligible; WMMA decode indexer will use the Triton fallback." >&2
          fi
        fi
        save_manager_state
        ;;
      "Qwen4 calibrated FP8 KV scales:"*)
        local answer
        answer=$(prompt_segmented "Qwen4 calibrated FP8 KV scales (bundled defaults for matching checkpoints)" "$(ui_policy_qwen4_kvscale_value)" 1 0) || continue
        QWEN4_SM75_DEFAULT_KV_SCALES=$answer
        save_manager_state
        ;;
      Return) return 0 ;;
    esac
  done
}

# Legacy alias used by older menu code paths (now explicit axes only).
select_mode_menu() {
  select_runtime_policy_menu
}

input_port_menu() {
  local current answer
  current=${PORT:-8000}

  if ! is_tty; then
    PORT="$current"
    save_manager_state
    return 0
  fi

  while true; do
    answer=$(read_line_with_esc "Port [$current] (q to cancel, Esc to return): ") || return 0
    case "${answer,,}" in
      q|quit|exit)
        return 0
        ;;
    esac
    [[ -z "$answer" ]] && answer="$current"
    if [[ "$answer" =~ ^[0-9]+$ ]] && (( answer >= 1 && answer <= 65535 )); then
      PORT="$answer"
      break
    fi
    echo "Please enter a port from 1 to 65535." >&2
  done
  save_manager_state
}

select_scope_menu() {
  local selected
  selected=$(prompt_segmented "Service scope" "$(current_scope_label)" "local only" "local + LAN") || return 0
  if [[ "$selected" == "local + LAN" ]]; then
    SERVICE_SCOPE=lan
  else
    SERVICE_SCOPE=local
  fi
  save_manager_state
}

show_status() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "Service status:"
  echo
  mkdir -p "$LOG_DIR"
  local found=0 pid_file pid name state cmd
  while IFS= read -r pid_file; do
    [[ -n "$pid_file" ]] || continue
    found=1
    name=$(basename "$pid_file" .pid)
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if [[ -n "$pid" && -d "/proc/$pid" ]]; then
      state="running"
      cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | sed 's/[[:space:]]*$//')
    else
      state="stale"
      cmd="-"
    fi
    printf '  %-36s pid=%-8s %s\n' "$name" "${pid:-unknown}" "$state"
    [[ "$cmd" != "-" ]] && printf '    %s\n' "$cmd"
  done < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.pid' -print 2>/dev/null | sort)
  if (( found == 0 )); then
    echo "  No pid files found under $LOG_DIR."
  fi
  echo
  pause_enter
}

show_launch_status() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  local info pid_file pid name
  echo "Service status"
  echo
  echo "  Status:       START OK"
  echo "  Served model: ${SERVED_NAME:-unknown}"
  echo "  Model path:   ${MODEL_DIR:-unknown}"
  echo "  GPU devices:  ${GPU_DEVICES:-${CUDA_VISIBLE_DEVICES:-unknown}}"
  echo "  DP / TP / PP: DP${DP_SIZE:-1} x TP${TP_SIZE:-1} x PP${PP_SIZE:-1}"
  echo "  Rank layout:  $(format_tp_rank_groups "${GPU_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}" "${TP_SIZE:-1}" "${DP_SIZE:-1}" || true)"
  echo "  Runtime policy: safety=${SAFETY_DIAGNOSTICS:-0} graph=${GRAPH_POLICY:-auto} tuning=${QWEN4_SM75_TUNING:-auto} hc-sp=${QWEN4_HC_SP:-auto} live-metrics=${LIVE_METRICS:-1}"
  echo "  Scope:        ${SERVICE_SCOPE:-local}"
  echo "  Local API:    ${LAST_API_LOCAL:-http://127.0.0.1:${PORT:-8000}/v1}"
  if [[ -n "${LAST_API_LAN:-}" ]]; then
    echo "  LAN API:      $LAST_API_LAN"
  fi
  echo "  PID file:     ${LAST_PID_FILE:-unknown}"
  echo "  Log file:     ${LAST_LOG_FILE:-unknown}"
  if info=$(current_service_info); then
    IFS=$'\t' read -r pid_file pid name <<< "$info"
    render_kv_cache_status "$pid_file" "$pid" "$name" 13
  fi
  if [[ -n "${LAST_SMOKE_OUTPUT:-}" ]]; then
    echo "  Smoke:        $LAST_SMOKE_OUTPUT"
  fi
  case "${LAST_PERF_STATUS:-}" in
    completed)
      echo "  Performance reference:"
      echo "    Lane:      ${LAST_PERF_LABEL:-synthetic 4K/128, 3 sequential runs}"
      echo "    Prefill:   mean ${LAST_PERF_PREFILL_MEAN:-n/a} tok/s | median ${LAST_PERF_PREFILL_MEDIAN:-n/a} tok/s"
      echo "    Decode:    mean ${LAST_PERF_DECODE_MEAN:-n/a} tok/s | median ${LAST_PERF_DECODE_MEDIAN:-n/a} tok/s"
      echo "    Long 32K/512: prefill ${LAST_PERF_LONG_PREFILL:-n/a} tok/s | decode ${LAST_PERF_LONG_DECODE:-n/a} tok/s"
      show_startup_concurrency_performance
      ;;
    skipped_prefix_cache)
      echo "  Performance reference: skipped (legacy state; rerun the performance test)"
      ;;
    unavailable|failed)
      echo "  Performance reference: ${LAST_PERF_NOTE:-unavailable}"
      ;;
  esac
}

show_startup_concurrency_performance() {
  [[ -n "${LAST_PERF_CONCURRENCY:-}" ]] || return 0
  if [[ -n "${LAST_PERF_CONCURRENCY_NOTE:-}" ]]; then
    printf '    %s-way 128/8096: %s\n' "$LAST_PERF_CONCURRENCY" "$LAST_PERF_CONCURRENCY_NOTE"
  else
    printf '    %s-way 128/8096: prefill %.2f tok/s | shared decode %.2f tok/s (%.2f s)\n' \
      "$LAST_PERF_CONCURRENCY" "$LAST_PERF_CONCURRENCY_PREFILL" \
      "$LAST_PERF_CONCURRENCY_DECODE" "$LAST_PERF_CONCURRENCY_WINDOW"
  fi
}

show_startup_performance_report() {
  local sample idx=1 prefill decode

  [[ "${LAST_PERF_STATUS:-}" == "completed" ]] || return 0

  echo
  echo "Performance evaluation"
  echo
  echo "  Reference lane: ${LAST_PERF_LABEL:-synthetic 4K/128, 3 sequential runs}"
  echo "  Prefix cache:   $(startup_performance_prefix_cache_label)"
  echo "  Samples:"
  IFS=';' read -r -a samples <<< "${LAST_PERF_SAMPLES:-}"
  for sample in "${samples[@]}"; do
    [[ -n "$sample" ]] || continue
    IFS=',' read -r prefill decode <<< "$sample"
    printf '    %d. prefill %s tok/s | decode %s tok/s\n' "$idx" "$prefill" "$decode"
    ((idx++))
  done
  echo "  Aggregate:"
  echo "    Prefill mean/median: ${LAST_PERF_PREFILL_MEAN:-n/a} / ${LAST_PERF_PREFILL_MEDIAN:-n/a} tok/s"
  echo "    Decode  mean/median: ${LAST_PERF_DECODE_MEAN:-n/a} / ${LAST_PERF_DECODE_MEDIAN:-n/a} tok/s"
  echo "    Long 32K/512:       prefill ${LAST_PERF_LONG_PREFILL:-n/a} / decode ${LAST_PERF_LONG_DECODE:-n/a} tok/s"
  show_startup_concurrency_performance
  echo
  echo "  Synthetic reference only; it is neither a quality test nor a capacity proof."
  echo "  It does not change MAX_MODEL_LEN, GPU utilization, or KV-cache allocation."
  echo "  Each completed request uses a unique synthetic prefix and releases its temporary KV blocks before the next run."
}

print_running_services() {
  local pid_file pid name
  [[ -d "$LOG_DIR" ]] || return 0
  while IFS= read -r pid_file; do
    [[ -n "$pid_file" ]] || continue
    pid=$(cat "$pid_file" 2>/dev/null || true)
    pid_is_running "$pid" || continue
    name=$(pid_file_service_name "$pid_file")
    printf '  %s pid=%s\n' "$name" "$pid"
  done < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.pid' -print 2>/dev/null | sort)
}

clear_last_service_state() {
  LAST_PID_FILE=""
  LAST_LOG_FILE=""
  LAST_API_LOCAL=""
  LAST_API_LAN=""
  LAST_SMOKE_OUTPUT=""
  clear_startup_performance_state
  save_manager_state
}

stop_pid_file() {
  local pid_file=$1
  local pid descendants
  if [[ -f "${pid_file}.container" ]]; then
    docker_stop_service "$pid_file"
    return $?
  fi
  if [[ -f "${pid_file}.token" ]]; then
    cleanup_cancelled_launch "$pid_file"
    return $?
  fi
  pid=$(cat "$pid_file" 2>/dev/null || true)
  if ! pid_is_running "$pid"; then
    rm -f "$pid_file"
    return 0
  fi

  descendants=$(collect_descendant_pids "$pid")

  stop_pid_tree "$pid" || true
  for _ in {1..20}; do
    pid_is_running "$pid" || {
      stop_recorded_pids "$descendants" || true
      wait_recorded_pids_stopped "$descendants" 10 || true
      stop_recorded_pids "$descendants" force || true
      wait_recorded_pids_stopped "$descendants" 10 || true
      rm -f "$pid_file" "${pid_file}.token"
      return 0
    }
    sleep 0.5
  done

  stop_pid_tree "$pid" force || true
  for _ in {1..20}; do
    pid_is_running "$pid" || {
      stop_recorded_pids "$descendants" force || true
      wait_recorded_pids_stopped "$descendants" 10 || true
      rm -f "$pid_file" "${pid_file}.token"
      return 0
    }
    sleep 0.5
  done

  return 1
}

pid_start_time() {
  local stat=""
  local -a fields
  # Procfs ends the record at EOF. Embedded newlines are part of comm.
  IFS= read -r -d '' stat 2>/dev/null <"/proc/$1/stat" || [[ -n "$stat" ]] || return 1
  # The command field is parenthesized and may contain whitespace or parentheses.
  read -ra fields <<<"${stat##*) }"
  [[ -n "${fields[19]:-}" ]] || return 1
  printf '%s\n' "${fields[19]}"
}

collect_descendant_pids() {
  local pid=${1:-}
  local child started

  pid_is_running "$pid" || return 0
  while read -r child; do
    [[ -n "$child" ]] || continue
    started=$(pid_start_time "$child") || continue
    printf '%s %s\n' "$child" "$started"
    collect_descendant_pids "$child"
  done < <(pgrep -P "$pid" 2>/dev/null || true)
}

stop_recorded_pids() {
  local pids=${1:-}
  local mode=${2:-term}
  local signal pid started

  signal=TERM
  [[ "$mode" == "force" ]] && signal=KILL
  while read -r pid started; do
    [[ -n "$pid" && -n "$started" ]] || continue
    [[ "$(pid_start_time "$pid")" == "$started" ]] || continue
    kill "-$signal" "$pid" 2>/dev/null || true
  done <<<"$pids"
}

wait_recorded_pids_stopped() {
  local pids=${1:-}
  local attempts=${2:-20}
  local pid started any

  for _ in $(seq 1 "$attempts"); do
    any=0
    while read -r pid started; do
      [[ -n "$pid" && -n "$started" ]] || continue
      pid_is_active "$pid" || continue
      [[ "$(pid_start_time "$pid")" == "$started" ]] || continue
      any=1
      break
    done <<<"$pids"
    (( any == 0 )) && return 0
    sleep 0.5
  done
  return 1
}

stop_pid_tree() {
  local pid=${1:-}
  local mode=${2:-term}
  local pgid signal children child

  pid_is_running "$pid" || return 0
  signal=TERM
  [[ "$mode" == "force" ]] && signal=KILL
  children=$(pgrep -P "$pid" 2>/dev/null || true)
  for child in $children; do
    stop_pid_tree "$child" "$mode" || true
  done

  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]' || true)
  if [[ -n "$pgid" && "$pgid" == "$pid" ]]; then
    kill "-$signal" -- "-$pgid" 2>/dev/null || true
  else
    kill "-$signal" "$pid" 2>/dev/null || true
  fi
}

cleanup_failed_launch() {
  local pid_file=$1
  if [[ -f "${pid_file}.container" ]]; then
    docker_stop_service "$pid_file"
  fi
}

launch_token_pids() {
  local token=$1 entry="VLLM_LAUNCH_TOKEN=$1" environ pid started
  [[ -n "$token" ]] || return 0
  for environ in /proc/[0-9]*/environ; do
    pid=${environ#/proc/}
    pid=${pid%/environ}
    [[ "$pid" != "$$" ]] || continue
    started=$(pid_start_time "$pid") || continue
    grep -zFxq -- "$entry" "$environ" 2>/dev/null && printf '%s %s\n' "$pid" "$started"
  done
  return 0
}

pid_is_active() {
  local state
  state=$(ps -o stat= -p "$1" 2>/dev/null) || return 1
  [[ -n "$state" && "$state" != Z* ]]
}

managed_pid_is_active() {
  local pid=$1 token=$2
  pid_is_active "$pid" || return 1
  [[ -z "$token" ]] || grep -zFxq -- "VLLM_LAUNCH_TOKEN=$token" "/proc/$pid/environ" 2>/dev/null
}

cleanup_cancelled_launch() {
  local pid_file=$1 pid token descendants remaining attempts
  if [[ -f "${pid_file}.container" ]]; then
    docker_stop_service "$pid_file"
    return $?
  fi
  [[ -f "$pid_file" ]] || return 0
  pid=$(cat "$pid_file" 2>/dev/null || true)
  token=$(cat "${pid_file}.token" 2>/dev/null || true)
  descendants=""
  if [[ "$pid" =~ ^[0-9]+$ ]] && managed_pid_is_active "$pid" "$token"; then
    descendants=$(collect_descendant_pids "$pid")
    stop_pid_tree "$pid" || true
  fi
  for ((attempts = 0; attempts < 10; attempts++)); do
    remaining=$(launch_token_pids "$token")
    [[ -n "$remaining" ]] || break
    stop_recorded_pids "$remaining" || true
    sleep 0.5
  done
  remaining=$(launch_token_pids "$token")
  stop_recorded_pids "$remaining" force || true
  stop_recorded_pids "$descendants" force || true
  if [[ "$pid" =~ ^[0-9]+$ ]] && managed_pid_is_active "$pid" "$token"; then
    stop_pid_tree "$pid" force || true
  fi
  sleep 0.5
  remaining=$(launch_token_pids "$token")
  if [[ -n "$remaining" ]] || {
    [[ "$pid" =~ ^[0-9]+$ ]] && managed_pid_is_active "$pid" "$token"
  }; then
    printf 'ERROR: Startup cancellation left managed processes running; kept %s for retry.\n' "$pid_file" >&2
    return 1
  fi
  rm -f "$pid_file" "${pid_file}.token"
}

stop_all_managed_services() {
  local pid_file failed=0
  [[ -d "$LOG_DIR" ]] || return 0
  while IFS= read -r pid_file; do
    [[ -n "$pid_file" ]] || continue
    stop_pid_file "$pid_file" || failed=1
  done < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.pid' -print 2>/dev/null | sort)
  return "$failed"
}

confirm_restart_existing() {
  local answer

  current_service_info >/dev/null || return 0
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "A managed vLLM service is already running:"
  print_running_services
  echo
  answer=$(read_line_with_esc "Restart it with the current profile/config? [y/N]: ") || return 1
  case "$answer" in
    y|Y)
      echo "Stopping existing managed service..."
      stop_all_managed_services || {
        echo "Existing service did not stop cleanly. Use item 9 to inspect/stop it."
        return 1
      }
      clear_last_service_state
      echo "Existing service stopped."
      return 0
      ;;
    *)
      echo "Restart cancelled."
      return 1
      ;;
  esac
}

show_logs() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "Recent logs:"
  echo
  mkdir -p "$LOG_DIR"
  local logs=() selected log_file
  mapfile -t logs < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.log' -printf '%T@ %f\n' 2>/dev/null | sort -nr | awk '{print $2}' | head -n 20)
  if ((${#logs[@]} == 0)); then
    echo "No logs found under $LOG_DIR."
    echo
    pause_enter
    return 0
  fi
  selected=$(menu_select "Log file" "${logs[0]}" "${logs[@]}") || return 0
  log_file="$LOG_DIR/$selected"
  clear >/dev/tty 2>/dev/null || true
  banner
  echo "Log: $log_file"
  echo
  tail -n "${LOG_TAIL_LINES:-120}" "$log_file" || true
  echo
  pause_enter
}

stop_service() {
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  mkdir -p "$LOG_DIR"
  local pid_files=() target_pids=() choices=() seen_pids=() pid_file selected pid answer cmd port served_name descendants started
  while IFS= read -r pid_file; do
    [[ -n "$pid_file" ]] || continue
    pid=$(cat "$pid_file" 2>/dev/null || true)
    if [[ -n "$pid" && -d "/proc/$pid" ]]; then
      pid_files+=("$pid_file")
      target_pids+=("$pid")
      seen_pids+=("$pid")
      choices+=("$(basename "$pid_file" .pid) pid=$pid")
    fi
  done < <(find "$LOG_DIR" -maxdepth 1 -type f -name '*.pid' -print 2>/dev/null | sort)
  while IFS= read -r pid; do
    [[ -n "$pid" && "$pid" != "$$" ]] || continue
    if ((${#seen_pids[@]} > 0)) && printf '%s\n' "${seen_pids[@]}" | grep -qx "$pid"; then
      continue
    fi
    cmd=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
    [[ "$cmd" == *"vllm.entrypoints.openai.api_server"* ]] || continue
    port=$(pid_arg_value "$pid" --port 2>/dev/null || true)
    served_name=$(pid_arg_value "$pid" --served-model-name 2>/dev/null || true)
    pid_files+=("")
    target_pids+=("$pid")
    choices+=("orphan-vllm ${served_name:-unknown} port=${port:-unknown} pid=$pid")
  done < <(pgrep -f 'vllm.entrypoints.openai.api_server' 2>/dev/null || true)
  if ((${#choices[@]} == 0)); then
    while read -r pid user comm; do
      [[ -n "$pid" && "$pid" != "$$" ]] || continue
      [[ "$user" == "$(id -un)" ]] || continue
      if [[ "$comm" != VLLM::* ]]; then
        tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q 'multiprocessing.resource_tracker' || continue
      fi
      pid_files+=("")
      target_pids+=("$pid")
      choices+=("orphan-vllm-worker ${comm:-unknown} pid=$pid")
    done < <(ps -eo pid=,user=,comm= 2>/dev/null)
  fi
  if ((${#choices[@]} == 0)); then
    echo "No running services found from pid files or vLLM process scan."
    echo
    pause_enter
    return 0
  fi
  selected=$(menu_select "Stop service" "${choices[0]}" "${choices[@]}") || return 0
  local index=-1
  for i in "${!choices[@]}"; do
    if [[ "${choices[$i]}" == "$selected" ]]; then
      index=$i
      break
    fi
  done
  (( index >= 0 )) || return 0
  pid_file="${pid_files[$index]}"
  pid="${target_pids[$index]}"
  if [[ -z "$pid" || ! -d "/proc/$pid" ]]; then
    echo "Service is no longer running."
    [[ -n "$pid_file" ]] && rm -f "$pid_file"
    pause_enter
    return 0
  fi
  answer=$(read_line_with_esc "Stop $selected? [y/N]: ") || {
    echo "Stop cancelled."
    echo
    pause_enter
    return 0
  }
  case "$answer" in
    y|Y)
      if [[ -n "$pid_file" ]]; then
        stop_pid_file "$pid_file"
      else
        # Workers can outlive the server, so record them before the first signal.
        started=$(pid_start_time "$pid") || return 0
        descendants=$(collect_descendant_pids "$pid")
        stop_pid_tree "$pid" || true
        sleep 1
        if [[ "$(pid_start_time "$pid")" == "$started" ]]; then
          stop_pid_tree "$pid" force || true
        fi
        stop_recorded_pids "$descendants" force || true
        wait_recorded_pids_stopped "$descendants" 10 || true
      fi
      sleep 1
      if ! pid_is_running "$pid"; then
        if [[ "${LAST_PID_FILE:-}" == "$pid_file" ]]; then
          clear_last_service_state
        fi
        echo "Stopped."
      else
        echo "Stop requested, but the process is still running."
      fi
      ;;
    *)
      echo "Stop cancelled."
      ;;
  esac
  echo
  pause_enter
}

model_family_from_config() {
  local dir=${1:-}
  [[ -n "$dir" && -d "$dir" ]] || return 1
  local detected=""
  detected=$(python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --dir "$dir" --field family 2>/dev/null || true)
  [[ -n "$detected" ]] || return 1
  printf '%s\n' "$detected"
}

guess_model_family() {
  local dir=${1:-}
  local detected=""
  [[ -n "$dir" ]] || { echo qwen; return 0; }
  detected=$(python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --dir "$dir" --field family 2>/dev/null || true)
  if [[ -n "$detected" ]]; then
    printf '%s\n' "$detected"
  else
    echo qwen
  fi
}

guess_quantization() {
  local dir=${1:-}
  local detected=""
  if [[ -n "$dir" ]]; then
    detected=$(python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --dir "$dir" --field quantization 2>/dev/null || true)
  fi
  if [[ "$detected" == "__no_guess__" ]]; then
    return 0
  elif [[ -n "$detected" ]]; then
    printf '%s\n' "$detected"
    return 0
  fi
  local dir_l=${dir,,}
  if [[ "$dir_l" == *fp8* ]]; then
    echo fp8
  elif [[ "$dir_l" == *gptq* ]]; then
    echo gptq_marlin
  elif [[ "$dir_l" == *awq* ]]; then
    echo awq_marlin
  elif [[ "$dir_l" == *quark* ]]; then
    echo quark
  else
    echo ""
  fi
}

guess_model_variant() {
  local dir=${1:-${MODEL_DIR:-}}
  [[ -n "$dir" ]] || return 0
  python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --dir "$dir" --field variant 2>/dev/null || true
}

profile_path_metadata_hints() {
  local file=${1:-}
  [[ -n "$file" && -f "$file" ]] || return 0
  local rel="" abs profile_abs
  case "$file" in
    "$PROFILE_DIR"/*)
      rel=${file#"$PROFILE_DIR"/}
      ;;
    *)
      abs=$(realpath -m -- "$file" 2>/dev/null || printf '%s' "$file")
      profile_abs=$(realpath -m -- "$PROFILE_DIR" 2>/dev/null || printf '%s' "$PROFILE_DIR")
      if [[ "$abs" == "$profile_abs"/* ]]; then
        rel=${abs#"$profile_abs"/}
      fi
      ;;
  esac
  [[ -n "$rel" ]] || return 0
  python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --profile-relative "$rel" 2>/dev/null || true
}

apply_profile_path_metadata_hints() {
  local file=${1:-}
  local line key value
  while IFS= read -r line; do
    [[ "$line" == *=* ]] || continue
    key=${line%%=*}
    value=${line#*=}
    case "$key" in
      MODEL_FAMILY|MODEL_VARIANT|QUANTIZATION) ;;
      *) continue ;;
    esac
    [[ -n "$value" ]] || continue
    config_key_has_override "$key" && continue
    [[ -n "${!key:-}" ]] && continue
    printf -v "$key" '%s' "$value"
    export "$key"
    if [[ "$key" == QUANTIZATION ]]; then
      QUANTIZATION_USER_SELECTED=0
    fi
  done < <(profile_path_metadata_hints "$file")
}

# Resolve checkpoint metadata from the selected MODEL_DIR. Explicit CLI/env
# overrides always win. Profile metadata is only a legacy fallback for unknown
# checkpoints; a mismatch must never reject a route that can actually start.
resolve_model_metadata() {
  local dir=${MODEL_DIR:-}
  [[ -n "$dir" && -d "$dir" ]] || return 0
  local detected_family="" detected_quant="" detected_variant="" has_metadata=0
  local gguf_route_variant_hint=0 gguf_route_quant_hint=0 qwen4_gguf_route=0
  [[ "${MODEL_VARIANT:-}" == flash-next-gguf ]] && gguf_route_variant_hint=1
  [[ "${QUANTIZATION:-}" == gguf ]] && gguf_route_quant_hint=1
  if [[ -f "$dir/config.json" || -f "$dir/params.json" || -f "$dir/hf_quant_config.json" ]] ||
     compgen -G "$dir/*.gguf" >/dev/null; then
    has_metadata=1
  fi
  detected_family=$(python3 "$MANAGER_ROOT/tools/launcher_model_metadata.py" --dir "$dir" --field family-authoritative 2>/dev/null || true)
  if ! config_key_has_override MODEL_FAMILY; then
    if [[ -n "$detected_family" ]]; then
      MODEL_FAMILY=$detected_family
      export MODEL_FAMILY
    fi
  fi
  if [[ -z "${MODEL_FAMILY:-}" ]]; then
    detected_family=$(guess_model_family "$dir")
    if [[ -n "$detected_family" ]]; then
      MODEL_FAMILY=$detected_family
      export MODEL_FAMILY
    fi
  fi
  if [[ "${MODEL_FAMILY:-}" == qwen4 ]] &&
     { [[ -n "${GGUF_FILE:-}" ]] || (( gguf_route_variant_hint || gguf_route_quant_hint )); }; then
    # Flash Next GGUF uses a base config/tokenizer directory for MODEL_DIR and
    # keeps the actual GGUF shard in GGUF_FILE. The base config carries no
    # weight metadata, so preserve the GGUF route hint from the profile.
    qwen4_gguf_route=1
  fi

  if ! config_key_has_override QUANTIZATION; then
    detected_quant=$(guess_quantization "$dir")
    if (( qwen4_gguf_route )) && [[ -z "$detected_quant" ]]; then
      detected_quant=gguf
    fi
    if [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
      # The DeepSeek loader selects its checkpoint quantization itself. A
      # legacy profile value must not block startup.
      QUANTIZATION=none
      detected_quant=""
    elif [[ -z "$detected_quant" && "${MODEL_FAMILY:-}" == inkling2 ]]; then
      detected_quant=inkling2
    elif [[ -z "$detected_quant" && "${MODEL_FAMILY:-}" == muse_glimmer ]]; then
      case "${dir,,}" in
        *fractional_q4*|*int4*) detected_quant=fractional_q4 ;;
        *humming*|*int8*) detected_quant=humming ;;
      esac
    fi
    if [[ -n "$detected_quant" ]]; then
      QUANTIZATION=$detected_quant
      QUANTIZATION_USER_SELECTED=0
      export QUANTIZATION
    elif (( has_metadata )) && [[ "${MODEL_FAMILY:-}" != deepseek_v41 ]]; then
      # An explicit checkpoint config with no recognized quantization label
      # must not inherit stale legacy profile metadata; let vLLM auto-detect.
      QUANTIZATION=""
      QUANTIZATION_USER_SELECTED=0
      export QUANTIZATION
    fi
  fi

  if ! config_key_has_override MODEL_VARIANT; then
    detected_variant=$(guess_model_variant "$dir")
    if (( qwen4_gguf_route )) && [[ -z "$detected_variant" ]]; then
      detected_variant=flash-next-gguf
    fi
    if [[ -n "$detected_variant" ]]; then
      MODEL_VARIANT=$detected_variant
      export MODEL_VARIANT
    elif (( has_metadata )); then
      MODEL_VARIANT=""
      export MODEL_VARIANT
    fi
  fi
  return 0
}

refresh_quantization_after_model_select() {
  local detected
  # Humming is an explicit runtime opt-in. Do not let config auto-detection
  # replace a user-selected quantization backend when changing target models.
  if [[ "${QUANTIZATION:-}" == humming ]] &&
     { config_key_has_override QUANTIZATION ||
       [[ "${QUANTIZATION_USER_SELECTED:-0}" == 1 ]]; }; then
    return 0
  fi
  detected=$(guess_quantization "${MODEL_DIR:-}")
  if [[ -z "$detected" ]]; then
    case "${MODEL_FAMILY:-}" in
      inkling2) detected=inkling2 ;;
      muse_glimmer)
        case "${MODEL_DIR,,}" in
          *fractional_q4*|*int4*) detected=fractional_q4 ;;
          *humming*|*int8*) detected=humming ;;
        esac
        ;;
    esac
  fi
  QUANTIZATION=$detected
  QUANTIZATION_USER_SELECTED=0
  local detected_variant
  detected_variant=$(guess_model_variant "${MODEL_DIR:-}")
  if [[ -n "$detected_variant" ]]; then
    MODEL_VARIANT=$detected_variant
    export MODEL_VARIANT
  elif [[ -n "${MODEL_DIR:-}" && -d "$MODEL_DIR" ]] &&
       { [[ -f "$MODEL_DIR/config.json" || -f "$MODEL_DIR/params.json" || -f "$MODEL_DIR/hf_quant_config.json" ]] ||
         compgen -G "$MODEL_DIR/*.gguf" >/dev/null; }; then
    MODEL_VARIANT=""
    export MODEL_VARIANT
  fi
}

guess_precision_scheme() {
  local dir=${1:-${MODEL_DIR:-}}
  local quantization=${2:-${QUANTIZATION:-$(guess_quantization "$dir")}}
  if [[ ( "$quantization" == compressed-tensors || "$quantization" == humming || "$quantization" == sm75_wint8 ) && -r "$dir/config.json" ]] &&
     python3 - "$dir/config.json" <<'PY_PRECISION'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as stream:
        config = json.load(stream)
except (OSError, ValueError):
    raise SystemExit(1)

text_config = config.get("text_config") or {}
quant = config.get("quantization_config") or text_config.get("quantization_config") or {}
groups = (quant.get("config_groups") or {}).values()

def is_int8(spec):
    return bool(spec and spec.get("num_bits") == 8 and spec.get("type") == "int")

raise SystemExit(not (quant.get("format") == "int-quantized" and groups and all(
    is_int8(group.get("weights")) and is_int8(group.get("input_activations"))
    for group in groups
)))
PY_PRECISION
  then
    echo W8A8
    return 0
  fi
  dir=${dir,,}

  if [[ "$dir" == *w8a8* || "$quantization" == "quark" ]]; then
    echo W8A8
  elif [[ "$dir" == *nvfp4* || "$dir" == *mxfp4* ]]; then
    echo W4A16
  elif [[ "$dir" == *fp8* || "$quantization" == "fp8" ]]; then
    echo W8A16
  elif [[ "$dir" == *w8a16* || "$dir" == *int8* ]]; then
    echo W8A16
  elif [[ "$dir" == *w4a16* || "$dir" == *int4* || "$dir" == *4bit* || "$dir" == *awq* ]]; then
    echo W4A16
  elif [[ "$quantization" == "awq_marlin" || "$quantization" == "gptq_marlin" ]]; then
    echo W4A16
  else
    echo auto
  fi
}

default_context_tokens() {
  local quantization=${QUANTIZATION:-$(guess_quantization "${MODEL_DIR:-}")}
  if [[ "$quantization" == "fp8" ]]; then
    echo 102400
  elif [[ "$quantization" == "quark" ]]; then
    echo 8192
  else
    echo 131072
  fi
}

default_gpu_util() {
  local quantization=${QUANTIZATION:-$(guess_quantization "${MODEL_DIR:-}")}
  if [[ "$quantization" == "fp8" ]]; then
    echo 0.92
  else
    echo 0.90
  fi
}

set_derived_default() {
  local key=$1
  local value=$2
  # Set a mode-derived default. Explicit CLI/--set/user overrides win. Values
  # previously computed from another MODE are cleared by
  # mode_clear_derived_values; exported-env values are dropped by
  # register_env_config_overrides and never count as user intent.
  mode_override_honored "$key" && return 0
  if [[ -n "${!key+x}" && -n "${!key}" ]]; then
    return 0
  fi
  printf -v "$key" '%s' "$value"
  export "$key"
}

mode_set_forced() {
  # Unconditionally assign a mode-derived policy value (used by safe mode and
  # mode-owned resets). Warns when an explicit user value is overridden.
  local key=$1 value=$2 reason=${3:-mode policy}
  local previous=${!key:-}
  if config_key_has_explicit_value "$key" && [[ "$previous" != "$value" ]]; then
    echo "WARNING: MODE=${MODE:-fast}: explicit ${key}=${previous} conflicts with ${reason}; forcing ${key}=${value}." >&2
  fi
  printf -v "$key" '%s' "$value"
  export "$key"
}

mode_key_is_unset() {
  [[ -z "${!1+x}" || -z "${!1}" ]]
}

safe_mode_banner_lines() {
  cat <<'EOF'
===============================================================
 SAFETY DIAGNOSTICS — DIAGNOSTIC / QUALITY ORACLE ONLY — NOT FOR PRODUCTION
 Forced: ENFORCE_EAGER=1, KV_CACHE_DTYPE=float16, SPECULATIVE_METHOD=none,
         SPECULATIVE_TOKENS=0, no compilation config, no quantized KV,
         no prefix cache / disk KV, no steering, no tuned/custom kernels,
         no DFlash2 / DSpine2, non-looped DCP2 -> DCP1 oracle. Local binding only.
===============================================================
EOF
}

# True when SAFETY_DIAGNOSTICS=1 was selected directly (CLI/--set/env or
# legacy --mode safe), not merely left on by a profile/state or a previous run.
runtime_policy_safe_is_explicit() {
  [[ "${SAFETY_DIAGNOSTICS:-}" == 1 ]] || return 1
  runtime_policy_cli_set SAFETY_DIAGNOSTICS && return 0
  runtime_policy_cli_set MODE && return 0
  [[ "${SAFETY_DIAGNOSTICS_SOURCE:-}" == env ]] && return 0
  [[ "${MODE:-}" == safe || "${MODE:-}" == stable ]] && return 0
  return 1
}

# Keep the Qwen4 WMMA decode indexer coupled to the Qwen4 SM75 tuning preset:
# - Enabling WMMA automatically sets QWEN4_SM75_TUNING=1. An explicit CLI/env
#   WMMA=1 also overrides a tuning=0 value coming only from a profile/state.
# - Disabling tuning (QWEN4_SM75_TUNING=0) always disables WMMA. If both are
#   explicitly set to those conflicting values, tuning stays off and WMMA is
#   cleared with a warning.
# Only Qwen4 MoE routes use this dependency; non-Qwen4 invalid WMMA=1 values
# must still fail with the model-family error in build_args.
apply_qwen4_wmma_dependency() {
  [[ "${MODEL_FAMILY:-}" == qwen4_moe ]] || return 0
  local tuning=${QWEN4_SM75_TUNING:-auto}
  local wmma=${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}
  local tuning_src=${CONFIG_OVERRIDE_SOURCE[QWEN4_SM75_TUNING]:-}
  local wmma_src=${CONFIG_OVERRIDE_SOURCE[QWEN4_QSA_INDEXER_DECODE_WMMA]:-}
  [[ "$wmma" == 1 ]] || return 0
  if [[ "$tuning" == 0 ]]; then
    if [[ ( "$wmma_src" == cli || "$wmma_src" == env ) &&
          "$tuning_src" != cli && "$tuning_src" != env ]]; then
      QWEN4_SM75_TUNING=1
    else
      QWEN4_QSA_INDEXER_DECODE_WMMA=0
      echo "WARNING: QWEN4_SM75_TUNING=0 disables QWEN4_QSA_INDEXER_DECODE_WMMA." >&2
    fi
  elif [[ "$tuning" == auto ]]; then
    qwen4_sm75_route_eligibility || true
    if [[ "${QWEN4_SM75_TUNING_ELIGIBLE:-0}" == 1 ]]; then
      QWEN4_SM75_TUNING=1
    else
      QWEN4_QSA_INDEXER_DECODE_WMMA=0
      echo "WARNING: route is not Qwen4 SM75-tuning eligible; disabling QWEN4_QSA_INDEXER_DECODE_WMMA and keeping Triton fallback." >&2
    fi
  fi
  return 0
}

apply_runtime_policy_safe() {
  # Non-bypassable SAFETY_DIAGNOSTICS=1 enforcement. Explicit hard conflicts
  # (precision, KV, graph compilation, spec route, tuned kernels) fail fast;
  # soft runtime knobs are forced off with a clear warning. The legacy
  # --mode safe preset keeps the historical force-with-warning behavior for
  # compatibility; an explicit SAFETY_DIAGNOSTICS=1 is strict (only for
  # directly supplied conflicts).
  local conflicts=() hard=()
  [[ "${SAFETY_DIAGNOSTICS:-0}" == 1 ]] || return 0
  local strict=${SAFETY_DIAGNOSTICS_STRICT:-1}
  runtime_policy_safe_is_explicit || strict=0
  local legacy_preset=0
  if [[ "${MODE:-}" == safe || "${MODE:-}" == stable ]] || [[ "${LEGACY_MODE_VALUE:-}" == safe ]]; then
    legacy_preset=1
    # Legacy --mode safe / MODE=safe compatibility: force-with-warning instead
    # of failing fast on conflicts.
    strict=0
  fi

  if [[ "${ENFORCE_EAGER:-}" != 1 ]]; then
    conflicts+=("ENFORCE_EAGER=${ENFORCE_EAGER:-unset}->1")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && -n "${CONFIG_OVERRIDE_SOURCE[ENFORCE_EAGER]:-}" && "${CONFIG_OVERRIDE_SOURCE[ENFORCE_EAGER]}" != env ]]; then
      hard+=("ENFORCE_EAGER=${ENFORCE_EAGER:-} conflicts with SAFETY_DIAGNOSTICS=1 (requires eager/no graph)")
    fi
  fi
  if [[ "${GRAPH_POLICY:-}" != eager ]]; then
    conflicts+=("GRAPH_POLICY=${GRAPH_POLICY:-auto}->eager")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && "$legacy_preset" != 1 && ( -n "${CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]:-}" || "${GRAPH_POLICY_SOURCE:-}" == env ) && "${GRAPH_POLICY:-}" != auto && "${GRAPH_POLICY:-}" != eager ]]; then
      # auto is the default (safe forces eager); only an explicit non-eager
      # graph policy conflicts.
      hard+=("GRAPH_POLICY=${GRAPH_POLICY:-} conflicts with SAFETY_DIAGNOSTICS=1 (requires eager)")
    fi
  fi
  mode_set_forced ENFORCE_EAGER 1 "safety diagnostics (eager oracle)"
  mode_set_forced GRAPH_POLICY eager "safety diagnostics (no graphs)"

  KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-}
  if [[ -n "${KV_CACHE_DTYPE:-}" && "${KV_CACHE_DTYPE}" != float16 ]]; then
    conflicts+=("KV_CACHE_DTYPE=$KV_CACHE_DTYPE->float16")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && ( -n "${CONFIG_OVERRIDE_SOURCE[KV_CACHE_DTYPE]:-}" || "${KV_CACHE_DTYPE_SOURCE:-}" == env ) ]]; then
      hard+=("KV_CACHE_DTYPE=$KV_CACHE_DTYPE conflicts with SAFETY_DIAGNOSTICS=1 (only FP16 KV is allowed)")
    fi
  fi
  mode_set_forced KV_CACHE_DTYPE float16 "safety diagnostics (FP16 KV oracle)"
  export KV_CACHE_DTYPE
  unset VLLM_KV_CACHE_LAYOUT || true
  if [[ "${DECODE_CONTEXT_PARALLEL_SIZE:-}" == 2 && "${QWEN4_LOOP:-0}" != 1 ]]; then
    # Safety diagnostics force SPECULATIVE_METHOD=none; non-looped Qwen4 DCP2
    # requires DFlash2. Fall back to the DCP1 oracle and keep the warning
    # explicit rather than advertising DCP2 capacity for the oracle run.
    conflicts+=("DECODE_CONTEXT_PARALLEL_SIZE=2->unset (safety diagnostics use DCP1 oracle)")
    unset DECODE_CONTEXT_PARALLEL_SIZE || true
  fi

  local method
  method=$(effective_speculative_method)
  local explicit_spec_tokens=0
  if config_key_has_explicit_value SPECULATIVE_TOKENS &&
     [[ "${SPECULATIVE_TOKENS:-0}" != 0 ]]; then
    explicit_spec_tokens=1
  fi
  if [[ -n "$method" && "$method" != none ]]; then
    conflicts+=("SPECULATIVE_METHOD=$method->none")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 &&
          ( -n "${CONFIG_OVERRIDE_SOURCE[SPECULATIVE_METHOD]:-}" ||
            "${SPECULATIVE_METHOD_SOURCE:-}" == env ) ]]; then
      hard+=("SPECULATIVE_METHOD=$method conflicts with SAFETY_DIAGNOSTICS=1 (no speculative decoding)")
    fi
  fi
  if [[ "$strict" == 1 && "$legacy_preset" != 1 && "$explicit_spec_tokens" == 1 ]]; then
    hard+=("SPECULATIVE_TOKENS=${SPECULATIVE_TOKENS:-} conflicts with SAFETY_DIAGNOSTICS=1 (no speculative decoding)")
  fi
  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    conflicts+=("SPECULATIVE_CONFIG->disabled")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 ]]; then
      hard+=("SPECULATIVE_CONFIG conflicts with SAFETY_DIAGNOSTICS=1 (no speculative decoding)")
    fi
    unset SPECULATIVE_CONFIG || true
  fi
  if [[ -n "${SPECULATIVE_MODEL:-}" ]]; then
    conflicts+=("SPECULATIVE_MODEL->cleared")
    unset SPECULATIVE_MODEL || true
  fi
  mode_set_forced SPECULATIVE_METHOD none "safety diagnostics (autoregressive oracle)"
  mode_set_forced SPECULATIVE_TOKENS 0 "safety diagnostics (autoregressive oracle)"
  [[ -n "${MTP_K:-}" && "${MTP_K}" != 0 ]] && conflicts+=("MTP_K=$MTP_K->0")
  MTP_K=0
  export MTP_K
  unset SPECULATIVE_ATTENTION_BACKEND SPECULATIVE_KV_CACHE_DTYPE SPECULATIVE_DRAFT_TP_SIZE \
    SPECULATIVE_MAX_MODEL_LEN SPECULATIVE_DRAFT_SAMPLE_METHOD \
    SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION \
    PER_REQUEST_SPEC_DECODE_METRICS || true
  if [[ "${QWEN4_SM75_TUNING:-auto}" != 0 ]]; then
    conflicts+=("QWEN4_SM75_TUNING=${QWEN4_SM75_TUNING:-auto}->off")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && "${QWEN4_SM75_TUNING:-auto}" == 1 ]]; then
      hard+=("QWEN4_SM75_TUNING=1 conflicts with SAFETY_DIAGNOSTICS=1 (no tuned/custom kernels)")
    fi
  fi
  mode_set_forced QWEN4_SM75_TUNING 0 "safety diagnostics (no tuned/custom kernels)"
  if [[ "${QWEN4_HC_SP:-auto}" != 0 ]]; then
    conflicts+=("QWEN4_HC_SP=${QWEN4_HC_SP:-auto}->off")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && "${QWEN4_HC_SP:-auto}" == 1 ]]; then
      hard+=("QWEN4_HC_SP=1 conflicts with SAFETY_DIAGNOSTICS=1 (no tuned kernels)")
    fi
  fi
  mode_set_forced QWEN4_HC_SP 0 "safety diagnostics (no tuned kernels)"
  if [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" != 0 ]]; then
    conflicts+=("QWEN4_QSA_INDEXER_DECODE_WMMA=${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}->off")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
      hard+=("QWEN4_QSA_INDEXER_DECODE_WMMA=1 conflicts with SAFETY_DIAGNOSTICS=1 (no tuned/custom kernels)")
    fi
  fi
  mode_set_forced QWEN4_QSA_INDEXER_DECODE_WMMA 0 "safety diagnostics (no tuned/custom kernels)"
  QWEN4_SM75_TUNING_RESOLVED=0
  # Runtime env flags are forwarded verbatim by tools/docker_runtime.sh. Force
  # the Qwen4 SM75 tuning switches off even when a parent shell still exports
  # them, so the safety oracle cannot inherit a tuned kernel path.
  local sm75_env
  for sm75_env in VLLM_QWEN4_SM75_TUNING VLLM_SM75_QSA_ATTN_CUDA \
      VLLM_SM75_QSA_INDEXER_CUBLAS VLLM_SM75_QSA_INDEXER_DECODE_WMMA \
      VLLM_QWEN4_SM75_FUSED_FRAGMENTS \
      VLLM_QWEN4_SM75_STRIDED_GDN_VERIFY; do
    if [[ -n "${!sm75_env:-}" && "${!sm75_env}" != 0 ]]; then
      conflicts+=("${sm75_env}=${!sm75_env}->0")
    fi
    export "${sm75_env}=0"
  done
  for sm75_env in VLLM_QWEN4_SM75_GDN_WARPS VLLM_SM75_KV_SCALE_FILE \
      VLLM_SM75_KV_SCALE_EXPECT_LAYERS VLLM_SM75_KV_CALIBRATE_OUT; do
    if [[ -n "${!sm75_env:-}" ]]; then
      conflicts+=("${sm75_env}=${!sm75_env}->unset")
      unset "$sm75_env" || true
    fi
  done

  if [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
    conflicts+=("COMPILATION_CONFIG_JSON->disabled")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 ]]; then
      hard+=("COMPILATION_CONFIG_JSON conflicts with SAFETY_DIAGNOSTICS=1 (graphs/compilation are disabled)")
    fi
    unset COMPILATION_CONFIG_JSON || true
  fi
  if [[ -n "${OPTIMIZATION_LEVEL:-}" ]]; then
    conflicts+=("OPTIMIZATION_LEVEL=$OPTIMIZATION_LEVEL->disabled")
    unset OPTIMIZATION_LEVEL || true
  fi
  if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
    conflicts+=("KV_DISK_CACHE_DIR=$KV_DISK_CACHE_DIR->disabled")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 ]]; then
      hard+=("KV_DISK_CACHE_DIR conflicts with SAFETY_DIAGNOSTICS=1 (no disk prefix cache)")
    fi
    unset KV_DISK_CACHE_DIR KV_DISK_CPU_BYTES KV_DISK_CACHE_SCOPE KV_DISK_CACHE_RATIO KV_DISK_CACHE_MIN_TOKENS || true
  fi
  if [[ "$(normalize_bool "${DISABLE_PREFIX_CACHING:-0}")" != 1 || "${ENABLE_PREFIX_CACHING:-}" != 0 ]]; then
    conflicts+=("prefix-caching->disabled")
  fi
  mode_set_forced DISABLE_PREFIX_CACHING 1 "safety diagnostics (no prefix cache)"
  mode_set_forced ENABLE_PREFIX_CACHING 0 "safety diagnostics (no prefix cache)"
  if [[ -n "${ACTIVATION_STEERING:-}${ACTIVATION_STEERING_VECTORS:-}${ACTIVATION_STEERING_CAPTURE:-}${VLLM_ACTIVATION_STEERING_VECTORS:-}${VLLM_ACTIVATION_STEERING_CAPTURE:-}" ]]; then
    conflicts+=("ACTIVATION_STEERING->disabled")
    if [[ "$strict" == 1 && "$legacy_preset" != 1 && ( -n "${CONFIG_OVERRIDE_SOURCE[ACTIVATION_STEERING]:-}" || "${ACTIVATION_STEERING_SOURCE:-}" == env ) ]]; then
      hard+=("ACTIVATION_STEERING conflicts with SAFETY_DIAGNOSTICS=1 (no steering)")
    fi
  fi
  mode_set_forced ACTIVATION_STEERING 0 "safety diagnostics (no steering)"
  unset ACTIVATION_STEERING_VECTORS ACTIVATION_STEERING_CAPTURE \
    VLLM_ACTIVATION_STEERING_VECTORS VLLM_ACTIVATION_STEERING_CAPTURE || true

  if is_dspine2_route || { [[ "${SPECULATIVE_MODEL:-}" == *DSpine2* || "${SPECULATIVE_MODEL:-}" == *DFlash* ]]; }; then
    conflicts+=("DFlash2/DSpine2 route->disabled")
  fi
  unset SPECULATIVE_MODEL || true

  if [[ "${SERVICE_SCOPE:-local}" == lan || "${SERVICE_SCOPE:-local}" == 0.0.0.0 ]]; then
    conflicts+=("SERVICE_SCOPE=$SERVICE_SCOPE->local")
  fi
  mode_set_forced SERVICE_SCOPE local "safety diagnostics (local diagnostics only)"

  if [[ "${CUSTOM_ALL_REDUCE_MODE:-}" == auto || ( -z "${CUSTOM_ALL_REDUCE_MODE:-}" && "${DISABLE_CUSTOM_ALL_REDUCE:-0}" != 1 ) ]]; then
    conflicts+=("custom-all-reduce->disabled")
  fi
  mode_set_forced CUSTOM_ALL_REDUCE_MODE off "safety diagnostics (no custom all-reduce)"
  unset DISABLE_CUSTOM_ALL_REDUCE DISABLE_HYBRID_KV_CACHE_MANAGER ALLOW_KV_OVERSUBSCRIPTION \
    PER_REQUEST_SPEC_DECODE_METRICS || true

  if [[ "${#hard[@]}" -gt 0 ]]; then
    local item
    for item in "${hard[@]}"; do
      echo "ERROR: SAFETY_DIAGNOSTICS=1: $item" >&2
    done
    return 1
  fi
  if [[ "${#conflicts[@]}" -gt 0 ]]; then
    SAFE_MODE_CONFLICTS="${conflicts[*]}"
    echo "WARNING: SAFETY_DIAGNOSTICS=1 overrides conflicting settings: ${conflicts[*]}" >&2
  fi
  SAFE_MODE_ENFORCED=1
  [[ "${ENFORCE_EAGER}" == 1 && "${KV_CACHE_DTYPE}" == float16 &&
     "${SPECULATIVE_METHOD}" == none && "${SPECULATIVE_TOKENS}" == 0 &&
     "${GRAPH_POLICY}" == eager ]] || {
    echo "ERROR: SAFETY_DIAGNOSTICS=1 enforcement failed (internal invariant)." >&2
    return 1
  }
}

# Backward-compatible alias for callers/tests.
apply_mode_strict_safe() {
  apply_runtime_policy_safe
}

apply_runtime_policy() {
  # Resolve legacy MODE preset first (only fills still-unset axes), then
  # normalize/validate explicit fields, then apply derived values. SAFETY
  # hard gate wins over every other axis.
  local stale_mode=${MODE:-}
  if [[ -n "$stale_mode" ]]; then
    runtime_policy_apply_legacy_mode "$stale_mode" "MODE" || return 1
    unset MODE || true
  fi
  # Legacy allowlist migration (hc_sp_tp2pp2 -> QWEN4_HC_SP=1; others error).
  migrate_legacy_aggressive_allowlist || return 1

  # Explicit fields, defaulted now that any legacy preset has been applied.
  # Record whether each value arrived directly from env/CLI so the safety gate
  # can distinguish explicit conflicts from leftovers/defaults.
  # Source marker: the last CONFIG_OVERRIDE_SOURCE (cli/--set/env), or
  # "preset" for values installed by a legacy preset / profile / state, or
  # empty for defaults. This is only used for strict safety diagnostics
  # fail-fast decisions; it does not affect the values themselves.
  if [[ -z "${SAFETY_DIAGNOSTICS_SOURCE:-}" ]]; then
    if [[ -n "${CONFIG_OVERRIDE_SOURCE[SAFETY_DIAGNOSTICS]:-}" ]]; then
      SAFETY_DIAGNOSTICS_SOURCE=${CONFIG_OVERRIDE_SOURCE[SAFETY_DIAGNOSTICS]}
    elif [[ -n "${SAFETY_DIAGNOSTICS:-}" || -n "${CONFIG_OVERRIDE_SOURCE[MODE]:-}" || -n "${LEGACY_MODE_SOURCE:-}" ]]; then
      SAFETY_DIAGNOSTICS_SOURCE=preset
    fi
  fi
  if [[ -z "${GRAPH_POLICY_SOURCE:-}" ]]; then
    if [[ -n "${CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]:-}" ]]; then
      GRAPH_POLICY_SOURCE=${CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]}
    elif [[ -n "${GRAPH_POLICY:-}" || -n "${CONFIG_OVERRIDE_SOURCE[MODE]:-}" || -n "${LEGACY_MODE_SOURCE:-}" ]]; then
      GRAPH_POLICY_SOURCE=preset
    fi
  fi
  if [[ -z "${KV_CACHE_DTYPE_SOURCE:-}" ]]; then
    if [[ -n "${CONFIG_OVERRIDE_SOURCE[KV_CACHE_DTYPE]:-}" ]]; then
      KV_CACHE_DTYPE_SOURCE=${CONFIG_OVERRIDE_SOURCE[KV_CACHE_DTYPE]}
    fi
  fi
  if [[ -z "${SPECULATIVE_METHOD_SOURCE:-}" ]]; then
    if [[ -n "${CONFIG_OVERRIDE_SOURCE[SPECULATIVE_METHOD]:-}" ]]; then
      SPECULATIVE_METHOD_SOURCE=${CONFIG_OVERRIDE_SOURCE[SPECULATIVE_METHOD]}
    fi
  fi
  if [[ -z "${ACTIVATION_STEERING_SOURCE:-}" ]]; then
    if [[ -n "${CONFIG_OVERRIDE_SOURCE[ACTIVATION_STEERING]:-}" ]]; then
      ACTIVATION_STEERING_SOURCE=${CONFIG_OVERRIDE_SOURCE[ACTIVATION_STEERING]}
    fi
  fi
  if [[ -n "${CONFIG_OVERRIDE_SOURCE[LIVE_METRICS]:-}" && "${CONFIG_OVERRIDE_SOURCE[LIVE_METRICS]}" != preset ]]; then
    LIVE_METRICS_EXPLICIT=1
  fi
  LIVE_METRICS=${LIVE_METRICS:-1}
  SAFETY_DIAGNOSTICS=${SAFETY_DIAGNOSTICS:-0}
  GRAPH_POLICY=${GRAPH_POLICY:-auto}
  QWEN4_SM75_TUNING=${QWEN4_SM75_TUNING:-auto}
  QWEN4_HC_SP=${QWEN4_HC_SP:-auto}
  QWEN4_QSA_INDEXER_DECODE_WMMA=${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}
  QWEN4_SM75_DEFAULT_KV_SCALES=${QWEN4_SM75_DEFAULT_KV_SCALES:-1}
  LIVE_METRICS=${LIVE_METRICS:-1}
  if [[ "${EFFECTIVE_ARCH_MODE:-sm75_native}" == "mainline_compat" ]]; then
    QWEN4_SM75_TUNING=0
    QWEN4_HC_SP=0
    QWEN4_QSA_INDEXER_DECODE_WMMA=0
    QWEN4_SM75_DEFAULT_KV_SCALES=0
  fi
  export SAFETY_DIAGNOSTICS GRAPH_POLICY QWEN4_SM75_TUNING QWEN4_HC_SP \
    QWEN4_QSA_INDEXER_DECODE_WMMA QWEN4_SM75_DEFAULT_KV_SCALES LIVE_METRICS

  validate_runtime_policy_fields || return 1

  # Derived values are always recomputed from the axes; exported env/state
  # values for derived keys never stick. Preserve only the legacy
  # DISABLE_LOG_STATS value that came from exported env or explicit override.
  local legacy_disable_log_stats=""
  if [[ -n "${DISABLE_LOG_STATS_LEGACY_ENV+x}" ]]; then
    legacy_disable_log_stats=${DISABLE_LOG_STATS_LEGACY_ENV:-}
  elif runtime_policy_cli_set DISABLE_LOG_STATS || { [[ -n "${CONFIG_OVERRIDE_SOURCE[DISABLE_LOG_STATS]:-}" ]] && [[ "${CONFIG_OVERRIDE_SOURCE[DISABLE_LOG_STATS]}" != preset ]]; }; then
    legacy_disable_log_stats=${DISABLE_LOG_STATS:-}
  fi
  mode_clear_derived_values
  # Re-apply the WMMA/tuning dependency after derived-value cleanup: tuning is
  # also a mode-derived key, so a prerequisite promoted from WMMA defaults must
  # not be dropped by mode_clear_derived_values.
  apply_qwen4_wmma_dependency
  export QWEN4_SM75_TUNING QWEN4_QSA_INDEXER_DECODE_WMMA

  # LIVE_METRICS canonical; legacy DISABLE_LOG_STATS is read-only compatibility.
  # A stale DISABLE_LOG_STATS value (e.g. exported env after an explicit
  # LIVE_METRICS=1 in the same process) must not conflict with the explicit
  # canonical field; an actually-exported legacy value is detected via
  # DISABLE_LOG_STATS_LEGACY_EXPLICIT.
  # Keep the default in a differently named variable: LIVE_METRICS may be
  # re-exported/defaulted above, and DISABLE_LOG_STATS is intentionally only
  # the legacy input until this block recomputes it.
  local live_metrics_canonical=$LIVE_METRICS
  local legacy_value=${legacy_disable_log_stats:-}
  # DISABLE_LOG_STATS may be inherited in the shell environment but shadowed
  # by a local/exported assignment in the calling script (bash then reads the
  # shell variable, not the imported value). Only treat it as a user override
  # when it was actually registered as an env/CLI override.
  local legacy_source=${CONFIG_OVERRIDE_SOURCE[DISABLE_LOG_STATS]:-}
  local has_legacy=0
  if [[ -n "${DISABLE_LOG_STATS_LEGACY_ENV+x}" ]]; then
    has_legacy=1
  elif [[ -n "${legacy_value:-}" ]] && [[ "$legacy_source" == cli || "$legacy_source" == env ]]; then
    has_legacy=1
  fi
  if (( has_legacy == 1 )); then
    DISABLE_LOG_STATS=${legacy_value:-}
    local legacy_disabled
    legacy_disabled=$(normalize_bool "$DISABLE_LOG_STATS" 2>/dev/null || true)
    if [[ -z "$legacy_disabled" ]]; then
      echo "ERROR: DISABLE_LOG_STATS must be 0 or 1 (got $DISABLE_LOG_STATS); prefer LIVE_METRICS=0|1." >&2
      return 1
    fi
    local from_legacy=$(( legacy_disabled == 1 ? 0 : 1 ))
    if [[ -n "${LIVE_METRICS_EXPLICIT:-}" ]]; then
      local explicit_live
      explicit_live=$(normalize_bool "$LIVE_METRICS" 2>/dev/null || true)
      if [[ "$explicit_live" != "$from_legacy" ]]; then
        echo "ERROR: LIVE_METRICS=$LIVE_METRICS conflicts with legacy DISABLE_LOG_STATS=$DISABLE_LOG_STATS (LIVE_METRICS=1 - DISABLE_LOG_STATS=0 -$from_legacy)." >&2
        return 1
      fi
    else
      echo "WARNING: DISABLE_LOG_STATS=$DISABLE_LOG_STATS is deprecated; use LIVE_METRICS=$from_legacy." >&2
      live_metrics_canonical=$from_legacy
    fi
  fi
  if [[ "$live_metrics_canonical" == 1 ]]; then
    DISABLE_LOG_STATS=0
  else
    DISABLE_LOG_STATS=1
  fi
  export DISABLE_LOG_STATS

  # ENFORCE_EAGER follows GRAPH_POLICY (eager) or SAFETY_DIAGNOSTICS=1.
  if mode_is_safe || [[ "$GRAPH_POLICY" == eager ]]; then
    mode_set_forced ENFORCE_EAGER 1 "graph policy eager"
  else
    mode_set_forced ENFORCE_EAGER 0 "graph policy $GRAPH_POLICY"
  fi

  if [[ "${SAFETY_DIAGNOSTICS}" == 1 ]]; then
    apply_runtime_policy_safe || return 1
  fi
  if [[ "${MODEL_FAMILY:-}" == qwen4_moe ]]; then
    # Qwen4Exp QSA accepts auto (FP16 on SM75 half models), bfloat16,
    # float16/fp16, fp8/fp8_e4m3 and nvfp4 main KV. Normalize the explicit
    # FP16 spellings (including the MODE=safe FP16 oracle) to "auto" so the
    # value is resolvable by vLLM and accepted by QSA.
    case "${KV_CACHE_DTYPE:-}" in
      float16|fp16) KV_CACHE_DTYPE=auto ;;
    esac
    export KV_CACHE_DTYPE
  fi
  if [[ -n "${VLLM_ACTIVATION_STEERING_CAPTURE:-}" && "${MODEL_FAMILY:-}" == nemochonk ]]; then
    if ! mode_override_honored ENFORCE_EAGER; then
      ENFORCE_EAGER=1
    elif [[ "${ENFORCE_EAGER:-0}" != 1 ]]; then
      echo "WARNING: NemoChonk residual capture needs eager prefill; ENFORCE_EAGER=0 will not record capture residuals." >&2
    fi
  fi
  # Spec runtime defaults are recomputed from the active route.
  if ! mode_is_safe && declare -F apply_speculative_runtime_defaults >/dev/null 2>&1; then
    apply_speculative_runtime_defaults
  fi
}

apply_mode() {
  apply_runtime_policy "$@"
}

build_generated_speculative_config() {
  local method=$1
  local tokens=$2
  local backend=${3:-}
  local use_local_argmax=${4:-0}
  local kv_cache_dtype=${SPECULATIVE_KV_CACHE_DTYPE:-}
  local draft_sample_method=${5:-greedy}

  python3 - "$method" "$tokens" "${SPECULATIVE_MODEL:-}" \
    "${SPECULATIVE_DRAFT_TP_SIZE:-}" "${SPECULATIVE_MAX_MODEL_LEN:-}" \
    "$backend" "${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}" "$use_local_argmax" "$kv_cache_dtype" "$draft_sample_method" "${FLASH_NEXT_ROUTE:-}" "${TP_SIZE:-}" <<'PY'
import json
import sys

method, tokens, model, draft_tp, max_model_len, backend, disable_padded, use_local_argmax, kv_cache_dtype, draft_sample_method, flash_next_route, tp = sys.argv[1:]

cfg = {
    "method": method,
    "num_speculative_tokens": int(tokens),
}
if method == "dflash":
    if flash_next_route:
        cfg["draft_tensor_parallel_size"] = int(draft_tp or tp)
        cfg["draft_decode_context_parallel_size"] = 1
        cfg["draft_load_config"] = {"load_format": "safetensors"}
    if model:
        cfg["model"] = model
    if draft_tp:
        cfg["draft_tensor_parallel_size"] = int(draft_tp)
    if max_model_len:
        cfg["max_model_len"] = int(max_model_len)
    if backend:
        cfg["attention_backend"] = backend
    if kv_cache_dtype:
        cfg["kv_cache_dtype"] = kv_cache_dtype
    if draft_sample_method:
        cfg["draft_sample_method"] = draft_sample_method
    if disable_padded in {"1", "true", "True", "yes", "on"}:
        cfg["disable_padded_drafter_batch"] = True
elif method == "dspark":
    cfg["draft_sample_method"] = draft_sample_method
    if model:
        cfg["model"] = model
elif method == "mtp":
    if model:
        cfg["model"] = model
if use_local_argmax in {"1", "true", "True", "yes", "on"}:
    cfg["use_local_argmax_reduction"] = True

print(json.dumps(cfg, separators=(",", ":")))
PY
}

validate_speculative_route() {
  local method tokens backend json_status draft_sample_method

  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    if [[ -n "${SPECULATIVE_METHOD:-}" || -n "${SPECULATIVE_TOKENS:-}" || -n "${SPECULATIVE_DRAFT_TP_SIZE:-}" || -n "${SPECULATIVE_MAX_MODEL_LEN:-}" || -n "${SPECULATIVE_ATTENTION_BACKEND:-}" || -n "${SPECULATIVE_KV_CACHE_DTYPE:-}" || -n "${SPECULATIVE_DRAFT_SAMPLE_METHOD:-}" ]] || config_key_has_explicit_value SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH || config_key_has_explicit_value SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION || ([[ "${MTP_K:-0}" =~ ^[0-9]+$ ]] && (( MTP_K > 0 ))); then
      echo "ERROR: SPECULATIVE_CONFIG must not be mixed with shortcut speculative fields or MTP_K." >&2
      return 1
    fi
    json_config_field "$SPECULATIVE_CONFIG" method >/dev/null 2>&1
    json_status=$?
    if (( json_status == 2 )); then
      echo "ERROR: SPECULATIVE_CONFIG is not valid JSON." >&2
      return 1
    fi
    draft_sample_method=$(effective_speculative_draft_sample_method)
    case "$draft_sample_method" in
      greedy|probabilistic) ;;
      *)
        echo "ERROR: DFlash draft sample method must be greedy or probabilistic, got $draft_sample_method." >&2
        return 1
        ;;
    esac
    return 0
  fi

  draft_sample_method=$(effective_speculative_draft_sample_method)
  case "$draft_sample_method" in
    greedy|probabilistic) ;;
    *)
      echo "ERROR: DFlash draft sample method must be greedy or probabilistic, got $draft_sample_method." >&2
      return 1
      ;;
  esac

  method=$(effective_speculative_method)
  tokens=$(effective_speculative_tokens)

  if [[ -z "$method" ]]; then
    if [[ -n "${SPECULATIVE_TOKENS:-}" || -n "${SPECULATIVE_DRAFT_TP_SIZE:-}" || -n "${SPECULATIVE_MAX_MODEL_LEN:-}" || -n "${SPECULATIVE_ATTENTION_BACKEND:-}" || -n "${SPECULATIVE_KV_CACHE_DTYPE:-}" || -n "${SPECULATIVE_DRAFT_SAMPLE_METHOD:-}" ]] || config_key_has_explicit_value SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH || config_key_has_explicit_value SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION; then
      echo "ERROR: speculative fields were set but SPECULATIVE_METHOD is missing." >&2
      echo "       Use SPECULATIVE_METHOD=mtp|dflash|dspark or provide SPECULATIVE_CONFIG." >&2
      return 1
    fi
    return 0
  fi

  if [[ "$method" == "none" ]]; then
    if [[ "$tokens" != "0" ]]; then
      echo "ERROR: SPECULATIVE_METHOD=none requires SPECULATIVE_TOKENS=0." >&2
      return 1
    fi
    return 0
  fi

  case "$method" in
    mtp|dflash)
      ;;
    dspark)
      if [[ "${MODEL_FAMILY:-}" != inkling2 && "${MODEL_FAMILY:-}" != deepseek_v41 ]]; then
        echo "ERROR: the DSpark shortcut requires Inkling 2 Mini or DeepSeek V4.1 Coder." >&2
        return 1
      fi
      ;;
    *)
      echo "ERROR: SPECULATIVE_METHOD=$method is not supported by launcher shortcuts." >&2
      echo "       Use SPECULATIVE_CONFIG for advanced speculative methods." >&2
      return 1
      ;;
  esac

  if [[ ! "$tokens" =~ ^[0-9]+$ ]] || (( tokens <= 0 )); then
    echo "ERROR: speculative decoding requires a positive speculative token count." >&2
    echo "       Set SPECULATIVE_TOKENS or MTP_K." >&2
    return 1
  fi

  if [[ "$method" == "mtp" ]]; then
    if [[ -n "${SPECULATIVE_DRAFT_TP_SIZE:-}" || -n "${SPECULATIVE_MAX_MODEL_LEN:-}" || -n "${SPECULATIVE_ATTENTION_BACKEND:-}" || -n "${SPECULATIVE_KV_CACHE_DTYPE:-}" ]] || config_key_has_explicit_value SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH; then
      echo "ERROR: MTP launcher shortcut must not set DFlash-only speculative fields." >&2
      echo "       Clear draft-* fields or switch SPECULATIVE_METHOD=dflash." >&2
      return 1
    fi
  fi

  if [[ "$method" == "dflash" && "${MTP_K:-0}" =~ ^[0-9]+$ ]] && (( MTP_K > 0 )); then
    echo "ERROR: DFlash launcher shortcut must not be combined with MTP_K." >&2
    echo "       Clear MTP_K and use SPECULATIVE_TOKENS for DFlash." >&2
    return 1
  fi

  if [[ -n "${SPECULATIVE_DRAFT_TP_SIZE:-}" ]] && \
     ([[ ! "${SPECULATIVE_DRAFT_TP_SIZE:-}" =~ ^[0-9]+$ ]] || (( SPECULATIVE_DRAFT_TP_SIZE <= 0 ))); then
    echo "ERROR: SPECULATIVE_DRAFT_TP_SIZE must be a positive integer." >&2
    return 1
  fi

  if [[ -n "${SPECULATIVE_MAX_MODEL_LEN:-}" ]] && \
     ([[ ! "${SPECULATIVE_MAX_MODEL_LEN:-}" =~ ^[0-9]+$ ]] || (( SPECULATIVE_MAX_MODEL_LEN <= 0 ))); then
    echo "ERROR: SPECULATIVE_MAX_MODEL_LEN must be a positive integer." >&2
    return 1
  fi

  if [[ "$method" == "dflash" && -z "${SPECULATIVE_MODEL:-}" ]]; then
    echo "ERROR: DFlash launcher shortcut requires SPECULATIVE_MODEL." >&2
    return 1
  fi

  backend=$(default_speculative_attention_backend)
  if [[ -n "$backend" ]]; then
    set_derived_default SPECULATIVE_ATTENTION_BACKEND "$backend"
  fi
}

validate_dspine2_route() {
  local tokens draft_tp draft_kv draft_sample draft_backend

  [[ "$(effective_speculative_method)" == dflash ]] || return 0
  is_dspine2_route || return 0

  if [[ "${MODEL_FAMILY:-}" != qwen4_moe ||
        "${KV_CACHE_DTYPE:-}" != fp8 ||
        "${TP_SIZE:-1}" != 4 ||
        "${PP_SIZE:-1}" != 1 ||
        "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" != 1 ||
        "${QWEN4_LOOP:-0}" != 0 ||
        "$(docker_resolved_kv_cache_layout)" != BLNHC ]]; then
    echo "ERROR: DSpine2 requires Qwen4 FP8 KV, TP4 x PP1, DCP1 and BLNHC." >&2
    return 1
  fi
  if [[ ! "${MAX_MODEL_LEN:-}" =~ ^[1-9][0-9]*$ ]] ||
     (( MAX_MODEL_LEN > 131072 )); then
    echo "ERROR: DSpine2 requires context <= 131072." >&2
    return 1
  fi

  if [[ -n "${COMPILATION_CONFIG_JSON:-}" &&
        "$(json_config_field "$COMPILATION_CONFIG_JSON" cudagraph_mode 2>/dev/null || true)" != FULL_DECODE_ONLY ]]; then
    echo "ERROR: DSpine2 requires FULL_DECODE_ONLY in COMPILATION_CONFIG_JSON." >&2
    return 1
  fi

  tokens=$(effective_speculative_tokens)
  draft_tp=$(effective_speculative_draft_tp_size)
  draft_kv=$(effective_speculative_kv_cache_dtype)
  draft_sample=$(effective_speculative_draft_sample_method)
  draft_backend=$(effective_speculative_attention_backend)
  if [[ "$tokens" != 7 || "$draft_tp" != 4 || "$draft_kv" != float16 ||
        "$draft_sample" != greedy || "$draft_backend" != TRITON_ATTN ]]; then
    echo "ERROR: DSpine2 requires seven greedy proposals with draft TP4, FP16 KV and TRITON_ATTN." >&2
    return 1
  fi

  if mode_is_safe || [[ "${GRAPH_POLICY:-auto}" == default ]] ||
        [[ "${GRAPH_POLICY:-auto}" == piecewise ]] ||
        [[ "${ENFORCE_EAGER:-0}" == 1 ||
        "${MAX_NUM_SEQS:-1}" != 1 ||
        "${MESSAGE_TYPE:-}" != text-only ||
        "${LANGUAGE_MODEL_ONLY:-0}" != 1 ||
        "${DISABLE_PREFIX_CACHING:-0}" != 1 ||
        "${ENABLE_PREFIX_CACHING:-1}" != 0 ||
        -n "${KV_DISK_CACHE_DIR:-}" ||
        "${CUSTOM_ALL_REDUCE_MODE:-}" == off ||
        "${DISABLE_CUSTOM_ALL_REDUCE:-0}" == 1 ||
        "${NCCL_P2P_DISABLE:-0}" == 1 ||
        "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}" == 0 ]]; then
    echo "ERROR: DSpine2 requires a graph-enabled GRAPH_POLICY=auto/full_decode_only route, one text-only sequence, and disabled prefix/disk cache." >&2
    return 1
  fi

  if ! is_on_sm75_gpu_set ||
     ! recommend_gpu_rank_order "$GPU_DEVICES" "$TP_SIZE" "${PP_SIZE:-1}" >/dev/null 2>&1; then
    echo "ERROR: DSpine2 requires four SM75 T10 GPUs in a P2P rank order with HC sequence parallel." >&2
    return 1
  fi
}

apply_speculative_runtime_defaults() {
  local method tokens

  method=$(effective_speculative_method)
  case "$method" in
    none|"")
      set_derived_default SPECULATIVE_METHOD none
      set_derived_default SPECULATIVE_TOKENS 0
      if ! config_key_has_explicit_value MTP_K; then
        MTP_K=0
        export MTP_K
      fi
      ;;
    mtp)
      tokens=$(effective_speculative_tokens)
      [[ "$tokens" =~ ^[1-9][0-9]*$ ]] || tokens=3
      set_derived_default SPECULATIVE_TOKENS "$tokens"
      if ! config_key_has_explicit_value MTP_K; then
        MTP_K=$tokens
        export MTP_K
      fi
      ;;
    dflash)
      tokens=$(effective_speculative_tokens)
      [[ "$tokens" =~ ^[1-9][0-9]*$ ]] || tokens=7
      set_derived_default SPECULATIVE_TOKENS "$tokens"
      if ! config_key_has_explicit_value MTP_K; then
        MTP_K=0
        export MTP_K
      fi
      set_derived_default SPECULATIVE_ATTENTION_BACKEND TRITON_ATTN
      set_derived_default SPECULATIVE_KV_CACHE_DTYPE float16
      set_derived_default PER_REQUEST_SPEC_DECODE_METRICS detailed
      ;;
  esac
}

validate_prefill_settings() {
  local threshold=$1 interval=$2
  if [[ ! "$threshold" =~ ^[0-9]+$ ]]; then
    echo "ERROR: LONG_PREFILL_TOKEN_THRESHOLD must be a nonnegative integer." >&2
    return 1
  fi
  if [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: PREFILL_SCHEDULE_INTERVAL must be a positive integer." >&2
    return 1
  fi
}

validate_spec_decode_metrics() {
  case "${PER_REQUEST_SPEC_DECODE_METRICS:-none}" in
    none|summary|detailed) ;;
    *)
      echo "ERROR: PER_REQUEST_SPEC_DECODE_METRICS must be none, summary, or detailed." >&2
      return 1
      ;;
  esac
}

validate_dflash_prep_seq_lens() {
  local value=${VLLM_DFLASH_PREP_SEQ_LENS:-}
  [[ -n "$value" ]] || return 0
  if [[ ! "$value" =~ ^[012]$ ]]; then
    echo "ERROR: VLLM_DFLASH_PREP_SEQ_LENS must be 0 (off), 1 (reuse), or 2 (verify)." >&2
    return 1
  fi
  export VLLM_DFLASH_PREP_SEQ_LENS
}

validate_fastdecode_env_switches() {
  local key value
  for key in VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE VLLM_TRITON_NONCAUSAL_SPLITK; do
    value=${!key:-}
    if [[ -n "$value" && "$value" != 0 && "$value" != 1 ]]; then
      echo "ERROR: $key must be 0 or 1." >&2
      return 1
    fi
    export "$key"
  done
}

validate_repetition_penalty() {
  local raw=${REPETITION_PENALTY:-} trimmed lower resolved
  trimmed=$(printf '%s' "$raw" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
  lower=${trimmed,,}
  case "$lower" in
    ""|0|off|false|no)
      RESOLVED_REPETITION_PENALTY=""
      [[ -n "$trimmed" ]] && REPETITION_PENALTY=0
      return 0
      ;;
    1|on|true|yes)
      REPETITION_PENALTY=1
      RESOLVED_REPETITION_PENALTY=$DEFAULT_REPETITION_PENALTY
      return 0
      ;;
  esac
  if ! resolved=$(python3 - "$trimmed" <<'PY'
import math
import sys

try:
    value = float(sys.argv[1])
except ValueError:
    raise SystemExit(1)
if not math.isfinite(value):
    raise SystemExit(1)
if value == 1.0:
    print("OFF")
elif 1.0 < value <= 2.0:
    print(repr(value))
else:
    raise SystemExit(1)
PY
  ); then
    echo "ERROR: REPETITION_PENALTY must be off/0, on/1, or a number in (1.0, 2.0] (bare on uses ${DEFAULT_REPETITION_PENALTY}); got '${raw}'." >&2
    return 1
  fi
  if [[ "$resolved" == OFF ]]; then
    REPETITION_PENALTY=0
    RESOLVED_REPETITION_PENALTY=""
  else
    REPETITION_PENALTY=$resolved
    RESOLVED_REPETITION_PENALTY=$resolved
  fi
}

graph_policy_normalize() {
  case "${1:-}" in
    auto|eager|default|piecewise|full_decode_only|full_and_piecewise) printf '%s\n' "$1" ;;
    *) return 1 ;;
  esac
}

# Returns 0 when the explicit graph policy is supported on the current route.
graph_policy_supported() {
  local policy=$1 family=${MODEL_FAMILY:-}
  case "$policy" in
    auto|eager|default) return 0 ;;
    full_decode_only)
      case "$family" in
        qwen4_moe|muse_glimmer|nemochonk|deepseek_v41) return 0 ;;
        qwen35|qwen35moe|qwen4) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    piecewise)
      case "$family" in
        deepseek_v41|qwen35|qwen35moe|qwen4|qwen4_moe|muse_glimmer|nemochonk|inkling2) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    full_and_piecewise)
      case "$family" in
        nemochonk) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    *) return 1 ;;
  esac
}

validate_runtime_policy_fields() {
  local errors=0
  case "${SAFETY_DIAGNOSTICS:-0}" in
    0|1) ;;
    *)
      echo "ERROR: SAFETY_DIAGNOSTICS must be 0 or 1 (got ${SAFETY_DIAGNOSTICS:-})." >&2
      errors=1
      ;;
  esac
  case "${GRAPH_POLICY:-auto}" in
    eager|default|auto|piecewise|full_decode_only|full_and_piecewise) ;;
    *)
      echo "ERROR: GRAPH_POLICY must be eager, default, auto, piecewise, full_decode_only, or full_and_piecewise (got ${GRAPH_POLICY:-})." >&2
      errors=1
      ;;
  esac
  case "${QWEN4_SM75_TUNING:-auto}" in
    auto|0|1) ;;
    *)
      echo "ERROR: QWEN4_SM75_TUNING must be auto, 0, or 1 (got ${QWEN4_SM75_TUNING:-})." >&2
      errors=1
      ;;
  esac
  case "${QWEN4_QSA_PREFILL:-auto}" in
    auto|0|1) ;;
    *)
      echo "ERROR: QWEN4_QSA_PREFILL must be auto, 0, or 1 (got ${QWEN4_QSA_PREFILL:-})." >&2
      errors=1
      ;;
  esac
  case "${QWEN4_HC_SP:-auto}" in
    auto|0|1) ;;
    *)
      echo "ERROR: QWEN4_HC_SP must be auto, 0, or 1 (got ${QWEN4_HC_SP:-})." >&2
      errors=1
      ;;
  esac
  case "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" in
    0|1) ;;
    *)
      echo "ERROR: QWEN4_QSA_INDEXER_DECODE_WMMA must be 0 or 1 (got ${QWEN4_QSA_INDEXER_DECODE_WMMA:-})." >&2
      errors=1
      ;;
  esac
  case "${QWEN4_SM75_DEFAULT_KV_SCALES:-1}" in
    0|1) ;;
    *)
      echo "ERROR: QWEN4_SM75_DEFAULT_KV_SCALES must be 0 or 1 (got ${QWEN4_SM75_DEFAULT_KV_SCALES:-})." >&2
      errors=1
      ;;
  esac
  case "${LIVE_METRICS:-1}" in
    0|1) ;;
    *)
      echo "ERROR: LIVE_METRICS must be 0 or 1 (got ${LIVE_METRICS:-})." >&2
      errors=1
      ;;
  esac
  if [[ -n "${MODEL_FAMILY:-}" && "${GRAPH_POLICY:-auto}" != auto && "${GRAPH_POLICY:-auto}" != eager ]]; then
    if ! graph_policy_supported "${GRAPH_POLICY}"; then
      echo "ERROR: GRAPH_POLICY=${GRAPH_POLICY} is not supported for model family ${MODEL_FAMILY}." >&2
      errors=1
    fi
  fi
  if [[ -n "${COMPILATION_CONFIG_JSON:-}" && "${GRAPH_POLICY:-auto}" != auto && "${GRAPH_POLICY:-auto}" != default && "${GRAPH_POLICY:-auto}" != eager ]]; then
    local comp_mode
    comp_mode=$(json_config_field "$COMPILATION_CONFIG_JSON" cudagraph_mode 2>/dev/null || true)
    local want_mode
    case "${GRAPH_POLICY}" in
      piecewise) want_mode=PIECEWISE ;;
      full_decode_only) want_mode=FULL_DECODE_ONLY ;;
      full_and_piecewise) want_mode=FULL_AND_PIECEWISE ;;
    esac
    if [[ -z "$comp_mode" || "${comp_mode^^}" != "$want_mode" ]]; then
      echo "ERROR: GRAPH_POLICY=${GRAPH_POLICY} conflicts with COMPILATION_CONFIG_JSON (cudagraph_mode=${comp_mode:-unset}); set only one or make them agree." >&2
      errors=1
    fi
  fi
  if [[ -n "${VLLM_AGGRESSIVE_ALLOWLIST:-}" ]]; then
    migrate_legacy_aggressive_allowlist || errors=1
  fi
  return "$errors"
}

validate_mode_kv_policy() {
  # The probe function runs inside `if`, so errexit is suspended for the
  # whole body: a failing probe must accumulate `errors` and report them,
  # not abort the launcher before the summary is printed. The wrapper then
  # converts the result into this function's own exit status.
  local r=0
  _validate_mode_kv_policy_checks "$@" || r=$?
  return "$r"
}

_validate_mode_kv_policy_checks() {
  # Suspend errexit while probing: individual failing checks must accumulate
  # into `errors` and be reported, not abort the launcher mid-validation.
  local saved_opts=$- rc=0
  set +e
  _validate_mode_kv_policy_probe "$@"
  rc=$?
  case "$saved_opts" in *e*) set -e ;; esac
  return "$rc"
}

_validate_mode_kv_policy_probe() {
  # New-style runtime policy validation. Legacy aliases in MODE are still
  # normalized for compatibility; the semantic checks are driven by the
  # explicit axes, not by MODE.
  local errors=0
  if [[ -n "${MODE:-}" ]]; then
    normalize_mode || return 1
  fi
  validate_runtime_policy_fields || errors=1
  local kv=${KV_CACHE_DTYPE:-} method tokens spec_method
  method=$(effective_speculative_method || true)
  tokens=$(effective_speculative_tokens || true)
  spec_method=$method

  if [[ "${SAFETY_DIAGNOSTICS:-0}" == 1 ]]; then
    [[ "${ENFORCE_EAGER:-0}" == 1 ]] || {
      echo "ERROR: SAFETY_DIAGNOSTICS=1 requires ENFORCE_EAGER=1 (eager diagnostic oracle)." >&2
      errors=1
    }
    [[ "${GRAPH_POLICY:-eager}" == eager ]] || {
      echo "ERROR: SAFETY_DIAGNOSTICS=1 requires GRAPH_POLICY=eager." >&2
      errors=1
    }
    if [[ -n "$kv" && "$kv" != float16 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids quantized KV_CACHE_DTYPE=$kv (only float16 allowed)." >&2
      errors=1
    fi
    if [[ -n "$method" && "$method" != none ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids speculative decoding (SPECULATIVE_METHOD=$method)." >&2
      errors=1
    fi
    if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids SPECULATIVE_CONFIG." >&2
      errors=1
    fi
    if [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids COMPILATION_CONFIG_JSON (graphs/compilation)." >&2
      errors=1
    fi
    if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids KV_DISK_CACHE_DIR (disk prefix cache)." >&2
      errors=1
    fi
    if [[ "${ENABLE_PREFIX_CACHING:-1}" != 0 && "${DISABLE_PREFIX_CACHING:-0}" != 1 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids prefix caching (set ENABLE_PREFIX_CACHING=0 / DISABLE_PREFIX_CACHING=1)." >&2
      errors=1
    fi
    local steering_enabled=""
    if [[ -n "${ACTIVATION_STEERING:-}" ]]; then
      steering_enabled=$(normalize_bool "${ACTIVATION_STEERING}" 2>/dev/null || true)
    fi
    if [[ "$steering_enabled" == 1 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids activation steering." >&2
      errors=1
    fi
    if [[ -n "${ACTIVATION_STEERING_VECTORS:-}${ACTIVATION_STEERING_CAPTURE:-}${VLLM_ACTIVATION_STEERING_VECTORS:-}${VLLM_ACTIVATION_STEERING_CAPTURE:-}" ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids activation steering vectors/capture." >&2
      errors=1
    fi
    if [[ "${QWEN4_SM75_TUNING:-auto}" == 1 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids QWEN4_SM75_TUNING=1 custom kernels." >&2
      errors=1
    fi
    if [[ "${QWEN4_HC_SP:-auto}" == 1 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids QWEN4_HC_SP=1." >&2
      errors=1
    fi
    if [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids QWEN4_QSA_INDEXER_DECODE_WMMA=1 custom kernels." >&2
      errors=1
    fi
    if is_dspine2_route; then
      echo "ERROR: SAFETY_DIAGNOSTICS=1 forbids the DSpine2 route." >&2
      errors=1
    fi
  fi
  # Explicit graph policy validation (non-eager modes only).
  if [[ "${SAFETY_DIAGNOSTICS:-0}" != 1 ]]; then
    if [[ "${GRAPH_POLICY:-auto}" == eager && "${ENFORCE_EAGER:-1}" != 1 ]]; then
      echo "ERROR: GRAPH_POLICY=eager requires ENFORCE_EAGER=1 (set by apply_runtime_policy before validation)." >&2
      errors=1
    fi
    if [[ "${GRAPH_POLICY:-auto}" != eager && "${GRAPH_POLICY:-auto}" != auto && "${GRAPH_POLICY:-auto}" != default && "${ENFORCE_EAGER:-0}" == 1 ]]; then
      echo "ERROR: ENFORCE_EAGER=1 conflicts with GRAPH_POLICY=${GRAPH_POLICY:-auto} (use GRAPH_POLICY=eager)." >&2
      errors=1
    fi
  fi
  # Qwen4 FP8 KV scale injection / calibration collector paths. The launcher
  # forwards these env vars verbatim, so require absolute host paths that it
  # can bind-mount at the same path inside the container.
  local kv_scale_file=${VLLM_SM75_KV_SCALE_FILE:-}
  local kv_calibrate_out=${VLLM_SM75_KV_CALIBRATE_OUT:-}
  local kv_scale_expect=${VLLM_SM75_KV_SCALE_EXPECT_LAYERS:-}
  if [[ -n "$kv_scale_file" && -n "$kv_calibrate_out" ]]; then
    echo "ERROR: VLLM_SM75_KV_SCALE_FILE and VLLM_SM75_KV_CALIBRATE_OUT are mutually exclusive; run calibration first, then serve with the generated scale file." >&2
    errors=1
  fi
  if [[ -n "$kv_scale_file" ]]; then
    if [[ "$kv_scale_file" != /* ]]; then
      echo "ERROR: VLLM_SM75_KV_SCALE_FILE must be an absolute host path, got '$kv_scale_file'." >&2
      errors=1
    elif [[ ! -f "$kv_scale_file" ]]; then
      echo "ERROR: VLLM_SM75_KV_SCALE_FILE='$kv_scale_file' does not exist or is not a regular file." >&2
      errors=1
    fi
    if [[ ( "${MODEL_FAMILY:-}" == qwen4_moe || "${MODEL_FAMILY:-}" == qwen4 ) && "$kv" != fp8 && "$kv" != fp8_e4m3 ]]; then
      echo "ERROR: VLLM_SM75_KV_SCALE_FILE requires FP8 KV_CACHE_DTYPE (fp8/fp8_e4m3); got '${kv:-unset}'." >&2
      errors=1
    fi
  fi
  if [[ -n "$kv_calibrate_out" ]]; then
    if [[ "$kv_calibrate_out" != /* ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT must be an absolute host path, got '$kv_calibrate_out'." >&2
      errors=1
    elif [[ "$(dirname -- "$kv_calibrate_out")" == "/" ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT must be inside a dedicated directory (not '/')." >&2
      errors=1
    elif [[ -e "$kv_calibrate_out" && ! -f "$kv_calibrate_out" ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT='$kv_calibrate_out' exists and is not a regular file." >&2
      errors=1
    fi
    if [[ ( "${MODEL_FAMILY:-}" == qwen4_moe || "${MODEL_FAMILY:-}" == qwen4 ) && "$kv" != fp8 && "$kv" != fp8_e4m3 ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT requires FP8 KV_CACHE_DTYPE (fp8/fp8_e4m3); got '${kv:-unset}'." >&2
      errors=1
    fi
    if [[ "${PP_SIZE:-1}" != 1 || "${DP_SIZE:-1}" != 1 ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT requires PP_SIZE=1 and DP_SIZE=1; TP-only calibration keeps one rank-0 writer. Got DP=${DP_SIZE:-1}, PP=${PP_SIZE:-1}." >&2
      errors=1
    fi
  fi
  if [[ -n "$kv_scale_expect" && ! "$kv_scale_expect" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: VLLM_SM75_KV_SCALE_EXPECT_LAYERS must be a positive integer, got '$kv_scale_expect'." >&2
    errors=1
  elif [[ -n "$kv_scale_expect" && -z "$kv_scale_file" ]]; then
    echo "ERROR: VLLM_SM75_KV_SCALE_EXPECT_LAYERS is set without VLLM_SM75_KV_SCALE_FILE." >&2
    errors=1
  fi
  validate_aggressive_allowlist || errors=1
  return "$errors"
}

# Alias for new callers.
validate_runtime_policy() {
  validate_mode_kv_policy "$@"
}

validate_optimization_level() {
  case "${OPTIMIZATION_LEVEL:-}" in
    ""|0|1|2|3)
      ;;
    *)
      echo "ERROR: OPTIMIZATION_LEVEL must be empty or 0, 1, 2, or 3." >&2
      return 1
      ;;
  esac
}

set_sm75_runtime_env() {
  HF_ACTIVE_ENDPOINT=""
  HF_ROUTE_MODE_ACTIVE=""
  export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
  export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
  export PYTHONUNBUFFERED=1
  if is_docker_tp4_t10_qwen_profile && [[ -z "${PYTORCH_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
  fi
  if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
    export PYTHONHASHSEED=0
  fi
}

qwen_sm75_prefers_humming() {
  sm75_features_enabled || return 1
  case "$MODEL_FAMILY" in
    qwen4_moe|qwen35|qwen35moe)
      [[ "${VLLM_SM75_PREFER_HUMMING:-1}" != 0 ]] && is_on_sm75_gpu_set 2>/dev/null
      ;;
    *) return 1 ;;
  esac
}

# Determine whether the current route qualifies for the Qwen4 SM75 tuned-kernel
# preset and the validated PP1 HC-SP path. Sets:
#   QWEN4_SM75_TUNING_ELIGIBLE (route/topology/KV match)
#   QWEN4_SM75_HC_SP_ELIGIBLE   (PP1 validated HC-SP route)
# This is the single source of truth used by both build_args and print_review.
qwen4_sm75_kv_cache_dtype_eligible() {
  # The tuning preset is selected by hardware/capability, not by checkpoint
  # quantization metadata or the profile filename.
  case "${KV_CACHE_DTYPE:-}" in
    fp8|fp8_e4m3|nvfp4) return 0 ;;
    # FP16/auto main KV tuning stays scoped to the validated TP4/PP1 DCP2 route
    # regardless of the checkpoint weight-quantization label.
    auto|float16|fp16)
      [[ "${TP_SIZE:-}" == 4 && "${PP_SIZE:-1}" == 1 &&
         "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" == 2 ]] && return 0
      ;;
  esac
  return 1
}

qwen4_sm75_route_eligibility() {
  QWEN4_SM75_TUNING_ELIGIBLE=0
  QWEN4_SM75_HC_SP_ELIGIBLE=0
  [[ "${MODEL_FAMILY:-}" == qwen4_moe ]] || return 0
  qwen4_sm75_kv_cache_dtype_eligible || return 0
  if [[ "${PP_SIZE:-1}" == 1 &&
        "${QWEN4_LOOP:-0}" == 0 &&
        ( ( "${TP_SIZE:-}" == 4 ) ||
          ( "${TP_SIZE:-}" == 2 && "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" == 1 ) ) &&
        "${NCCL_P2P_DISABLE:-0}" != 1 &&
        "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}" != 0 &&
        "${CUSTOM_ALL_REDUCE_MODE:-}" != off && "${DISABLE_CUSTOM_ALL_REDUCE:-0}" != 1 &&
        "$(effective_speculative_method 2>/dev/null || printf none)" == dflash ]] &&
      is_on_sm75_gpu_set 2>/dev/null &&
      recommend_gpu_rank_order "${GPU_DEVICES:-}" "${TP_SIZE:-}" "${PP_SIZE:-1}" "${DP_SIZE:-1}" >/dev/null 2>&1; then
    QWEN4_SM75_TUNING_ELIGIBLE=1
    QWEN4_SM75_HC_SP_ELIGIBLE=1
  fi
  if [[ "${PP_SIZE:-1}" == 2 &&
        "${QWEN4_PARALLEL:-}" == tp2pp2 &&
        "${QWEN4_LOOP:-0}" == 0 &&
        "${TP_SIZE:-}" == 2 &&
        "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" == 1 &&
        "${NCCL_P2P_DISABLE:-0}" != 1 &&
        "${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-1}" != 0 &&
        "${CUSTOM_ALL_REDUCE_MODE:-}" != off && "${DISABLE_CUSTOM_ALL_REDUCE:-0}" != 1 ]] &&
      is_on_sm75_gpu_set 2>/dev/null &&
      recommend_gpu_rank_order "${GPU_DEVICES:-}" "${TP_SIZE:-}" 2 >/dev/null 2>&1; then
    QWEN4_SM75_TUNING_ELIGIBLE=1
  fi
  return 0
}

# Resolve the explicit QWEN4_SM75_TUNING axis against route eligibility:
# auto -> eligible (0/1), 0 -> 0, 1 -> 1 or fail fast when not supported.
resolve_qwen4_sm75_tuning() {
  local -a need_tokens=()
  QWEN4_SM75_TUNING_RESOLVED=0
  qwen4_sm75_route_eligibility || return 1
  if [[ "${MODEL_FAMILY:-}" != qwen4_moe ]]; then
    if [[ "${QWEN4_SM75_TUNING:-auto}" == 1 ]]; then
      echo "ERROR: QWEN4_SM75_TUNING=1 is only supported for Qwen4 (qwen4_moe) models on SM75." >&2
      return 1
    fi
    return 0
  fi
  case "${QWEN4_SM75_TUNING:-auto}" in
    1)
      if [[ "${QWEN4_SM75_TUNING_ELIGIBLE}" != 1 ]]; then
        if [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
          QWEN4_QSA_INDEXER_DECODE_WMMA=0
          QWEN4_SM75_TUNING=auto
          echo "WARNING: route is not Qwen4 SM75-tuning eligible; disabling QWEN4_QSA_INDEXER_DECODE_WMMA and keeping Triton fallback." >&2
          return 0
        fi
        echo "ERROR: QWEN4_SM75_TUNING=1 requires Qwen4 DFlash on SM75 with a supported route/topology/quantization/KV (TP2/PP1, TP4/PP1, TP2xPP2; FP8/NVFP4/FP16 KV where the route supports it)." >&2
        return 1
      fi
      QWEN4_SM75_TUNING_RESOLVED=1
      ;;
    0) QWEN4_SM75_TUNING_RESOLVED=0 ;;
    auto)
      QWEN4_SM75_TUNING_RESOLVED=${QWEN4_SM75_TUNING_ELIGIBLE}
      if [[ "${QWEN4_SM75_TUNING_RESOLVED}" != 1 && "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
        QWEN4_QSA_INDEXER_DECODE_WMMA=0
        echo "WARNING: route is not Qwen4 SM75-tuning eligible; disabling QWEN4_QSA_INDEXER_DECODE_WMMA and keeping Triton fallback." >&2
      fi
      ;;
    *)
      echo "ERROR: QWEN4_SM75_TUNING must be auto, 0, or 1 (got ${QWEN4_SM75_TUNING:-})." >&2
      return 1
      ;;
  esac
  return 0
}

build_args() {
  local host_arg=$1
  local custom_all_reduce_mode dtype=half
  local mm_processor_kwargs=${MM_PROCESSOR_KWARGS:-}
  validate_repetition_penalty || return 1
  sm75_compat_route_guard || return 1
  if ! sm75_features_enabled; then
    # Non-SM75 mainline compatibility: do not force the fork's FP16 dtype.
    dtype=auto
  elif [[ "$MODEL_FAMILY" == inkling2 ]]; then
    dtype=bfloat16
  fi

  VLLM_ARGS=(
    --host "$host_arg"
    --port "$PORT"
    --model "$MODEL_DIR"
    --served-model-name "$SERVED_NAME"
    --dtype "$dtype"
    --tensor-parallel-size "${TP_SIZE:-2}"
    --generation-config "${GENERATION_CONFIG:-auto}"
    --gpu-memory-utilization "$GPU_UTIL"
    --max-model-len "$MAX_MODEL_LEN"
    --enable-chunked-prefill
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  )
  if [[ "${DP_SIZE:-1}" != "1" ]]; then
    VLLM_ARGS+=(--data-parallel-size "$DP_SIZE")
  fi
  if [[ -n "${RESOLVED_REPETITION_PENALTY:-}" ]]; then
    VLLM_ARGS+=(--override-generation-config "{\"repetition_penalty\":${RESOLVED_REPETITION_PENALTY}}")
  fi

  if [[ "$MODEL_FAMILY" == nemochonk ]]; then
    VLLM_ARGS+=(--tokenizer-mode mistral --config-format mistral --load-format mistral
      --moe-backend humming --linear-backend humming --no-enable-extensible-kv-cache
      --kv-cache-memory-bytes "$((KV_CACHE_MIB * 1024 * 1024))")
    if [[ ( "${KV_CACHE_DTYPE:-}" == fp8_ds_mla || "${KV_CACHE_DTYPE:-}" == nvfp4 ) &&
          "$(effective_speculative_method)" == mtp ]]; then
      VLLM_ARGS+=(--kv-cache-dtype-skip-layers 40)
    fi
    if [[ "${PP_SIZE:-1}" == 4 ]]; then
      VLLM_ARGS+=(--cpu-offload-gb 1.6 --cpu-offload-params embed_tokens)
    fi
    if [[ "$MESSAGE_TYPE" == text+image ]]; then
      VLLM_ARGS+=(--mm-encoder-attn-backend TORCH_SDPA)
    fi
  fi

  if [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
    local loader_config
    case "${DEEPSEEK_MARLIN:-1}" in
      0|1) ;;
      *) die "DEEPSEEK_MARLIN must be 0 or 1" ;;
    esac
    loader_config=$(python3 -c 'import json, sys; print(json.dumps({"gguf_file": sys.argv[1], "marlin": sys.argv[2] == "1"}))' \
      "$GGUF_FILE" "${DEEPSEEK_MARLIN:-1}") || return 1
    VLLM_ARGS+=(--enable-expert-parallel --load-format deepseek_v41_gguf
      --model-loader-extra-config "$loader_config" --kernel-config.enable_jit_warmup=false)
    if [[ -n "${KV_CACHE_MIB:-}" ]]; then
      VLLM_ARGS+=(--kv-cache-memory-bytes "$((KV_CACHE_MIB * 1024 * 1024))")
    fi
  fi
  if [[ "$MODEL_FAMILY" == muse_glimmer && -n "${KV_CACHE_MIB:-}" ]]; then
    VLLM_ARGS+=(--kv-cache-memory-bytes "$((KV_CACHE_MIB * 1024 * 1024))")
  fi
  if sm75_features_enabled && muse_nvfp4_humming_selected; then
    VLLM_ARGS+=(--kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}')
  fi
  QWEN_SM75_PREFER_HUMMING=0
  if qwen_sm75_prefers_humming; then
    QWEN_SM75_PREFER_HUMMING=1
  fi
  # Qwen4 SM75 tuned-kernel preset (legacy fast condition). Recomputed from
  # the explicit QWEN4_SM75_TUNING knob every time build_args runs.
  if [[ "$MODEL_FAMILY" == qwen4_moe ]]; then
    VLLM_ARGS+=(--trust-remote-code --kernel-config.enable_jit_warmup=false)
    if sm75_features_enabled && [[ "$QWEN_SM75_PREFER_HUMMING" == 0 ]]; then
      VLLM_ARGS+=(--moe-backend marlin)
    fi
  fi
  resolve_qwen4_sm75_tuning || return 1
  if [[ "$MODEL_FAMILY" != qwen4_moe && "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]]; then
    echo "ERROR: QWEN4_QSA_INDEXER_DECODE_WMMA=1 is only supported for Qwen4 (qwen4_moe) models." >&2
    return 1
  fi
  if [[ "$MODEL_FAMILY" == qwen4_moe && "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 &&
        "${QWEN4_SM75_TUNING_RESOLVED:-0}" != 1 ]]; then
    # Defensive guard for direct build_args callers/tests that bypass
    # apply_runtime_policy: WMMA only takes effect when tuning resolves on.
    QWEN4_QSA_INDEXER_DECODE_WMMA=0
  fi
  if [[ "$MODEL_FAMILY" != qwen4_moe && "${QWEN4_HC_SP:-auto}" == 1 ]]; then
    echo "ERROR: QWEN4_HC_SP=1 is only supported for Qwen4 (qwen4_moe) models." >&2
    return 1
  fi
  if [[ "$MODEL_FAMILY" == qwen4_moe && "${QWEN4_HC_SP:-auto}" == 1 &&
        "${PP_SIZE:-1}" != 1 ]]; then
    echo "ERROR: QWEN4_HC_SP=1 requires a PP1 Qwen4 route (the runtime rejects --enable-hc-sp when PP!=1). Got PP=${PP_SIZE:-1}, TP=${TP_SIZE:-1}, KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-}, QWEN4_PARALLEL=${QWEN4_PARALLEL:-}. Use QWEN4_HC_SP=0 or auto for PP>1 routes." >&2
    return 1
  fi
  if [[ "$MODEL_FAMILY" == qwen4_moe ]]; then
    case "${QWEN4_HC_SP:-auto}" in
      1) VLLM_ARGS+=(--enable-hc-sp) ;;
      auto)
        [[ "${QWEN4_SM75_HC_SP_ELIGIBLE}" == 1 ]] && VLLM_ARGS+=(--enable-hc-sp)
        ;;
      0) ;;
    esac
  fi
  if [[ "${QWEN_FLASH_HAS_PLE:-0}" == 1 ]]; then
    case "$RESOLVED_PLE_PLACEMENT" in
      ssd) VLLM_ARGS+=(--engram-config '{"disk_offload":true}') ;;
      ram) VLLM_ARGS+=(--engram-config '{"cpu_offload":true,"disk_offload":false}') ;;
    esac
  fi
  if [[ -n "${DECODE_CONTEXT_PARALLEL_SIZE:-}" ]]; then
    VLLM_ARGS+=(--decode-context-parallel-size "$DECODE_CONTEXT_PARALLEL_SIZE")
  fi
  if [[ -n "${FLASH_NEXT_ROUTE:-}" ]]; then
    local dcp_size=2
    if [[ "$FLASH_NEXT_ROUTE" == gguf && "$TP_SIZE" == 2 ]]; then
      dcp_size=1
    fi
    VLLM_ARGS+=(
      --decode-context-parallel-size "$dcp_size"
      --kv-cache-memory-bytes "$((KV_CACHE_MIB * 1024 * 1024))"
      --mm-processor-cache-gb 0
    )
    mm_processor_kwargs=${mm_processor_kwargs:-'{"size":{"shortest_edge":50176,"longest_edge":50176}}'}
    if [[ "$FLASH_NEXT_ROUTE" == nvfp4 ]]; then
      VLLM_ARGS+=(--moe-backend marlin)
    else
      VLLM_ARGS+=(--gguf-file "$GGUF_FILE" --gguf-mm-proj "$GGUF_MM_PROJ")
      VLLM_ARGS+=(--gguf-qsa-cpu-gib "${GGUF_QSA_CPU_GIB:-0}"
        --gguf-qsa-gpu-mib "${GGUF_QSA_GPU_MIB:-0}"
        --gguf-expert-cpu-gib "${GGUF_EXPERT_CPU_GIB:-0}"
        --gguf-expert-cache-slots "${GGUF_EXPERT_CACHE_SLOTS:-0}")
    fi
  fi
  if sm75_features_enabled && { [[ -n "${FLASH_NEXT_ROUTE:-}" || "${MODEL_FAMILY:-}" == inkling2 ||
        "${MODEL_FAMILY:-}" == muse_glimmer ||
        ( "${MODEL_FAMILY:-}" == qwen4_moe && "$TP_SIZE" == 2 ) ]] ||
     is_qwen4_t10_dcp2_static_kv_profile ||
     { [[ -z "${KV_DISK_CACHE_DIR:-}" ]] && is_docker_tp4_t10_qwen_profile; }; }; then
    VLLM_ARGS+=(--no-enable-extensible-kv-cache)
  fi

  VLLM_ARGS+=(--allowed-origins "$(effective_api_allowed_origins)")

  VLLM_ARGS+=(--long-prefill-token-threshold
    "${LONG_PREFILL_TOKEN_THRESHOLD:-$DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD}")
  VLLM_ARGS+=(--prefill-schedule-interval
    "${PREFILL_SCHEDULE_INTERVAL:-$DEFAULT_PREFILL_SCHEDULE_INTERVAL}")

  [[ -n "${PP_SIZE:-}" ]] && VLLM_ARGS+=(--pipeline-parallel-size "$PP_SIZE")

  [[ -n "${QUANTIZATION:-}" && "$MODEL_FAMILY" != nemochonk ]] && VLLM_ARGS+=(--quantization "$QUANTIZATION")
  if [[ "$MODEL_FAMILY" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then
    # The main QSA layers select NVFP4 in the SM75 runtime. Keep the
    # engine-wide dtype for auxiliary caches and the hybrid planner.
    VLLM_ARGS+=(--kv-cache-dtype fp8)
  elif [[ "$MODEL_FAMILY" == muse_glimmer && "${KV_CACHE_DTYPE:-}" == int4_group32_swa_fp16 ]]; then
    # Muse selects FP16 for its sliding layers before backend selection.
    VLLM_ARGS+=(--kv-cache-dtype int4_group32)
  elif [[ -n "${KV_CACHE_DTYPE:-}" ]]; then
    VLLM_ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
  fi
  [[ -n "${MAMBA_CACHE_MODE:-}" ]] && VLLM_ARGS+=(--mamba-cache-mode "$MAMBA_CACHE_MODE")
  [[ "${ENFORCE_EAGER:-0}" == "1" ]] && VLLM_ARGS+=(--enforce-eager)
  [[ "${NO_ASYNC_SCHEDULING:-0}" == "1" ]] && VLLM_ARGS+=(--no-async-scheduling)
  [[ "${DISABLE_HYBRID_KV_CACHE_MANAGER:-0}" == "1" ]] && VLLM_ARGS+=(--disable-hybrid-kv-cache-manager)
  [[ "$(normalize_bool "${ALLOW_KV_OVERSUBSCRIPTION:-0}")" == "1" ]] && VLLM_ARGS+=(--no-scheduler-reserve-full-isl)
  case "$(current_prefix_cache_label)" in
    disabled) VLLM_ARGS+=(--no-enable-prefix-caching) ;;
    enabled)
      VLLM_ARGS+=(--enable-prefix-caching)
      if [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
        VLLM_ARGS+=(--no-swa-bounded-replay)
      fi
      if [[ -n "${PREFIX_CACHE_RETENTION_INTERVAL:-}" ]]; then
        VLLM_ARGS+=(--prefix-cache-retention-interval "$PREFIX_CACHE_RETENTION_INTERVAL")
      elif [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
        VLLM_ARGS+=(--prefix-cache-retention-interval "$MAX_BATCHED_TOKENS")
      fi
      ;;
  esac
  if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
    VLLM_ARGS+=(--kv-transfer-config "$(disk_kv_transfer_config)")
  fi
  [[ "${ENABLE_PROMPT_TOKENS_DETAILS:-1}" == "1" ]] && VLLM_ARGS+=(--enable-prompt-tokens-details)
  [[ "$MODEL_FAMILY" == deepseek_v41 || "${LANGUAGE_MODEL_ONLY:-0}" == "1" ]] && VLLM_ARGS+=(--language-model-only)
  [[ "${SKIP_MM_PROFILING:-0}" == "1" ]] && VLLM_ARGS+=(--skip-mm-profiling)
  if [[ -n "${CUSTOM_ALL_REDUCE_MODE:-}" ]]; then
    custom_all_reduce_mode=$(normalize_custom_all_reduce_mode "$CUSTOM_ALL_REDUCE_MODE") || return 1
    [[ "$custom_all_reduce_mode" == "off" ]] && VLLM_ARGS+=(--disable-custom-all-reduce)
  elif [[ "${DISABLE_CUSTOM_ALL_REDUCE:-0}" == "1" ]]; then
    VLLM_ARGS+=(--disable-custom-all-reduce)
  fi
  [[ "${DISABLE_LOG_STATS:-0}" == "1" ]] && VLLM_ARGS+=(--disable-log-stats)
  [[ -n "${ATTENTION_BACKEND:-}" ]] && VLLM_ARGS+=(--attention-backend "$ATTENTION_BACKEND")
  if [[ -n "${REASONING_PARSER:-}" ]] && ! reasoning_parser_is_disabled; then
    VLLM_ARGS+=(--reasoning-parser "$REASONING_PARSER")
  fi
  [[ -n "${DEFAULT_CHAT_TEMPLATE_KWARGS:-}" ]] && VLLM_ARGS+=(--default-chat-template-kwargs "$DEFAULT_CHAT_TEMPLATE_KWARGS")
  [[ -n "${TOOL_PARSER_PLUGIN:-}" ]] && VLLM_ARGS+=(--tool-parser-plugin "$TOOL_PARSER_PLUGIN")
  [[ -n "${TOOL_CALL_PARSER:-}" ]] && VLLM_ARGS+=(--tool-call-parser "$TOOL_CALL_PARSER")
  [[ "${ENABLE_AUTO_TOOL_CHOICE:-0}" == "1" ]] && VLLM_ARGS+=(--enable-auto-tool-choice)
  local additional_config=${ADDITIONAL_CONFIG_JSON:-}
  if [[ -n "$additional_config" || "$MODEL_FAMILY" == qwen4_moe || "${QWEN4_LOOP:-0}" == 1 ]]; then
    additional_config=$(python3 - "$additional_config" "$MODEL_FAMILY" "${QWEN4_MOE_TOP_K:-}" "${QWEN4_MOE_NORM_CALIBRATION:-none}" "$(sm75_features_enabled && printf 1 || printf 0)" "${QWEN4_LOOP:-0}" "${QWEN4_LOOP_ADAPTER:-}" <<'PY'
import json
import sys

raw, family, top_k, calibration, sm75_enabled, loop_enabled, adapter = sys.argv[1:]
if raw.strip():
    try:
        config = json.loads(raw)
    except ValueError as exc:
        print(f"ERROR: ADDITIONAL_CONFIG_JSON is not valid JSON: {exc}", file=sys.stderr)
        raise SystemExit(1)
else:
    config = {}

if sm75_enabled == "1":
    if not isinstance(config, dict):
        if (loop_enabled == "1") or (family == "qwen4_moe" and top_k):
            raise SystemExit("ERROR: Additional config JSON must contain an object.")
        print(raw)
        raise SystemExit(0)
    if loop_enabled == "1":
        config.setdefault("gdn_prefill_backend", "flashqla_legacy")
        config["qwen4_loop_adapter"] = adapter
    if top_k and family == "qwen4_moe":
        config["qwen4_moe"] = {"top_k": int(top_k), "norm_calibration": calibration}
    if family == "qwen4_moe":
        config.setdefault("gdn_prefill_backend", "flashqla_legacy")
    elif "qwen4_moe" in config:
        del config["qwen4_moe"]
    print(json.dumps(config) if config else "")
    raise SystemExit(0)

if not raw.strip():
    raise SystemExit(0)


drop = object()


def clean(item):
    if isinstance(item, dict):
        result = {}
        for key, value in item.items():
            lowered = str(key).lower()
            if lowered in {"qwen4_loop_adapter", "qwen4_moe", "use_breakable_cudagraph"} or "sm75" in lowered:
                continue
            if lowered == "gdn_prefill_backend" and str(value).lower() == "flashqla_legacy":
                continue
            cleaned = clean(value)
            if cleaned is not drop:
                result[key] = cleaned
        return result
    if isinstance(item, list):
        return [value for value in (clean(child) for child in item) if value is not drop]
    if isinstance(item, str):
        lowered = item.lower()
        if lowered == "flashqla_legacy" or lowered.startswith("vllm_sm75"):
            return drop
    return item


sanitized = clean(config)
if sanitized != config:
    print(json.dumps(sanitized) if sanitized else "")
else:
    print(raw)
PY
) || return 1
  fi
  [[ -n "$additional_config" ]] && VLLM_ARGS+=(--additional-config "$additional_config")
  [[ -n "${HF_OVERRIDES_JSON:-}" ]] && VLLM_ARGS+=(--hf-overrides "$HF_OVERRIDES_JSON")

  if [[ -n "${MM_LIMIT_JSON:-}" ]]; then
    VLLM_ARGS+=(--limit-mm-per-prompt "$MM_LIMIT_JSON")
  elif [[ "$MODEL_FAMILY" == gemma* ]]; then
    VLLM_ARGS+=(--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}')
  fi
  if [[ -n "$mm_processor_kwargs" ]]; then
    VLLM_ARGS+=(--mm-processor-kwargs "$mm_processor_kwargs")
  fi

  if sm75_features_enabled && [[ "$MODEL_FAMILY" == qwen* && -z "$additional_config" ]]; then
    VLLM_ARGS+=(--additional-config '{"gdn_prefill_backend":"flashqla_legacy"}')
  fi

  if [[ -n "${CHAT_TEMPLATE_PRESET:-}" ]]; then
    local resolved_template
    if resolved_template=$(resolve_template_file "$CHAT_TEMPLATE_PRESET"); then
      CHAT_TEMPLATE_FILE="$resolved_template"
    fi
  fi
  [[ -n "${CHAT_TEMPLATE_FILE:-}" ]] && VLLM_ARGS+=(--chat-template "$CHAT_TEMPLATE_FILE")

  local spec_method spec_tokens generated_speculative_config
  spec_method=$(effective_speculative_method)
  spec_tokens=$(effective_speculative_tokens)
  if [[ "$spec_tokens" =~ ^[0-9]+$ ]] && (( spec_tokens > 0 )) && \
     [[ -n "${PER_REQUEST_SPEC_DECODE_METRICS:-}" && "${PER_REQUEST_SPEC_DECODE_METRICS:-}" != "none" ]]; then
    VLLM_ARGS+=(--per-request-spec-decode-metrics "$PER_REQUEST_SPEC_DECODE_METRICS")
  fi
  if [[ -n "${SPECULATIVE_CONFIG:-}" ]]; then
    VLLM_ARGS+=(--speculative-config "$SPECULATIVE_CONFIG")
  elif [[ -n "$spec_method" && "$spec_tokens" =~ ^[0-9]+$ ]] && (( spec_tokens > 0 )); then
    generated_speculative_config=$(build_generated_speculative_config \
      "$spec_method" "$spec_tokens" "$(effective_speculative_attention_backend)" "$(effective_speculative_use_local_argmax_reduction)" "$(effective_speculative_draft_sample_method)")
    VLLM_ARGS+=(--speculative-config "$generated_speculative_config")
  fi

  # Graph/compilation policy: GRAPH_POLICY=eager emits no --compilation-config;
  # explicit piecewise/full_decode_only/full_and_piecewise override the route
  # default; auto follows the route-recommended policy. COMPILATION_CONFIG_JSON
  # wins over GRAPH_POLICY (an explicit conflicting graph override is rejected
  # during validation).
  # In-process (tests / library callers) may set MODE without calling
  # apply_runtime_policy; apply the deprecated preset here only for still-unset
  # axes so build_args reflects the intended legacy behavior.
  if [[ -n "${MODE:-}" ]]; then
    local _ba_mode=${MODE:-}
    runtime_policy_apply_legacy_mode "$_ba_mode" "MODE" || return 1
    unset MODE || true
  fi
  local cudagraph_mode graph_policy_now graph_mode_effective
  graph_policy_now=$(graph_policy_value)
  # Stale ENFORCE_EAGER from an earlier run in this process must not disable
  # graphs unless the active policy is eager (apply_runtime_policy sets it).
  if [[ "$graph_policy_now" != eager && "${SAFETY_DIAGNOSTICS:-0}" != 1 ]]; then
    ENFORCE_EAGER=0
  fi
  if [[ -n "${COMPILATION_CONFIG_JSON:-}" ]]; then
    VLLM_ARGS+=(--compilation-config "$COMPILATION_CONFIG_JSON")
  elif mode_is_safe || [[ "$graph_policy_now" == eager ]] || [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then
    :
  elif ! graph_mode_effective=$(graph_cudagraph_mode "$spec_tokens" "$spec_method"); then
    return 1
  elif [[ "$graph_policy_now" == piecewise || "$graph_policy_now" == full_decode_only || "$graph_policy_now" == full_and_piecewise ]]; then
    case "$graph_mode_effective" in
      PIECEWISE)
        if [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
          local qlen=$((spec_tokens + 1))
          if [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
            local sizes
            sizes=$(seq -s, "$qlen" "$qlen" "$((MAX_NUM_SEQS * qlen))")
            VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"use_breakable_cudagraph\":true,\"cudagraph_mode\":\"PIECEWISE\",\"cudagraph_capture_sizes\":[$sizes]}")
          else
            VLLM_ARGS+=(--compilation-config '{"cudagraph_mode":"PIECEWISE"}')
          fi
        else
          VLLM_ARGS+=(--compilation-config '{"cudagraph_mode":"PIECEWISE"}')
        fi
        ;;
      FULL_DECODE_ONLY)
        if [[ "$MODEL_FAMILY" == muse_glimmer && "$spec_method" == dflash ]]; then
          local sizes
          sizes=$(seq -s, 1 "$MAX_NUM_SEQS")
          VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$sizes]}")
        else
          VLLM_ARGS+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}')
        fi
        ;;
      FULL_AND_PIECEWISE)
        if [[ "${MODEL_FAMILY:-}" == nemochonk ]]; then
          local prefill_sizes decode_sizes
          prefill_sizes=$(nemochonk_prefill_capture_sizes)
          decode_sizes=$(nemochonk_decode_capture_sizes)
          VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"use_breakable_cudagraph\":true,\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"prefill_cudagraph_capture_token_sizes\":[$prefill_sizes],\"decode_cudagraph_capture_request_sizes\":[$decode_sizes]}")
        else
          VLLM_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}')
        fi
        ;;
      *) return 1 ;;
    esac
  elif [[ "$MODEL_FAMILY" == nemochonk && ( "$spec_method" == mtp ||
          ( "${PP_SIZE:-1}" == 4 && -z "${NEMO_KV_GPU_MIB:-}" ) ) ]]; then
    local prefill_sizes decode_sizes
    prefill_sizes=$(nemochonk_prefill_capture_sizes)
    decode_sizes=$(nemochonk_decode_capture_sizes)
    VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"use_breakable_cudagraph\":true,\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"prefill_cudagraph_capture_token_sizes\":[$prefill_sizes],\"decode_cudagraph_capture_request_sizes\":[$decode_sizes]}")
  elif [[ "$MODEL_FAMILY" == nemochonk && -n "${NEMO_KV_GPU_MIB:-}" && "$spec_method" == none ]]; then
    VLLM_ARGS+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}')
  elif [[ "$MODEL_FAMILY" == deepseek_v41 ]]; then
    local sizes query_len=$((spec_tokens + 1))
    sizes=$(seq -s, "$query_len" "$query_len" "$((MAX_NUM_SEQS * query_len))")
    VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"use_breakable_cudagraph\":true,\"cudagraph_mode\":\"PIECEWISE\",\"cudagraph_capture_sizes\":[$sizes]}")
  elif [[ "$MODEL_FAMILY" == qwen4_moe && "$graph_policy_now" == auto ]] ||
       [[ "$MODEL_FAMILY" == qwen4_moe && "$graph_policy_now" == default && ( "$spec_tokens" =~ ^[0-9]+$ && (( spec_tokens > 0 )) || -n "${SPECULATIVE_CONFIG:-}" ) ]] ||
       { [[ "$MODEL_FAMILY" == qwen4_moe ]] && [[ "$graph_policy_now" == default ]] && [[ "$graph_mode_effective" == PIECEWISE ]]; }; then
    # auto: Qwen4 keeps the exact legacy fast JSON
    # ({"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}); default: PIECEWISE
    # only for speculative routes.
    if [[ "$graph_policy_now" == auto && "$graph_mode_effective" == FULL_DECODE_ONLY ]]; then
      VLLM_ARGS+=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}')
    elif [[ -n "$graph_mode_effective" ]]; then
      VLLM_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"$graph_mode_effective\"}")
    fi
  elif [[ "$MODEL_FAMILY" == muse_glimmer && "$spec_method" == dflash && "${ENFORCE_EAGER:-0}" != 1 ]] ||
       { [[ -n "${FLASH_NEXT_ROUTE:-}" ]] && [[ "$graph_policy_now" == auto || "$graph_mode_effective" == FULL_DECODE_ONLY ]] && [[ "${ENFORCE_EAGER:-0}" != 1 ]]; }; then
    local sizes
    sizes=$(seq -s, 1 "$MAX_NUM_SEQS")
    VLLM_ARGS+=(--compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"decode_cudagraph_capture_request_sizes\":[$sizes]}")
  else
    cudagraph_mode=$(graph_cudagraph_mode "$spec_tokens" "$spec_method") || return 1
    if [[ -n "$cudagraph_mode" ]]; then
      VLLM_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"$cudagraph_mode\"}")
    fi
  fi

  if [[ -n "${OPTIMIZATION_LEVEL:-}" ]]; then
    local arg updated opt_json
    local idx=0 found=0
    local -a patched_args=()
    while (( idx < ${#VLLM_ARGS[@]} )); do
      arg=${VLLM_ARGS[$idx]}
      if [[ "$arg" == "--compilation-config" && $((idx + 1)) -lt ${#VLLM_ARGS[@]} ]]; then
        updated=$(python3 -c '
import json, sys
raw, level = sys.argv[1], int(sys.argv[2])
config = json.loads(raw) if raw.strip() else {}
if not isinstance(config, dict):
    raise SystemExit("compilation config must be a JSON object")
config["mode"] = level
print(json.dumps(config, separators=(",", ":")))
' "${VLLM_ARGS[$((idx + 1))]}" "$OPTIMIZATION_LEVEL") || return 1
        patched_args+=("$arg" "$updated")
        idx=$((idx + 2))
        found=1
      else
        patched_args+=("$arg")
        idx=$((idx + 1))
      fi
    done
    if [[ "$found" != 1 ]]; then
      opt_json=$(printf '{"mode":%d}' "$OPTIMIZATION_LEVEL")
      patched_args+=(--compilation-config "$opt_json")
    fi
    VLLM_ARGS=("${patched_args[@]}")
  fi
}

run_performance_helper() {
  docker_runtime_options || return 1
  docker_runtime_mount "$1" readonly || return 1
  docker_runtime_mount "$MODEL_DIR" readonly || return 1
  "$VLLM_DOCKER_COMMAND" run --rm "${DOCKER_RUNTIME_OPTIONS[@]}" \
    --entrypoint python3 "$VLLM_DOCKER_IMAGE" "$@"
}

flash_next_docker_entrypoint() {
  SERVER_ENTRYPOINT=()
  SERVER_COMMAND=()
  if [[ -n "${FLASH_NEXT_ROUTE:-}" ]]; then
    SERVER_ENTRYPOINT=(--entrypoint python3)
    SERVER_COMMAND=(-m vllm_sm75_flash_next)
  fi
}

# Preserve tools/docker_runtime.sh's docker_server_options under an alias and
# pass the resolved tuning flag (0|1). The explicit axis value (auto|0|1)
# stays available for print_review/validation.
if declare -F docker_server_options >/dev/null 2>&1; then
  eval "$(declare -f docker_server_options | sed '1s/docker_server_options/docker_runtime_server_options/')"
  docker_server_options() {
    # Explicit callers (tests / older code) may set QWEN4_SM75_TUNING=1
    # directly; otherwise use the resolved flag computed by build_args.
    local tuning_flag=${QWEN4_SM75_TUNING_RESOLVED:-0}
    [[ "${QWEN4_SM75_TUNING:-auto}" == 1 ]] && tuning_flag=1
    QWEN4_SM75_TUNING="$tuning_flag" docker_runtime_server_options "$@"
  }
fi

start_server_process() {
  local pid_file=$1 log_file=$2 container
  local -a detach=(nohup)
  if command -v setsid >/dev/null 2>&1; then
    detach+=(setsid)
  fi
  docker_server_options || return 1
  flash_next_docker_entrypoint
  if [[ -e "${pid_file}.container" ]]; then
    docker_stop_service "$pid_file" || return 1
  fi
  docker_check_gpu_peers "$log_file" || return 1
  container=$("$VLLM_DOCKER_COMMAND" create "${DOCKER_RUNTIME_OPTIONS[@]}" \
    "${SERVER_ENTRYPOINT[@]}" "$VLLM_DOCKER_IMAGE" "${SERVER_COMMAND[@]}" "${VLLM_ARGS[@]}" 2>>"$log_file") || {
    tail -n 20 "$log_file" >&2
    return 1
  }
  printf '%s\n' "$container" >"${pid_file}.container" || {
    "$VLLM_DOCKER_COMMAND" rm "$container" >/dev/null
    return 1
  }
  "${detach[@]}" "$VLLM_DOCKER_COMMAND" start --attach "$container" >>"$log_file" 2>&1 &
  CURRENT_SERVER_PID=$!
  printf '%s\n' "$CURRENT_SERVER_PID" >"$pid_file"
}

server_command_summary() {
  flash_next_docker_entrypoint
  printf '%q ' "$VLLM_DOCKER_COMMAND" run --network host
  muse_runtime_options
  if ((${#MUSE_RUNTIME_OPTIONS[@]})); then
    printf '%q ' "${MUSE_RUNTIME_OPTIONS[@]}"
  fi
  if sm75_features_enabled && [[ "$MODEL_FAMILY" == nemochonk ]]; then
    printf '%q ' \
      --env "VLLM_NEMO_FLASHINFER_STAGING_MIB=$RESOLVED_NEMO_FLASHINFER_STAGING_MIB" \
      --env "VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS=$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS"
    if [[ -n "${NEMO_PP_LAYER_PARTITION:-}" ]]; then
      printf '%q ' --env "VLLM_PP_LAYER_PARTITION=$NEMO_PP_LAYER_PARTITION"
    fi
  fi
  if sm75_features_enabled && [[ "$MODEL_FAMILY" == inkling2 ]]; then
    printf '%q ' --env "VLLM_INKLING_PREFIX_TILE=$RESOLVED_INKLING_PREFIX_TILE"
  fi
  if [[ -n "${NCCL_P2P_LEVEL:-}" ]]; then
    printf '%q ' --env "NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL"
  fi
  if [[ -n "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-}" ]]; then
    printf '%q ' --env "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"
  fi
  if sm75_features_enabled && [[ "$(current_prefix_cache_next_turn_label)" == on ]]; then
    printf '%q ' --env VLLM_SWA_NEXT_TURN_RETENTION=1
  fi
  printf '%q ' "${SERVER_ENTRYPOINT[@]}" "$VLLM_DOCKER_IMAGE"
  printf '%q ' "${SERVER_COMMAND[@]}" "${VLLM_ARGS[@]}"
}

startup_status_line() {
  local log_file=$1
  [[ -s "$log_file" ]] || {
    printf 'waiting for first log line'
    return 0
  }
  tail -n 30 "$log_file" 2>/dev/null |
    awk '
      NF {
        line=$0
      }
      END {
        if (line == "") {
          exit
        }
        worker = ""
        if (match(line, /(worker_tp[0-9]+|Worker[^ :]*|TP[0-9]+)/)) {
          worker = substr(line, RSTART, RLENGTH)
        }
        sub(/^.*(INFO|WARNING|ERROR)[^:]*:[[:space:]]*/, "", line)
        if (worker != "") {
          print "(" worker " " line ")"
        } else {
          print line
        }
      }
    ' |
    tr '\t\r\n' '   ' |
    sed -E 's/[[:space:]]+/ /g; s/^[[:space:]]+|[[:space:]]+$//g' |
    cut -c1-100
}

startup_stage() {
  local log_file=$1

  if grep -qE 'Uvicorn running|Application startup complete|Started server process' "$log_file" 2>/dev/null; then
    printf 'Starting API server'
  elif grep -qE 'Capturing CUDA graphs|CUDA graph' "$log_file" 2>/dev/null; then
    printf 'Capturing CUDA graphs'
  elif grep -qE 'Loading model|Loading weights|model weights|safetensors|shard' "$log_file" 2>/dev/null; then
    printf 'Loading model weights'
  elif grep -qE 'Initializing|init|Engine' "$log_file" 2>/dev/null; then
    printf 'Initializing engine'
  else
    printf 'Starting process'
  fi
}

startup_progress_percent() {
  local elapsed=$1
  local timeout=$2
  local log_file=$3
  local percent

  if grep -qE 'Uvicorn running|Application startup complete' "$log_file" 2>/dev/null; then
    echo 95
    return 0
  fi
  if grep -qE 'Capturing CUDA graphs|CUDA graph' "$log_file" 2>/dev/null; then
    echo 75
    return 0
  fi
  if grep -qE 'Loading model|Loading weights|model weights|safetensors|shard' "$log_file" 2>/dev/null; then
    echo 45
    return 0
  fi
  percent=$((elapsed * 90 / timeout))
  (( percent < 5 )) && percent=5
  (( percent > 90 )) && percent=90
  echo "$percent"
}

progress_bar() {
  local percent=$1
  local width=${2:-32}
  local filled empty
  filled=$((percent * width / 100))
  empty=$((width - filled))
  printf '['
  printf '%*s' "$filled" '' | tr ' ' '#'
  printf '%*s' "$empty" '' | tr ' ' '-'
  printf '] %3s%%' "$percent"
}

render_startup_progress() {
  local log_file=$1
  local elapsed=$2
  local timeout=$3
  local frame=$4
  local percent stage hint

  percent=$(startup_progress_percent "$elapsed" "$timeout" "$log_file")
  stage=$(startup_stage "$log_file")
  hint=$(startup_status_line "$log_file")

  {
    clear
    banner
    echo "Starting service"
    echo
    printf '  Progress: %s %s\n' "$(progress_bar "$percent")" "$frame"
    printf '  Time:     %ss / %ss\n' "$elapsed" "$timeout"
    printf '  Stage:    %s\n' "$stage"
    printf '  Status:   %s\n' "$hint"
    echo
    echo "Full startup log is still written to:"
    echo "  $log_file"
  } >/dev/tty
}

wait_for_ready() {
  local log_file=$1
  local url_host=$2
  local deadline=$((SECONDS + START_TIMEOUT))
  local fatal_regex='RuntimeError|ValueError|NotImplementedError|CUDA error|OutOfMemoryError|No supported config format|EngineCore encountered a fatal error|EngineDeadError'
  local pid=""
  local start_seconds=$SECONDS
  local frames=('|' '/' '-' '\\')
  local frame=0 hint elapsed last_notice=0
  if [[ -n "${CURRENT_SERVER_PID:-}" ]]; then
    pid="$CURRENT_SERVER_PID"
  fi

  while (( SECONDS < deadline )); do
    if curl -fsS "http://${url_host}:${PORT}/health" >/dev/null 2>&1; then
      if is_tty; then
        render_startup_progress "$log_file" "$((SECONDS - start_seconds))" "$START_TIMEOUT" "OK"
        printf 'Startup complete after %ss.\n' "$((SECONDS - start_seconds))" >/dev/tty
      fi
      return 0
    fi
    if grep -E "$fatal_regex" "$log_file" >/dev/null 2>&1; then
      if is_tty; then
        render_startup_progress "$log_file" "$((SECONDS - start_seconds))" "$START_TIMEOUT" "!"
        printf 'Startup failed.\n' >/dev/tty
      fi
      return 1
    fi
    if [[ -n "$pid" && ! -d "/proc/$pid" ]]; then
      if is_tty; then
        render_startup_progress "$log_file" "$((SECONDS - start_seconds))" "$START_TIMEOUT" "!"
        printf 'Startup failed: process exited.\n' >/dev/tty
      fi
      return 1
    fi
    elapsed=$((SECONDS - start_seconds))
    hint=$(startup_status_line "$log_file")
    if is_tty; then
      render_startup_progress "$log_file" "$elapsed" "$START_TIMEOUT" "${frames[$frame]}"
      frame=$(((frame + 1) % ${#frames[@]}))
    elif (( elapsed - last_notice >= 30 )); then
      echo "Starting server... elapsed=${elapsed}s | status=$hint"
      last_notice=$elapsed
    fi
    if startup_can_read_tty; then
      printf '\n  Press Esc to cancel startup.\n' >/dev/tty
      if read_startup_cancel_request; then
        return 130
      fi
    else
      sleep 2
    fi
  done
  if is_tty; then
    render_startup_progress "$log_file" "$START_TIMEOUT" "$START_TIMEOUT" "!"
    printf 'Startup timed out after %ss.\n' "$START_TIMEOUT" >/dev/tty
  fi
  return 2
}

startup_can_read_tty() {
  local pgid tpgid
  [[ -t 0 && "${NON_INTERACTIVE:-0}" != 1 ]] || return 1
  pgid=$(ps -o pgid= -p "$$" 2>/dev/null) || return 1
  tpgid=$(ps -o tpgid= -p "$$" 2>/dev/null) || return 1
  [[ "${pgid//[[:space:]]/}" == "${tpgid//[[:space:]]/}" ]]
}

read_startup_cancel_request() {
  local key answer
  IFS= read -rsn1 -t 2 key </dev/tty || return 1
  [[ "$key" == $'\x1b' ]] || return 1
  printf '\n' >/dev/tty
  answer=$(read_line_with_esc "Terminate startup and stop the new service? [y/N]: ") || return 1
  [[ "${answer,,}" == y || "${answer,,}" == yes ]]
}

cold_compile_admission_failure() {
  local log_file=$1

  [[ "${VLLM_COMPILE_PREWARM_RETRY:-0}" != "1" ]] || return 1
  [[ "${VLLM_COMPILE_PREWARM:-1}" != "0" ]] || return 1
  [[ -s "$log_file" ]] || return 1

  grep -qE 'To serve at least one request.*max seq len|estimated maximum model length is [0-9]+' "$log_file" 2>/dev/null || return 1
  grep -qE 'Compiling a graph|Cache the graph of compile range|saved AOT compiled function|Dynamo bytecode transform time' "$log_file" 2>/dev/null || return 1
  return 0
}

cold_compile_prewarm_len() {
  local log_file=$1
  local target=${MAX_MODEL_LEN:-0}
  local estimate len

  [[ "$target" =~ ^[0-9]+$ && "$target" -gt 0 ]] || return 1
  estimate=$(grep -Eo 'estimated maximum model length is [0-9]+' "$log_file" 2>/dev/null | awk '{print $NF}' | tail -n 1)
  if [[ "$estimate" =~ ^[0-9]+$ && "$estimate" -gt 4096 ]]; then
    len=$((estimate - 4096))
  else
    len=$((target * 4 / 5))
  fi
  (( len > 4096 )) || return 1
  len=$((len / 1024 * 1024))
  (( len >= 4096 && len < target )) || return 1
  echo "$len"
}

run_compile_prewarm() {
  local host_arg=$1
  local url_host=$2
  local prewarm_len=$3
  local original_len=$MAX_MODEL_LEN
  local original_name=$SERVED_NAME
  local original_pid=${CURRENT_SERVER_PID:-}
  local prewarm_name prewarm_safe prewarm_log prewarm_pid_file ready_rc=0 cleanup_rc=0

  prewarm_name="${SERVED_NAME}-compile-prewarm-${prewarm_len}"
  prewarm_safe=$(printf '%s' "$prewarm_name" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/_*$//')
  [[ -n "$prewarm_safe" ]] || prewarm_safe="vllm-compile-prewarm"
  prewarm_log="$LOG_DIR/vllm-${prewarm_safe}-${STAMP}.log"
  prewarm_pid_file="$LOG_DIR/vllm-${prewarm_safe}.pid"

  MAX_MODEL_LEN=$prewarm_len
  SERVED_NAME=$prewarm_name
  build_args "$host_arg"

  {
    echo "============================================================"
    echo "$PROJECT_NAME v$VERSION compile prewarm"
    echo "Launch time: $(date '+%F %T %Z')"
    echo "Original served name: $original_name"
    echo "Original max model len: $original_len"
    echo "Prewarm max model len: $prewarm_len"
    echo "Model: $MODEL_DIR"
    echo "Runtime policy: safety=${SAFETY_DIAGNOSTICS:-0} graph=${GRAPH_POLICY:-auto} tuning=${QWEN4_SM75_TUNING:-auto} hc-sp=${QWEN4_HC_SP:-auto} live-metrics=${LIVE_METRICS:-1}"
    echo "GPU devices: ${GPU_DEVICES:-}"
    echo "Arch mode: ${EFFECTIVE_ARCH_MODE:-sm75_native}"
    echo "Selected GPU caps: ${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown} (${EFFECTIVE_GPU_ARCH_CLASS:-unknown})"
    echo "Ignored SM75 settings: $(sm75_ignored_settings_label)"
    echo "Parallel layout: DP${DP_SIZE:-1} x TP${TP_SIZE:-1} x PP${PP_SIZE:-1}"
    echo "DP/TP/PP rank layout: $(format_tp_rank_groups "${GPU_DEVICES:-}" "${TP_SIZE:-1}" "${DP_SIZE:-1}" || true)"
    echo "Command: $(server_command_summary)"
    echo "============================================================"
  } > "$prewarm_log"

  echo
  echo "Cold compile admission failure detected."
  echo "Running compile prewarm at max_model_len=$prewarm_len, then retrying the original $original_len context."
  echo "  Prewarm log: $prewarm_log"

  start_server_process "$prewarm_pid_file" "$prewarm_log" || {
    MAX_MODEL_LEN=$original_len
    SERVED_NAME=$original_name
    return 1
  }

  wait_for_ready "$prewarm_log" "$url_host" || ready_rc=$?
  if [[ "$ready_rc" == "130" ]]; then
    cleanup_cancelled_launch "$prewarm_pid_file" || cleanup_rc=1
  else
    cleanup_failed_launch "$prewarm_pid_file" || true
  fi

  MAX_MODEL_LEN=$original_len
  SERVED_NAME=$original_name
  CURRENT_SERVER_PID=$original_pid
  build_args "$host_arg"

  if [[ "$ready_rc" == "130" ]]; then
    [[ "$cleanup_rc" == 0 ]] || return 131
    return 130
  fi
  if [[ "$ready_rc" == "0" ]]; then
    echo "Compile prewarm: OK"
    return 0
  fi

  echo "Compile prewarm failed. See: $prewarm_log" >&2
  return 1
}

smoke_test() {
  local url_host=$1
  local model_id model_output
  model_output=$(python3 - "$url_host" "$PORT" <<'PY'
import json
import sys
import urllib.request

host, port = sys.argv[1], sys.argv[2]
with urllib.request.urlopen(f"http://{host}:{port}/v1/models", timeout=30) as resp:
    data = json.load(resp)
items = data.get("data") or []
if not items:
    raise SystemExit("no model returned")
print(items[0]["id"])
PY
)
  # Runtime sitecustomize hooks may print diagnostic lines on Python startup.
  model_id=$(printf '%s\n' "$model_output" | tail -n 1)

  python3 - "$url_host" "$PORT" "$model_id" "${MODEL_FAMILY:-}" <<'PY'
import json
import sys
import urllib.error
import urllib.request

host, port, model_id, model_family = sys.argv[1:]
payload = {
    "model": model_id,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": False,
}
if model_family == "nemochonk":
    # Mistral's native tokenizer rejects per-request chat template kwargs.
    payload.update(max_tokens=256, include_reasoning=False)
else:
    payload["chat_template_kwargs"] = {"enable_thinking": False}
req = urllib.request.Request(
    f"http://{host}:{port}/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.load(resp)
except urllib.error.HTTPError as exc:
    raise SystemExit(
        f"Smoke request HTTP {exc.code}: "
        f"{exc.read(4096).decode(errors='replace')}"
    ) from None
msg = data["choices"][0]["message"]
text = (
    msg.get("content")
    or msg.get("reasoning_content")
    or msg.get("reasoning")
    or ""
)
text = str(text).strip()
if not text:
    raise SystemExit("empty smoke response")
print(text.replace("\n", " ")[:120])
PY
}

clear_startup_performance_state() {
  LAST_PERF_STATUS=""
  LAST_PERF_NOTE=""
  LAST_PERF_LABEL=""
  LAST_PERF_PREFILL_MEAN=""
  LAST_PERF_PREFILL_MEDIAN=""
  LAST_PERF_DECODE_MEAN=""
  LAST_PERF_DECODE_MEDIAN=""
  LAST_PERF_SAMPLES=""
  LAST_PERF_LONG_PREFILL=""
  LAST_PERF_LONG_DECODE=""
  LAST_PERF_CONCURRENCY=""
  LAST_PERF_CONCURRENCY_PREFILL=""
  LAST_PERF_CONCURRENCY_DECODE=""
  LAST_PERF_CONCURRENCY_WINDOW=""
  LAST_PERF_CONCURRENCY_NOTE=""
}

startup_performance_helper_path() {
  local candidate
  # The bundled helper implements this launcher's benchmark arguments.
  for candidate in "$MANAGER_ROOT/tools/profile_request.py" "$RUNTIME_ROOT/tools/profile_request.py"; do
    if [[ -f "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

startup_performance_eligibility_reason() {
  local helper

  if ! [[ "${MAX_MODEL_LEN:-}" =~ ^[0-9]+$ ]] || (( MAX_MODEL_LEN < 4224 )); then
    printf '%s\n' "unavailable: MAX_MODEL_LEN must be at least 4224 for the fixed 4K/128 lane"
    return 1
  fi
  if ! helper=$(startup_performance_helper_path); then
    printf '%s\n' "unavailable: tools/profile_request.py was not found under RUNTIME_ROOT or the launcher root"
    return 1
  fi
}

startup_performance_prefix_cache_label() {
  if [[ "$(current_prefix_cache_label)" == disabled ]]; then
    printf '%s\n' "prefix cache disabled"
  else
    printf '%s\n' "prefix cache enabled (unique benchmark prefixes)"
  fi
}

run_startup_performance_sample() {
  local helper=$1 url_host=$2 prompt_tokens=$3 generation_tokens=$4 label=$5 variant=$6
  local concurrency=${7:-1}
  local -a extra_args=()
  if [[ "$MODEL_FAMILY" == deepseek_v41 ]] || (( concurrency > 1 )); then
    # Eager GGUF prefill and queued concurrent requests may be idle for minutes.
    extra_args+=(--read-timeout 1800)
  fi
  if (( concurrency > 1 )); then
    extra_args+=(--concurrency "$concurrency")
  fi
  if [[ "$MODEL_FAMILY" == nemochonk ]]; then
    extra_args+=(--tokenizer-mode mistral)
  fi
  run_performance_helper "$helper" \
    --model-dir "$MODEL_DIR" --served-name "$SERVED_NAME" \
    --base-url "http://${url_host}:${PORT}/v1" --endpoint completions \
    --prompt-tokens "$prompt_tokens" --gen-tokens "$generation_tokens" \
    --label "$label" --prompt-variant "$variant" --out /dev/null \
    --ignore-eos --repeat-text " 1 2 3 4" --pre-warmup "${extra_args[@]}"
}

startup_performance_sample_values() {
  local result=$1
  local expected_prompt=${2:-4096}
  local expected_completion=${3:-128}
  local expected_concurrency=${4:-1}

  printf '%s' "$result" | python3 -c '
import json
import math
import sys

raw = sys.stdin.read()
decoder = json.JSONDecoder()
record = None
for index, char in enumerate(raw):
    if char != "{":
        continue
    try:
        value, _ = decoder.raw_decode(raw, index)
    except json.JSONDecodeError:
        continue
    if isinstance(value, dict) and "prefill_tok_s" in value and "decode_tok_s" in value:
        record = value

if record is None:
    raise SystemExit("benchmark helper returned no JSON performance record")
if record.get("concurrency", 1) != int(sys.argv[3]):
    raise SystemExit("benchmark helper returned an unexpected concurrency")
if record.get("error"):
    raise SystemExit("request error: {}".format(record.get("error")))
if record.get("http_status") != 200 or not record.get("stream_done"):
    raise SystemExit("request did not complete a successful stream")
if record.get("prompt_tokens") != int(sys.argv[1]) or record.get("completion_tokens") != int(sys.argv[2]):
    raise SystemExit(
        "expected exactly {}/{} prompt/completion tokens, got "
        .format(int(sys.argv[1]), int(sys.argv[2])) +
        "{}/{}".format(record.get("prompt_tokens"), record.get("completion_tokens"))
    )
if record.get("repeat_text_matches") is not True:
    raise SystemExit("completion did not continue the repeated 1 2 3 4 sequence")

prefill = record.get("prefill_tok_s")
decode = record.get("decode_tok_s")
if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
           for value in (prefill, decode)):
    raise SystemExit("benchmark helper returned invalid throughput values")
if int(sys.argv[3]) > 1:
    window = record.get("decode_s")
    if not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0:
        raise SystemExit("benchmark helper returned an invalid shared decode window")
    print(f"{prefill:.6f}\t{decode:.6f}\t{window:.6f}")
else:
    print(f"{prefill:.6f}\t{decode:.6f}")
' "$expected_prompt" "$expected_completion" "$expected_concurrency"
}

startup_performance_statistics() {
  python3 - "$@" <<'PY'
import statistics
import sys

values = [float(value) for value in sys.argv[1:]]
if len(values) != 6:
    raise SystemExit("expected three prefill and three decode samples")
prefill = values[:3]
decode = values[3:]
print(
    f"{statistics.mean(prefill):.2f}\t{statistics.median(prefill):.2f}\t"
    f"{statistics.mean(decode):.2f}\t{statistics.median(decode):.2f}"
)
PY
}

record_startup_performance_helper_error() {
  local log_file="${LOG_DIR}/startup-performance-${STAMP}.log"
  local -n note=${2:-LAST_PERF_NOTE}
  if printf '%s\n' "$1" >> "$log_file"; then
    note+=" (details in $log_file)"
  fi
  printf '  %s\n' "$note"
}

run_startup_performance_test() {
  local url_host=$1
  local helper
  local -a prefill_samples=() decode_samples=()
  local run result values prefill decode statistics

  helper=$(startup_performance_helper_path) || {
    LAST_PERF_STATUS=unavailable
    LAST_PERF_NOTE="unavailable: tools/profile_request.py was not found"
    return 1
  }

  echo
  local cache_label
  cache_label=$(startup_performance_prefix_cache_label)
  echo "Running 4K/128 performance test (3 sequential requests, repeating 1 2 3 4, ${cache_label})..."
  for run in 1 2 3; do
    printf '  Sample %d/3... ' "$run"
    if ! result=$(run_startup_performance_sample "$helper" "$url_host" \
      4096 128 "launcher-startup-reference-$run" "launcher-${STAMP}-${run}" 2>&1); then
      LAST_PERF_STATUS=failed
      LAST_PERF_NOTE="failed: benchmark helper exited during sample $run"
      echo "failed"
      record_startup_performance_helper_error "$result"
      return 1
    fi
    if ! values=$(startup_performance_sample_values "$result" 2>&1); then
      LAST_PERF_STATUS=failed
      LAST_PERF_NOTE="failed: sample $run: $values"
      echo "failed"
      echo "  $LAST_PERF_NOTE"
      return 1
    fi
    IFS=$'\t' read -r prefill decode <<< "$values"
    prefill_samples+=("$prefill")
    decode_samples+=("$decode")
    printf 'prefill %.2f tok/s, decode %.2f tok/s\n' "$prefill" "$decode"
  done

  if ! statistics=$(startup_performance_statistics \
    "${prefill_samples[@]}" "${decode_samples[@]}" 2>&1); then
    LAST_PERF_STATUS=failed
    LAST_PERF_NOTE="failed: could not aggregate the three performance samples"
    echo "  $statistics"
    return 1
  fi
  IFS=$'\t' read -r LAST_PERF_PREFILL_MEAN LAST_PERF_PREFILL_MEDIAN \
    LAST_PERF_DECODE_MEAN LAST_PERF_DECODE_MEDIAN <<< "$statistics"
  LAST_PERF_STATUS=completed
  LAST_PERF_NOTE=""
  LAST_PERF_LABEL="synthetic 4K/128, 3 sequential runs, repeating 1 2 3 4 (${cache_label})"
  LAST_PERF_SAMPLES="${prefill_samples[0]},${decode_samples[0]};${prefill_samples[1]},${decode_samples[1]};${prefill_samples[2]},${decode_samples[2]}"
  echo
  echo "Running synthetic 32K/512 long-context performance test (${cache_label})..."
  if ! result=$(run_startup_performance_sample "$helper" "$url_host" \
    32768 512 "launcher-startup-long" "launcher-${STAMP}-long" 2>&1); then
    LAST_PERF_STATUS=failed
    LAST_PERF_NOTE="failed: long-context benchmark helper exited"
    record_startup_performance_helper_error "$result"
    return 1
  fi
  if ! values=$(startup_performance_sample_values "$result" 32768 512 2>&1); then
    LAST_PERF_STATUS=failed
    LAST_PERF_NOTE="failed: 32K/512: $values"
    echo "  $LAST_PERF_NOTE"
    return 1
  fi
  IFS=$'\t' read -r LAST_PERF_LONG_PREFILL LAST_PERF_LONG_DECODE <<< "$values"
  echo "  32K/512: prefill ${LAST_PERF_LONG_PREFILL} tok/s, decode ${LAST_PERF_LONG_DECODE} tok/s"
  if [[ "${MAX_NUM_SEQS:-1}" =~ ^[0-9]+$ ]] && (( 10#${MAX_NUM_SEQS:-1} > 1 )); then
    LAST_PERF_CONCURRENCY=$((10#$MAX_NUM_SEQS))
    echo
    echo "Running ${LAST_PERF_CONCURRENCY}-way performance test (128 input / 8,096 output per request)..."
    if ! result=$(run_startup_performance_sample "$helper" "$url_host" \
      128 8096 "launcher-startup-concurrency" "launcher-${STAMP}-concurrency" \
      "$LAST_PERF_CONCURRENCY" 2>&1); then
      LAST_PERF_CONCURRENCY_NOTE="failed: concurrency benchmark helper exited"
      record_startup_performance_helper_error "$result" LAST_PERF_CONCURRENCY_NOTE
    elif ! values=$(startup_performance_sample_values "$result" 128 8096 "$LAST_PERF_CONCURRENCY" 2>&1); then
      LAST_PERF_CONCURRENCY_NOTE="failed: $values"
      show_startup_concurrency_performance
    else
      IFS=$'\t' read -r LAST_PERF_CONCURRENCY_PREFILL LAST_PERF_CONCURRENCY_DECODE \
        LAST_PERF_CONCURRENCY_WINDOW <<< "$values"
      show_startup_concurrency_performance
    fi
  fi
  return 0
}

run_startup_performance_warmup() {
  local url_host=$1
  local helper result
  helper=$(startup_performance_helper_path) || return 0
  if ! result=$(run_startup_performance_sample "$helper" "$url_host" \
    4096 128 "launcher-startup-warmup" "launcher-${STAMP}-warmup" 2>&1); then
    echo "Startup benchmark warm-up failed; continuing without counting it in performance statistics." >&2
    return 0
  fi
  if ! startup_performance_sample_values "$result" >/dev/null 2>&1; then
    echo "Startup benchmark warm-up did not complete the fixed 4K/128 contract; continuing." >&2
    return 0
  fi
  echo "Startup benchmark warm-up: completed (4K/128, excluded from statistics)."
}

maybe_run_startup_performance_test() {
  local url_host=$1
  local pid_file=$2
  local reason answer

  clear_startup_performance_state
  run_startup_performance_warmup "$url_host"
  while true; do
    answer=$(read_line_with_esc "Run 3x 4K/128 + 1x 32K/512 (+ 128/8096 when concurrent)? [y/N]: ") || {
      LAST_PERF_STATUS=not_requested
      return 0
    }
    case "$answer" in
      y|Y)
        break
        ;;
      n|N|"")
        LAST_PERF_STATUS=not_requested
        return 0
        ;;
      *)
        echo "Please type y to run the test or n to skip it."
        ;;
    esac
  done

  if ! reason=$(startup_performance_eligibility_reason "$pid_file"); then
    LAST_PERF_STATUS=unavailable
    LAST_PERF_NOTE="$reason"
    echo
    echo "Performance test unavailable: $reason"
    return 0
  fi

  run_startup_performance_test "$url_host" || true
}

resolve_compatible_runtime_image() {
  local family=${1:-default}
  local helper="$MANAGER_ROOT/tools/runtime_image.py"
  [[ -f "$helper" ]] || return 1
  command -v python3 >/dev/null 2>&1 || return 1
  python3 "$helper" resolve \
    --root "$MANAGER_ROOT" --family "$family" \
    --docker "${VLLM_DOCKER_COMMAND:-docker}" \
    --image "${VLLM_DOCKER_IMAGE:-}" 2>/dev/null
}

select_model_runtime_image() {
  VLLM_DOCKER_IMAGE=$DEFAULT_VLLM_DOCKER_IMAGE
  DOCKER_RUNTIME_IDENTITY=$DEFAULT_DOCKER_RUNTIME_IDENTITY
  DOCKER_VLLM_VERSION=$DEFAULT_DOCKER_VLLM_VERSION
  local allow_resolve=0
  local runtime_family=default
  if [[ "${MODEL_FAMILY:-}" == nemochonk && -n "${NEMO_DOCKER_IMAGE:-}" ]]; then
    VLLM_DOCKER_IMAGE=${VLLM_NEMO_DOCKER_IMAGE:-${REQUESTED_VLLM_DOCKER_IMAGE:-$NEMO_DOCKER_IMAGE}}
    DOCKER_RUNTIME_IDENTITY=$NEMO_DOCKER_RUNTIME_IDENTITY
    DOCKER_VLLM_VERSION=$NEMO_DOCKER_VLLM_VERSION
    runtime_family=nemochonk
    if [[ -z "${VLLM_NEMO_DOCKER_IMAGE:-}" && -z "${REQUESTED_VLLM_DOCKER_IMAGE:-}" ]]; then
      allow_resolve=1
    fi
  elif [[ -z "${REQUESTED_VLLM_DOCKER_IMAGE:-}" ]]; then
    allow_resolve=1
  fi
  if (( allow_resolve )) && ! "${VLLM_DOCKER_COMMAND:-docker}" image inspect \
      "$VLLM_DOCKER_IMAGE" >/dev/null 2>&1; then
    local compatible=""
    compatible=$(resolve_compatible_runtime_image "$runtime_family") || compatible=""
    if [[ -n "$compatible" ]]; then
      VLLM_DOCKER_IMAGE=$compatible
    fi
  fi
}

host_mem_available_gib() {
  # Print MemAvailable in GiB from /proc/meminfo (or VLLM_MEMINFO_FILE for
  # tests / mocked hosts). Empty output when unavailable.
  local meminfo=${VLLM_MEMINFO_FILE:-/proc/meminfo}
  [[ -r "$meminfo" ]] || return 0
  awk '/^MemAvailable:/ { printf "%d\n", int($2 / 1048576); exit }' "$meminfo"
}

host_memory_status_line() {
  # Objective startup status only; no warning/threshold wording so log
  # viewers never highlight it as a warning.
  local available
  available=$(host_mem_available_gib || true)
  if [[ -n "$available" ]]; then
    printf 'Host memory: MemAvailable %s GiB\n' "$available"
  else
    printf 'Host memory: MemAvailable unavailable\n'
  fi
}

host_memory_gate() {
  # Host memory is advisory: never block a launch on it. Warn below 16 GiB by
  # default; the legacy VLLM_MIN_MEM_AVAILABLE_GIB override changes only the
  # warning threshold (0 disables the warning). This function keeps its old
  # name for compatibility with existing callers and tests.
  local warn_gib=16 raw="${VLLM_MIN_MEM_AVAILABLE_GIB:-}" available
  if [[ -n "$raw" ]]; then
    if [[ "$raw" =~ ^[0-9]+$ ]]; then
      warn_gib=$raw
      if (( warn_gib > 0 )); then
        echo "WARNING: VLLM_MIN_MEM_AVAILABLE_GIB is deprecated as a hard gate; host memory is now warning-only (default 16 GiB). Using ${warn_gib} GiB as the warning threshold." >&2
      fi
    else
      echo "WARNING: ignoring invalid VLLM_MIN_MEM_AVAILABLE_GIB (got ${raw}); using the default 16 GiB warning threshold." >&2
    fi
  fi
  (( warn_gib > 0 )) || return 0
  available=$(host_mem_available_gib || true)
  if [[ -z "$available" ]]; then
    echo "WARNING: cannot read MemAvailable from ${VLLM_MEMINFO_FILE:-/proc/meminfo}; skipping host memory warning." >&2
    return 0
  fi
  if (( available < warn_gib )); then
    echo "WARNING: host MemAvailable is ${available} GiB, below the ${warn_gib} GiB warning threshold; startup will continue (this check no longer blocks launches)." >&2
  fi
  return 0
}

launch_server() {
  mkdir -p "$LOG_DIR"
  local safe_name log_file pid_file host_arg url_host gpu_count divisor
  if [[ -z "${SERVED_NAME:-}" ]]; then
    SERVED_NAME=$(basename "$MODEL_DIR")
  fi
  GPU_DEVICES=${GPU_DEVICES:-$(detect_default_gpu_devices)}
  DP_SIZE=${DP_SIZE:-1}
  if [[ -z "${TP_SIZE:-}" ]]; then
    gpu_count=$(gpu_device_count "$GPU_DEVICES")
    divisor=$((DP_SIZE * ${PP_SIZE:-1}))
    if (( divisor > 0 && gpu_count % divisor == 0 )); then
      TP_SIZE=$((gpu_count / divisor))
    else
      TP_SIZE=$gpu_count
    fi
  fi
  select_model_runtime_image
  if [[ -z "${SERVED_NAME:-}" || "$SERVED_NAME" == "." || "$SERVED_NAME" == "/" ]]; then
    echo "ERROR: Served model name is empty. Set SERVED_NAME or choose a valid checkpoint directory." >&2
    return 1
  fi
  safe_name=$(printf '%s' "$SERVED_NAME" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/_*$//')
  [[ -n "$safe_name" ]] || safe_name="vllm"
  log_file="$LOG_DIR/vllm-${safe_name}-${STAMP}.log"
  pid_file="$LOG_DIR/vllm-${safe_name}.pid"

  if [[ "$SERVICE_SCOPE" == "lan" ]]; then
    host_arg="0.0.0.0"
    url_host="127.0.0.1"
  else
    host_arg="127.0.0.1"
    url_host="127.0.0.1"
  fi

  build_args "$host_arg"

  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo
    echo "DRY RUN"
    echo "Environment:"
    echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
    echo "  DFlash draft fetch=$(current_dflash_download_route_label)"
    echo "  MTP graph policy: $(spec_graph_policy_label)"
    echo "  VLLM_DISABLE_TILELANG=${VLLM_DISABLE_TILELANG:-0}"
    echo "  VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-0}"
    echo "  Activation steering: $(current_activation_steering_label)"
    echo "Command:"
    echo "  $(server_command_summary)"
    return 0
  fi

  if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
    mkdir -p -- "$KV_DISK_CACHE_DIR" || return 1
    if [[ ! -w "$KV_DISK_CACHE_DIR" || ! -x "$KV_DISK_CACHE_DIR" ]]; then
      echo "ERROR: Disk KV cache directory must be writable and searchable: $KV_DISK_CACHE_DIR" >&2
      return 1
    fi
  fi

  configure_dflash_download_route || return 1
  "$VLLM_DOCKER_COMMAND" image inspect "$VLLM_DOCKER_IMAGE" >/dev/null || {
    local build_command=./build.sh
    [[ "$MODEL_FAMILY" == nemochonk ]] && build_command+=" --with-nemochonk"
    echo "ERROR: Docker runtime image $VLLM_DOCKER_IMAGE unavailable. Run $build_command first." >&2
    return 1
  }
  local history_policy
  history_policy=$(effective_thinking_history)
  if [[ -n "$history_policy" && "$history_policy" != native ]]; then
    local history_support
    history_support=$("$VLLM_DOCKER_COMMAND" image inspect \
      --format '{{ index .Config.Labels "io.github.weicj.vllm.thinking-history" }}' "$VLLM_DOCKER_IMAGE") || return 1
    if [[ "$history_support" != 1 ]]; then
      echo "ERROR: Rebuild $VLLM_DOCKER_IMAGE with ./build.sh for thinking history or select --thinking-history native." >&2
      return 1
    fi
  fi
  warn_display_gpu_occupancy || true

  {
    echo "============================================================"
    echo "$PROJECT_NAME v$VERSION"
    echo "Runtime identity: $DOCKER_RUNTIME_IDENTITY"
    echo "Base vLLM: $DOCKER_VLLM_VERSION"
    echo "Image: $VLLM_DOCKER_IMAGE"
    echo "Launch time: $(date '+%F %T %Z')"
    echo "Served name: $SERVED_NAME"
    echo "Model: $MODEL_DIR"
    echo "Profile: ${PROFILE:-manual}"
    echo "Runtime policy: safety=${SAFETY_DIAGNOSTICS:-0} graph=${GRAPH_POLICY:-auto} tuning=${QWEN4_SM75_TUNING:-auto} hc-sp=${QWEN4_HC_SP:-auto} live-metrics=${LIVE_METRICS:-1}"
    echo "GPU devices: ${GPU_DEVICES:-}"
    echo "Parallel layout: DP${DP_SIZE:-1} x TP${TP_SIZE:-1} x PP${PP_SIZE:-1}"
    echo "DP/TP/PP rank layout: $(format_tp_rank_groups "${GPU_DEVICES:-}" "${TP_SIZE:-1}" "${DP_SIZE:-1}" || true)"
    echo "Port: $PORT"
    echo "Scope: $SERVICE_SCOPE"
    echo "MTP graph policy: $(spec_graph_policy_label)"
    echo "TileLang disabled: ${VLLM_DISABLE_TILELANG:-0}"
    echo "DFlash draft fetch: $(current_dflash_download_route_label)"
    echo "TQ diagnostics: $(current_tq_diagnostics_label)"
    echo "Strict tool calling: VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-0}"
    echo "KV oversubscription: ${ALLOW_KV_OVERSUBSCRIPTION:-0}"
    echo "Activation steering: $(current_activation_steering_label)"
    echo "Command: $(server_command_summary)"
    echo "============================================================"
  } > "$log_file"

  echo
  echo "Starting server..."
  echo "  Log: $log_file"
  echo "  Runtime policy: safety=${SAFETY_DIAGNOSTICS:-0} graph=${GRAPH_POLICY:-auto} tuning=${QWEN4_SM75_TUNING:-auto} hc-sp=${QWEN4_HC_SP:-auto} live-metrics=${LIVE_METRICS:-1}"
  echo "  MTP graph policy: $(spec_graph_policy_label)"
  echo "  TileLang disabled: ${VLLM_DISABLE_TILELANG:-0}"
  echo "  DFlash draft fetch: $(current_dflash_download_route_label)"
  echo "  TQ diagnostics: $(current_tq_diagnostics_label)"
  echo "  Strict tool calling: VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-0}"
  echo "  Activation steering: $(current_activation_steering_label)"
  echo "  $(host_memory_status_line)"
  echo "  Served name: $SERVED_NAME"
  echo "  Model: $MODEL_DIR"
  echo "  Bind: $host_arg:$PORT"
  echo "  Arch mode: ${EFFECTIVE_ARCH_MODE:-sm75_native} (caps=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown})"

  host_memory_gate

  start_server_process "$pid_file" "$log_file" || return 1

  local ready_rc=0
  wait_for_ready "$log_file" "$url_host" || ready_rc=$?
  if [[ "$ready_rc" != "0" ]]; then
    local prewarm_len retry_rc
    if [[ "$ready_rc" == "130" ]]; then
      echo "Startup cancelled; cleaning up server processes."
      if ! cleanup_cancelled_launch "$pid_file"; then
        return 131
      fi
      return 130
    fi
    if cold_compile_admission_failure "$log_file"; then
      prewarm_len=$(cold_compile_prewarm_len "$log_file" || true)
      if [[ -n "$prewarm_len" ]]; then
        cleanup_failed_launch "$pid_file"
        if run_compile_prewarm "$host_arg" "$url_host" "$prewarm_len"; then
          echo
          echo "Retrying original launch after compile prewarm..."
          local old_stamp=$STAMP
          STAMP=$(date +%Y%m%d-%H%M%S)
          VLLM_COMPILE_PREWARM_RETRY=1 launch_server
          retry_rc=$?
          STAMP=$old_stamp
          unset VLLM_COMPILE_PREWARM_RETRY
          return "$retry_rc"
        else
          retry_rc=$?
          if [[ "$retry_rc" == "130" || "$retry_rc" == "131" ]]; then
            return "$retry_rc"
          fi
        fi
      fi
    fi
    echo
    echo "START FAILED"
    echo "Log: $log_file"
    tail -n 120 "$log_file" || true
    echo "Cleaning up failed server processes..."
    cleanup_failed_launch "$pid_file"
    return 1
  fi

  echo "Health check: OK"
  # /health may be available before KV-cache profiling has completed.
  local kv_wait_deadline=$((SECONDS + 180))
  while ! grep -qE 'GPU KV cache size:|GPU KV cache capacity:' "$log_file"; do
    if (( SECONDS >= kv_wait_deadline )); then
      break
    fi
    sleep 1
  done
  if ! validate_configured_kv_concurrency "$log_file"; then
    echo "Cleaning up service that cannot satisfy configured concurrency..."
    cleanup_failed_launch "$pid_file"
    return 1
  fi
  if [[ "${SKIP_STARTUP_SMOKE:-0}" == "1" ]]; then

    local api_local="http://127.0.0.1:${PORT}/v1"
    local api_lan=""
    if [[ "$SERVICE_SCOPE" == "lan" ]]; then
      api_lan="http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT}/v1"
    fi
    LAST_PID_FILE="$pid_file"
    LAST_LOG_FILE="$log_file"
    LAST_API_LOCAL="$api_local"
    LAST_API_LAN="$api_lan"
    LAST_SMOKE_OUTPUT="skipped"
    clear_startup_performance_state
    save_manager_state

    echo
    echo "START OK"
    echo "Smoke response: skipped"
    echo "PID file: $pid_file"
    echo "Log: $log_file"
    echo "Local API: $api_local"
    if [[ -n "$api_lan" ]]; then
      echo "LAN API:   $api_lan"
    fi

    if is_tty; then
      show_launch_status
    fi
    return 0
  fi

  local smoke_output
  echo "Running smoke test..."
  if ! smoke_output=$(smoke_test "$url_host" 2>&1); then
    echo
    echo "SMOKE FAILED"
    echo "$smoke_output"
    echo "Log: $log_file"
    echo "Cleaning up failed server processes..."
    cleanup_failed_launch "$pid_file"
    return 1
  fi

  local api_local="http://127.0.0.1:${PORT}/v1"
  local api_lan=""
  if [[ "$SERVICE_SCOPE" == "lan" ]]; then
    api_lan="http://$(hostname -I 2>/dev/null | awk '{print $1}'):${PORT}/v1"
  fi
  LAST_PID_FILE="$pid_file"
  LAST_LOG_FILE="$log_file"
  LAST_API_LOCAL="$api_local"
  LAST_API_LAN="$api_lan"
  LAST_SMOKE_OUTPUT="$smoke_output"
  clear_startup_performance_state
  save_manager_state

  if is_tty; then
    maybe_run_startup_performance_test "$url_host" "$pid_file"
    save_manager_state
  fi

  echo
  echo "START OK"
  echo "Smoke response: $smoke_output"
  echo "PID file: $pid_file"
  echo "Log: $log_file"
  echo "Local API: $api_local"
  if [[ -n "$api_lan" ]]; then
    echo "LAN API:   $api_lan"
  fi

  if is_tty; then
    show_launch_status
    show_startup_performance_report
  fi
}

prepare_flash_next_profile() {
  FLASH_NEXT_ROUTE=""
  [[ "$MODEL_FAMILY" == qwen4 ]] || return 0
  local required_tp
  case "${MODEL_VARIANT:-}" in
    flash-next-nvfp4) FLASH_NEXT_ROUTE=nvfp4; required_tp=8 ;;
    flash-next-gguf)
      FLASH_NEXT_ROUTE=gguf
      required_tp=4
      [[ "$TP_SIZE" != 2 ]] || required_tp=2
      ;;
    *) return 0 ;;
  esac
  if [[ "$FLASH_NEXT_ROUTE" == gguf && "$TP_SIZE" == 2 && "${PP_SIZE:-1}" == 2 ]]; then
    if [[ "$(effective_speculative_tokens)" != 0 || -n "${SPECULATIVE_CONFIG:-}" ]]; then
      echo "ERROR: Set speculative decoding to disabled for the Flash Next GGUF TP2 x PP2 route." >&2
      return 1
    fi
  elif [[ "$TP_SIZE" != "$required_tp" || "${PP_SIZE:-1}" != 1 ]]; then
    echo "ERROR: This Flash Next profile requires TP$required_tp and PP1." >&2
    return 1
  fi
  if [[ "$QWEN_FLASH_HAS_PLE" != 1 || ! "${KV_CACHE_MIB:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: Flash Next profiles require a local config.json with PLE and a fixed KV_CACHE_MIB budget." >&2
    return 1
  fi
  if ! config_key_has_explicit_value MM_IMAGE_LIMIT && ! config_key_has_explicit_value MM_LIMIT_JSON; then
    MM_IMAGE_LIMIT=1
    MM_LIMIT_JSON=""
  fi
  if [[ "$FLASH_NEXT_ROUTE" == gguf ]]; then
    if [[ "$(current_prefix_cache_label)" == enabled &&
          ! "${GGUF_QSA_CPU_GIB:-0}" =~ ^0+([.]0+)?$ ]]; then
      echo "ERROR: Flash Next GGUF prefix caching and QSA KV spillover cannot be combined." >&2
      return 1
    fi
    local budget
    for budget in "${GGUF_QSA_CPU_GIB:-0}" "${GGUF_EXPERT_CPU_GIB:-0}"; do
      if [[ ! "$budget" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "ERROR: GGUF RAM budgets must be nonnegative GiB values per GPU." >&2
        return 1
      fi
    done
    local qsa_gpu_mib=${GGUF_QSA_GPU_MIB:-0}
    if [[ ! "$qsa_gpu_mib" =~ ^(0|[1-9][0-9]{0,6})$ ]] ||
       ((qsa_gpu_mib % 2 != 0 || qsa_gpu_mib >= KV_CACHE_MIB)); then
      echo "ERROR: GGUF QSA GPU MiB must be even and smaller than KV_CACHE_MIB." >&2
      return 1
    fi
    if ((qsa_gpu_mib > 0)) && [[ "${GGUF_QSA_CPU_GIB:-0}" =~ ^0+([.]0+)?$ ]]; then
      echo "ERROR: GGUF QSA GPU spillover needs a positive QSA RAM budget." >&2
      return 1
    fi
    local expert_slots=${GGUF_EXPERT_CACHE_SLOTS:-0}
    if [[ ! "$expert_slots" =~ ^(0|[1-9][0-9]{0,2})$ ]] || ((expert_slots > 512)); then
      echo "ERROR: GGUF expert cache slots must be an integer from 0 to 512." >&2
      return 1
    fi
    if ((expert_slots > 0)) && [[ "${GGUF_EXPERT_CPU_GIB:-0}" =~ ^0+([.]0+)?$ ]]; then
      echo "ERROR: GGUF expert caching requires a positive expert RAM budget." >&2
      return 1
    fi
    if [[ "$TP_SIZE" == 2 && "${PP_SIZE:-1}" == 1 &&
          "${GGUF_EXPERT_CPU_GIB:-0}" =~ ^0+([.]0+)?$ ]]; then
      echo "ERROR: Experimental Flash Next GGUF TP2 requires a routed-expert RAM budget." >&2
      return 1
    fi
    if [[ ! -f "${GGUF_FILE:-}" || ! -f "${GGUF_MM_PROJ:-}" ]]; then
      echo "ERROR: Set GGUF_FILE to the first GGUF shard and GGUF_MM_PROJ to the vision projector." >&2
      return 1
    fi
    GGUF_FILE=$(realpath -e -- "$GGUF_FILE")
    GGUF_MM_PROJ=$(realpath -e -- "$GGUF_MM_PROJ")
  fi
}

prepare_deepseek_v41_profile() {
  [[ "$MODEL_FAMILY" == deepseek_v41 ]] || return 0

  if [[ "$TP_SIZE" != 8 || "${PP_SIZE:-1}" != 1 || "$MESSAGE_TYPE" != text-only ]]; then
    echo "ERROR: DeepSeek V4.1 Coder GGUF requires TP8, PP1 and text-only mode." >&2
    return 1
  fi
  local method draft
  method=$(effective_speculative_method)
  case "$method" in
    none|"") ;;
    dspark)
      draft=$(effective_speculative_model)
      if [[ ! -f "$draft/config.json" || ! -f "$draft/dspark.json" || ! -f "$draft/dspark.bin" ]]; then
        echo "ERROR: Select a local DeepSeek DSpark checkpoint with config.json, dspark.json and dspark.bin." >&2
        return 1
      fi
      ;;
    *)
      echo "ERROR: DeepSeek V4.1 Coder GGUF supports autoregressive decoding and DSpark." >&2
      return 1
      ;;
  esac
  if [[ -n "${KV_CACHE_MIB:-}" && ! "$KV_CACHE_MIB" =~ ^[1-9][0-9]{0,6}$ ]]; then
    echo "ERROR: KV_CACHE_MIB must be a positive integer." >&2
    return 1
  fi
  if [[ -n "${QUANTIZATION:-}" && "$QUANTIZATION" != none ]]; then
    echo "ERROR: The DeepSeek V4.1 loader selects the checkpoint quantization." >&2
    return 1
  fi
  if [[ -n "${KV_CACHE_DTYPE:-}" && "$KV_CACHE_DTYPE" != nvfp4_ds_mla ]]; then
    echo "ERROR: DeepSeek V4.1 Coder GGUF requires KV_CACHE_DTYPE=nvfp4_ds_mla." >&2
    return 1
  fi
  local suffix=-00001-of-00006.gguf index shard
  if [[ -z "${GGUF_FILE:-}" ]]; then
    GGUF_FILE=$(find -L "$MODEL_DIR" -maxdepth 2 -type f -name "*-IQ2_XXS$suffix" -print -quit)
  fi
  if [[ "${GGUF_FILE:-}" != *"$suffix" ]]; then
    echo "ERROR: Select the DeepSeek Coder GGUF directory or set GGUF_FILE to its first shard." >&2
    return 1
  fi
  local shard_dir
  shard_dir=$(realpath -e -- "$(dirname -- "$GGUF_FILE")") || return 1
  GGUF_FILE="$shard_dir/$(basename -- "$GGUF_FILE")"
  for index in 00001 00002 00003 00004 00005 00006; do
    shard=${GGUF_FILE%"$suffix"}-$index-of-00006.gguf
    if [[ ! -f "$shard" ]]; then
      echo "ERROR: Missing DeepSeek Coder GGUF shard: $shard" >&2
      return 1
    fi
  done
  QUANTIZATION=""
  KV_CACHE_DTYPE=nvfp4_ds_mla
}

prepare_activation_steering_runtime() {
  local enabled vectors capture

  if ! sm75_features_enabled 2>/dev/null; then
    unset VLLM_ACTIVATION_STEERING_VECTORS VLLM_ACTIVATION_STEERING_CAPTURE
    return 0
  fi
  enabled=${ACTIVATION_STEERING:-}
  if [[ -z "$enabled" ]]; then
    if [[ -n "${ACTIVATION_STEERING_VECTORS:-}${ACTIVATION_STEERING_CAPTURE:-}${VLLM_ACTIVATION_STEERING_VECTORS:-}${VLLM_ACTIVATION_STEERING_CAPTURE:-}" ]]; then
      enabled=1
    else
      enabled=0
    fi
  fi
  if [[ "$(normalize_bool "$enabled")" != 1 ]]; then
    unset VLLM_ACTIVATION_STEERING_VECTORS VLLM_ACTIVATION_STEERING_CAPTURE
    return 0
  fi

  if config_key_has_explicit_value ACTIVATION_STEERING_VECTORS; then
    vectors=${ACTIVATION_STEERING_VECTORS:-}
  elif [[ -n "${ACTIVATION_STEERING_VECTORS:-}" ]]; then
    vectors=$ACTIVATION_STEERING_VECTORS
  else
    vectors=${VLLM_ACTIVATION_STEERING_VECTORS:-}
  fi
  if [[ -z "$vectors" ]]; then
    echo "ERROR: ACTIVATION_STEERING=1 requires --activation-steering-vectors (or VLLM_ACTIVATION_STEERING_VECTORS)." >&2
    return 1
  fi
  ACTIVATION_STEERING_VECTORS=$vectors
  VLLM_ACTIVATION_STEERING_VECTORS=$vectors
  export VLLM_ACTIVATION_STEERING_VECTORS

  if config_key_has_explicit_value ACTIVATION_STEERING_CAPTURE; then
    capture=${ACTIVATION_STEERING_CAPTURE:-}
  elif [[ -n "${ACTIVATION_STEERING_CAPTURE:-}" ]]; then
    capture=$ACTIVATION_STEERING_CAPTURE
  else
    capture=${VLLM_ACTIVATION_STEERING_CAPTURE:-}
  fi
  if [[ -n "$capture" ]]; then
    ACTIVATION_STEERING_CAPTURE=$capture
    VLLM_ACTIVATION_STEERING_CAPTURE=$capture
    export VLLM_ACTIVATION_STEERING_CAPTURE
  else
    ACTIVATION_STEERING_CAPTURE=""
    unset VLLM_ACTIVATION_STEERING_CAPTURE
  fi
  return 0
}

prepare_nemochonk_profile() {
  [[ "$MODEL_FAMILY" == nemochonk ]] || return 0
  if [[ ! ( "$TP_SIZE" == 4 && "${PP_SIZE:-1}" == 1 ) &&
        ! ( "$TP_SIZE" == 1 && "${PP_SIZE:-1}" == 4 ) ]]; then
    echo "ERROR: NemoChonk requires TP4 or PP4." >&2
    return 1
  fi
  if [[ ! -f "$MODEL_DIR/params.json" || ! "${KV_CACHE_DTYPE:-}" =~ ^(float16|fp8_ds_mla|nvfp4)$ ||
        ! "${KV_CACHE_MIB:-}" =~ ^[1-9][0-9]{0,6}$ ]]; then
    echo "ERROR: NemoChonk requires params.json and a fixed FP16, FP8, or NVFP4 KV budget." >&2
    return 1
  fi
  if [[ "$KV_CACHE_DTYPE" == nvfp4 ]] &&
     [[ "${PP_SIZE:-1}" != 4 || -n "${NEMO_KV_GPU_MIB:-}" ]]; then
    echo "ERROR: NemoChonk NVFP4 KV requires PP4 and GPU-resident KV." >&2
    return 1
  fi
  local default_staging_mib=32
  [[ "$KV_CACHE_DTYPE" != nvfp4 ]] || default_staging_mib=64
  RESOLVED_NEMO_FLASHINFER_STAGING_MIB=${NEMO_FLASHINFER_STAGING_MIB:-$default_staging_mib}
  RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS=${NEMO_INDEXER_PREFILL_MAX_TOKENS:-32768}
  if [[ ! "$RESOLVED_NEMO_FLASHINFER_STAGING_MIB" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NEMO_FLASHINFER_STAGING_MIB must be a positive integer." >&2
    return 1
  fi
  if [[ ! "$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NEMO_INDEXER_PREFILL_MAX_TOKENS must be a positive integer." >&2
    return 1
  fi
  if [[ -n "${NEMO_PP_LAYER_PARTITION:-}" ]]; then
    local count total=0
    local -a layer_counts
    if [[ "${PP_SIZE:-1}" != 4 || ! "$NEMO_PP_LAYER_PARTITION" =~ ^[1-9][0-9]?(,[1-9][0-9]?){3}$ ]]; then
      echo "ERROR: NemoChonk layer partition requires four positive PP layer counts." >&2
      return 1
    fi
    IFS=, read -r -a layer_counts <<< "$NEMO_PP_LAYER_PARTITION"
    for count in "${layer_counts[@]}"; do
      total=$((total + count))
    done
    if (( total != 40 )); then
      echo "ERROR: NemoChonk layer partition must cover all 40 decoder blocks." >&2
      return 1
    fi
  fi
  if [[ -n "${NEMO_KV_GPU_MIB:-}" ]]; then
    if [[ ! "$NEMO_KV_GPU_MIB" =~ ^(0|[1-9][0-9]{0,6})$ ]] ||
       (( NEMO_KV_GPU_MIB >= KV_CACHE_MIB )); then
      echo "ERROR: NemoChonk host KV requires a non-negative GPU budget smaller than KV_CACHE_MIB." >&2
      return 1
    fi
    if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
      echo "ERROR: NemoChonk host KV requires fixed allocation without a disk KV connector." >&2
      return 1
    fi
  fi
  if [[ "$MESSAGE_TYPE" == text-only ]]; then
    MM_LIMIT_JSON='{"image":0}'
  elif ! config_key_has_explicit_value MM_LIMIT_JSON; then
    MM_LIMIT_JSON='{"image":{"count":1,"width":512,"height":512}}'
  fi
}

requested_ple_placement() {
  if [[ -n "${PLE_PLACEMENT:-}" ]]; then
    printf '%s\n' "$PLE_PLACEMENT"
  elif [[ "${MODEL_FAMILY:-}" == qwen4_moe ]]; then
    printf 'auto\n'
  else
    printf 'ssd\n'
  fi
}

qwen_checkpoint_has_ple() {
  local model_dir=$1
  [[ -n "$model_dir" && -r "$model_dir/config.json" ]] || return 1
  python3 - "$model_dir/config.json" <<'PY_CONFIG'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    config = json.load(stream)
raise SystemExit(not config.get("text_config", config).get("ple_layer_ids"))
PY_CONFIG
}

validate_parallel_layout() {
  local gpu_devices=$1
  local dp_size=$2
  local tp_size=$3
  local pp_size=$4
  local selected_gpu_count

  if [[ ! "$dp_size" =~ ^[1-9][0-9]*$ || ! "$tp_size" =~ ^[1-9][0-9]*$ ||
        ! "$pp_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: DP_SIZE, TP_SIZE and PP_SIZE must be positive integers." >&2
    return 1
  fi
  selected_gpu_count=$(gpu_device_count "$gpu_devices")
  if (( selected_gpu_count != dp_size * tp_size * pp_size )); then
    echo "ERROR: selected GPU count ($selected_gpu_count) must equal DP_SIZE x TP_SIZE x PP_SIZE ($dp_size x $tp_size x $pp_size)." >&2
    return 1
  fi
}

prepare_runtime_defaults() {
  if [[ -z "${MODEL_DIR:-}" ]]; then
    echo "ERROR: MODEL_DIR is required. Choose item 1 first." >&2
    return 1
  fi
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory does not exist: $MODEL_DIR" >&2
    return 1
  fi
  if [[ -n "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:-}" ]]; then
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=$(normalize_cudagraph_memory_profile_value "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS") || return 1
    export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  fi
  resolve_model_metadata || return 1
  sm75_compat_route_guard || return 1
  if [[ -n "${QWEN4_MOE_TOP_K:-}" || -n "${QWEN4_MOE_NORM_CALIBRATION:-}" ]]; then
    if [[ "$MODEL_FAMILY" != qwen4_moe || ! "${QWEN4_MOE_TOP_K:-}" =~ ^[1-9][0-9]*$ ||
          ! "${QWEN4_MOE_NORM_CALIBRATION:-none}" =~ ^(none|token_alpha)$ ]]; then
      echo "ERROR: Qwen4 routing requires the Qwen4 MoE model, a positive expert count and calibration of none or token_alpha." >&2
      return 1
    fi
    validate_qwen4_moe_expert_count "$MODEL_DIR" "$QWEN4_MOE_TOP_K" || return 1
  fi
  SERVED_NAME=${SERVED_NAME:-$(basename "$MODEL_DIR")}
  TEMPLATE_DIR=${TEMPLATE_DIR:-"$PROFILE_DIR/templates"}
  GPU_DEVICES=${GPU_DEVICES:-$(detect_default_gpu_devices)}
  DP_SIZE=${DP_SIZE:-1}
  resolve_relative_speculative_model
  if [[ -n "${MUSE_PARALLEL:-}" ]]; then
    if [[ "$MODEL_FAMILY" != muse_glimmer || "$MUSE_PARALLEL" != tp2pp2 ]]; then
      die "MUSE_PARALLEL must be tp2pp2 for Muse-Glimmer."
      return 1
    fi
    if { config_key_has_explicit_value DP_SIZE && [[ "$DP_SIZE" != 1 ]]; } ||
       { config_key_has_explicit_value TP_SIZE && [[ "$TP_SIZE" != 2 ]]; } ||
       { config_key_has_explicit_value PP_SIZE && [[ "$PP_SIZE" != 2 ]]; }; then
      die "This Muse profile requires DP_SIZE=1, TP_SIZE=2 and PP_SIZE=2."
      return 1
    fi
    DP_SIZE=1
    TP_SIZE=2
    PP_SIZE=2
  fi
  if [[ -n "${MUSE_PP_LAYER_PARTITION:-}" ]]; then
    if [[ "${MUSE_PARALLEL:-}" != tp2pp2 ||
          ! "$MUSE_PP_LAYER_PARTITION" =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]] ||
       (( BASH_REMATCH[1] + BASH_REMATCH[2] != 52 )); then
      echo "ERROR: MUSE_PP_LAYER_PARTITION requires two positive layer counts totaling 52 on Muse TP2 x PP2." >&2
      return 1
    fi
  fi
  if [[ -n "${QWEN4_PARALLEL:-}" ]]; then
    if [[ "$MODEL_FAMILY" != qwen4_moe || "$QWEN4_PARALLEL" != tp2pp2 ]]; then
      die "QWEN4_PARALLEL must be tp2pp2 for Qwen4 MoE."
      return 1
    fi
    if { config_key_has_explicit_value DP_SIZE && [[ "$DP_SIZE" != 1 ]]; } ||
       { config_key_has_explicit_value TP_SIZE && [[ "$TP_SIZE" != 2 ]]; } ||
       { config_key_has_explicit_value PP_SIZE && [[ "$PP_SIZE" != 2 ]]; }; then
      die "This Qwen4 profile requires DP_SIZE=1, TP_SIZE=2 and PP_SIZE=2."
      return 1
    fi
    DP_SIZE=1
    TP_SIZE=2
    PP_SIZE=2
  fi
  if [[ -n "${QWEN4_PP_LAYER_PARTITION:-}" ]]; then
    if [[ "${QWEN4_PARALLEL:-}" != tp2pp2 ||
          ! "$QWEN4_PP_LAYER_PARTITION" =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]] ||
       (( BASH_REMATCH[1] + BASH_REMATCH[2] != 40 )); then
      echo "ERROR: QWEN4_PP_LAYER_PARTITION requires two positive layer counts totaling 40 on Qwen4 TP2 x PP2." >&2
      return 1
    fi
  fi
  if [[ "$MODEL_FAMILY" == nemochonk ]]; then
    case "${NEMO_PARALLEL:-}" in
      tp4) TP_SIZE=4; PP_SIZE=1 ;;
      pp4) TP_SIZE=1; PP_SIZE=4 ;;
      "") ;;
      *) die "NEMO_PARALLEL must be tp4 or pp4"; return 1 ;;
    esac
  fi
  local effective_dp_size=${DP_SIZE:-1} effective_pp_size=${PP_SIZE:-1}
  local selected_gpu_count
  if [[ ! "$effective_dp_size" =~ ^[1-9][0-9]*$ || ! "$effective_pp_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: DP_SIZE, TP_SIZE and PP_SIZE must be positive integers." >&2
    return 1
  fi
  DP_SIZE=$effective_dp_size
  selected_gpu_count=$(gpu_device_count "$GPU_DEVICES")
  if [[ -z "${TP_SIZE:-}" ]]; then
    if (( selected_gpu_count % (effective_dp_size * effective_pp_size) == 0 )); then
      TP_SIZE=$((selected_gpu_count / (effective_dp_size * effective_pp_size)))
    else
      TP_SIZE=$selected_gpu_count
    fi
  fi
  if [[ ! "$TP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: DP_SIZE, TP_SIZE and PP_SIZE must be positive integers." >&2
    return 1
  fi
  validate_parallel_layout "$GPU_DEVICES" "$effective_dp_size" "$TP_SIZE" "$effective_pp_size" || return 1
  if [[ "$MODEL_FAMILY" != deepseek_v41 ]]; then
    if [[ -z "${QUANTIZATION:-}" ]]; then
      local _sm75_guessed_quant
      _sm75_guessed_quant=$(guess_quantization "$MODEL_DIR")
      if [[ "${EFFECTIVE_ARCH_MODE:-sm75_native}" == "mainline_compat" ]]; then
        case "${_sm75_guessed_quant,,}" in
          humming|fractional_q4|sm75_wint8|inkling2) _sm75_guessed_quant="" ;;
        esac
      fi
      QUANTIZATION=$_sm75_guessed_quant
    fi
  fi
  if [[ "$MODEL_FAMILY" == muse_glimmer && -n "${KV_CACHE_MIB:-}" &&
        ! "$KV_CACHE_MIB" =~ ^[1-9][0-9]{0,6}$ ]]; then
    echo "ERROR: KV_CACHE_MIB must be a positive integer." >&2
    return 1
  fi
  if muse_int4_kv_selected; then
    # An explicitly exported VLLM_* value wins in the runtime; validate and
    # display that effective value instead of the interactive default.
    if [[ -n "${VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB:-}" ]]; then
      RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=$VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB
    else
      RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=${MUSE_INT4_FLASHINFER_STAGING_MIB:-32}
    fi
    if [[ ! "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: MUSE_INT4_FLASHINFER_STAGING_MIB / VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB must be a positive integer." >&2
      return 1
    fi
  fi
  if [[ "$MODEL_FAMILY" == inkling2 ]]; then
    RESOLVED_INKLING_PREFIX_TILE=${INKLING_PREFIX_TILE:-16384}
    if [[ ! "$RESOLVED_INKLING_PREFIX_TILE" =~ ^[1-9][0-9]*$ ]]; then
      echo "ERROR: INKLING_PREFIX_TILE must be a positive integer." >&2
      return 1
    fi
  fi
  MAX_MODEL_LEN=${MAX_MODEL_LEN:-$(default_context_tokens)}
  GPU_UTIL=${GPU_UTIL:-$(default_gpu_util)}
  MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2048}
  MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
  validate_prefill_settings "${LONG_PREFILL_TOKEN_THRESHOLD:-$DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD}" \
    "${PREFILL_SCHEDULE_INTERVAL:-$DEFAULT_PREFILL_SCHEDULE_INTERVAL}" || return 1
  ALLOW_KV_OVERSUBSCRIPTION=$(normalize_bool "${ALLOW_KV_OVERSUBSCRIPTION:-0}")
  MTP_K=${MTP_K:-0}
  SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}
  SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=${SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION:-0}
  if ! gpu_device_order_matches_selection "$GPU_DEVICES" "$GPU_DEVICES"; then
    echo "ERROR: GPU_DEVICES must contain unique numeric GPU indices." >&2
    return 1
  fi
  if [[ -n "${CUSTOM_ALL_REDUCE_MODE:-}" ]]; then
    CUSTOM_ALL_REDUCE_MODE=$(normalize_custom_all_reduce_mode "$CUSTOM_ALL_REDUCE_MODE") || {
      echo "ERROR: CUSTOM_ALL_REDUCE_MODE must be auto or off." >&2
      return 1
    }
    if [[ -n "${DISABLE_CUSTOM_ALL_REDUCE:-}" ]]; then
      echo "ERROR: CUSTOM_ALL_REDUCE_MODE cannot be combined with DISABLE_CUSTOM_ALL_REDUCE." >&2
      return 1
    fi
  fi
  QWEN_FLASH_HAS_PLE=0
  RESOLVED_PLE_PLACEMENT=""
  if [[ "$MODEL_FAMILY" == qwen4 || "$MODEL_FAMILY" == qwen4_moe ]] && sm75_features_enabled; then
    RESOLVED_PLE_PLACEMENT=$(requested_ple_placement)
    case "$RESOLVED_PLE_PLACEMENT" in
      auto|ssd|ram) ;;
      *) echo "ERROR: PLE_PLACEMENT must be auto, ssd or ram." >&2; return 1 ;;
    esac
    if qwen_checkpoint_has_ple "$MODEL_DIR"; then
      QWEN_FLASH_HAS_PLE=1
      if [[ "$RESOLVED_PLE_PLACEMENT" == auto ]]; then
        RESOLVED_PLE_PLACEMENT=$(python3 "$MANAGER_ROOT/tools/ple_placement.py" "$MODEL_DIR") || return 1
      fi
    fi
  fi
  prepare_flash_next_profile || return 1
  sm75_compat_route_guard || return 1
  PORT=${PORT:-8000}
  if config_key_has_override REASONING_BUDGET && [[ -n "${REASONING_BUDGET:-}" ]]; then
    echo "ERROR: Set thinking_token_budget per request in the Docker API." >&2
    return 1
  fi
  if [[ "${SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH:-0}" == 1 ]] || \
    [[ "$(json_config_field "${SPECULATIVE_CONFIG:-}" disable_padded_drafter_batch 2>/dev/null || true)" == true ]]; then
    echo "ERROR: vLLM $DOCKER_VLLM_VERSION removed disable_padded_drafter_batch." >&2
    return 1
  fi
  # Legacy MODE (env/CLI/profile) is resolved by apply_runtime_policy; here we
  # only need the safety gate applied before route validation that safe itself
  # fixes up (e.g. quantized KV, speculative route).
  migrate_legacy_aggressive_allowlist || return 1
  if [[ -n "${MODE:-}" ]]; then
    local _legacy_mode=${MODE:-}
    runtime_policy_apply_legacy_mode "$_legacy_mode" "MODE" || return 1
    unset MODE || true
  fi
  if [[ "${SAFETY_DIAGNOSTICS:-0}" == 1 ]] && declare -F apply_runtime_policy_safe >/dev/null 2>&1; then
    # Safe is enforced before any tier-specific validation below so the
    # oracle route is never rejected for settings safe itself forces off
    # (quantized KV, speculative decode, compilation config...). apply_mode
    # runs again after prepare_runtime_defaults for the final state.
    apply_mode_strict_safe || return 1
  fi
  SERVICE_SCOPE=${SERVICE_SCOPE:-local}
  validate_api_allowed_origins || return 1
  if [[ "$MODEL_FAMILY" == qwen4_moe ]]; then
    # Normalize float16/fp16 before launch so direct invocations and state
    # files that bypass apply_mode still reach QSA with a supported value.
    # Leave SAFETY_DIAGNOSTICS=1 input untouched so the strict safety gate
    # does not misread the normalized "auto" value as a user conflict;
    # apply_runtime_policy normalizes after the safety checks.
    if [[ "${SAFETY_DIAGNOSTICS:-0}" != 1 ]]; then
      case "${KV_CACHE_DTYPE:-}" in
        float16|fp16) KV_CACHE_DTYPE=auto ;;
      esac
    fi
    # Reject any other unknown dtype here instead of failing after the worker
    # has loaded the model.
    case "${KV_CACHE_DTYPE:-}" in
      ""|auto|float16|fp16|bfloat16|fp8|fp8_e4m3|nvfp4) ;;
      *)
        echo "ERROR: Qwen4 routes only support KV_CACHE_DTYPE auto/float16/fp16, bfloat16, fp8, fp8_e4m3 or nvfp4; got '${KV_CACHE_DTYPE}'." >&2
        return 1
        ;;
    esac
  fi
  if [[ "${KV_CACHE_DTYPE:-}" == nvfp4 && "$MODEL_FAMILY" != nemochonk &&
        "$MODEL_FAMILY" != muse_glimmer ]]; then
    local nvfp4_route
    nvfp4_route="${PP_SIZE:-1}:$(effective_speculative_method):$(effective_speculative_tokens)"
    if [[ "$MODEL_FAMILY" != qwen4_moe ]] ||
       ! mode_allows_graph_compilation || ! mode_allows_fast_features || [[
          "$TP_SIZE" != 2 ||
          "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" != 1 || "${QWEN4_LOOP:-0}" == 1 ||
          "${ENFORCE_EAGER:-0}" == 1 ||
          "${DISABLE_HYBRID_KV_CACHE_MANAGER:-0}" == 1 ||
          ( -n "${MAMBA_CACHE_MODE:-}" && "${MAMBA_CACHE_MODE:-}" != align ) ]] ||
       ! is_on_sm75_gpu_set; then
      echo "ERROR: NVFP4 KV requires Qwen4 SM75 TP2 x PP1 with a graph-enabled fast/aggressive tier, DCP1 and mamba align." >&2
      return 1
    fi
    case "$nvfp4_route" in
      1:dflash:7)
        if ! is_dflash2_draft "$(effective_speculative_model)"; then
          echo "ERROR: Qwen4 NVFP4 KV TP2 x PP1 requires DFlash2 n=7." >&2
          return 1
        fi
        ;;
      2:none:0|2:mtp:*)
        if [[ "${QWEN4_PARALLEL:-}" != tp2pp2 || -n "${SPECULATIVE_CONFIG:-}" ]]; then
          echo "ERROR: Qwen4 NVFP4 KV TP2 x PP2 requires QWEN4_PARALLEL=tp2pp2 with autoregressive or MTP decoding." >&2
          return 1
        fi
        if [[ "$nvfp4_route" == 2:mtp:* ]]; then
          local draft_model
          draft_model=$(effective_speculative_model)
          if [[ -z "$draft_model" || "$draft_model" -ef "$MODEL_DIR" ]] ||
             ! qwen4_mtp_draft "$draft_model"; then
            echo "ERROR: Qwen4 NVFP4 KV TP2 x PP2 MTP requires a separate Qwen4 MoE MTP draft checkpoint via SPECULATIVE_MODEL." >&2
            return 1
          fi
        fi
        ;;
      *)
        echo "ERROR: NVFP4 KV requires Qwen4 NVFP4, SM75 TP2 x PP1 with DFlash2 n=7, or TP2 x PP2 autoregressive/MTP." >&2
        return 1
        ;;
    esac
  fi
  if [[ "${KV_CACHE_DTYPE:-}" == nvfp4 && "$MODEL_FAMILY" == muse_glimmer ]]; then
    if ! mode_allows_graph_compilation || ! mode_allows_fast_features || [[
          "$(effective_speculative_method)" != dflash ||
          "$(effective_speculative_tokens)" != 7 ]] ||
       ! muse_nvfp4_parallel_supported || ! is_on_sm75_gpu_set ||
       ! is_dflash2_draft "$(effective_speculative_model)"; then
      echo "ERROR: Muse NVFP4 KV requires SM75 TP2 x PP1, TP4 x PP1, or a Muse TP2 x PP2 route, with a graph-enabled fast/aggressive tier and DFlash2 n=7." >&2
      return 1
    fi
  fi
  normalize_message_type_defaults || return 1
  prepare_activation_steering_runtime || return 1
  prepare_nemochonk_profile || return 1
  if [[ "$MODEL_FAMILY" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 && "$MESSAGE_TYPE" == text+image ]]; then
    MM_PROCESSOR_KWARGS='{"size":{"shortest_edge":50176,"longest_edge":50176}}'
    SKIP_MM_PROFILING=1
  fi
  prepare_deepseek_v41_profile || return 1
  derive_yarn_overrides || return 1
  if is_dspine2_route; then
    DISABLE_PREFIX_CACHING=1
    ENABLE_PREFIX_CACHING=0
    MAMBA_CACHE_MODE=""
    export DISABLE_PREFIX_CACHING ENABLE_PREFIX_CACHING MAMBA_CACHE_MODE
  fi
  apply_speculative_runtime_defaults
  apply_prefix_cache_defaults || return 1
  if [[ "${SAFETY_DIAGNOSTICS:-0}" == 1 ]]; then
    # Re-assert the non-bypassable safety contract AFTER profile/runtime-default
    # resolution (prefix-cache/spec/steering defaults computed above must not
    # smuggle non-safe settings back in). apply_runtime_policy runs again after
    # collect_config_env; this keeps the pre-validation state consistent.
    apply_runtime_policy_safe || return 1
  fi
  if is_docker_tp4_t10_qwen_profile && ! config_key_has_override GPU_UTIL; then
    # Refresh saved defaults when Prefix Cache was changed in the menu.
    GPU_UTIL=$(docker_profile_gpu_util "$(resolve_profile_file)" "$GPU_UTIL")
  fi
  validate_disk_kv_cache_config || return 1
  ENABLE_AUTO_TOOL_CHOICE=$(normalize_bool "${ENABLE_AUTO_TOOL_CHOICE:-0}")
  apply_family_reasoning_defaults
  if [[ "$ENABLE_AUTO_TOOL_CHOICE" == "1" ]]; then
    apply_family_tool_parser_default
    if ! config_key_has_explicit_value VLLM_ENFORCE_STRICT_TOOL_CALLING; then
      VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-1}
    fi
  fi
  validate_runtime_policy || { echo "ERROR: invalid runtime configuration (runtime policy)." >&2; exit 1; }
  validate_optimization_level || return 1
  case "${THINKING_HISTORY:-native}" in
    native|off|last|adaptive) ;;
    *)
      echo "ERROR: THINKING_HISTORY must be native, off, last, or adaptive." >&2
      return 1
      ;;
  esac
  validate_spec_decode_metrics || return 1
  validate_dflash_prep_seq_lens || return 1
  validate_fastdecode_env_switches || return 1
  validate_repetition_penalty || return 1
  validate_speculative_route || return 1
  validate_dspine2_route || return 1
  local speculative_method
  speculative_method=$(effective_speculative_method || true)
  case "${QWEN4_LOOP:-0}" in
    0) ;;
    1)
      if [[ "$MODEL_FAMILY" != qwen4_moe || "${PP_SIZE:-1}" != 1 ||
          ( "$TP_SIZE" != 2 && "$TP_SIZE" != 4 ) ]]; then
        echo "ERROR: Looped Qwen4 requires Qwen4-35B-A3B with TP2 or TP4 and PP1." >&2
        return 1
      fi
      if [[ "$speculative_method" != dflash && "$speculative_method" != none ]]; then
        echo "ERROR: Looped Qwen4 supports DFlash2 or autoregressive decoding." >&2
        return 1
      fi
      if [[ ! -f "${QWEN4_LOOP_ADAPTER:-}" || ! -r "$QWEN4_LOOP_ADAPTER" ]]; then
        echo "ERROR: Set --qwen4-loop-adapter to the local Looped Qwen4 v3 safetensors file." >&2
        return 1
      fi
      QWEN4_LOOP_ADAPTER=$(realpath -e -- "$QWEN4_LOOP_ADAPTER") || return 1
      if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
        echo "ERROR: Looped Qwen4 is incompatible with the disk prefix KV cache." >&2
        return 1
      fi
      ;;
    *) echo "ERROR: QWEN4_LOOP must be 0 or 1." >&2; return 1 ;;
  esac
  validate_nccl_p2p_level || return 1
  if [[ -n "${DECODE_CONTEXT_PARALLEL_SIZE:-}" ]]; then
    local dcp2_kv_dtype_ok=0
    case "${KV_CACHE_DTYPE:-}" in
      fp8|fp8_e4m3|auto|float16|fp16) dcp2_kv_dtype_ok=1 ;;
    esac
    if [[ "$DECODE_CONTEXT_PARALLEL_SIZE" != 2 || "$MODEL_FAMILY" != qwen4_moe ||
          "$TP_SIZE" != 4 || "${PP_SIZE:-1}" != 1 || "$(docker_resolved_kv_cache_layout)" != BLNHC ||
          "$dcp2_kv_dtype_ok" != 1 ||
          ( "$speculative_method" != dflash && ( "${QWEN4_LOOP:-0}" != 1 || "$speculative_method" != none ) ) ]]; then
      echo "ERROR: This context-parallel route requires Qwen4, FP8 or FP16 KV, TP4 × PP1, DCP2, BLNHC, and DFlash2 or Looped Qwen4 AR." >&2
      return 1
    fi
  fi
  prepare_disk_kv_checkpoint_fingerprint || return 1
}

collect_config_env() {
  local profile_file rc=0
  if profile_file=$(resolve_profile_file); then
    apply_profile_overrides "$profile_file" || die "Invalid profile: $profile_file"
  elif [[ -n "${PROFILE_FILE:-}${PROFILE:-}" ]]; then
    die "Profile not found: ${PROFILE_FILE:-$PROFILE}"
  fi
  apply_non_sm75_compat_gate || die "SM75/mainline compatibility gate failed."
  prepare_runtime_defaults || rc=$?
  if (( rc != 0 )); then
    echo "ERROR: invalid runtime configuration." >&2
    exit "$rc"
  fi
  sm75_compat_route_guard || exit 1
}

print_review() {
  select_model_runtime_image
  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  local arch_mode_label=${EFFECTIVE_ARCH_MODE:-sm75_native}
  local gpu_caps_label=${EFFECTIVE_GPU_CAPS_DISPLAY:-unknown}
  local gpu_arch_class_label=${EFFECTIVE_GPU_ARCH_CLASS:-unknown}
  local gpu_arch_mixed_label=""
  [[ "${EFFECTIVE_GPU_ARCH_MIXED:-0}" == "1" ]] && gpu_arch_mixed_label=", mixed"
  local ignored_sm75_label
  ignored_sm75_label=$(sm75_ignored_settings_label)
  if [[ "${SAFETY_DIAGNOSTICS:-0}" == 1 ]]; then
    safe_mode_banner_lines
  fi
  local message_type=${MESSAGE_TYPE:-text-only} ple_label=n/a kv_budget=auto
  local kv_layout
  kv_layout=$(docker_resolved_kv_cache_layout)
  if [[ -n "${KV_CACHE_MIB:-}" ]]; then
    kv_budget="$KV_CACHE_MIB MiB/GPU"
  fi
  if [[ "$MODEL_FAMILY" == nemochonk && -n "${NEMO_KV_GPU_MIB:-}" ]]; then
    kv_budget+=" ($NEMO_KV_GPU_MIB MiB VRAM + $((KV_CACHE_MIB - NEMO_KV_GPU_MIB)) MiB host per GPU)"
  fi
  if [[ "${QWEN_FLASH_HAS_PLE:-0}" == 1 ]]; then
    ple_label=$RESOLVED_PLE_PLACEMENT
    if [[ "$(requested_ple_placement)" == auto ]]; then
      ple_label="auto ($ple_label)"
    fi
  fi

  if [[ "${FLASH_NEXT_ROUTE:-}" == gguf ]]; then
    kv_budget+=", QSA GPU before spill ${GGUF_QSA_GPU_MIB:-0} MiB/GPU, QSA RAM ${GGUF_QSA_CPU_GIB:-0} GiB/GPU, expert RAM ${GGUF_EXPERT_CPU_GIB:-0} GiB/GPU"
    kv_budget+=", hot expert slots ${GGUF_EXPERT_CACHE_SLOTS:-0}"
  fi

  resolve_qwen4_sm75_tuning 2>/dev/null || true
  cat <<EOF
Launch summary:
  Fork release:         v$VERSION
  Runtime identity:     $DOCKER_RUNTIME_IDENTITY
  Base vLLM:            $DOCKER_VLLM_VERSION
  Runtime image:        $VLLM_DOCKER_IMAGE
  Model directory:      $MODEL_DIR
  Draft model:          ${SPECULATIVE_MODEL:-not selected}
  Served name:          $SERVED_NAME
  Model architecture:   $MODEL_FAMILY
  vLLM --quantization:  ${QUANTIZATION:-auto}
  SM75 prefer Humming: $({ qwen_sm75_prefers_humming || muse_nvfp4_humming_selected; } && printf enabled || printf disabled)
  W/A type:             $(guess_precision_scheme "$MODEL_DIR" "${QUANTIZATION:-}")
  GPU devices:          ${GPU_DEVICES:-$(detect_default_gpu_devices)}
  Arch mode:            $arch_mode_label
  Selected GPU caps:    $gpu_caps_label (${gpu_arch_class_label}${gpu_arch_mixed_label})
  Ignored SM75 settings: $ignored_sm75_label
  Parallel layout:      DP${DP_SIZE:-1} x TP${TP_SIZE} x PP${PP_SIZE:-1}
  DP/TP/PP rank layout: $(format_tp_rank_groups "${GPU_DEVICES:-$(detect_default_gpu_devices)}" "$TP_SIZE" "${DP_SIZE:-1}")
  KV precision:         ${KV_CACHE_DTYPE:-fp16}
  KV page layout:       ${kv_layout:-auto}${DECODE_CONTEXT_PARALLEL_SIZE:+ (DCP=${DECODE_CONTEXT_PARALLEL_SIZE})}
  NCCL P2P level:       ${NCCL_P2P_LEVEL:-default}
  Optimization level:   $(if [[ -n "${OPTIMIZATION_LEVEL:-}" ]]; then printf -- '-O%s' "$OPTIMIZATION_LEVEL"; else printf 'default'; fi)
  TQ diagnostics:       $(current_tq_diagnostics_label)
  Prefix cache:         $(current_prefix_cache_label)
  Prefix retention:     next-turn $(current_prefix_cache_next_turn_label), interval ${PREFIX_CACHE_RETENTION_INTERVAL:-default}
  Disk KV cache:        ${KV_DISK_CACHE_DIR:-disabled}
  Disk KV scope:        $([[ -n "${KV_DISK_CACHE_DIR:-}" ]] && printf '%s (ratio %s, min shared %s tokens)' "${KV_DISK_CACHE_SCOPE:-full}" "$(format_disk_kv_ratio_percent "${KV_DISK_CACHE_RATIO:-75}")" "${KV_DISK_CACHE_MIN_TOKENS:-512}" || printf 'n/a')
  PLE placement:        $ple_label
  Looped Qwen4:         ${QWEN4_LOOP:-0}
  Fixed KV budget:      $kv_budget
  Checkpoint fingerprint: $([[ -n "${KV_DISK_CACHE_DIR:-}" ]] && printf '%s' "$DISK_KV_CHECKPOINT_FINGERPRINT" || printf 'n/a')
  CPU staging bytes:    $([[ -n "${KV_DISK_CACHE_DIR:-}" ]] && printf '%s' "$KV_DISK_CPU_BYTES" || printf 'n/a')
  Disk KV hash seed:    $([[ -n "${KV_DISK_CACHE_DIR:-}" ]] && printf '%s' "${PYTHONHASHSEED:-0}" || printf 'n/a')
  Custom all-reduce:    $(current_custom_all_reduce_label)
  Mamba cache mode:     $([[ -n "${FLASH_NEXT_ROUTE:-}" ]] && printf 'default' || printf '%s' "${MAMBA_CACHE_MODE:-auto}")
  Context tokens:       $MAX_MODEL_LEN
  GPU util:             $GPU_UTIL
  Max batched tokens:   $MAX_BATCHED_TOKENS
  Max sequences:        $MAX_NUM_SEQS
  KV oversubscription:  ${ALLOW_KV_OVERSUBSCRIPTION:-0}
  Concurrent prefill:   ${LONG_PREFILL_TOKEN_THRESHOLD:-$DEFAULT_LONG_PREFILL_TOKEN_THRESHOLD} tokens (0 disables)
  Prefill interval:     ${PREFILL_SCHEDULE_INTERVAL:-$DEFAULT_PREFILL_SCHEDULE_INTERVAL} scheduler steps
  No async scheduling:  ${NO_ASYNC_SCHEDULING:-0}
  CUDA graph captures:  $(current_cudagraph_capture_label)
  CUDA graph memory estimate: $(current_cudagraph_memory_profile_label)
  Spec decode:          $(current_speculative_label)
  Spec metrics:         ${PER_REQUEST_SPEC_DECODE_METRICS:-none}
  FlashInfer spec prefetch: ${VLLM_DFLASH_PREP_SEQ_LENS:-0}
  Muse W4A8 merge gate: ${VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE:-0}
  Triton non-causal split-K: ${VLLM_TRITON_NONCAUSAL_SPLITK:-0}
  DFlash draft fetch:   $(current_dflash_download_route_label)
  Message type:         $message_type
  Chat template:        $(current_template_label)
  Reasoning default:    $(current_reasoning_label)
  Repetition penalty:   $(current_repetition_penalty_label)
  Tool calling:         $(current_tool_calling_label)
  Prompt details:       ${ENABLE_PROMPT_TOKENS_DETAILS:-1}
  Safety diagnostics:   ${SAFETY_DIAGNOSTICS:-0} (source: ${SAFETY_DIAGNOSTICS_SOURCE:-default})
  Graph policy:         ${GRAPH_POLICY:-auto} (source: ${GRAPH_POLICY_SOURCE:-default}) -> $(resolved_graph_mode 2>/dev/null || printf 'invalid')
  Qwen4 SM75 tuning:    ${QWEN4_SM75_TUNING:-auto} (resolved: ${QWEN4_SM75_TUNING_RESOLVED:-0})
  Qwen4 HC-SP:          ${QWEN4_HC_SP:-auto}
  Qwen4 WMMA decode indexer: ${QWEN4_QSA_INDEXER_DECODE_WMMA:-0} (requires Qwen4 SM75 tuning)
  Qwen4 calibrated FP8 KV scales: ${QWEN4_SM75_DEFAULT_KV_SCALES:-1}
  Live metrics:         ${LIVE_METRICS:-1} (DISABLE_LOG_STATS=${DISABLE_LOG_STATS:-0})
  Legacy mode preset:   ${LEGACY_MODE_VALUE:-none}${LEGACY_MODE_SOURCE:+ (source: $LEGACY_MODE_SOURCE)}
  Effective launch env: ENFORCE_EAGER=${ENFORCE_EAGER:-<unset>} KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-<unset>} SPECULATIVE_METHOD=${SPECULATIVE_METHOD:-<unset>} SPECULATIVE_TOKENS=${SPECULATIVE_TOKENS:-<unset>}
  Spec graph policy:    $(spec_graph_policy_label)
  Strict tool calling:  VLLM_ENFORCE_STRICT_TOOL_CALLING=${VLLM_ENFORCE_STRICT_TOOL_CALLING:-0}
  Activation steering:  $(current_activation_steering_label)
  Port:                 $PORT
  Scope:                $SERVICE_SCOPE
  API CORS origins:     $(effective_api_allowed_origins)
EOF
  echo
  if [[ "$MODEL_FAMILY" == qwen4_moe ]]; then
    printf '  Qwen4 routed experts: %s\n\n' "$(current_qwen4_moe_label)"
  fi
  if muse_int4_kv_selected; then
    printf '  FlashInfer INT4 prefill staging budget: %s MiB/GPU\n\n' "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB"
  fi
  if [[ "$MODEL_FAMILY" == nemochonk ]]; then
    printf '  FlashInfer prefill staging budget: %s MiB/GPU\n' "$RESOLVED_NEMO_FLASHINFER_STAGING_MIB"
    printf '  SM75 indexer fast prefill limit:   %s tokens\n\n' "$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS"
  fi
  if sm75_features_enabled && [[ "$MODEL_FAMILY" == inkling2 ]]; then
    printf '  Prefix prefill tile:   %s tokens\n\n' "$RESOLVED_INKLING_PREFIX_TILE"
  fi
}

start_configured_service() {
  if [[ -z "${MODEL_DIR:-}" ]]; then
    echo "Set item 1: weight/checkpoint directory first."
    pause_enter
    return 0
  fi
  if [[ "${MUSE_PARALLEL:-}" == tp2pp2 || "${QWEN4_PARALLEL:-}" == tp2pp2 ]]; then
    local DP_SIZE=${DP_SIZE:-} TP_SIZE=${TP_SIZE:-} PP_SIZE=${PP_SIZE:-}
  fi

  apply_non_sm75_compat_gate || { restore_sm75_gate_memory; pause_enter; return 0; }
  if ! prepare_runtime_defaults; then
    restore_sm75_gate_memory
    pause_enter
    return 0
  fi
  sm75_compat_route_guard || { restore_sm75_gate_memory; pause_enter; return 0; }

  apply_mode
  set_sm75_runtime_env
  START_TIMEOUT=${START_TIMEOUT:-900}
  print_review
  if current_service_info >/dev/null; then
    confirm_restart_existing || {
      restore_sm75_gate_memory
      pause_enter
      return 0
    }
  else
    confirm_start || { restore_sm75_gate_memory; return 0; }
  fi

  if launch_server; then
    restore_sm75_gate_memory
    echo
    echo "Press Enter to return to the main menu. The service will keep running."
    pause_enter
  else
    restore_sm75_gate_memory
    echo
    echo "Returned to main menu."
    pause_enter
  fi
}

menu_value() {
  local value=${1:-}
  if [[ -n "$value" ]]; then
    printf '%s' "$value"
  else
    printf '<unset>'
  fi
}

render_main_menu_item() {
  local idx=$1
  local current=$2
  local text=$3

  MAIN_MENU_ITEM_LINES[$idx]=${MAIN_MENU_RENDERED_LINES:-0}
  if (( idx == current )); then
    printf ' > %s\n' "$text"
  else
    printf '   %s\n' "$text"
  fi
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
}

main_menu_item_text() {
  local idx=$1
  local gpu_devices dp_size tp_size pp_size

  case "$idx" in
    1) printf '1. Target model:     %s' "$(menu_value "${MODEL_DIR:-}")" ;;
    2) printf '2. Profile:          %s' "$(current_profile_label)" ;;
    3)
      gpu_devices=${GPU_DEVICES:-$(detect_default_gpu_devices)}
      dp_size=${DP_SIZE:-1}
      pp_size=${PP_SIZE:-1}
      if [[ -n "${TP_SIZE:-}" ]]; then
        tp_size=$TP_SIZE
      else
        tp_size=$(gpu_device_count "$gpu_devices")
        if (( dp_size > 0 && pp_size > 0 && tp_size % (dp_size * pp_size) == 0 )); then
          tp_size=$((tp_size / (dp_size * pp_size)))
        fi
      fi
      if [[ "${MUSE_PARALLEL:-}" == tp2pp2 || "${QWEN4_PARALLEL:-}" == tp2pp2 ]]; then
        dp_size=1
        tp_size=2
        pp_size=2
      fi
      printf '3. GPU/DP/TP/PP:    %s / DP%s TP%s x PP%s' \
        "$(menu_value "$gpu_devices")" "$dp_size" "$tp_size" "$pp_size"
      ;;
    4) printf '4. Runtime policy:   safety=%s graph=%s live-metrics=%s' "$(ui_policy_safety_label)" "$(ui_policy_graph_label)" "$(ui_policy_live_label)" ;;
    5) printf '5. Port:             %s' "${PORT:-8000}" ;;
    6) printf '6. Service scope:    %s' "$(current_scope_label)" ;;
    7) printf '7. Help' ;;
    8) printf '8. Start service' ;;
    9) printf '9. Stop service' ;;
    10) printf 'M. Live monitor' ;;
    0) printf '0. Exit' ;;
  esac
}

render_main_menu_item_at_cursor() {
  local idx=$1
  local current=$2
  local text

  text=$(main_menu_item_text "$idx")
  printf '\r\033[2K'
  if (( idx == current )); then
    printf ' > %s' "$text"
  else
    printf '   %s' "$text"
  fi
}

main_menu_supports_in_place_update() {
  terminal_supports_in_place_update
}

update_main_menu_selection() {
  local previous=$1
  local current=$2
  local previous_line=${MAIN_MENU_ITEM_LINES[$previous]:-}
  local current_line=${MAIN_MENU_ITEM_LINES[$current]:-}
  local prompt_line=${MAIN_MENU_PROMPT_LINE:-}
  local offset

  [[ "$previous_line" =~ ^[0-9]+$ ]] || return 1
  [[ "$current_line" =~ ^[0-9]+$ ]] || return 1
  [[ "$prompt_line" =~ ^[0-9]+$ ]] || return 1

  offset=$((prompt_line - previous_line))
  printf '\033[%sA' "$offset" >/dev/tty
  render_main_menu_item_at_cursor "$previous" -1 >/dev/tty

  offset=$((current_line - previous_line))
  if (( offset > 0 )); then
    printf '\033[%sB' "$offset" >/dev/tty
  elif (( offset < 0 )); then
    printf '\033[%sA' "$((-offset))" >/dev/tty
  fi
  render_main_menu_item_at_cursor "$current" "$current" >/dev/tty

  offset=$((prompt_line - current_line))
  printf '\033[%sB\r\033[2KSelect [0-9/m]: ' "$offset" >/dev/tty
}

render_main_menu() {
  local current=${1:-1}
  local gpu_devices tp_size pp_size
  gpu_devices=${GPU_DEVICES:-$(detect_default_gpu_devices)}
  tp_size=${TP_SIZE:-$(gpu_device_count "$gpu_devices")}
  pp_size=${PP_SIZE:-1}

  if is_tty; then
    clear >/dev/tty 2>/dev/null || true
  fi
  banner
  echo "Main menu"
  echo
  render_service_status
  declare -gA MAIN_MENU_ITEM_LINES=()
  MAIN_MENU_RENDERED_LINES=0
  render_main_menu_item 1 "$current" "$(main_menu_item_text 1)"
  printf '     Draft model:      %s\n' "$(menu_value "${SPECULATIVE_MODEL:-}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  render_main_menu_item 2 "$current" "$(main_menu_item_text 2)"
  printf '     Model architecture: %s\n' "$(menu_value "${MODEL_FAMILY:-}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Served name:      %s\n' "$(menu_value "${SERVED_NAME:-}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     vLLM quant:       %s\n' "$(menu_value "${QUANTIZATION:-auto}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     W/A type:         %s\n' "$(menu_value "$(guess_precision_scheme "${MODEL_DIR:-}" "${QUANTIZATION:-}")")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     KV precision:     %s\n' "$(menu_value "${KV_CACHE_DTYPE:-fp16}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Prefix cache:     %s\n' "$(menu_value "$(current_prefix_cache_label)")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Context tokens:   %s\n' "$(menu_value "${MAX_MODEL_LEN:-$(default_context_tokens)}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     GPU util:         %s\n' "$(menu_value "${GPU_UTIL:-$(default_gpu_util)}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Batch tokens:     %s\n' "$(menu_value "${MAX_BATCHED_TOKENS:-2048}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Max sequences:    %s\n' "$(menu_value "${MAX_NUM_SEQS:-1}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Spec decode:      %s\n' "$(menu_value "$(current_speculative_label)")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Message type:     %s\n' "$(menu_value "${MESSAGE_TYPE:-text-only}")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Chat template:    %s\n' "$(menu_value "$(current_template_label)")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Reasoning:        %s\n' "$(menu_value "$(current_reasoning_label)")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  printf '     Tool calling:     %s\n' "$(menu_value "$(current_tool_calling_label)")"
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  render_main_menu_item 3 "$current" "$(main_menu_item_text 3)"
  render_main_menu_item 4 "$current" "$(main_menu_item_text 4)"
  render_main_menu_item 5 "$current" "$(main_menu_item_text 5)"
  render_main_menu_item 6 "$current" "$(main_menu_item_text 6)"
  render_main_menu_item 7 "$current" "$(main_menu_item_text 7)"
  render_main_menu_item 8 "$current" "$(main_menu_item_text 8)"
  render_main_menu_item 9 "$current" "$(main_menu_item_text 9)"
  render_main_menu_item 10 "$current" "$(main_menu_item_text 10)"
  render_main_menu_item 0 "$current" "$(main_menu_item_text 0)"
  echo
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  echo "Use Up/Down, Enter to select. Number keys jump directly. M opens live monitor. Esc/0 exits."
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  echo "Profile presets are optional. They only fill editable runtime parameters."
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  echo
  MAIN_MENU_RENDERED_LINES=$((MAIN_MENU_RENDERED_LINES + 1))
  MAIN_MENU_PROMPT_LINE=$MAIN_MENU_RENDERED_LINES
}

read_main_menu_choice() {
  local current=$1
  local timeout=${2:-}
  local key seq selected_index

  if [[ -n "$timeout" ]]; then
    IFS= read -rsn1 -t "$timeout" key </dev/tty || return 124
  else
    IFS= read -rsn1 key </dev/tty || return 1
  fi

  if [[ "$key" == $'\x04' ]]; then
    printf '\n' >/dev/tty
    return 1
  fi
  if [[ -z "$key" ]]; then
    printf '\n' >/dev/tty
    printf '%s\n' "$current"
    return 0
  fi

  if [[ "$key" == $'\x1b' ]]; then
    seq=$(read_escape_sequence) || seq=""
    if [[ -z "$seq" ]]; then
      return 1
    fi
    case "$seq" in
      "[A"|"OA")
        if (( current == 0 )); then
          current=10
        elif (( current > 1 )); then
          current=$((current - 1))
        else
          current=0
        fi
        printf '__INDEX__:%s\n' "$current"
        return 0
        ;;
      "[B"|"OB")
        if (( current == 0 )); then
          current=1
        elif (( current < 10 )); then
          current=$((current + 1))
        else
          current=0
        fi
        printf '__INDEX__:%s\n' "$current"
        return 0
        ;;
    esac
    printf '\n' >/dev/tty
    return 0
  fi

  printf '\n' >/dev/tty
  if [[ "$key" =~ ^[0-9]$ ]]; then
    printf '%s\n' "$key"
    return 0
  fi
  if [[ "$key" =~ ^[mM]$ ]]; then
    printf '10\n'
    return 0
  fi

  selected_index="$key"
  printf '%s\n' "$selected_index"
}

service_manager() {
  local choice menu_idx=1 previous_menu_idx refresh_timeout rc redraw_menu=1
  local normalized_devices detected_family
  load_manager_state
  if [[ -d "${MODEL_DIR:-}" ]]; then
    detected_family=$(guess_model_family "$MODEL_DIR")
    if [[ -z "${MODEL_FAMILY:-}" || "$MODEL_FAMILY" == "qwen" ]]; then
      MODEL_FAMILY=$detected_family
    fi
  fi
  if [[ -n "${GPU_DEVICES:-}" ]] && \
     normalized_devices=$(gpu_devices_to_indices "$GPU_DEVICES"); then
    GPU_DEVICES=$normalized_devices
  fi
  PORT=${PORT:-8000}
  SERVICE_SCOPE=${SERVICE_SCOPE:-local}

  while true; do
    if (( redraw_menu )); then
      render_main_menu "$menu_idx"
      printf 'Select [0-9/m]: ' >/dev/tty
      redraw_menu=0
    fi
    refresh_timeout=""
    if service_has_live_kv_cache_usage; then
      refresh_timeout=${STATUS_REFRESH_SECONDS:-30}
    fi
    set +e
    choice=$(read_main_menu_choice "$menu_idx" "$refresh_timeout")
    rc=$?
    set -e
    if (( rc == 124 )); then
      redraw_menu=1
      continue
    fi
    if (( rc != 0 )); then
      exit 0
    fi
    case "$choice" in
      __INDEX__:*)
        previous_menu_idx=$menu_idx
        menu_idx=${choice#__INDEX__:}
        if main_menu_supports_in_place_update; then
          update_main_menu_selection "$previous_menu_idx" "$menu_idx" || {
            printf '\n' >/dev/tty
            redraw_menu=1
          }
        else
          printf '\n' >/dev/tty
          redraw_menu=1
        fi
        continue
        ;;
    esac
    redraw_menu=1
    case "$choice" in
      1)
        select_weight_dir
        ;;
      2)
        select_profile_preset
        ;;
      3)
        select_gpu_devices_menu
        ;;
      4)
        select_runtime_policy_menu
        ;;
      5)
        input_port_menu
        ;;
      6)
        select_scope_menu
        ;;
      7)
        show_help
        ;;
      8)
        start_configured_service
        ;;
      9)
        stop_service
        ;;
      10|m|M)
        run_cli_monitor || pause_enter
        ;;
      0|q|Q|quit|exit)
        exit 0
        ;;
      "")
        ;;
      *)
        echo "Unknown choice: $choice"
        pause_enter
        ;;
    esac
  done
}

has_arg() {
  local want=$1
  shift || true
  local arg
  for arg in "$@"; do
    [[ "$arg" == "$want" ]] && return 0
  done
  return 1
}

run_preflight_checks() {
  local report_format=${1:-text}
  local python_bin=${LAUNCHER_PYTHON:-}
  if [[ -z "$python_bin" ]]; then
    if [[ -x "$RUNTIME_ROOT/.venv/bin/python" ]]; then
      python_bin="$RUNTIME_ROOT/.venv/bin/python"
    else
      python_bin=$(command -v python3 || true)
    fi
  fi
  if [[ -z "$python_bin" ]]; then
    echo "ERROR: python3 is required for launcher preflight." >&2
    return 1
  fi

  local gpu_devices=${GPU_DEVICES:-}
  if [[ -z "$gpu_devices" ]]; then
    gpu_devices=$(detect_default_gpu_devices 2>/dev/null || true)
  fi
  local draft_model=""
  local speculative_method
  speculative_method=$(effective_speculative_method)
  if [[ "$speculative_method" != none && "$speculative_method" != mtp && -n "$speculative_method" ]]; then
    draft_model=$(effective_speculative_model)
  fi
  local profile_file=""
  profile_file=$(resolve_profile_file 2>/dev/null || true)

  local -a args=(
    --format "$report_format"
    --model-dir "${MODEL_DIR:-}"
    --draft-model "${draft_model:-}"
    --profile "${PROFILE:-}"
    --profile-file "${profile_file:-${PROFILE_FILE:-}}"
    --model-family "${MODEL_FAMILY:-}"
    --mode "${MODE:-}"
    --gpu-devices "${gpu_devices:-}"
    --port "${PORT:-8000}"
    --service-scope "${SERVICE_SCOPE:-localhost}"
    --log-dir "${LOG_DIR:-}"
    --state-file "${STATE_FILE:-}"
    --runtime-root "${RUNTIME_ROOT:-}"
    --docker-command "${VLLM_DOCKER_COMMAND:-docker}"
    --docker-image "${VLLM_DOCKER_IMAGE:-}"
    --kv-disk-cache-dir "${KV_DISK_CACHE_DIR:-}"
    --kv-disk-cpu-bytes "${KV_DISK_CPU_BYTES:-}"
    --checkpoint-fingerprint "${DISK_KV_CHECKPOINT_FINGERPRINT:-}"
    --tp-size "${TP_SIZE:-1}"
    --pp-size "${PP_SIZE:-1}"
    --dp-size "${DP_SIZE:-1}"
    --kv-cache-dtype "${KV_CACHE_DTYPE:-fp16}"
  )
  if [[ "${FORCE_SM75_FEATURES:-0}" == "1" ]]; then
    args+=(--force-sm75-features)
  fi
  local history_policy
  history_policy=$(effective_thinking_history)
  if [[ -n "$history_policy" && "$history_policy" != native ]]; then
    args+=(--require-thinking-history)
  fi
  "$python_bin" "$PROJECT_ROOT/tools/launcher_preflight.py" "${args[@]}"
}

run_start_flow() {
  collect_config_env || return 1
  apply_runtime_policy || return 1
  set_sm75_runtime_env
  if [[ -n "${INSTANCE_PRESET_SAVE:-}" ]]; then
    save_instance_preset "$INSTANCE_PRESET_SAVE" || return 1
    return 0
  fi
  START_TIMEOUT=${START_TIMEOUT:-900}
  if [[ "${PREFLIGHT:-0}" == "1" && "${PREFLIGHT_JSON:-0}" == "1" ]]; then
    select_model_runtime_image
    run_preflight_checks json
    return $?
  fi
  print_review
  if [[ "${PREFLIGHT:-0}" == "1" ]]; then
    run_preflight_checks text
    return $?
  fi
  if [[ "${PRINT_CONFIG:-0}" == "1" ]] || has_arg "--print-config" "$@"; then
    if [[ -n "${FLASH_NEXT_ROUTE:-}" || "${QWEN_FLASH_HAS_PLE:-0}" == 1 ||
          "$MODEL_FAMILY" == deepseek_v41 || "$MODEL_FAMILY" == qwen4_moe ||
          "$MODEL_FAMILY" == nemochonk ||
          "$MODEL_FAMILY" == muse_glimmer || "$MODEL_FAMILY" == inkling2 ]]; then
      local host_arg=127.0.0.1
      [[ "$SERVICE_SCOPE" == lan ]] && host_arg=0.0.0.0
      build_args "$host_arg"
      printf '  Effective launch env: ENFORCE_EAGER=%s KV_CACHE_DTYPE=%s SPECULATIVE_METHOD=%s SPECULATIVE_TOKENS=%s\n' \
        "${ENFORCE_EAGER:-}" "${KV_CACHE_DTYPE:-}" "${SPECULATIVE_METHOD:-}" "${SPECULATIVE_TOKENS:-}"
      server_command_summary
      echo
    fi
    return 0
  fi
  launch_server
}

main() {
  cd "$MANAGER_ROOT"

  if has_arg "--help" "$@" || has_arg "-h" "$@"; then
    show_help
    exit 0
  fi

  parse_launcher_args "$@"
  register_env_config_overrides
  apply_launcher_path_defaults
  NON_INTERACTIVE=$(normalize_bool "${NON_INTERACTIVE:-0}")
  PRINT_CONFIG=$(normalize_bool "${PRINT_CONFIG:-0}")
  validate_instance_preset_options

  if [[ "$INSTANCE_PRESET_LIST" == "1" ]]; then
    instance_preset_helper list
    exit 0
  fi
  if [[ -n "$INSTANCE_PRESET_DELETE" ]]; then
    instance_preset_helper delete "$INSTANCE_PRESET_DELETE"
    exit 0
  fi
  if [[ -n "$INSTANCE_PRESET_EXPORT_NAME" ]]; then
    instance_preset_helper export "$INSTANCE_PRESET_EXPORT_NAME" "$INSTANCE_PRESET_EXPORT_PATH"
    exit 0
  fi
  if [[ -n "$INSTANCE_PRESET_IMPORT" ]]; then
    if [[ -n "$INSTANCE_PRESET_NAME" ]]; then
      instance_preset_helper import "$INSTANCE_PRESET_IMPORT" --name "$INSTANCE_PRESET_NAME"
    else
      instance_preset_helper import "$INSTANCE_PRESET_IMPORT"
    fi
    exit 0
  fi
  if [[ -n "$INSTANCE_PRESET_LOAD" ]]; then
    load_instance_preset "$INSTANCE_PRESET_LOAD" || exit 1
  fi

  if [[ "${MONITOR_MODE:-0}" == "1" ]]; then
    run_cli_monitor
    exit $?
  fi

  if [[ "${CONSOLE_MODE:-0}" == "1" ]]; then
    run_launcher_console "${CONSOLE_ARGS[@]}"
    exit $?
  fi

  mkdir -p "$LOG_DIR"

  if [[ "${NON_INTERACTIVE:-0}" == "1" || "${PRINT_CONFIG:-0}" == "1" || ! -t 0 ]]; then
    run_start_flow "$@"
  elif [[ "${LAUNCHER_CLASSIC:-0}" == "1" || ! -t 1 ]]; then
    service_manager
  else
    run_launcher_console
  fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
