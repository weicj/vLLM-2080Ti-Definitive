#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../launcher.sh
source "$ROOT/launcher.sh"

fixture_dir=$(mktemp -d)
trap 'rm -rf -- "$fixture_dir"' EXIT
MODEL_DIR="$fixture_dir/model"
SPECULATIVE_METHOD=none
SPECULATIVE_MODEL=unused/repo-id
KV_DISK_CACHE_DIR=/mnt/nvme/kv-cache
KV_DISK_CPU_BYTES=4294967296
KV_DISK_CACHE_SCOPE=auto:30
KV_DISK_CACHE_RATIO=75
KV_DISK_CACHE_MIN_TOKENS=512
ENABLE_PREFIX_CACHING=1
DISABLE_PREFIX_CACHING=0
CHECKPOINT_FINGERPRINT_CACHE_DIR="$fixture_dir/fingerprint-cache"
mkdir -p "$MODEL_DIR" "$fixture_dir/draft"
printf 'original weights\n' > "$MODEL_DIR/model.safetensors"
printf 'draft weights\n' > "$fixture_dir/draft/model.safetensors"
prepare_disk_kv_checkpoint_fingerprint
original_fingerprint=$DISK_KV_CHECKPOINT_FINGERPRINT
[[ -n "$(find "$CHECKPOINT_FINGERPRINT_CACHE_DIR" -name '*.json' -print -quit)" ]]
prepare_disk_kv_checkpoint_fingerprint
[[ "$DISK_KV_CHECKPOINT_FINGERPRINT" == "$original_fingerprint" ]]
printf 'replacement weights\n' > "$MODEL_DIR/model.safetensors"
prepare_disk_kv_checkpoint_fingerprint
replacement_fingerprint=$DISK_KV_CHECKPOINT_FINGERPRINT
[[ "$replacement_fingerprint" != "$original_fingerprint" ]]
SPECULATIVE_METHOD=mtp
prepare_disk_kv_checkpoint_fingerprint
[[ "$DISK_KV_CHECKPOINT_FINGERPRINT" == "$replacement_fingerprint" ]]
SPECULATIVE_METHOD=dflash
SPECULATIVE_MODEL="$fixture_dir/draft"
prepare_disk_kv_checkpoint_fingerprint
draft_fingerprint=$DISK_KV_CHECKPOINT_FINGERPRINT
[[ "$draft_fingerprint" != "$replacement_fingerprint" ]]
printf 'new draft weights\n' > "$fixture_dir/draft/model.safetensors"
prepare_disk_kv_checkpoint_fingerprint
[[ "$DISK_KV_CHECKPOINT_FINGERPRINT" != "$draft_fingerprint" ]]
SPECULATIVE_METHOD=none
SPECULATIVE_MODEL=unused/repo-id
prepare_disk_kv_checkpoint_fingerprint
[[ "$DISK_KV_CHECKPOINT_FINGERPRINT" == "$replacement_fingerprint" ]]

validate_disk_kv_cache_config

config=$(disk_kv_transfer_config)
python3 - "$config" "$DISK_KV_CHECKPOINT_FINGERPRINT" <<'PY'
import json
import sys

config = json.loads(sys.argv[1])
assert config["kv_connector"] == "OffloadingConnector"
assert config["kv_role"] == "kv_both"
extra = config["kv_connector_extra_config"]
assert extra["cpu_bytes_to_use"] == 4294967296
assert extra["spec_name"] == "TieringOffloadingSpec"
assert extra["prefix_cache_scope"] == "auto:30"
assert extra["prefix_cache_ratio"] == 0.75
assert extra["prefix_cache_min_tokens"] == 512
assert extra["secondary_tiers"] == [
    {
        "type": "fs",
        "root_dir": f"/mnt/nvme/kv-cache/checkpoint-{sys.argv[2]}",
    }
]
PY

# Default scope remains upstream-compatible full; ratio accepts both fraction
# and percent forms and displays normalized as percent. The display must
# round-trip values at or below 1% (bare "1" means 100%, not 1%).
[[ "$(format_disk_kv_ratio_percent 0.5)" == "50%" ]]
[[ "$(format_disk_kv_ratio_percent 75%)" == "75%" ]]
[[ "$(format_disk_kv_ratio_percent 75)" == "75%" ]]
[[ "$(format_disk_kv_ratio_percent 1)" == "100%" ]]
[[ "$(format_disk_kv_ratio_percent 0.01)" == "1%" ]]
[[ "$(format_disk_kv_ratio_percent 1%)" == "1%" ]]
[[ "$(format_disk_kv_ratio_percent 0.5%)" == "0.5%" ]]
KV_DISK_CACHE_SCOPE=
KV_DISK_CACHE_RATIO=75%
validate_disk_kv_cache_config
default_config=$(disk_kv_transfer_config)
python3 - "$default_config" <<'PY'
import json
import sys

extra = json.loads(sys.argv[1])["kv_connector_extra_config"]
assert extra["prefix_cache_scope"] == "full"
assert extra["prefix_cache_ratio"] == 0.75
PY
KV_DISK_CACHE_RATIO=$(format_disk_kv_ratio_percent 1%)
validate_disk_kv_cache_config
one_percent_config=$(disk_kv_transfer_config)
python3 - "$one_percent_config" <<'PY'
import json
import sys

extra = json.loads(sys.argv[1])["kv_connector_extra_config"]
assert extra["prefix_cache_ratio"] == 0.01, extra
PY
KV_DISK_CACHE_SCOPE=auto:30
KV_DISK_CACHE_RATIO=75

MODEL_DIR=/mnt/models/test
MODEL_FAMILY=qwen35
SERVED_NAME=test
MODE=normal
PORT=8000
TP_SIZE=4
PP_SIZE=1
GPU_UTIL=0.75
MAX_MODEL_LEN=4096
MAX_NUM_SEQS=1
MAX_BATCHED_TOKENS=1024
build_args 127.0.0.1
args=$(printf '%s\n' "${VLLM_ARGS[@]}")
grep -Fxq -- '--kv-transfer-config' <<< "$args"
grep -Fxq -- "$config" <<< "$args"

KV_DISK_CPU_BYTES=invalid
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "invalid CPU staging size unexpectedly accepted" >&2
  exit 1
fi
KV_DISK_CPU_BYTES=4294967296
KV_DISK_CACHE_SCOPE=bogus
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "invalid disk KV scope unexpectedly accepted" >&2
  exit 1
fi
KV_DISK_CACHE_SCOPE=auto:30
KV_DISK_CACHE_RATIO=0
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "invalid disk KV ratio unexpectedly accepted" >&2
  exit 1
fi
KV_DISK_CACHE_RATIO=75
KV_DISK_CACHE_MIN_TOKENS=0
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "invalid disk KV min tokens unexpectedly accepted" >&2
  exit 1
fi
KV_DISK_CACHE_MIN_TOKENS=512

DISABLE_PREFIX_CACHING=1
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "disabled prefix cache unexpectedly accepted" >&2
  exit 1
fi
DISABLE_PREFIX_CACHING=0
KV_DISK_CACHE_DIR=relative/path
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "relative cache path unexpectedly accepted" >&2
  exit 1
fi
KV_DISK_CACHE_DIR=/mnt/nvme/kv-cache
PYTHONHASHSEED=random
if validate_disk_kv_cache_config 2>/dev/null; then
  echo "unstable hash seed unexpectedly accepted" >&2
  exit 1
fi
for PYTHONHASHSEED in abc 4294967296 4294967295; do
  if validate_disk_kv_cache_config 2>/dev/null; then
    echo "invalid hash seed unexpectedly accepted: $PYTHONHASHSEED" >&2
    exit 1
  fi
done
PYTHONHASHSEED=0
validate_disk_kv_cache_config
unset PYTHONHASHSEED

MODEL_FAMILY=muse_glimmer
MESSAGE_TYPE=text+image
LANGUAGE_MODEL_ONLY=0
if error=$(validate_disk_kv_cache_config 2>&1); then
  echo "Muse-Glimmer text and image route unexpectedly accepted disk KV" >&2
  exit 1
fi
[[ "$error" == *"Muse-Glimmer text and image routes"* &&
   "$error" == *"vllm-project/vllm#76843"* ]] || {
  echo "Muse disk KV rejection message is missing context" >&2
  exit 1
}
MESSAGE_TYPE=text-only
LANGUAGE_MODEL_ONLY=
validate_disk_kv_cache_config
LANGUAGE_MODEL_ONLY=1
validate_disk_kv_cache_config
unset LANGUAGE_MODEL_ONLY MESSAGE_TYPE
MODEL_FAMILY=qwen35

save_manager_state() { :; }
menu_select() { printf 'enabled\n'; }
prompt_default() { printf '%s\n' "$2"; }
KV_DISK_CACHE_DIR=/mnt/nvme/kv-cache
KV_DISK_CPU_BYTES=4294967296
KV_DISK_CACHE_SCOPE=auto:30
KV_DISK_CACHE_RATIO=75
KV_DISK_CACHE_MIN_TOKENS=512
edit_disk_kv_cache_menu
[[ "$KV_DISK_CACHE_DIR" == /mnt/nvme/kv-cache ]]
[[ "$KV_DISK_CACHE_SCOPE" == auto:30 ]]

MODEL_FAMILY=muse_glimmer
MESSAGE_TYPE=text+image
LANGUAGE_MODEL_ONLY=0
if edit_disk_kv_cache_menu 2>/dev/null; then
  echo "Muse-Glimmer disk KV menu unexpectedly accepted" >&2
  exit 1
fi
[[ "$KV_DISK_CACHE_DIR" == /mnt/nvme/kv-cache ]]
MM_LIMIT_JSON=
MM_IMAGE_LIMIT=
LANGUAGE_MODEL_ONLY=
SKIP_MM_PROFILING=
MESSAGE_TYPE=text-only
edit_disk_kv_cache_menu
[[ "$KV_DISK_CACHE_DIR" == /mnt/nvme/kv-cache ]]
[[ "$LANGUAGE_MODEL_ONLY" == 1 ]]
unset MM_LIMIT_JSON MM_IMAGE_LIMIT LANGUAGE_MODEL_ONLY SKIP_MM_PROFILING MESSAGE_TYPE
MODEL_FAMILY=qwen35

prompt_default() {
  case "$1" in
    "SSD cache directory") printf 'relative/path\n' ;;
    *) printf '%s\n' "$2" ;;
  esac
}
if edit_disk_kv_cache_menu 2>/dev/null; then
  echo "invalid menu path unexpectedly accepted" >&2
  exit 1
fi
[[ "$KV_DISK_CACHE_DIR" == /mnt/nvme/kv-cache ]]

menu_select() { printf 'disabled\n'; }
edit_prefix_cache_menu
[[ -z "$KV_DISK_CACHE_DIR" && -z "$KV_DISK_CPU_BYTES" ]]
[[ -z "$KV_DISK_CACHE_SCOPE" && -z "$KV_DISK_CACHE_RATIO" && -z "$KV_DISK_CACHE_MIN_TOKENS" ]]

echo "Disk KV cache launcher checks passed"
