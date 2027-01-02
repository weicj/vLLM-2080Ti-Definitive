#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../../launcher.sh
source "$ROOT/launcher.sh"

assert_eq() {
  local expected=$1
  local actual=$2
  local label=$3
  [[ "$actual" == "$expected" ]] || {
    printf '%s: expected %q, got %q\n' "$label" "$expected" "$actual" >&2
    return 1
  }
}

(
  checkpoint=$(mktemp -d)
  trap 'rm -rf -- "$checkpoint"' EXIT
  mkdir "$checkpoint/weights"
  cat > "$checkpoint/weights/config.json" <<'JSON'
{"quantization_config":{"format":"int-quantized","config_groups":{"group_0":{
  "weights":{"num_bits":8,"type":"int"},
  "input_activations":{"num_bits":8,"type":"int","dynamic":true}
}}}}
JSON
  assert_eq W8A8 "$(guess_precision_scheme "$checkpoint/weights" compressed-tensors)" "INT8 weights and activations"
  assert_eq W8A8 "$(guess_precision_scheme "$checkpoint/weights" humming)" "Humming INT8 weights and activations"
  sed -i 's/"input_activations":.*/"input_activations":null/' "$checkpoint/weights/config.json"
  assert_eq auto "$(guess_precision_scheme "$checkpoint/weights" compressed-tensors)" "INT8 weights-only metadata is not W8A8"
  mv "$checkpoint/weights" "$checkpoint/INT8"
  assert_eq W8A16 "$(guess_precision_scheme "$checkpoint/INT8" compressed-tensors)" "INT8 directory fallback"
)

(
  models=$(mktemp -d)
  trap 'rm -rf -- "$models"' EXIT
  mkdir -p "$models/ct-nvfp4-model" "$models/fallback-FP8" "$models/ct-pack-nested"
  mkdir -p "$models/qwen4-wrapper" "$models/qwen38-pack" "$models/unknown-int" \
    "$models/ct-conflict-FP8" "$models/fallback-invalid-FP8" "$models/modelopt-fp8" \
    "$models/inkling-modelopt-nvfp4" "$models/muse-modelopt-mixed" \
    "$models/muse-ct-float" "$models/modelopt-mxfp8-FP8" "$models/ct-mxfp8-FP8"
  cat > "$models/ct-nvfp4-model/config.json" <<'JSON'
{"model_type":"qwen3_5","architectures":["Qwen3_5ForCausalLM"],
 "quantization_config":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized",
   "config_groups":{"group_0":{"format":"nvfp4-pack-quantized","targets":["FusedMoE"],
     "weights":{"num_bits":4,"type":"float","strategy":"tensor_group","group_size":16,"symmetric":true}}},
   "ignore":["re:^(?!.*experts).*$","lm_head"]}}
JSON
  MODEL_FAMILY=qwen35
  assert_eq compressed-tensors "$(guess_quantization "$models/ct-nvfp4-model")" "generic compressed-tensors NVFP4 detection"
  cat > "$models/fallback-FP8/config.json" <<'JSON'
{"model_type":"qwen3_5"}
JSON
  assert_eq fp8 "$(guess_quantization "$models/fallback-FP8")" "directory-name fallback after unrecognized config"
  cat > "$models/ct-pack-nested/config.json" <<'JSON'
{"model_type":"gemma4",
 "quantization_config":{"quant_method":"compressed-tensors",
   "config_groups":{"group_0":{"format":"pack-quantized","targets":["FusedMoE"]}}}}
JSON
  MODEL_FAMILY=gemma4
  assert_eq compressed-tensors "$(guess_quantization "$models/ct-pack-nested")" "nested compressed-tensors format detection"
  cat > "$models/qwen4-wrapper/config.json" <<'JSON'
{"model_type":"qwen4_moe","text_config":{"quantization_config":{
  "quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}}
JSON
  assert_eq modelopt_mixed "$(guess_quantization "$models/qwen4-wrapper")" "text_config modelopt mixed detection"
  cat > "$models/qwen38-pack/config.json" <<'JSON'
{"model_type":"qwen3_8","architectures":["Qwen3_8ForCausalLM"],
 "quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"}}
JSON
  MODEL_FAMILY=qwen35
  assert_eq compressed-tensors "$(guess_quantization "$models/qwen38-pack")" "Qwen3.8 compressed-tensors detection"
  cat > "$models/unknown-int/config.json" <<'JSON'
{"model_type":"muse_glimmer",
 "quantization_config":{"quant_method":"compressed-tensors","format":"int-quantized"}}
JSON
  assert_eq "" "$(guess_quantization "$models/unknown-int")" "unknown compressed-tensors format does not guess"
  cat > "$models/ct-conflict-FP8/config.json" <<'JSON'
{"model_type":"qwen3_5",
 "quantization_config":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"}}
JSON
  assert_eq compressed-tensors "$(guess_quantization "$models/ct-conflict-FP8")" "config wins over conflicting directory name"
  printf 'not json\n' > "$models/fallback-invalid-FP8/config.json"
  assert_eq fp8 "$(guess_quantization "$models/fallback-invalid-FP8")" "invalid config falls back to directory name"
  cat > "$models/modelopt-fp8/config.json" <<'JSON'
{"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"FP8"}}
JSON
  assert_eq modelopt "$(guess_quantization "$models/modelopt-fp8")" "modelopt FP8 detection"
  cat > "$models/inkling-modelopt-nvfp4/config.json" <<'JSON'
{"model_type":"inkling2","quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4"}}
JSON
  assert_eq "" "$(guess_quantization "$models/inkling-modelopt-nvfp4")" "unknown modelopt NVFP4 leaves auto-detection to vLLM"
  cat > "$models/muse-modelopt-mixed/config.json" <<'JSON'
{"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}
JSON
  assert_eq modelopt_mixed "$(guess_quantization "$models/muse-modelopt-mixed")" "Muse modelopt mixed detection"
  cat > "$models/muse-ct-float/config.json" <<'JSON'
{"model_type":"muse_glimmer","quantization_config":{"quant_method":"compressed-tensors","format":"float-quantized"}}
JSON
  assert_eq "" "$(guess_quantization "$models/muse-ct-float")" "unrecognized compressed-tensors float format does not guess"
  cat > "$models/modelopt-mxfp8-FP8/config.json" <<'JSON'
{"model_type":"muse_glimmer","quantization_config":{"quant_method":"modelopt","quant_algo":"MXFP8"}}
JSON
  assert_eq "" "$(guess_quantization "$models/modelopt-mxfp8-FP8")" "unknown modelopt MXFP8 ignores fp8 directory name"
  cat > "$models/ct-mxfp8-FP8/config.json" <<'JSON'
{"model_type":"muse_glimmer","quantization_config":{"quant_method":"compressed-tensors","format":"mxfp8-quantized"}}
JSON
  assert_eq "" "$(guess_quantization "$models/ct-mxfp8-FP8")" "unknown compressed-tensors MXFP8 does not guess from directory name"
  MODEL_DIR="$models/ct-nvfp4-model"
  QUANTIZATION=humming
  QUANTIZATION_USER_SELECTED=0
  unset 'CONFIG_OVERRIDE_SOURCE[QUANTIZATION]'
  refresh_quantization_after_model_select
  assert_eq compressed-tensors "$QUANTIZATION" "profile humming is replaced on model switch"
  QUANTIZATION=humming
  QUANTIZATION_USER_SELECTED=1
  refresh_quantization_after_model_select
  assert_eq humming "$QUANTIZATION" "explicit humming survives model selection"
  QUANTIZATION=humming
  QUANTIZATION_USER_SELECTED=0
  set_config_override QUANTIZATION humming cli
  refresh_quantization_after_model_select
  assert_eq humming "$QUANTIZATION" "CLI humming survives model selection"
  unset 'CONFIG_OVERRIDE_SOURCE[QUANTIZATION]'
  unset 'CONFIG_OVERRIDE_UNSET[QUANTIZATION]'
  QUANTIZATION=fp8
  QUANTIZATION_USER_SELECTED=0
  refresh_quantization_after_model_select
  assert_eq compressed-tensors "$QUANTIZATION" "auto-detected quantization replaces stale preset"
)

(
  unset REASONING_PARSER VLLM_DOCKER_IMAGE SM75_MUSE_TP2
  REQUESTED_VLLM_DOCKER_IMAGE=""
  export REQUESTED_VLLM_DOCKER_IMAGE
  MODEL_FAMILY=nemochonk
  apply_family_reasoning_defaults
  assert_eq mistral "$REASONING_PARSER" "NemoChonk default reasoning parser"
  VLLM_NEMO_DOCKER_IMAGE=local/nemo:test
  select_model_runtime_image
  assert_eq local/nemo:test "$VLLM_DOCKER_IMAGE" "NemoChonk custom build tag"
  assert_eq "$NEMO_DOCKER_VLLM_VERSION" "$DOCKER_VLLM_VERSION" "NemoChonk runtime"

  MODEL_FAMILY=muse_glimmer
  select_model_runtime_image
  assert_eq "$DEFAULT_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" "Existing Muse profile image"
  TP_SIZE=2 PP_SIZE=1 MODEL_VARIANT=nvfp4 QUANTIZATION=modelopt_mixed
  KV_CACHE_DTYPE=fp8 MESSAGE_TYPE=text+image MAX_NUM_SEQS=1 MAX_MODEL_LEN=320000
  select_model_runtime_image
  assert_eq "$DEFAULT_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" "Muse unified image"
  assert_eq "$DEFAULT_DOCKER_VLLM_VERSION" "$DOCKER_VLLM_VERSION" "Muse unified runtime"
  KV_CACHE_DTYPE=nvfp4 MAX_NUM_SEQS=2 MAX_MODEL_LEN=260000
  select_model_runtime_image
  assert_eq "$DEFAULT_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" "Muse NVFP4 KV unified image"
  MODEL_VARIANT=int4 QUANTIZATION=fractional_q4
  select_model_runtime_image
  assert_eq "$DEFAULT_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" "Muse INT4 default image"
  apply_family_reasoning_defaults
  assert_eq muse_glimmer "$REASONING_PARSER" "Muse default reasoning parser"
  TOOL_CALL_PARSER=qwen3_xml
  apply_family_tool_parser_default
  assert_eq muse_glimmer "$TOOL_CALL_PARSER" "Muse default tool call parser"
  (
    menu_select() { printf 'auto tool choice\n'; }
    prompt_default() { printf '%s\n' "$2"; }
    save_manager_state() { :; }
    TOOL_CALL_PARSER=qwen3_xml
    edit_tool_calling_menu
    assert_eq muse_glimmer "$TOOL_CALL_PARSER" "parser the menu offers for Muse after Qwen"
    set_config_override TOOL_CALL_PARSER qwen3_xml test
    edit_tool_calling_menu
    assert_eq qwen3_xml "$TOOL_CALL_PARSER" "explicit tool call parser in the menu"
    apply_family_tool_parser_default
    assert_eq qwen3_xml "$TOOL_CALL_PARSER" "explicit tool call parser at the start"
  )
  (
    CONFIG_OVERRIDE_SOURCE=()
    CONFIG_OVERRIDE_UNSET=()
    MODEL_FAMILY=qwen4_moe
    TOOL_CALL_PARSER=qwen3_xml
    apply_family_tool_parser_default
    assert_eq qwen4 "$TOOL_CALL_PARSER" "Qwen4 default tool call parser"
    TOOL_CALL_PARSER=custom_parser
    apply_family_tool_parser_default
    assert_eq custom_parser "$TOOL_CALL_PARSER" "saved custom tool call parser survives Qwen4 default"
    set_config_override TOOL_CALL_PARSER qwen3_xml cli
    apply_family_tool_parser_default
    assert_eq qwen3_xml "$TOOL_CALL_PARSER" "explicit tool call parser overrides Qwen4 default"
  )

  MODEL_FAMILY=qwen35
  MODEL_DIR=/models/qwen
  SERVED_NAME=qwen
  apply_family_reasoning_defaults
  assert_eq qwen3 "$REASONING_PARSER" "reasoning parser after switching to Qwen"
  apply_family_tool_parser_default
  assert_eq qwen3_xml "$TOOL_CALL_PARSER" "tool call parser after switching to Qwen"
  MODEL_FAMILY=qwen4_moe
  apply_family_tool_parser_default
  assert_eq qwen4 "$TOOL_CALL_PARSER" "tool call parser after switching to Qwen4"

  MODEL_FAMILY=nemochonk
  REASONING_PARSER=off
  apply_family_reasoning_defaults
  assert_eq off "$REASONING_PARSER" "explicit reasoning parser disable"
)

unset MODE
normalize_mode
assert_eq fast "$MODE" "default launch mode"
init_config_registry
[[ -n "${CONFIG_KNOWN_KEYS[MM_LIMIT_JSON]+x}" ]] || {
  echo "MM_LIMIT_JSON missing from config registry" >&2
  exit 1
}

reset_message_type_test_state() {
  unset MESSAGE_TYPE MM_LIMIT_JSON MM_IMAGE_LIMIT LANGUAGE_MODEL_ONLY SKIP_MM_PROFILING
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
}

(
  unset DISABLE_PREFIX_CACHING ENABLE_PREFIX_CACHING
  MODEL_FAMILY=qwen4_moe
  unset MAMBA_CACHE_MODE
  apply_prefix_cache_defaults
  assert_eq align "$MAMBA_CACHE_MODE" "Qwen4 enables alignment with Prefix Cache"
  DISABLE_PREFIX_CACHING=1
  assert_eq disabled "$(current_prefix_cache_label)" "explicit disable wins over enable"
  apply_prefix_cache_defaults
  assert_eq "" "$MAMBA_CACHE_MODE" "Qwen4 clears implicit alignment with Prefix Cache off"
)

(
  unset PROFILE_FILE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING
  host_profile=nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env
  for old_context in 500K 524K; do
    PROFILE="4xT10/nemochonk-nano/mtp3-fp8kv-pp4-2x${old_context}-host-kv-text-image.env"
    assert_eq "$PROFILE_DIR/$host_profile" "$(resolve_profile_file)" "legacy NemoChonk host profile"
  done
  apply_profile_overrides "$(resolve_profile_file)"
  MODEL_DIR=$(mktemp -d)
  trap 'rm -rf "$MODEL_DIR"' EXIT
  touch "$MODEL_DIR/params.json"
  TP_SIZE=1 PP_SIZE=4
  prepare_nemochonk_profile
  assert_eq enabled "$(current_prefix_cache_label)" "NemoChonk host KV honors global Prefix Cache on"
  ENABLE_PREFIX_CACHING=0
  prepare_nemochonk_profile
  assert_eq disabled "$(current_prefix_cache_label)" "NemoChonk host KV honors global Prefix Cache off"
)

(
  unset PROFILE_FILE
  PROFILE=4xT10/nemochonk-nano/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env
  assert_eq "$PROFILE_DIR/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/${PROFILE##*/}" \
    "$(resolve_profile_file)" "legacy NemoChonk NVFP4 368K profile"

  PROFILE=8xT10/qwen38-flash-next/nvfp4/dflash2-fp8kv-3x240K-text-image.env
  assert_eq "$PROFILE_DIR/qwen38-flash-next/experimental/nvfp4_w4a16/8x16G/tp8/${PROFILE##*/}" \
    "$(resolve_profile_file)" "legacy Flash Next NVFP4 profile"
)

(
  reset_message_type_test_state
  LOG_DIR=$(mktemp -d)
  trap 'rm -rf "$LOG_DIR"' EXIT
  STATE_FILE="$LOG_DIR/start-manager.state"
  cat > "$STATE_FILE" <<'STATE'
MODEL_FAMILY=qwen4_moe
KV_CACHE_DTYPE=nvfp4
MESSAGE_TYPE=text+image
MM_IMAGE_LIMIT=1
MM_LIMIT_JSON='{"image":1,"video":0,"audio":0}'
STATE
  load_manager_state
  normalize_message_type_defaults
  assert_eq 4 "$MM_IMAGE_LIMIT" "Qwen4 NVFP4 old saved image limit"
  assert_eq '{"image":4,"video":0,"audio":0}' "$MM_LIMIT_JSON" "Qwen4 NVFP4 old saved multimodal limit"

  MM_IMAGE_LIMIT=6
  CONFIG_OVERRIDE_SOURCE[MM_IMAGE_LIMIT]=cli
  normalize_message_type_defaults
  assert_eq '{"image":6,"video":0,"audio":0}' "$MM_LIMIT_JSON" "Qwen4 NVFP4 image limit override"

  reset_message_type_test_state
  MESSAGE_TYPE=text+image
  MM_IMAGE_LIMIT=1
  normalize_message_type_defaults
  save_manager_state
  reset_message_type_test_state
  load_manager_state
  normalize_message_type_defaults
  assert_eq 1 "$MM_IMAGE_LIMIT" "Qwen4 NVFP4 current saved image limit"
  assert_eq '{"image":1,"video":0,"audio":0}' "$MM_LIMIT_JSON" "Qwen4 NVFP4 current saved multimodal limit"
)
unset MODEL_FAMILY KV_CACHE_DTYPE

(
  state_dir=$(mktemp -d)
  trap 'rm -rf "$state_dir"' EXIT
  LOG_DIR=$state_dir
  STATE_FILE=$state_dir/start-manager.state
  PROFILE="muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env"
  PROFILE_FILE=""
  cat > "$STATE_FILE" <<STATE
launcher_state_version=2
PROFILE=$PROFILE
MODEL_DIR=/models/Muse-Glimmer-1.5-30B-INT4
GPU_DEVICES=12,13
PORT=8002
KV_CACHE_MIB=4096
MAX_MODEL_LEN=220000
GPU_UTIL=0.875
MAX_NUM_SEQS=4
STATE
  load_manager_state
  PROFILE_FILE=$(resolve_profile_file)
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
    "$PROFILE_FILE" "legacy saved Muse profile resolves to normal tier"
  apply_profile_overrides "$PROFILE_FILE"
  assert_eq "" "${KV_CACHE_MIB:-}" "loading Muse profile drops stale saved KV_CACHE_MIB"
  assert_eq 12,13 "$GPU_DEVICES" "loading profile keeps instance GPU devices"
  assert_eq 8002 "$PORT" "loading profile keeps instance port"
  assert_eq 220000 "$MAX_MODEL_LEN" "loading profile applies Muse context"
)

reset_message_type_test_state
MESSAGE_TYPE=text-only
normalize_message_type_defaults
assert_eq text-only "$MESSAGE_TYPE" "text-only message type"
assert_eq "" "${MM_LIMIT_JSON:-}" "text-only multimodal limit"
assert_eq "" "${MM_IMAGE_LIMIT:-}" "text-only image limit"

reset_message_type_test_state
MESSAGE_TYPE=text+image
normalize_message_type_defaults
assert_eq 64 "$MM_IMAGE_LIMIT" "default image limit"
assert_eq '{"image":64,"video":0,"audio":0}' "$MM_LIMIT_JSON" "default multimodal limit"

reset_message_type_test_state
MESSAGE_TYPE=text+image
MM_IMAGE_LIMIT=12
normalize_message_type_defaults
assert_eq '{"image":12,"video":0,"audio":0}' "$MM_LIMIT_JSON" "custom multimodal limit"

reset_message_type_test_state
MESSAGE_TYPE=text+image
MM_LIMIT_JSON='{"image":3,"video":0,"audio":0}'
MM_IMAGE_LIMIT=invalid
CONFIG_OVERRIDE_SOURCE[MM_LIMIT_JSON]=cli
normalize_message_type_defaults
assert_eq '{"image":3,"video":0,"audio":0}' "$MM_LIMIT_JSON" "explicit multimodal JSON"

reset_message_type_test_state
MESSAGE_TYPE=text+image
MM_LIMIT_JSON='{"image":1,"video":0,"audio":0}'
normalize_message_type_defaults
assert_eq 64 "$MM_IMAGE_LIMIT" "legacy image limit migration"
assert_eq '{"image":64,"video":0,"audio":0}' "$MM_LIMIT_JSON" "legacy multimodal limit migration"

reset_message_type_test_state
MESSAGE_TYPE=text+image
MM_IMAGE_LIMIT=0
if normalize_message_type_defaults 2>/dev/null; then
  echo "invalid image limit unexpectedly accepted" >&2
  exit 1
fi

MODE=normal
normalize_mode
assert_eq normal "$MODE" "explicit normal launch mode"

profile_without_mode=$(mktemp)
profile_with_mode=$(mktemp)
mtp_profile=$(mktemp)
model_dir=$(mktemp -d)
muse_model_dir=$(mktemp -d)
nemo_model_dir=$(mktemp -d)
qwen4_model_dir=$(mktemp -d)
printf '%s\n' '{"model_type":"muse_glimmer"}' > "$muse_model_dir/config.json"
printf '%s\n' '{"model_type":"mistral_large5"}' > "$nemo_model_dir/config.json"
printf '%s\n' '{"model_type":"qwen4_moe"}' > "$qwen4_model_dir/config.json"
trap 'rm -f "$profile_without_mode" "$profile_with_mode" "$mtp_profile"; rm -rf "$model_dir" "$muse_model_dir" "$nemo_model_dir" "$qwen4_model_dir"' EXIT
printf '%s\n' \
  'MODEL_FAMILY=qwen35moe' \
  'MODEL_VARIANT=fp8' \
  'KV_CACHE_DTYPE=float16' \
  'SPECULATIVE_METHOD=none' \
  'SPECULATIVE_TOKENS=0' > "$profile_without_mode"
printf '%s\n' \
  'MODE=fast' \
  'MODEL_FAMILY=qwen35moe' \
  'MODEL_VARIANT=fp8' \
  'KV_CACHE_DTYPE=float16' \
  'SPECULATIVE_METHOD=none' \
  'SPECULATIVE_TOKENS=0' > "$profile_with_mode"
printf '%s\n' \
  'MODEL_FAMILY=qwen35moe' \
  'MODEL_VARIANT=fp8' \
  'KV_CACHE_DTYPE=fp8' \
  'SPECULATIVE_METHOD=mtp' \
  'SPECULATIVE_TOKENS=4' > "$mtp_profile"

MODE=normal
apply_profile_overrides "$profile_without_mode"
assert_eq normal "$MODE" "mode survives mode-less profile"
apply_profile_overrides "$profile_with_mode"
assert_eq fast "$MODE" "profile may explicitly select fast"
apply_profile_overrides "$profile_without_mode"
assert_eq normal "$MODE" "mode-less profile restores launcher mode"

invalid_profile=$(mktemp)
printf '%s\n' 'MODEL_FAMILY=qwen35moe' 'ENABLE_PREFIX_CACHING=0' > "$invalid_profile"
if apply_profile_overrides "$invalid_profile" 2>/dev/null; then
  echo "runtime field unexpectedly accepted in route profile" >&2
  exit 1
fi
rm -f "$invalid_profile"

duplicate_profile=$(mktemp)
printf '%s\n' 'MODEL_FAMILY=qwen35moe' 'MODEL_FAMILY=qwen35' > "$duplicate_profile"
if apply_profile_overrides "$duplicate_profile" 2>/dev/null; then
  echo "duplicate profile key unexpectedly accepted" >&2
  exit 1
fi
rm -f "$duplicate_profile"

printf '%s\n' '{"model_type":"qwen3_5","max_position_embeddings":262144}' > "$model_dir/config.json"
MODEL_DIR=$model_dir
MAX_MODEL_LEN=524288
HF_OVERRIDES_JSON=
ENABLE_YARN=1
derive_yarn_overrides
grep -Fq '"rope_type":"yarn"' <<< "$HF_OVERRIDES_JSON"
grep -Fq '"factor":2.0' <<< "$HF_OVERRIDES_JSON"
grep -Fq '"original_max_position_embeddings":262144' <<< "$HF_OVERRIDES_JSON"
HF_OVERRIDES_JSON='{"text_config":{"max_position_embeddings":123456}}'
if derive_yarn_overrides 2>/dev/null; then
  echo "conflicting YaRN overrides unexpectedly accepted" >&2
  exit 1
fi

reset_spec_test_state() {
  unset SPECULATIVE_METHOD SPECULATIVE_TOKENS SPECULATIVE_MODEL MTP_K
  unset VLLM_KV_CACHE_LAYOUT SPECULATIVE_ATTENTION_BACKEND
  unset SPECULATIVE_KV_CACHE_DTYPE PER_REQUEST_SPEC_DECODE_METRICS
  unset LONG_PREFILL_TOKEN_THRESHOLD
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
}

reset_spec_test_state
SPECULATIVE_METHOD=none
apply_speculative_runtime_defaults
assert_eq none "$(effective_speculative_method)" "none method"
assert_eq 0 "$(effective_speculative_tokens)" "none tokens"

reset_spec_test_state
SPECULATIVE_METHOD=mtp
SPECULATIVE_MODEL=/models/retained-dflash-draft
apply_speculative_runtime_defaults
assert_eq mtp "$(effective_speculative_method)" "mtp method"
assert_eq 3 "$(effective_speculative_tokens)" "mtp default tokens"
assert_eq 3 "$MTP_K" "mtp compatibility value"
[[ -z "${VLLM_KV_CACHE_LAYOUT:-}" ]]
validate_speculative_route

VLLM_KV_CACHE_LAYOUT=custom-layout
LONG_PREFILL_TOKEN_THRESHOLD=123
apply_speculative_runtime_defaults
assert_eq custom-layout "$VLLM_KV_CACHE_LAYOUT" "custom profile KV layout"
assert_eq 123 "$LONG_PREFILL_TOKEN_THRESHOLD" "custom profile prefill threshold"

reset_spec_test_state
SPECULATIVE_METHOD=none
SPECULATIVE_MODEL=/models/retained-dflash-draft
apply_speculative_runtime_defaults
validate_speculative_route
assert_eq 0 "$(effective_speculative_tokens)" "retained draft ignored for autoregressive"

apply_profile_overrides \
  "$mtp_profile"
assert_eq /models/retained-dflash-draft "$SPECULATIVE_MODEL" "draft survives profile switch"
assert_eq mtp "$(effective_speculative_method)" "profile switch selects MTP"

reset_spec_test_state
SPECULATIVE_METHOD=dflash
MAX_NUM_SEQS=1
TP_SIZE=2
apply_speculative_runtime_defaults
assert_eq dflash "$(effective_speculative_method)" "dflash method"
assert_eq 7 "$(effective_speculative_tokens)" "dflash default tokens"
[[ -z "${VLLM_KV_CACHE_LAYOUT:-}" ]]
assert_eq TRITON_ATTN "$SPECULATIVE_ATTENTION_BACKEND" "dflash attention backend"
assert_eq float16 "$SPECULATIVE_KV_CACHE_DTYPE" "dflash draft KV dtype"
assert_eq detailed "$PER_REQUEST_SPEC_DECODE_METRICS" "dflash metrics"

MODEL_FAMILY=qwen35
TP_SIZE=2
PP_SIZE=1
KV_CACHE_DTYPE=fp8
SPECULATIVE_MODEL=/models/Qwen3.8-27B-DFlash2
assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "Qwen TP2 DFlash2 KV layout"
mkdir "$model_dir/draft"
printf '%s\n' '{"architectures":["DFlash2DraftModel"]}' > "$model_dir/draft/config.json"
SPECULATIVE_MODEL=$model_dir/draft
assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "local DFlash2 checkpoint architecture"
SPECULATIVE_MODEL=/models/Qwen3.8-27B-DFlash
assert_eq BLHNC "$(docker_resolved_kv_cache_layout)" "Qwen TP2 DFlash KV layout"
unset SPECULATIVE_MODEL SPECULATIVE_METHOD
SPECULATIVE_CONFIG='{"method":"dflash","model":"incoai/Qwen3.8-27B-DFlash2"}'
assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "Qwen TP2 configured DFlash2 KV layout"
VLLM_KV_CACHE_LAYOUT=BLHNC
assert_eq BLHNC "$(docker_resolved_kv_cache_layout)" "explicit DFlash layout override"
unset VLLM_KV_CACHE_LAYOUT SPECULATIVE_CONFIG
SPECULATIVE_METHOD=dflash

(
  MODEL_FAMILY=qwen4_moe
  TP_SIZE=4
  assert_eq BLNHC "$(docker_resolved_kv_cache_layout)" "Qwen4 FP8 KV layout"

  MODEL_FAMILY=qwen4
  FLASH_NEXT_ROUTE=gguf
  assert_eq BLNHC "$(docker_resolved_kv_cache_layout)" "Flash Next GGUF FP8 KV layout"
  SPECULATIVE_METHOD=none
  PP_SIZE=2
  assert_eq "" "$(docker_resolved_kv_cache_layout)" "Flash Next GGUF pipeline backend layout"

  MODEL_FAMILY=inkling2
  unset FLASH_NEXT_ROUTE
  PP_SIZE=1
  assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "Inkling AR FP8 KV layout"
  SPECULATIVE_METHOD=dflash
  assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "Inkling DFlash2 FP8 KV layout"
  SPECULATIVE_METHOD=dspark
  assert_eq "" "$(docker_resolved_kv_cache_layout)" "Inkling DSpark backend layout"
  VLLM_KV_CACHE_LAYOUT=LBNHC
  assert_eq LBNHC "$(docker_resolved_kv_cache_layout)" "Inkling DSpark explicit layout"
)

(
  unset COMPILATION_CONFIG_JSON
  reset_spec_test_state
  clear_speculative_decode_settings
  unset MODEL_FAMILY MODEL_VARIANT QUANTIZATION KV_CACHE_DTYPE TP_SIZE PP_SIZE
  unset DECODE_CONTEXT_PARALLEL_SIZE QWEN4_LOOP MAX_MODEL_LEN MODE ENFORCE_EAGER
  unset MAX_NUM_SEQS MESSAGE_TYPE LANGUAGE_MODEL_ONLY DISABLE_PREFIX_CACHING
  unset ENABLE_PREFIX_CACHING KV_DISK_CACHE_DIR CUSTOM_ALL_REDUCE_MODE
  unset DISABLE_CUSTOM_ALL_REDUCE NCCL_P2P_DISABLE VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
  unset GPU_DEVICES SPECULATIVE_DRAFT_SAMPLE_METHOD SPECULATIVE_DRAFT_TP_SIZE
  unset SPECULATIVE_KV_CACHE_DTYPE SPECULATIVE_ATTENTION_BACKEND

  mkdir -p "$model_dir/dspine"
  printf '%s\n' '{"architectures":["Qwen4DSpine2DraftModel"]}' > "$model_dir/dspine/config.json"
  is_on_sm75_gpu_set() { return 0; }
  recommend_gpu_rank_order() { return 0; }
  docker_resolved_kv_cache_layout() { printf 'BLNHC\n'; }

  MODEL_FAMILY=qwen4_moe
  MODEL_VARIANT=fp8
  QUANTIZATION=fp8
  KV_CACHE_DTYPE=fp8
  TP_SIZE=4
  PP_SIZE=1
  DECODE_CONTEXT_PARALLEL_SIZE=1
  QWEN4_LOOP=0
  MAX_MODEL_LEN=131072
  MODE=fast
  ENFORCE_EAGER=0
  MAX_NUM_SEQS=1
  MESSAGE_TYPE=text-only
  LANGUAGE_MODEL_ONLY=1
  DISABLE_PREFIX_CACHING=1
  ENABLE_PREFIX_CACHING=0
  SPECULATIVE_METHOD=dflash
  SPECULATIVE_TOKENS=7
  SPECULATIVE_MODEL=$model_dir/dspine
  SPECULATIVE_DRAFT_TP_SIZE=4
  SPECULATIVE_KV_CACHE_DTYPE=float16
  SPECULATIVE_DRAFT_SAMPLE_METHOD=greedy
  SPECULATIVE_ATTENTION_BACKEND=TRITON_ATTN
  GPU_DEVICES=0,1,2,3

  assert_eq 0 "$(is_dspine2_route; echo $?)" "DSpine2 architecture route"
  assert_eq 'dspine2/7 (dspine)' "$(current_speculative_label)" "DSpine2 current spec label"
  assert_eq 'dspine2:7' "$(profile_speculative_label "$PROFILE_DIR/qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env")" "DSpine2 profile label"
  validate_dspine2_route
  # A different weight-quantization label must not reject a launchable route.
  MODEL_VARIANT=w4a16
  QUANTIZATION=compressed-tensors
  validate_dspine2_route
  MODEL_VARIANT=fp8
  QUANTIZATION=fp8

  SPECULATIVE_MODEL=/models/Qwen4-35B-A3B-DSpine2-b8
  assert_eq 0 "$(is_dspine2_route; echo $?)" "DSpine2 name fallback route"
  assert_eq dflash "$(infer_speculative_method_from_model_ref "$SPECULATIVE_MODEL")" "DSpine2 inferred method"

  SPECULATIVE_MODEL=$model_dir/dspine
  MAX_MODEL_LEN=131073
  assert_eq 1 "$(validate_dspine2_route 2>/dev/null; echo $?)" "Reject invalid DSpine2 route"
  MAX_MODEL_LEN=131072
  ENABLE_PREFIX_CACHING=1
  assert_eq 1 "$(validate_dspine2_route 2>/dev/null; echo $?)" "Reject invalid DSpine2 route"
  ENABLE_PREFIX_CACHING=0
  SPECULATIVE_TOKENS=6
  assert_eq 1 "$(validate_dspine2_route 2>/dev/null; echo $?)" "Reject invalid DSpine2 route"
  SPECULATIVE_TOKENS=7
  COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"PIECEWISE"}'
  assert_eq 1 "$(validate_dspine2_route 2>/dev/null; echo $?)" "Reject non-FULL DSpine2 graphs"
  COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
  validate_dspine2_route
  SPECULATIVE_METHOD=none
  validate_dspine2_route
  assert_eq 1 "$(is_dspine2_route; echo $?)" "DSpine2 route requires DFlash method"
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$nemo_model_dir
  touch "$MODEL_DIR/params.json"
  GPU_DEVICES=0,1,2,3
  TP_SIZE=1
  PP_SIZE=4
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  nvidia-smi() { printf 'GPU-test\n'; }

  nemo_profile="$PROFILE_DIR/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env"
  apply_profile_overrides "$nemo_profile"
  prepare_nemochonk_profile
  assert_eq 64 "$RESOLVED_NEMO_FLASHINFER_STAGING_MIB" "NemoChonk profile staging budget"
  assert_eq 32768 "$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS" "NemoChonk profile indexer limit"

  parse_launcher_args --nemo-flashinfer-staging-mib 128 --set NEMO_INDEXER_PREFILL_MAX_TOKENS=131072
  apply_profile_overrides "$nemo_profile"
  prepare_nemochonk_profile
  docker_server_options
  args=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_NEMO_FLASHINFER_STAGING_MIB=128' <<< "$args"
  grep -Fxq 'VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS=131072' <<< "$args"
  assert_eq 368000 "$MAX_MODEL_LEN" "NemoChonk context length with prefill overrides"

  LOG_DIR=$model_dir
  STATE_FILE="$LOG_DIR/nemo.state"
  save_manager_state
  unset NEMO_FLASHINFER_STAGING_MIB NEMO_INDEXER_PREFILL_MAX_TOKENS
  CONFIG_OVERRIDE_SOURCE=()
  load_manager_state
  assert_eq 128 "$NEMO_FLASHINFER_STAGING_MIB" "Saved NemoChonk staging budget"
  assert_eq 131072 "$NEMO_INDEXER_PREFILL_MAX_TOKENS" "Saved NemoChonk indexer limit"

  parse_launcher_args --set NEMO_FLASHINFER_STAGING_MIB= --set NEMO_INDEXER_PREFILL_MAX_TOKENS=
  load_manager_state
  apply_profile_overrides "$nemo_profile"
  prepare_nemochonk_profile
  assert_eq 64 "$RESOLVED_NEMO_FLASHINFER_STAGING_MIB" "NemoChonk NVFP4 staging default"
  assert_eq 32768 "$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS" "NemoChonk indexer default"
  KV_CACHE_DTYPE=fp8_ds_mla
  prepare_nemochonk_profile
  assert_eq 32 "$RESOLVED_NEMO_FLASHINFER_STAGING_MIB" "NemoChonk FP8 staging default"

  NEMO_INDEXER_PREFILL_MAX_TOKENS=0
  if prepare_nemochonk_profile 2>/dev/null; then
    echo "invalid NemoChonk indexer limit unexpectedly accepted" >&2
    exit 1
  fi
  unset NEMO_INDEXER_PREFILL_MAX_TOKENS
  NEMO_FLASHINFER_STAGING_MIB=1.5
  if prepare_nemochonk_profile 2>/dev/null; then
    echo "invalid NemoChonk staging budget unexpectedly accepted" >&2
    exit 1
  fi
  CONFIG_OVERRIDE_SOURCE=()
  apply_profile_overrides "$profile_without_mode"
  assert_eq "" "${NEMO_FLASHINFER_STAGING_MIB:-}" "NemoChonk staging budget cleared on profile switch"
)

(
  unset INKLING_PREFIX_TILE
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$model_dir/inkling
  mkdir -p "$MODEL_DIR"
  printf '%s\n' '{"model_type":"inkling2","architectures":["Inkling2ForConditionalGeneration"]}' \
    > "$MODEL_DIR/config.json"
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  nvidia-smi() { printf 'GPU-test\n'; }

  inkling_profile="$PROFILE_DIR/inkling-2-mini/inkling2/2x16G/tp2/nomtp-fp8kv-1x522K-text-image.env"
  apply_profile_overrides "$inkling_profile"
  prepare_runtime_defaults
  assert_eq 16384 "$RESOLVED_INKLING_PREFIX_TILE" "Inkling profile prefix tile default"

  parse_launcher_args --inkling-prefix-tile 8192
  apply_profile_overrides "$inkling_profile"
  prepare_runtime_defaults
  docker_server_options
  args=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_INKLING_PREFIX_TILE=8192' <<< "$args"
  assert_eq 8192 "$RESOLVED_INKLING_PREFIX_TILE" "Inkling prefix tile CLI override"

  LOG_DIR=$model_dir
  STATE_FILE="$LOG_DIR/inkling.state"
  save_manager_state
  unset INKLING_PREFIX_TILE
  CONFIG_OVERRIDE_SOURCE=()
  load_manager_state
  assert_eq 8192 "$INKLING_PREFIX_TILE" "Saved Inkling prefix tile"

  parse_launcher_args --set INKLING_PREFIX_TILE=
  load_manager_state
  apply_profile_overrides "$inkling_profile"
  prepare_runtime_defaults
  assert_eq 16384 "$RESOLVED_INKLING_PREFIX_TILE" "Inkling prefix tile runtime default"

  INKLING_PREFIX_TILE=0
  if prepare_runtime_defaults 2>/dev/null; then
    echo "invalid Inkling prefix tile unexpectedly accepted" >&2
    exit 1
  fi
  INKLING_PREFIX_TILE=1.5
  if prepare_runtime_defaults 2>/dev/null; then
    echo "invalid Inkling prefix tile unexpectedly accepted" >&2
    exit 1
  fi
  unset INKLING_PREFIX_TILE
)

(
  unset VLLM_QWEN4_SM75_GDN_WARPS
  MODEL_FAMILY=qwen4_moe
  QWEN4_SM75_TUNING=1
  TP_SIZE=2
  GPU_DEVICES=0,1
  RUNTIME_ROOT=$model_dir
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  nvidia-smi() { printf 'GPU-test\n'; }

  docker_server_options
  args=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_QWEN4_SM75_GDN_WARPS=2' <<< "$args"

  VLLM_QWEN4_SM75_GDN_WARPS=8
  docker_server_options
  args=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  assert_eq 'VLLM_QWEN4_SM75_GDN_WARPS=2' \
    "$(grep '^VLLM_QWEN4_SM75_GDN_WARPS' <<< "$args")" \
    'unexported SM75 GDN warp count uses the tuned default'

  export VLLM_QWEN4_SM75_GDN_WARPS=8
  docker_server_options
  args=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  assert_eq 'VLLM_QWEN4_SM75_GDN_WARPS=8' \
    "$(grep '^VLLM_QWEN4_SM75_GDN_WARPS' <<< "$args")" \
    'explicit SM75 GDN warp count'
)

MODEL_DIR=/tmp/test-model
SERVED_NAME=test-model
PORT=18000
GPU_UTIL=0.9
MAX_MODEL_LEN=4096
MAX_BATCHED_TOKENS=512
MODE=fast
MODEL_FAMILY=qwen
SPECULATIVE_MODEL=/models/dflash-draft
GENERATION_CONFIG=auto
VLLM_ARGS=()
build_args 127.0.0.1
args=$(printf '%s\n' "${VLLM_ARGS[@]}")
grep -Fxq -- '--per-request-spec-decode-metrics' <<<"$args"
grep -Fxq -- 'detailed' <<<"$args"
grep -Fxq -- '--generation-config' <<<"$args"
grep -Fxq -- 'auto' <<<"$args"

(
  unset ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING MAMBA_CACHE_MODE
  GPU_DEVICES=0,1 TP_SIZE=2
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env"
  apply_prefix_cache_defaults
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--enable-prefix-caching' <<< "$args"
  grep -A1 -Fx -- '--mamba-cache-mode' <<< "$args" | grep -Fxq 'align'

  ENABLE_PREFIX_CACHING=0
  apply_prefix_cache_defaults
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--no-enable-prefix-caching' <<< "$args"
  ! grep -Fxq -- '--mamba-cache-mode' <<< "$args"
)

# Exercise the family-specific launch path with real profiles and local metadata fixtures.
for route in \
  qwen38-flash-next/experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env \
  deepseek-v41-flash-1017/experimental/gguf_iq2_xxs/8x16G/tp8/gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env \
  nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env; do
  (
    unset PROFILE_FILE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING MAMBA_CACHE_MODE
    unset SPECULATIVE_MODEL SPECULATIVE_CONFIG GGUF_FILE DP_SIZE TP_SIZE PP_SIZE
    CONFIG_OVERRIDE_SOURCE=()
    CONFIG_OVERRIDE_UNSET=()
    PROFILE=$route
    apply_profile_overrides "$(resolve_profile_file)"

    MODEL_DIR="$model_dir/${route##*/}"
    mkdir -p "$MODEL_DIR"
    GPU_DEVICES=0,1,2,3,4,5,6,7
    case "$MODEL_FAMILY" in
      qwen4)
        printf '%s\n' '{"text_config":{"ple_layer_ids":[0]}}' > "$MODEL_DIR/config.json"
        PLE_PLACEMENT=ssd
        SPECULATIVE_MODEL="$model_dir/draft"
        ;;
      deepseek_v41)
        for shard in 00001 00002 00003 00004 00005 00006; do
          touch "$MODEL_DIR/DeepSeek-IQ2_XXS-$shard-of-00006.gguf"
        done
        ;;
      nemochonk)
        touch "$MODEL_DIR/params.json"
        GPU_DEVICES=0,1,2,3
        ;;
    esac

    prepare_runtime_defaults
    build_args 127.0.0.1
    flags=$(printf '%s\n' "${VLLM_ARGS[@]}" | grep -Ex -- '--(no-)?enable-prefix-caching')
    assert_eq --enable-prefix-caching "$flags" "$route inherits the launcher default"

    ENABLE_PREFIX_CACHING=0
    prepare_runtime_defaults
    build_args 127.0.0.1
    flags=$(printf '%s\n' "${VLLM_ARGS[@]}" | grep -Ex -- '--(no-)?enable-prefix-caching')
    assert_eq --no-enable-prefix-caching "$flags" "$route inherits global cache off"
  )
done

(
  unset PROFILE_FILE
  PROFILE=2xT10/muse15-30b/int4/dflash7-int4kv-2x477K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env" \
    "$(resolve_profile_file)" 'Saved Muse INT4 profile name'
  PROFILE=2xT10/muse15-30b/int4/dflash2-int4kv-1x900K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env" \
    "$(resolve_profile_file)" 'Archived Muse INT4 profile name'
  PROFILE=2xT10/muse15-30b/int4/dflash2-int4kv-2x360K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env" \
    "$(resolve_profile_file)" 'Archived Muse INT4 dual profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env" \
    "$(resolve_profile_file)" 'Superseded Muse INT4 dual profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
    "$(resolve_profile_file)" 'Superseded Muse INT4 four-stream profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x250K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
    "$(resolve_profile_file)" 'Transitional Muse INT4 4x250K profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x240K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
    "$(resolve_profile_file)" 'Transitional Muse INT4 4x240K profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x230K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
    "$(resolve_profile_file)" 'Transitional Muse INT4 4x230K profile name'
  PROFILE=muse15-30b/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x750K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env" \
    "$(resolve_profile_file)" 'Superseded Muse INT8 pipeline profile name'
  PROFILE=qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x200K-text-image.env
  assert_eq "$PROFILE_DIR/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env" \
    "$(resolve_profile_file)" 'Transitional Qwen4 quality profile name'
  PROFILE=muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env" \
    "$(resolve_profile_file)" 'Renamed Muse INT4 FP8-KV profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash7-fp8kv-1x320K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env" \
    "$(resolve_profile_file)" 'Saved Muse NVFP4 profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash7-nvfp4kv-2x260K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env" \
    "$(resolve_profile_file)" 'Saved Muse NVFP4 KV profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env" \
    "$(resolve_profile_file)" 'Archived Muse NVFP4 FP8 KV profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x600K-text-image.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env" \
    "$(resolve_profile_file)" 'Archived Muse NVFP4 KV profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x1M-text-only.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env" \
    "$(resolve_profile_file)" 'Superseded Muse text-only profile name'
  PROFILE=2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-8x256K-text-only.env
  assert_eq "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env" \
    "$(resolve_profile_file)" 'Superseded Muse 8-stream text-only profile name'
)

(
  PROFILE_FILE="$PROFILE_DIR/muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env"
  assert_eq "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env" \
    "$(resolve_profile_file)" 'Saved Muse INT4 FP8-KV absolute profile path'
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$muse_model_dir
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  muse_profile="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env"
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  assert_eq 32 "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" "Muse INT4 profile staging budget"
  if profile_key_is_allowed MUSE_INT4_FLASHINFER_STAGING_MIB; then
    echo "MUSE_INT4_FLASHINFER_STAGING_MIB must not be allowed in route profiles" >&2
    exit 1
  fi
  staging_profile=$(mktemp)
  trap 'rm -f -- "$staging_profile"' EXIT
  cat > "$staging_profile" <<'ENV'
MODEL_FAMILY=muse_glimmer
MODEL_VARIANT=int4
QUANTIZATION=fractional_q4
KV_CACHE_DTYPE=int4_group32_swa_fp16
MUSE_INT4_FLASHINFER_STAGING_MIB=16
MAX_MODEL_LEN=262144
GPU_UTIL=0.89
MAX_NUM_SEQS=4
MESSAGE_TYPE=text+image
SPECULATIVE_METHOD=dflash
SPECULATIVE_TOKENS=7
ENV
  if validate_profile_keys_for_launcher "$staging_profile" 2>/dev/null; then
    echo "profile staging budget unexpectedly accepted" >&2
    exit 1
  fi
  rm -f -- "$staging_profile"
  trap - EXIT

  parse_launcher_args --set MUSE_INT4_FLASHINFER_STAGING_MIB=64
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  muse_runtime_options
  opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=64' <<< "$opts"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse INT4 uses automatic KV memory"

  MUSE_INT4_FLASHINFER_STAGING_MIB=0
  if prepare_runtime_defaults 2>/dev/null; then
    echo "invalid Muse INT4 staging budget unexpectedly accepted" >&2
    exit 1
  fi
  MUSE_INT4_FLASHINFER_STAGING_MIB=
  prepare_runtime_defaults
  assert_eq 32 "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" "Muse INT4 default staging budget"

  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq 'int4_group32'
  ! grep -Fxq -- '--kv-cache-dtype-skip-layers' <<<"$args"
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$muse_model_dir
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  muse_profile="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env"
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  assert_eq 220000 "$MAX_MODEL_LEN" "Muse INT4 four-stream context"
  assert_eq 4 "$MAX_NUM_SEQS" "Muse INT4 four-stream concurrency"
  assert_eq 0.875 "$GPU_UTIL" "Muse INT4 four-stream GPU utilization"
  assert_eq 1024 "$MAX_BATCHED_TOKENS" "Muse INT4 four-stream batch tokens"
  assert_eq 32 "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" "Muse INT4 four-stream staging budget"
  MUSE_INT4_FLASHINFER_STAGING_MIB=16
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  assert_eq 16 "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" "Muse INT4 Launcher staging override"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq 'int4_group32'
  ! grep -Fxq -- '--kv-cache-memory-bytes' <<<"$args"
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$muse_model_dir
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  muse_profile="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  assert_eq 400000 "$MAX_MODEL_LEN" "Muse INT4 FP8-KV dual-stream context"
  assert_eq 2 "$MAX_NUM_SEQS" "Muse INT4 FP8-KV concurrency"
  assert_eq 0.91 "$GPU_UTIL" "Muse INT4 FP8-KV GPU utilization"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse INT4 FP8-KV uses automatic KV memory"
  muse_runtime_options
  opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]}")
  ! grep -Fq 'VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=' <<<"$opts"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq 'fp8'
  grep -Fxq -- '--skip-mm-profiling' <<<"$args"
  ! grep -Fxq -- '--kv-cache-memory-bytes' <<<"$args"
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$muse_model_dir
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  muse_profile="$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env"
  apply_profile_overrides "$muse_profile"
  prepare_runtime_defaults
  assert_eq 1000000 "$MAX_MODEL_LEN" "Muse INT4 3x1M context"
  assert_eq 3 "$MAX_NUM_SEQS" "Muse INT4 3x1M concurrency"
  assert_eq 2048 "$MAX_BATCHED_TOKENS" "Muse INT4 3x1M prefill batch"
  assert_eq 0.88 "$GPU_UTIL" "Muse INT4 3x1M GPU utilization"
  assert_eq 32 "$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB" "Muse INT4 3x1M staging budget"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq 'int4_group32'
  ! grep -Fxq -- '--kv-cache-memory-bytes' <<<"$args"
)

(
  unset TP_SIZE PP_SIZE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$muse_model_dir
  GPU_DEVICES=10,11,12,13
  MODE=fast
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
  prepare_runtime_defaults
  assert_eq 2 "$TP_SIZE" "Muse pipeline tensor parallelism"
  assert_eq 2 "$PP_SIZE" "Muse pipeline stage count"
  assert_eq enabled "$(current_prefix_cache_label)" "Muse pipeline prefix cache default"
  assert_eq 1048576 "$MAX_MODEL_LEN" "Muse pipeline single-stream context"
  assert_eq 29,23 "$MUSE_PP_LAYER_PARTITION" "Muse FP8 pipeline partition"
  muse_runtime_options
  opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_PP_LAYER_PARTITION=29,23' <<<"$opts"

  DISABLE_PREFIX_CACHING=1
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
  prepare_runtime_defaults
  assert_eq disabled "$(current_prefix_cache_label)" "Muse pipeline keeps global Prefix Cache off when switching profiles"
  assert_eq 560000 "$MAX_MODEL_LEN" "Muse pipeline dual-stream context"
  assert_eq 2 "$MAX_NUM_SEQS" "Muse pipeline dual-stream concurrency"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse pipeline uses automatic KV memory"

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env"
  assert_eq "" "${MUSE_PARALLEL:-}" "Muse pipeline preset does not carry over"
  assert_eq "" "${MUSE_PP_LAYER_PARTITION:-}" "Muse pipeline partition does not carry over"
  unset TP_SIZE PP_SIZE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING
  prepare_runtime_defaults
  assert_eq 4 "$TP_SIZE" "Muse TP4 tensor parallelism"
  assert_eq 1 "${PP_SIZE:-1}" "Muse TP4 pipeline stage count"
  assert_eq 1048576 "$MAX_MODEL_LEN" "Muse TP4 context"
  assert_eq enabled "$(current_prefix_cache_label)" "Muse TP4 prefix cache default"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse TP4 uses automatic KV memory"
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  PROFILE=muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env
  PROFILE_FILE="$PROFILE_DIR/$PROFILE"
  apply_profile_overrides "$PROFILE_FILE"
  select_model_path() {
    case "$1" in
      target) printf '%s\n' "$model_dir" ;;
      draft) printf '%s\n' "$3" ;;
    esac
  }
  save_manager_state() { :; }

  select_weight_dir
  assert_eq qwen35 "$MODEL_FAMILY" "Target change selects Qwen"
  assert_eq "" "${PROFILE:-}" "Target change clears Muse profile"
  assert_eq "" "${PROFILE_FILE:-}" "Target change clears the explicit Muse profile path"
  assert_eq "" "${MUSE_PARALLEL:-}" "Target change clears Muse pipeline route"
  assert_eq "" "${MUSE_PP_LAYER_PARTITION:-}" "Target change clears Muse pipeline partition"
  assert_eq "" "${MAX_MODEL_LEN:-}" "Target change clears Muse context"
  assert_eq "" "${KV_CACHE_MIB:-}" "Target change clears Muse KV budget"
  assert_eq "" "${SPECULATIVE_METHOD:-}" "Target change clears Muse speculation method"
  assert_eq "" "${SPECULATIVE_MODEL:-}" "Target change clears Muse draft"
)

(
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env"
  TP_SIZE=2
  PP_SIZE=1
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--skip-mm-profiling' <<<"$args"
  ! grep -Fxq -- '--language-model-only' <<<"$args"
  for KV_CACHE_DTYPE in fp8 nvfp4; do
    build_args 127.0.0.1
    args=$(printf '%s\n' "${VLLM_ARGS[@]}")
    grep -A1 -Fx -- '--kernel-config' <<<"$args" |
      grep -Fxq '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}'
    unset KV_CACHE_MIB
  done
  MAX_NUM_SEQS=2
  KV_CACHE_DTYPE=nvfp4
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--max-num-batched-tokens' <<<"$args" | grep -Fxq 1024
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kernel-config' <<<"$args" |
    grep -Fxq '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}'
  MAX_BATCHED_TOKENS=1024
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--max-num-batched-tokens' <<<"$args" | grep -Fxq 1024

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env"
  TP_SIZE=4
  select_model_runtime_image
  assert_eq "$DEFAULT_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" 'Muse TP4 standard image'
  muse_runtime_options
  opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_MUSE_NVFP4_FLASHINFER=1' <<<"$opts"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kernel-config' <<<"$args" |
    grep -Fxq '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}'

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env"
  TP_SIZE=2
  PP_SIZE=2
  muse_runtime_options
  opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_MUSE_NVFP4_FLASHINFER=1' <<<"$opts"
  grep -Fxq 'VLLM_PP_LAYER_PARTITION=31,21' <<<"$opts"
  assert_eq 512000 "$MAX_MODEL_LEN" "Muse NVFP4 pipeline context"
  assert_eq 8 "$MAX_NUM_SEQS" "Muse NVFP4 pipeline concurrency"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse NVFP4 pipeline uses automatic KV memory"
  assert_eq 1024 "$MAX_BATCHED_TOKENS" "Muse NVFP4 pipeline batch budget"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--kernel-config' <<<"$args" |
    grep -Fxq '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"}}'

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env"
  TP_SIZE=4
  PP_SIZE=1
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--quantization' <<<"$args" | grep -Fxq humming
  ! grep -A1 -Fx -- '--kernel-config' <<<"$args" |
    grep -Fxq '{"linear_backend_per_quant":{"int8_w8a8":"humming"}}'

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env"
  TP_SIZE=2
  PP_SIZE=2
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--quantization' <<<"$args" | grep -Fxq humming
  ! grep -A1 -Fx -- '--kernel-config' <<<"$args" |
    grep -Fxq '{"linear_backend_per_quant":{"int8_w8a8":"humming"}}'
  assert_eq 31,21 "$MUSE_PP_LAYER_PARTITION" "Muse INT8 pipeline partition"
  assert_eq 500000 "$MAX_MODEL_LEN" "Muse INT8 pipeline context"
  assert_eq 2 "$MAX_NUM_SEQS" "Muse INT8 pipeline concurrency"
  assert_eq "" "${KV_CACHE_MIB:-}" "Muse INT8 pipeline uses automatic KV memory"
  assert_eq 0.91 "$GPU_UTIL" "Muse INT8 pipeline GPU utilization"

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env"
  TP_SIZE=4
  PP_SIZE=1
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--quantization' <<<"$args" | grep -Fxq humming
  assert_eq force "$VLLM_SM75_WINT8_LINEAR" "Muse INT8 per-warp kernel route"

  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env"
  TP_SIZE=2
  PP_SIZE=2
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--quantization' <<<"$args" | grep -Fxq humming
  assert_eq force "$VLLM_SM75_WINT8_LINEAR" "Muse INT8 per-warp pipeline route"
  assert_eq 31,21 "$MUSE_PP_LAYER_PARTITION" "Muse INT8 per-warp pipeline partition"
  assert_eq 500000 "$MAX_MODEL_LEN" "Muse INT8 per-warp pipeline context"

)

(
  unset TP_SIZE PP_SIZE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_DIR=$qwen4_model_dir
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  unset SPECULATIVE_MODEL SPECULATIVE_CONFIG SPECULATIVE_METHOD SPECULATIVE_TOKENS
  unset SPECULATIVE_ATTENTION_BACKEND SPECULATIVE_KV_CACHE_DTYPE SPECULATIVE_MAX_MODEL_LEN
  unset SPECULATIVE_DRAFT_TP_SIZE SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH MTP_K
  GPU_DEVICES=10,11,12,13
  MODE=fast
  nvidia-smi() {
    if [[ "$*" == *compute_cap* ]]; then
      printf '7.5\n7.5\n7.5\n7.5\n'
    else
      printf 'GPU-test\n'
    fi
  }

  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env"
  prepare_runtime_defaults
  if configure_gpu_parallel_layout "10,11,12" 2>/dev/null; then
    echo "Qwen4 TP2 x PP2 accepted three GPUs" >&2
    exit 1
  fi
  assert_eq 2 "$TP_SIZE" "Qwen4 pipeline tensor parallelism"
  assert_eq 2 "$PP_SIZE" "Qwen4 pipeline stage count"
  assert_eq 1048576 "$MAX_MODEL_LEN" "Qwen4 pipeline single-stream context"
  assert_eq 21,19 "$QWEN4_PP_LAYER_PARTITION" "Qwen4 FP8 pipeline partition"
  assert_eq mtp "$SPECULATIVE_METHOD" "Qwen4 FP8 pipeline drafting"
  assert_eq 3 "$SPECULATIVE_TOKENS" "Qwen4 FP8 pipeline draft tokens"
  assert_eq "" "${SPECULATIVE_MODEL:-}" "Qwen4 FP8 pipeline uses checkpoint MTP weights"
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_PP_LAYER_PARTITION=21,19' <<<"$opts"

  recommend_gpu_rank_order() { return 0; }
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_QWEN4_SM75_TUNING=1' <<<"$opts"
  grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts"
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=1' <<<"$opts"
  if grep -Fxq -- '--enable-hc-sp' <<<"$args"; then
    echo "TP2 x PP2 tuning must not enable HC sequence parallelism" >&2
    exit 1
  fi

  hybrid_root=$(mktemp -d)
  trap 'rm -rf "$hybrid_root"' EXIT
  mkdir -p "$hybrid_root/Qwen4-35B-A3B-NVFP4-RadixArk" "$hybrid_root/Qwen4-35B-A3B-FP8" \
    "$hybrid_root/Qwen4-35B-A3B-DFlash2"
  printf '%s\n' '{"model_type":"qwen4_moe","max_position_embeddings":1048576}' \
    > "$hybrid_root/Qwen4-35B-A3B-NVFP4-RadixArk/config.json"
  printf '%s\n' '{"model_type":"qwen4_moe","max_position_embeddings":1048576,"quantization_config":{"quant_method":"fp8"},"mtp_num_hidden_layers":1}' \
    > "$hybrid_root/Qwen4-35B-A3B-FP8/config.json"
  printf '%s\n' '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' \
    > "$hybrid_root/Qwen4-35B-A3B-DFlash2/config.json"
  qwen4_mtp_draft "$hybrid_root/Qwen4-35B-A3B-FP8"
  printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"},"mtp_num_hidden_layers":1}' \
    > "$hybrid_root/Qwen4-35B-A3B-FP8/config.json"
  qwen4_mtp_draft "$hybrid_root/Qwen4-35B-A3B-FP8"
  if qwen4_mtp_draft "$hybrid_root/Qwen4-35B-A3B-DFlash2"; then
    echo "DFlash2 checkpoint accepted as the Qwen4 MTP draft" >&2
    exit 1
  fi
  MODEL_DIR="$hybrid_root/Qwen4-35B-A3B-NVFP4-RadixArk"
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env"
  prepare_runtime_defaults
  assert_eq 22,18 "$QWEN4_PP_LAYER_PARTITION" "Qwen4 NVFP4 pipeline partition"
  assert_eq 800000 "$MAX_MODEL_LEN" "Qwen4 NVFP4 pipeline four-stream context"
  assert_eq 4 "$MAX_NUM_SEQS" "Qwen4 NVFP4 pipeline concurrency"
  assert_eq "$hybrid_root/Qwen4-35B-A3B-FP8" "$SPECULATIVE_MODEL" "Qwen4 NVFP4 FP8 MTP draft path"
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_QWEN4_NVFP4_KV=1' <<<"$opts"
  grep -Fxq 'VLLM_QWEN_AUDIT_COMPACT_KV=0' <<<"$opts"
  grep -Fxq 'VLLM_PP_LAYER_PARTITION=22,18' <<<"$opts"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--speculative-config' <<<"$args"
  grep -Fq "\"model\":\"$hybrid_root/Qwen4-35B-A3B-FP8\"" <<<"$args"

  MODEL_DIR="$hybrid_root/Qwen4-35B-A3B-FP8"
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
  prepare_runtime_defaults
  assert_eq 21,19 "$QWEN4_PP_LAYER_PARTITION" "Qwen4 FP8 DFlash2 pipeline partition"
  assert_eq 560000 "$MAX_MODEL_LEN" "Qwen4 FP8 DFlash2 pipeline dual-stream context"
  assert_eq dflash "$SPECULATIVE_METHOD" "Qwen4 FP8 DFlash2 pipeline drafting"
  assert_eq 7 "$SPECULATIVE_TOKENS" "Qwen4 FP8 DFlash2 draft tokens"
  assert_eq "$hybrid_root/Qwen4-35B-A3B-DFlash2" "$SPECULATIVE_MODEL" "Qwen4 FP8 DFlash2 draft path"
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_PP_LAYER_PARTITION=21,19' <<<"$opts"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fq '"method":"dflash"' <<<"$args"
  grep -Fq '"num_speculative_tokens":7' <<<"$args"
  grep -Fq "\"model\":\"$hybrid_root/Qwen4-35B-A3B-DFlash2\"" <<<"$args"

  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env"
  assert_eq "" "${QWEN4_PARALLEL:-}" "Qwen4 pipeline preset does not carry over"
  assert_eq "" "${QWEN4_PP_LAYER_PARTITION:-}" "Qwen4 pipeline partition does not carry over"
)

(
  unset TP_SIZE PP_SIZE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING
  unset SPECULATIVE_MODEL SPECULATIVE_CONFIG SPECULATIVE_METHOD SPECULATIVE_TOKENS
  unset SPECULATIVE_ATTENTION_BACKEND SPECULATIVE_KV_CACHE_DTYPE SPECULATIVE_MAX_MODEL_LEN
  unset SPECULATIVE_DRAFT_TP_SIZE SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH MTP_K
  unset QWEN4_PARALLEL DECODE_CONTEXT_PARALLEL_SIZE KV_DISK_CACHE_DIR
  unset VLLM_SM75_QSA_ATTN_CUDA VLLM_SM75_QSA_INDEXER_CUBLAS \
    VLLM_SM75_QSA_INDEXER_DECODE_WMMA VLLM_QWEN4_SM75_TUNING QWEN4_QSA_PREFILL
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  qsa_root=$(mktemp -d)
  trap 'rm -rf "$qsa_root"' EXIT
  mkdir -p "$qsa_root/Qwen4-35B-A3B-FP8" \
    "$qsa_root/Qwen4-35B-A3B-NVFP4-RadixArk" \
    "$qsa_root/Qwen4-35B-A3B-DFlash2" \
    "$qsa_root/Qwen4-35B-A3B-DSpine2-b8" \
    "$qsa_root/Qwen3.8-Flash-Next"
  printf '%s\n' \
    '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"max_position_embeddings":1048576},"quantization_config":{"quant_method":"fp8"}}' \
    > "$qsa_root/Qwen4-35B-A3B-FP8/config.json"
  printf '%s\n' \
    '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"text_config":{"max_position_embeddings":1048576},"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' \
    > "$qsa_root/Qwen4-35B-A3B-NVFP4-RadixArk/config.json"
  printf '%s\n' '{"architectures":["DFlash2DraftModel"]}' \
    > "$qsa_root/Qwen4-35B-A3B-DFlash2/config.json"
  printf '%s\n' '{"architectures":["Qwen4DSpine2DraftModel"]}' \
    > "$qsa_root/Qwen4-35B-A3B-DSpine2-b8/config.json"
  printf '%s\n' \
    '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"],"text_config":{"max_position_embeddings":262144,"ple_layer_ids":[1]}}' \
    > "$qsa_root/Qwen3.8-Flash-Next/config.json"
  touch "$qsa_root/dummy.gguf" "$qsa_root/dummy-mm.safetensors"
  GPU_DEVICES=10,11,12,13
  MODE=fast
  HF_HOME=$qsa_root
  HF_HUB_CACHE=$qsa_root
  nvidia-smi() {
    if [[ "$*" == *compute_cap* ]]; then
      printf '7.5\n7.5\n7.5\n7.5\n'
    elif [[ "$*" == *uuid* ]]; then
      printf 'GPU-test\nGPU-test\nGPU-test\nGPU-test\n'
    else
      printf 'GPU-test\n'
    fi
  }
  recommend_gpu_rank_order() { return 0; }

  assert_qsa_flags() {
    local label=$1 want=${2:-1} opts
    docker_server_options
    opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
    if [[ "$want" == 0 ]]; then
      grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=0' <<<"$opts" || {
        echo "QSA attention not disabled by default for $label" >&2
        return 1
      }
      grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=0' <<<"$opts" || {
        echo "QSA indexer not disabled by default for $label" >&2
        return 1
      }
      if grep -Fq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=' <<<"$opts"; then
        echo "Opt-in WMMA decode indexer unexpectedly injected for $label" >&2
        return 1
      fi
      return 0
    fi
    grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts" || {
      echo "QSA attention not enabled for $label" >&2
      return 1
    }
    grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=1' <<<"$opts" || {
      echo "QSA indexer not enabled for $label" >&2
      return 1
    }
  }

  MODEL_DIR=$qsa_root/Qwen4-35B-A3B-FP8
  SPECULATIVE_MODEL=$qsa_root/Qwen4-35B-A3B-DFlash2
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env"
  prepare_runtime_defaults
  assert_eq 4 "$TP_SIZE" "Qwen4 DCP1 tensor parallelism"
  build_args 127.0.0.1
  assert_qsa_flags "Qwen4 FP8 DCP1"
  (
    if profile_key_is_allowed THINKING_HISTORY; then
      echo "Route profiles must exclude THINKING_HISTORY" >&2
      exit 1
    fi
    unset THINKING_HISTORY
    for family in qwen4_moe muse_glimmer; do
      assert_eq off "$(MODEL_FAMILY=$family effective_thinking_history)" "$family history default"
    done
    for family in qwen35 qwen35moe qwen4 inkling2 deepseek_v41; do
      assert_eq native "$(MODEL_FAMILY=$family effective_thinking_history)" "$family history default"
    done
    assert_eq "" "$(MODEL_FAMILY=nemochonk THINKING_HISTORY=off effective_thinking_history)" "Nemo image"
    docker_server_options
    [[ " ${DOCKER_RUNTIME_OPTIONS[*]} " == *" THINKING_HISTORY=off "* ]]
    THINKING_HISTORY=native docker_server_options
    [[ " ${DOCKER_RUNTIME_OPTIONS[*]} " != *" THINKING_HISTORY="* ]]
    THINKING_HISTORY=adaptive docker_server_options
    [[ " ${DOCKER_RUNTIME_OPTIONS[*]} " == *" THINKING_HISTORY=adaptive "* ]]
    MODEL_FAMILY=qwen35 docker_server_options
    [[ " ${DOCKER_RUNTIME_OPTIONS[*]} " != *" THINKING_HISTORY="* ]]
    MODEL_FAMILY=qwen35 THINKING_HISTORY=last docker_server_options
    [[ " ${DOCKER_RUNTIME_OPTIONS[*]} " == *" THINKING_HISTORY=last "* ]]
  )
  docker_server_options
  opts=$(printf '%s
' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_KV_SCALE_FILE=/opt/qwen4-kv-scales/qwen4-35b-a3b-fp8.json' <<<"$opts" || {
    echo "Qwen4 FP8-weight route did not inject the matching calibrated scales" >&2
    exit 1
  }

  MODEL_DIR=$qsa_root/Qwen4-35B-A3B-NVFP4-RadixArk
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env"
  prepare_runtime_defaults
  assert_eq modelopt_mixed "$QUANTIZATION" "Qwen4 NVFP4 DCP1 quantization"
  build_args 127.0.0.1
  assert_qsa_flags "Qwen4 NVFP4 DCP1"
  docker_server_options
  opts=$(printf '%s
' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_KV_SCALE_FILE=/opt/qwen4-kv-scales/qwen4-35b-a3b-nvfp4-radixark.json' <<<"$opts" || {
    echo "Qwen4 NVFP4 DCP1 did not inject the bundled calibrated scales" >&2
    exit 1
  }

  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env"
  prepare_runtime_defaults
  assert_eq 2 "$DECODE_CONTEXT_PARALLEL_SIZE" "Qwen4 NVFP4 DCP2 context parallel size"
  build_args 127.0.0.1
  assert_qsa_flags "Qwen4 NVFP4 DCP2"
  docker_server_options
  opts=$(printf '%s
' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_KV_SCALE_FILE=/opt/qwen4-kv-scales/qwen4-35b-a3b-nvfp4-radixark.json' <<<"$opts" || {
    echo "Qwen4 NVFP4 DCP2 did not inject the bundled calibrated scales" >&2
    exit 1
  }
  QWEN4_SM75_DEFAULT_KV_SCALES=0
  docker_server_options
  opts=$(printf '%s
' "${DOCKER_RUNTIME_OPTIONS[@]}")
  if grep -Fq 'VLLM_SM75_KV_SCALE_FILE=' <<<"$opts"; then
    echo "QWEN4_SM75_DEFAULT_KV_SCALES=0 did not disable bundled calibrated scales" >&2
    exit 1
  fi
  QWEN4_SM75_DEFAULT_KV_SCALES=1

  MODEL_DIR=$qsa_root/Qwen4-35B-A3B-NVFP4-RadixArk
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env"
  prepare_runtime_defaults
  docker_server_options
  opts=$(printf '%s
' "${DOCKER_RUNTIME_OPTIONS[@]}")
  if grep -Fq 'VLLM_SM75_KV_SCALE_FILE=' <<<"$opts"; then
    echo "Qwen4 Quality FP16 KV must not inject calibrated FP8 scales" >&2
    exit 1
  fi
  assert_eq 2 "$DECODE_CONTEXT_PARALLEL_SIZE" "Qwen4 Quality DCP2 context parallel size"
  assert_eq 262144 "$MAX_MODEL_LEN" "Qwen4 Quality 2x262K context"
  assert_eq auto "$KV_CACHE_DTYPE" "Qwen4 Quality FP16 KV normalized to auto"
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -Fxq -- '--enable-hc-sp' <<<"$args" || {
    echo "Qwen4 Quality did not enable HC sequence parallelism" >&2
    exit 1
  }
  grep -A1 -Fx -- '--decode-context-parallel-size' <<<"$args" | grep -Fxq 2 || {
    echo "Qwen4 Quality did not pass DCP2" >&2
    exit 1
  }
  grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq auto || {
    echo "Qwen4 Quality did not pass normalized FP16 KV dtype" >&2
    exit 1
  }
  assert_qsa_flags "Qwen4 Quality FP16 DCP2" 0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_QWEN4_SM75_TUNING=1' <<<"$opts" || {
    echo "Qwen4 Quality did not enable the SM75 tuned preset" >&2
    exit 1
  }
  # QSA prefill flags are opt-in for Quality (default 0/0), via the route axis
  # or explicit env variables.
  QWEN4_QSA_PREFILL=1
  assert_qsa_flags "Qwen4 Quality QSA opt-in" 1
  QWEN4_QSA_PREFILL=0
  export VLLM_SM75_QSA_ATTN_CUDA=1 VLLM_SM75_QSA_INDEXER_CUBLAS=1 \
    VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1
  assert_qsa_flags "Qwen4 Quality explicit QSA env" 1
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1' <<<"$opts" || {
    echo "Opt-in WMMA decode indexer value was not forwarded explicitly" >&2
    exit 1
  }
  unset VLLM_SM75_QSA_ATTN_CUDA VLLM_SM75_QSA_INDEXER_CUBLAS \
    VLLM_SM75_QSA_INDEXER_DECODE_WMMA
  # Launcher Qwen4-specific WMMA decode indexer toggle; explicit runtime env
  # overrides the launcher default.
  QWEN4_QSA_INDEXER_DECODE_WMMA=1
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1' <<<"$opts" || {
    echo "Qwen4 WMMA decode indexer toggle was not forwarded" >&2
    exit 1
  }
  QWEN4_SM75_TUNING=0
  QWEN4_SM75_TUNING_RESOLVED=0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  if grep -Fxq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1' <<<"$opts"; then
    echo "Qwen4 WMMA decode indexer was forwarded with SM75 tuning off" >&2
    exit 1
  fi
  QWEN4_SM75_TUNING=auto
  QWEN4_SM75_TUNING_RESOLVED=1
  export VLLM_SM75_QSA_INDEXER_DECODE_WMMA=0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=0' <<<"$opts" || {
    echo "Explicit WMMA decode indexer env override was not forwarded" >&2
    exit 1
  }
  if grep -Fxq 'VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1' <<<"$opts"; then
    echo "Launcher toggle overrode explicit WMMA decode indexer env" >&2
    exit 1
  fi
  unset VLLM_SM75_QSA_INDEXER_DECODE_WMMA QWEN4_QSA_INDEXER_DECODE_WMMA
  # A non-eligible KV dtype must not inherit tuning/HC-SP/QSA flags, and
  # forced QWEN4_SM75_TUNING=1 must fail instead of silently enabling them.
  quality_bfloat16=$(mktemp)
  sed -e 's/^KV_CACHE_DTYPE=.*/KV_CACHE_DTYPE=bfloat16/' \
      -e '/^DECODE_CONTEXT_PARALLEL_SIZE=/d' \
      "$PROFILE_DIR/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env" \
      > "$quality_bfloat16"
  apply_profile_overrides "$quality_bfloat16"
  prepare_runtime_defaults
  build_args 127.0.0.1
  assert_eq 0 "${QWEN4_SM75_TUNING_RESOLVED:-}" "Qwen4 bfloat16 KV resolves SM75 tuning off"
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  if grep -Fxq -- '--enable-hc-sp' <<<"$args"; then
    echo "Qwen4 bfloat16 KV must not enable HC sequence parallelism" >&2
    exit 1
  fi
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  if grep -Fxq 'VLLM_QWEN4_SM75_TUNING=1' <<<"$opts" ||
     grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts"; then
    echo "Qwen4 bfloat16 KV must not receive tuned/QSA flags" >&2
    exit 1
  fi
  if ( export QWEN4_SM75_TUNING=1; build_args 127.0.0.1 >/dev/null 2>&1 ); then
    echo "Qwen4 bfloat16 KV accepted forced QWEN4_SM75_TUNING=1" >&2
    exit 1
  fi
  # Both PP1 TP4 and TP2xPP2 eligibility helpers reject non-FP8/FP16 KV.
  for kv_bad in bfloat16 bogus; do
    ( MODEL_FAMILY=qwen4_moe; TP_SIZE=4; PP_SIZE=1; QWEN4_PARALLEL="";
      KV_CACHE_DTYPE=$kv_bad; qwen4_sm75_route_eligibility
      assert_eq 0 "$QWEN4_SM75_TUNING_ELIGIBLE" "Qwen4 TP4 $kv_bad KV not eligible" )
    ( MODEL_FAMILY=qwen4_moe; TP_SIZE=2; PP_SIZE=2; QWEN4_PARALLEL=tp2pp2;
      QWEN4_LOOP=0; KV_CACHE_DTYPE=$kv_bad; qwen4_sm75_route_eligibility
      assert_eq 0 "$QWEN4_SM75_TUNING_ELIGIBLE" "Qwen4 TP2xPP2 $kv_bad KV not eligible" )
  done
  # FP16/auto KV tuning is scoped to the validated TP4/PP1 DCP2 route; the
  # checkpoint weight-quantization label must not decide eligibility.
  ( MODEL_FAMILY=qwen4_moe; TP_SIZE=4; PP_SIZE=1; QWEN4_PARALLEL="";
    QUANTIZATION=fp8; KV_CACHE_DTYPE=auto; DECODE_CONTEXT_PARALLEL_SIZE=2;
    qwen4_sm75_route_eligibility
    assert_eq 1 "$QWEN4_SM75_TUNING_ELIGIBLE" "Qwen4 FP8-weight auto-KV DCP2 eligible" )
  # fp8_e4m3 is accepted by the DCP2 validator and must resolve BLNHC too.
  ( MODEL_FAMILY=qwen4_moe; TP_SIZE=4; PP_SIZE=1; QWEN4_PARALLEL="";
    KV_CACHE_DTYPE=fp8_e4m3; DECODE_CONTEXT_PARALLEL_SIZE=2; VLLM_KV_CACHE_LAYOUT="";
    assert_eq BLNHC "$(docker_resolved_kv_cache_layout)" "Qwen4 fp8_e4m3 DCP2 KV layout" )
  rm -f "$quality_bfloat16"

  MODEL_DIR=$qsa_root/Qwen4-35B-A3B-FP8
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env"
  prepare_runtime_defaults
  build_args 127.0.0.1
  assert_qsa_flags "Qwen4 FP8 DCP2"

  MODE=fast
  unset MM_LIMIT_JSON MM_IMAGE_LIMIT LANGUAGE_MODEL_ONLY SKIP_MM_PROFILING
  SPECULATIVE_MODEL=$qsa_root/Qwen4-35B-A3B-DSpine2-b8
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env"
  prepare_runtime_defaults
  build_args 127.0.0.1
  assert_qsa_flags "Qwen4 DSpine2 DCP1"

  SPECULATIVE_MODEL=$qsa_root/Qwen4-35B-A3B-DFlash2
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env"
  prepare_runtime_defaults
  build_args 127.0.0.1
  export VLLM_SM75_QSA_ATTN_CUDA=0 VLLM_SM75_QSA_INDEXER_CUBLAS=0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=0' <<<"$opts"
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=0' <<<"$opts"
  ! grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts"
  ! grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=1' <<<"$opts"
  unset VLLM_SM75_QSA_ATTN_CUDA VLLM_SM75_QSA_INDEXER_CUBLAS

  # Qwen3.8-Flash-Next is MODEL_FAMILY=qwen4 (Qwen4Exp), not qwen4_moe: the
  # explicit tuning axis stays at its default "auto" but resolves off, so QSA
  # defaults must be model-family gated.
  unset QWEN4_SM75_TUNING VLLM_SM75_QSA_ATTN_CUDA VLLM_SM75_QSA_INDEXER_CUBLAS
  MODEL_DIR=$qsa_root/Qwen3.8-Flash-Next
  SPECULATIVE_MODEL=$qsa_root/Qwen4-35B-A3B-DFlash2
  GGUF_FILE=$qsa_root/dummy.gguf
  GGUF_MM_PROJ=$qsa_root/dummy-mm.safetensors
  MODE=fast
  apply_profile_overrides "$PROFILE_DIR/qwen38-flash-next/experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env"
  prepare_runtime_defaults
  assert_eq qwen4 "$MODEL_FAMILY" "Qwen3.8-Flash-Next model family"
  assert_eq flash-next-gguf "$MODEL_VARIANT" "Qwen3.8-Flash-Next GGUF variant from profile path"
  assert_eq gguf "$QUANTIZATION" "Qwen3.8-Flash-Next GGUF quantization from profile path"
  assert_eq auto "${QWEN4_SM75_TUNING:-}" "Qwen3.8-Flash-Next keeps default QWEN4_SM75_TUNING=auto"
  build_args 127.0.0.1
  assert_eq 0 "${QWEN4_SM75_TUNING_RESOLVED:-}" "Qwen3.8-Flash-Next resolves tuning off"
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--gguf-file' <<<"$args" | grep -Fxq "$(realpath "$qsa_root/dummy.gguf")" || {
    echo "Qwen3.8-Flash-Next GGUF route did not pass --gguf-file" >&2
    exit 1
  }
  grep -A1 -Fx -- '--gguf-mm-proj' <<<"$args" | grep -Fxq "$(realpath "$qsa_root/dummy-mm.safetensors")" || {
    echo "Qwen3.8-Flash-Next GGUF route did not pass --gguf-mm-proj" >&2
    exit 1
  }
  assert_qsa_flags "Qwen3.8-Flash-Next GGUF route"

  export VLLM_SM75_QSA_ATTN_CUDA=0 VLLM_SM75_QSA_INDEXER_CUBLAS=0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=0' <<<"$opts"
  grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=0' <<<"$opts"
  ! grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts"
  ! grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=1' <<<"$opts"
  unset VLLM_SM75_QSA_ATTN_CUDA VLLM_SM75_QSA_INDEXER_CUBLAS

  apply_profile_overrides "$PROFILE_DIR/qwen38-flash-next/experimental/gguf_ud_q2_0/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env"
  assert_eq qwen4 "$MODEL_FAMILY" "Qwen3.8-Flash-Next UD-Q2_0 model family"
  apply_profile_overrides "$PROFILE_DIR/qwen38-flash-next/experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env"
  assert_eq qwen4 "$MODEL_FAMILY" "Qwen3.8-Flash-Next NVFP4 model family"

  MODEL_FAMILY=qwen35
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  ! grep -Eq '^VLLM_SM75_QSA_(ATTN_CUDA|INDEXER_CUBLAS)=1$' <<<"$opts"

  MODE=normal
  MODEL_DIR=$qsa_root/Qwen4-35B-A3B-FP8
  SPECULATIVE_MODEL=$qsa_root/Qwen4-35B-A3B-DFlash2
  apply_profile_overrides "$PROFILE_DIR/qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env"
  prepare_runtime_defaults
  build_args 127.0.0.1
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  ! grep -Fxq 'VLLM_SM75_QSA_ATTN_CUDA=1' <<<"$opts"
  ! grep -Fxq 'VLLM_SM75_QSA_INDEXER_CUBLAS=1' <<<"$opts"
)

(
  unset API_ALLOWED_ORIGINS
  SERVICE_SCOPE=local
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--allowed-origins' <<<"$args" | grep -Fxq '[]'

  SERVICE_SCOPE=lan
  build_args 0.0.0.0
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--allowed-origins' <<<"$args" | grep -Fxq '["*"]'

  API_ALLOWED_ORIGINS='["https://weicj.github.io"]'
  validate_api_allowed_origins
  build_args 0.0.0.0
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--allowed-origins' <<<"$args" | grep -Fxq "$API_ALLOWED_ORIGINS"

  API_ALLOWED_ORIGINS='[]'
  build_args 0.0.0.0
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--allowed-origins' <<<"$args" | grep -Fxq '[]'

  API_ALLOWED_ORIGINS='{"invalid":true}'
  if validate_api_allowed_origins >/dev/null 2>&1; then
    echo "expected invalid API_ALLOWED_ORIGINS to fail" >&2
    exit 1
  fi
)

GENERATION_CONFIG=vllm
VLLM_ARGS=()
build_args 127.0.0.1
args=$(printf '%s\n' "${VLLM_ARGS[@]}")
grep -Fxq -- 'vllm' <<<"$args"
unset GENERATION_CONFIG
VLLM_ARGS=()
build_args 127.0.0.1
args=$(printf '%s\n' "${VLLM_ARGS[@]}")
grep -Fxq -- 'auto' <<<"$args"

PER_REQUEST_SPEC_DECODE_METRICS=summary
apply_speculative_runtime_defaults
validate_spec_decode_metrics
assert_eq summary "$PER_REQUEST_SPEC_DECODE_METRICS" "metrics override"

(
  unset REPETITION_PENALTY RESOLVED_REPETITION_PENALTY
  if profile_key_is_allowed REPETITION_PENALTY; then
    echo "REPETITION_PENALTY must not be allowed in route profiles" >&2
    exit 1
  fi
  VLLM_ARGS=()
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  assert_eq off "$(current_repetition_penalty_label)" "default repetition penalty label"
  ! grep -Fxq -- '--override-generation-config' <<<"$args" || {
    echo "default route must not set --override-generation-config" >&2
    exit 1
  }

  REPETITION_PENALTY=1
  VLLM_ARGS=()
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  assert_eq 1.05 "$RESOLVED_REPETITION_PENALTY" "bare repetition penalty resolves to default"
  assert_eq 1 "$REPETITION_PENALTY" "bare repetition penalty canonical value"
  assert_eq 1.05 "$(current_repetition_penalty_label)" "enabled repetition penalty label"
  grep -A1 -Fx -- '--override-generation-config' <<<"$args" |
    grep -Fxq '{"repetition_penalty":1.05}' || {
    echo "bare repetition penalty was not forwarded correctly" >&2
    exit 1
  }

  REPETITION_PENALTY=1.1
  VLLM_ARGS=()
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  assert_eq 1.1 "$RESOLVED_REPETITION_PENALTY" "custom repetition penalty value"
  assert_eq 1.1 "$REPETITION_PENALTY" "custom repetition penalty canonical value"
  grep -A1 -Fx -- '--override-generation-config' <<<"$args" |
    grep -Fxq '{"repetition_penalty":1.1}' || {
    echo "custom repetition penalty was not forwarded correctly" >&2
    exit 1
  }

  REPETITION_PENALTY=1.0000000001
  assert_eq "$REPETITION_PENALTY" "$(current_repetition_penalty_label)" "ignore stale resolved value"
  validate_repetition_penalty
  validate_repetition_penalty
  assert_eq 1.0000000001 "$RESOLVED_REPETITION_PENALTY" "repeat validation keeps near-one value"

  for token in on true yes; do
    REPETITION_PENALTY=$token
    validate_repetition_penalty
    assert_eq 1.05 "$RESOLVED_REPETITION_PENALTY" "repetition penalty token $token"
  done
  for token in 0 off false no 1.0; do
    REPETITION_PENALTY=$token
    validate_repetition_penalty
    assert_eq 0 "$REPETITION_PENALTY" "repetition penalty off token $token"
    assert_eq "" "$RESOLVED_REPETITION_PENALTY" "repetition penalty off resolved $token"
  done
  for token in -1 0.5 2.1 nan inf not-a-number; do
    REPETITION_PENALTY=$token
    if validate_repetition_penalty >/dev/null 2>&1; then
      echo "invalid REPETITION_PENALTY=$token unexpectedly accepted" >&2
      exit 1
    fi
  done

  unset REPETITION_PENALTY
  parse_launcher_args --repetition-penalty
  assert_eq 1 "$REPETITION_PENALTY" "--repetition-penalty bare flag"
  parse_launcher_args --repetition-penalty 1.1
  assert_eq 1.1 "$REPETITION_PENALTY" "--repetition-penalty custom value flag"
  parse_launcher_args --no-repetition-penalty
  assert_eq 0 "$REPETITION_PENALTY" "--no-repetition-penalty flag"
  parse_launcher_args --set REPETITION_PENALTY=1.1
  assert_eq 1.1 "$REPETITION_PENALTY" "--set REPETITION_PENALTY flag"
)

SPECULATIVE_METHOD=none
SPECULATIVE_TOKENS=0
MTP_K=0
PER_REQUEST_SPEC_DECODE_METRICS=detailed
VLLM_ARGS=()
build_args 127.0.0.1
args=$(printf '%s\n' "${VLLM_ARGS[@]}")
! grep -Fxq -- '--per-request-spec-decode-metrics' <<<"$args"

(
  unset ACTIVATION_STEERING ACTIVATION_STEERING_VECTORS ACTIVATION_STEERING_CAPTURE \
    VLLM_ACTIVATION_STEERING_VECTORS VLLM_ACTIVATION_STEERING_CAPTURE
  ACTIVATION_STEERING_VECTORS=/tmp/vectors.json
  prepare_activation_steering_runtime
  assert_eq "" "${ACTIVATION_STEERING:-}" "Vector auto-enable preserves the unset switch"
  assert_eq /tmp/vectors.json "$VLLM_ACTIVATION_STEERING_VECTORS" "Steering vectors exported"

  ACTIVATION_STEERING_CAPTURE=/tmp/capture
  prepare_activation_steering_runtime
  assert_eq /tmp/capture "$VLLM_ACTIVATION_STEERING_CAPTURE" "Steering capture exported"

  ACTIVATION_STEERING=0
  prepare_activation_steering_runtime
  assert_eq 0 "$ACTIVATION_STEERING" "Steering switch off"
  [[ ! -v VLLM_ACTIVATION_STEERING_VECTORS ]]
  [[ ! -v VLLM_ACTIVATION_STEERING_CAPTURE ]]

  unset ACTIVATION_STEERING ACTIVATION_STEERING_VECTORS ACTIVATION_STEERING_CAPTURE
  prepare_activation_steering_runtime
  assert_eq "" "${ACTIVATION_STEERING:-}" "No vectors leaves the steering switch unset"
  ACTIVATION_STEERING=1
  if prepare_activation_steering_runtime 2>/dev/null; then
    echo "Steering enabled without vectors" >&2
    exit 1
  fi

  unset ACTIVATION_STEERING
  export VLLM_ACTIVATION_STEERING_VECTORS=/legacy/vectors.gguf
  prepare_activation_steering_runtime
  assert_eq "" "${ACTIVATION_STEERING:-}" "Legacy env preserves the unset switch"
  assert_eq /legacy/vectors.gguf "$VLLM_ACTIVATION_STEERING_VECTORS" "Legacy env is preserved"
  unset VLLM_ACTIVATION_STEERING_VECTORS
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  unset ACTIVATION_STEERING ACTIVATION_STEERING_VECTORS ACTIVATION_STEERING_CAPTURE \
    VLLM_ACTIVATION_STEERING_VECTORS VLLM_ACTIVATION_STEERING_CAPTURE
  init_config_registry
  parse_launcher_args --activation-steering 1 \
    --activation-steering-vectors /tmp/vectors.json \
    --activation-steering-capture /tmp/capture
  assert_eq 1 "$ACTIVATION_STEERING" "CLI steering switch"
  assert_eq /tmp/vectors.json "$ACTIVATION_STEERING_VECTORS" "CLI steering vectors"
  assert_eq /tmp/capture "$ACTIVATION_STEERING_CAPTURE" "CLI steering capture"
  prepare_activation_steering_runtime
  assert_eq /tmp/vectors.json "$VLLM_ACTIVATION_STEERING_VECTORS" "CLI vectors reach vLLM"
  assert_eq /tmp/capture "$VLLM_ACTIVATION_STEERING_CAPTURE" "CLI capture reaches vLLM"
)

(
  unset ACTIVATION_STEERING ACTIVATION_STEERING_VECTORS ACTIVATION_STEERING_CAPTURE
  is_tty() { return 0; }
  prompt_toggle01() { printf '1\n'; }
  prompt_optional() {
    case "$1" in
      *vectors*) printf '/tmp/vec.npy\n' ;;
      *) printf '/tmp/cap\n' ;;
    esac
  }
  edit_activation_steering_settings
  assert_eq 1 "$ACTIVATION_STEERING" "Interactive steering switch"
  assert_eq /tmp/vec.npy "$ACTIVATION_STEERING_VECTORS" "Interactive steering vectors"
  assert_eq /tmp/cap "$ACTIVATION_STEERING_CAPTURE" "Interactive steering capture"
  prompt_toggle01() { printf '0\n'; }
  edit_activation_steering_settings
  assert_eq 0 "$ACTIVATION_STEERING" "Interactive steering off"
  assert_eq /tmp/vec.npy "$ACTIVATION_STEERING_VECTORS" "Interactive toggle preserves vectors"
)

(
  unset ENFORCE_EAGER
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  VLLM_ACTIVATION_STEERING_CAPTURE=/tmp/capture
  MODEL_FAMILY=nemochonk
  MODE=fast
  apply_mode
  assert_eq 1 "$ENFORCE_EAGER" "NemoChonk capture enables eager prefill"
)

(
  reset_spec_test_state
  unset PREFILL_SCHEDULE_INTERVAL
  SPECULATIVE_METHOD=none
  MODEL_FAMILY=qwen35
  build_args 127.0.0.1
  args=$(printf '%s ' "${VLLM_ARGS[@]}")
  [[ "$args" == *' --long-prefill-token-threshold 128 '* ]]
  [[ "$args" == *' --prefill-schedule-interval 4 '* ]]

  # Explicit scheduling settings override a model profile and allow 0/1.
  parse_launcher_args --long-prefill-token-threshold 0 --prefill-schedule-interval 1
  apply_profile_overrides "$PROFILE_DIR/inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env"
  assert_eq 0 "$LONG_PREFILL_TOKEN_THRESHOLD" "Explicit prefill threshold"
  assert_eq 1 "$PREFILL_SCHEDULE_INTERVAL" "Explicit prefill interval"
  validate_prefill_settings "$LONG_PREFILL_TOKEN_THRESHOLD" "$PREFILL_SCHEDULE_INTERVAL"
  ! validate_prefill_settings -1 4 2>/dev/null
  ! validate_prefill_settings 128 0 2>/dev/null
)

(
  LOG_DIR=$(mktemp -d)
  trap 'rm -rf "$LOG_DIR"' EXIT
  STATE_FILE="$LOG_DIR/start-manager.state"
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  printf 'launcher_state_version=2\nLONG_PREFILL_TOKEN_THRESHOLD=512\nPREFILL_SCHEDULE_INTERVAL=4\n' > "$STATE_FILE"

  printf 'REPETITION_PENALTY=0\n' >> "$STATE_FILE"
  export REPETITION_PENALTY=1.1
  export PREFILL_SCHEDULE_INTERVAL=8
  parse_launcher_args --long-prefill-token-threshold 0
  register_env_config_overrides
  load_manager_state
  assert_eq 1.1 "$(current_repetition_penalty_label)" "environment penalty survives saved state"
  assert_eq 0 "$LONG_PREFILL_TOKEN_THRESHOLD" "CLI prefill limit survives saved state"
  assert_eq 8 "$PREFILL_SCHEDULE_INTERVAL" "Environment prefill interval survives saved state"
  build_args 127.0.0.1
  args=$(printf '%s ' "${VLLM_ARGS[@]}")
  [[ "$args" == *' --long-prefill-token-threshold 0 '* ]]
  [[ "$args" == *' --prefill-schedule-interval 8 '* ]]

  parse_launcher_args --unset PREFILL_SCHEDULE_INTERVAL
  load_manager_state
  [[ ! -v PREFILL_SCHEDULE_INTERVAL ]]

  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  load_manager_state
  assert_eq off "$(current_repetition_penalty_label)" "restored penalty without override"
  assert_eq 512 "$LONG_PREFILL_TOKEN_THRESHOLD" "Restored prefill limit without override"
  assert_eq 4 "$PREFILL_SCHEDULE_INTERVAL" "Restored prefill interval without override"
)

(
  unset LONG_PREFILL_TOKEN_THRESHOLD PREFILL_SCHEDULE_INTERVAL
  menu_select() {
    case "$1" in
      "Advanced options")
        assert_eq "Prefill scheduling: 128 tokens / 4 steps" "$3" "Prefill option"
        printf '%s\n' "$3"
        ;;
      "KV precision") printf '%s\n' fp16 ;;
      "Message type") printf '%s\n' text-only ;;
      *) return 1 ;;
    esac
  }
  prompt_default() {
    case "$1" in
      "Concurrent prefill token limit"*) printf '%s\n' 256 ;;
      "Prefill interval"*) printf '%s\n' 8 ;;
      *) printf '%s\n' "$2" ;;
    esac
  }
  advanced_parameter_menu
  assert_eq 256 "$LONG_PREFILL_TOKEN_THRESHOLD" "Edited prefill threshold"
  assert_eq 8 "$PREFILL_SCHEDULE_INTERVAL" "Edited prefill interval"

  unset LONG_PREFILL_TOKEN_THRESHOLD PREFILL_SCHEDULE_INTERVAL
  is_tty() { return 1; }
  prompt_optional() { printf '%s\n' "$2"; }
  edit_speculative_decode_menu() { :; }
  save_manager_state() {
    assert_eq 256 "$LONG_PREFILL_TOKEN_THRESHOLD" "Bulk editor saved prefill threshold"
    assert_eq 8 "$PREFILL_SCHEDULE_INTERVAL" "Bulk editor saved prefill interval"
  }
  edit_runtime_parameters
  assert_eq 256 "$LONG_PREFILL_TOKEN_THRESHOLD" "Bulk editor prefill threshold"
  assert_eq 8 "$PREFILL_SCHEDULE_INTERVAL" "Bulk editor prefill interval"
)

(
  gpu_device_count() { printf '4\n'; }
  assert_eq $'1\n2\n4' "$(list_dp_sizes_for_gpu_count 4)" "DP size options for 4 GPUs"
  assert_eq $'TP1 x PP4\nTP2 x PP2\nTP4 x PP1' \
    "$(list_tp_pp_layout_options 4 1)" "DP1 TP/PP layout options for 4 GPUs"
  assert_eq $'TP1 x PP2\nTP2 x PP1' \
    "$(list_tp_pp_layout_options 4 2)" "DP2 TP/PP layout options for 4 GPUs"
  if list_tp_pp_layout_options 4 3; then
    echo "DP size must divide the selected GPU count" >&2
    exit 1
  fi

  validate_parallel_layout "0,1,2,3" 1 4 1
  validate_parallel_layout "0,1,2,3" 1 2 2
  validate_parallel_layout "0,1,2,3" 2 2 1
  validate_parallel_layout "0,1,2,3" 2 1 2
  validate_parallel_layout "0,1,2,3" 4 1 1
  if validate_parallel_layout "0,1,2,3" 2 2 2 2>/dev/null ||
     validate_parallel_layout "0,1,2,3" 0 2 2 2>/dev/null; then
    echo "invalid DP/TP/PP layout unexpectedly accepted" >&2
    exit 1
  fi
)

(
  gpu_device_count() { printf '4\n'; }
  DP_SIZE=1
  TP_SIZE=4
  PP_SIZE=1
  menu_select() {
    local label=$1 default=$2 joined="" option
    shift 2
    for option in "$@"; do
      joined+="${joined:+|}$option"
    done
    case "$label" in
      "DP size")
        [[ "$default" == DP1 ]] || { echo "DP selector default: $default" >&2; return 1; }
        [[ "$joined" == "DP1|DP2|DP4" ]] || { echo "DP selector options: $joined" >&2; return 1; }
        printf 'DP2\n'
        ;;
      "TP / PP layout")
        [[ "$default" == "TP2 x PP1" ]] || { echo "DP2 TP/PP default: $default" >&2; return 1; }
        [[ "$joined" == "TP1 x PP2|TP2 x PP1" ]] || { echo "DP2 TP/PP options: $joined" >&2; return 1; }
        printf 'TP2 x PP1\n'
        ;;
      *) return 1 ;;
    esac
  }
  confirm_gpu_rank_order() {
    assert_eq "DP2 TP2 x PP1" "DP${DP_SIZE} TP${TP_SIZE} x PP${PP_SIZE}" \
      "confirm rank order sees DP selection"
    return 0
  }
  configure_gpu_parallel_layout "0,1,2,3"
  assert_eq 2 "$DP_SIZE" "interactive DP selection"
  assert_eq 2 "$TP_SIZE" "interactive DP2 TP selection"
  assert_eq 1 "$PP_SIZE" "interactive DP2 PP selection"
  assert_eq "3. GPU/DP/TP/PP:    0,1,2,3 / DP2 TP2 x PP1" \
    "$(GPU_DEVICES=0,1,2,3 main_menu_item_text 3)" "main menu DP layout label"
)

(
  gpu_device_count() { printf '4\n'; }
  MUSE_PARALLEL=tp2pp2
  DP_SIZE=2
  confirm_gpu_rank_order() {
    assert_eq "DP1 TP2 x PP2" "DP${DP_SIZE} TP${TP_SIZE} x PP${PP_SIZE}" \
      "Muse keeps DP1"
    return 0
  }
  configure_gpu_parallel_layout "0,1,2,3"
  assert_eq 1 "$DP_SIZE" "Muse pipeline layout uses DP1"
)

(
  state_dir=$(mktemp -d)
  trap 'rm -rf "$state_dir"' EXIT
  LOG_DIR=$state_dir
  STATE_FILE=$state_dir/start-manager.state
  GPU_DEVICES=0,1,2,3
  DP_SIZE=2
  TP_SIZE=2
  PP_SIZE=1
  save_manager_state
  grep -Fxq 'DP_SIZE=2' "$STATE_FILE"
  unset DP_SIZE TP_SIZE PP_SIZE
  load_manager_state
  assert_eq 2 "$DP_SIZE" "DP restored from manager state"
  assert_eq 2 "$TP_SIZE" "TP restored from manager state"
  assert_eq 1 "$PP_SIZE" "PP restored from manager state"
)

(
  MODEL_DIR=/tmp/test-model
  SERVED_NAME=test-model
  PORT=18000
  GPU_UTIL=0.9
  MAX_MODEL_LEN=4096
  MAX_BATCHED_TOKENS=512
  MODE=fast
  MODEL_FAMILY=qwen
  SPECULATIVE_MODEL=/models/dflash-draft
  GENERATION_CONFIG=auto
  TP_SIZE=2
  PP_SIZE=1
  DP_SIZE=1
  VLLM_ARGS=()
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  ! grep -Fxq -- '--data-parallel-size' <<<"$args"

  DP_SIZE=2
  VLLM_ARGS=()
  build_args 127.0.0.1
  args=$(printf '%s\n' "${VLLM_ARGS[@]}")
  grep -A1 -Fx -- '--data-parallel-size' <<<"$args" | grep -Fxq '2'
)

(
  model_tmp=$(mktemp -d)
  trap 'rm -rf "$model_tmp"' EXIT
  mkdir -p \
    "$model_tmp/plain-nemo" \
    "$model_tmp/Muse-Glimmer-1.5-30B-NVFP4-assistant" \
    "$model_tmp/Qwen3.8-Flash-Next-DFlash2"
  printf '%s\n' '{"model_type":"mistral3","hybrid_layer_pattern":"M-M*E","gdp":{"n_qk_heads":2}}' > "$model_tmp/plain-nemo/config.json"
  printf '%s\n' '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' > "$model_tmp/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json"
  printf '%s\n' '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' > "$model_tmp/Qwen3.8-Flash-Next-DFlash2/config.json"
  assert_eq nemochonk "$(guess_model_family "$model_tmp/plain-nemo")" "NemoChonk config feature detection"
  assert_eq muse_glimmer "$(guess_model_family "$model_tmp/Muse-Glimmer-1.5-30B-NVFP4-assistant")" "Muse DFlash assistant family detection"
  assert_eq qwen4 "$(guess_model_family "$model_tmp/Qwen3.8-Flash-Next-DFlash2")" "Qwen DFlash draft family detection"
)

(
  PROFILE_DIR=$(mktemp -d)
  trap 'rm -rf "$PROFILE_DIR"' EXIT
  translated=$(translate_legacy_profile_relative \
    "4x2080Ti/qwen4-35b-a3b/nvfp4/tp4/dflash2-fp8kv-2x700K-text-image.env")
  assert_eq "qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-2x700K-text-image.env" \
    "$translated" "4x2080Ti legacy alias"
)

(
  state_dir=$(mktemp -d)
  profile_file=$(mktemp)
  trap 'rm -rf "$state_dir"; rm -f "$profile_file"' EXIT
  LOG_DIR=$state_dir
  STATE_FILE=$state_dir/start-manager.state
  printf '%s\n' \
    'MODEL_FAMILY=qwen4_moe' \
    'NCCL_P2P_LEVEL=SYS' > "$profile_file"
  unset NCCL_P2P_LEVEL
  apply_profile_overrides "$profile_file"
  assert_eq SYS "${NCCL_P2P_LEVEL:-}" "profile NCCL P2P level"
  summary=$(profile_summary "$profile_file")
  grep -Eq 'NCCL_P2P_LEVEL[[:space:]]+SYS' <<<"$summary" || {
    echo "profile summary did not include NCCL_P2P_LEVEL=SYS" >&2
    exit 1
  }
  save_manager_state
  grep -Fxq 'NCCL_P2P_LEVEL=SYS' "$STATE_FILE"
  unset NCCL_P2P_LEVEL
  load_manager_state
  assert_eq SYS "${NCCL_P2P_LEVEL:-}" "NCCL P2P level restored from manager state"
  validate_nccl_p2p_level

  NCCL_P2P_LEVEL=BOGUS
  if validate_nccl_p2p_level 2>/dev/null; then
    echo "invalid NCCL_P2P_LEVEL unexpectedly accepted" >&2
    exit 1
  fi

  parse_set_assignment 'NCCL_P2P_LEVEL=' cli
  unset NCCL_P2P_LEVEL
  apply_profile_overrides "$profile_file"
  assert_eq '' "${NCCL_P2P_LEVEL:-}" "empty CLI NCCL P2P override clears profile value"
  validate_nccl_p2p_level
)

(
  unset PROFILE_FILE ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING MAMBA_CACHE_MODE
  unset SPECULATIVE_MODEL SPECULATIVE_CONFIG SPECULATIVE_METHOD SPECULATIVE_TOKENS
  unset DECODE_CONTEXT_PARALLEL_SIZE QWEN4_LOOP QWEN4_PARALLEL
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$tmp/Qwen4-AutoRound" "$tmp/Qwen4-DFlash2"
  printf '%s\n' '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"max_position_embeddings":1048576,"quantization_config":{"quant_method":"compressed-tensors","provider":"auto-round","format":"pack-quantized"}}' \
    > "$tmp/Qwen4-AutoRound/config.json"
  printf '%s\n' '{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}' \
    > "$tmp/Qwen4-DFlash2/config.json"
  MODEL_DIR=$tmp/Qwen4-AutoRound
  HF_HOME=$tmp
  HF_HUB_CACHE=$tmp
  GPU_DEVICES=6,7
  TP_SIZE=2
  PP_SIZE=1
  MODE=fast
  nvidia-smi() {
    if [[ "$*" == *compute_cap* ]]; then
      printf '7.5\n7.5\n'
    else
      printf 'GPU-test\n'
    fi
  }
  recommend_gpu_rank_order() { return 0; }
  PROFILE_FILE="$PROFILE_DIR/qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env"
  apply_profile_overrides "$PROFILE_FILE"
  SPECULATIVE_MODEL=$tmp/Qwen4-DFlash2
  for quant in compressed-tensors humming; do
    set_config_override QUANTIZATION "$quant" cli
    prepare_runtime_defaults
    build_args 127.0.0.1
    args=$(printf '%s\n' "${VLLM_ARGS[@]}")
    grep -A1 -Fx -- '--quantization' <<<"$args" | grep -Fxq "$quant"
    grep -Fxq -- '--enable-hc-sp' <<<"$args"
    grep -A1 -Fx -- '--kv-cache-dtype' <<<"$args" | grep -Fxq fp8
    docker_server_options
    opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
    grep -Fxq 'VLLM_QWEN4_SM75_TUNING=1' <<<"$opts"
  done
  unset 'CONFIG_OVERRIDE_SOURCE[QUANTIZATION]' 'CONFIG_OVERRIDE_UNSET[QUANTIZATION]'
)

(
  unset ALLOW_KV_OVERSUBSCRIPTION
  parse_launcher_args --allow-kv-oversubscription
  assert_eq 1 "${ALLOW_KV_OVERSUBSCRIPTION:-}" "KV oversubscription CLI flag"
  parse_launcher_args --allow-kv-oversubscription=0
  assert_eq 0 "${ALLOW_KV_OVERSUBSCRIPTION:-}" "KV oversubscription explicit value"
  cache_dir=$(mktemp -d)
  profile_file=$(mktemp)
  trap 'rm -rf "$cache_dir"; rm -f "$profile_file"' EXIT
  HF_HOME=$cache_dir/hf
  HF_HUB_CACHE=$cache_dir/hf/hub
  LOG_DIR=$cache_dir/logs
  STATE_FILE=$LOG_DIR/start-manager.state
  unset VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS

  assert_eq 1 "$(normalize_cudagraph_memory_profile_value true)" "graph memory estimate true"
  assert_eq 0 "$(normalize_cudagraph_memory_profile_value off)" "graph memory estimate off"
  if normalize_cudagraph_memory_profile_value sometimes 2>/dev/null; then
    echo "invalid graph memory estimate unexpectedly accepted" >&2
    exit 1
  fi
  assert_eq "on (vLLM default)" "$(current_cudagraph_memory_profile_label)" "graph memory estimate default"
  profile_key_is_allowed VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS

  printf '%s\n' \
    'MODEL_FAMILY=qwen4_moe' \
    'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0' > "$profile_file"
  apply_profile_overrides "$profile_file"
  assert_eq 0 "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" "profile graph memory estimate"
  summary=$(profile_summary "$profile_file")
  grep -Eq 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS[[:space:]]+0' <<<"$summary" || {
    echo "profile summary did not include graph memory estimate" >&2
    exit 1
  }

  docker_runtime_options
  printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}" | grep -Fxq VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS || {
    echo "docker runtime did not forward VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" >&2
    exit 1
  }

  save_manager_state
  grep -Fxq 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0' "$STATE_FILE"
  unset VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
  load_manager_state
  assert_eq 0 "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" "graph memory estimate restored from manager state"

  parse_launcher_args --vllm-memory-profiler-estimate-cudagraphs 0
  assert_eq 0 "$VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" "graph memory estimate CLI flag"
)

(
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  cp "$ROOT/PROJECT_RELEASE.env" "$tmp/PROJECT_RELEASE.env"
  printf '9.9.9-test\n' > "$tmp/VERSION"
  # shellcheck source=/dev/null
  source "$tmp/PROJECT_RELEASE.env"
  assert_eq "9.9.9-test" "$FORK_RELEASE" "release metadata derives version from VERSION"
  assert_eq \
    "vllm-2080ti:9.9.9-test-nemo-vllm0.36.0rc1.dev217" \
    "$NEMO_DOCKER_IMAGE" \
    "Nemo image tag derives from VERSION"
  repo_version=$(tr -d '[:space:]' < "$ROOT/VERSION")
  if [[ "$repo_version" == *-dev* ]]; then
    # On the development branch VERSION is the dev version; README keeps the
    # latest stable release in Stable and links the matching dev version.
    grep -Fq "Stable: [v" "$ROOT/README.md" || {
      echo "README.md does not display a stable version" >&2
      exit 1
    }
    grep -Fq "Dev: [v$repo_version]" "$ROOT/README.md" && grep -Fq "/tree/dev)" "$ROOT/README.md" || {
      echo "README.md does not link the development version v$repo_version to the dev branch" >&2
      exit 1
    }
    grep -Fq "稳定版本：[v" "$ROOT/README.zh-CN.md" || {
      echo "README.zh-CN.md does not display a stable version" >&2
      exit 1
    }
    grep -Fq "开发版：[v$repo_version]" "$ROOT/README.zh-CN.md" && grep -Fq "/tree/dev)" "$ROOT/README.zh-CN.md" || {
      echo "README.zh-CN.md does not link the development version v$repo_version to the dev branch" >&2
      exit 1
    }
  else
    grep -Fq "Stable: [v$repo_version]" "$ROOT/README.md" || {
      echo "README.md does not display the stable version v$repo_version" >&2
      exit 1
    }
    grep -Fq "Dev: [v" "$ROOT/README.md" && grep -Fq "/tree/dev)" "$ROOT/README.md" || {
      echo "README.md does not link the development version to the dev branch" >&2
      exit 1
    }
    grep -Fq "稳定版本：[v$repo_version]" "$ROOT/README.zh-CN.md" || {
      echo "README.zh-CN.md does not display the stable version v$repo_version" >&2
      exit 1
    }
    grep -Fq "开发版：[v" "$ROOT/README.zh-CN.md" && grep -Fq "/tree/dev)" "$ROOT/README.zh-CN.md" || {
      echo "README.zh-CN.md does not link the development version to the dev branch" >&2
      exit 1
    }
  fi
)

(
  unset VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC NCCL_P2P_DISABLE
  unset CUSTOM_ALL_REDUCE_MODE DISABLE_CUSTOM_ALL_REDUCE
  MODEL_DIR=$model_dir
  RUNTIME_ROOT=$model_dir
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  DP_SIZE=1
  MODEL_FAMILY=qwen35
  MODEL_VARIANT=w4a16
  QUANTIZATION=nvfp4
  KV_CACHE_DTYPE=fp8
  nvidia-smi() { printf 'GPU-test\n'; }
  printf '%s\n' '{"model_type":"qwen3_5"}' > "$model_dir/config.json"

  pcie_enabled() {
    docker_server_options
    printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}" |
      grep -Fxq 'VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1'
  }
  pcie_disabled() {
    ! pcie_enabled
  }

  is_on_sm75_gpu_set() { return 0; }
  docker_t10_220k_prefix_cache() { return 1; }
  recommend_gpu_rank_order() { return 0; }
  pcie_enabled || {
    echo "generic SM75 TP2 route did not auto-enable PCIe IPC" >&2
    exit 1
  }
  assert_eq 'FlashInfer PCIe IPC with NCCL fallback' \
    "$(current_custom_all_reduce_label)" \
    "generic PCIe IPC label"

  export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
  docker_server_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0' <<<"$opts" || {
    echo "explicit PCIe IPC disable was not forwarded" >&2
    exit 1
  }
  pcie_disabled || {
    echo "explicit PCIe IPC disable was overridden" >&2
    exit 1
  }
  assert_eq 'NCCL' "$(current_custom_all_reduce_label)" "explicit PCIe IPC off label"
  unset VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC

  NCCL_P2P_DISABLE=1 pcie_disabled || {
    echo "NCCL_P2P_DISABLE=1 must disable auto PCIe IPC" >&2
    exit 1
  }
  unset NCCL_P2P_DISABLE
  CUSTOM_ALL_REDUCE_MODE=off pcie_disabled || {
    echo "CUSTOM_ALL_REDUCE_MODE=off must disable auto PCIe IPC" >&2
    exit 1
  }
  unset CUSTOM_ALL_REDUCE_MODE
  DISABLE_CUSTOM_ALL_REDUCE=1 pcie_disabled || {
    echo "DISABLE_CUSTOM_ALL_REDUCE=1 must disable auto PCIe IPC" >&2
    exit 1
  }
  unset DISABLE_CUSTOM_ALL_REDUCE

  TP_SIZE=1
  PP_SIZE=4
  pcie_disabled || {
    echo "TP1 x PP4 has no TP all-reduce and must not auto-enable PCIe IPC" >&2
    exit 1
  }
  TP_SIZE=2
  PP_SIZE=1

  is_on_sm75_gpu_set() { return 1; }
  pcie_disabled || {
    echo "non-SM75 route must not auto-enable PCIe IPC" >&2
    exit 1
  }
  is_on_sm75_gpu_set() { return 0; }

  recommend_gpu_rank_order() { return 1; }
  pcie_disabled || {
    echo "unverified GPU rank order must not auto-enable PCIe IPC" >&2
    exit 1
  }
  recommend_gpu_rank_order() { return 0; }

  docker_t10_220k_prefix_cache() { return 0; }
  pcie_disabled || {
    echo "Qwen3.8 2x220K prefix-cache exception must keep NCCL" >&2
    exit 1
  }
)

(
  unset VLLM_DFLASH_PREP_SEQ_LENS
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  validate_dflash_prep_seq_lens
  for value in 0 1 2; do
    export VLLM_DFLASH_PREP_SEQ_LENS=$value
    validate_dflash_prep_seq_lens
  done
  for value in 3 -1 true "1 "; do
    export VLLM_DFLASH_PREP_SEQ_LENS="$value"
    if validate_dflash_prep_seq_lens >/dev/null 2>&1; then
      echo "invalid VLLM_DFLASH_PREP_SEQ_LENS=$value unexpectedly accepted" >&2
      exit 1
    fi
  done
  unset VLLM_DFLASH_PREP_SEQ_LENS

  parse_launcher_args --set VLLM_DFLASH_PREP_SEQ_LENS=2
  assert_eq 2 "$VLLM_DFLASH_PREP_SEQ_LENS" "DFlash prefetch --set"
  validate_dflash_prep_seq_lens
  parse_launcher_args --vllm-dflash-prep-seq-lens 1
  assert_eq 1 "$VLLM_DFLASH_PREP_SEQ_LENS" "DFlash prefetch CLI flag"
  validate_dflash_prep_seq_lens

  GPU_DEVICES=0,1
  TP_SIZE=2
  MODEL_DIR=$model_dir
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  nvidia-smi() { printf 'GPU-test\n'; }
  docker_runtime_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_DFLASH_PREP_SEQ_LENS' <<<"$opts" || {
    echo "VLLM_DFLASH_PREP_SEQ_LENS was not forwarded to docker" >&2
    exit 1
  }
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  meta_tmp=$(mktemp -d)
  trap 'rm -rf "$meta_tmp"' EXIT
  mkdir -p "$meta_tmp/model" "$meta_tmp/ct-model" "$meta_tmp/gguf" "$meta_tmp/sidecar"
  printf '%s\n' '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' \
    > "$meta_tmp/model/config.json"
  printf '%s\n' '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"}}' \
    > "$meta_tmp/ct-model/config.json"
  printf '%s\n' '{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"]}' \
    > "$meta_tmp/sidecar/config.json"
  printf '%s\n' '{"quantization":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' \
    > "$meta_tmp/sidecar/hf_quant_config.json"
  python3 - "$meta_tmp/gguf/model-Q4_K_M.gguf" <<'PY_GGUF'
import struct
import sys
path = sys.argv[1]
with open(path, "wb") as stream:
    stream.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, 2))
    for key, value in (
        ("general.architecture", "qwen4_moe"),
        ("general.name", "Mystery Qwen4 MoE"),
    ):
        key_b = key.encode()
        value_b = value.encode()
        stream.write(struct.pack("<Q", len(key_b)) + key_b)
        stream.write(struct.pack("<I", 8))
        stream.write(struct.pack("<Q", len(value_b)) + value_b)
PY_GGUF
  cat > "$meta_tmp/stale.env" <<'ENV'
MODEL_FAMILY=qwen35
MODEL_VARIANT=fp8
QUANTIZATION=fp8
KV_CACHE_DTYPE=fp8
MAX_MODEL_LEN=208000
GPU_UTIL=0.92
MAX_NUM_SEQS=1
MESSAGE_TYPE=text-only
SPECULATIVE_METHOD=none
SPECULATIVE_TOKENS=0
ENV
  nvidia-smi() {
    if [[ "$*" == *compute_cap* ]]; then
      printf '7.5\n7.5\n'
    else
      printf 'GPU-test\n'
    fi
  }
  recommend_gpu_rank_order() { return 0; }
  MODEL_DIR=$meta_tmp/model
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  DP_SIZE=1
  apply_profile_overrides "$meta_tmp/stale.env"
  prepare_runtime_defaults
  assert_eq qwen4_moe "$MODEL_FAMILY" "Checkpoint family wins over stale profile metadata"
  assert_eq modelopt_mixed "$QUANTIZATION" "Checkpoint quantization wins over stale profile metadata"
  assert_eq nvfp4 "$MODEL_VARIANT" "Checkpoint variant derived with quantization"
  # Explicit CLI/environment override still wins over checkpoint detection.
  MODEL_DIR=$meta_tmp/ct-model
  set_config_override QUANTIZATION humming cli
  apply_profile_overrides "$meta_tmp/stale.env"
  prepare_runtime_defaults
  assert_eq humming "$QUANTIZATION" "Explicit quantization override wins"
  unset 'CONFIG_OVERRIDE_SOURCE[QUANTIZATION]' 'CONFIG_OVERRIDE_UNSET[QUANTIZATION]'
  # GGUF metadata provides family/quantization when config.json is absent.
  assert_eq qwen4_moe "$(guess_model_family "$meta_tmp/gguf")" "GGUF metadata family detection"
  assert_eq gguf "$(guess_quantization "$meta_tmp/gguf")" "GGUF file quantization detection"
  # hf_quant_config.json sidecar is used when config.json has no quant block.
  assert_eq modelopt_mixed "$(guess_quantization "$meta_tmp/sidecar")" "hf_quant_config sidecar quantization detection"
  mkdir -p "$meta_tmp/sidecar-ct"
  printf '%s\n' '{"model_type":"qwen3_5"}' \
    > "$meta_tmp/sidecar-ct/config.json"
  printf '%s\n' '{"quantization":{"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"}}' \
    > "$meta_tmp/sidecar-ct/hf_quant_config.json"
  assert_eq nvfp4 "$(guess_model_variant "$meta_tmp/sidecar-ct")" "hf_quant_config sidecar variant detection"
  # An unrecognized explicit quant config must clear stale profile labels and
  # let vLLM auto-detect rather than forwarding a mismatched legacy label.
  mkdir -p "$meta_tmp/unknown"
  printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors","format":"custom-unknown"}}' \
    > "$meta_tmp/unknown/config.json"
  MODEL_DIR=$meta_tmp/unknown
  apply_profile_overrides "$meta_tmp/stale.env"
  prepare_runtime_defaults
  assert_eq qwen4_moe "$MODEL_FAMILY" "Unknown quant config still derives family"
  assert_eq "" "$QUANTIZATION" "Unknown quant config clears stale profile label"
  assert_eq "" "$MODEL_VARIANT" "Unknown quant config clears stale profile variant"
  # Muse NVFP4 runtime selection depends on the derived weight variant, not a
  # specific quantization label.
  unset CONFIG_OVERRIDE_SOURCE CONFIG_OVERRIDE_UNSET
  MODEL_FAMILY=muse_glimmer
  MODEL_VARIANT=nvfp4
  QUANTIZATION=compressed-tensors
  TP_SIZE=2
  PP_SIZE=1
  KV_CACHE_DTYPE=nvfp4
  MUSE_PARALLEL=tp4
  muse_fast_runtime_selected
  muse_nvfp4_flashinfer_selected
)

(
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  cross_tmp=$(mktemp -d)
  trap 'rm -rf "$cross_tmp"' EXIT
  mkdir -p "$cross_tmp/qwen-model" "$cross_tmp/profiles"
  printf '%s\n' '{"model_type":"qwen3_5","architectures":["Qwen3_5ForCausalLM"]}' \
    > "$cross_tmp/qwen-model/config.json"
  cat > "$cross_tmp/profiles/muse.env" <<'ENV'
MODEL_FAMILY=muse_glimmer
MODEL_VARIANT=fp8
QUANTIZATION=compressed-tensors
KV_CACHE_DTYPE=fp8
MAX_MODEL_LEN=131072
GPU_UTIL=0.92
MAX_NUM_SEQS=1
MESSAGE_TYPE=text-only
SPECULATIVE_METHOD=none
SPECULATIVE_TOKENS=0
MUSE_PARALLEL=tp2pp2
MUSE_PP_LAYER_PARTITION=29,23
ENV
  MODEL_DIR=$cross_tmp/qwen-model
  GPU_DEVICES=0,1
  TP_SIZE=2
  PP_SIZE=1
  DP_SIZE=1
  nvidia-smi() {
    if [[ "$*" == *compute_cap* ]]; then
      printf '7.5\n7.5\n'
    else
      printf 'GPU-test\n'
    fi
  }
  recommend_gpu_rank_order() { return 0; }
  apply_profile_overrides "$cross_tmp/profiles/muse.env"
  assert_eq "" "${MUSE_PARALLEL:-}" "cross-family Muse parallel cleared"
  assert_eq "" "${MUSE_PP_LAYER_PARTITION:-}" "cross-family Muse partition cleared"
  assert_eq 131072 "$MAX_MODEL_LEN" "cross-family shared route context applied"
  prepare_runtime_defaults
  assert_eq qwen35 "$MODEL_FAMILY" "cross-family target family preserved"
)

(
  unset VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE VLLM_DFLASH_PREP_SEQ_LENS \
    VLLM_TRITON_NONCAUSAL_SPLITK
  CONFIG_OVERRIDE_SOURCE=()
  CONFIG_OVERRIDE_UNSET=()
  MODEL_FAMILY=muse_glimmer
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env"
  assert_eq 1 "$VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE" "aggressive merge gate profile key"
  assert_eq 1 "$VLLM_DFLASH_PREP_SEQ_LENS" "aggressive DFlash prefetch profile key"
  assert_eq 1 "$VLLM_TRITON_NONCAUSAL_SPLITK" "aggressive split-K profile key"
  assert_eq 350000 "$MAX_MODEL_LEN" "aggressive 350K context"
  validate_dflash_prep_seq_lens
  validate_fastdecode_env_switches
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env"
  assert_eq 1 "$VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE" "aggressive 3x220K merge gate profile key"
  assert_eq 1 "$VLLM_DFLASH_PREP_SEQ_LENS" "aggressive 3x220K DFlash prefetch profile key"
  assert_eq 1 "$VLLM_TRITON_NONCAUSAL_SPLITK" "aggressive 3x220K split-K profile key"
  assert_eq 220000 "$MAX_MODEL_LEN" "aggressive 3x220K context"
  assert_eq 3 "$MAX_NUM_SEQS" "aggressive 3x220K concurrency"
  validate_dflash_prep_seq_lens
  validate_fastdecode_env_switches
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env"
  assert_eq 1 "$VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE" "fast merge gate profile key"
  assert_eq 1 "$VLLM_DFLASH_PREP_SEQ_LENS" "fast DFlash prefetch profile key"
  assert_eq 0 "$VLLM_TRITON_NONCAUSAL_SPLITK" "fast split-K profile key"
  assert_eq 350000 "$MAX_MODEL_LEN" "fast 350K context"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-4x350K-text-image.env"
  assert_eq nvfp4 "$KV_CACHE_DTYPE" "fast 4x350K NVFP4 KV profile"
  assert_eq 4 "$MAX_NUM_SEQS" "fast 4x350K concurrency"
  assert_eq 350000 "$MAX_MODEL_LEN" "fast 4x350K context"
  assert_eq 0 "$VLLM_TRITON_NONCAUSAL_SPLITK" "fast 4x350K split-K off"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env"
  assert_eq nvfp4 "$KV_CACHE_DTYPE" "fast 8x170K NVFP4 KV profile"
  assert_eq 8 "$MAX_NUM_SEQS" "fast 8x170K concurrency"
  assert_eq 170000 "$MAX_MODEL_LEN" "fast 8x170K context"
  assert_eq 0 "$VLLM_TRITON_NONCAUSAL_SPLITK" "fast 8x170K split-K off"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-4x350K-text-image.env"
  assert_eq nvfp4 "$KV_CACHE_DTYPE" "aggressive 4x350K NVFP4 KV profile"
  assert_eq 4 "$MAX_NUM_SEQS" "aggressive 4x350K concurrency"
  assert_eq 350000 "$MAX_MODEL_LEN" "aggressive 4x350K context"
  assert_eq 1 "$VLLM_TRITON_NONCAUSAL_SPLITK" "aggressive 4x350K split-K on"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env"
  assert_eq nvfp4 "$KV_CACHE_DTYPE" "aggressive 8x170K NVFP4 KV profile"
  assert_eq 8 "$MAX_NUM_SEQS" "aggressive 8x170K concurrency"
  assert_eq 170000 "$MAX_MODEL_LEN" "aggressive 8x170K context"
  assert_eq 1 "$VLLM_TRITON_NONCAUSAL_SPLITK" "aggressive 8x170K split-K on"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
  assert_eq 0 "$VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE" "normal Muse profile disables merge gate"
  assert_eq 1 "$VLLM_DFLASH_PREP_SEQ_LENS" "normal Muse profile enables DFlash prefetch"
  assert_eq 0 "$VLLM_TRITON_NONCAUSAL_SPLITK" "normal Muse profile disables split-K"
  assert_eq 400000 "$MAX_MODEL_LEN" "normal Muse profile keeps 400K context"
  apply_profile_overrides "$PROFILE_DIR/muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
  assert_eq "" "${VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE:-}" "quality Muse profile clears merge gate"
  assert_eq "" "${VLLM_DFLASH_PREP_SEQ_LENS:-}" "quality Muse profile clears DFlash prefetch"
  assert_eq "" "${VLLM_TRITON_NONCAUSAL_SPLITK:-}" "quality Muse profile clears split-K"
  assert_eq 400000 "$MAX_MODEL_LEN" "quality Muse profile keeps 400K context"
  for key in VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE VLLM_TRITON_NONCAUSAL_SPLITK; do
    export "$key=2"
    if validate_fastdecode_env_switches >/dev/null 2>&1; then
      echo "invalid $key=2 unexpectedly accepted" >&2
      exit 1
    fi
    unset "$key"
  done
  export VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1 VLLM_TRITON_NONCAUSAL_SPLITK=1 \
    VLLM_DFLASH_PREP_SEQ_LENS=1
  model_dir=$(mktemp -d)
  state_dir=$(mktemp -d)
  trap 'rm -rf "$model_dir" "$state_dir"' EXIT
  LOG_DIR=$state_dir
  STATE_FILE=$state_dir/start-manager.state
  REPETITION_PENALTY=1.1
  save_manager_state
  unset VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE VLLM_TRITON_NONCAUSAL_SPLITK \
    VLLM_DFLASH_PREP_SEQ_LENS REPETITION_PENALTY
  load_manager_state
  assert_eq 1 "${VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE:-}" "fastdecode merge gate persisted"
  assert_eq 1 "${VLLM_TRITON_NONCAUSAL_SPLITK:-}" "fastdecode split-K persisted"
  assert_eq 1 "${VLLM_DFLASH_PREP_SEQ_LENS:-}" "DFlash prefetch persisted"
  assert_eq 1.1 "${REPETITION_PENALTY:-}" "repetition penalty persisted"
  validate_fastdecode_env_switches
  validate_dflash_prep_seq_lens
  GPU_DEVICES=0,1
  TP_SIZE=2
  MODEL_DIR=$model_dir
  HF_HOME=$model_dir
  HF_HUB_CACHE=$model_dir
  nvidia-smi() { printf 'GPU-test\n'; }
  docker_runtime_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  grep -Fxq 'VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE' <<<"$opts" || {
    echo "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE was not forwarded to docker" >&2
    exit 1
  }
  grep -Fxq 'VLLM_TRITON_NONCAUSAL_SPLITK' <<<"$opts" || {
    echo "VLLM_TRITON_NONCAUSAL_SPLITK was not forwarded to docker" >&2
    exit 1
  }
)

(
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  fp=$(python3 "$ROOT/tools/runtime_image.py" fingerprint --root "$ROOT" --family default)
  candidate="vllm-2080ti:0.3.11-dev999-vllm0.34.0"
  fake="$tmp/docker"
  cat >"$fake" <<SH
#!/usr/bin/env bash
if [[ "\$1" == image && "\$2" == ls ]]; then
  printf 'vllm-2080ti\\t0.3.11-dev999-vllm0.34.0\\n'
  exit 0
fi
if [[ "\$1" == image && "\$2" == inspect && "\$3" == --format ]]; then
  if [[ "\$5" == "$candidate" ]]; then
    printf '{"io.github.weicj.vllm.runtime-fingerprint":"$fp"}\\n'
    exit 0
  fi
  exit 1
fi
if [[ "\$1" == image && "\$2" == inspect && "\$3" == "$candidate" ]]; then
  exit 0
fi
echo "Error response from daemon: No such image: \${3:-unknown}" >&2
exit 1
SH
  chmod +x "$fake"
  VLLM_DOCKER_COMMAND=$fake
  REQUESTED_VLLM_DOCKER_IMAGE=""
  DEFAULT_VLLM_DOCKER_IMAGE="vllm-2080ti:0.3.11-dev156-vllm0.34.0"
  MODEL_FAMILY=muse_glimmer
  select_model_runtime_image
  assert_eq "$candidate" "$VLLM_DOCKER_IMAGE" "runtime-compatible image reused when version tag is missing"

  REQUESTED_VLLM_DOCKER_IMAGE="vllm-2080ti:explicit-missing"
  DEFAULT_VLLM_DOCKER_IMAGE="$REQUESTED_VLLM_DOCKER_IMAGE"
  select_model_runtime_image
  assert_eq "$REQUESTED_VLLM_DOCKER_IMAGE" "$VLLM_DOCKER_IMAGE" "explicit image override is not replaced"
)

echo "launcher_profile_schema_ok"
