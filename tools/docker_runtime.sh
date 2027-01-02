#!/usr/bin/env bash
# Shared by build.sh and the host-side launcher.
VLLM_DOCKER_COMMAND=${VLLM_DOCKER_COMMAND:-docker}
if [[ "${VLLM_RUNTIME_BACKEND:-docker}" != docker ]]; then
  printf 'This branch uses Docker. Use a tagged 0.2.x release for native builds.\n' >&2
  exit 1
fi
VLLM_DOCKER_IMAGE=${VLLM_DOCKER_IMAGE:-vllm-2080ti:${FORK_RELEASE}-vllm${DOCKER_VLLM_VERSION}}
_DOCKER_RUNTIME_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST=${DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST:-"$_DOCKER_RUNTIME_SCRIPT_DIR/../docker/sm75/runtime/qwen4/kv_scales/manifest.json"}

docker_sm75_features_enabled() {
  if declare -F sm75_features_enabled >/dev/null 2>&1; then
    sm75_features_enabled
  else
    # Standalone unit-test callers keep the legacy SM75 behavior.
    return 0
  fi
}

docker_runtime_options() {
  local hf_dir hf_hub_dir var
  hf_dir=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
  hf_hub_dir=${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$hf_dir/hub}}
  mkdir -p -- "$hf_dir" "$hf_hub_dir" || return 1
  DOCKER_RUNTIME_OPTIONS=(
    --network host
    --user "$(id -u):$(id -g)"
    --workdir "$MANAGER_ROOT"
    --env "HOME=/tmp"
    --env "HF_HOME=$hf_dir"
    --env "HF_HUB_CACHE=$hf_hub_dir"
  )
  docker_runtime_mount "$hf_dir" || return 1
  if [[ "$hf_hub_dir" != "$hf_dir/"* && "$hf_hub_dir" != "$hf_dir" ]]; then
    docker_runtime_mount "$hf_hub_dir" || return 1
  fi
  for var in HF_ENDPOINT HF_TOKEN HF_HUB_OFFLINE HF_HUB_DOWNLOAD_TIMEOUT \
      HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy \
      PYTHONHASHSEED PYTHONUNBUFFERED CUDA_DEVICE_ORDER; do
    if [[ -v "$var" ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env "$var")
    fi
  done
  # Pass exported vLLM settings by name so credentials are not printed in argv.
  while IFS= read -r var; do
    # Empty exported values are treated as unset by is_exported_env() and
    # skipped here so they cannot shadow a launcher-injected default.
    [[ -n "${!var:-}" ]] || continue
    if ! docker_sm75_features_enabled; then
      case "$var" in
        VLLM_SM75_*|VLLM_QWEN4_*|VLLM_MUSE_*|VLLM_NEMO_*|VLLM_INKLING_*|\
        VLLM_TURBOQUANT_*|VLLM_DFLASH_*|VLLM_KV_CACHE_LAYOUT|\
        VLLM_TRITON_*|\
        VLLM_SWA_*|VLLM_ACTIVATION_*|VLLM_QWEN_AUDIT_*|VLLM_INT8KV_*|\
        VLLM_SPARSE_INDEXER_*|VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC|\
        VLLM_USE_BREAKABLE_CUDAGRAPH)
          continue ;;
      esac
    fi
    case "$var" in
      VLLM_USE_V2_MODEL_RUNNER|VLLM_SM75_SPEC_SYNC_MODE|VLLM_ALLOW_MAMBA_SPEC_FULL_CUDAGRAPH|VLLM_KV_CACHE_LAYOUT|VLLM_DOCKER_*|VLLM_RUNTIME_BACKEND) ;;
      VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC|VLLM_USE_BREAKABLE_CUDAGRAPH|\
      VLLM_SM75_QSA_INDEXER_CUBLAS|VLLM_SM75_QSA_ATTN_CUDA|\
      VLLM_SM75_QSA_INDEXER_DECODE_WMMA|VLLM_QWEN4_SM75_GDN_WARPS)
        DOCKER_RUNTIME_OPTIONS+=(--env "$var=${!var}") ;;
      VLLM_NEMO_FLASHINFER_STAGING_MIB|VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS|VLLM_INKLING_PREFIX_TILE) ;;
      VLLM_*) DOCKER_RUNTIME_OPTIONS+=(--env "$var") ;;
    esac
  done < <(compgen -e)
}

is_exported_env() {
  # An exported empty value is treated as unset so a launcher-injected default
  # can still replace it instead of forwarding e.g. VLLM_*= into int().
  compgen -e -X "!$1" >/dev/null && [[ -n "${!1:-}" ]]
}

docker_runtime_mount() {
  local path=$1 mode=${2:-}
  local source
  [[ "$path" == /* ]] || path="$PWD/$path"
  source=$(realpath -e -- "$path") || return 1
  # Docker parses --mount as CSV, including paths with commas or quotes.
  local option="\"type=bind\",\"source=${source//\"/\"\"}\",\"target=${path//\"/\"\"}\""
  DOCKER_RUNTIME_OPTIONS+=(--mount "${option}${mode:+,$mode}")
}

docker_runtime_configure_qwen4_kv_calibration() {
  local scale_file=${VLLM_SM75_KV_SCALE_FILE:-}
  local calibrate_out=${VLLM_SM75_KV_CALIBRATE_OUT:-}
  if [[ -n "$scale_file" && -n "$calibrate_out" ]]; then
    echo "ERROR: VLLM_SM75_KV_SCALE_FILE and VLLM_SM75_KV_CALIBRATE_OUT are mutually exclusive; run calibration first, then serve with the generated scale file." >&2
    return 1
  fi
  if [[ -n "$scale_file" ]]; then
    if [[ "$scale_file" != /* ]]; then
      echo "ERROR: VLLM_SM75_KV_SCALE_FILE must be an absolute host path, got '$scale_file'." >&2
      return 1
    fi
    if [[ ! -f "$scale_file" ]]; then
      echo "ERROR: VLLM_SM75_KV_SCALE_FILE='$scale_file' does not exist or is not a regular file." >&2
      return 1
    fi
    # The launcher forwards the env var verbatim, so mount the exact host file
    # read-only at the same path inside the container.
    docker_runtime_mount "$scale_file" readonly || return 1
  fi
  if [[ -n "$calibrate_out" ]]; then
    if [[ "$calibrate_out" != /* ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT must be an absolute host path, got '$calibrate_out'." >&2
      return 1
    fi
    local calibrate_pp=${PP_SIZE:-1} calibrate_dp=${DP_SIZE:-1}
    if [[ "$calibrate_pp" != 1 || "$calibrate_dp" != 1 ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT requires PP_SIZE=1 and DP_SIZE=1 (TP-global collection writes one rank-0 file); got DP=$calibrate_dp, PP=$calibrate_pp." >&2
      return 1
    fi
    local calibrate_dir
    calibrate_dir=$(dirname -- "$calibrate_out")
    if [[ -z "$calibrate_dir" || "$calibrate_dir" == "/" ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT must be inside a dedicated directory (not '/')." >&2
      return 1
    fi
    if [[ -e "$calibrate_out" && ! -f "$calibrate_out" ]]; then
      echo "ERROR: VLLM_SM75_KV_CALIBRATE_OUT='$calibrate_out' exists and is not a regular file." >&2
      return 1
    fi
    mkdir -p -- "$calibrate_dir" || return 1
    # The collector writes atomically via tmp+rename, so mount the parent
    # directory read-write rather than a single bind-mounted file.
    docker_runtime_mount "$calibrate_dir" || return 1
  fi
  return 0
}

# Qwen4-family (Qwen4 and Qwen3.8-Flash-Next) FP8 KV routes default to the
# bundled per-layer calibrated dequant scales for the selected checkpoint.
# Scales depend on the checkpoint weights (not on the serving
# route/topology/looped mode), so selection is by model config identity in the
# bundled manifest; an explicit scale file or calibration run still wins, and
# QWEN4_SM75_DEFAULT_KV_SCALES=0 opts out in the launcher.
qwen4_sm75_default_kv_scale_file() {
  # SM75 kernels/scales are suppressed in mainline compatibility mode.
  docker_sm75_features_enabled || return 1
  case "${MODEL_FAMILY:-}" in
    qwen4_moe|qwen4) ;;
    *) return 1 ;;
  esac
  case "${KV_CACHE_DTYPE:-}" in
    fp8|fp8_e4m3) ;;
    *) return 1 ;;
  esac
  [[ "${QWEN4_SM75_DEFAULT_KV_SCALES:-1}" != 0 ]] || return 1
  if [[ -n "${VLLM_SM75_KV_SCALE_FILE:-}" || -n "${VLLM_SM75_KV_CALIBRATE_OUT:-}" ]]; then
    return 1
  fi
  local model_dir=${MODEL_DIR:-}
  [[ -n "$model_dir" && -r "$model_dir/config.json" ]] || return 1
  [[ -r "${DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST:-}" ]] || return 1
  python3 - "$DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST" "$model_dir/config.json" <<'PY_QWEN4_KV_SCALE'
import hashlib
import json
import sys
from pathlib import Path

manifest_path, config_path = sys.argv[1], sys.argv[2]
try:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    config_bytes = Path(config_path).read_bytes()
    config = json.loads(config_bytes)
except (OSError, ValueError):
    raise SystemExit(1)
if not isinstance(manifest, dict) or manifest.get("schema") != "qwen4_kv_scale_manifest_v1":
    raise SystemExit(1)
models = manifest.get("models")
if not isinstance(models, list):
    raise SystemExit(1)
config_sha = hashlib.sha256(config_bytes).hexdigest()
text_config = config.get("text_config") if isinstance(config, dict) else None
if not isinstance(text_config, dict):
    text_config = {}
quant = config.get("quantization_config") if isinstance(config, dict) else None
if not isinstance(quant, dict):
    quant = text_config.get("quantization_config")
if not isinstance(quant, dict):
    quant = {}
quant_method = quant.get("quant_method")
quant_algo = quant.get("quant_algo")
formats = set()
if isinstance(quant.get("format"), str):
    formats.add(quant["format"])
groups = quant.get("config_groups")
if isinstance(groups, dict):
    for group in groups.values():
        if isinstance(group, dict) and isinstance(group.get("format"), str):
            formats.add(group["format"])
model_basename = Path(config_path).parent.name
for entry in models:
    if not isinstance(entry, dict):
        continue
    name = entry.get("file")
    if not isinstance(name, str) or not name or "/" in name or name.startswith("."):
        continue
    if entry.get("config_sha256") == config_sha:
        print(f"/opt/qwen4-kv-scales/{name}")
        raise SystemExit(0)
    if entry.get("model_basename") != model_basename:
        continue
    if entry.get("quant_method") != quant_method:
        continue
    expected_algo = entry.get("quant_algo")
    if expected_algo is not None and expected_algo != quant_algo:
        continue
    expected_formats = entry.get("formats") or []
    if expected_formats and not set(expected_formats) & formats:
        continue
    print(f"/opt/qwen4-kv-scales/{name}")
    raise SystemExit(0)
raise SystemExit(1)
PY_QWEN4_KV_SCALE
}

docker_resolved_kv_cache_layout() {
  local spec_method
  if [[ -n "${VLLM_KV_CACHE_LAYOUT:-}" ]]; then
    printf '%s\n' "$VLLM_KV_CACHE_LAYOUT"
    return 0
  fi

  if [[ "${MODEL_FAMILY:-}" == qwen4_moe || -n "${FLASH_NEXT_ROUTE:-}" ]] &&
     [[ ( "${KV_CACHE_DTYPE:-}" == fp8 || "${KV_CACHE_DTYPE:-}" == fp8_e4m3 ||
          "${KV_CACHE_DTYPE:-}" == nvfp4 ||
          ( "${MODEL_FAMILY:-}" == qwen4_moe && "${DECODE_CONTEXT_PARALLEL_SIZE:-1}" == 2 &&
            ( "${KV_CACHE_DTYPE:-}" == auto || "${KV_CACHE_DTYPE:-}" == float16 ||
              "${KV_CACHE_DTYPE:-}" == fp16 ) ) ) &&
        ( -z "${FLASH_NEXT_ROUTE:-}" || "${PP_SIZE:-1}" == 1 ) ]]; then
    printf 'BLNHC\n'
    return 0
  fi

  spec_method=$(effective_speculative_method)
  if [[ "${MODEL_FAMILY:-}" == inkling2 && "${KV_CACHE_DTYPE:-}" == fp8 ]]; then
    case "$spec_method" in
      dflash|none)
        printf 'LBNHC\n'
        return 0
        ;;
    esac
  fi

  if is_docker_tp4_t10_qwen_profile &&
     [[ "${KV_CACHE_DTYPE:-}" != turboquant_* || "$spec_method" != dflash ]]; then
    # FlashInfer can split layer-contiguous hybrid KV pages.
    printf 'LBNHC\n'
    return 0
  fi

  if [[ "$spec_method" == dflash ]]; then
    if [[ "${MODEL_FAMILY:-}" == qwen35 && "${TP_SIZE:-1}" == 2 &&
          "${PP_SIZE:-1}" == 1 && "${KV_CACHE_DTYPE:-}" == fp8* ]] &&
       is_dflash2_draft "$(effective_speculative_model)"; then
      # FlashInfer can split the hybrid KV pages when layers are contiguous.
      printf 'LBNHC\n'
    else
      printf 'BLHNC\n'
    fi
  fi
}

muse_fast_runtime_selected() {
  # The weight variant is derived from the checkpoint; do not reject a Muse
  # NVFP4 route merely because its quantization label is not modelopt_mixed.
  [[ "${MODEL_FAMILY:-}" == muse_glimmer &&
     "${TP_SIZE:-1}" == 2 && "${PP_SIZE:-1}" == 1 &&
     "${MODEL_VARIANT:-}" == nvfp4 ]] || return 1
  case "${KV_CACHE_DTYPE:-}" in
    fp8|nvfp4) return 0 ;;
    float16)
      [[ "${MESSAGE_TYPE:-}" == text-only && "${MAX_NUM_SEQS:-1}" == 1 &&
         "${MAX_MODEL_LEN:-0}" =~ ^[0-9]+$ && "${MAX_MODEL_LEN:-0}" -le 262144 ]]
      ;;
    *) return 1 ;;
  esac
}

muse_int4_kv_selected() {
  [[ "${MODEL_FAMILY:-}" == muse_glimmer && "${KV_CACHE_DTYPE:-}" == int4_group32_swa_fp16 ]]
}

muse_runtime_options() {
  MUSE_RUNTIME_OPTIONS=()
  docker_sm75_features_enabled || return 0
  if muse_int4_kv_selected &&
     ! is_exported_env VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB; then
    MUSE_RUNTIME_OPTIONS+=(--env "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=$RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB")
  fi
  if muse_fast_runtime_selected; then
    MUSE_RUNTIME_OPTIONS+=(--env SM75_MUSE_TP2=1 --env VLLM_USE_FLASHINFER_SAMPLER=0)
    if [[ "${KV_CACHE_DTYPE:-}" == fp8 || "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then
      MUSE_RUNTIME_OPTIONS+=(--env VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864)
    fi
  elif muse_nvfp4_flashinfer_selected; then
    MUSE_RUNTIME_OPTIONS+=(--env VLLM_USE_FLASHINFER_SAMPLER=0)
  fi
  if muse_nvfp4_flashinfer_selected; then
    MUSE_RUNTIME_OPTIONS+=(--env VLLM_MUSE_NVFP4_FLASHINFER=1)
    if [[ "${MUSE_PARALLEL:-}" == tp2pp2 ]]; then
      MUSE_RUNTIME_OPTIONS+=(--env VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864)
    fi
  fi
  if [[ "${MODEL_FAMILY:-}" == muse_glimmer && "${MUSE_PARALLEL:-}" == tp2pp2 &&
        -n "${MUSE_PP_LAYER_PARTITION:-}" ]]; then
    MUSE_RUNTIME_OPTIONS+=(--env "VLLM_PP_LAYER_PARTITION=$MUSE_PP_LAYER_PARTITION")
  fi
}

qwen4_sm75_env_options() {
  docker_sm75_features_enabled || return 0
  if [[ "${QWEN4_SM75_TUNING:-0}" == 1 ]]; then
    if ! is_exported_env VLLM_QWEN4_SM75_TUNING; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_QWEN4_SM75_TUNING=1)
    fi
    # The environment loop forwards only exported variables.
    if ! is_exported_env VLLM_QWEN4_SM75_GDN_WARPS; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_QWEN4_SM75_GDN_WARPS=2)
    fi
    if ! is_exported_env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32)
    fi
  fi
  if { [[ "${MODEL_FAMILY:-}" == qwen4 ]] ||
       { [[ "${MODEL_FAMILY:-}" == qwen4_moe ]] && [[ "${QWEN4_SM75_TUNING:-0}" == 1 ]]; }; }; then
    # QSA models share the native QSA prefill paths. Qwen4Exp routes
    # (MODEL_FAMILY=qwen4, including Qwen3.8-Flash-Next) never set
    # QWEN4_SM75_TUNING, so gate them on the model family; the runtime guards
    # the kernels by SM75, FP16 dtype and head/shape constraints. Qwen4Moe
    # keeps its tuned-route gate. Inject both flags for a uniform QSA route
    # policy; the indexer cuBLAS gate currently accepts Qwen4Moe only. Keep
    # explicit user overrides, including =0 to fall back to the Triton paths.
    # QWEN4_QSA_PREFILL=0 defaults the route to 0/0; explicit env/--set always wins.
    local qsa_prefill_default=1
    if [[ "${QWEN4_QSA_PREFILL:-auto}" == 0 ]]; then
      qsa_prefill_default=0
    fi
    if ! is_exported_env VLLM_SM75_QSA_INDEXER_CUBLAS; then
      DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_SM75_QSA_INDEXER_CUBLAS=$qsa_prefill_default")
    fi
    if ! is_exported_env VLLM_SM75_QSA_ATTN_CUDA; then
      DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_SM75_QSA_ATTN_CUDA=$qsa_prefill_default")
    fi
  fi
  if [[ "${MODEL_FAMILY:-}" == qwen4_moe ]] &&
     [[ "${QWEN4_SM75_TUNING:-0}" == 1 ]] &&
     [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 1 ]] &&
     ! is_exported_env VLLM_SM75_QSA_INDEXER_DECODE_WMMA; then
    # Launcher Qwen4-specific opt-in; depends on SM75 tuning and explicit
    # env/--set VLLM_* wins.
    DOCKER_RUNTIME_OPTIONS+=(--env VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1)
  fi
  if [[ "${MODEL_FAMILY:-}" == qwen4_moe && "${TP_SIZE:-1}" == 2 ]] &&
     ! is_exported_env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB; then
    # Keep QSA's long-prefill scratch within the headroom of a 16 GiB GPU.
    DOCKER_RUNTIME_OPTIONS+=(--env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32)
  fi
}

muse_nvfp4_parallel_supported() {
  case "${TP_SIZE:-1}:${PP_SIZE:-1}" in
    2:1|4:1) return 0 ;;
    2:2) [[ "${MUSE_PARALLEL:-}" == tp2pp2 ]] ;;
    *) return 1 ;;
  esac
}

muse_nvfp4_flashinfer_selected() {
  [[ "${MODEL_FAMILY:-}" == muse_glimmer && "${MODEL_VARIANT:-}" == nvfp4 &&
     "${KV_CACHE_DTYPE:-}" == nvfp4 ]] &&
    muse_nvfp4_parallel_supported
}

muse_nvfp4_humming_selected() {
  muse_nvfp4_flashinfer_selected ||
    { muse_fast_runtime_selected && [[ "$KV_CACHE_DTYPE" == fp8 ]]; }
}

# FlashInfer PCIe IPC all-reduce is a generic SM75 multi-GPU optimization.
# Keep explicit overrides authoritative, skip non-TP layouts (no TP all-reduce),
# require a validated P2P rank order, and preserve the known Qwen3.8 2x220K
# prefix-cache route that intentionally uses NCCL.
docker_pcie_ipc_auto_eligible() {
  docker_sm75_features_enabled || return 1
  [[ -n "${GPU_DEVICES:-}" &&
     "${NCCL_P2P_DISABLE:-0}" != 1 &&
     "${CUSTOM_ALL_REDUCE_MODE:-}" != off &&
     "${DISABLE_CUSTOM_ALL_REDUCE:-0}" != 1 &&
     ! -v VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC ]] || return 1
  (( ${TP_SIZE:-1} > 1 )) || return 1
  is_on_sm75_gpu_set 2>/dev/null || return 1
  ! docker_t10_220k_prefix_cache 2>/dev/null || return 1
  recommend_gpu_rank_order "${GPU_DEVICES}" "${TP_SIZE}" \
    "${PP_SIZE:-1}" "${DP_SIZE:-1}" >/dev/null 2>&1
}

# Unset means follow the selected family, including after a profile switch.
effective_thinking_history() {
  case "${MODEL_FAMILY:-}" in
    qwen4_moe|muse_glimmer) printf '%s\n' "${THINKING_HISTORY:-off}" ;;
    qwen35|qwen35moe|qwen4|inkling2|deepseek_v41) printf '%s\n' "${THINKING_HISTORY:-native}" ;;
    *) printf '\n' ;;
  esac
}

docker_server_options() {
  local draft file cache_dir gpu_uuids gpu uuid layout
  local -a indices=() uuids=()
  docker_runtime_options || return 1
  muse_runtime_options
  DOCKER_RUNTIME_OPTIONS+=("${MUSE_RUNTIME_OPTIONS[@]}")
  if docker_sm75_features_enabled && [[ "${QWEN_SM75_PREFER_HUMMING:-0}" == 1 ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env VLLM_SM75_PREFER_HUMMING=1)
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == inkling2 ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_INKLING_PREFIX_TILE=$RESOLVED_INKLING_PREFIX_TILE")
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == nemochonk ]]; then
    DOCKER_RUNTIME_OPTIONS+=(
      --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      --env VLLM_NEMO_FLASHINFER_PREFILL=1
      --env "VLLM_NEMO_FLASHINFER_STAGING_MIB=$RESOLVED_NEMO_FLASHINFER_STAGING_MIB"
      --env "VLLM_NEMO_INDEXER_PREFILL_MAX_TOKENS=$RESOLVED_NEMO_INDEXER_PREFILL_MAX_TOKENS"
      --env VLLM_NEMO_FLASHQLA_PREFILL=1
      --env VLLM_USE_BREAKABLE_CUDAGRAPH=1
    )
    if [[ -n "${NEMO_PP_LAYER_PARTITION:-}" ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_PP_LAYER_PARTITION=$NEMO_PP_LAYER_PARTITION")
    fi
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == nemochonk && -n "${NEMO_KV_GPU_MIB:-}" ]]; then
    DOCKER_RUNTIME_OPTIONS+=(
      --env "VLLM_NEMO_KV_GPU_MIB=$NEMO_KV_GPU_MIB"
      --env "VLLM_NEMO_KV_CPU_MIB=$((KV_CACHE_MIB - NEMO_KV_GPU_MIB))"
    )
    if [[ "${PP_SIZE:-1}" == 4 ]]; then
      # Host-backed PP4 can spend several minutes in a multimodal worker RPC
      # while the vision encoder and pinned KV pages are active together.
      DOCKER_RUNTIME_OPTIONS+=(
        --env "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-600}"
      )
    fi
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == nemochonk && "${MESSAGE_TYPE:-}" == text+image ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env VLLM_MAX_IMAGE_PIXELS=262144)
  fi
  local history_policy
  history_policy=$(effective_thinking_history)
  if [[ -n "$history_policy" && "$history_policy" != native ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env "THINKING_HISTORY=$history_policy")
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == qwen4_moe && "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then
    DOCKER_RUNTIME_OPTIONS+=(
      --env VLLM_QWEN4_NVFP4_KV=1
      --env VLLM_USE_V2_MODEL_RUNNER=1
      --env VLLM_USE_FLASHINFER_SAMPLER=0
    )
    # Compact QSA KV is validated on TP2 x PP1 only. TP2 x PP2 uses the
    # generic hybrid planner, which projects each pipeline stage separately.
    if [[ "${PP_SIZE:-1}" == 1 ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_QWEN_AUDIT_COMPACT_KV=1)
    else
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_QWEN_AUDIT_COMPACT_KV=0)
    fi
  fi
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == qwen4_moe && "${QWEN4_PARALLEL:-}" == tp2pp2 &&
        -n "${QWEN4_PP_LAYER_PARTITION:-}" ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_PP_LAYER_PARTITION=$QWEN4_PP_LAYER_PARTITION")
  fi
  if docker_sm75_features_enabled && [[ -n "${FLASH_NEXT_ROUTE:-}" ]]; then
    local compact_kv=1 expandable_segments=True
    if (( ${PP_SIZE:-1} > 1 )); then
      compact_kv=0
      # CUDA graph buffers must be exportable through the custom AR legacy
      # CUDA IPC API. Expandable segments use VMM allocations.
      expandable_segments=False
    fi
    if [[ "$(current_prefix_cache_label)" == enabled ]] ||
       [[ "$FLASH_NEXT_ROUTE" == gguf && ! "${GGUF_QSA_CPU_GIB:-0}" =~ ^0+([.]0+)?$ ]]; then
      compact_kv=0
    fi
    DOCKER_RUNTIME_OPTIONS+=(
      --env VLLM_USE_V2_MODEL_RUNNER=1
      --env VLLM_USE_FLASHINFER_SAMPLER=0
      --env VLLM_WORKER_MULTIPROC_METHOD=spawn
      --env "VLLM_QWEN_AUDIT_COMPACT_KV=$compact_kv"
      --env "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:$expandable_segments"
      --env "VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-${START_TIMEOUT:-900}}"
    )
    if ! is_exported_env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32)
    fi
    if [[ "$FLASH_NEXT_ROUTE" == gguf ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env VLLM_QWEN_AUDIT_COMPACT_Q2=1
        --env VLLM_QWEN_AUDIT_GROUPED_PREFILL=1
        --env VLLM_QWEN_AUDIT_GGUF_FP16_PREFILL=1
        --env VLLM_QWEN_AUDIT_PLE_ROW_CACHE=1)
      docker_runtime_mount "$(dirname -- "$GGUF_FILE")" readonly || return 1
      if [[ "$(dirname -- "$GGUF_MM_PROJ")" != "$(dirname -- "$GGUF_FILE")" ]]; then
        docker_runtime_mount "$GGUF_MM_PROJ" readonly || return 1
      fi
    fi
  fi
  qwen4_sm75_env_options
  if docker_sm75_features_enabled && [[ "${MODEL_FAMILY:-}" == deepseek_v41 ]]; then
    local shard_dir index shard resolved
    shard_dir=$(dirname -- "$GGUF_FILE")
    docker_runtime_mount "$shard_dir" readonly || return 1
    for index in 00001 00002 00003 00004 00005 00006; do
      shard=${GGUF_FILE%-00001-of-00006.gguf}-$index-of-00006.gguf
      resolved=$(realpath -e -- "$shard") || return 1
      if [[ "$resolved" != "$shard_dir/"* ]]; then
        docker_runtime_mount "$resolved" readonly || return 1
      fi
    done
    DOCKER_RUNTIME_OPTIONS+=(--env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1
      --env VLLM_USE_FLASHINFER_SAMPLER=0)
    if [[ -z "${NCCL_P2P_LEVEL:-}" && "${NCCL_P2P_DISABLE:-0}" != 1 ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env NCCL_P2P_LEVEL=PHB)
    fi
  fi
  layout=$(docker_resolved_kv_cache_layout)
  if docker_sm75_features_enabled && [[ -n "$layout" ]]; then
    DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_KV_CACHE_LAYOUT=$layout")
  fi
  if docker_pcie_ipc_auto_eligible; then
    DOCKER_RUNTIME_OPTIONS+=(--env VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1)
  fi
  IFS=, read -r -a indices <<<"$GPU_DEVICES"
  for gpu in "${indices[@]}"; do
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader --id "$gpu") || return 1
    [[ "$uuid" == GPU-* ]] || return 1
    uuids+=("$uuid")
  done
  gpu_uuids=$(IFS=,; printf '%s' "${uuids[*]}")
  DOCKER_RUNTIME_OPTIONS+=(
    --ipc=host --init
    --gpus "\"device=$gpu_uuids\""
    --env "CUDA_VISIBLE_DEVICES=$gpu_uuids"
    --env "HF_ENDPOINT=${HF_ACTIVE_ENDPOINT:-${HF_ENDPOINT:-$HF_OFFICIAL_ENDPOINT}}"
  )
  local cache_root="${LAUNCHER_JIT_CACHE_DIR:-$RUNTIME_ROOT/.cache}"
  cache_dir="$cache_root/vllm-docker-${DOCKER_RUNTIME_IDENTITY##*-}-$DOCKER_VLLM_VERSION"
  mkdir -p -- "$cache_dir" || return 1
  docker_runtime_mount "$cache_dir" || return 1
  DOCKER_RUNTIME_OPTIONS+=(--env "XDG_CACHE_HOME=$cache_dir"
    --env "VLLM_CACHE_ROOT=$cache_dir/vllm"
    --env "FLASHINFER_WORKSPACE_BASE=$cache_dir"
    --env "TORCHINDUCTOR_CACHE_DIR=$cache_dir/torchinductor"
    --env "TRITON_CACHE_DIR=$cache_dir/triton")
  local nccl_var
  for nccl_var in NCCL_P2P_DISABLE NCCL_P2P_LEVEL NCCL_DEBUG NCCL_DEBUG_SUBSYS PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF; do
    if [[ -n "${!nccl_var:-}" ]]; then
      DOCKER_RUNTIME_OPTIONS+=(--env "$nccl_var=${!nccl_var}")
    fi
  done

  docker_runtime_mount "$MODEL_DIR" readonly || return 1
  if [[ "${QWEN4_LOOP:-0}" == 1 ]]; then
    docker_runtime_mount "$QWEN4_LOOP_ADAPTER" readonly || return 1
  fi
  draft=$(effective_speculative_model)
  if [[ -n "$draft" && -d "$draft" && "$draft" != "$MODEL_DIR" ]]; then
    docker_runtime_mount "$draft" readonly || return 1
    if [[ "${MODEL_FAMILY:-}" == deepseek_v41 && "$(effective_speculative_method)" == dspark ]]; then
      local draft_root resolved_draft_file
      draft_root=$(realpath -e -- "$draft") || return 1
      for file in config.json dspark.json dspark.bin; do
        resolved_draft_file=$(realpath -e -- "$draft/$file") || return 1
        if [[ "$resolved_draft_file" != "$draft_root/"* ]]; then
          docker_runtime_mount "$resolved_draft_file" readonly || return 1
        fi
      done
    fi
  fi
  for file in "${CHAT_TEMPLATE_FILE:-}" "${TOOL_PARSER_PLUGIN:-}" "${GENERATION_CONFIG:-}"; do
    if [[ -n "$file" && -e "$file" ]]; then
      docker_runtime_mount "$file" readonly || return 1
    fi
  done
  docker_runtime_configure_qwen4_kv_calibration || return 1
  local qwen4_default_kv_scale=""
  if qwen4_default_kv_scale=$(qwen4_sm75_default_kv_scale_file); then
    DOCKER_RUNTIME_OPTIONS+=(--env "VLLM_SM75_KV_SCALE_FILE=$qwen4_default_kv_scale")
  fi
  if [[ -n "${KV_DISK_CACHE_DIR:-}" ]]; then
    docker_runtime_mount "$KV_DISK_CACHE_DIR" || return 1
  fi
}

docker_check_gpu_peers() {
  local tp=${TP_SIZE:-1} pp=${PP_SIZE:-1} dp=${DP_SIZE:-1} log_file=$1
  ((tp * pp > 1)) || return 0

  if [[ "${NCCL_P2P_DISABLE:-0}" != 1 ]]; then
    echo "Checking GPU peer access for DP${dp} x TP${tp} x PP${pp}..."
    if timeout 180 "$VLLM_DOCKER_COMMAND" run --rm -i "${DOCKER_RUNTIME_OPTIONS[@]}" \
        --entrypoint python3 "$VLLM_DOCKER_IMAGE" - "$tp" "$pp" "$dp" >>"$log_file" 2>&1 <<'PY'
import itertools
import sys

import torch
from vllm.distributed.device_communicators.all_reduce_utils import gpu_p2p_access_check

tp, pp, dp = map(int, sys.argv[1:])
if torch.cuda.device_count() != tp * pp * dp:
    raise RuntimeError("CUDA device count does not match the DP/TP/PP layout")

pairs = []
for replica in range(dp):
    for stage in range(pp):
        first = (replica * pp + stage) * tp
        pairs.extend(itertools.permutations(range(first, first + tp), 2))
        if stage + 1 < pp:
            for rank in range(first, first + tp):
                pairs.extend(((rank, rank + tp), (rank + tp, rank)))

# Reject unsupported links before vLLM fills its CUDA IPC cache for all GPUs.
for check in (torch.cuda.can_device_access_peer, gpu_p2p_access_check):
    failed = [(src, dst) for src, dst in pairs if not check(src, dst)]
    if failed:
        print(f"{check.__name__}: unavailable GPU pairs {failed}", flush=True)
        sys.exit(1)
print("GPU peer access verified for all TP and adjacent PP pairs.", flush=True)
PY
    then
      return 0
    fi
    echo "GPU peer access unavailable or unverified. Using NCCL shared-memory transport." | tee -a "$log_file"
  fi
  # NCCL transport settings apply to the whole container. Disable the IPC
  # collectives as well when any required TP or PP link fails verification.
  DOCKER_RUNTIME_OPTIONS+=(--env NCCL_P2P_DISABLE=1
    --env NCCL_SHM_DISABLE=0
    --env VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0
    --env VLLM_ALLREDUCE_USE_FLASHINFER=0
    --env VLLM_ALLREDUCE_USE_SYMM_MEM=0
    --env VLLM_USE_NCCL_SYMM_MEM=0)
  if [[ " ${VLLM_ARGS[*]} " != *" --disable-custom-all-reduce "* ]]; then
    VLLM_ARGS+=(--disable-custom-all-reduce)
  fi
}

docker_stop_service() {
  local pid_file=$1 container
  container=$(<"${pid_file}.container")
  [[ "$container" =~ ^[0-9a-f]{64}$ ]] || return 1
  if "$VLLM_DOCKER_COMMAND" container inspect "$container" >/dev/null 2>&1; then
    "$VLLM_DOCKER_COMMAND" stop --time 10 "$container" >/dev/null 2>&1 || true
    "$VLLM_DOCKER_COMMAND" rm --force "$container" >/dev/null || return 1
  else
    "$VLLM_DOCKER_COMMAND" info >/dev/null 2>&1 || return 1
  fi
  rm -f -- "$pid_file" "${pid_file}.container"
}
