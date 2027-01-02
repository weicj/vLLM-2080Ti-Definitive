#!/usr/bin/env bash
set -euo pipefail

ROOT=${STABLE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
PROFILE_DIR=${PROFILE_DIR:-"$ROOT/profiles"}

if [[ ! -d "$PROFILE_DIR" ]]; then
  echo "profile directory not found: $PROFILE_DIR" >&2
  exit 2
fi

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

# Checkpoint metadata (MODEL_FAMILY/MODEL_VARIANT/QUANTIZATION) is derived by
# the launcher from MODEL_DIR; ship profiles carry only the context/route
# recipe. Legacy keys stay accepted in allowed_key for local profiles.
required_keys=(
  KV_CACHE_DTYPE
  MAX_MODEL_LEN
  GPU_UTIL
  MAX_NUM_SEQS
  MESSAGE_TYPE
  SPECULATIVE_METHOD
  SPECULATIVE_TOKENS
)

path_family_hint() {
  case "$1" in
    qwen4-35b-a3b/*) echo qwen4_moe ;;
    qwen38-27b/*) echo qwen35 ;;
    qwen36-35b/*) echo qwen35moe ;;
    inkling-2-mini/*) echo inkling2 ;;
    muse15-30b/*) echo muse_glimmer ;;
    nemochonk-nano/*) echo nemochonk ;;
    qwen38-flash-next/*) echo qwen4 ;;
    deepseek-v41-flash-1017/*) echo deepseek_v41 ;;
    gemma31b/*) echo gemma4 ;;
    *) echo "" ;;
  esac
}

path_variant_hint() {
  local path_rel=$1 parts quant_dir
  IFS='/' read -r -a parts <<< "$path_rel"
  quant_dir=${parts[1]:-}
  [[ "${parts[1]:-}" != experimental && "${parts[1]:-}" != quality && "${parts[1]:-}" != fastdecode && "${parts[1]:-}" != normal && "${parts[1]:-}" != fast && "${parts[1]:-}" != aggressive ]] || quant_dir=${parts[2]:-}
  case "${parts[0]}:${quant_dir}" in
    qwen4-35b-a3b:fp8_w8a16) echo fp8 ;;
    qwen4-35b-a3b:nvfp4_w4a16) echo nvfp4 ;;
    qwen4-35b-a3b:int4_w4a16) echo w4a16 ;;
    qwen38-27b:fp8_w8a16) echo fp8 ;;
    qwen38-27b:nvfp4_w4a16) echo nvfp4 ;;
    qwen38-27b:int4_w4a16) echo int4 ;;
    qwen36-35b:fp8_w8a16) echo fp8 ;;
    inkling-2-mini:inkling2) echo official ;;
    muse15-30b:fp8_w8a16) echo fp8 ;;
    muse15-30b:int4_w4a8) echo int4 ;;
    muse15-30b:int8_w8a8) echo int8 ;;
    muse15-30b:nvfp4_w4a16) echo nvfp4 ;;
    nemochonk-nano:mxfp8_mxfp4) echo official ;;
    qwen38-flash-next:gguf_*) echo flash-next-gguf ;;
    qwen38-flash-next:nvfp4_w4a16) echo flash-next-nvfp4 ;;
    deepseek-v41-flash-1017:gguf_*) echo gsq-rco-coder-iq2-xxs ;;
    *) echo "" ;;
  esac
}

profile_family_hint() {
  local file=$1 path_rel=$2 family
  family=$(path_family_hint "$path_rel")
  if [[ -z "$family" && ( "$path_rel" == local/* || "/$path_rel/" == */user/* ) ]]; then
    family=$(read_profile_value "$file" MODEL_FAMILY)
  fi
  printf '%s\n' "$family"
}

profile_variant_hint() {
  local file=$1 path_rel=$2 variant
  variant=$(path_variant_hint "$path_rel")
  if [[ -z "$variant" && ( "$path_rel" == local/* || "/$path_rel/" == */user/* ) ]]; then
    variant=$(read_profile_value "$file" MODEL_VARIANT)
  fi
  printf '%s\n' "$variant"
}

allowed_key() {
  case "$1" in
    VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE|VLLM_DFLASH_PREP_SEQ_LENS|VLLM_TRITON_NONCAUSAL_SPLITK)
      return 0
      ;;
  esac
  case "$1" in
    MODE|EXPERIMENTAL|MODEL_FAMILY|MODEL_VARIANT|QUANTIZATION|KV_CACHE_DTYPE|KV_CACHE_MIB|MUSE_PARALLEL|MUSE_PP_LAYER_PARTITION|QWEN4_PARALLEL|QWEN4_PP_LAYER_PARTITION|NEMO_KV_GPU_MIB|NEMO_PARALLEL|NEMO_PP_LAYER_PARTITION|VLLM_KV_CACHE_LAYOUT|DECODE_CONTEXT_PARALLEL_SIZE|NCCL_P2P_LEVEL|MAX_MODEL_LEN|GPU_UTIL|\
NEMO_FLASHINFER_STAGING_MIB|NEMO_INDEXER_PREFILL_MAX_TOKENS|INKLING_PREFIX_TILE|VLLM_SM75_WINT8_LINEAR|\
MAX_BATCHED_TOKENS|MAX_NUM_SEQS|LONG_PREFILL_TOKEN_THRESHOLD|NO_ASYNC_SCHEDULING|\
MESSAGE_TYPE|MM_PROCESSOR_KWARGS|SKIP_MM_PROFILING|SPECULATIVE_METHOD|SPECULATIVE_MODEL|SPECULATIVE_TOKENS|SPECULATIVE_DRAFT_SAMPLE_METHOD|ENABLE_YARN|QWEN4_LOOP|QWEN4_MOE_TOP_K|QWEN4_MOE_NORM_CALIBRATION|QWEN4_SM75_TUNING|QWEN4_QSA_PREFILL|QWEN4_QSA_INDEXER_DECODE_WMMA|QWEN4_HC_SP|\
SAFETY_DIAGNOSTICS|GRAPH_POLICY|LIVE_METRICS|QWEN4_SM75_DEFAULT_KV_SCALES|VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

total=0
errors=0

expected_profiles=(
  deepseek-v41-flash-1017/experimental/gguf_iq2_xxs/8x16G/tp8/gguf-iq2xxs-nvfp4kv-2x1048K-text-only.env
  inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env
  inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-2x128K-text-image.env
  inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-2x176K-text-only.env
  inkling-2-mini/inkling2/2x16G/tp2/dspark7-fp8kv-1x262K-text-image.env
  inkling-2-mini/inkling2/2x16G/tp2/dspark7-fp8kv-2x200K-text-only.env
  inkling-2-mini/inkling2/2x16G/tp2/nomtp-fp8kv-1x522K-text-image.env
  inkling-2-mini/inkling2/2x16G/tp2/nomtp-fp8kv-2x203K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dflash2-fp8kv-1x870K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dflash2-fp8kv-2x410K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dflash2-fp8kv-3x220K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dflash2-fp8kv-4x140K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dspark7-fp8kv-1x900K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dspark7-fp8kv-2x430K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dspark7-fp8kv-3x270K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/dspark7-fp8kv-4x190K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/nomtp-fp8kv-1x1048K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/nomtp-fp8kv-2x530K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/nomtp-fp8kv-3x320K-text-image.env
  inkling-2-mini/inkling2/2x22G/tp2/nomtp-fp8kv-4x210K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dflash2-fp8kv-1x1048K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dflash2-fp8kv-2x512K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dflash2-fp8kv-4x250K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dspark7-fp8kv-1x1048K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dspark7-fp8kv-2x500K-text-image.env
  inkling-2-mini/inkling2/4x16G/tp4/dspark7-fp8kv-4x250K-text-image.env
  muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env
  muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env
  muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-4x350K-text-image.env
  muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env
  muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env
  muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-4x350K-text-image.env
  muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env
  muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env
  muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env
  muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env
  muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env
  muse15-30b/normal/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env
  muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env
  muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env
  muse15-30b/quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env
  muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env
  muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image-wint8.env
  muse15-30b/quality/int8_w8a8/4x16G/tp2pp2/dflash2-fp8kv-2x500K-text-image.env
  muse15-30b/quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image-wint8.env
  muse15-30b/quality/int8_w8a8/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env
  muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env
  muse15-30b/quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env
  muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env
  muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-8x256K-text-image.env
  nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env
  nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-1x368K-gpu-kv-text-only.env
  nemochonk-nano/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-1x56K-gpu-kv-text-image.env
  nemochonk-nano/mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x210K-gpu-kv-text-only.env
  nemochonk-nano/mxfp8_mxfp4/4x16G/pp4/mtp3-nvfp4kv-pp4-1x72K-gpu-kv-text-image.env
  nemochonk-nano/mxfp8_mxfp4/4x16G/pp4/nomtp-nvfp4kv-pp4-2x180K-gpu-kv-text-only.env
  qwen36-35b/fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x262K-text-only.env
  qwen36-35b/fp8_w8a16/2x22G/tp2/nomtp-fp8kv-1x221K-text-image.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/mtp4-fp16kv-1x148K-text-only.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x186K-text-image.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/mtp4-fp8kv-1x262K-text-only.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x121K-text-image.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/nomtp-fp16kv-1x176K-text-only.env
  qwen38-27b/fp8_w8a16/2x22G/tp2/yarn-fp8kv-1x338K-text-only.env
  qwen38-27b/fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x240K-text-image.env
  qwen38-27b/fp8_w8a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env
  qwen38-27b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x220K-text-only.env
  qwen38-27b/fp8_w8a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env
  qwen38-27b/fp8_w8a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env
  qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env
  qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-tq4nc-2x220K-text-only.env
  qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-tqk8v4-1x196K-text-image.env
  qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-tqk8v4-2x155K-text-only.env
  qwen38-27b/nvfp4_w4a16/2x22G/tp2/dflash-fp8kv-2x176K-text-only.env
  qwen38-27b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x262K-text-image.env
  qwen38-27b/nvfp4_w4a16/2x22G/tp2/mtp4-fp8kv-2x229K-text-only.env
  qwen38-27b/nvfp4_w4a16/2x22G/tp2/mtp4-tq4nc-3x262K-text-only.env
  qwen38-27b/nvfp4_w4a16/2x22G/tp2/yarn-fp8kv-1x524K-text-only.env
  qwen38-27b/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-1x262K-text-only.env
  qwen38-27b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x262K-text-only.env
  qwen38-27b/nvfp4_w4a16/4x16G/tp4/dflash2-tqk8v4-4x220K-text-only.env
  qwen38-27b/nvfp4_w4a16/4x16G/tp4/mtp4-fp16kv-1x262K-text-image.env
  qwen38-27b/nvfp4_w4a16/4x16G/tp4/mtp4-fp8kv-2x262K-text-image.env
  qwen38-flash-next/experimental/gguf_iq1_m_coder/4x16G/tp4/dflash2-fp8kv-3x262K-text-image.env
  qwen38-flash-next/experimental/gguf_ud_q2_0/4x16G/tp4/dflash2-fp8kv-1x262K-text-image.env
  qwen38-flash-next/experimental/nvfp4_w4a16/8x16G/tp8/dflash2-fp8kv-3x240K-text-image.env
  qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x220K-text-image-dcp1.env
  qwen4-35b-a3b/experimental/fp8_w8a16/4x16G/tp4/dspine2-fp8kv-1x131K-text-only.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top16-text-image.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-top4-text-image.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x500K-text-image-loop.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x800K-text-image-dcp1.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x245K-text-image-loop.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x375K-text-image-dcp1.env
  qwen4-35b-a3b/experimental/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-3x220K-text-image-dcp1.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-2x560K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/mtp3-fp8kv-4x280K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x850K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-2x360K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-2x700K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-3x470K-text-image.env
  qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-4x350K-text-image.env
  qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-2x950K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-3x650K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x22G/tp4/dflash2-fp8kv-4x490K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-3x1M-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-4x800K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp2pp2/mtp3-fp8draft-nvfp4kv-8x400K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-2x524K-text-image.env
  qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/dflash2-fp8kv-4x262K-text-image.env
  qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env
)
mapfile -t expected_profiles < <(printf '%s\n' "${expected_profiles[@]}" | sort)

profile_error() {
  local rel=$1
  shift
  echo "ERROR $rel: $*" >&2
  ((errors += 1))
}

while IFS= read -r -d '' file; do
  ((total += 1))
  rel=${file#"$PROFILE_DIR"/}

  # Official profiles follow [<model>/(experimental|quality|fastdecode)/]<quantization>/...
  # or Muse's <model>/<quality|normal|fast|aggressive>/<quantization>/<hardware>/<topology>/<route>.env.
  # Local and Console-saved user profiles are exempt from the official matrix.
  rel_experimental=0
  rel_quality=0
  muse_tier=""
  path_rel=$rel
  if [[ "$rel" != local/* && "/$rel/" != */user/* ]]; then
    IFS='/' read -r -a rel_parts <<< "$rel"
    layout_ok=0
    if (( ${#rel_parts[@]} == 6 )) && [[ "${rel_parts[1]}" == experimental || "${rel_parts[1]}" == quality || "${rel_parts[1]}" == fastdecode || "${rel_parts[1]}" == normal || "${rel_parts[1]}" == fast || "${rel_parts[1]}" == aggressive ]]; then
      rel_category=${rel_parts[1]}
      if [[ "$rel_category" == normal || "$rel_category" == fast || "$rel_category" == aggressive ]]; then
        if [[ "${rel_parts[0]}" != muse15-30b || "${rel_parts[2]}" != int4_w4a8 ]]; then
          profile_error "$rel" "normal/fast/aggressive profile tiers are only supported for muse15-30b/int4_w4a8"
        fi
      elif [[ "${rel_parts[0]}" == muse15-30b && "$rel_category" != quality ]]; then
        profile_error "$rel" "Muse profiles must use muse15-30b/<quality|normal|fast|aggressive>/<quantization>/<hardware>/<topology>/<route>.env"
      fi
      if [[ "${rel_parts[0]}" == muse15-30b ]]; then
        muse_tier=$rel_category
      fi
      if [[ "$rel_category" == experimental ]]; then
        rel_experimental=1
      elif [[ "$rel_category" == quality ]]; then
        rel_quality=1
      fi
      rel_parts=("${rel_parts[0]}" "${rel_parts[2]}" "${rel_parts[3]}" "${rel_parts[4]}" "${rel_parts[5]}")
      path_rel="${rel_parts[0]}/${rel_parts[1]}/${rel_parts[2]}/${rel_parts[3]}/${rel_parts[4]}"
      layout_ok=1
    elif (( ${#rel_parts[@]} == 5 )) && [[ "${rel_parts[1]}" != experimental && "${rel_parts[1]}" != quality && "${rel_parts[1]}" != fastdecode && "${rel_parts[1]}" != normal && "${rel_parts[1]}" != fast && "${rel_parts[1]}" != aggressive ]]; then
      if [[ "${rel_parts[0]}" == muse15-30b ]]; then
        profile_error "$rel" "Muse profiles must use muse15-30b/<quality|normal|fast|aggressive>/<quantization>/<hardware>/<topology>/<route>.env"
      fi
      path_rel=$rel
      layout_ok=1
    else
      profile_error "$rel" "profiles must use <model>/<quantization>/<hardware>/<topology>/<route>.env, <model>/<experimental|quality|fastdecode>/<quantization>/<hardware>/<topology>/<route>.env, or muse15-30b/<quality|normal|fast|aggressive>/<quantization>/<hardware>/<topology>/<route>.env"
    fi
    if (( layout_ok )); then
      rel_model=${rel_parts[0]}
      rel_quant=${rel_parts[1]}
      rel_hardware=${rel_parts[2]}
      rel_topology=${rel_parts[3]}
      case "$rel_model" in
        2x2080Ti|2xT10|4xT10|8xT10|experimental|quality|normal|fast|aggressive)
          profile_error "$rel" "hardware-first or top-level profile directories are not supported"
          ;;
        templates|local|user|"")
          profile_error "$rel" "invalid model profile directory $rel_model"
          ;;
      esac
      case "$rel_quant" in
        ""|fast|normal|aggressive|quality|experimental)
          profile_error "$rel" "quantization directory is missing or invalid"
          ;;
      esac
      case "$rel_hardware" in
        2x22G|4x22G|2x16G|4x16G|8x16G) ;;
        *) profile_error "$rel" "hardware directory must be 2x22G, 4x22G, 2x16G, 4x16G, or 8x16G" ;;
      esac
      case "$rel_topology" in
        tp2|tp4|tp8|tp2pp2|pp4) ;;
        *) profile_error "$rel" "topology directory must be tp2, tp4, tp8, tp2pp2, or pp4" ;;
      esac
    fi
  fi

  invalid_line=$(sed -nE '/^[[:space:]]*($|#)/d; /^[A-Za-z_][A-Za-z0-9_]*=.*/d; =' "$file" | head -n 1)
  if [[ -n "$invalid_line" ]]; then
    profile_error "$rel" "invalid profile syntax: $invalid_line"
  fi

  duplicate_keys=$(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort | uniq -d)
  if [[ -n "$duplicate_keys" ]]; then
    while IFS= read -r key; do
      [[ -n "$key" ]] && profile_error "$rel" "duplicate key $key"
    done <<< "$duplicate_keys"
  fi

  while IFS= read -r key; do
    [[ -n "$key" ]] || continue
    if ! allowed_key "$key"; then
      profile_error "$rel" "$key is not part of the route-profile schema"
    fi
  done < <(sed -nE 's/^([A-Za-z_][A-Za-z0-9_]*)=.*/\1/p' "$file" | sort -u)

  for key in "${required_keys[@]}"; do
    value=$(read_profile_value "$file" "$key")
    if [[ -z "$value" ]]; then
      profile_error "$rel" "$key is required and must not be empty"
    fi
  done

  mode=$(read_profile_value "$file" MODE)
  if [[ -n "$mode" && "$mode" != safe && "$mode" != normal && "$mode" != fast && "$mode" != aggressive ]]; then
    profile_error "$rel" "MODE may be omitted or set to safe/normal/fast/aggressive, got $mode"
  fi

  experimental=$(read_profile_value "$file" EXPERIMENTAL)
  if [[ -n "$experimental" && "$experimental" != 0 && "$experimental" != 1 ]]; then
    profile_error "$rel" "EXPERIMENTAL must be 0 or 1 when present"
  fi
  if [[ "$rel" != local/* && "/$rel/" != */user/* ]]; then
    if (( rel_experimental )) && [[ "$experimental" != 1 ]]; then
      profile_error "$rel" "profiles under <model>/experimental/ must set EXPERIMENTAL=1"
    elif (( ! rel_experimental )) && [[ "$experimental" == 1 ]]; then
      profile_error "$rel" "profiles with EXPERIMENTAL=1 must be placed under <model>/experimental/"
    fi
  fi

  kv=$(read_profile_value "$file" KV_CACHE_DTYPE)
  case "$kv" in
    float16|fp8|int4_group32_swa_fp16|fp8_ds_mla|nvfp4|nvfp4_ds_mla|turboquant_4bit_nc|turboquant_k8v4) ;;
    auto|default|"")
      profile_error "$rel" "KV_CACHE_DTYPE must explicitly name the stored KV precision"
      ;;
    *)
      profile_error "$rel" "unsupported KV_CACHE_DTYPE=$kv"
      ;;
  esac
  if (( rel_quality )); then
    case "$(profile_family_hint "$file" "$path_rel")" in
      qwen4_moe)
        [[ "$kv" == float16 ]] || profile_error "$rel" "Qwen4 quality profiles require KV_CACHE_DTYPE=float16"
        ;;
      muse_glimmer)
        # Muse quality/ is the all-off baseline tier for every Muse
        # quantization, so its profiles may use any supported KV precision.
        ;;
      *)
        profile_error "$rel" "quality profiles are not supported for this model family"
        ;;
    esac
  fi

  layout=$(read_profile_value "$file" VLLM_KV_CACHE_LAYOUT)
  case "$layout" in
    ""|LBHNC|LBNHC|LHBNC|BLHNC|BLNHC|BHLNC) ;;
    *) profile_error "$rel" "unsupported VLLM_KV_CACHE_LAYOUT=$layout" ;;
  esac

  nccl_p2p=$(read_profile_value "$file" NCCL_P2P_LEVEL)
  case "$nccl_p2p" in
    ""|LOC|NVL|PIX|PXB|PHB|NODE|SYS) ;;
    *) profile_error "$rel" "unsupported NCCL_P2P_LEVEL=$nccl_p2p" ;;
  esac
  if [[ "$path_rel" == qwen4-35b-a3b/*/4x22G/* && "$nccl_p2p" != SYS ]]; then
    profile_error "$rel" "4x22G profiles require NCCL_P2P_LEVEL=SYS"
  fi

  draft_sampling=$(read_profile_value "$file" SPECULATIVE_DRAFT_SAMPLE_METHOD)
  case "$draft_sampling" in
    ""|greedy|probabilistic) ;;
    *) profile_error "$rel" "unsupported SPECULATIVE_DRAFT_SAMPLE_METHOD=$draft_sampling" ;;
  esac

  qsa_prefill=$(read_profile_value "$file" QWEN4_QSA_PREFILL)
  case "$qsa_prefill" in
    ""|auto|0|1) ;;
    *) profile_error "$rel" "unsupported QWEN4_QSA_PREFILL=$qsa_prefill" ;;
  esac
  qsa_decode_wmma=$(read_profile_value "$file" QWEN4_QSA_INDEXER_DECODE_WMMA)
  case "$qsa_decode_wmma" in
    ""|0) ;;
    1)
      [[ "$(profile_family_hint "$file" "$path_rel")" == qwen4_moe ]] ||
        profile_error "$rel" "QWEN4_QSA_INDEXER_DECODE_WMMA=1 requires MODEL_FAMILY=qwen4_moe"
      ;;
    *) profile_error "$rel" "unsupported QWEN4_QSA_INDEXER_DECODE_WMMA=$qsa_decode_wmma" ;;
  esac

  top_k=$(read_profile_value "$file" QWEN4_MOE_TOP_K)
  calibration=$(read_profile_value "$file" QWEN4_MOE_NORM_CALIBRATION)
  if [[ -n "$top_k" || -n "$calibration" ]]; then
    if [[ "$(profile_family_hint "$file" "$path_rel")" != qwen4_moe ||
          ! "$top_k" =~ ^[1-9][0-9]*$ || ! "$calibration" =~ ^(none|token_alpha)$ ]]; then
      profile_error "$rel" "Qwen4 routing requires qwen4_moe, a positive expert count and calibration of none or token_alpha"
    fi
  fi

  for key in MAX_MODEL_LEN MAX_NUM_SEQS; do
    value=$(read_profile_value "$file" "$key")
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
      profile_error "$rel" "$key must be a positive integer"
    fi
  done
  skip_mm_profiling=$(read_profile_value "$file" SKIP_MM_PROFILING)
  if [[ -n "$skip_mm_profiling" && ! "$skip_mm_profiling" =~ ^[01]$ ]]; then
    profile_error "$rel" "SKIP_MM_PROFILING must be 0 or 1"
  fi
  kv_mib=$(read_profile_value "$file" KV_CACHE_MIB)
  if [[ -n "$kv_mib" && ! "$kv_mib" =~ ^[1-9][0-9]*$ ]]; then
    profile_error "$rel" "KV_CACHE_MIB must be a positive integer when present"
  fi
  for key in NEMO_FLASHINFER_STAGING_MIB NEMO_INDEXER_PREFILL_MAX_TOKENS; do
    value=$(read_profile_value "$file" "$key")
    if [[ -n "$value" && ( ! "$value" =~ ^[1-9][0-9]*$ ||
          "$(profile_family_hint "$file" "$path_rel")" != nemochonk ) ]]; then
      profile_error "$rel" "$key requires a positive integer on a NemoChonk profile"
    fi
  done
  inkling_prefix_tile=$(read_profile_value "$file" INKLING_PREFIX_TILE)
  if [[ -n "$inkling_prefix_tile" && ( ! "$inkling_prefix_tile" =~ ^[1-9][0-9]*$ ||
        "$(profile_family_hint "$file" "$path_rel")" != inkling2 ) ]]; then
    profile_error "$rel" "INKLING_PREFIX_TILE requires a positive integer on an Inkling2 profile"
  fi
  muse_parallel=$(read_profile_value "$file" MUSE_PARALLEL)
  if [[ -n "$muse_parallel" && ( "$muse_parallel" != tp2pp2 ||
        "$(profile_family_hint "$file" "$path_rel")" != muse_glimmer ) ]]; then
    profile_error "$rel" "MUSE_PARALLEL must be tp2pp2 for Muse-Glimmer"
  fi
  muse_partition=$(read_profile_value "$file" MUSE_PP_LAYER_PARTITION)
  if [[ -n "$muse_partition" ]]; then
    if [[ "$muse_parallel" != tp2pp2 || ! "$muse_partition" =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]] ||
       (( BASH_REMATCH[1] + BASH_REMATCH[2] != 52 )); then
      profile_error "$rel" "MUSE_PP_LAYER_PARTITION requires two positive layer counts totaling 52 on Muse TP2 x PP2"
    fi
  fi
  case "$path_rel" in
    muse15-30b/*/4x16G/tp2pp2/*)
      [[ "$muse_parallel" == tp2pp2 ]] || profile_error "$rel" "the tp2pp2 directory requires MUSE_PARALLEL=tp2pp2"
      ;;
    muse15-30b/*/4x16G/tp4/*)
      [[ -z "$muse_parallel" ]] || profile_error "$rel" "the tp4 directory uses the four-GPU TP layout"
      ;;
  esac
  qwen4_parallel=$(read_profile_value "$file" QWEN4_PARALLEL)
  qwen4_partition=$(read_profile_value "$file" QWEN4_PP_LAYER_PARTITION)
  if [[ -n "$qwen4_parallel" && ( "$qwen4_parallel" != tp2pp2 ||
        "$(profile_family_hint "$file" "$path_rel")" != qwen4_moe ) ]]; then
    profile_error "$rel" "QWEN4_PARALLEL must be tp2pp2 for Qwen4 MoE"
  fi
  if [[ -n "$qwen4_partition" ]]; then
    if [[ "$qwen4_parallel" != tp2pp2 || ! "$qwen4_partition" =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]] ||
       (( BASH_REMATCH[1] + BASH_REMATCH[2] != 40 )); then
      profile_error "$rel" "QWEN4_PP_LAYER_PARTITION requires two positive layer counts totaling 40 on Qwen4 TP2 x PP2"
    fi
  fi
  case "$path_rel" in
    qwen4-35b-a3b/*/4x16G/tp2pp2/*)
      [[ "$qwen4_parallel" == tp2pp2 ]] || profile_error "$rel" "the tp2pp2 directory requires QWEN4_PARALLEL=tp2pp2"
      [[ -n "$qwen4_partition" ]] || profile_error "$rel" "Qwen4 TP2 x PP2 profiles require QWEN4_PP_LAYER_PARTITION"
      spec_method=$(read_profile_value "$file" SPECULATIVE_METHOD)
      spec_model=$(read_profile_value "$file" SPECULATIVE_MODEL)
      case "$spec_method" in
        mtp)
          if [[ "$(profile_variant_hint "$file" "$path_rel")" == nvfp4 ]]; then
            [[ -n "$spec_model" ]] ||
              profile_error "$rel" "Qwen4 NVFP4 TP2 x PP2 MTP profiles require a separate MTP draft model"
          fi
          ;;
        dflash)
          [[ "$(read_profile_value "$file" SPECULATIVE_TOKENS)" == 7 ]] ||
            profile_error "$rel" "Qwen4 TP2 x PP2 DFlash2 profiles require SPECULATIVE_TOKENS=7"
          case "$qwen4_partition" in
            20,20|21,19|22,18|23,17) ;;
            *)
              profile_error "$rel" "Qwen4 TP2 x PP2 DFlash2 profiles require QWEN4_PP_LAYER_PARTITION in 20,20|21,19|22,18|23,17"
              ;;
          esac
          [[ -n "$spec_model" && "${spec_model,,}" == *dflash2* ]] ||
            profile_error "$rel" "Qwen4 TP2 x PP2 DFlash2 profiles require a DFlash2 draft via SPECULATIVE_MODEL"
          ;;
        *)
          profile_error "$rel" "Qwen4 TP2 x PP2 profiles require MTP or DFlash2 decoding"
          ;;
      esac
      ;;
    qwen4-35b-a3b/*/4x16G/tp4/*)
      [[ -z "$qwen4_parallel" && -z "$qwen4_partition" ]] ||
        profile_error "$rel" "the tp4 directory uses TP4 x PP1 without Qwen4 TP2 x PP2 fields"
      if [[ "$experimental" != 1 ]]; then
        if (( rel_quality )); then
          quality_dcp=$(read_profile_value "$file" DECODE_CONTEXT_PARALLEL_SIZE)
          [[ "$quality_dcp" == 2 ]] ||
            profile_error "$rel" "Qwen4 quality TP4 profiles require DECODE_CONTEXT_PARALLEL_SIZE=2"
        else
          [[ "$(read_profile_value "$file" DECODE_CONTEXT_PARALLEL_SIZE)" == 2 ]] ||
            profile_error "$rel" "Qwen4 TP4 4xT10 profiles require DECODE_CONTEXT_PARALLEL_SIZE=2"
        fi
        [[ "$(read_profile_value "$file" SPECULATIVE_METHOD)" == dflash &&
           "$(read_profile_value "$file" SPECULATIVE_TOKENS)" == 7 ]] ||
          profile_error "$rel" "Qwen4 TP4 4xT10 profiles require DFlash2 with seven draft tokens"
      fi
      ;;
    qwen4-35b-a3b/*/4x22G/tp4/*)
      [[ -z "$qwen4_parallel" && -z "$qwen4_partition" ]] ||
        profile_error "$rel" "the tp4 directory uses TP4 x PP1 without Qwen4 TP2 x PP2 fields"
      [[ "$(read_profile_value "$file" DECODE_CONTEXT_PARALLEL_SIZE)" == 2 ]] ||
        profile_error "$rel" "Qwen4 TP4 4x22G profiles require DECODE_CONTEXT_PARALLEL_SIZE=2"
      [[ "$(read_profile_value "$file" SPECULATIVE_METHOD)" == dflash &&
         "$(read_profile_value "$file" SPECULATIVE_TOKENS)" == 7 ]] ||
        profile_error "$rel" "Qwen4 TP4 4x22G profiles require DFlash2 with seven draft tokens"
      ;;
    qwen4-35b-a3b/*/4x16G/*)
      profile_error "$rel" "Qwen4 4xT10 profiles must be placed under tp2pp2/ or tp4/"
      ;;
  esac
  nemo_partition=$(read_profile_value "$file" NEMO_PP_LAYER_PARTITION)
  if [[ -n "$nemo_partition" ]]; then
    if [[ "$(profile_family_hint "$file" "$path_rel")" != nemochonk ||
          "$(read_profile_value "$file" NEMO_PARALLEL)" != pp4 ||
          ! "$nemo_partition" =~ ^[1-9][0-9]?(,[1-9][0-9]?){3}$ ]]; then
      profile_error "$rel" "NEMO_PP_LAYER_PARTITION requires four positive NemoChonk PP4 layer counts"
    else
      IFS=, read -r -a nemo_layers <<< "$nemo_partition"
      nemo_total=0
      for count in "${nemo_layers[@]}"; do
        nemo_total=$((nemo_total + count))
      done
      if (( nemo_total != 40 )); then
        profile_error "$rel" "NEMO_PP_LAYER_PARTITION must cover all 40 decoder blocks"
      fi
    fi
  fi
  flash_next_profile=0
  case "$path_rel" in
    qwen38-flash-next/*) flash_next_profile=1 ;;
  esac
  if ((flash_next_profile)) && [[ -z "$kv_mib" ]]; then
    profile_error "$rel" "Flash Next profiles require KV_CACHE_MIB"
  fi

  max_batched_tokens=$(read_profile_value "$file" MAX_BATCHED_TOKENS)
  if [[ -n "$max_batched_tokens" && ! "$max_batched_tokens" =~ ^[1-9][0-9]*$ ]]; then
    profile_error "$rel" "MAX_BATCHED_TOKENS must be a positive integer when present"
  fi

  prefill_threshold=$(read_profile_value "$file" LONG_PREFILL_TOKEN_THRESHOLD)
  if [[ -n "$prefill_threshold" && ! "$prefill_threshold" =~ ^(0|[1-9][0-9]*)$ ]]; then
    profile_error "$rel" "LONG_PREFILL_TOKEN_THRESHOLD must be a nonnegative integer when present"
  fi

  no_async_scheduling=$(read_profile_value "$file" NO_ASYNC_SCHEDULING)
  if [[ -n "$no_async_scheduling" && "$no_async_scheduling" != 0 && "$no_async_scheduling" != 1 ]]; then
    profile_error "$rel" "NO_ASYNC_SCHEDULING must be 0 or 1 when present"
  fi

  wint8_linear=$(read_profile_value "$file" VLLM_SM75_WINT8_LINEAR)
  case "$wint8_linear" in
    ""|auto|force|off) ;;
    *) profile_error "$rel" "unsupported VLLM_SM75_WINT8_LINEAR=$wint8_linear" ;;
  esac

  muse_merge_gate=$(read_profile_value "$file" VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE)
  case "$muse_merge_gate" in
    ""|0|1) ;;
    *) profile_error "$rel" "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE must be 0 or 1 when present" ;;
  esac
  if [[ -n "$muse_merge_gate" && "$(profile_family_hint "$file" "$path_rel")" != muse_glimmer ]]; then
    profile_error "$rel" "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE requires a Muse-Glimmer profile"
  fi
  splitk=$(read_profile_value "$file" VLLM_TRITON_NONCAUSAL_SPLITK)
  case "$splitk" in
    ""|0|1) ;;
    *) profile_error "$rel" "VLLM_TRITON_NONCAUSAL_SPLITK must be 0 or 1 when present" ;;
  esac
  dflash_prep=$(read_profile_value "$file" VLLM_DFLASH_PREP_SEQ_LENS)
  case "$dflash_prep" in
    ""|0|1|2) ;;
    *) profile_error "$rel" "VLLM_DFLASH_PREP_SEQ_LENS must be 0, 1, or 2 when present" ;;
  esac
  if [[ "$muse_tier" == quality ]]; then
    [[ "${muse_merge_gate:-0}" == 0 && "${dflash_prep:-0}" == 0 && "${splitk:-0}" == 0 ]] ||
      profile_error "$rel" "quality Muse profiles must keep all three tuning switches off"
  elif [[ "$muse_tier" == normal ]]; then
    [[ "${muse_merge_gate:-0}" == 0 && "${dflash_prep:-}" == 1 && "${splitk:-0}" == 0 ]] ||
      profile_error "$rel" "normal Muse profiles must enable only VLLM_DFLASH_PREP_SEQ_LENS=1"
  elif [[ "$muse_tier" == fast ]]; then
    [[ "${muse_merge_gate:-}" == 1 && "${dflash_prep:-}" == 1 && "${splitk:-0}" == 0 ]] ||
      profile_error "$rel" "fast Muse profiles require merge gate and plan-ahead with split-K off"
  elif [[ "$muse_tier" == aggressive ]]; then
    [[ "${muse_merge_gate:-}" == 1 && "${dflash_prep:-}" == 1 && "${splitk:-}" == 1 ]] ||
      profile_error "$rel" "aggressive Muse profiles require all three tuning switches on"
  fi

  gpu_util=$(read_profile_value "$file" GPU_UTIL)
  if ! awk -v value="$gpu_util" 'BEGIN { exit !(value ~ /^0([.][0-9]+)?$/ && value > 0 && value < 1) }'; then
    profile_error "$rel" "GPU_UTIL must be greater than 0 and lower than 1"
  fi

  message_type=$(read_profile_value "$file" MESSAGE_TYPE)
  case "$message_type" in
    text-only|text+image) ;;
    *) profile_error "$rel" "MESSAGE_TYPE must be text-only or text+image" ;;
  esac

  speculative_method=$(read_profile_value "$file" SPECULATIVE_METHOD)
  speculative_tokens=$(read_profile_value "$file" SPECULATIVE_TOKENS)
  if ((flash_next_profile)) && [[ "$PROFILE_DIR" == "$ROOT/profiles" &&
    ( "$speculative_method" != dflash || "$speculative_tokens" != 7 ) ]]; then
    profile_error "$rel" "Flash Next profiles require DFlash2 with seven draft tokens"
  fi
  loop=$(read_profile_value "$file" QWEN4_LOOP)
  case "$loop" in
    ""|0) ;;
    1)
      # Official profiles must point at a supported looped route. Saved user
      # profiles live under <family>/user/ and are validated by value instead.
      if [[ "$rel" != local/* && "/$rel/" != */user/* ]]; then
        case "$path_rel" in
          qwen4-35b-a3b/int4_w4a16/2x16G/tp2/*|qwen4-35b-a3b/nvfp4_w4a16/4x16G/tp4/*|\
          qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/*)
            ;;
          *) profile_error "$rel" "Looped Qwen4 requires a T10 INT4, NVFP4 or FP8 route" ;;
        esac
      fi
      if [[ "$(profile_family_hint "$file" "$path_rel")" != qwen4_moe ||
            "$(read_profile_value "$file" KV_CACHE_DTYPE)" != fp8 ||
            "$message_type" != text+image ||
            "$speculative_method" != dflash || "$speculative_tokens" != 7 ]]; then
        profile_error "$rel" "Looped Qwen4 requires FP8 KV, text+image and DFlash2 with seven draft tokens"
      fi
      context=$(read_profile_value "$file" MAX_MODEL_LEN)
      if [[ "$context" =~ ^[0-9]+$ ]] && (( context < 150000 )); then
        profile_error "$rel" "Looped Qwen4 requires at least 150000 tokens per request"
      fi
      ;;
    *) profile_error "$rel" "QWEN4_LOOP must be 0 or 1 when present" ;;
  esac
  profile_name=${rel##*/}
  if [[ "$profile_name" =~ mtp([0-9]+)- ]]; then
    mtp_label=${BASH_REMATCH[1]}
    if [[ "$speculative_tokens" != "$mtp_label" ]]; then
      profile_error "$rel" "filename MTP token count does not match SPECULATIVE_TOKENS=$speculative_tokens"
    fi
  fi
  if [[ "$profile_name" == nomtp-* && "$speculative_method" != none ]]; then
    profile_error "$rel" "nomtp filename requires SPECULATIVE_METHOD=none"
  fi
  if [[ -n "$(read_profile_value "$file" NEMO_KV_GPU_MIB)" && "$experimental" != 1 ]]; then
    profile_error "$rel" "NemoChonk host KV requires EXPERIMENTAL=1"
  fi

  if [[ "$profile_name" == dflash* && "$speculative_method" != dflash ]]; then
    profile_error "$rel" "dflash filename requires SPECULATIVE_METHOD=dflash"
  fi
  if [[ "$profile_name" == dspine2-* ]]; then
    dspine_context=$(read_profile_value "$file" MAX_MODEL_LEN)
    if [[ ! "$dspine_context" =~ ^[1-9][0-9]*$ ]] || (( dspine_context > 131072 )); then
      profile_error "$rel" "DSpine2 context must be at most 131072"
    fi
    if [[ "$speculative_method" != dflash || "$speculative_tokens" != 7 ]]; then
      profile_error "$rel" "DSpine2 filename requires SPECULATIVE_METHOD=dflash and SPECULATIVE_TOKENS=7"
    fi
    if [[ "$(profile_family_hint "$file" "$path_rel")" != qwen4_moe ||
          "$kv" != fp8 ||
          "$(read_profile_value "$file" MAX_NUM_SEQS)" != 1 ||
          "$message_type" != text-only ]]; then
      profile_error "$rel" "DSpine2 requires a Qwen4 MoE route, FP8 KV, one sequence and text-only"
    fi
  fi
  if [[ "$profile_name" =~ ^dspark([1-9][0-9]*)- ]]; then
    if [[ "$speculative_method" != dspark || "$speculative_tokens" != "${BASH_REMATCH[1]}" ]]; then
      profile_error "$rel" "DSpark filename must match SPECULATIVE_METHOD and SPECULATIVE_TOKENS"
    fi
  fi
  if [[ "$profile_name" =~ -([1-9][0-9]*)x[0-9]+[kK]- ]]; then
    expected_seqs=${BASH_REMATCH[1]}
    [[ "$expected_seqs" == "$(read_profile_value "$file" MAX_NUM_SEQS)" ]] || \
      profile_error "$rel" "filename concurrency does not match MAX_NUM_SEQS"
  fi
  if [[ "$profile_name" =~ -[1-9][0-9]*x([1-9][0-9]*)[kK]- ]]; then
    actual_context=$(read_profile_value "$file" MAX_MODEL_LEN)
    # Context labels are decimal thousands; uppercase K is canonical.
    expected_context=$((10#${BASH_REMATCH[1]}))
    actual_context_k=$((actual_context / 1000))
    context_ok=$(( actual_context_k == expected_context ))
    (( context_ok )) || \
      profile_error "$rel" "filename context does not match MAX_MODEL_LEN"
  fi
  case "$profile_name" in
    *fp16kv-*) [[ "$kv" == float16 ]] || profile_error "$rel" "fp16kv filename requires KV_CACHE_DTYPE=float16" ;;
    *nvfp4kv-*) [[ "$kv" == nvfp4 || "$kv" == nvfp4_ds_mla ]] || profile_error "$rel" "nvfp4kv filename requires KV_CACHE_DTYPE=nvfp4 or nvfp4_ds_mla" ;;
    *fp8kv-*) [[ "$kv" == fp8 || "$kv" == fp8_ds_mla ]] || profile_error "$rel" "fp8kv filename requires FP8 KV" ;;
    *tq4nc-*) [[ "$kv" == turboquant_4bit_nc ]] || profile_error "$rel" "tq4nc filename requires KV_CACHE_DTYPE=turboquant_4bit_nc" ;;
    *tqk8v4-*) [[ "$kv" == turboquant_k8v4 ]] || profile_error "$rel" "tqk8v4 filename requires KV_CACHE_DTYPE=turboquant_k8v4" ;;
  esac
  case "$profile_name" in
    *text-only.env) [[ "$message_type" == text-only ]] || profile_error "$rel" "text-only filename requires MESSAGE_TYPE=text-only" ;;
    *text-image.env) [[ "$message_type" == text+image ]] || profile_error "$rel" "text-image filename requires MESSAGE_TYPE=text+image" ;;
  esac
  case "$speculative_method" in
    none)
      [[ "$speculative_tokens" == 0 ]] || \
        profile_error "$rel" "SPECULATIVE_METHOD=none requires SPECULATIVE_TOKENS=0"
      ;;
    mtp|dflash|dspark)
      [[ "$speculative_tokens" =~ ^[1-9][0-9]*$ ]] || \
        profile_error "$rel" "$speculative_method requires positive SPECULATIVE_TOKENS"
      if [[ "$speculative_method" == dspark ]] &&
         [[ "$(profile_family_hint "$file" "$path_rel")" != inkling2 &&
            "$(profile_family_hint "$file" "$path_rel")" != deepseek_v41 ]]; then
        profile_error "$rel" "SPECULATIVE_METHOD=dspark requires an Inkling2 or DeepSeek V4.1 profile route"
      fi
      ;;
    *)
      profile_error "$rel" "SPECULATIVE_METHOD must be none, mtp, dflash, or dspark"
      ;;
  esac

  yarn=$(read_profile_value "$file" ENABLE_YARN)
  if [[ -n "$yarn" && "$yarn" != 0 && "$yarn" != 1 ]]; then
    profile_error "$rel" "ENABLE_YARN must be 0 or 1 when present"
  fi
  safety_diag=$(read_profile_value "$file" SAFETY_DIAGNOSTICS)
  case "$safety_diag" in
    ""|0|1) ;;
    *) profile_error "$rel" "SAFETY_DIAGNOSTICS must be 0 or 1 when present" ;;
  esac
  graph_policy=$(read_profile_value "$file" GRAPH_POLICY)
  case "$graph_policy" in
    ""|eager|default|auto|piecewise|full_decode_only|full_and_piecewise) ;;
    *) profile_error "$rel" "GRAPH_POLICY must be eager, default, auto, piecewise, full_decode_only, or full_and_piecewise" ;;
  esac
  live_metrics=$(read_profile_value "$file" LIVE_METRICS)
  case "$live_metrics" in
    ""|0|1) ;;
    *) profile_error "$rel" "LIVE_METRICS must be 0 or 1 when present" ;;
  esac
  default_kv_scales=$(read_profile_value "$file" QWEN4_SM75_DEFAULT_KV_SCALES)
  case "$default_kv_scales" in
    ""|0|1) ;;
    *) profile_error "$rel" "QWEN4_SM75_DEFAULT_KV_SCALES must be 0 or 1 when present" ;;
  esac
  memory_profiler=$(read_profile_value "$file" VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS)
  case "$memory_profiler" in
    ""|0|1|true|false) ;;
    *) profile_error "$rel" "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS must be 0, 1, true, or false when present" ;;
  esac
  case "${rel##*/}" in
    yarn-*)
      [[ "$yarn" == 1 ]] || profile_error "$rel" "YaRN profile filename requires ENABLE_YARN=1"
      ;;
    *)
      [[ -z "$yarn" || "$yarn" == 0 ]] || profile_error "$rel" "ENABLE_YARN=1 requires a yarn-* filename"
      ;;
  esac
done < <(find "$PROFILE_DIR" -type f -name '*.env' -print0 | sort -z)

if [[ "$PROFILE_DIR" == "$ROOT/profiles" ]]; then
  legacy_aliases=(
    "2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x320K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-1x600K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x260K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash7-fp8kv-1x320K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash7-nvfp4kv-1x600K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash7-nvfp4kv-2x260K-text-image.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-fp8kv-1x1M-text-only.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-fp8kv-1x900K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1M-text-only.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-2x750K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-4x512K-text-only.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-4x375K-text-image.env"
    "2xT10/muse15-30b/int4/dflash7-int4kv-1x1048K-text-image.env|muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env"
    "2xT10/muse15-30b/int4/dflash7-int4kv-2x477K-text-image.env|muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env"
    "2xT10/muse15-30b/int4/dflash2-int4kv-1x900K-text-image.env|muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env"
    "2xT10/muse15-30b/int4/dflash2-int4kv-2x360K-text-image.env|muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env"
    "2xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-8x256K-text-only.env|muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-8x170K-text-image.env"
    "4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x180K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env"
    "4xT10/muse15-30b/fp8/tp4/dflash2-fp8kv-1x1M-text-only.env|muse15-30b/quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env"
    "4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-1x1048K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
    "4xT10/muse15-30b/fp8/tp2pp2/dflash2-fp8kv-2x525K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
    "4xT10/muse15-30b/fp8/dflash2-fp8kv-1x180K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-1x1M-text-image.env"
    "4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-1x720K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
    "4xT10/muse15-30b/fp8/dflash2-fp8kv-pp2-2x350K-text-image.env|muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
    "4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-2x1048K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env"
    "4xT10/muse15-30b/nvfp4/tp4/dflash2-nvfp4kv-4x500K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env"
    "4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-4x1048K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-4x1M-text-image.env"
    "4xT10/muse15-30b/nvfp4/tp2pp2/dflash2-nvfp4kv-8x500K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp2pp2/dflash2-nvfp4kv-8x512K-text-image.env"
    "4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-2x1048K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-2x1M-text-image.env"
    "4xT10/muse15-30b/nvfp4/dflash2-nvfp4kv-4x500K-text-image.env|muse15-30b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-nvfp4kv-4x512K-text-image.env"
  )
  for mapping in "${legacy_aliases[@]}"; do
    legacy=${mapping%%|*}
    current=${mapping#*|}
    current_file="$PROFILE_DIR/$current"
    if [[ ! -f "$current_file" ]]; then
      profile_error "$legacy" "legacy alias target is missing: $current"
      continue
    fi
    resolved=$(PROFILE_DIR="$PROFILE_DIR" PROFILE="$legacy" bash -c '
      manager_root=$1
      cd "$manager_root"
      source "$manager_root/launcher.sh"
      resolve_profile_file
    ' bash "$ROOT" 2>/dev/null || true)
    [[ "$resolved" == "$current_file" ]] ||
      profile_error "$legacy" "launcher resolves the legacy alias to $resolved, expected $current_file"
    if [[ "$legacy" == *-nvfp4kv-* && "$(read_profile_value "$current_file" KV_CACHE_DTYPE)" != nvfp4 ]]; then
      profile_error "$legacy" "legacy nvfp4kv alias target does not use KV_CACHE_DTYPE=nvfp4"
    fi
  done
  mapfile -t actual_profiles < <(
    find "$PROFILE_DIR" -type f -name '*.env' \
      ! -path "$PROFILE_DIR/local/*" ! -path "*/user/*" -printf '%P\n' | sort
  )
  if (( ${#actual_profiles[@]} != ${#expected_profiles[@]} )); then
    profile_error "<profile-matrix>" "expected exactly ${#expected_profiles[@]} official profiles, found ${#actual_profiles[@]}"
  else
    for index in "${!expected_profiles[@]}"; do
      if [[ "${actual_profiles[$index]}" != "${expected_profiles[$index]}" ]]; then
        profile_error "<profile-matrix>" "unexpected official profile at index $index: ${actual_profiles[$index]}"
      fi
    done
  fi
fi

if ((errors > 0)); then
  echo "profile_validation_failed total=$total errors=$errors" >&2
  exit 1
fi

echo "profile_validation_ok total=$total"
