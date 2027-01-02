#!/usr/bin/env bash
# Explicit VLLM_* overrides must win over launcher-injected SM75 defaults.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

FORK_RELEASE=test DOCKER_VLLM_VERSION=test
source "$ROOT/tools/docker_runtime.sh"

# Keep docker_runtime_options testable without touching the host mounts.
docker_runtime_mount() { :; }

assert_has() {
  local needle=$1
  shift
  grep -Fq -- "$needle" <<<"$*" || {
    echo "missing expected option: $needle" >&2
    exit 1
  }
}

assert_lacks() {
  local needle=$1
  shift
  if grep -Fq -- "$needle" <<<"$*"; then
    echo "unexpected option: $needle" >&2
    exit 1
  fi
}

assert_has_line() {
  local needle=$1
  shift
  grep -Fxq -- "$needle" <<<"$*" || {
    echo "missing exact option line: $needle" >&2
    exit 1
  }
}

assert_count() {
  local needle=$1 want=$2
  shift 2
  local got
  got=$(grep -Fxc -- "$needle" <<<"$*" || true)
  [[ "$got" == "$want" ]] || {
    echo "expected $want occurrence(s) of $needle, got $got" >&2
    exit 1
  }
}

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME="$tmp/home" HF_HOME="$tmp/hf" MANAGER_ROOT="$tmp"
mkdir -p -- "$HOME" "$HF_HOME"

# The forwarding loop must pass an explicitly exported Muse staging budget.
export VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=64
docker_runtime_options
opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
assert_has_line "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB" "$opts"
assert_count "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB" 1 "$opts"
assert_lacks "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$opts"

# muse_runtime_options must not append the resolved default over the explicit env.
MODEL_FAMILY=muse_glimmer KV_CACHE_DTYPE=int4_group32_swa_fp16 \
  RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=32 \
  muse_runtime_options
muse_opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]:-}")
assert_lacks "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$muse_opts"
unset VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB
MODEL_FAMILY=muse_glimmer KV_CACHE_DTYPE=int4_group32_swa_fp16 \
  RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=32 \
  muse_runtime_options
muse_opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]:-}")
assert_has "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$muse_opts"

# An exported empty value must not suppress the default or reach the runtime
# as an empty integer; treat it like an unset variable.
export VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=""
if is_exported_env VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB; then
  echo "empty exported env must be treated as unset" >&2
  exit 1
fi
MODEL_FAMILY=muse_glimmer KV_CACHE_DTYPE=int4_group32_swa_fp16 \
  RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=32 \
  muse_runtime_options
muse_opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]:-}")
assert_has "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$muse_opts"
DOCKER_RUNTIME_OPTIONS=()
docker_runtime_options
opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
assert_lacks "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB" "$opts"
MODEL_FAMILY=muse_glimmer KV_CACHE_DTYPE=int4_group32_swa_fp16 \
  RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=32 \
  muse_runtime_options
muse_opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]:-}")
assert_has_line "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$muse_opts"
assert_count "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" 1 "$muse_opts"
unset VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB

# A set-but-unexported shell variable is not forwarded; the resolved default
# must still be injected so the container does not lose the setting entirely.
VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=64
docker_runtime_options
opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
assert_lacks "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB" "$opts"
MODEL_FAMILY=muse_glimmer KV_CACHE_DTYPE=int4_group32_swa_fp16 \
  RESOLVED_MUSE_INT4_FLASHINFER_STAGING_MIB=32 \
  muse_runtime_options
muse_opts=$(printf '%s\n' "${MUSE_RUNTIME_OPTIONS[@]:-}")
assert_has "VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB=32" "$muse_opts"
unset VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB

# The launcher may default tuning on, but explicit VLLM_* overrides win.
unset VLLM_QWEN4_SM75_TUNING VLLM_QWEN4_SM75_GDN_WARPS \
  VLLM_SM75_QSA_INDEXER_CUBLAS VLLM_SM75_QSA_ATTN_CUDA \
  VLLM_SM75_QSA_INDEXER_DECODE_WMMA VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
DOCKER_RUNTIME_OPTIONS=()
MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=1 TP_SIZE=2 \
  QWEN4_QSA_INDEXER_DECODE_WMMA=1 qwen4_sm75_env_options
qwen_opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]:-}")
assert_has "VLLM_QWEN4_SM75_TUNING=1" "$qwen_opts"
assert_has "VLLM_SM75_QSA_INDEXER_CUBLAS=1" "$qwen_opts"
assert_has "VLLM_SM75_QSA_ATTN_CUDA=1" "$qwen_opts"
assert_has "VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1" "$qwen_opts"

export VLLM_QWEN4_SM75_TUNING=0 VLLM_QWEN4_SM75_GDN_WARPS=8 \
  VLLM_SM75_QSA_INDEXER_CUBLAS=0 VLLM_SM75_QSA_ATTN_CUDA=0 \
  VLLM_SM75_QSA_INDEXER_DECODE_WMMA=0 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
DOCKER_RUNTIME_OPTIONS=()
docker_runtime_options
MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=1 TP_SIZE=2 \
  QWEN4_QSA_INDEXER_DECODE_WMMA=1 qwen4_sm75_env_options
qwen_opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]:-}")
assert_has_line "VLLM_QWEN4_SM75_TUNING" "$qwen_opts"
assert_count "VLLM_QWEN4_SM75_TUNING" 1 "$qwen_opts"
assert_has "VLLM_QWEN4_SM75_GDN_WARPS=8" "$qwen_opts"
assert_lacks "VLLM_QWEN4_SM75_GDN_WARPS=2" "$qwen_opts"
assert_has "VLLM_SM75_QSA_INDEXER_CUBLAS=0" "$qwen_opts"
assert_lacks "VLLM_SM75_QSA_INDEXER_CUBLAS=1" "$qwen_opts"
assert_has "VLLM_SM75_QSA_ATTN_CUDA=0" "$qwen_opts"
assert_lacks "VLLM_SM75_QSA_ATTN_CUDA=1" "$qwen_opts"
assert_has "VLLM_SM75_QSA_INDEXER_DECODE_WMMA=0" "$qwen_opts"
assert_lacks "VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1" "$qwen_opts"
assert_has_line "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB" "$qwen_opts"
assert_lacks "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32" "$qwen_opts"

# Flash Next routes must also honor an exported sparse-indexer override. Run
# the full option builder to catch the post-injection that previously won.
DOCKER_RUNTIME_OPTIONS=()
unset GPU_DEVICES MODEL_DIR QWEN4_LOOP_ADAPTER SPECULATIVE_MODEL \
  VLLM_USE_FLASHINFER_SAMPLER VLLM_WORKER_MULTIPROC_METHOD
FLASH_NEXT_ROUTE=dflash MODEL_FAMILY=qwen4_moe KV_CACHE_DTYPE=fp8 PP_SIZE=1 \
  TP_SIZE=2 DP_SIZE=1 GPU_DEVICES=0 MODE=server \
  docker_runtime_options
flash_opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]:-}")
assert_has_line "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB" "$flash_opts"
assert_lacks "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32" "$flash_opts"
unset FLASH_NEXT_ROUTE VLLM_SPARSE_INDEXER_MAX_LOGITS_MB

# A set-but-unexported tuning override must not suppress the default.
unset VLLM_QWEN4_SM75_TUNING
VLLM_QWEN4_SM75_TUNING=0
DOCKER_RUNTIME_OPTIONS=()
docker_runtime_options
MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=1 TP_SIZE=2 \
  qwen4_sm75_env_options
qwen_opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]:-}")
assert_has "VLLM_QWEN4_SM75_TUNING=1" "$qwen_opts"
unset VLLM_QWEN4_SM75_TUNING

echo "docker runtime env precedence checks passed"
