#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TEST_ROOT=$(mktemp -d)
trap 'rm -rf "$TEST_ROOT"' EXIT

write_valid_profile() {
  local dir=$1
  local name=${2:-nomtp-fp16kv-1x131k-text-only.env}
  local target_dir="$dir/qwen36-35b/fp8_w8a16/2x22G/tp2"
  mkdir -p "$target_dir"
  printf '%s\n' \
    'MODEL_FAMILY=qwen35moe' \
    'MODEL_VARIANT=fp8' \
    'QUANTIZATION=fp8' \
    'KV_CACHE_DTYPE=float16' \
    'MAX_MODEL_LEN=131072' \
    'GPU_UTIL=0.96' \
    'MAX_NUM_SEQS=1' \
    'MESSAGE_TYPE=text-only' \
    'SPECULATIVE_METHOD=none' \
    'SPECULATIVE_TOKENS=0' > "$target_dir/$name"
  printf '%s\n' "$target_dir/$name"
}

expect_valid() {
  PROFILE_DIR=$1 bash "$ROOT/tools/validate_profiles.sh" >/dev/null
}

expect_invalid() {
  local dir=$1
  local expected=$2
  local output
  if output=$(PROFILE_DIR="$dir" bash "$ROOT/tools/validate_profiles.sh" 2>&1); then
    echo "validator unexpectedly accepted $dir" >&2
    exit 1
  fi
  grep -Fq -- "$expected" <<< "$output" || {
    printf 'expected validator output to contain %q, got:\n%s\n' "$expected" "$output" >&2
    exit 1
  }
}

case_dir="$TEST_ROOT/no-mode"
write_valid_profile "$case_dir" >/dev/null
expect_valid "$case_dir"

for mode in safe normal fast aggressive; do
  case_dir="$TEST_ROOT/mode-$mode"
  profile=$(write_valid_profile "$case_dir")
  printf 'MODE=%s\n' "$mode" >> "$profile"
  expect_valid "$case_dir"
done

for mode in invalid stable speed; do
  case_dir="$TEST_ROOT/bad-mode-$mode"
  profile=$(write_valid_profile "$case_dir")
  printf 'MODE=%s\n' "$mode" >> "$profile"
  expect_invalid "$case_dir" 'MODE may be omitted or set to safe/normal/fast/aggressive'
done

for key in PROFILE_GROUP COMPATIBLE_MODES SERVED_NAME ENABLE_PREFIX_CACHING DISABLE_PREFIX_CACHING MAMBA_CACHE_MODE LANGUAGE_MODEL_ONLY UNKNOWN_PROFILE_KEY; do
  case_dir="$TEST_ROOT/forbidden-$key"
  profile=$(write_valid_profile "$case_dir")
  printf '%s=1\n' "$key" >> "$profile"
  expect_invalid "$case_dir" "$key is not part of the route-profile schema"
done

case_dir="$TEST_ROOT/inkling-prefix-tile-wrong-family"
profile=$(write_valid_profile "$case_dir")
printf 'INKLING_PREFIX_TILE=16384\n' >> "$profile"
expect_invalid "$case_dir" 'INKLING_PREFIX_TILE requires a positive integer on an Inkling2 profile'

case_dir="$TEST_ROOT/inkling-prefix-tile"
mkdir -p "$case_dir/inkling-2-mini/inkling2/2x16G/tp2"
profile="$case_dir/inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env"
cp "$ROOT/profiles/inkling-2-mini/inkling2/2x16G/tp2/dflash2-fp8kv-1x262K-text-image.env" "$profile"
expect_valid "$case_dir"
sed -i 's/^INKLING_PREFIX_TILE=.*/INKLING_PREFIX_TILE=0/' "$profile"
expect_invalid "$case_dir" 'INKLING_PREFIX_TILE requires a positive integer on an Inkling2 profile'

case_dir="$TEST_ROOT/nemochonk-host-kv"
mkdir -p "$case_dir/nemochonk-nano/mxfp8_mxfp4/4x16G/pp4"
cp "$ROOT"/profiles/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env \
  "$case_dir/nemochonk-nano/mxfp8_mxfp4/4x16G/pp4/"
expect_invalid "$case_dir" 'profiles with EXPERIMENTAL=1 must be placed under <model>/experimental/'

case_dir="$TEST_ROOT/nemochonk-experimental-flag"
mkdir -p "$case_dir/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4"
cp "$ROOT"/profiles/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env \
  "$case_dir/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/"
sed -i '/^EXPERIMENTAL=/d' \
  "$case_dir/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env"
expect_invalid "$case_dir" 'profiles under <model>/experimental/ must set EXPERIMENTAL=1'

case_dir="$TEST_ROOT/nemochonk-experimental-valid"
mkdir -p "$case_dir/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4"
cp "$ROOT"/profiles/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/mtp3-fp8kv-pp4-2x500K-host-kv-text-image.env \
  "$case_dir/nemochonk-nano/experimental/mxfp8_mxfp4/4x16G/pp4/"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/duplicate"
profile=$(write_valid_profile "$case_dir")
printf 'MAX_NUM_SEQS=2\n' >> "$profile"
expect_invalid "$case_dir" 'duplicate key MAX_NUM_SEQS'

case_dir="$TEST_ROOT/legacy-dir/fast"
write_valid_profile "$case_dir" >/dev/null
expect_invalid "$TEST_ROOT/legacy-dir" 'profiles must use <model>/<quantization>'

case_dir="$TEST_ROOT/yarn"
profile=$(write_valid_profile "$case_dir" 'yarn-fp16kv-1x131k-text-only.env')
printf 'ENABLE_YARN=1\n' >> "$profile"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/yarn-missing-flag"
write_valid_profile "$case_dir" 'yarn-fp16kv-1x131k-text-only.env' >/dev/null
expect_invalid "$case_dir" 'YaRN profile filename requires ENABLE_YARN=1'

case_dir="$TEST_ROOT/context-mismatch"
profile=$(write_valid_profile "$case_dir")
sed -i 's/MAX_MODEL_LEN=131072/MAX_MODEL_LEN=65536/' "$profile"
expect_invalid "$case_dir" 'filename context does not match MAX_MODEL_LEN'

case_dir="$TEST_ROOT/binary-context-label"
profile=$(write_valid_profile "$case_dir" 'nomtp-fp16kv-1x128k-text-only.env')
expect_invalid "$case_dir" 'filename context does not match MAX_MODEL_LEN'

case_dir="$TEST_ROOT/near-binary-context-label"
profile=$(write_valid_profile "$case_dir" 'nomtp-fp16kv-1x262K-text-only.env')
sed -i 's/MAX_MODEL_LEN=131072/MAX_MODEL_LEN=268288/' "$profile"
expect_invalid "$case_dir" 'filename context does not match MAX_MODEL_LEN'

case_dir="$TEST_ROOT/nccl-p2p-invalid"
profile=$(write_valid_profile "$case_dir")
printf 'NCCL_P2P_LEVEL=BOGUS\n' >> "$profile"
expect_invalid "$case_dir" 'unsupported NCCL_P2P_LEVEL=BOGUS'

case_dir="$TEST_ROOT/nccl-p2p-missing-on-4x22g"
mkdir -p "$case_dir/qwen4-35b-a3b/fp8_w8a16/4x22G/tp4"
cp "$ROOT/profiles/qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env" \
  "$case_dir/qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/"
sed -i '/^NCCL_P2P_LEVEL=/d' \
  "$case_dir/qwen4-35b-a3b/fp8_w8a16/4x22G/tp4/dflash2-fp8kv-1x524K-text-image.env"
expect_invalid "$case_dir" '4x22G profiles require NCCL_P2P_LEVEL=SYS'

case_dir="$TEST_ROOT/quality-profile-ok"
mkdir -p "$case_dir/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4"
cp "$ROOT/profiles/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env" \
  "$case_dir/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/quality-profile-bad-kv"
mkdir -p "$case_dir/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4"
cp "$ROOT/profiles/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env" \
  "$case_dir/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/"
sed -i 's/^KV_CACHE_DTYPE=.*/KV_CACHE_DTYPE=fp8/' \
  "$case_dir/qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env"
expect_invalid "$case_dir" 'Qwen4 quality profiles require KV_CACHE_DTYPE=float16'

case_dir="$TEST_ROOT/qwen4-wmma-ok"
mkdir -p "$case_dir/qwen4-35b-a3b/int4_w4a16/2x16G/tp2"
cp "$ROOT/profiles/qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env" \
  "$case_dir/qwen4-35b-a3b/int4_w4a16/2x16G/tp2/"
printf 'QWEN4_QSA_INDEXER_DECODE_WMMA=1\n' >> \
  "$case_dir/qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/wmma-non-qwen4"
mkdir -p "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
  "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2/"
printf 'QWEN4_QSA_INDEXER_DECODE_WMMA=1\n' >> \
  "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env"
expect_invalid "$case_dir" 'QWEN4_QSA_INDEXER_DECODE_WMMA=1 requires MODEL_FAMILY=qwen4_moe'

case_dir="$TEST_ROOT/user-profile-ok"
profile=$(write_valid_profile "$case_dir")
mkdir -p "$case_dir/qwen38-27b/user"
cp "$profile" "$case_dir/qwen38-27b/user/nomtp-fp16kv-1x131K-text-only.env"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/muse-staging-in-profile"
mkdir -p "$case_dir/muse15-30b/user"
cp "$ROOT/profiles/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
  "$case_dir/muse15-30b/user/"
printf 'MUSE_INT4_FLASHINFER_STAGING_MIB=16\n' >> \
  "$case_dir/muse15-30b/user/dflash2-int4kv-4x220K-text-image.env"
expect_invalid "$case_dir" 'MUSE_INT4_FLASHINFER_STAGING_MIB is not part of the route-profile schema'

case_dir="$TEST_ROOT/local-qwen4-parallel"
mkdir -p "$case_dir/local"
cat > "$case_dir/local/dflash2-fp8kv-1x131K-text-only.env" <<'ENV'
MODEL_FAMILY=qwen4_moe
MODEL_VARIANT=nvfp4
QUANTIZATION=modelopt_mixed
QWEN4_PARALLEL=tp2pp2
QWEN4_PP_LAYER_PARTITION=20,20
KV_CACHE_DTYPE=fp8
MAX_MODEL_LEN=131072
GPU_UTIL=0.92
MAX_NUM_SEQS=1
MESSAGE_TYPE=text-only
SPECULATIVE_METHOD=dflash
SPECULATIVE_TOKENS=7
ENV
expect_valid "$case_dir"

case_dir="$TEST_ROOT/local-muse-parallel"
mkdir -p "$case_dir/local"
cat > "$case_dir/local/nomtp-fp8kv-1x131K-text-only.env" <<'ENV'
MODEL_FAMILY=muse_glimmer
MUSE_PARALLEL=tp2pp2
MUSE_PP_LAYER_PARTITION=29,23
KV_CACHE_DTYPE=fp8
MAX_MODEL_LEN=131072
GPU_UTIL=0.92
MAX_NUM_SEQS=1
MESSAGE_TYPE=text-only
SPECULATIVE_METHOD=none
SPECULATIVE_TOKENS=0
ENV
expect_valid "$case_dir"

case_dir="$TEST_ROOT/fastdecode-profile-ok"
mkdir -p "$case_dir/muse15-30b/fast/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env" \
  "$case_dir/muse15-30b/fast/int4_w4a8/2x16G/tp2/"
expect_valid "$case_dir"
sed -i 's/^VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=.*/VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=2/' \
  "$case_dir/muse15-30b/fast/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env"
expect_invalid "$case_dir" 'VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE must be 0 or 1 when present'

case_dir="$TEST_ROOT/fastdecode-bad-splitk"
mkdir -p "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env" \
  "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/"
sed -i 's/^VLLM_TRITON_NONCAUSAL_SPLITK=.*/VLLM_TRITON_NONCAUSAL_SPLITK=2/' \
  "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env"
expect_invalid "$case_dir" 'VLLM_TRITON_NONCAUSAL_SPLITK must be 0 or 1 when present'

case_dir="$TEST_ROOT/muse-merge-gate-wrong-family"
mkdir -p "$case_dir/qwen38-27b/int4_w4a16/2x16G/tp2"
cp "$ROOT/profiles/qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env" \
  "$case_dir/qwen38-27b/int4_w4a16/2x16G/tp2/"
printf 'VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1\n' >> \
  "$case_dir/qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env"
expect_invalid "$case_dir" 'VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE requires a Muse-Glimmer profile'

case_dir="$TEST_ROOT/fastdecode-bad-dflash-prefetch"
mkdir -p "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env" \
  "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/"
sed -i 's/^VLLM_DFLASH_PREP_SEQ_LENS=.*/VLLM_DFLASH_PREP_SEQ_LENS=3/' \
  "$case_dir/muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env"
expect_invalid "$case_dir" 'VLLM_DFLASH_PREP_SEQ_LENS must be 0, 1, or 2 when present'

case_dir="$TEST_ROOT/muse-normal-tier-bad-merge"
mkdir -p "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env" \
  "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2/"
sed -i 's/^VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=0/VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1/' \
  "$case_dir/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
expect_invalid "$case_dir" 'normal Muse profiles must enable only VLLM_DFLASH_PREP_SEQ_LENS=1'

case_dir="$TEST_ROOT/muse-tier-wrong-model"
mkdir -p "$case_dir/qwen38-27b/fast/int4_w4a16/2x16G/tp2"
cp "$ROOT/profiles/qwen38-27b/int4_w4a16/2x16G/tp2/mtp3-fp8kv-1x262K-text-only.env" \
  "$case_dir/qwen38-27b/fast/int4_w4a16/2x16G/tp2/"
expect_invalid "$case_dir" 'normal/fast/aggressive profile tiers are only supported for muse15-30b/int4_w4a8'

case_dir="$TEST_ROOT/muse-tier-wrong-quant"
mkdir -p "$case_dir/muse15-30b/normal/fp8_w8a16/4x16G/tp2pp2"
cp "$ROOT/profiles/muse15-30b/quality/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env" \
  "$case_dir/muse15-30b/normal/fp8_w8a16/4x16G/tp2pp2/"
printf '\nVLLM_DFLASH_PREP_SEQ_LENS=1\n' >> \
  "$case_dir/muse15-30b/normal/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-2x560K-text-image.env"
expect_invalid "$case_dir" 'normal/fast/aggressive profile tiers are only supported for muse15-30b/int4_w4a8'

case_dir="$TEST_ROOT/muse-quality-nvfp4kv-ok"
mkdir -p "$case_dir/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x1M-text-image.env" \
  "$case_dir/muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/"
expect_valid "$case_dir"

case_dir="$TEST_ROOT/muse-flat-layout-invalid"
mkdir -p "$case_dir/muse15-30b/int4_w4a8/2x16G/tp2"
cp "$ROOT/profiles/muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env" \
  "$case_dir/muse15-30b/int4_w4a8/2x16G/tp2/"
expect_invalid "$case_dir" 'Muse profiles must use muse15-30b/<quality|normal|fast|aggressive>/<quantization>'

echo "profile_validator_ok"
