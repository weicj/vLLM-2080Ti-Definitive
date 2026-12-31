#!/usr/bin/env bash
# CPU-only regression test: Qwen4 FP8 KV scale/calibration env validation and
# container bind-mount wiring. No GPU, no Docker daemon, no model weights.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TEST_ROOT=$(mktemp -d)
trap 'rm -rf "$TEST_ROOT"' EXIT

FAKE_BIN="$TEST_ROOT/bin"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/nvidia-smi" <<'JSON'
#!/usr/bin/env bash
case "$*" in
  *compute_cap*)
    devices=0,1
    for arg in "$@"; do
      [[ "$arg" == --id=* ]] && devices=${arg#--id=}
    done
    IFS=',' read -r -a devarr <<< "$devices"
    for _ in "${devarr[@]}"; do printf '7.5\n'; done
    ;;
  *uuid*) printf 'GPU-00000000-0000-0000-0000-000000000000\n' ;;
  *) printf 'GPU-test\n' ;;
esac
JSON
chmod +x "$FAKE_BIN/nvidia-smi"

MODEL_DIR="$TEST_ROOT/qwen4"
DRAFT_DIR="$TEST_ROOT/draft"
mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
cat > "$MODEL_DIR/config.json" <<'JSON'
{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"max_position_embeddings":1048576}
JSON
cat > "$DRAFT_DIR/config.json" <<'JSON'
{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
JSON

Q4_FP8_PROFILE="qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env"
SCALE_FILE="$TEST_ROOT/scales.json"
printf '%s\n' '{"schema":"qwen4_fp8_kv_scales_v1"}' > "$SCALE_FILE"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

run_q4() {
  local name=$1 mode=$2
  shift 2
  env -i PATH="$FAKE_BIN:$PATH" HOME="$HOME" \
    LOG_DIR="$TEST_ROOT/logs-${name}" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
    PROFILE="$Q4_FP8_PROFILE" "$@" \
    bash "$ROOT/launcher.sh" --print-config --mode "$mode" \
    >"$TEST_ROOT/$name.out" 2>"$TEST_ROOT/$name.err"
}

# Valid scale file is accepted on an FP8 route.
run_q4 scale-ok fast "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE" \
  || fail "valid scale file rejected: $(cat "$TEST_ROOT/scale-ok.err")"

# Missing, relative, or mutually-exclusive scale/calibration envs fail fast.
if run_q4 scale-missing fast "VLLM_SM75_KV_SCALE_FILE=$TEST_ROOT/nope.json"; then
  fail "missing scale file accepted"
fi
grep -q "does not exist or is not a regular file" "$TEST_ROOT/scale-missing.err" \
  || fail "missing scale error: $(cat "$TEST_ROOT/scale-missing.err")"

if run_q4 scale-relative fast "VLLM_SM75_KV_SCALE_FILE=scales.json"; then
  fail "relative scale path accepted"
fi
grep -q "must be an absolute host path" "$TEST_ROOT/scale-relative.err" \
  || fail "relative scale error: $(cat "$TEST_ROOT/scale-relative.err")"

if run_q4 scale-and-calib fast \
    "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE" \
    "VLLM_SM75_KV_CALIBRATE_OUT=$TEST_ROOT/calib/raw.json"; then
  fail "scale file and calibration output accepted together"
fi
grep -q "mutually exclusive" "$TEST_ROOT/scale-and-calib.err" \
  || fail "mutual-exclusion error: $(cat "$TEST_ROOT/scale-and-calib.err")"

# Scale injection and calibration collection are FP8-only.
if run_q4 scale-fp16 fast KV_CACHE_DTYPE=auto "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE"; then
  fail "scale file accepted on non-FP8 KV"
fi
grep -q "requires FP8 KV_CACHE_DTYPE" "$TEST_ROOT/scale-fp16.err" \
  || fail "non-FP8 scale error: $(cat "$TEST_ROOT/scale-fp16.err")"

if run_q4 calib-fp16 fast KV_CACHE_DTYPE=auto \
    "VLLM_SM75_KV_CALIBRATE_OUT=$TEST_ROOT/calib/raw.json"; then
  fail "calibration collector accepted on non-FP8 KV"
fi
grep -q "requires FP8 KV_CACHE_DTYPE" "$TEST_ROOT/calib-fp16.err" \
  || fail "non-FP8 calibration error: $(cat "$TEST_ROOT/calib-fp16.err")"

# Valid calibration output path is accepted; relative/root paths and bad
# expected-layer counts fail fast.
run_q4 calib-ok fast GRAPH_POLICY=eager \
    "VLLM_SM75_KV_CALIBRATE_OUT=$TEST_ROOT/calib/raw.json" \
  || fail "valid calibration output rejected: $(cat "$TEST_ROOT/calib-ok.err")"
# Calibration is TP-global with one rank-0 writer; PP>1/DP>1 would let
# multiple stages/replicas overwrite the same file with partial layers.
TP2PP2_PROFILE="qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
if env -i PATH="$FAKE_BIN:$PATH" HOME="$HOME" \
    LOG_DIR="$TEST_ROOT/logs-calib-pp2" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
    PROFILE="$TP2PP2_PROFILE" QWEN4_SM75_TUNING=0 \
    VLLM_SM75_KV_CALIBRATE_OUT="$TEST_ROOT/calib-pp2/raw.json" \
    bash "$ROOT/launcher.sh" --print-config --mode fast \
    >"$TEST_ROOT/calib-pp2.out" 2>"$TEST_ROOT/calib-pp2.err"; then
  fail "PP2 calibration output accepted"
fi
grep -q "VLLM_SM75_KV_CALIBRATE_OUT requires PP_SIZE=1 and DP_SIZE=1" "$TEST_ROOT/calib-pp2.err" \
  || fail "PP2 calibration error missing: $(cat "$TEST_ROOT/calib-pp2.err")"
if env -i PATH="$FAKE_BIN:$PATH" HOME="$HOME" \
    LOG_DIR="$TEST_ROOT/logs-calib-dp2" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
    PROFILE="$Q4_FP8_PROFILE" DP_SIZE=2 \
    VLLM_SM75_KV_CALIBRATE_OUT="$TEST_ROOT/calib-dp2/raw.json" \
    bash "$ROOT/launcher.sh" --print-config --mode fast \
    >"$TEST_ROOT/calib-dp2.out" 2>"$TEST_ROOT/calib-dp2.err"; then
  fail "DP2 calibration output accepted"
fi
grep -q "VLLM_SM75_KV_CALIBRATE_OUT requires PP_SIZE=1 and DP_SIZE=1" "$TEST_ROOT/calib-dp2.err" \
  || fail "DP2 calibration error missing: $(cat "$TEST_ROOT/calib-dp2.err")"
if run_q4 calib-relative fast "VLLM_SM75_KV_CALIBRATE_OUT=raw.json"; then
  fail "relative calibration output accepted"
fi
if run_q4 calib-root fast "VLLM_SM75_KV_CALIBRATE_OUT=/raw.json"; then
  fail "root calibration output accepted"
fi
if run_q4 expect-bad fast "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE" \
    VLLM_SM75_KV_SCALE_EXPECT_LAYERS=abc; then
  fail "invalid expected-layer count accepted"
fi
grep -q "positive integer" "$TEST_ROOT/expect-bad.err" \
  || fail "expected-layer error: $(cat "$TEST_ROOT/expect-bad.err")"
if run_q4 expect-no-file fast VLLM_SM75_KV_SCALE_EXPECT_LAYERS=10; then
  fail "expected-layer count without scale file accepted"
fi
grep -q "without VLLM_SM75_KV_SCALE_FILE" "$TEST_ROOT/expect-no-file.err" \
  || fail "expected-layer no-file error: $(cat "$TEST_ROOT/expect-no-file.err")"

# Container mount wiring is unit-tested against the shared helper.
mount_out=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  VLLM_SM75_KV_SCALE_FILE="$SCALE_FILE" \
  bash -c '
    set -euo pipefail
    source "$1"
    DOCKER_RUNTIME_OPTIONS=()
    docker_runtime_configure_qwen4_kv_calibration
    printf "%s\n" "${DOCKER_RUNTIME_OPTIONS[@]}"
  ' _ "$ROOT/tools/docker_runtime.sh")
grep -q -- "--mount" <<<"$mount_out" || fail "scale file did not add a mount"
grep -q "source=$SCALE_FILE" <<<"$mount_out" || fail "scale mount source wrong: $mount_out"
grep -q "target=$SCALE_FILE" <<<"$mount_out" || fail "scale mount target wrong: $mount_out"
grep -q "readonly" <<<"$mount_out" || fail "scale mount is not read-only: $mount_out"

CALIB_DIR="$TEST_ROOT/calib-mount"
mount_out=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  VLLM_SM75_KV_CALIBRATE_OUT="$CALIB_DIR/sub/raw.json" \
  bash -c '
    set -euo pipefail
    source "$1"
    DOCKER_RUNTIME_OPTIONS=()
    docker_runtime_configure_qwen4_kv_calibration
    printf "%s\n" "${DOCKER_RUNTIME_OPTIONS[@]}"
  ' _ "$ROOT/tools/docker_runtime.sh")
grep -q "source=$CALIB_DIR/sub" <<<"$mount_out" || fail "calibration mount source wrong: $mount_out"
grep -q "target=$CALIB_DIR/sub" <<<"$mount_out" || fail "calibration mount target wrong: $mount_out"
if grep -q "readonly" <<<"$mount_out"; then
  fail "calibration output directory must be mounted read-write"
fi
[[ -d "$CALIB_DIR/sub" ]] || fail "calibration output directory was not created"

# All bundled Qwen4 checkpoints get their matching calibrated scale file by
# default on any FP8 KV route; selection is checkpoint-based, not route-based.
NVFP4_DIR="$TEST_ROOT/Qwen4-35B-A3B-NVFP4-RadixArk"
FP8_DIR="$TEST_ROOT/Qwen4-35B-A3B-FP8"
W4A16_DIR="$TEST_ROOT/Qwen4-35B-A3B-W4A16-AutoRound"
OTHER_DIR="$TEST_ROOT/Qwen4-Other"
mkdir -p "$NVFP4_DIR" "$FP8_DIR" "$W4A16_DIR" "$OTHER_DIR"
printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' > "$NVFP4_DIR/config.json"
printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"}}' > "$FP8_DIR/config.json"
printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized"}}' > "$W4A16_DIR/config.json"
printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"}}' > "$OTHER_DIR/config.json"

default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4_moe MODEL_VARIANT=nvfp4 QUANTIZATION=modelopt_mixed \
  MODEL_DIR="$NVFP4_DIR" KV_CACHE_DTYPE=fp8 QWEN4_LOOP=0 \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen4-35b-a3b-nvfp4-radixark.json" ]] \
  || fail "NVFP4 default scale path wrong: $default_scale"
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4_moe MODEL_VARIANT=fp8 QUANTIZATION=fp8 \
  MODEL_DIR="$FP8_DIR" KV_CACHE_DTYPE=fp8 QWEN4_LOOP=0 \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen4-35b-a3b-fp8.json" ]] \
  || fail "FP8 default scale path wrong: $default_scale"
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4_moe MODEL_VARIANT=w4a16 QUANTIZATION=compressed-tensors \
  MODEL_DIR="$W4A16_DIR" KV_CACHE_DTYPE=fp8 QWEN4_LOOP=0 \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen4-35b-a3b-w4a16-autoround.json" ]] \
  || fail "W4A16 default scale path wrong: $default_scale"

# A renamed checkpoint with a matching config.json hash also selects its scale
# from the manifest (selection is by checkpoint identity, not route/path).
RENAMED_DIR="$TEST_ROOT/renamed-qwen4"
mkdir -p "$RENAMED_DIR"
printf '%s\n' '{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8"}}' > "$RENAMED_DIR/config.json"
RENAMED_SHA=$(sha256sum "$RENAMED_DIR/config.json" | awk '{print $1}')
cat > "$TEST_ROOT/custom-manifest.json" <<JSON
{"schema":"qwen4_kv_scale_manifest_v1","models":[
  {"file":"custom-qwen4-scales.json","config_sha256":"$RENAMED_SHA",
   "model_basename":"Different-Name","quant_method":"fp8","formats":[]}
]}
JSON
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4_moe MODEL_VARIANT=fp8 QUANTIZATION=fp8 \
  MODEL_DIR="$RENAMED_DIR" KV_CACHE_DTYPE=fp8 QWEN4_LOOP=0 \
  DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST="$TEST_ROOT/custom-manifest.json" \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/custom-qwen4-scales.json" ]] \
  || fail "renamed checkpoint hash match failed: $default_scale"

check_no_default_scale() {
  local label=$1
  shift
  local out
  out=$(env -i PATH="$PATH" HOME="$HOME" \
    FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
    MODEL_FAMILY=qwen4_moe MODEL_VARIANT=nvfp4 QUANTIZATION=modelopt_mixed \
    MODEL_DIR="$NVFP4_DIR" KV_CACHE_DTYPE=fp8 "$@" \
    bash -c 'source "$1" >/dev/null 2>&1; qwen4_sm75_default_kv_scale_file 2>/dev/null || true' \
    _ "$ROOT/tools/docker_runtime.sh")
  [[ -z "$out" ]] || fail "$label unexpectedly got default scale: $out"
}
check_no_default_scale "FP16 KV" KV_CACHE_DTYPE=auto
check_no_default_scale "explicit opt-out" QWEN4_SM75_DEFAULT_KV_SCALES=0
check_no_default_scale "unknown checkpoint" MODEL_DIR="$OTHER_DIR"
check_no_default_scale "explicit scale file" "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE"
check_no_default_scale "calibration mode" "VLLM_SM75_KV_CALIBRATE_OUT=$TEST_ROOT/calib/raw.json"
# Mainline compatibility mode (SM75 features disabled) must not inject the
# SM75-specific scale file even when the checkpoint matches the manifest.
out=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  SM75_GATE_APPLIED=1 EFFECTIVE_SM75_FEATURES_ENABLED=0 \
  MODEL_FAMILY=qwen4_moe MODEL_VARIANT=nvfp4 QUANTIZATION=modelopt_mixed \
  MODEL_DIR="$NVFP4_DIR" KV_CACHE_DTYPE=fp8 QWEN4_LOOP=0 \
  bash -c 'set -euo pipefail; sm75_features_enabled() { return 1; }; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh" || true)
[[ -z "$out" ]] || fail "mainline compatibility leaked default scale: $out"

# Qwen3.8-Flash-Next (MODEL_FAMILY=qwen4) shares the same bundled manifest
# selection path.  GGUF uses the shared base config hash, so it must only be
# matched by an explicit calibrated entry, never by the NVFP4 sibling entry.
QFLASH_DIR="$TEST_ROOT/Qwen3.8-Flash-Next-NVFP4-NVIDIA"
QGGUF_DIR="$TEST_ROOT/Qwen3.8-Flash-Next-Hybrid"
mkdir -p "$QFLASH_DIR" "$QGGUF_DIR"
printf '%s\n' '{"model_type":"qwen4_exp","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' > "$QFLASH_DIR/config.json"
printf '%s\n' '{"model_type":"qwen4_exp","quantization_config":{"quant_method":"fp8"}}' > "$QGGUF_DIR/config.json"
QFLASH_SHA=$(sha256sum "$QFLASH_DIR/config.json" | awk '{print $1}')
cat > "$TEST_ROOT/qwenflash-manifest.json" <<JSON
{"schema":"qwen4_kv_scale_manifest_v1","models":[
  {"file":"qwen38-flash-next-nvfp4-nvidia.json","config_sha256":"$QFLASH_SHA",
   "model_basename":"Qwen3.8-Flash-Next-NVFP4-NVIDIA","quant_method":"modelopt",
   "quant_algo":"MIXED_PRECISION","formats":[],"expected_layers":12}
]}
JSON
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4 MODEL_VARIANT=flash-next-nvfp4 QUANTIZATION=modelopt_mixed \
  MODEL_DIR="$QFLASH_DIR" KV_CACHE_DTYPE=fp8 \
  DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST="$TEST_ROOT/qwenflash-manifest.json" \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen38-flash-next-nvfp4-nvidia.json" ]] \
  || fail "Qwen3.8-Flash-Next NVFP4 default scale path wrong: $default_scale"
for env_args in \
    "KV_CACHE_DTYPE=auto" \
    "QWEN4_SM75_DEFAULT_KV_SCALES=0" \
    "MODEL_DIR=$QGGUF_DIR" \
    "VLLM_SM75_KV_SCALE_FILE=$SCALE_FILE" \
    "VLLM_SM75_KV_CALIBRATE_OUT=$TEST_ROOT/calib/raw.json"; do
  out=$(env -i PATH="$PATH" HOME="$HOME" \
    FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
    MODEL_FAMILY=qwen4 MODEL_VARIANT=flash-next-nvfp4 QUANTIZATION=modelopt_mixed \
    MODEL_DIR="$QFLASH_DIR" KV_CACHE_DTYPE=fp8 \
    DOCKER_RUNTIME_QWEN4_KV_SCALE_MANIFEST="$TEST_ROOT/qwenflash-manifest.json" \
    "$env_args" \
    bash -c 'source "$1" >/dev/null 2>&1; qwen4_sm75_default_kv_scale_file 2>/dev/null || true' \
    _ "$ROOT/tools/docker_runtime.sh")
  [[ -z "$out" ]] || fail "Qwen3.8-Flash-Next $env_args unexpectedly got default scale: $out"
done

# Exercise the real bundled manifest (not a fixture): the Qwen3.8-Flash-Next
# NVFP4 and GGUF entries select by their actual model_basename/quantization
# metadata.
QFLASH_REAL_DIR="$TEST_ROOT/Qwen3.8-Flash-Next-NVFP4-NVIDIA"
QGGUF_REAL_DIR="$TEST_ROOT/Qwen3.8-Flash-Next-Hybrid"
mkdir -p "$QFLASH_REAL_DIR" "$QGGUF_REAL_DIR"
printf '%s\n' '{"model_type":"qwen4_exp","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"}}' > "$QFLASH_REAL_DIR/config.json"
printf '%s\n' '{"model_type":"qwen4_exp","quantization_config":{"quant_method":"gguf"}}' > "$QGGUF_REAL_DIR/config.json"
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4 MODEL_VARIANT=flash-next-nvfp4 QUANTIZATION=modelopt_mixed \
  MODEL_DIR="$QFLASH_REAL_DIR" KV_CACHE_DTYPE=fp8 \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen38-flash-next-nvfp4-nvidia.json" ]] \
  || fail "real manifest Qwen3.8-Flash-Next default scale path wrong: $default_scale"
default_scale=$(env -i PATH="$PATH" HOME="$HOME" \
  FORK_RELEASE=test DOCKER_VLLM_VERSION=test \
  MODEL_FAMILY=qwen4 MODEL_VARIANT=flash-next-gguf QUANTIZATION=gguf \
  MODEL_DIR="$QGGUF_REAL_DIR" KV_CACHE_DTYPE=fp8 \
  bash -c 'set -euo pipefail; source "$1"; qwen4_sm75_default_kv_scale_file' \
  _ "$ROOT/tools/docker_runtime.sh")
[[ "$default_scale" == "/opt/qwen4-kv-scales/qwen38-flash-next-gguf.json" ]] \
  || fail "real manifest Qwen3.8-Flash-Next GGUF default scale path wrong: $default_scale"

echo "launcher_qwen4_kv_calibration_ok"
