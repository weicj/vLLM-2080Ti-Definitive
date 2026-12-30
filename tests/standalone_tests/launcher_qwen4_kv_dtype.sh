#!/usr/bin/env bash
# CPU-only regression test: Qwen4 routes normalize explicit float16/fp16 main
# KV dtype to vLLM's "auto" (FP16 for SM75 half models) and reject unknown
# dtypes before launch. No GPU, no Docker daemon, no model weights.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TEST_ROOT=$(mktemp -d)
trap 'rm -rf "$TEST_ROOT"' EXIT

FAKE_BIN="$TEST_ROOT/bin"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/nvidia-smi" <<'JSON'
#!/usr/bin/env bash
case "$*" in
  *compute_cap*) printf '7.5\n7.5\n' ;;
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

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

run_q4() {
  # Usage: run_q4 NAME MODE [VAR=VALUE ...]
  local name=$1 mode=$2
  shift 2
  env -i PATH="$FAKE_BIN:$PATH" HOME="$HOME" \
    LOG_DIR="$TEST_ROOT/logs-${name}" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
    PROFILE="$Q4_FP8_PROFILE" "$@" \
    bash "$ROOT/launcher.sh" --print-config --mode "$mode" \
    >"$TEST_ROOT/$name.out" 2>"$TEST_ROOT/$name.err"
}

# Baseline: the FP8 KV profile still validates.
run_q4 fp8 fast || fail "fp8 Qwen4 print-config failed: $(cat "$TEST_ROOT/fp8.err")"

# Explicit float16/fp16 is normalized to vLLM's "auto" instead of being passed
# verbatim (which the Qwen4 QSA allow-list rejects before this change).
for dtype in float16 fp16; do
  run_q4 "fp16-$dtype" fast "KV_CACHE_DTYPE=$dtype" \
    || fail "KV_CACHE_DTYPE=$dtype was rejected for a Qwen4 route: $(cat "$TEST_ROOT/fp16-$dtype.err")"
  grep -q '^  Effective launch env: ENFORCE_EAGER=0 KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=dflash' "$TEST_ROOT/fp16-$dtype.out" \
    || fail "$dtype was not normalized: $(grep 'Effective launch env' "$TEST_ROOT/fp16-$dtype.out" || true)"
  grep -q -- '--kv-cache-dtype auto' "$TEST_ROOT/fp16-$dtype.out" \
    || fail "$dtype did not pass --kv-cache-dtype auto to vLLM"
done

# Unknown dtypes are rejected with a clear message and non-zero rc.
if run_q4 reject-int8 fast KV_CACHE_DTYPE=int8_per_token_head; then
  fail "unknown KV_CACHE_DTYPE was accepted for a Qwen4 route"
fi
grep -q "only support KV_CACHE_DTYPE" "$TEST_ROOT/reject-int8.err" \
  || fail "missing unknown-dtype error: $(cat "$TEST_ROOT/reject-int8.err")"

# Explicit FP16 in MODE=safe is also normalized to auto (the SM75 FP16 oracle).
run_q4 safe-fp16 safe KV_CACHE_DTYPE=float16 \
  || fail "MODE=safe Qwen4 print-config failed: $(cat "$TEST_ROOT/safe-fp16.err")"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 KV_CACHE_DTYPE=auto ' "$TEST_ROOT/safe-fp16.out" \
  || fail "safe float16 was not normalized: $(grep 'Effective launch env' "$TEST_ROOT/safe-fp16.out" || true)"

# Leaving KV_CACHE_DTYPE unset falls back to vLLM's "auto" (FP16 on SM75) and works.
run_q4 unset-default fast KV_CACHE_DTYPE= || fail "unset KV_CACHE_DTYPE rejected: $(cat "$TEST_ROOT/unset-default.err")"
# "auto" is accepted.
run_q4 auto-dtype normal KV_CACHE_DTYPE=auto || fail "KV_CACHE_DTYPE=auto rejected: $(cat "$TEST_ROOT/auto-dtype.err")"

echo "launcher_qwen4_kv_dtype_ok"
