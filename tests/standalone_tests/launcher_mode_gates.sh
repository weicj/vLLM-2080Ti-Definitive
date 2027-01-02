#!/usr/bin/env bash
# CPU-only mode-gate / tier-policy regression test for launcher.sh.
# No GPU, no Docker daemon, no real model weights: all routes use temporary
# fake fixtures and a fake nvidia-smi.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
TEST_ROOT=$(mktemp -d)
trap 'rm -rf "$TEST_ROOT"' EXIT

FAKE_BIN="$TEST_ROOT/bin"
mkdir -p "$FAKE_BIN"
cat > "$FAKE_BIN/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  *compute_cap*)
    case "$*" in *0,1,2,3*|*0,1,2,3,*) printf '7.5\n7.5\n7.5\n7.5\n' ;; *) printf '7.5\n7.5\n' ;; esac
    ;;
  *uuid*) printf 'GPU-00000000-0000-0000-0000-000000000000\n' ;;
  topo\ -m)
    printf '        GPU0    GPU1    GPU2    GPU3\n'
    printf 'GPU0     X      PIX     SYS     SYS\n'
    printf 'GPU1    PIX      X      SYS     SYS\n'
    printf 'GPU2    SYS     SYS      X      PIX\n'
    printf 'GPU3    SYS     SYS     PIX      X\n'
    ;;
  topo\ -p2p\ *)
    printf '        GPU0    GPU1    GPU2    GPU3\n'
    printf 'GPU0     X      OK      CNS     CNS\n'
    printf 'GPU1    OK       X      CNS     CNS\n'
    printf 'GPU2    CNS     CNS      X      OK\n'
    printf 'GPU3    CNS     CNS     OK       X\n'
    ;;
  *) printf 'GPU-test\n' ;;
esac
EOF
chmod +x "$FAKE_BIN/nvidia-smi"

# Fake Qwen4 NVFP4-RadixArk checkpoint + DFlash2 draft checkpoint.
MODEL_DIR="$TEST_ROOT/qwen4"
DRAFT_DIR="$TEST_ROOT/draft"
mkdir -p "$MODEL_DIR" "$DRAFT_DIR"
cat > "$MODEL_DIR/config.json" <<'JSON'
{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"max_position_embeddings":1048576,"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantization":{"quant_method":"nvfp4"}}}
JSON
cat > "$DRAFT_DIR/config.json" <<'JSON'
{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
JSON

MUSE_MODEL_DIR="$TEST_ROOT/muse"
mkdir -p "$MUSE_MODEL_DIR"
cat > "$MUSE_MODEL_DIR/config.json" <<'JSON'
{"model_type":"muse_glimmer","architectures":["MuseGlimmerForConditionalGeneration"]}
JSON

Q4_PROFILE="qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env"
Q4_INT4_PROFILE="qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env"
Q4_FP8_TP2PP2_PROFILE="qwen4-35b-a3b/fp8_w8a16/4x16G/tp2pp2/dflash2-fp8kv-1x1M-text-image.env"
Q4_QUALITY_PROFILE="qwen4-35b-a3b/quality/nvfp4_w4a16/4x16G/tp4/dflash2-fp16kv-2x262K-text-image.env"
MUSE_PROFILE="muse15-30b/int4_w4a8/normal/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

out() { cat "$TEST_ROOT/$1.out"; }
field() {
  grep -m1 -E "^  ${2}:" "$TEST_ROOT/$1.out" || true
}
# Does the printed server command carry a launcher arg and/or env flag?
has_arg() { # has_arg PREFIX --flag
  grep -qE "(^|[[:space:]])$2([[:space:]]|$)" "$TEST_ROOT/$1.out"
}
has_env() { # has_env PREFIX NAME=VALUE
  grep -qF -- " --env $2 " "$TEST_ROOT/$1.out" || grep -qF -- " --env $2" "$TEST_ROOT/$1.out"
}

run_launcher() {
  # Usage: run_launcher OUT_PREFIX [VAR=VALUE ...] -- [launcher args...]
  local prefix=$1
  shift
  local -a envs=() args=()
  while (($#)); do
    if [[ "$1" == -- ]]; then
      shift
      args=("$@")
      break
    fi
    envs+=("$1")
    shift
  done
  env -i PATH="$FAKE_BIN:$PATH" HOME="$HOME" \
    LOG_DIR="$TEST_ROOT/logs-${prefix}" \
    "${envs[@]}" \
    bash "$ROOT/launcher.sh" "${args[@]}" >"$TEST_ROOT/$prefix.out" 2>"$TEST_ROOT/$prefix.err"
}

run_q4() {
  # Usage: run_q4 NAME MODE [VAR=VALUE ...]
  local name=$1 mode=$2
  shift 2
  run_launcher "$name" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
    PROFILE="$Q4_PROFILE" "$@" -- --print-config --mode "$mode"
}

# ---------------------------------------------------------------------------
# (a) default (no MODE) equals old fast; explicit axes printed in --print-config
# ---------------------------------------------------------------------------
run_launcher default-nvfp4 \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" -- --print-config \
  || fail "default Qwen4 NVFP4 print-config failed: $(cat "$TEST_ROOT/default-nvfp4.err")"
grep -q '^  Safety diagnostics:   0 (source: default)' "$TEST_ROOT/default-nvfp4.out" || fail "default safety diagnostics"
grep -q '^  Graph policy:         auto (source: default) -> FULL_DECODE_ONLY' "$TEST_ROOT/default-nvfp4.out" || fail "default graph policy"
grep -q '^  Live metrics:         1 (DISABLE_LOG_STATS=0)' "$TEST_ROOT/default-nvfp4.out" || fail "default live metrics"
grep -q '^  Legacy mode preset:   none' "$TEST_ROOT/default-nvfp4.out" || fail "default legacy preset line"
! grep -q 'disable-log-stats' "$TEST_ROOT/default-nvfp4.out" || fail "default unexpectedly disabled log stats"
grep -q '^  Effective launch env: ENFORCE_EAGER=0 KV_CACHE_DTYPE=nvfp4 SPECULATIVE_METHOD=dflash SPECULATIVE_TOKENS=7' "$TEST_ROOT/default-nvfp4.out" \
  || fail "default derived env: $(field default-nvfp4 'Effective launch env')"
has_arg default-nvfp4 --enable-hc-sp || fail "default Qwen4 NVFP4 route lost HC-SP"
grep -A1 -Fq -- '--compilation-config' "$TEST_ROOT/default-nvfp4.out" || fail "default Qwen4 NVFP4 route lost compilation config"

# Legacy MODE presets translate with a deprecation warning and never export MODE.
for mode in fast aggressive; do
  run_q4 "$mode" "$mode" || fail "Qwen4 NVFP4 print-config failed in MODE=$mode: $(cat "$TEST_ROOT/$mode.err")"
  grep -q "^  Legacy mode preset:   $mode (source: cli)" "$TEST_ROOT/$mode.out" || fail "legacy preset not printed in MODE=$mode"
  grep -q "WARNING: legacy MODE=$mode (cli) is deprecated" "$TEST_ROOT/$mode.err" || fail "legacy deprecation warning missing in MODE=$mode"
done
# legacy --mode normal keeps the conservative graph policy and tuning/HC-SP off
# but no longer rejects a profile-chosen quantized KV route.
run_launcher normal-nvfp4 \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" -- --print-config --mode normal \
  || fail "legacy normal rejected NVFP4 KV: $(cat "$TEST_ROOT/normal-nvfp4.err")"
grep -q '^  Graph policy:         default (source: preset) -> PIECEWISE' "$TEST_ROOT/normal-nvfp4.out" || fail "legacy normal graph policy"
grep -q '^  Qwen4 SM75 tuning:    0 (resolved:' "$TEST_ROOT/normal-nvfp4.out" || fail "legacy normal tuning axis"
grep -q '^  Qwen4 HC-SP:          0$' "$TEST_ROOT/normal-nvfp4.out" || fail "legacy normal HC-SP axis"
! has_arg normal-nvfp4 --enable-hc-sp || fail "legacy normal enabled HC-SP"
if grep -q 'FULL_DECODE_ONLY' "$TEST_ROOT/normal-nvfp4.out"; then fail "legacy normal inherited FULL_DECODE_ONLY"; fi

# ---------------------------------------------------------------------------
# (b) explicit graph policies, live metrics, and safety diagnostics
# ---------------------------------------------------------------------------
run_launcher graph-default \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" QWEN4_HC_SP=0 -- --print-config --graph-policy default \
  || fail "GRAPH_POLICY=default print-config failed: $(cat "$TEST_ROOT/graph-default.err")"
grep -q '^  Graph policy:         default (source: cli) -> PIECEWISE' "$TEST_ROOT/graph-default.out" || fail "explicit default graph policy"
has_arg graph-default --compilation-config || fail "GRAPH_POLICY=default missing compilation config"
! has_arg graph-default --enable-hc-sp || fail "GRAPH_POLICY=default unexpectedly enabled HC-SP"

run_launcher graph-eager \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --graph-policy eager \
  || fail "GRAPH_POLICY=eager print-config failed: $(cat "$TEST_ROOT/graph-eager.err")"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 ' "$TEST_ROOT/graph-eager.out" || fail "GRAPH_POLICY=eager ENFORCE_EAGER"
has_arg graph-eager --enforce-eager || fail "GRAPH_POLICY=eager missing --enforce-eager"
! has_arg graph-eager --compilation-config || fail "GRAPH_POLICY=eager emitted compilation config"

run_launcher graph-explicit \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --graph-policy piecewise \
  || fail "GRAPH_POLICY=piecewise print-config failed: $(cat "$TEST_ROOT/graph-explicit.err")"
grep -A1 -Fq -- '--compilation-config' "$TEST_ROOT/graph-explicit.out" || fail "GRAPH_POLICY=piecewise missing compilation config"
grep -Fq 'PIECEWISE' "$TEST_ROOT/graph-explicit.out" || fail "GRAPH_POLICY=piecewise not reflected"

run_launcher graph-fdo \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --graph-policy full_decode_only \
  || fail "GRAPH_POLICY=full_decode_only print-config failed: $(cat "$TEST_ROOT/graph-fdo.err")"
grep -Fq 'FULL_DECODE_ONLY' "$TEST_ROOT/graph-fdo.out" || fail "GRAPH_POLICY=full_decode_only not reflected"

# Unsupported explicit graph policy fails fast.
run_launcher graph-unsupported \
  MODEL_DIR="$MUSE_MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$MUSE_PROFILE" -- --print-config --graph-policy full_and_piecewise \
  >/dev/null 2>&1 && fail "Muse accepted GRAPH_POLICY=full_and_piecewise" || true
grep -q 'GRAPH_POLICY=full_and_piecewise is not supported' "$TEST_ROOT/graph-unsupported.err" || fail "unsupported graph policy message"
run_launcher graph-bogus \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --graph-policy bogus \
  >/dev/null 2>&1 && fail "bogus GRAPH_POLICY accepted" || true
grep -q 'GRAPH_POLICY must be' "$TEST_ROOT/graph-bogus.err" || fail "invalid graph policy message"

# LIVE_METRICS=0 emits --disable-log-stats; explicit COMIPILATION_CONFIG_JSON wins
# over GRAPH_POLICY; conflicting explicit graph policy + COMPILATION_CONFIG_JSON
# fails fast.
run_launcher live-metrics-off \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --no-live-metrics \
  || fail "LIVE_METRICS=0 print-config failed: $(cat "$TEST_ROOT/live-metrics-off.err")"
grep -q '^  Live metrics:         0 (DISABLE_LOG_STATS=1)' "$TEST_ROOT/live-metrics-off.out" || fail "LIVE_METRICS=0 label"
has_arg live-metrics-off --disable-log-stats || fail "LIVE_METRICS=0 missing --disable-log-stats"

run_launcher legacy-disable-log-stats \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" DISABLE_LOG_STATS=0 -- --print-config \
  || fail "legacy DISABLE_LOG_STATS=0 print-config failed"
grep -q '^  Live metrics:         1 (DISABLE_LOG_STATS=0)' "$TEST_ROOT/legacy-disable-log-stats.out" || fail "legacy DISABLE_LOG_STATS=0 mapping"
grep -q 'DISABLE_LOG_STATS=0 is deprecated; use LIVE_METRICS=1' "$TEST_ROOT/legacy-disable-log-stats.err" || fail "legacy DISABLE_LOG_STATS warning"
run_launcher live-metrics-conflict \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" LIVE_METRICS=0 DISABLE_LOG_STATS=0 -- --print-config \
  >/dev/null 2>&1 && fail "LIVE_METRICS/DISABLE_LOG_STATS conflict accepted" || true
grep -q 'LIVE_METRICS=0 conflicts with legacy DISABLE_LOG_STATS=0' "$TEST_ROOT/live-metrics-conflict.err" || fail "live metrics conflict message"

run_launcher compile-custom \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"PIECEWISE"}' \
  -- --print-config --graph-policy default \
  || fail "COMPILATION_CONFIG_JSON with matching GRAPH_POLICY=default failed"
grep -A1 -Fq -- '--compilation-config' "$TEST_ROOT/compile-custom.out" || fail "custom compilation config lost"
run_launcher compile-conflict \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  -- --print-config --graph-policy piecewise >/dev/null 2>&1 && fail "conflicting GRAPH_POLICY/COMPILATION_CONFIG_JSON accepted" || true
grep -q 'GRAPH_POLICY=piecewise conflicts with COMPILATION_CONFIG_JSON' "$TEST_ROOT/compile-conflict.err" || fail "compile conflict message"

# Explicit safety diagnostics: strict fail-fast on conflicting direct fields.
run_launcher safety-conflict \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" -- --print-config --safety-diagnostics --graph-policy piecewise \
  >/dev/null 2>&1 && fail "SAFETY_DIAGNOSTICS=1 conflict accepted" || true
grep -q 'SAFETY_DIAGNOSTICS=1: GRAPH_POLICY=piecewise conflicts' "$TEST_ROOT/safety-conflict.err" || fail "safety strict conflict message"
# Clean explicit safety run on a no-spec FP16-KV route (Qwen4 int4 profile minus
# speculative decoding): no conflicting explicit fields.
safety_profile="$TEST_ROOT/safety-clean.env"
grep -v -E '^(SPECULATIVE_|MODE=|KV_CACHE_DTYPE=)' "$ROOT/profiles/$Q4_INT4_PROFILE" > "$safety_profile"
printf '%s\n' 'KV_CACHE_DTYPE=float16' 'SPECULATIVE_METHOD=none' 'SPECULATIVE_TOKENS=0' >> "$safety_profile"
run_launcher safety-clean \
  MODEL_DIR="$MODEL_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --safety-diagnostics \
  --unset SPECULATIVE_METHOD --unset SPECULATIVE_TOKENS --unset KV_CACHE_DTYPE --set KV_CACHE_DTYPE=float16 --set SPECULATIVE_METHOD=none --set SPECULATIVE_TOKENS=0 \
  || fail "SAFETY_DIAGNOSTICS=1 clean run failed: $(cat "$TEST_ROOT/safety-clean.err")"
grep -q '^  Safety diagnostics:   1 (source: cli)' "$TEST_ROOT/safety-clean.out" || fail "safety source label"
grep -q '^  Graph policy:         eager (source: preset) -> eager' "$TEST_ROOT/safety-clean.out" || fail "safety eager graph"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0' "$TEST_ROOT/safety-clean.out" \
  || fail "safety effective env"
grep -Fq -- '--enforce-eager' "$TEST_ROOT/safety-clean.out" || fail "safety missing --enforce-eager"
! grep -Fq -- '--compilation-config' "$TEST_ROOT/safety-clean.out" || fail "safety emitted compilation config"
! grep -Fq -- '--enable-hc-sp' "$TEST_ROOT/safety-clean.out" || fail "safety emitted --enable-hc-sp"
# clean explicit safety has no conflicting user fields; route-derived defaults
# are forced off with a notice if they differ.
! grep -q 'conflicts with SAFETY_DIAGNOSTICS=1' "$TEST_ROOT/safety-clean.err" || fail "safety clean reported strict conflicts"

# Legacy --mode safe remains force-with-warning for compatibility.
run_launcher safe-legacy \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" \
  KV_CACHE_DTYPE=nvfp4 SPECULATIVE_METHOD=mtp SPECULATIVE_TOKENS=4 MTP_K=4 \
  COMPILATION_CONFIG_JSON='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  SERVICE_SCOPE=lan CUSTOM_ALL_REDUCE_MODE=auto \
  -- --print-config --mode safe \
  || fail "legacy --mode safe must exit 0: $(cat "$TEST_ROOT/safe-legacy.err")"
grep -q 'SAFETY DIAGNOSTICS — DIAGNOSTIC / QUALITY ORACLE ONLY — NOT FOR PRODUCTION' "$TEST_ROOT/safe-legacy.out" || fail "safe banner missing"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0' "$TEST_ROOT/safe-legacy.out" \
  || fail "legacy safe effective env"
grep -q 'WARNING: SAFETY_DIAGNOSTICS=1 overrides conflicting settings' "$TEST_ROOT/safe-legacy.err" || fail "legacy safe conflict warning missing"
grep -q 'KV_CACHE_DTYPE=nvfp4->float16' "$TEST_ROOT/safe-legacy.err" || fail "legacy safe KV conflict"
! grep -Fq -- '--enable-hc-sp' "$TEST_ROOT/safe-legacy.out" || fail "legacy safe enabled HC-SP"
! grep -Fq -- '--speculative-config' "$TEST_ROOT/safe-legacy.out" || fail "legacy safe emitted speculative config"
! grep -Fq -- '--compilation-config' "$TEST_ROOT/safe-legacy.out" || fail "legacy safe emitted compilation config"
grep -Fq -- '--enforce-eager' "$TEST_ROOT/safe-legacy.out" || fail "legacy safe missing --enforce-eager"

# Quality uses DCP2 + DFlash2; safe diagnostics must drop DCP2 instead of
# failing route validation. Both legacy --mode safe and direct
# SAFETY_DIAGNOSTICS=1 must behave the same for profile-supplied values.
run_launcher safe-quality-legacy \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_QUALITY_PROFILE" \
  -- --print-config --mode safe \
  || fail "legacy --mode safe Quality failed: $(cat "$TEST_ROOT/safe-quality-legacy.err")"
grep -q 'WARNING: SAFETY_DIAGNOSTICS=1 overrides conflicting settings' "$TEST_ROOT/safe-quality-legacy.err" || fail "safe Quality conflict warning missing"
grep -q 'DECODE_CONTEXT_PARALLEL_SIZE=2->unset' "$TEST_ROOT/safe-quality-legacy.err" || fail "safe Quality DCP2 conflict notice missing"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0' "$TEST_ROOT/safe-quality-legacy.out" || fail "safe Quality effective env"
! grep -Fq -- '--decode-context-parallel-size' "$TEST_ROOT/safe-quality-legacy.out" || fail "safe Quality kept DCP2"
! grep -Fq -- '--speculative-config' "$TEST_ROOT/safe-quality-legacy.out" || fail "safe Quality emitted speculative config"
! grep -Fq -- '--enable-hc-sp' "$TEST_ROOT/safe-quality-legacy.out" || fail "safe Quality enabled HC-SP"
grep -Fq -- '--enforce-eager' "$TEST_ROOT/safe-quality-legacy.out" || fail "safe Quality missing --enforce-eager"

run_launcher safe-quality-direct \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_QUALITY_PROFILE" \
  -- --print-config --safety-diagnostics \
  || fail "direct SAFETY_DIAGNOSTICS=1 Quality failed: $(cat "$TEST_ROOT/safe-quality-direct.err")"
grep -q 'DECODE_CONTEXT_PARALLEL_SIZE=2->unset' "$TEST_ROOT/safe-quality-direct.err" || fail "direct safe Quality DCP2 conflict notice missing"
! grep -Fq -- '--decode-context-parallel-size' "$TEST_ROOT/safe-quality-direct.out" || fail "direct safe Quality kept DCP2"

run_launcher safety-quality-spec-tokens \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_QUALITY_PROFILE" \
  -- --print-config --safety-diagnostics --set SPECULATIVE_TOKENS=7 \
  >/dev/null 2>&1 && fail "explicit SAFETY_DIAGNOSTICS=1 accepted SPECULATIVE_TOKENS=7" || true
grep -q 'SAFETY_DIAGNOSTICS=1: SPECULATIVE_TOKENS=7 conflicts' "$TEST_ROOT/safety-quality-spec-tokens.err" || fail "explicit SPECULATIVE_TOKENS conflict message"

run_launcher safety-quality-none-spec-tokens \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_QUALITY_PROFILE" \
  -- --print-config --safety-diagnostics --set SPECULATIVE_METHOD=none --set SPECULATIVE_TOKENS=7 \
  >/dev/null 2>&1 && fail "explicit SAFETY_DIAGNOSTICS=1 accepted tokens with method=none" || true
grep -q 'SAFETY_DIAGNOSTICS=1: SPECULATIVE_TOKENS=7 conflicts' "$TEST_ROOT/safety-quality-none-spec-tokens.err" || fail "tokens conflict under method=none message"

# ---------------------------------------------------------------------------
# (c) Qwen4-specific axes: tuning and HC-SP on the validated TP2/PP1 route
# ---------------------------------------------------------------------------
run_launcher fast-int4 \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config \
  || fail "Qwen4 int4 print-config failed: $(cat "$TEST_ROOT/fast-int4.err")"
grep -q '^  Graph policy:         auto (source: default) -> FULL_DECODE_ONLY' "$TEST_ROOT/fast-int4.out" || fail "int4 graph policy"
grep -q '^  Qwen4 SM75 tuning:    auto (resolved: 1)' "$TEST_ROOT/fast-int4.out" || fail "int4 tuning auto resolved"
grep -q '^  Qwen4 HC-SP:          auto' "$TEST_ROOT/fast-int4.out" || fail "int4 HC-SP auto"
grep -q '^  Qwen4 WMMA decode indexer: 0' "$TEST_ROOT/fast-int4.out" || fail "int4 WMMA decode indexer default"
has_arg fast-int4 --enable-hc-sp || fail "int4 auto HC-SP missing"
has_arg fast-int4 --compilation-config || fail "int4 compilation config missing"
grep -Fq 'FULL_DECODE_ONLY' "$TEST_ROOT/fast-int4.out" || fail "int4 FULL_DECODE_ONLY missing"

run_launcher wmma-enables-tuning \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" QWEN4_QSA_INDEXER_DECODE_WMMA=1 -- --print-config \
  || fail "Qwen4 WMMA auto-tuning print-config failed: $(cat "$TEST_ROOT/wmma-enables-tuning.err")"
grep -q '^  Qwen4 SM75 tuning:    1 (resolved: 1)' "$TEST_ROOT/wmma-enables-tuning.out" \
  || fail "WMMA=1 did not enable Qwen4 SM75 tuning"
grep -q '^  Qwen4 WMMA decode indexer: 1' "$TEST_ROOT/wmma-enables-tuning.out" \
  || fail "WMMA=1 not retained after enabling tuning"

run_launcher wmma-tuning-off \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" QWEN4_SM75_TUNING=0 QWEN4_QSA_INDEXER_DECODE_WMMA=1 \
  -- --print-config \
  || fail "Qwen4 WMMA with tuning off print-config failed: $(cat "$TEST_ROOT/wmma-tuning-off.err")"
grep -q '^  Qwen4 SM75 tuning:    0 (resolved: 0)' "$TEST_ROOT/wmma-tuning-off.out" \
  || fail "tuning=0 was not preserved with WMMA=1"
grep -q '^  Qwen4 WMMA decode indexer: 0' "$TEST_ROOT/wmma-tuning-off.out" \
  || fail "tuning=0 did not disable QWEN4_QSA_INDEXER_DECODE_WMMA"
grep -q 'QWEN4_SM75_TUNING=0 disables QWEN4_QSA_INDEXER_DECODE_WMMA' "$TEST_ROOT/wmma-tuning-off.err" \
  || fail "tuning-off WMMA dependency warning missing"

run_launcher wmma-ineligible-fallback \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" KV_CACHE_DTYPE=bfloat16 QWEN4_QSA_INDEXER_DECODE_WMMA=1 \
  -- --print-config \
  || fail "ineligible WMMA route should fall back, not fail: $(cat "$TEST_ROOT/wmma-ineligible-fallback.err")"
grep -q '^  Qwen4 SM75 tuning:    auto (resolved: 0)' "$TEST_ROOT/wmma-ineligible-fallback.out" \
  || fail "ineligible WMMA route should keep tuning auto/off"
grep -q '^  Qwen4 WMMA decode indexer: 0' "$TEST_ROOT/wmma-ineligible-fallback.out" \
  || fail "ineligible WMMA route did not disable WMMA"
grep -q 'not Qwen4 SM75-tuning eligible; disabling QWEN4_QSA_INDEXER_DECODE_WMMA' "$TEST_ROOT/wmma-ineligible-fallback.err" \
  || fail "ineligible WMMA fallback warning missing"

run_launcher wmma-set-cli \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --set QWEN4_QSA_INDEXER_DECODE_WMMA=1 \
  || fail "--set WMMA=1 print-config failed: $(cat "$TEST_ROOT/wmma-set-cli.err")"
grep -q '^  Qwen4 SM75 tuning:    1 (resolved: 1)' "$TEST_ROOT/wmma-set-cli.out" \
  || fail "--set WMMA=1 did not enable Qwen4 SM75 tuning"
grep -q '^  Qwen4 WMMA decode indexer: 1' "$TEST_ROOT/wmma-set-cli.out" \
  || fail "--set WMMA=1 not retained"

run_launcher tuning-off \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" QWEN4_SM75_TUNING=0 -- --print-config \
  || fail "QWEN4_SM75_TUNING=0 failed: $(cat "$TEST_ROOT/tuning-off.err")"
grep -q '^  Qwen4 SM75 tuning:    0 (resolved: 0)' "$TEST_ROOT/tuning-off.out" || fail "tuning off label"
has_arg tuning-off --enable-hc-sp || true

run_launcher hcsp-off \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" QWEN4_HC_SP=0 -- --print-config \
  || fail "QWEN4_HC_SP=0 failed: $(cat "$TEST_ROOT/hcsp-off.err")"
! has_arg hcsp-off --enable-hc-sp || fail "QWEN4_HC_SP=0 still enabled HC-SP"

for key in QWEN4_SM75_TUNING QWEN4_HC_SP GRAPH_POLICY SAFETY_DIAGNOSTICS LIVE_METRICS; do
  run_launcher "bogus-$key" \
    MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
    PROFILE="$Q4_INT4_PROFILE" "$key=bogus" -- --print-config \
    >/dev/null 2>&1 && fail "$key=bogus accepted" || true
done

# Qwen4 TP2xPP2: HC-SP is off by default (PP1-only validated path).
run_launcher tp2pp2-default \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_FP8_TP2PP2_PROFILE" -- --print-config \
  || fail "TP2PP2 default print-config failed: $(cat "$TEST_ROOT/tp2pp2-default.err")"
grep -q '^  Qwen4 HC-SP:          auto$' "$TEST_ROOT/tp2pp2-default.out" || fail "TP2PP2 HC-SP axis"
! has_arg tp2pp2-default --enable-hc-sp || fail "TP2PP2 auto must keep HC-SP off"
grep -q '^  Graph policy:         auto (source: default) -> FULL_DECODE_ONLY' "$TEST_ROOT/tp2pp2-default.out" || fail "TP2PP2 graph policy"

# The runtime rejects --enable-hc-sp when PP!=1; the old experimental opt-in
# produced an invalid launch command. It must fail fast instead.
if run_launcher tp2pp2-hcsp-on \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_FP8_TP2PP2_PROFILE" QWEN4_HC_SP=1 -- --print-config \
  >/dev/null 2>&1; then
  fail "TP2PP2 QWEN4_HC_SP=1 must fail fast"
fi
grep -q 'QWEN4_HC_SP=1 requires a PP1 Qwen4 route' "$TEST_ROOT/tp2pp2-hcsp-on.err" \
  || fail "TP2PP2 HC-SP PP1-only error missing: $(cat "$TEST_ROOT/tp2pp2-hcsp-on.err")"
if grep -Fq -- '--enable-hc-sp' "$TEST_ROOT/tp2pp2-hcsp-on.out"; then
  fail "TP2PP2 QWEN4_HC_SP=1 still emitted --enable-hc-sp"
fi
grep -q 'Got PP=2, TP=2,' "$TEST_ROOT/tp2pp2-hcsp-on.err" \
  || fail "TP2PP2 HC-SP error must report route values: $(cat "$TEST_ROOT/tp2pp2-hcsp-on.err")"

# Any PP1 Qwen4 route may force HC-SP; only the runtime PP1 limitation is
# enforced (metadata/path eligibility must not block a launchable route).
run_launcher quality-hcsp-on \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1,2,3 \
  PROFILE="$Q4_QUALITY_PROFILE" QWEN4_HC_SP=1 -- --print-config \
  || fail "PP1 Qwen4 QWEN4_HC_SP=1 unexpectedly rejected: $(cat "$TEST_ROOT/quality-hcsp-on.err")"
has_arg quality-hcsp-on --enable-hc-sp || fail "PP1 Qwen4 QWEN4_HC_SP=1 missing --enable-hc-sp"

# Qwen4-specific axes on a non-Qwen4 model fail fast instead of silently no-oping.
run_launcher muse-tuning \
  MODEL_DIR="$MUSE_MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$MUSE_PROFILE" QWEN4_SM75_TUNING=1 -- --print-config >/dev/null 2>&1 && fail "Muse accepted QWEN4_SM75_TUNING=1" || true
grep -q 'QWEN4_SM75_TUNING=1 is only supported for Qwen4' "$TEST_ROOT/muse-tuning.err" || fail "non-Qwen4 tuning message"
run_launcher muse-hcsp \
  MODEL_DIR="$MUSE_MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$MUSE_PROFILE" QWEN4_HC_SP=1 -- --print-config >/dev/null 2>&1 && fail "Muse accepted QWEN4_HC_SP=1" || true
grep -q 'QWEN4_HC_SP=1 is only supported for Qwen4' "$TEST_ROOT/muse-hcsp.err" || fail "non-Qwen4 HC-SP message"
run_launcher muse-wmma \
  MODEL_DIR="$MUSE_MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$MUSE_PROFILE" QWEN4_QSA_INDEXER_DECODE_WMMA=1 -- --print-config >/dev/null 2>&1 && fail "Muse accepted QWEN4_QSA_INDEXER_DECODE_WMMA=1" || true
grep -q 'QWEN4_QSA_INDEXER_DECODE_WMMA=1 is only supported for Qwen4' "$TEST_ROOT/muse-wmma.err" || fail "non-Qwen4 WMMA decode indexer message"

# ---------------------------------------------------------------------------
# (d) removed VLLM_AGGRESSIVE_ALLOWLIST and legacy aliases
# ---------------------------------------------------------------------------
run_launcher allowlist-removed \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" VLLM_AGGRESSIVE_ALLOWLIST=hc_sp_tp2pp2 \
  -- --print-config --mode aggressive >/dev/null 2>&1 && fail "VLLM_AGGRESSIVE_ALLOWLIST accepted" || true
grep -q 'VLLM_AGGRESSIVE_ALLOWLIST was removed' "$TEST_ROOT/allowlist-removed.err" || fail "allowlist removal message"

run_launcher bogus \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" -- --print-config --mode bogus >/dev/null 2>&1 && fail "bogus MODE accepted (rc=0)" || true
grep -q 'invalid MODE=bogus' "$TEST_ROOT/bogus.err" || fail "bogus MODE error message missing: $(cat "$TEST_ROOT/bogus.err")"

run_launcher legacy-stable \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_PROFILE" -- --print-config --mode stable \
  || fail "legacy MODE=stable print-config failed: $(cat "$TEST_ROOT/legacy-stable.err")"
grep -q 'WARNING: MODE=stable is a legacy alias' "$TEST_ROOT/legacy-stable.err" || fail "stable alias warning missing"
grep -q '^  Safety diagnostics:   1 ' "$TEST_ROOT/legacy-stable.out" || fail "stable did not map to SAFETY_DIAGNOSTICS=1"
grep -q '^  Effective launch env: ENFORCE_EAGER=1 KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0' "$TEST_ROOT/legacy-stable.out" \
  || fail "stable alias did not enforce safe derived env"

run_launcher legacy-speed \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --mode speed \
  || fail "legacy MODE=speed print-config failed: $(cat "$TEST_ROOT/legacy-speed.err")"
grep -q 'WARNING: MODE=speed is a legacy alias' "$TEST_ROOT/legacy-speed.err" || fail "speed alias warning missing"
grep -q '^  Graph policy:         default (source: preset) -> PIECEWISE' "$TEST_ROOT/legacy-speed.out" || fail "speed alias graph policy"
grep -q '^  Qwen4 SM75 tuning:    0 (resolved: 0)' "$TEST_ROOT/legacy-speed.out" || fail "speed alias tuning"

# ---------------------------------------------------------------------------
# (e) derived env reset across explicit policy changes / no stickiness
# ---------------------------------------------------------------------------
run_mode_cycle() {
  local label=$1 initial=$2
  ENFORCE_EAGER="$initial" PER_REQUEST_SPEC_DECODE_METRICS=detailed \
    bash -c '
      set -euo pipefail
      source "$1"
      init_config_registry
      register_env_config_overrides
      SPECULATIVE_METHOD=dflash
      SPECULATIVE_TOKENS=7
      MODEL_FAMILY=qwen4_moe
      apply_speculative_runtime_defaults
      SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=auto LIVE_METRICS=1; apply_runtime_policy
      printf "fast: E=%s L=%s M=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${PER_REQUEST_SPEC_DECODE_METRICS:-}"
      SAFETY_DIAGNOSTICS=1 LIVE_METRICS=1; apply_runtime_policy
      printf "safe: E=%s L=%s KV=%s SPEC=%s TOK=%s M=%s PRE=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${KV_CACHE_DTYPE:-}" "${SPECULATIVE_METHOD:-}" "${SPECULATIVE_TOKENS:-}" "${PER_REQUEST_SPEC_DECODE_METRICS:-}" "${DISABLE_PREFIX_CACHING:-}"
      SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=auto LIVE_METRICS=1; apply_runtime_policy
      printf "fast2: E=%s L=%s SPEC=%s TOK=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${SPECULATIVE_METHOD:-}" "${SPECULATIVE_TOKENS:-}"
      SPECULATIVE_METHOD=dflash
      SPECULATIVE_TOKENS=7
      apply_speculative_runtime_defaults
      SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=auto LIVE_METRICS=1; apply_runtime_policy
      printf "fast3: M=%s\n" "${PER_REQUEST_SPEC_DECODE_METRICS:-}"
      SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=default LIVE_METRICS=0 QWEN4_SM75_TUNING=0 QWEN4_HC_SP=0; apply_runtime_policy
      printf "normal: E=%s L=%s G=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${GRAPH_POLICY:-}"
      SAFETY_DIAGNOSTICS=1 LIVE_METRICS=0 GRAPH_POLICY=eager; apply_runtime_policy
      printf "safe2: E=%s L=%s G=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${GRAPH_POLICY:-}"
      SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=auto LIVE_METRICS=1; apply_runtime_policy
      printf "fast4: E=%s L=%s G=%s\n" "${ENFORCE_EAGER:-}" "${DISABLE_LOG_STATS:-}" "${GRAPH_POLICY:-}"
    ' _ "$ROOT/launcher.sh" > "$TEST_ROOT/cycle-$label.out" 2> "$TEST_ROOT/cycle-$label.err"
  grep -qx 'fast: E=0 L=0 M=detailed' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label fast (initial E=$initial): $(cat "$TEST_ROOT/cycle-$label.out")"
      grep -qx 'safe: E=1 L=0 KV=auto SPEC=none TOK=0 M= PRE=1' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label safe: $(cat "$TEST_ROOT/cycle-$label.out")"
  grep -qx 'fast2: E=0 L=0 SPEC=none TOK=0' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label fast2: $(cat "$TEST_ROOT/cycle-$label.out")"
  grep -qx 'fast3: M=detailed' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label fast3"
  grep -qx 'normal: E=0 L=1 G=default' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label normal: $(cat "$TEST_ROOT/cycle-$label.out")"
  grep -qx 'safe2: E=1 L=1 G=eager' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label safe2: $(cat "$TEST_ROOT/cycle-$label.out")"
  grep -qx 'fast4: E=0 L=0 G=auto' "$TEST_ROOT/cycle-$label.out" || fail "cycle-$label fast4: $(cat "$TEST_ROOT/cycle-$label.out")"
}
run_mode_cycle zero 0
run_mode_cycle one 1

# Explicit CLI overrides win over defaults; safety diagnostics fail fast on
# direct conflicts instead of silently overriding (legacy --mode safe keeps
# force-with-warning).
run_launcher cli-override \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" -- --print-config --graph-policy default --no-live-metrics \
  || fail "CLI override print-config failed: $(cat "$TEST_ROOT/cli-override.err")"
grep -q '^  Graph policy:         default (source: cli) -> PIECEWISE' "$TEST_ROOT/cli-override.out" || fail "CLI graph policy override"
grep -q '^  Live metrics:         0 (DISABLE_LOG_STATS=1)' "$TEST_ROOT/cli-override.out" || fail "CLI live metrics override"

run_launcher env-graph-bogus \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" GRAPH_POLICY=bogus -- --print-config >/dev/null 2>&1 && fail "env GRAPH_POLICY=bogus accepted" || true

# Exported env ENFORCE_EAGER is a derived value and ignored in graph auto mode.
run_launcher env-enforce \
  MODEL_DIR="$MODEL_DIR" SPECULATIVE_MODEL="$DRAFT_DIR" GPU_DEVICES=0,1 \
  PROFILE="$Q4_INT4_PROFILE" ENFORCE_EAGER=1 -- --print-config \
  || fail "env ENFORCE_EAGER print-config failed"
grep -q '^  Effective launch env: ENFORCE_EAGER=0 ' "$TEST_ROOT/env-enforce.out" || fail "env ENFORCE_EAGER stuck in graph auto: $(field env-enforce 'Effective launch env')"

# ---------------------------------------------------------------------------
# (f) validate_runtime_policy direct checks (source launcher functions)
# ---------------------------------------------------------------------------
bash -c '
  set -euo pipefail
  source "$1"
  fail=0
  expect_rc() {
    local want=$1 label=$2
    shift 2
    local rc=0
    ( "$@" ) >/dev/null 2>&1 || rc=$?
    if [[ "$want" == 0 && "$rc" != 0 ]]; then echo "expected pass: $label (rc=$rc)" >&2; fail=1; fi
    if [[ "$want" != 0 && "$rc" == 0 ]]; then echo "expected fail: $label" >&2; fail=1; fi
  }
  expect_rc 1 "bogus MODE" env MODE=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus safety" env SAFETY_DIAGNOSTICS=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus graph" env GRAPH_POLICY=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus tuning" env QWEN4_SM75_TUNING=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus qsa prefill" env QWEN4_QSA_PREFILL=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus qwen4 wmma decode indexer" env QWEN4_QSA_INDEXER_DECODE_WMMA=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus hcsp" env QWEN4_HC_SP=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "bogus live" env LIVE_METRICS=bogus bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "safe quantized kv" env SAFETY_DIAGNOSTICS=1 ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=fp8 bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "safe speculative" env SAFETY_DIAGNOSTICS=1 ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=mtp SPECULATIVE_TOKENS=4 bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "safe compile" env SAFETY_DIAGNOSTICS=1 ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 COMPILATION_CONFIG_JSON="{\"mode\":0}" bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "safe without eager" env SAFETY_DIAGNOSTICS=1 ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 0 "safe clean" env SAFETY_DIAGNOSTICS=1 ENFORCE_EAGER=1 GRAPH_POLICY=eager ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 0 "auto clean" env SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=auto bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 0 "safe clears non-looped DCP2" env SAFETY_DIAGNOSTICS=1 ENFORCE_EAGER=1 GRAPH_POLICY=eager ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 DECODE_CONTEXT_PARALLEL_SIZE=2 bash -c "source \"$1\"; apply_runtime_policy; [[ -z \"\${DECODE_CONTEXT_PARALLEL_SIZE:-}\" ]]"
  expect_rc 0 "safe keeps looped DCP2" env SAFETY_DIAGNOSTICS=1 ENFORCE_EAGER=1 GRAPH_POLICY=eager ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 DECODE_CONTEXT_PARALLEL_SIZE=2 QWEN4_LOOP=1 bash -c "source \"$1\"; apply_runtime_policy; [[ \"\${DECODE_CONTEXT_PARALLEL_SIZE:-}\" == 2 ]]"
  expect_rc 0 "safe sanitizes SM75 tuning env" env SAFETY_DIAGNOSTICS=1 ENFORCE_EAGER=1 GRAPH_POLICY=eager ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 VLLM_QWEN4_SM75_TUNING=1 VLLM_SM75_QSA_ATTN_CUDA=1 VLLM_SM75_QSA_INDEXER_CUBLAS=1 VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1 VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1 VLLM_QWEN4_SM75_STRIDED_GDN_VERIFY=1 VLLM_QWEN4_SM75_GDN_WARPS=2 VLLM_SM75_KV_SCALE_FILE=/tmp/stale.json VLLM_SM75_KV_CALIBRATE_OUT=/tmp/stale-calib.json bash -c "source \"$1\"; apply_runtime_policy; [[ \"\${VLLM_QWEN4_SM75_TUNING:-}\" == 0 && \"\${VLLM_SM75_QSA_ATTN_CUDA:-}\" == 0 && \"\${VLLM_SM75_QSA_INDEXER_CUBLAS:-}\" == 0 && \"\${VLLM_SM75_QSA_INDEXER_DECODE_WMMA:-}\" == 0 && \"\${VLLM_QWEN4_SM75_FUSED_FRAGMENTS:-}\" == 0 && \"\${VLLM_QWEN4_SM75_STRIDED_GDN_VERIFY:-}\" == 0 && -z \"\${VLLM_QWEN4_SM75_GDN_WARPS:-}\" && -z \"\${VLLM_SM75_KV_SCALE_FILE:-}\" && -z \"\${VLLM_SM75_KV_CALIBRATE_OUT:-}\" ]]"
  expect_rc 0 "wmma auto-enables tuning" env MODEL_FAMILY=qwen4_moe QWEN4_QSA_INDEXER_DECODE_WMMA=1 bash -c "source \"$1\"; register_env_config_overrides; qwen4_sm75_route_eligibility() { QWEN4_SM75_TUNING_ELIGIBLE=1; return 0; }; apply_runtime_policy; [[ \"\${QWEN4_SM75_TUNING}\" == 1 && \"\${QWEN4_QSA_INDEXER_DECODE_WMMA}\" == 1 ]]"
  expect_rc 0 "tuning off auto-disables wmma" env MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=0 QWEN4_QSA_INDEXER_DECODE_WMMA=1 bash -c "source \"$1\"; register_env_config_overrides; qwen4_sm75_route_eligibility() { QWEN4_SM75_TUNING_ELIGIBLE=1; return 0; }; apply_runtime_policy; [[ \"\${QWEN4_SM75_TUNING}\" == 0 && \"\${QWEN4_QSA_INDEXER_DECODE_WMMA}\" == 0 ]]"
  expect_rc 1 "safe rejects qwen4 wmma decode indexer" env SAFETY_DIAGNOSTICS=1 ENFORCE_EAGER=1 GRAPH_POLICY=eager ENABLE_PREFIX_CACHING=0 DISABLE_PREFIX_CACHING=1 KV_CACHE_DTYPE=float16 SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0 QWEN4_QSA_INDEXER_DECODE_WMMA=1 bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "unsupported graph" env MODEL_FAMILY=gemma4 GRAPH_POLICY=full_and_piecewise bash -c "source \"$1\"; validate_runtime_policy"
  expect_rc 1 "allowlist removed" env VLLM_AGGRESSIVE_ALLOWLIST=full_decode_only bash -c "source \"$1\"; validate_runtime_policy"
  exit "$fail"
' _ "$ROOT/launcher.sh" || fail "validate_runtime_policy direct checks failed"

bash -c '
  set -euo pipefail
  source "$1"
  qwen4_sm75_route_eligibility() { QWEN4_SM75_TUNING_ELIGIBLE=1; return 0; }
  MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=auto QWEN4_QSA_INDEXER_DECODE_WMMA=0
  menu_select() {
    if [[ "${QWEN4_QSA_INDEXER_DECODE_WMMA:-0}" == 0 ]]; then
      printf "%s\n" "Qwen4 WMMA decode indexer: off"
    else
      printf "Return\n"
    fi
  }
  prompt_segmented() { printf "1\n"; }
  save_manager_state() { :; }
  select_qwen4_runtime_menu
  [[ "$QWEN4_SM75_TUNING" == 1 && "$QWEN4_QSA_INDEXER_DECODE_WMMA" == 1 ]]
' _ "$ROOT/launcher.sh" || fail "menu WMMA enable did not enable tuning"

bash -c '
  set -euo pipefail
  source "$1"
  MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=1 QWEN4_QSA_INDEXER_DECODE_WMMA=1
  menu_select() {
    if [[ "$QWEN4_SM75_TUNING" == 1 ]]; then
      printf "%s\n" "Qwen4 SM75 tuned kernels: on"
    else
      printf "Return\n"
    fi
  }
  prompt_segmented() { printf "0\n"; }
  save_manager_state() { :; }
  select_qwen4_runtime_menu
  [[ "$QWEN4_SM75_TUNING" == 0 && "$QWEN4_QSA_INDEXER_DECODE_WMMA" == 0 ]]
' _ "$ROOT/launcher.sh" || fail "menu tuning off did not disable WMMA"

bash -c '
  set -euo pipefail
  source "$1"
  qwen4_sm75_route_eligibility() { QWEN4_SM75_TUNING_ELIGIBLE=1; return 0; }
  MODEL_FAMILY=qwen4_moe QWEN4_SM75_TUNING=1 QWEN4_QSA_INDEXER_DECODE_WMMA=1
  menu_select() {
    if [[ "$QWEN4_SM75_TUNING" == 1 ]]; then
      printf "%s\n" "Qwen4 SM75 tuned kernels: on"
    else
      printf "Return\n"
    fi
  }
  prompt_segmented() { printf "auto\n"; }
  save_manager_state() { :; }
  select_qwen4_runtime_menu
  [[ "$QWEN4_SM75_TUNING" == auto && "$QWEN4_QSA_INDEXER_DECODE_WMMA" == 1 ]]
' _ "$ROOT/launcher.sh" || fail "menu tuning auto was coerced to explicit 1"

# ---------------------------------------------------------------------------
# (g) profile/state: legacy MODE is a preset, new explicit fields persist
# ---------------------------------------------------------------------------
tmp_profile="$TEST_ROOT/profile.env"
for mode in safe normal fast aggressive; do
  printf '%s\n' \
    'MODEL_FAMILY=qwen4_moe' \
    'MODEL_VARIANT=w4a16' \
    'QUANTIZATION=compressed-tensors' \
    'KV_CACHE_DTYPE=fp8' \
    'MAX_MODEL_LEN=420000' \
    'GPU_UTIL=0.9' \
    'MAX_BATCHED_TOKENS=2048' \
    'MAX_NUM_SEQS=1' \
    'MESSAGE_TYPE=text+image' \
    'SPECULATIVE_METHOD=dflash' \
    'SPECULATIVE_TOKENS=7' \
    "MODE=$mode" > "$tmp_profile"
  bash -c '
    set -euo pipefail
    source "$1"
    init_config_registry
    apply_profile_overrides "$2"
    [[ "$MODE" == "$3" ]]
    [[ "$(read_profile_value "$2" MODE)" == "$3" ]]
  ' _ "$ROOT/launcher.sh" "$tmp_profile" "$mode" || fail "profile MODE=$mode apply failed"
done

printf '%s\n' \
  'MODEL_FAMILY=qwen4_moe' 'MODEL_VARIANT=w4a16' 'QUANTIZATION=compressed-tensors' \
  'KV_CACHE_DTYPE=fp8' 'MAX_MODEL_LEN=420000' 'GPU_UTIL=0.9' 'MAX_BATCHED_TOKENS=2048' \
  'MAX_NUM_SEQS=1' 'MESSAGE_TYPE=text+image' 'SPECULATIVE_METHOD=none' 'SPECULATIVE_TOKENS=0' \
  'MODE=bogus' > "$tmp_profile"
bash -c '
  set -euo pipefail
  source "$1"
  init_config_registry
  if apply_profile_overrides "$2" 2>/dev/null; then exit 1; fi
' _ "$ROOT/launcher.sh" "$tmp_profile" || fail "profile MODE=bogus unexpectedly accepted"

# Profile MODE warning + explicit field precedence over profile preset.
printf '%s\n' 'MODEL_FAMILY=qwen4_moe' 'MODE=normal' > "$tmp_profile"
bash -c '
  set -euo pipefail
  source "$1"
  init_config_registry
  GRAPH_POLICY=auto CONFIG_OVERRIDE_SOURCE[GRAPH_POLICY]=cli
  apply_profile_overrides "$2" 2>"$3"
  [[ "${GRAPH_POLICY:-}" == auto ]]
  grep -q "WARNING: legacy MODE=normal (profile" "$3"
' _ "$ROOT/launcher.sh" "$tmp_profile" "$TEST_ROOT/profile-mode.err" || fail "profile MODE preset precedence/notice"

# New state writes explicit fields, never MODE; old state MODE is read as a
# legacy preset only for unset axes.
bash -c '
  set -euo pipefail
  source "$1"
  init_config_registry
  LOG_DIR="$2/logs"; STATE_FILE="$3"
  MODEL_DIR="$4"; MODEL_FAMILY=qwen4_moe
  SAFETY_DIAGNOSTICS=0 GRAPH_POLICY=piecewise QWEN4_SM75_TUNING=1 QWEN4_HC_SP=1 LIVE_METRICS=0
  save_manager_state
  grep -q "^GRAPH_POLICY=piecewise$" "$3"
  grep -q "^LIVE_METRICS=0$" "$3"
  ! grep -q "^MODE=" "$3"
' _ "$ROOT/launcher.sh" "$TEST_ROOT" "$TEST_ROOT/state-new" "$MODEL_DIR" || fail "new state fields"

printf 'MODE=normal\nMODEL_DIR=%s\n' "$MODEL_DIR" > "$TEST_ROOT/state-old"
bash -c '
  set -euo pipefail
  source "$1"
  init_config_registry
  STATE_FILE="$2" load_manager_state 2>"$3.legacy.err"
  [[ "${GRAPH_POLICY:-}" == default ]]
  [[ "${QWEN4_SM75_TUNING:-}" == 0 ]]
  [[ "${QWEN4_HC_SP:-}" == 0 ]]
  grep -q "WARNING: legacy MODE=normal (state)" "$3.legacy.err"
' _ "$ROOT/launcher.sh" "$TEST_ROOT/state-old" "$TEST_ROOT/state-old" || fail "old state MODE legacy preset"

# Interactive helpers: Qwen4-specific items only for qwen4_moe.
bash -c '
  set -euo pipefail
  source "$1"
  opportunities=$(declare -F | awk "{print \$3}")
  printf "%s\n" "$opportunities" | grep -qx ui_policy_qwen4_tuning_label
  printf "%s\n" "$opportunities" | grep -qx ui_policy_qwen4_hcsp_label
  printf "%s\n" "$opportunities" | grep -qx ui_policy_safety_label
' _ "$ROOT/launcher.sh" || fail "interactive policy helper functions missing"

# Host memory warning (VLLM_MIN_MEM_AVAILABLE_GIB legacy threshold override,
# default 16 GiB, 0 disables; never blocks startup).
mkdir -p "$TEST_ROOT/memgate"
printf 'MemTotal:       131072000 kB\nMemAvailable:   31457280 kB\n' > "$TEST_ROOT/memgate/low"
printf 'MemTotal:       131072000 kB\nMemAvailable:    8388608 kB\n' > "$TEST_ROOT/memgate/verylow"
printf 'MemTotal:       131072000 kB\nMemAvailable:   83886080 kB\n' > "$TEST_ROOT/memgate/ok"
bash -c '
  set -euo pipefail
  source "$1"
  # Below 16 GiB with no override: warn and succeed.
  VLLM_MEMINFO_FILE="$3/verylow" host_memory_gate 2>"$3/verylow.err"
  grep -q "MemAvailable is 8 GiB, below the 16 GiB warning threshold" "$3/verylow.err"
  # 30 GiB is above the 16 GiB default: no warning.
  VLLM_MEMINFO_FILE="$3/low" host_memory_gate 2>"$3/low.err"
  [[ ! -s "$3/low.err" ]]
  # Legacy positive override raises the warning threshold and notes deprecation,
  # but still succeeds.
  VLLM_MEMINFO_FILE="$3/low" VLLM_MIN_MEM_AVAILABLE_GIB=60 host_memory_gate 2>"$3/legacy60.err"
  grep -q "deprecated as a hard gate" "$3/legacy60.err"
  grep -q "MemAvailable is 30 GiB, below the 60 GiB warning threshold" "$3/legacy60.err"
  # 0 disables the warning entirely.
  VLLM_MEMINFO_FILE="$3/verylow" VLLM_MIN_MEM_AVAILABLE_GIB=0 host_memory_gate 2>"$3/disabled.err"
  [[ ! -s "$3/disabled.err" ]]
  # Equal-to-threshold does not warn.
  VLLM_MEMINFO_FILE="$3/low" VLLM_MIN_MEM_AVAILABLE_GIB=30 host_memory_gate 2>"$3/legacy30.err"
  grep -q "deprecated as a hard gate" "$3/legacy30.err"
  ! grep -q "below the 30 GiB" "$3/legacy30.err"
  # Above the override threshold: no threshold warning.
  VLLM_MEMINFO_FILE="$3/ok" VLLM_MIN_MEM_AVAILABLE_GIB=60 host_memory_gate 2>"$3/ok.err"
  ! grep -q "below the 60 GiB" "$3/ok.err"
  # Unreadable meminfo and malformed overrides warn and never fail.
  VLLM_MEMINFO_FILE="$3/missing" VLLM_MIN_MEM_AVAILABLE_GIB=60 host_memory_gate 2>"$3/missing.err"
  grep -q "skipping host memory warning" "$3/missing.err"
  VLLM_MEMINFO_FILE="$3/verylow" VLLM_MIN_MEM_AVAILABLE_GIB=abc host_memory_gate 2>"$3/bad.err"
  grep -q "ignoring invalid VLLM_MIN_MEM_AVAILABLE_GIB" "$3/bad.err"
  grep -q "MemAvailable is 8 GiB, below the 16 GiB warning threshold" "$3/bad.err"
  # Startup status is objective memory info, without warning/threshold labels.
  status_line=$(VLLM_MEMINFO_FILE="$3/ok" host_memory_status_line)
  [[ "$status_line" == "Host memory: MemAvailable 80 GiB" ]]
  [[ "$status_line" != *warn* && "$status_line" != *threshold* ]]
  status_line=$(VLLM_MEMINFO_FILE="$3/missing" host_memory_status_line)
  [[ "$status_line" == "Host memory: MemAvailable unavailable" ]]
' _ "$ROOT/launcher.sh" "$TEST_ROOT" "$TEST_ROOT/memgate" || fail "host_memory_gate helper behavior"

# Validator accepts all four tiers and rejects invalid/legacy values.
bash "$ROOT/tests/standalone_tests/profile_validator.sh" >/dev/null || fail "profile_validator.sh failed"
bash "$ROOT/tools/validate_profiles.sh" >/dev/null || fail "validate_profiles.sh failed"

echo "launcher_mode_gates_ok"
