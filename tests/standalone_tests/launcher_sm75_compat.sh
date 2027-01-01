#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
fixture_dir=$(mktemp -d)
trap 'rm -rf -- "$fixture_dir"' EXIT

mkdir -p "$fixture_dir/bin" "$fixture_dir/qwen4" "$fixture_dir/draft" \
  "$fixture_dir/logs" "$fixture_dir/runtime"
cat > "$fixture_dir/bin/nvidia-smi" <<'SH'
#!/usr/bin/env bash
caps=${FAKE_CAPS:-8.6}
IFS=':' read -r -a caparr <<< "$caps"
devices=${GPU_DEVICES:-0,1}
for arg in "$@"; do
  [[ "$arg" == --id=* ]] && devices=${arg#--id=}
done
IFS=',' read -r -a devarr <<< "$devices"
if [[ "$*" == *"index,uuid,name,compute_cap"* ]]; then
  case "${FAKE_CAPS_MODE:-ok}" in
    caps-fail) exit 1 ;;
    caps-empty) exit 0 ;;
  esac
  for i in "${devarr[@]}"; do
    cap=${caparr[$i]:-${caparr[0]}}
    printf '%d, GPU-%04d, Test GPU, %s, 16384, 16000, 0, 0\n' "$i" "$i" "$cap"
    [[ "${FAKE_CAPS_MODE:-ok}" == "caps-single" ]] && break
  done
  exit 0
fi
if [[ "$*" == *compute_cap* ]]; then
  case "${FAKE_CAPS_MODE:-ok}" in
    caps-fail) exit 1 ;;
    caps-empty) exit 0 ;;
    caps-ambiguous) printf '7.5,8.6\n7.5,8.6\n'; exit 0 ;;
    caps-malformed-row) printf '8.6,8.6,8.6,7.5,8.6,8.6,8.6,8.6\n8.6,8.6,8.6,7.5,8.6,8.6,8.6,8.6\n'; exit 0 ;;
    caps-junk-row) printf 'x,y,z,unknown,name,7.5,wat,?\nx,y,z,unknown,name,7.5,wat,?\n'; exit 0 ;;
    caps-space) printf '7. 5\n7. 5\n'; exit 0 ;;
    caps-leading-zero) printf '7.05\n7.05\n'; exit 0 ;;
  esac
  for i in "${devarr[@]}"; do
    cap=${caparr[$i]:-${caparr[0]}}
    printf '%s\n' "$cap"
    [[ "${FAKE_CAPS_MODE:-ok}" == "caps-single" ]] && break
  done
  exit 0
fi
if [[ "$*" == *uuid* ]]; then
  printf 'GPU-0000\nGPU-0001\n'
  exit 0
fi
exit 0
SH
cat > "$fixture_dir/bin/docker" <<'SH'
#!/bin/sh
exit 0
SH
chmod +x "$fixture_dir/bin/nvidia-smi" "$fixture_dir/bin/docker"
cat > "$fixture_dir/qwen4/config.json" <<'JSON'
{"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],"max_position_embeddings":1048576,"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantization":{"quant_method":"nvfp4"}}}
JSON
cat > "$fixture_dir/draft/config.json" <<'JSON'
{"model_type":"qwen3","architectures":["DFlash2DraftModel"]}
JSON
qwen4_profile="qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env"

write_old_state() {
  cat > "$1" <<EOF
launcher_state_version=2
MODEL_DIR=$fixture_dir/qwen4
MODEL_FAMILY=qwen4_moe
PROFILE=$qwen4_profile
QWEN4_SM75_TUNING=1
QWEN4_HC_SP=1
QWEN4_QSA_INDEXER_DECODE_WMMA=1
VLLM_SM75_PREFER_HUMMING=1
DEEPSEEK_MARLIN=1
KV_CACHE_DTYPE=turboquant_k8v4
SPECULATIVE_METHOD=dflash
SPECULATIVE_TOKENS=7
SPECULATIVE_MODEL=$fixture_dir/draft
QUANTIZATION=humming
FORCE_SM75_FEATURES=0
PREFIX_CACHE_RETENTION_INTERVAL=64
ACTIVATION_STEERING=1
GPU_DEVICES=0,1
EOF
}

run_launcher() {
  local caps=$1 state=$2 out=$3 err=$4
  shift 4
  local rc=0
  set +e
  (
    env -i \
      PATH="$fixture_dir/bin:$PATH" \
      HOME="$HOME" \
      FAKE_CAPS="$caps" \
      FAKE_CAPS_MODE="${FAKE_CAPS_MODE:-ok}" \
      LOG_DIR="$fixture_dir/logs" \
      STATE_FILE="$state" \
      RUNTIME_ROOT="$fixture_dir/runtime" \
      MODEL_DIR="$fixture_dir/qwen4" \
      MODEL_FAMILY="${TEST_MODEL_FAMILY:-qwen4_moe}" \
      MODEL_VARIANT="${TEST_MODEL_VARIANT:-}" \
      PROFILE="${TEST_PROFILE:-$qwen4_profile}" \
      SPECULATIVE_MODEL="$fixture_dir/draft" \
      GPU_DEVICES="${TEST_GPU_DEVICES:-0,1}" \
      TP_SIZE="${TEST_TP_SIZE:-2}" \
      PP_SIZE=1 \
      DP_SIZE=1 \
      VLLM_DOCKER_COMMAND="$fixture_dir/bin/docker" \
      bash "$ROOT/launcher.sh" "$@"
  ) >"$out" 2>"$err"
  rc=$?
  set -e
  return "$rc"
}

assert_contains() {
  local file=$1 needle=$2
  if ! grep -Fq -- "$needle" "$file"; then
    echo "expected '$needle' in $file" >&2
    sed -n '1,80p' "$file" >&2
    exit 1
  fi
}

assert_not_contains() {
  local file=$1 needle=$2
  if grep -Fq -- "$needle" "$file"; then
    echo "unexpected '$needle' in $file" >&2
    sed -n '1,80p' "$file" >&2
    exit 1
  fi
}

# Pure SM75 keeps the legacy native launch path.
native_state="$fixture_dir/state-native"
rm -f "$native_state"
out="$fixture_dir/native.out"
err="$fixture_dir/native.err"
run_launcher 7.5 "$native_state" "$out" "$err" --print-config
assert_contains "$out" "Arch mode:            sm75_native"
assert_contains "$out" "Selected GPU caps:    7.5,7.5 (sm75)"
assert_contains "$out" "Ignored SM75 settings: none"
assert_contains "$out" "--dtype half"
assert_contains "$out" "--no-enable-extensible-kv-cache"
assert_contains "$out" "flashqla_legacy"
assert_not_contains "$err" "mainline compatibility"
assert_not_contains "$err" "WARNING:"

# Non-SM75 compatibility mode ignores old SM75 settings in memory and launch args,
# but preserves the old settings in the manager state file.
compat_state="$fixture_dir/state-compat"
write_old_state "$compat_state"
out="$fixture_dir/compat.out"
err="$fixture_dir/compat.err"
run_launcher 8.6 "$compat_state" "$out" "$err" --print-config
assert_contains "$err" "WARNING: non-SM75 GPUs selected"
assert_contains "$err" "SM75 compatibility: saved-but-ignored settings:"
assert_contains "$out" "Arch mode:            mainline_compat"
assert_contains "$out" "Selected GPU caps:    8.6,8.6 (non_sm75)"
assert_contains "$out" "Ignored SM75 settings:"
assert_contains "$out" "KV_CACHE_DTYPE"
assert_contains "$out" "QWEN4_SM75_TUNING"
assert_contains "$out" "QWEN4_QSA_INDEXER_DECODE_WMMA"
assert_contains "$out" "KV precision:         auto"
assert_contains "$out" "Spec decode:          disabled"
assert_contains "$out" "KV_CACHE_DTYPE=auto"
assert_contains "$out" "SPECULATIVE_METHOD=none"
assert_contains "$out" "SPECULATIVE_TOKENS=0"
assert_contains "$out" "--dtype auto"
assert_not_contains "$out" "flashqla_legacy"
assert_not_contains "$out" "--moe-backend marlin"
assert_not_contains "$out" "--no-enable-extensible-kv-cache"
command_line=$(grep -E '(^|/)docker run ' "$out" | head -n 1 || true)
[[ -n "$command_line" ]]
for unwanted in QWEN4_SM75 VLLM_SM75 DEEPSEEK_MARLIN PREFIX_CACHE_RETENTION_INTERVAL ACTIVATION_STEERING int4_group32 turboquant_k8v4 humming dflash; do
  if grep -Fq -- "$unwanted" <<< "$command_line"; then
    echo "unexpected '$unwanted' in compatibility launch command" >&2
    exit 1
  fi
done
for preserved in \
  "QWEN4_SM75_TUNING=1" \
  "QWEN4_HC_SP=1" \
  "QWEN4_QSA_INDEXER_DECODE_WMMA=1" \
  "VLLM_SM75_PREFER_HUMMING=1" \
  "DEEPSEEK_MARLIN=1" \
  "KV_CACHE_DTYPE=turboquant_k8v4" \
  "SPECULATIVE_METHOD=dflash" \
  "SPECULATIVE_TOKENS=7" \
  "SPECULATIVE_MODEL=$fixture_dir/draft" \
  "QUANTIZATION=humming" \
  "PREFIX_CACHE_RETENTION_INTERVAL=64" \
  "ACTIVATION_STEERING=1"; do
  assert_contains "$compat_state" "$preserved"
done

# Mixed SM75 + non-SM75 selection uses whole-instance compatibility mode.
mixed_state="$fixture_dir/state-mixed"
write_old_state "$mixed_state"
out="$fixture_dir/mixed.out"
err="$fixture_dir/mixed.err"
run_launcher 7.5:8.6 "$mixed_state" "$out" "$err" --print-config
assert_contains "$err" "WARNING: mixed SM75 and non-SM75 GPUs"
assert_contains "$out" "Arch mode:            mainline_compat"
assert_contains "$out" "Selected GPU caps:    7.5,8.6 (non_sm75, mixed)"
assert_contains "$out" "--dtype auto"

# Pre-SM75 and unknown compute capability are treated fail-safe as compatibility mode.
legacy_state="$fixture_dir/state-legacy"
write_old_state "$legacy_state"
out="$fixture_dir/legacy.out"
err="$fixture_dir/legacy.err"
run_launcher 6.1 "$legacy_state" "$out" "$err" --print-config
assert_contains "$err" "selected GPU is older than SM75"
assert_contains "$out" "Arch mode:            mainline_compat"
assert_contains "$out" "Selected GPU caps:    6.1,6.1 (unsupported_legacy)"

unknown_state="$fixture_dir/state-unknown"
write_old_state "$unknown_state"
out="$fixture_dir/unknown.out"
err="$fixture_dir/unknown.err"
run_launcher N/A "$unknown_state" "$out" "$err" --print-config
assert_contains "$err" "GPU compute capability unknown"
assert_contains "$out" "Arch mode:            mainline_compat"
assert_contains "$out" "Selected GPU caps:    N/A,N/A (unknown)"
assert_contains "$out" "Ignored SM75 settings:"

# Strongly SM75-dependent routes fail early with a clear message.
for spec in "deepseek_v41:" "nemochonk:" "qwen4:flash-next-fp8"; do
  family=${spec%%:*}
  variant=${spec#*:}
  state="$fixture_dir/state-fail-$family-${variant:-none}"
  out="$fixture_dir/fail-$family-${variant:-none}.out"
  err="$fixture_dir/fail-$family-${variant:-none}.err"
  if TEST_MODEL_FAMILY="$family" TEST_MODEL_VARIANT="$variant" \
      run_launcher 8.6 "$state" "$out" "$err" --print-config; then
    echo "expected $family/$variant to fail in compatibility mode" >&2
    exit 1
  fi
  assert_contains "$err" "ERROR: Non-SM75 mainline compatibility mode cannot run"
  assert_not_contains "$err" "--force-sm75-features"
done

# Explicit force flag gives the risk warning and re-enables SM75 launch behavior.
forced_state="$fixture_dir/state-forced"
write_old_state "$forced_state"
out="$fixture_dir/forced.out"
err="$fixture_dir/forced.err"
run_launcher 8.6 "$forced_state" "$out" "$err" --print-config --force-sm75-features --set KV_CACHE_DTYPE=fp8
assert_contains "$err" "WARNING: FORCE_SM75_FEATURES=1 on non-SM75 GPUs"
assert_contains "$err" "compatibility and quality risks are yours"
assert_contains "$out" "Arch mode:            sm75_forced"
assert_contains "$out" "Ignored SM75 settings: none"
assert_contains "$out" "--dtype half"
assert_contains "$out" "flashqla_legacy"
assert_contains "$forced_state" "QWEN4_SM75_TUNING=1"
assert_contains "$forced_state" "KV_CACHE_DTYPE=turboquant_k8v4"

# Preflight JSON reports the same architecture decision.
pick_port() {
  python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
}
preflight_state="$fixture_dir/state-preflight"
write_old_state "$preflight_state"
port=$(pick_port)
out="$fixture_dir/preflight-compat.out"
err="$fixture_dir/preflight-compat.err"
run_launcher 8.6 "$preflight_state" "$out" "$err" --preflight-json --port "$port"
python3 - "$out" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["ok"] is True, report
assert report["arch_mode"] == "mainline_compat", report
checks = {item["id"]: item for item in report["checks"]}
arch = checks["gpu.arch_mode"]
assert arch["status"] == "warn", arch
assert arch["details"]["arch_mode"] == "mainline_compat", arch
assert arch["details"]["arch_class"] == "non_sm75", arch
assert arch["details"]["mixed"] is False, arch
PY

port=$(pick_port)
out="$fixture_dir/preflight-native.out"
err="$fixture_dir/preflight-native.err"
run_launcher 7.5 "$fixture_dir/state-preflight-native" "$out" "$err" --preflight-json --port "$port"
python3 - "$out" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["ok"] is True, report
assert report["arch_mode"] == "sm75_native", report
checks = {item["id"]: item for item in report["checks"]}
arch = checks["gpu.arch_mode"]
assert arch["status"] == "pass", arch
assert arch["details"]["arch_mode"] == "sm75_native", arch
assert arch["details"]["arch_class"] == "sm75", arch
PY

# Failed, empty, or partial GPU probes must never be treated as native SM75.
for probe_mode in caps-fail caps-empty caps-single caps-malformed-row caps-junk-row caps-space caps-leading-zero; do
  state="$fixture_dir/state-probe-$probe_mode"
  rm -f "$state"
  out="$fixture_dir/probe-$probe_mode.out"
  err="$fixture_dir/probe-$probe_mode.err"
  FAKE_CAPS_MODE="$probe_mode" run_launcher 7.5 "$state" "$out" "$err" --print-config
  assert_contains "$out" "Arch mode:            mainline_compat"
  assert_not_contains "$out" "Arch mode:            sm75_native"
  assert_contains "$err" "GPU compute capability unknown"
done

state="$fixture_dir/state-probe-caps-ambiguous"
out="$fixture_dir/probe-caps-ambiguous.out"
err="$fixture_dir/probe-caps-ambiguous.err"
FAKE_CAPS_MODE=caps-ambiguous run_launcher 7.5 "$state" "$out" "$err" --print-config
assert_contains "$out" "Arch mode:            mainline_compat"
assert_not_contains "$out" "Arch mode:            sm75_native"
assert_contains "$err" "GPU compute capability unknown"

# Internal GPU cache variables cannot be set through --set.
out="$fixture_dir/cache-poison.out"
err="$fixture_dir/cache-poison.err"
if run_launcher 8.6 "$fixture_dir/state-cache-poison" "$out" "$err" --print-config \
    --set GPU_CAPS_CACHE_KEY=0 --set GPU_CAPS_CACHE_VALUE=7.5 --set GPU_CAPS_CACHE_OK=0; then
  echo "expected internal GPU cache --set to be rejected" >&2
  exit 1
fi
assert_contains "$err" "internal launcher key"

# The forced mode must not bypass the SM75-only route guard.
for spec in "deepseek_v41:" "nemochonk:" "qwen4:flash-next-fp8"; do
  family=${spec%%:*}
  variant=${spec#*:}
  state="$fixture_dir/state-forced-fail-$family-${variant:-none}"
  out="$fixture_dir/forced-fail-$family-${variant:-none}.out"
  err="$fixture_dir/forced-fail-$family-${variant:-none}.err"
  if TEST_MODEL_FAMILY="$family" TEST_MODEL_VARIANT="$variant" \
      run_launcher 8.6 "$state" "$out" "$err" --print-config --force-sm75-features; then
    echo "expected forced $family/$variant to fail" >&2
    exit 1
  fi
  assert_contains "$err" "cannot run on the selected GPU"
done
state="$fixture_dir/state-forced-loop"
out="$fixture_dir/forced-loop.out"
err="$fixture_dir/forced-loop.err"
if run_launcher 8.6 "$state" "$out" "$err" --print-config --force-sm75-features --set QWEN4_LOOP=1; then
  echo "expected forced QWEN4_LOOP=1 to fail" >&2
  exit 1
fi
assert_contains "$err" "Looped Qwen4 adapter"

# Raw additional-config injection of the Looped Qwen4 adapter must not bypass
# the forced-mode route guard just because QWEN4_LOOP=0.
state="$fixture_dir/state-forced-raw-loop"
out="$fixture_dir/forced-raw-loop.out"
err="$fixture_dir/forced-raw-loop.err"
if run_launcher 8.6 "$state" "$out" "$err" --print-config --force-sm75-features \
    --set QWEN4_LOOP=0 \
    --set 'ADDITIONAL_CONFIG_JSON={"qwen4_loop_adapter":"/model/a"}'; then
  echo "expected forced raw qwen4_loop_adapter to fail" >&2
  exit 1
fi
assert_contains "$err" "Looped Qwen4 adapter (raw additional config)"

# In-memory CLI DFlash-only flags must be treated as suppressed after the
# compatibility gate so MTP validation does not see stale explicit overrides.
state="$fixture_dir/state-mtp-explicit"
write_old_state "$state"
out="$fixture_dir/mtp-explicit.out"
err="$fixture_dir/mtp-explicit.err"
run_launcher 8.6 "$state" "$out" "$err" --print-config \
  --set SPECULATIVE_METHOD=mtp --set SPECULATIVE_TOKENS=3 \
  --set SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=1 \
  --set SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=1
assert_contains "$out" "Arch mode:            mainline_compat"
assert_not_contains "$out" "disable_padded_drafter_batch"

# Compilation JSON containing the SM75 breakable-cudagraph option must be
# dropped in compatibility mode.
state="$fixture_dir/state-compile-leak"
write_old_state "$state"
out="$fixture_dir/compile-leak.out"
err="$fixture_dir/compile-leak.err"
run_launcher 8.6 "$state" "$out" "$err" --print-config \
  --set 'COMPILATION_CONFIG_JSON={"use_breakable_cudagraph":true,"mode":0}'
command_line=$(grep -E '(^|/)docker run ' "$out" | head -n 1 || true)
[[ -n "$command_line" ]]
if grep -Fq -- "use_breakable_cudagraph" <<< "$command_line"; then
  echo "COMPILATION_CONFIG_JSON leaked use_breakable_cudagraph" >&2
  exit 1
fi

# Escaped JSON keys and escaped Unicode compilation options must be sanitized
# semantically, not bypassed by raw substring matching.
escaped_state="$fixture_dir/state-compile-escaped"
write_old_state "$escaped_state"
out="$fixture_dir/compile-escaped.out"
err="$fixture_dir/compile-escaped.err"
run_launcher 8.6 "$escaped_state" "$out" "$err" --print-config \
  --set 'COMPILATION_CONFIG_JSON={"mode":0,"use_breakable_cudagr\u0061ph":true}'
command_line=$(grep -E '(^|/)docker run ' "$out" | head -n 1 || true)
[[ -n "$command_line" ]]
if grep -Fq -- "use_breakable" <<< "$command_line" || grep -Fq -- "u0061" <<< "$command_line"; then
  echo "escaped COMPILATION_CONFIG_JSON leaked use_breakable_cudagraph" >&2
  exit 1
fi
grep -Fq -- 'mode' <<< "$command_line"

# Compatibility mode strips SM75/fork keys from additional-config JSON and
# never forwards an SM75 attention backend.
sanitize_state="$fixture_dir/state-sanitize"
write_old_state "$sanitize_state"
out="$fixture_dir/sanitize.out"
err="$fixture_dir/sanitize.err"
run_launcher 8.6 "$sanitize_state" "$out" "$err" --print-config \
  --set 'ADDITIONAL_CONFIG_JSON={"keep":null,"list":[1,null,2],"sm75_flag":true,"qwen4_loop_adapter":"/x","qwen4_moe":{"top_k":4},"use_breakable_cudagraph":true,"gdn_prefill_backend":"flashqla_legacy","nested":{"vllm_sm75_foo":1,"ok":2}}' \
  --set ATTENTION_BACKEND=FLASHQLA
command_line=$(grep -E '(^|/)docker run ' "$out" | head -n 1 || true)
[[ -n "$command_line" ]]
for unwanted in sm75_flag qwen4_loop_adapter qwen4_moe use_breakable_cudagraph flashqla_legacy vllm_sm75 --attention-backend; do
  if grep -Fq -- "$unwanted" <<< "$command_line"; then
    echo "unexpected '$unwanted' in sanitized compatibility launch" >&2
    exit 1
  fi
done
grep -Fq -- 'keep' <<< "$command_line"
grep -Fq -- 'nested' <<< "$command_line"
grep -Fq -- 'ok' <<< "$command_line"
grep -Fq -- 'null' <<< "$command_line"
grep -Fq -- 'list' <<< "$command_line"
grep -Fq -- '2' <<< "$command_line"

# Loading a poisoned state file must never execute its contents, and saving
# state during a compatibility launch must preserve the old SM75 values.
mal_state="$fixture_dir/state-malicious"
cat > "$mal_state" <<EOF
launcher_state_version=2
MODEL_FAMILY=qwen4_moe
MODEL_DIR='\$(touch $fixture_dir/pwned-load)'
EVIL='\$(touch $fixture_dir/pwned-evil)'
PATH=/tmp/evil-bin
EOF
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" STATE_FILE="$mal_state" LOG_DIR="$fixture_dir/logs"
  source "$ROOT/launcher.sh"
  load_manager_state
  [[ "$MODEL_DIR" == *'$(touch'* ]] || { echo "state value was not decoded literally" >&2; exit 1; }
  [[ -z "${EVIL+x}" ]] || { echo "unknown state key EVIL was loaded" >&2; exit 1; }
  [[ "$PATH" != "/tmp/evil-bin" ]] || { echo "state PATH override was loaded" >&2; exit 1; }
)
[[ ! -e "$fixture_dir/pwned-load" && ! -e "$fixture_dir/pwned-evil" ]]

safe_state="$fixture_dir/state-safe-preserve"
cat > "$safe_state" <<EOF
launcher_state_version=2
MODEL_DIR=$fixture_dir/qwen4
MODEL_FAMILY=qwen4_moe
QWEN4_SM75_TUNING=1
QWEN4_HC_SP=1
QWEN4_QSA_INDEXER_DECODE_WMMA=1
VLLM_SM75_PREFER_HUMMING=1
DEEPSEEK_MARLIN=1
KV_CACHE_DTYPE=turboquant_k8v4
SPECULATIVE_METHOD=dflash
SPECULATIVE_TOKENS=7
SPECULATIVE_MODEL=$fixture_dir/draft
SPECULATIVE_ATTENTION_BACKEND=TRITON_ATTN
SPECULATIVE_DRAFT_TP_SIZE=2
SPECULATIVE_MAX_MODEL_LEN=4096
SPECULATIVE_KV_CACHE_DTYPE=fp8
SPECULATIVE_DRAFT_SAMPLE_METHOD=probabilistic
SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=1
SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=1
SPECULATIVE_CONFIG='{"method":"dflash","num_speculative_tokens":7}'
QUANTIZATION=humming
PREFIX_CACHE_RETENTION_INTERVAL=64
PREFIX_CACHE_NEXT_TURN_RETENTION=1
VLLM_SWA_NEXT_TURN_RETENTION=1
ACTIVATION_STEERING=1
ACTIVATION_STEERING_VECTORS=/tmp/vec
VLLM_ACTIVATION_STEERING_ENABLED=1
VLLM_QWEN_AUDIT_MODE='\$(touch $fixture_dir/pwned-save)'
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32
VLLM_USE_BREAKABLE_CUDAGRAPH=1
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
QWEN4_LOOP=1
QWEN4_LOOP_ADAPTER=/tmp/old-adapter.safetensors
ATTENTION_BACKEND=FLASHQLA
ADDITIONAL_CONFIG_JSON='{"keep":1,"sm75_flag":true,"use_breakable_cudagraph":true,"gdn_prefill_backend":"flashqla_legacy","nested":{"vllm_sm75_foo":1,"ok":2}}'
COMPILATION_CONFIG_JSON='{"mode":0,"use_breakable_cudagr\u0061ph":true}'
HF_OVERRIDES_JSON='{"use_breakable_cudagraph":true}'
EOF
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" FAKE_CAPS=8.6 GPU_DEVICES=0,1
  export STATE_FILE="$safe_state" LOG_DIR="$fixture_dir/logs"
  export RUNTIME_ROOT="$fixture_dir/runtime" MODEL_DIR="$fixture_dir/qwen4"
  export MODEL_FAMILY=qwen4_moe SERVED_NAME=qwen4 TP_SIZE=2 PP_SIZE=1 DP_SIZE=1
  export MAX_MODEL_LEN=4096 GPU_UTIL=0.9 MAX_NUM_SEQS=1 MAX_BATCHED_TOKENS=1024
  export KV_CACHE_DTYPE=turboquant_k8v4
  export SPECULATIVE_METHOD=dflash SPECULATIVE_TOKENS=7 SPECULATIVE_MODEL="$fixture_dir/draft"
  export SPECULATIVE_ATTENTION_BACKEND=TRITON_ATTN SPECULATIVE_DRAFT_TP_SIZE=2
  export SPECULATIVE_MAX_MODEL_LEN=4096 SPECULATIVE_KV_CACHE_DTYPE=fp8
  export SPECULATIVE_DRAFT_SAMPLE_METHOD=probabilistic
  export SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=1 SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=1
  export SPECULATIVE_CONFIG='{"method":"dflash","num_speculative_tokens":7}'
  export QWEN4_SM75_TUNING=1 QWEN4_HC_SP=1 QWEN4_QSA_INDEXER_DECODE_WMMA=1 VLLM_SM75_PREFER_HUMMING=1 DEEPSEEK_MARLIN=1
  export QUANTIZATION=humming
  export PREFIX_CACHE_RETENTION_INTERVAL=64 PREFIX_CACHE_NEXT_TURN_RETENTION=1
  export VLLM_SWA_NEXT_TURN_RETENTION=1
  export ACTIVATION_STEERING=1 ACTIVATION_STEERING_VECTORS=/tmp/vec
  export VLLM_ACTIVATION_STEERING_ENABLED=1
  export VLLM_QWEN_AUDIT_MODE='$(touch '"$fixture_dir"'/pwned-save)'
  export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 VLLM_USE_BREAKABLE_CUDAGRAPH=1
  export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  export QWEN4_LOOP_ADAPTER=/tmp/old-adapter.safetensors
  export ATTENTION_BACKEND=FLASHQLA
  export ADDITIONAL_CONFIG_JSON='{"keep":1,"sm75_flag":true,"use_breakable_cudagraph":true,"gdn_prefill_backend":"flashqla_legacy","nested":{"vllm_sm75_foo":1,"ok":2}}'
  export COMPILATION_CONFIG_JSON='{"mode":0,"use_breakable_cudagr\u0061ph":true}'
  export HF_OVERRIDES_JSON='{"use_breakable_cudagraph":true}'
  source "$ROOT/launcher.sh"
  apply_non_sm75_compat_gate
  [[ "${KV_CACHE_DTYPE:-}" == "auto" ]] || { echo "compat KV_CACHE_DTYPE not reset" >&2; exit 1; }
  [[ -z "${QWEN4_QSA_INDEXER_DECODE_WMMA:-}" ]] || { echo "compat WMMA decode indexer leaked in memory" >&2; exit 1; }
  [[ -z "${QUANTIZATION:-}" ]] || { echo "compat QUANTIZATION not reset" >&2; exit 1; }
  [[ "${SPECULATIVE_METHOD:-}" == "none" ]] || { echo "compat speculative method not reset" >&2; exit 1; }
  [[ -z "${VLLM_ACTIVATION_STEERING_ENABLED:-}" ]] || { echo "activation steering leaked in memory" >&2; exit 1; }
  [[ -z "${QWEN4_LOOP:-}" ]] || { echo "QWEN4_LOOP leaked in memory" >&2; exit 1; }
  [[ "${ADDITIONAL_CONFIG_JSON:-}" != *use_breakable* ]] || { echo "additional config kept breakable cudagraph in memory" >&2; exit 1; }
  [[ "${COMPILATION_CONFIG_JSON:-}" != *use_breakable* && "${COMPILATION_CONFIG_JSON:-}" != *'u0061'* ]] || { echo "compilation config kept breakable cudagraph in memory" >&2; exit 1; }
  [[ "${HF_OVERRIDES_JSON:-}" != *use_breakable* ]] || { echo "hf overrides kept breakable cudagraph in memory" >&2; exit 1; }
  export VLLM_SM75_QSA_INDEXER_CUBLAS=1 VLLM_QWEN4_SM75_GDN_WARPS=8
  export VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1
  export VLLM_MUSE_NVFP4_FLASHINFER=1 VLLM_DFLASH_PREP_SEQ_LENS=1
  docker_runtime_options
  opts=$(printf '%s\n' "${DOCKER_RUNTIME_OPTIONS[@]}")
  for leaked in VLLM_SM75_QSA_INDEXER_CUBLAS VLLM_SM75_QSA_INDEXER_DECODE_WMMA \
      VLLM_QWEN4_SM75_GDN_WARPS \
      VLLM_MUSE_NVFP4_FLASHINFER VLLM_DFLASH_PREP_SEQ_LENS \
      VLLM_ACTIVATION_STEERING_ENABLED VLLM_SWA_NEXT_TURN_RETENTION \
      VLLM_QWEN_AUDIT_MODE VLLM_SPARSE_INDEXER_MAX_LOGITS_MB \
      VLLM_USE_BREAKABLE_CUDAGRAPH VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC; do
    if grep -Fq -- "$leaked" <<< "$opts"; then
      echo "docker runtime env leaked '$leaked' in compat mode" >&2
      exit 1
    fi
  done
  save_manager_state
  declare -A got=()
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    got["$key"]=$value
  done < <(sm75_read_state_pairs "$safe_state")
  check_saved() {
    local key=$1 expected=$2
    if [[ "${got[$key]:-}" != "$expected" ]]; then
      echo "saved state mismatch for $key: '${got[$key]:-}' != '$expected'" >&2
      exit 1
    fi
  }
  check_saved QWEN4_SM75_TUNING 1
  check_saved QWEN4_HC_SP 1
  check_saved QWEN4_QSA_INDEXER_DECODE_WMMA 1
  check_saved VLLM_SM75_PREFER_HUMMING 1
  check_saved DEEPSEEK_MARLIN 1
  check_saved KV_CACHE_DTYPE turboquant_k8v4
  check_saved SPECULATIVE_METHOD dflash
  check_saved SPECULATIVE_TOKENS 7
  check_saved SPECULATIVE_MODEL "$fixture_dir/draft"
  check_saved SPECULATIVE_ATTENTION_BACKEND TRITON_ATTN
  check_saved SPECULATIVE_DRAFT_TP_SIZE 2
  check_saved SPECULATIVE_MAX_MODEL_LEN 4096
  check_saved SPECULATIVE_KV_CACHE_DTYPE fp8
  check_saved SPECULATIVE_DRAFT_SAMPLE_METHOD probabilistic
  check_saved SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH 1
  check_saved SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION 1
  check_saved SPECULATIVE_CONFIG '{"method":"dflash","num_speculative_tokens":7}'
  check_saved QUANTIZATION humming
  check_saved PREFIX_CACHE_RETENTION_INTERVAL 64
  check_saved PREFIX_CACHE_NEXT_TURN_RETENTION 1
  check_saved VLLM_SWA_NEXT_TURN_RETENTION 1
  check_saved ACTIVATION_STEERING 1
  check_saved ACTIVATION_STEERING_VECTORS /tmp/vec
  check_saved VLLM_ACTIVATION_STEERING_ENABLED 1
  check_saved VLLM_SPARSE_INDEXER_MAX_LOGITS_MB 32
  check_saved VLLM_USE_BREAKABLE_CUDAGRAPH 1
  check_saved VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC 1
  check_saved QWEN4_LOOP 1
  check_saved QWEN4_LOOP_ADAPTER /tmp/old-adapter.safetensors
  check_saved ATTENTION_BACKEND FLASHQLA
  [[ "${got[VLLM_QWEN_AUDIT_MODE]:-}" == *'$(touch'* ]] || { echo "malicious saved audit value lost" >&2; exit 1; }
  [[ "${got[ADDITIONAL_CONFIG_JSON]:-}" == *'"keep":1'* ]] || { echo "saved additional config lost" >&2; exit 1; }
  [[ "${got[ADDITIONAL_CONFIG_JSON]:-}" == *'"use_breakable_cudagraph":true'* ]] || { echo "saved additional config lost breakable option" >&2; exit 1; }
  [[ "${got[COMPILATION_CONFIG_JSON]:-}" == '{"mode":0,"use_breakable_cudagr\u0061ph":true}' ]] || { echo "saved compilation config was not restored" >&2; exit 1; }
  [[ "${got[HF_OVERRIDES_JSON]:-}" == '{"use_breakable_cudagraph":true}' ]] || { echo "saved hf overrides were not restored" >&2; exit 1; }
)
[[ ! -e "$fixture_dir/pwned-save" ]]

# Console -> non-interactive compatibility path: the console sends sanitized /
# fallback values and does not pre-export the legacy fields from state.  Saving
# on launch success must still preserve the original SM75/dflash/JSON values.
console_state="$fixture_dir/state-console-compat"
cat > "$console_state" <<EOF
launcher_state_version=2
MODEL_DIR=$fixture_dir/qwen4
MODEL_FAMILY=qwen4_moe
KV_CACHE_DTYPE=turboquant_k8v4
SPECULATIVE_METHOD=dflash
SPECULATIVE_TOKENS=7
SPECULATIVE_MODEL=$fixture_dir/draft
SPECULATIVE_ATTENTION_BACKEND=TRITON_ATTN
SPECULATIVE_DRAFT_TP_SIZE=2
SPECULATIVE_MAX_MODEL_LEN=4096
SPECULATIVE_KV_CACHE_DTYPE=fp8
SPECULATIVE_DRAFT_SAMPLE_METHOD=probabilistic
SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=1
SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION=1
SPECULATIVE_CONFIG='{"method":"dflash","num_speculative_tokens":7}'
QUANTIZATION=humming
ATTENTION_BACKEND=FLASHQLA
ADDITIONAL_CONFIG_JSON='{"keep":1,"gdn_prefill_backend":"flashqla_legacy","nested":{"vllm_sm75_x":1}}'
EOF
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" FAKE_CAPS=8.6 GPU_DEVICES=0,1
  export STATE_FILE="$console_state" LOG_DIR="$fixture_dir/logs"
  export RUNTIME_ROOT="$fixture_dir/runtime" MODEL_DIR="$fixture_dir/qwen4"
  export MODEL_FAMILY=qwen4_moe SERVED_NAME=qwen4 TP_SIZE=2 PP_SIZE=1 DP_SIZE=1
  export MAX_MODEL_LEN=4096 GPU_UTIL=0.9 MAX_NUM_SEQS=1 MAX_BATCHED_TOKENS=1024
  # Values the console build_launch_command passes in compat mode.
  export KV_CACHE_DTYPE=auto SPECULATIVE_METHOD=none SPECULATIVE_TOKENS=0
  export QUANTIZATION='' ATTENTION_BACKEND=''
  export ADDITIONAL_CONFIG_JSON='{"keep":1}'
  unset SPECULATIVE_MODEL SPECULATIVE_ATTENTION_BACKEND SPECULATIVE_DRAFT_TP_SIZE \
    SPECULATIVE_MAX_MODEL_LEN SPECULATIVE_KV_CACHE_DTYPE SPECULATIVE_DRAFT_SAMPLE_METHOD \
    SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION \
    SPECULATIVE_CONFIG
  source "$ROOT/launcher.sh"
  apply_non_sm75_compat_gate
  save_manager_state
  declare -A got=()
  while IFS= read -r -d '' key && IFS= read -r -d '' value; do
    got["$key"]=$value
  done < <(sm75_read_state_pairs "$console_state")
  [[ "${got[KV_CACHE_DTYPE]:-}" == "turboquant_k8v4" ]] || { echo "console path lost KV" >&2; exit 1; }
  [[ "${got[SPECULATIVE_METHOD]:-}" == "dflash" ]] || { echo "console path lost spec method" >&2; exit 1; }
  [[ "${got[SPECULATIVE_TOKENS]:-}" == "7" ]] || { echo "console path lost spec tokens" >&2; exit 1; }
  [[ "${got[SPECULATIVE_MODEL]:-}" == "$fixture_dir/draft" ]] || { echo "console path lost draft model" >&2; exit 1; }
  [[ "${got[SPECULATIVE_ATTENTION_BACKEND]:-}" == "TRITON_ATTN" ]] || { echo "console path lost draft attention" >&2; exit 1; }
  [[ "${got[SPECULATIVE_DRAFT_TP_SIZE]:-}" == "2" ]] || { echo "console path lost draft tp" >&2; exit 1; }
  [[ "${got[SPECULATIVE_MAX_MODEL_LEN]:-}" == "4096" ]] || { echo "console path lost draft max len" >&2; exit 1; }
  [[ "${got[SPECULATIVE_KV_CACHE_DTYPE]:-}" == "fp8" ]] || { echo "console path lost draft kv dtype" >&2; exit 1; }
  [[ "${got[SPECULATIVE_DRAFT_SAMPLE_METHOD]:-}" == "probabilistic" ]] || { echo "console path lost draft sampling" >&2; exit 1; }
  [[ "${got[SPECULATIVE_CONFIG]:-}" == '{"method":"dflash","num_speculative_tokens":7}' ]] || { echo "console path lost speculative JSON" >&2; exit 1; }
  [[ "${got[QUANTIZATION]:-}" == "humming" ]] || { echo "console path lost quantization" >&2; exit 1; }
  [[ "${got[ATTENTION_BACKEND]:-}" == "FLASHQLA" ]] || { echo "console path lost attention backend" >&2; exit 1; }
  [[ "${got[ADDITIONAL_CONFIG_JSON]:-}" == '{"keep":1,"gdn_prefill_backend":"flashqla_legacy","nested":{"vllm_sm75_x":1}}' ]] || { echo "console path lost raw additional config" >&2; exit 1; }
)

# ANSI-C encoded multiline state values stay on one physical line and cannot
# inject a second FORCE assignment when decoded.
multi_state="$fixture_dir/state-multiline"
cat > "$multi_state" <<'EOF'
launcher_state_version=2
FORCE_SM75_FEATURES=0
SERVED_NAME=$'alpha\nFORCE_SM75_FEATURES=1\nbeta'
EOF
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" STATE_FILE="$multi_state" LOG_DIR="$fixture_dir/logs"
  source "$ROOT/launcher.sh"
  load_manager_state
  [[ "${FORCE_SM75_FEATURES:-}" == "0" ]] || { echo "multiline state injected FORCE" >&2; exit 1; }
  [[ "${SERVED_NAME:-}" == $'alpha\nFORCE_SM75_FEATURES=1\nbeta' ]] || { echo "multiline state value not decoded" >&2; exit 1; }
)

# Unicode line/paragraph/next-line separators inside a quoted state value must
# not split the physical record or inject FORCE_SM75_FEATURES.
unicode_state="$fixture_dir/state-unicode-separators"
python3 - "$unicode_state" <<'PY'
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(
    "launcher_state_version=2\n"
    "FORCE_SM75_FEATURES=0\n"
    "SERVED_NAME=$'alpha\\u2028FORCE_SM75_FEATURES=1\\u2029beta\\u0085x'\n",
    encoding="utf-8",
)
PY
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" STATE_FILE="$unicode_state" LOG_DIR="$fixture_dir/logs"
  source "$ROOT/launcher.sh"
  load_manager_state
  [[ "${FORCE_SM75_FEATURES:-}" == "0" ]] || { echo "Unicode ANSI-C state injected FORCE" >&2; exit 1; }
  [[ "${SERVED_NAME:-}" == $'alpha\u2028FORCE_SM75_FEATURES=1\u2029beta\u0085x' ]] || { echo "Unicode ANSI-C state value not decoded" >&2; exit 1; }
)
raw_unicode_state="$fixture_dir/state-raw-unicode-separators"
python3 - "$raw_unicode_state" <<'PY'
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(
    "launcher_state_version=2\n"
    "FORCE_SM75_FEATURES=0\n"
    "SERVED_NAME='alpha\u2028FORCE_SM75_FEATURES=1\u2029beta\u0085x'\n",
    encoding="utf-8",
)
PY
(
  export PATH="$fixture_dir/bin:$PATH"
  export HOME="$HOME" STATE_FILE="$raw_unicode_state" LOG_DIR="$fixture_dir/logs"
  source "$ROOT/launcher.sh"
  load_manager_state
  [[ "${FORCE_SM75_FEATURES:-}" == "0" ]] || { echo "raw Unicode state injected FORCE" >&2; exit 1; }
  [[ "${SERVED_NAME:-}" == $'alpha\u2028FORCE_SM75_FEATURES=1\u2029beta\u0085x' ]] || { echo "raw Unicode state value not decoded" >&2; exit 1; }
)

echo "launcher_sm75_compat_ok"
