#!/usr/bin/env bash
# DCP2 long-context stability rerun (off/on) for the 4xT10 FP8 3x200K profile.
#
# Default suite (approx. 30 min including two startups on a warm JIT cache):
#   - 4K / 32K / 130K / ~200K needle prefill + TTFT (prefill_gate, warmup=1, repeats=2)
#   - fixed-prompt token/text hashes at 4K/32K/130K/~200K needles + 32K/~200K continuations
#   - 32K quality suite, 7 categories x 2 greedy runs (max_tokens=64)
# With --with-concurrency add a 3x~200K simultaneous needle probe (~6-8 min).
#
# This script only stops the container recorded under its own log directory.
# Run only inside an exclusively granted 4xT10 window. It never writes to host /tmp.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
EVIDENCE_ROOT="${EVIDENCE_ROOT:-/home/max/results/vllm-longctx-20261229}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$EVIDENCE_ROOT/scripts}"
MODEL_DIR="${MODEL_DIR:-/mnt/fxllm/safetensor/qwen/Qwen4-35B-A3B-FP8}"
SPEC_MODEL="${SPEC_MODEL:-/mnt/fxllm/safetensor/qwen/Qwen4-35B-A3B-DFlash2}"
PROFILE="${PROFILE:-qwen4-35b-a3b/fp8_w8a16/4x16G/tp4/dflash2-fp8kv-3x200K-text-image.env}"
PORT="${PORT:-18081}"
GPU_DEVICES="${GPU_DEVICES:-}"
LENGTHS="${LENGTHS:-4096,32768,130560,199872}"
CONT_LENGTHS="${CONT_LENGTHS:-32768,199872}"
QUALITY_LENGTH="${QUALITY_LENGTH:-32768}"
QUALITY_RUNS="${QUALITY_RUNS:-2}"
CONCURRENCY="${CONCURRENCY:-3}"
CONC_TARGET="${CONC_TARGET:-199500}"
START_TIMEOUT="${START_TIMEOUT:-900}"
WITH_CONCURRENCY=0
DRY_RUN=0
RUN_NAME="dcp2-stability-$(date +%Y%m%d-%H%M%S)"

usage() {
  cat <<'EOF'
Usage: dcp2_stability_ab.sh --gpu-devices IDS [options]

Required:
  --gpu-devices 10,11,12,13   Four 4xT10 GPUs on one PCIe P2P switch, exclusively idle.

Options:
  --port PORT                 Server port (default 18081).
  --with-concurrency          Also run one 3x~200K concurrent needle probe.
  --run-name NAME             Subdirectory under the persistent evidence root.
  --lengths LIST              Needle target lengths (default 4096,32768,130560,199872).
  --quality-length N          Quality-suite context length (default 32768).
  --dry-run                   Print configuration/commands without starting anything.
  -h, --help                  Show this help.

Notes:
  * 199872 target tokens + chat template = ~199895 prompt tokens, fitting MAX_MODEL_LEN=200000
    with room for max_tokens=24. The concurrency probe defaults to 199500 target tokens.
  * off  = --set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0
  * on   = default injection (both flags expected =1 in the container env).
  * Persistent output: $EVIDENCE_ROOT/<run-name>/<off|on>/ and compare JSONs at run root.
  * Helper probes live under $SCRIPTS_DIR (defaults to $EVIDENCE_ROOT/scripts).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-devices) GPU_DEVICES="${2:?--gpu-devices needs a value}"; shift 2 ;;
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --with-concurrency) WITH_CONCURRENCY=1; shift ;;
    --run-name) RUN_NAME="${2:?--run-name needs a value}"; shift 2 ;;
    --lengths) LENGTHS="${2:?--lengths needs a value}"; shift 2 ;;
    --quality-length) QUALITY_LENGTH="${2:?--quality-length needs a value}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$GPU_DEVICES" ]] || { echo "ERROR: --gpu-devices is required (4 devices, e.g. 10,11,12,13)." >&2; exit 2; }
IFS=, read -r -a GPU_LIST <<<"$GPU_DEVICES"
[[ "${#GPU_LIST[@]}" -eq 4 ]] || { echo "ERROR: exactly four GPU indices are required; got '$GPU_DEVICES'." >&2; exit 2; }
[[ "$RUN_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "ERROR: invalid --run-name '$RUN_NAME'." >&2; exit 2; }

OUT_DIR="$EVIDENCE_ROOT/$RUN_NAME"
CONTAINER_ENV_FILE=""
CURRENT_SIDE=""

preflight() {
  [[ -d "$REPO_DIR" ]] || { echo "ERROR: missing worktree $REPO_DIR" >&2; exit 1; }
  [[ -f "$REPO_DIR/launcher.sh" ]] || { echo "ERROR: missing launcher in $REPO_DIR" >&2; exit 1; }
  [[ -f "$REPO_DIR/profiles/$PROFILE" ]] || { echo "ERROR: missing profile $PROFILE" >&2; exit 1; }
  [[ -d "$MODEL_DIR" ]] || { echo "ERROR: missing model dir $MODEL_DIR" >&2; exit 1; }
  [[ -d "$SPEC_MODEL" ]] || { echo "ERROR: missing draft dir $SPEC_MODEL" >&2; exit 1; }
  for f in run_cpu_py.sh prefill_gate.py dcp2_output_check.py quality_suite.py compare_quality.py compare_suite.py dcp2_concurrency.py; do
    [[ -f "$SCRIPTS_DIR/$f" ]] || { echo "ERROR: missing helper $SCRIPTS_DIR/$f" >&2; exit 1; }
  done
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "ERROR: port $PORT already has a healthy server; refusing to start." >&2
    exit 1
  fi
  local busy=""
  local idx mem util
  while IFS=, read -r idx mem util; do
    idx="${idx// /}"; mem="${mem// /}"; util="${util// /}"
    for want in "${GPU_LIST[@]}"; do
      if [[ "$idx" == "$want" && "$mem" =~ ^[0-9]+$ && "$mem" -gt 1024 ]]; then
        busy+="GPU$idx=${mem}MiB "
      fi
    done
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)
  if [[ -n "$busy" ]]; then
    echo "ERROR: selected GPU(s) already in use ($busy); wait for an exclusive window." >&2
    exit 1
  fi
}

stop_side() {
  local side="$1"
  local side_dir="$OUT_DIR/$side"
  local log_dir="$side_dir/logs"
  local ctfile="$log_dir/vllm-Qwen4-35B-A3B-FP8.pid.container"
  local pidfile="$log_dir/vllm-Qwen4-35B-A3B-FP8.pid"
  if [[ -f "$ctfile" ]]; then
    local cid
    cid=$(cat "$ctfile" 2>/dev/null || true)
    if [[ -n "$cid" ]]; then
      if docker inspect "$cid" >/dev/null 2>&1; then
        docker stop --timeout 15 "$cid" >/dev/null 2>&1 || true
        docker rm -f "$cid" >/dev/null 2>&1 || true
        echo "stopped container $cid ($side)" >>"$OUT_DIR/$side/cleanup.log"
      fi
    fi
  fi
  if [[ -f "$pidfile" ]]; then
    local lpid
    lpid=$(cat "$pidfile" 2>/dev/null || true)
    [[ -n "$lpid" ]] && kill "$lpid" 2>/dev/null || true
  fi
  if [[ -f "$side_dir/launcher.pid" ]]; then
    local lpid
    lpid=$(cat "$side_dir/launcher.pid" 2>/dev/null || true)
    [[ -n "$lpid" ]] && kill "$lpid" 2>/dev/null || true
  fi
  CURRENT_SIDE=""
  sleep 4
  local deadline=$((SECONDS + 30))
  local idx mem
  while (( SECONDS < deadline )); do
    local occupied=0
    while IFS=, read -r idx mem; do
      idx="${idx// /}"; mem="${mem// /}"
      for want in "${GPU_LIST[@]}"; do
        if [[ "$idx" == "$want" && "$mem" =~ ^[0-9]+$ && "$mem" -gt 512 ]]; then
          occupied=1
        fi
      done
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
    (( occupied == 0 )) && break
    sleep 2
  done
}

cleanup() {
  local rc=$?
  if [[ -n "$CURRENT_SIDE" ]]; then
    echo "Cleaning up interrupted side '$CURRENT_SIDE'..." >&2
    stop_side "$CURRENT_SIDE" || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

launcher_cmd() {
  local side="$1"
  printf '%q ' "$REPO_DIR/launcher.sh" --non-interactive \
    --model-dir "$MODEL_DIR" --speculative-model "$SPEC_MODEL" \
    --profile "$PROFILE" --mode fast --gpu-devices "$GPU_DEVICES" \
    --tp-size 4 --pp-size 1 --port "$PORT" --start-timeout "$START_TIMEOUT" \
    --set PLE_PLACEMENT=ram
  if [[ "$side" == off ]]; then
    printf '%q ' --set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0
  fi
  printf '%q ' --log-dir "$OUT_DIR/$side/logs" \
    --state-file "$OUT_DIR/$side/start-manager.state"
}

run_side() {
  local side="$1"
  local expected=$([[ "$side" == off ]] && echo 0 || echo 1)
  local side_dir="$OUT_DIR/$side"
  local log_dir="$side_dir/logs"
  local evidence_side="/evidence/$RUN_NAME/$side"
  mkdir -p "$log_dir"

  echo "=== [$side] starting server (expected QSA flags=$expected) ==="
  CURRENT_SIDE="$side"
  local -a qsa_args=()
  if [[ "$side" == off ]]; then
    qsa_args+=(--set VLLM_SM75_QSA_INDEXER_CUBLAS=0 --set VLLM_SM75_QSA_ATTN_CUDA=0)
  fi
  ( cd "$REPO_DIR" && ./launcher.sh --non-interactive \
      --model-dir "$MODEL_DIR" --speculative-model "$SPEC_MODEL" \
      --profile "$PROFILE" --mode fast --gpu-devices "$GPU_DEVICES" \
      --tp-size 4 --pp-size 1 --port "$PORT" --start-timeout "$START_TIMEOUT" \
      --set PLE_PLACEMENT=ram \
      "${qsa_args[@]}" \
      --log-dir "$log_dir" --state-file "$side_dir/start-manager.state" \
      >"$side_dir/launch.out" 2>&1 ) &
  local launcher_pid=$!
  echo "$launcher_pid" >"$side_dir/launcher.pid"

  local deadline=$((SECONDS + START_TIMEOUT))
  local ready=0
  while (( SECONDS < deadline )); do
    if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$launcher_pid" 2>/dev/null; then
      wait "$launcher_pid" 2>/dev/null || true
      if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        ready=1
      fi
      break
    fi
    sleep 5
  done
  if (( ready == 0 )); then
    echo "ERROR: [$side] server did not become ready within ${START_TIMEOUT}s" >&2
    tail -30 "$side_dir/launch.out" >&2 || true
    stop_side "$side"
    return 1
  fi
  wait "$launcher_pid" 2>/dev/null || true

  local ctfile="$log_dir/vllm-Qwen4-35B-A3B-FP8.pid.container"
  [[ -f "$ctfile" ]] || { echo "ERROR: [$side] missing container id file $ctfile" >&2; stop_side "$side"; return 1; }
  local cid
  cid=$(cat "$ctfile")
  docker inspect "$cid" --format '{{range .Config.Env}}{{println .}}{{end}}' | sort >"$side_dir/container-env.txt"
  grep -Fxq "VLLM_QWEN4_SM75_TUNING=1" "$side_dir/container-env.txt" \
    || { echo "ERROR: [$side] VLLM_QWEN4_SM75_TUNING=1 missing" >&2; stop_side "$side"; return 1; }
  grep -Fxq "VLLM_SM75_QSA_INDEXER_CUBLAS=$expected" "$side_dir/container-env.txt" \
    || { echo "ERROR: [$side] VLLM_SM75_QSA_INDEXER_CUBLAS=$expected missing" >&2; stop_side "$side"; return 1; }
  grep -Fxq "VLLM_SM75_QSA_ATTN_CUDA=$expected" "$side_dir/container-env.txt" \
    || { echo "ERROR: [$side] VLLM_SM75_QSA_ATTN_CUDA=$expected missing" >&2; stop_side "$side"; return 1; }

  {
    date -u
    uptime
    free -g
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
    docker ps --format '{{.Names}} {{.Status}}'
  } >"$side_dir/system.txt"

  local rc=0
  local step
  for step in prefill output_check quality_suite; do
    case "$step" in
      prefill)
        echo "=== [$side] prefill_gate lengths=$LENGTHS ==="
        if ! bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/prefill_gate.py \
          --url "http://127.0.0.1:$PORT/v1" --model Qwen4-35B-A3B-FP8 \
          --tokenizer /models/Qwen4-35B-A3B-FP8 --endpoint chat \
          --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' \
          --lengths "$LENGTHS" --repeats 2 --warmup 1 --needle --max-tokens 24 \
          --format json --out "$evidence_side/prefill.json" \
          >"$side_dir/prefill.stdout" 2>&1; then
          echo "FAILED: [$side] prefill_gate" | tee -a "$side_dir/status.txt"
          rc=1
        fi
        ;;
      output_check)
        echo "=== [$side] fixed-prompt output_check ==="
        if ! bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/dcp2_output_check.py \
          --url "http://127.0.0.1:$PORT/v1" --model Qwen4-35B-A3B-FP8 \
          --tokenizer /models/Qwen4-35B-A3B-FP8 --endpoint chat \
          --lengths "$LENGTHS" --continuation-lengths "$CONT_LENGTHS" \
          --max-tokens 24 --needle-code LONGCTX7 \
          --out "$evidence_side/output_check.json" \
          >"$side_dir/output_check.stdout" 2>&1; then
          echo "FAILED: [$side] output_check" | tee -a "$side_dir/status.txt"
          rc=1
        fi
        ;;
      quality_suite)
        echo "=== [$side] quality_suite length=$QUALITY_LENGTH runs=$QUALITY_RUNS ==="
        if ! bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/quality_suite.py \
          --url "http://127.0.0.1:$PORT/v1" --model Qwen4-35B-A3B-FP8 \
          --tokenizer /models/Qwen4-35B-A3B-FP8 --length "$QUALITY_LENGTH" \
          --runs "$QUALITY_RUNS" --max-tokens 64 --needle-code LONGCTX7 \
          --out "$evidence_side/quality_suite.json" \
          >"$side_dir/quality_suite.stdout" 2>&1; then
          echo "FAILED: [$side] quality_suite" | tee -a "$side_dir/status.txt"
          rc=1
        fi
        ;;
    esac
  done

  if (( WITH_CONCURRENCY == 1 )); then
    echo "=== [$side] concurrency=${CONCURRENCY} x target=${CONC_TARGET} ==="
    if ! bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/dcp2_concurrency.py \
      --url "http://127.0.0.1:$PORT/v1" --model Qwen4-35B-A3B-FP8 \
      --tokenizer /models/Qwen4-35B-A3B-FP8 --length "$CONC_TARGET" \
      --concurrency "$CONCURRENCY" --max-tokens 24 --needle-code LONGCTX7 \
      --out "$evidence_side/concurrency.json" \
      >"$side_dir/concurrency.stdout" 2>&1; then
      echo "FAILED: [$side] concurrency" | tee -a "$side_dir/status.txt"
      rc=1
    fi
  fi

  echo "=== [$side] stopping server ==="
  stop_side "$side"
  return "$rc"
}

if (( DRY_RUN == 1 )); then
  echo "dry-run: RUN_NAME=$RUN_NAME"
  echo "dry-run: GPU_DEVICES=$GPU_DEVICES PORT=$PORT OUT_DIR=$OUT_DIR"
  echo "dry-run: PROFILE=$PROFILE MODEL_DIR=$MODEL_DIR SPEC_MODEL=$SPEC_MODEL"
  echo "dry-run: LENGTHS=$LENGTHS CONT_LENGTHS=$CONT_LENGTHS QUALITY_LENGTH=$QUALITY_LENGTH WITH_CONCURRENCY=$WITH_CONCURRENCY CONCURRENCY=$CONCURRENCY CONC_TARGET=$CONC_TARGET"
  echo "dry-run: off launch: $(launcher_cmd off)"
  echo "dry-run: on  launch: $(launcher_cmd on)"
  exit 0
fi

preflight
mkdir -p "$OUT_DIR/off" "$OUT_DIR/on"
echo "Evidence directory: $OUT_DIR"

overall=0
if ! run_side off; then overall=1; fi
if ! run_side on; then overall=1; fi

if [[ -f "$OUT_DIR/off/output_check.json" && -f "$OUT_DIR/on/output_check.json" ]]; then
  bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/compare_quality.py \
    "/evidence/$RUN_NAME/off/output_check.json" "/evidence/$RUN_NAME/on/output_check.json" \
    --out "/evidence/$RUN_NAME/compare-output.json" \
    >"$OUT_DIR/compare-output.stdout" 2>&1 || overall=1
fi
if [[ -f "$OUT_DIR/off/quality_suite.json" && -f "$OUT_DIR/on/quality_suite.json" ]]; then
  bash "$SCRIPTS_DIR/run_cpu_py.sh" /evidence/scripts/compare_suite.py \
    "/evidence/$RUN_NAME/off/quality_suite.json" "/evidence/$RUN_NAME/on/quality_suite.json" \
    --out "/evidence/$RUN_NAME/compare-suite.json" \
    >"$OUT_DIR/compare-suite.stdout" 2>&1 || overall=1
fi

{
  echo "run=$RUN_NAME profile=$PROFILE port=$PORT gpu_devices=$GPU_DEVICES"
  echo "lengths=$LENGTHS cont_lengths=$CONT_LENGTHS quality_length=$QUALITY_LENGTH with_concurrency=$WITH_CONCURRENCY"
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "status=$([[ $overall == 0 ]] && echo ok || echo failures)"
  for side in off on; do
    echo "--- $side status ---"
    cat "$OUT_DIR/$side/status.txt" 2>/dev/null || echo "no test failures recorded"
  done
  echo "--- final GPU snapshot ---"
  nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
} >"$OUT_DIR/summary.txt"
cat "$OUT_DIR/summary.txt"
exit "$overall"
