#!/usr/bin/env bash
set -euo pipefail
site=${1:?provide the vLLM site-packages directory}
cd "$(dirname "$0")"
out="$site/vllm_sm75_muse"
mkdir -p "$out"
install -m 0644 vllm_sm75_muse/*.py "$out/"
for unit in unpack norm ipc embed mqa; do
  name=$unit
  if [[ $unit == mqa ]]; then name=mqa_kernel; fi
  flags=()
  if [[ $unit == mqa ]]; then flags+=(--use_fast_math); fi
  "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC "${flags[@]}" \
      "vllm_sm75_muse/$unit.cu" -o "$out/$name.so"
done
python3 -m compileall -q "$out"
