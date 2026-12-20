#!/usr/bin/env bash
set -euo pipefail
site=${1:?provide the vLLM site-packages directory}
cd "$(dirname "$0")"
out="$site/vllm_sm75_muse"
mkdir -p "$out"
install -m 0644 vllm_sm75_muse/*.py "$out/"
for unit in unpack norm ipc embed; do
  "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC \
      "vllm_sm75_muse/$unit.cu" -o "$out/$unit.so"
done
python3 -m compileall -q "$out"
