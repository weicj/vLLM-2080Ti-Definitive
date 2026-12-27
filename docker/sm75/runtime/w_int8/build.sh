#!/usr/bin/env bash
set -euo pipefail
site=${1:?provide the vLLM site-packages directory}
cd "$(dirname "$0")"
out="$site/vllm_sm75_wint8"
mkdir -p "$out"
install -m 0644 vllm_sm75_wint8/*.py "$out/"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC \
    wint8.cu -o "$out/libsm75_wint8.so"
python3 -m compileall -q "$out"
install -m 0644 sm75_wint8.py \
    "$site/vllm/model_executor/layers/quantization/sm75_wint8.py"
python3 -m compileall -q \
    "$site/vllm/model_executor/layers/quantization/sm75_wint8.py"
