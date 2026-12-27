#!/usr/bin/env bash
set -euo pipefail
site=${1:?provide the vLLM site-packages directory}
cd "$(dirname "$0")"
out="$site/vllm_sm75_muse"
mkdir -p "$out"
install -m 0644 vllm_sm75_muse/*.py "$out/"
for unit in norm embed; do
  "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC \
      "vllm_sm75_muse/$unit.cu" -o "$out/$unit.so"
done
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -std=c++17 -arch=sm_75 --shared -Xcompiler -fPIC \
    "vllm_sm75_muse/w4a8.cu" -o "$out/libw4a8.so"
python3 -m compileall -q "$out"

ops="$site/vllm/v1/attention/ops"
install -m 0644 int4_g32_gqa_mma.cu int4_g32_gqa_mma.py "$ops/"
python3 - "$ops" <<'PY'
import os
import subprocess
import sys
import sysconfig
from torch.utils.cpp_extension import include_paths, library_paths

ops = sys.argv[1]
cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
cu = os.path.join(ops, "int4_g32_gqa_mma.cu")
so = os.path.join(
    ops, "int4_g32_gqa_mma_ext" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
)
incs = []
for p in include_paths() + [sysconfig.get_path("include"), os.path.join(cuda_home, "include")]:
    incs += ["-isystem", p]
libs = []
for p in library_paths() + [os.path.join(cuda_home, "lib64")]:
    libs += ["-L" + p]
cmd = [
    os.path.join(cuda_home, "bin", "nvcc"),
    "-DTORCH_EXTENSION_NAME=int4_g32_gqa_mma_ext",
    "-DTORCH_API_INCLUDE_EXTENSION_H",
    *incs,
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-Xcompiler", "-fPIC",
    "-O3", "--use_fast_math", "-std=c++20",
    "-gencode=arch=compute_75,code=sm_75",
    "-shared", cu,
    *libs,
    "-lc10", "-lc10_cuda", "-ltorch_cpu", "-ltorch_cuda", "-ltorch", "-ltorch_python", "-lcudart",
    "-o", so,
]
subprocess.check_call(cmd)
PY
python3 -m compileall -q "$ops/int4_g32_gqa_mma.py"
