# SPDX-License-Identifier: Apache-2.0
import os
import runpy
import subprocess
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

source, build, destination = (Path(arg).resolve() for arg in sys.argv[1:])
csrc = source / "csrc"
moe = csrc / "moe" / "marlin_moe_wna16"
patch_path = Path(
    os.environ.get("MARLIN_EPILOGUE_PATCH", Path(__file__).with_name("epilogue.patch"))
)
subprocess.run(
    ["patch", "--directory", str(source), "-p1", "--batch", "--fuzz=0",
     "-i", str(patch_path)],
    check=True,
)

# Use upstream's schedules and dispatch table for just the Turing NVFP4 kernels.
sys.argv = ["generate_kernels.py", "7.5", str(moe)]
generator = runpy.run_path(str(csrc / "quantization/marlin/generate_kernels.py"))
generate = generator["generate_new_kernels"]
configs = generate.__globals__["QUANT_CONFIGS"]
configs[:] = [config for config in configs if config.get("s_type") == "kFE4M3fn"]
assert len(configs) == 1
generate()

ops = moe / "ops.cu"

build.mkdir(parents=True, exist_ok=True)
library = load(
    name="_vllm_sm75_nvfp4_marlin",
    sources=[str(ops), *map(str, sorted(moe.glob("sm75_kernel_*.cu")))],
    extra_include_paths=[str(csrc)],
    extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "-use_fast_math",
                       "-static-global-template-stub=false",
                       "-DUSE_CUDA", "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
                       "-DMARLIN_NAMESPACE_NAME=marlin_nvfp4_sm75"],
    build_directory=str(build),
    is_python_module=False,
    verbose=True,
)
subprocess.run(["install", "-m", "755", library, str(destination)], check=True)
