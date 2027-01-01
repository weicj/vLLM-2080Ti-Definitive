# SPDX-License-Identifier: Apache-2.0
"""Build the Qwen4 extensions against the runtime's CUDA and Torch."""
import shutil
import sys
import tempfile
from pathlib import Path

from torch.utils.cpp_extension import load

source = Path(__file__).parent
site = Path(sys.argv[1])
qwen4 = site / "vllm/models/qwen4_exp/nvidia"

for name, filename, target, python_module, defines in (
    ("qwen4_sm75_gdn", "gdn_checkpoints.cu", site, True, ["-DQWEN4_SM75_GDN_COLS=1"]),
    ("qwen4_sm75_qsa_wmma", "qsa_sm75_wmma.cu", qwen4, False, []),
    # Keep deterministic FP32 arithmetic consistent with the other Qwen4
    # extensions: no fast-math for the paged QSA kernel. Re-benchmark
    # 2x2080Ti / 4xT10 performance separately; correctness/determinism first.
    ("qwen4_sm75_qsa_paged", "qsa_sm75_paged.cu", qwen4 / "ops", True, []),
    # The indexer keeps --use_fast_math from the validated #292 kernel: it
    # only performs WMMA FP32 accumulation plus fmaxf/add reductions (no
    # div/sqrt/transcendentals), and the T10 A/B in the Qwen4 guide was
    # measured with this flag. Re-benchmark before changing it.
    ("qwen4_sm75_qsa_indexer", "qsa_sm75_indexer.cu", qwen4 / "ops", True, ["--use_fast_math"]),
    ("qsa_det_topk", "qsa_det_topk.cu", qwen4 / "ops", True, ["-std=c++20"]),
    ("qwen4_sm75_dcp_direct_fp32", "dcp_direct_a2a_fp32.cu", qwen4, False, []),
):
    with tempfile.TemporaryDirectory(prefix=name) as build_dir:
        load(
            name=name,
            sources=[str(source / filename)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", *defines],
            extra_cflags=["-O3"],
            is_python_module=python_module,
        )
        shutil.copy2(Path(build_dir) / f"{name}.so", target)
