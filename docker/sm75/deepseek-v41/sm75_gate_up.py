# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused single-token GGUF gate/up projection and clamped SwiGLU."""

from ctypes import CDLL, c_float, c_int, c_void_p
from pathlib import Path

import torch

_library = CDLL(str(Path(__file__).with_name("_sm75_gate_up.so")))
_launch = _library.fused_gate_fp16
_launch.argtypes = (
    c_int, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
    c_int, c_int, c_int, c_void_p, c_float,
)
_launch.restype = c_int


def gate_up(
    x: torch.Tensor,
    weights: torch.Tensor,
    expert_ids: torch.Tensor,
    weight_type: int,
    intermediate_size: int,
    clamp: float,
) -> torch.Tensor:
    width = x.shape[1]
    num_routes = expert_ids.numel()
    q8 = x.new_empty((width // 32 * 9,), dtype=torch.int32)
    output = x.new_zeros((num_routes, intermediate_size))
    with torch.cuda.device(x.device):
        status = _launch(
            weight_type, weights.data_ptr(), x.data_ptr(), q8.data_ptr(),
            output.data_ptr(), expert_ids.data_ptr(), num_routes, width,
            intermediate_size, torch.cuda.current_stream(x.device).cuda_stream,
            clamp,
        )
    if status:
        raise RuntimeError(f"Fused SM75 GGUF gate/up launch failed (CUDA {status})")
    return output
