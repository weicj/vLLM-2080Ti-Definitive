# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path

import torch

norm_op = ct.CDLL(str(Path(__file__).with_name("norm.so"))).muse_norm
norm_op.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_float, ct.c_void_p]


def norm(mod, x, r=None, y=None):
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or mod.weight.dtype != x.dtype
        or mod.weight.numel() != 6656
    ):
        raise ValueError("Muse RMSNorm requires contiguous FP16 rows of width 6656")
    for other in (r, y):
        if other is not None and (
            other.shape != x.shape
            or other.device != x.device
            or other.dtype != x.dtype
            or not other.is_contiguous()
        ):
            raise ValueError("Residual or output layout mismatch")
    if y is None:
        y = torch.empty_like(x)
    rc = norm_op(
        x.data_ptr(),
        mod.weight.data_ptr(),
        r.data_ptr() if r is not None else None,
        y.data_ptr(),
        len(x),
        mod.variance_epsilon,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"Muse RMSNorm failed {rc}")
    return y
