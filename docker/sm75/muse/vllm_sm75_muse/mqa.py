# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path

import torch

lib = ct.CDLL(str(Path(__file__).with_name("mqa_kernel.so")))
op = lib.launch
op.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 6 + [ct.c_float, ct.c_int, ct.c_void_p]


def run(q, k, v, pages, out, n, mode, scale=128**-0.5):
    m = q.shape[0]
    if (
        mode not in (6, 7)
        or q.shape != (m, 16, 128)
        or q.stride()[1:] != (128, 1)
        or out.shape != q.shape
        or out.stride()[1:] != (128, 1)
        or k.stride() != v.stride()
        or k.shape != v.shape
        or k.stride(-1) != 1
        or pages.dtype != torch.int32
        or pages.numel() < (n + 63) // 64
        or not pages.is_contiguous()
        or k.shape[1:-1] not in ((1, 64), (64, 1))
        or k.shape[-1] != 128
        or not q.is_cuda
        or any(t.device != q.device for t in (k, v, out, pages))
        or not (
            k.dtype == v.dtype == q.dtype == out.dtype == torch.float16 and n >= m > 0
        )
        or k.stride(0) * k.size(0) >= 2**31
    ):
        raise ValueError("Unsupported SM75 MQA geometry or dtype")
    w = workspace(q.device, n)
    rc = op(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        pages.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        k.stride(0),
        k.stride(1 if k.shape[1] == 64 else 2),
        m,
        n,
        q.stride(0),
        out.stride(0),
        scale,
        mode,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(rc)
    return out


_pool = {}


def workspace(device, n):
    if n > 262144:
        raise ValueError("KV length exceeds 256K")
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _pool:
        _pool[key] = torch.empty((4096, 8192), device=device, dtype=torch.int32)
    return _pool[key]
