# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path

import torch
from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce

lib = ct.CDLL(str(Path(__file__).with_name("ipc.so")))
lib.exchange.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_uint, ct.c_void_p]
ptrs = None
counter = 0
maxbytes = 64 * 1024 * 1024


def reduce(t, stream):
    global ptrs, counter
    if not (
        t.is_cuda
        and t.is_contiguous()
        and t.dtype == torch.float16
        and t.nbytes % 16 == 0
        and t.nbytes <= maxbytes
    ):
        raise ValueError("Invalid Muse peer transfer size or layout")
    tp = get_tp_group()
    rank = tp.rank_in_group
    if ptrs is None:
        if tp.world_size != 2:
            raise ValueError("Muse exchange requires TP2")
        ptrs = CustomAllreduce.create_shared_buffer(maxbytes + 256, tp.cpu_group)
        if lib.reset_flags(ct.c_void_p(ptrs[rank])):
            raise RuntimeError("IPC flag initialization failed")
        torch.cuda.synchronize()
        torch.distributed.barrier(group=tp.cpu_group)
    counter += 1
    rc = lib.exchange(
        ptrs[rank], ptrs[1 - rank], t.data_ptr(), t.nbytes, counter, stream.cuda_stream
    )
    if rc:
        raise RuntimeError(f"IPC exchange failed {rc}")
