# Independent two-device smoke test. Use two free GPUs with PCIe peer access.
import os

os.environ["CUDA_MODULE_LOADING"] = "EAGER"
import ctypes as ct
from pathlib import Path

import torch
import vllm_sm75_muse

lib = ct.CDLL(str(Path(vllm_sm75_muse.__file__).with_name("ipc.so")))
lib.exchange.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_uint, ct.c_void_p]
rt = ct.CDLL("libcudart.so.13")
torch.manual_seed(42)
buffers = [
    torch.zeros(32 * 1024 * 1024, device=f"cuda:{i}", dtype=torch.uint8)
    for i in range(2)
]
for i in range(2):
    with torch.cuda.device(i):
        rc = rt.cudaDeviceEnablePeerAccess(1 - i, 0)
        if rc not in (0, 704):
            raise RuntimeError(rc)
        rt.cudaGetLastError()
        torch.cuda.synchronize()
streams = [torch.cuda.Stream(device=i) for i in range(2)]
for ticket, rows in enumerate([1536, 512, 1, 993, 2048, 1536], 1):
    local = [
        torch.randn(rows, 6656, dtype=torch.float16, device=f"cuda:{i}")
        for i in range(2)
    ]
    ref = local[0] + local[1].to("cuda:0")
    for i in range(2):
        torch.cuda.synchronize(i)
    for i in range(2):
        with torch.cuda.device(i):
            x = local[i]
            rc = lib.exchange(
                buffers[i].data_ptr(),
                buffers[1 - i].data_ptr(),
                x.data_ptr(),
                x.nbytes,
                ticket,
                streams[i].cuda_stream,
            )
            if rc:
                raise RuntimeError(rc)
    for stream in streams:
        stream.synchronize()
    for x in local:
        torch.testing.assert_close(x, ref.to(x.device), rtol=0, atol=0)
    print(rows, "OK")
