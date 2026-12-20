# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path

import torch

unpack = ct.CDLL(str(Path(__file__).with_name("unpack.so"))).unpack
unpack.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
unpack.restype = ct.c_int


def dense(layer):
    cached = getattr(layer, "_sm75_muse_dense_weight", None)
    if cached is not None:
        return cached
    n, k = layer.output_size_per_partition, layer.input_size_per_partition
    if (
        n % 64
        or k % 64
        or layer.weight.numel() * 8 != n * k
        or layer.weight_scale.numel() * 16 != n * k
        or layer.weight.dtype != torch.int32
        or layer.weight_scale.element_size() != 1
        or layer.weight_global_scale.dtype != torch.float32
        or layer.weight_global_scale.numel() != 1
        or not layer.weight.is_contiguous()
        or not layer.weight_scale.is_contiguous()
    ):
        raise ValueError("Expected a contiguous, unpadded Marlin NVFP4 matrix")
    w = torch.empty((n, k), device=layer.weight.device, dtype=torch.float16)
    rc = unpack(
        layer.weight.data_ptr(),
        layer.weight_scale.data_ptr(),
        layer.weight_global_scale.data_ptr(),
        w.data_ptr(),
        n,
        k,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"Marlin unpack failed with CUDA status {rc}")
    layer._sm75_muse_dense_weight = w
    return w


def forward(layer, x, bias):
    return torch.nn.functional.linear(x, dense(layer), bias)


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


comm_stream = None


def pipelined(layer, positions, h):

    global comm_stream
    if comm_stream is None:
        comm_stream = torch.cuda.Stream(priority=-1)
    from . import muse_ipc

    main = torch.cuda.current_stream()

    # NCCL is still used for other operations. On this path the transfer
    # waits on its producer and consumers wait on the corresponding event.
    def reduce(t):
        comm_stream.wait_stream(main)
        muse_ipc.reduce(t, comm_stream)
        return comm_stream.record_event()

    a = layer.self_attn(positions, norm(layer.input_layernorm, h), skip_out=True)
    wo = dense(layer.self_attn.o_proj)
    buf = torch.empty_like(h)
    chunks = list(range(0, len(h), 1536))
    slices = [slice(i, i + 1536) for i in chunks]
    ready = []
    for sl in slices:
        torch.mm(a[sl], wo.T, out=buf[sl])
        ready.append(reduce(buf[sl]))
    del wo, a
    gate = dense(layer.mlp.gate_up_proj)
    down = dense(layer.mlp.down_proj)
    res = torch.empty_like(h)
    for sl, event in zip(slices, ready):
        main.wait_event(event)
        norm(layer.post_attention_layernorm, buf[sl], h[sl], res[sl])
        x = norm(layer.pre_feedforward_layernorm, res[sl])
        act = layer.mlp.act_fn(torch.mm(x, gate.T))
        torch.mm(act, down.T, out=buf[sl])
        reduce(buf[sl])
    main.wait_stream(comm_stream)
    return norm(layer.post_feedforward_layernorm, buf, res), res
