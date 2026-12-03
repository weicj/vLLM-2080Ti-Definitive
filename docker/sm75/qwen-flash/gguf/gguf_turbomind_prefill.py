# SPDX-License-Identifier: Apache-2.0
"""Indexed TurboMind grouped GEMM over packed GPU-resident GGUF experts.

The routing and packed-weight formats follow 1Cat-vLLM v1.5.4.
"""

import ctypes
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .gguf_q2_compact import Q2_COMPACT


@lru_cache(maxsize=1)
def _library():
    library = ctypes.CDLL(os.environ["VLLM_QWEN_GGUF_TURBOMIND_LIBRARY"])
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    library.gguf_tm_create.argtypes = [integer]
    library.gguf_tm_create.restype = ptr
    library.gguf_tm_transcode.argtypes = (
        [integer, ptr, ptr, integer, integer] + [ptr] * 4 + [integer] * 3 + [ptr] * 2
    )
    library.gguf_tm_gemm.argtypes = [ptr] + [integer] * 5 + [ptr] * 11
    return library


@lru_cache(maxsize=None)
def _workspace(device: torch.device, stream: int):
    library = _library()
    engine = library.gguf_tm_create(device.index)
    if not engine:
        raise RuntimeError("TurboMind could not initialize on the GGUF prefill device")
    scratch = tuple(
        torch.zeros(size, dtype=torch.uint8, device=device)
        for size in (1 << 20, 32 << 20, 1 << 20, 4)
    )
    return engine, scratch


@triton.jit
def _unroute(down, inverse, ids, weights, output, error, experts: tl.constexpr,
             width: tl.constexpr, top_k: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    column = tl.program_id(1) * block + tl.arange(0, block)
    acc = tl.zeros((block,), tl.float32)
    for choice in tl.static_range(top_k):
        route = token * top_k + choice
        expert = tl.load(ids + route)
        valid = (expert >= 0) & (expert < experts)
        position = tl.load(inverse + route)
        scale = tl.load(weights + route).to(tl.float32)
        value = tl.load(down + position * width + column, valid & (column < width), 0)
        weighted = (scale * value.to(tl.float32)).to(tl.float16).to(tl.float32)
        acc += tl.where(valid, weighted, 0)
    acc = tl.where(tl.load(error) == 0, acc, float("nan"))
    tl.store(output + token * width + column, acc, column < width)


def turbomind_prefill(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_type: int,
    down_type: int,
) -> torch.Tensor:
    num_tokens, width = x.shape
    experts, gate_rows, _ = w13.shape
    top_k = topk_ids.shape[1]
    route_count = topk_ids.numel()
    library = _library()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    engine, scratch = _workspace(x.device, stream)
    indices = torch.arange(experts, device=x.device, dtype=torch.int32)
    count = torch.full((1,), experts, device=x.device, dtype=torch.int32)
    error = torch.zeros_like(count)
    ids = topk_ids.contiguous().flatten()
    sorted_ids, route_order = ids.masked_fill(
        (ids < 0) | (ids >= experts), experts
    ).sort(stable=True)
    offsets = torch.searchsorted(
        sorted_ids, torch.arange(experts + 1, device=x.device, dtype=sorted_ids.dtype),
        out_int32=True,
    )
    # The optional a_indices argument is in sorted route order.
    token_order = (route_order // top_k).to(torch.int32)
    inverse = torch.empty_like(token_order)
    inverse.scatter_(
        0, route_order, torch.arange(route_count, device=x.device, dtype=torch.int32)
    )

    def projection(bank, kind, inputs, n, k, out, input_order=None):
        packed = bank.shape[-1]
        group = 16 if kind in (17, 22) else 32
        is_lut4 = kind == 20
        wb = n * k // (2 if is_lut4 else 4)
        stat_bytes = {18: 8, 20: 2, 21: 8}.get(kind, 4)
        sb = n * (k // group) * stat_bytes
        canonical = torch.empty(experts * (wb + sb), dtype=torch.uint8, device=x.device)
        w = canonical.data_ptr()
        s = w + experts * wb
        src = bank.data_ptr() + indices.to(torch.int64) * bank.stride(0)
        up = src + (n // 2) * packed if input_order is not None else None
        weight_ptrs = torch.empty((experts, 2), dtype=torch.int64, device=x.device)
        stat_ptrs = torch.empty_like(weight_ptrs)
        weight_ptrs[:, 0] = w + indices.to(torch.int64) * wb
        weight_ptrs[:, 1] = 32 * k
        stat_ptrs[:, 0] = s + indices.to(torch.int64) * sb
        stat_ptrs[:, 1] = n
        status = library.gguf_tm_transcode(
            kind, w, s, wb, sb, src.data_ptr(), up.data_ptr() if up is not None else None,
            indices.data_ptr(), count.data_ptr(), n, k, packed, error.data_ptr(), stream,
        )
        if status:
            raise RuntimeError(f"TurboMind GGUF transcode failed for kind {kind}: {status}")
        status = library.gguf_tm_gemm(
            engine, kind, route_count, n, k, experts, inputs.data_ptr(),
            input_order.data_ptr() if input_order is not None else None,
            offsets.data_ptr(), weight_ptrs.data_ptr(), stat_ptrs.data_ptr(),
            out.data_ptr(), *(buffer.data_ptr() for buffer in scratch), stream,
        )
        if status:
            raise RuntimeError(f"TurboMind grouped GEMM failed for kind {kind}: {status}")

    hidden = x.new_empty((route_count, gate_rows // 2))
    projection(w13, gate_type, x, gate_rows, width, hidden, token_order)
    down = x.new_empty((route_count, width))
    storage_type = 43 if down_type == Q2_COMPACT else down_type
    projection(w2, storage_type, hidden, width, gate_rows // 2, down)
    output = torch.empty_like(x)
    _unroute[(num_tokens, triton.cdiv(width, 512))](
        down, inverse, ids, topk_weights.contiguous(), output, error, experts,
        width, top_k, 512,
    )
    return output
