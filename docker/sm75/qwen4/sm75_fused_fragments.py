# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in SM75 packing kernels for Qwen4 GDN.

The QKV kernel replaces split, reshape, and concatenation with one
Triton launch that writes the same packed Q, K, and V blocks. The gating
kernel packs both strided gate vectors into contiguous buffers in one
launch. Both kernels preserve the source values and support CUDA Graph
capture.

Set ``VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`` to enable both kernels on SM75.
The model uses the existing PyTorch operations for unsupported inputs.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

ENV_VAR = "VLLM_QWEN4_SM75_FUSED_FRAGMENTS"

_FUSIONS_LOGGED = False


def sm75_fused_fragments_enabled() -> bool:
    """Enable the opt-in fusions only on SM75."""
    return (
        current_platform.is_device_capability(75)
        and os.environ.get(ENV_VAR) == "1"
    )


def _log_fusions_once() -> None:
    global _FUSIONS_LOGGED
    if not _FUSIONS_LOGGED:
        _FUSIONS_LOGGED = True
        logger.info_once(
            "SM75 fused fragments ACTIVE (env %s): GDN rearrange_mixed_qkv "
            "split+cat fused into 1 packed-split kernel (packed-split, 30 GDN "
            "layers); GDN b/a contiguous pack fused into 1 kernel (pack ba, 30 "
            "GDN layers). Shared-expert gate fusions are defined but NOT wired "
            "in this deployment. "
            "Set %s=0 to revert to eager paths.",
            ENV_VAR,
            ENV_VAR,
        )


# ---------------------------------------------------------------------------
# 2. GDN packed qkv split (rearrange_mixed_qkv) fusion
# ---------------------------------------------------------------------------


@triton.jit
def _sm75_packed_qkv_kernel(
    src_ptr,
    dst_ptr,
    T,
    Q,
    Kd,
    Vd,
    stride_sm,
    BLOCK_W: tl.constexpr,
):
    """Single-launch replacement for
    ``torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)])`` where
    q/k/v are column slices of ``src`` [T, Q+Kd+Vd] (unit inner stride).

    dst layout (identical to the eager cat):
      [ q block: T*Q ][ k block: T*Kd ][ v block: T*Vd ]
    with token t's q row at q-block offset t*Q, etc.
    """
    pid_t = tl.program_id(0)
    pid_seg = tl.program_id(1)
    if pid_seg == 0:
        width = Q
        src_off = 0
        dst_off = pid_t * Q
    elif pid_seg == 1:
        width = Kd
        src_off = Q
        dst_off = T * Q + pid_t * Kd
    else:
        width = Vd
        src_off = Q + Kd
        dst_off = T * Q + T * Kd + pid_t * Vd

    src_base = src_ptr + pid_t * stride_sm + src_off
    for w0 in range(0, width, BLOCK_W):
        offs = w0 + tl.arange(0, BLOCK_W)
        mask = offs < width
        v = tl.load(src_base + offs, mask=mask, other=0.0)
        tl.store(dst_ptr + dst_off + offs, v, mask=mask)


def sm75_packed_qkv_split(
    mixed_qkv: torch.Tensor, q_dim: int, k_dim: int, v_dim: int
) -> torch.Tensor:
    """Packed [q|k|v] 1-D buffer from ``mixed_qkv`` [T, q+k+v] in one launch.

    Requires unit inner stride on ``mixed_qkv`` and T > 0.
    """
    _log_fusions_once()
    T = mixed_qkv.shape[0]
    assert mixed_qkv.dim() == 2 and mixed_qkv.stride(1) == 1 and T > 0
    assert mixed_qkv.shape[1] == q_dim + k_dim + v_dim
    total = q_dim + k_dim + v_dim
    if mixed_qkv.shape[1] != total:
        raise ValueError("The packed QKV width must equal the sum of the Q, K, and V widths")
    dst = torch.empty(T * total, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    _sm75_packed_qkv_kernel[(T, 3)](
        mixed_qkv,
        dst,
        T,
        q_dim,
        k_dim,
        v_dim,
        mixed_qkv.stride(0),
        BLOCK_W=1024,
        num_warps=4,
    )
    return dst


# ---------------------------------------------------------------------------
# 3. GDN b/a gating-vector pack fusion
# ---------------------------------------------------------------------------


@triton.jit
def _sm75_ba_pack_kernel(
    b_ptr,
    a_ptr,
    ob_ptr,
    oa_ptr,
    T,
    H,
    stride_bm,
    stride_am,
    BLOCK_H: tl.constexpr,
):
    """Materialize contiguous copies of b [T, H] and a [T, H] (strided row
    views, unit inner stride) in one launch instead of two .contiguous()
    kernels."""
    pid_t = tl.program_id(0)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        b = tl.load(b_ptr + pid_t * stride_bm + offs, mask=mask, other=0.0)
        a = tl.load(a_ptr + pid_t * stride_am + offs, mask=mask, other=0.0)
        tl.store(ob_ptr + pid_t * H + offs, b, mask=mask)
        tl.store(oa_ptr + pid_t * H + offs, a, mask=mask)


def sm75_pack_ba(b: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One-launch contiguous materialization of ``b`` and ``a`` (same shape,
    unit inner stride).  Returns new contiguous tensors."""
    _log_fusions_once()
    T, H = b.shape
    assert a.shape == b.shape and b.dim() == 2 and T > 0
    assert b.stride(1) == 1 and a.stride(1) == 1
    ob = torch.empty((T, H), dtype=b.dtype, device=b.device)
    oa = torch.empty((T, H), dtype=a.dtype, device=a.device)
    _sm75_ba_pack_kernel[(T,)](
        b,
        a,
        ob,
        oa,
        T,
        H,
        b.stride(0),
        a.stride(0),
        BLOCK_H=1024,
        num_warps=4,
    )
    return ob, oa
