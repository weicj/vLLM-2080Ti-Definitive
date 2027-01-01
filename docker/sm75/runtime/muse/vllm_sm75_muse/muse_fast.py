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


def norm_quant(mod, x):
    """Fused RMSNorm + activation quantization for a custom W4A8 consumer."""
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or mod.weight.dtype != x.dtype
        or not mod.weight.is_contiguous()
        or mod.weight.numel() != 6656
    ):
        return None
    from . import w4a8

    rows = int(x.shape[0])
    if rows == 0:
        return None
    stream = torch.cuda.current_stream(x.device).cuda_stream
    codes, sums, scales = w4a8.get_workspace(
        x, rows, 6656, stream=stream
    )
    w4a8.norm_quantize(
        x,
        mod.weight,
        codes,
        sums,
        scales,
        rows,
        float(mod.variance_epsilon),
        stream,
    )
    return (tuple(x.shape), rows, 6656, codes, sums, scales)


def silu_quant(gate_up):
    """Fused SwiGLU + activation quantization for the MLP down projection."""
    if (
        gate_up.ndim != 2
        or gate_up.shape[1] != 19968
        or not gate_up.is_contiguous()
        or gate_up.dtype != torch.float16
    ):
        return None
    rows = int(gate_up.shape[0])
    if rows == 0:
        return None
    from . import w4a8

    # Fused SwiGLU consumes the [rows, 2*k] gate/up stack but writes the
    # post-SwiGLU [rows, k] activations into a half-width scratch.
    stream = torch.cuda.current_stream(gate_up.device).cuda_stream
    codes, sums, scales = w4a8.get_workspace(
        gate_up, rows, 9984, input_width=gate_up.shape[1], stream=stream
    )
    w4a8.silu_quantize(
        gate_up,
        codes,
        sums,
        scales,
        rows,
        stream,
    )
    return ((rows, 9984), rows, 9984, codes, sums, scales)


def _take_pending(layer):
    pending = getattr(layer, "_w4a8_pending", None)
    if pending is not None:
        layer._w4a8_pending = None
    return pending


def post_attn_norm_quant_fused(post_mod, x, hidden, preff_mod, o_proj_layer):
    """Fused TP all-reduce + post-attn norm/residual + pre-ff norm/quantize."""
    pending = _take_pending(o_proj_layer)
    if pending is None:
        return None
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or hidden.shape != x.shape
        or hidden.device != x.device
        or hidden.dtype != x.dtype
        or not hidden.is_contiguous()
        or post_mod.weight.shape != (6656,)
        or preff_mod.weight.shape != (6656,)
        or post_mod.weight.dtype != x.dtype
        or preff_mod.weight.dtype != x.dtype
    ):
        raise RuntimeError("fused post-attention norm layout mismatch")
    from . import w4a8

    rows = int(x.shape[0])
    if rows == 0:
        return None
    stream = torch.cuda.current_stream(x.device).cuda_stream
    codes, sums, scales = w4a8.get_workspace(
        x, rows, 6656, stream=stream
    )
    residual = torch.empty_like(x)
    w4a8.fused_post_attn_norm_quant(
        x,
        pending["peer_recv"],
        hidden,
        post_mod.weight,
        preff_mod.weight,
        pending["flag_ptr"],
        pending["base_seq"],
        pending["chunk_rows"],
        residual,
        codes,
        sums,
        scales,
        rows,
        float(post_mod.variance_epsilon),
        float(preff_mod.variance_epsilon),
        stream,
    )
    return residual, (tuple(x.shape), rows, 6656, codes, sums, scales)


def norm_residual_fused(mod, x, residual, down_proj_layer):
    """Fused TP all-reduce + post-feedforward norm and residual add."""
    pending = _take_pending(down_proj_layer)
    if pending is None:
        return None
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or residual.shape != x.shape
        or residual.device != x.device
        or residual.dtype != x.dtype
        or not residual.is_contiguous()
        or mod.weight.shape != (6656,)
        or mod.weight.dtype != x.dtype
    ):
        raise RuntimeError("fused post-feedforward norm layout mismatch")
    from . import w4a8

    rows = int(x.shape[0])
    if rows == 0:
        return None
    y = torch.empty_like(x)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    w4a8.fused_norm_residual(
        x,
        pending["peer_recv"],
        residual,
        mod.weight,
        pending["flag_ptr"],
        pending["base_seq"],
        pending["chunk_rows"],
        y,
        rows,
        float(mod.variance_epsilon),
        stream,
    )
    return y

def _fused_decoder_mlp_chunked(
    post_mod,
    preff_mod,
    postff_mod,
    mlp,
    x,
    hidden,
    o_proj_layer,
    chunk_rows=256,
):
    """Token-chunked post-attention norm + MLP + post-ff norm pipeline.

    Each token chunk waits only for its own peer-copy flags, so later chunks'
    gate_up GEMMs overlap the copy stream tail of earlier chunks.  Returns
    None when the layout or quantized path does not allow chunking, leaving
    the pending o_proj reduction untouched for the caller's full-row path.
    """
    pending = getattr(o_proj_layer, "_w4a8_pending", None)
    if pending is None:
        return None
    if (
        x.ndim != 2
        or x.shape[1] != 6656
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or hidden.shape != x.shape
        or hidden.device != x.device
        or hidden.dtype != x.dtype
        or not hidden.is_contiguous()
        or post_mod.weight.shape != (6656,)
        or preff_mod.weight.shape != (6656,)
        or postff_mod.weight.shape != (6656,)
        or post_mod.weight.dtype != x.dtype
        or preff_mod.weight.dtype != x.dtype
        or postff_mod.weight.dtype != x.dtype
    ):
        return None
    rows = int(x.shape[0])
    if rows < 2 * chunk_rows or rows > 2048 or rows % chunk_rows != 0:
        return None
    gate_up_layer = getattr(mlp, "gate_up_proj", None)
    down_layer = getattr(mlp, "down_proj", None)
    if gate_up_layer is None or down_layer is None:
        return None
    gq = getattr(gate_up_layer, "quant_method", None)
    dq = getattr(down_layer, "quant_method", None)
    if not getattr(gq, "uses_custom_w4a8", False) or not getattr(
        dq, "uses_custom_w4a8", False
    ):
        return None
    if not getattr(down_layer, "_muse_fuse_reduce", False):
        return None
    flag_rows = int(pending.get("chunk_rows", 0))
    if flag_rows <= 0 or chunk_rows % flag_rows != 0:
        return None
    base_seq = int(pending["base_seq"])
    flag_ptr = pending["flag_ptr"]
    o_recv = pending["peer_recv"]
    o_proj_layer._w4a8_pending = None
    from . import w4a8

    stream = torch.cuda.current_stream(x.device).cuda_stream
    residual = torch.empty_like(x)
    y = torch.empty_like(x)
    nchunks = rows // chunk_rows
    flags_per_chunk = chunk_rows // flag_rows
    eps_post = float(post_mod.variance_epsilon)
    eps_preff = float(preff_mod.variance_epsilon)
    eps_postff = float(postff_mod.variance_epsilon)
    downs = []
    for c in range(nchunks):
        start = c * chunk_rows
        end = start + chunk_rows
        xc = x[start:end]
        hidden_c = hidden[start:end]
        residual_c = residual[start:end]
        codes, sums, scales = w4a8.get_workspace(
            xc, chunk_rows, 6656, stream=stream
        )
        w4a8.fused_post_attn_norm_quant(
            xc,
            o_recv + start * 6656 * 2,
            hidden_c,
            post_mod.weight,
            preff_mod.weight,
            flag_ptr,
            base_seq + c * flags_per_chunk,
            flag_rows,
            residual_c,
            codes,
            sums,
            scales,
            chunk_rows,
            eps_post,
            eps_preff,
            stream,
        )
        prequant = ((chunk_rows, 6656), chunk_rows, 6656, codes, sums, scales)
        gate_up = gq.apply_prequant(gate_up_layer, prequant)
        sq = silu_quant(gate_up)
        if sq is None:
            raise RuntimeError("chunked MLP silu_quant layout mismatch")
        down_out = dq.apply_prequant(down_layer, sq)
        down_pending = getattr(down_layer, "_w4a8_pending", None)
        if down_pending is None:
            raise RuntimeError("chunked MLP down projection did not use peer pipeline")
        down_layer._w4a8_pending = None
        downs.append((down_out, down_pending, residual_c, end))
    for down_out, down_pending, residual_c, end in downs:
        start = end - chunk_rows
        w4a8.fused_norm_residual(
            down_out,
            down_pending["peer_recv"],
            residual_c,
            postff_mod.weight,
            down_pending["flag_ptr"],
            down_pending["base_seq"],
            down_pending["chunk_rows"],
            y[start:end],
            chunk_rows,
            eps_postff,
            stream,
        )
    return y, residual
