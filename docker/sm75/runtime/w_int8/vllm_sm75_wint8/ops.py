# SPDX-License-Identifier: Apache-2.0
"""Generic SM75 W4/W8 weight x INT8 activation GEMM operator bridge.

The CUDA operator computes::

    dequant_weight[n, k] = (code[n, k] + offset[n, group]) * scale[n, group]
    out[m, n] = token_scale[m] * sum_g scale[n, g] *
                (dot(act_codes[m, g], code[n, g]) +
                 offset[n, g] * sum(act_codes[m, g])) + bias[n]

Supported inputs:

* W4: row-major nibble-packed unsigned codes (low nibble = even K, high
  nibble = odd K), affine scale/offset per output channel or per K group.
* W8: row-major signed INT8 codes, affine scale/offset per output channel or
  per K group.
* Activations: FP16 input, dynamic symmetric per-token INT8 quantization.
  The default FP32 token scale uses Humming's reciprocal-multiply recipe;
  ``round_scale_fp16=True`` rounds the token scale to FP16 and divides,
  matching Muse's W4A8 recipe.
* Group sizes: 0 (per-channel), 32, 64, 128, 256 (and other multiples of 32
  with the same block boundary logic).
* Bias: optional FP16 vector, arbitrary M/N/K with padded tails.
* Output: FP16.

The operator is intentionally independent of Muse shapes; the Muse
fractional-Q4 fast path and fused norm/quant kernels remain separate.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

_LIB = ct.CDLL(str(Path(__file__).with_name("libsm75_wint8.so")))

_LIB.sm75_wint8_padded_k.argtypes = [ct.c_int]
_LIB.sm75_wint8_padded_k.restype = ct.c_int
_LIB.sm75_wint8_padded_n.argtypes = [ct.c_int]
_LIB.sm75_wint8_padded_n.restype = ct.c_int

_LIB.sm75_wint8_repack_w4.argtypes = (
    [ct.c_void_p] * 5 + [ct.c_int] * 6 + [ct.c_void_p]
)
_LIB.sm75_wint8_repack_w4.restype = ct.c_int
_LIB.sm75_wint8_repack_w8.argtypes = list(_LIB.sm75_wint8_repack_w4.argtypes)
_LIB.sm75_wint8_repack_w8.restype = ct.c_int

_LIB.sm75_wint8_quantize.argtypes = (
    [ct.c_void_p] * 4 + [ct.c_int] * 6 + [ct.c_void_p]
)
_LIB.sm75_wint8_quantize.restype = ct.c_int

_LIB.sm75_wint8_gemm.argtypes = (
    [ct.c_void_p] * 7 + [ct.c_int] * 7 + [ct.c_void_p]
)
_LIB.sm75_wint8_gemm.restype = ct.c_int


def padded_k(k: int) -> int:
    return int(_LIB.sm75_wint8_padded_k(int(k)))


def padded_n(n: int) -> int:
    return int(_LIB.sm75_wint8_padded_n(int(n)))


def group_count(k: int, group_size: int) -> int:
    if group_size == 0:
        return 1
    return (int(k) + int(group_size) - 1) // int(group_size)


@dataclass(frozen=True)
class PackedWeight:
    """Packed weights consumed by :func:`gemm`."""

    codes: torch.Tensor
    params: torch.Tensor
    n: int
    npad: int
    k: int
    kpad: int
    groups: int
    group_size: int
    is_w8: bool


@dataclass(frozen=True)
class ActQuant:
    """Quantized dynamic-INT8 activations consumed by :func:`gemm`."""

    codes: torch.Tensor
    sums: torch.Tensor
    scales: torch.Tensor
    rows: int
    k: int
    kpad: int
    groups: int
    group_size: int
    _workspace: object | None = field(default=None, repr=False, compare=False)


def _check_cuda(t: torch.Tensor, name: str) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")


def _check_scratch_buffer(t: torch.Tensor, device: torch.device, name: str) -> None:
    """Validate a caller-provided scratch buffer before a raw-pointer kernel.

    The native GEMM/quantize kernels dereference ``data_ptr()`` directly, so
    non-contiguous views, expanded (stride-0) tensors and buffers on another
    GPU would silently read or write the wrong memory.
    """
    _check_cuda(t, name)
    if t.device != device:
        raise ValueError(
            f"{name} must be on {device}, got {t.device}"
        )
    if not t.is_contiguous():
        raise ValueError(
            f"{name} must be contiguous (got shape {tuple(t.shape)}, "
            f"stride {t.stride()})"
        )


def _param_matrix(
    t: Optional[torch.Tensor],
    n: int,
    groups: int,
    *,
    name: str,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None")
    x = t.to(device=device, dtype=torch.float32)
    if x.ndim == 0:
        x = x.reshape(1, 1).expand(n, groups)
    elif x.ndim == 1:
        if x.numel() == n:
            x = x.reshape(n, 1)
        elif x.numel() == 1:
            x = x.reshape(1, 1)
        else:
            raise ValueError(f"{name} shape {tuple(t.shape)} cannot serve ({n}, {groups})")
    elif x.ndim == 2:
        pass
    else:
        raise ValueError(f"{name} must be scalar, 1D or 2D, got {tuple(t.shape)}")
    if x.shape == (1, 1):
        x = x.expand(n, groups)
    elif x.shape == (n, 1) and groups > 1:
        x = x.expand(n, groups)
    elif x.shape == (1, groups):
        x = x.expand(n, groups)
    elif x.shape != (n, groups):
        raise ValueError(
            f"{name} shape {tuple(t.shape)} incompatible with ({n}, {groups})"
        )
    return x.contiguous()


def _validate_group_size(group_size: int) -> int:
    gs = int(group_size)
    if gs != 0 and (gs < 32 or gs % 32 != 0):
        raise ValueError(
            f"group_size must be 0 (per-channel) or a positive multiple of 32, got {gs}"
        )
    return gs


def _stream(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def _repack(
    is_w8: bool,
    weight: torch.Tensor,
    scales: torch.Tensor,
    offsets: Optional[torch.Tensor],
    *,
    n: int,
    k: int,
    group_size: int,
    npad: Optional[int] = None,
) -> PackedWeight:
    _check_cuda(weight, "weight")
    if scales is None:
        raise ValueError("weight scales are required")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    gs = _validate_group_size(group_size)
    groups = group_count(k, gs)
    np = padded_n(n) if npad is None else int(npad)
    if np != padded_n(n):
        raise ValueError(f"npad must be {padded_n(n)}, got {np}")
    kp = padded_k(k)
    device = weight.device
    w = weight.contiguous()
    scales_f = _param_matrix(scales, n, groups, name="scales", device=device)
    offsets_f = _param_matrix(
        offsets, n, groups, name="offsets", device=device
    )
    if is_w8:
        if w.dtype != torch.int8:
            raise ValueError(f"W8 weights must be torch.int8, got {w.dtype}")
        if w.numel() != n * k:
            raise ValueError(
                f"W8 weight has {w.numel()} elements, expected {n * k}"
            )
        chunks = kp // 64
        row_tiles = np // 16
        codes = torch.empty(
            chunks * row_tiles * 1024, dtype=torch.uint8, device=device
        )
    else:
        packed_bytes = (k + 1) // 2
        if w.dtype != torch.uint8:
            # Accept Muse/Humming's int32 view of the same packed byte stream.
            if w.element_size() != 1:
                if w.numel() * w.element_size() != n * packed_bytes:
                    raise ValueError(
                        f"W4 packed weight has {w.numel() * w.element_size()} "
                        f"bytes, expected {n * packed_bytes}"
                    )
            else:
                raise ValueError(f"W4 weights must be uint8, got {w.dtype}")
        if w.numel() * w.element_size() != n * packed_bytes:
            raise ValueError(
                f"W4 packed weight has {w.numel() * w.element_size()} bytes, "
                f"expected {n * packed_bytes}"
            )
        chunks = kp // 64
        row_tiles = np // 16
        codes = torch.empty(
            chunks * row_tiles * 512, dtype=torch.uint8, device=device
        )
    params = torch.empty((groups, np, 2), dtype=torch.float32, device=device)
    stream = _stream(device)
    fn = _LIB.sm75_wint8_repack_w8 if is_w8 else _LIB.sm75_wint8_repack_w4
    rc = fn(
        w.data_ptr(),
        scales_f.data_ptr(),
        offsets_f.data_ptr() if offsets_f is not None else None,
        codes.data_ptr(),
        params.data_ptr(),
        n,
        np,
        k,
        kp,
        groups,
        gs,
        stream,
    )
    if rc:
        raise RuntimeError(f"sm75_wint8 repack failed: CUDA error {rc}")
    return PackedWeight(
        codes=codes,
        params=params,
        n=n,
        npad=np,
        k=k,
        kpad=kp,
        groups=groups,
        group_size=gs,
        is_w8=is_w8,
    )


def pack_w4_weights(
    weight_packed: torch.Tensor,
    scales: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    *,
    n: Optional[int] = None,
    k: Optional[int] = None,
    group_size: int = 0,
) -> PackedWeight:
    """Repack nibble-packed W4 weights for the SM75 INT8 operator.

    ``weight_packed`` holds low-nibble-even nibbles: byte ``b`` of a row stores
    the code for K=2b in bits 0..3 and K=2b+1 in bits 4..7.  ``scales`` and
    ``offsets`` broadcast to ``(n, groups)`` in float32; dequantization is
    ``(code + offset) * scale``.  ``offsets=None`` means zero offset.
    """
    if n is None or k is None:
        if weight_packed.ndim != 2:
            raise ValueError("pass n and k when weight_packed is not 2D")
        if n is None:
            n = int(weight_packed.shape[0])
        if k is None:
            if weight_packed.dtype == torch.uint8:
                k = int(weight_packed.shape[1]) * 2
            elif weight_packed.element_size() == 1:
                k = int(weight_packed.shape[1]) * 2
            else:
                k = int(weight_packed.shape[1]) * weight_packed.element_size() * 2
    return _repack(
        False, weight_packed, scales, offsets, n=int(n), k=int(k),
        group_size=group_size,
    )


def pack_w8_weights(
    weight_int8: torch.Tensor,
    scales: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
    *,
    n: Optional[int] = None,
    k: Optional[int] = None,
    group_size: int = 0,
) -> PackedWeight:
    """Repack signed INT8 weights for the SM75 INT8 operator.

    Dequantization is ``(code + offset) * scale`` where ``code`` is the signed
    INT8 value ([-128, 127]).  Use :func:`pack_w8_uint8_weights` for unsigned
    offset-binary checkpoints with a zero point.
    """
    if n is None or k is None:
        if weight_int8.ndim != 2:
            raise ValueError("pass n and k when weight_int8 is not 2D")
        if n is None:
            n = int(weight_int8.shape[0])
        if k is None:
            k = int(weight_int8.shape[1])
    return _repack(
        True, weight_int8, scales, offsets, n=int(n), k=int(k),
        group_size=group_size,
    )


def pack_w8_uint8_weights(
    weight_uint8: torch.Tensor,
    scales: torch.Tensor,
    zero_point: Optional[torch.Tensor] = None,
    *,
    n: Optional[int] = None,
    k: Optional[int] = None,
    group_size: int = 0,
) -> PackedWeight:
    """Repack unsigned offset-binary W8 weights ``(code - zp) * scale``."""
    if weight_uint8.dtype != torch.uint8:
        raise ValueError(f"W8 uint8 weights must be torch.uint8, got {weight_uint8.dtype}")
    if n is None or k is None:
        if weight_uint8.ndim != 2:
            raise ValueError("pass n and k when weight_uint8 is not 2D")
        if n is None:
            n = int(weight_uint8.shape[0])
        if k is None:
            k = int(weight_uint8.shape[1])
    n = int(n)
    k = int(k)
    gs = _validate_group_size(group_size)
    groups = group_count(k, gs)
    device = weight_uint8.device
    zp = _param_matrix(
        torch.zeros((), dtype=torch.float32, device=device)
        if zero_point is None
        else zero_point,
        n,
        groups,
        name="zero_point",
        device=device,
    )
    codes = (weight_uint8.to(torch.int16) - 128).to(torch.int8).contiguous()
    offsets = (128.0 - zp).contiguous()
    return pack_w8_weights(
        codes, scales, offsets, n=n, k=k, group_size=gs
    )


def _to_uint8_view(weight: torch.Tensor) -> torch.Tensor:
    w = weight.contiguous()
    if w.dtype == torch.uint8:
        return w
    return w.view(torch.uint8)


def pack_w4_signed_weights(
    weight_int4: torch.Tensor,
    scales: torch.Tensor,
    zero_point: Optional[torch.Tensor] = None,
    *,
    group_size: int = 0,
) -> PackedWeight:
    """Pack unpacked signed INT4 codes ([-8, 7] int8 tensor) as affine W4."""
    if weight_int4.ndim != 2:
        raise ValueError("weight_int4 must be a 2D int8 tensor of signed codes")
    if weight_int4.dtype != torch.int8:
        raise ValueError(f"weight_int4 must be torch.int8, got {weight_int4.dtype}")
    if weight_int4.numel() and (
        int(weight_int4.min()) < -8 or int(weight_int4.max()) > 7
    ):
        raise ValueError("weight_int4 signed codes must be in [-8, 7]")
    n, k = int(weight_int4.shape[0]), int(weight_int4.shape[1])
    gs = _validate_group_size(group_size)
    groups = group_count(k, gs)
    device = weight_int4.device
    zp = _param_matrix(
        torch.zeros((), dtype=torch.float32, device=device)
        if zero_point is None
        else zero_point,
        n,
        groups,
        name="zero_point",
        device=device,
    )
    unsigned = (weight_int4.to(torch.int16) + 8).to(torch.uint8)
    if k % 2:
        pad = torch.zeros((n, 1), dtype=torch.uint8, device=device)
        unsigned = torch.cat((unsigned, pad), dim=1)
    packed = (unsigned[:, ::2] | (unsigned[:, 1::2] << 4)).contiguous()
    offsets = -(8.0 + zp)
    return pack_w4_weights(
        packed, scales, offsets, n=n, k=k, group_size=gs
    )


class _Workspace:
    __slots__ = ("cap", "kpad", "groups", "device", "codes", "sums", "scales", "gen")

    def __init__(self, cap: int, kpad: int, groups: int, device: torch.device):
        self.cap = cap
        self.kpad = int(kpad)
        self.groups = int(groups)
        self.device = device
        mpad = (cap + 63) // 64 * 64
        sum_stride = (cap + 7) // 8 * 8
        self.codes = torch.empty(mpad * kpad, dtype=torch.uint8, device=device)
        self.sums = torch.empty(
            groups * sum_stride, dtype=torch.int32, device=device
        )
        self.scales = torch.empty(cap, dtype=torch.float32, device=device)
        self.gen = 0


_WORKSPACES: dict[tuple[torch.device, int, int], _Workspace] = {}
_WORKSPACE_EPOCH = 0
_DEFAULT_WORKSPACE_ROWS = 256


def _workspace_key_for_stream(
    device: torch.device,
    kpad: int,
    groups: int,
    stream_id: int,
) -> tuple[int, int, int, int]:
    """Return the (device index, stream, kpad, groups) scratch key."""
    if getattr(device, "type", None) != "cuda":
        raise ValueError(f"scratch device must be CUDA, got {device}")
    if device.index is None:
        raise ValueError(
            f"scratch device must have an explicit CUDA ordinal, got {device}"
        )
    return (int(device.index), int(stream_id), int(kpad), int(groups))


def _workspace_key(
    device: torch.device,
    kpad: int,
    groups: int,
) -> tuple[int, int, int, int]:
    """Return the (device index, current stream, kpad, groups) scratch key.

    Scratch tensors are reused only on the CUDA stream that allocated them,
    so a quantization on one stream cannot overwrite scratch another stream
    is still reading in a GEMM.
    """
    if getattr(device, "type", None) != "cuda":
        raise ValueError(f"scratch device must be CUDA, got {device}")
    if device.index is None:
        raise ValueError(
            f"scratch device must have an explicit CUDA ordinal, got {device}"
        )
    return _workspace_key_for_stream(device, kpad, groups, _stream(device))


def _private_workspace(
    device: torch.device, rows: int, kpad: int, groups: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mpad = (rows + 63) // 64 * 64
    sum_stride = (rows + 7) // 8 * 8
    codes = torch.empty(mpad * kpad, dtype=torch.uint8, device=device)
    sums = torch.empty(groups * sum_stride, dtype=torch.int32, device=device)
    scales = torch.empty(rows, dtype=torch.float32, device=device)
    return codes, sums, scales


def _workspace_for(
    device: torch.device,
    rows: int,
    kpad: int,
    groups: int,
    *,
    return_workspace: bool = False,
    return_stream: bool = False,
) -> tuple[torch.Tensor, ...]:
    def result(codes, sums, scales, workspace, stream_id):
        if return_workspace and return_stream:
            return codes, sums, scales, workspace, stream_id
        if return_workspace:
            return codes, sums, scales, workspace
        if return_stream:
            return codes, sums, scales, stream_id
        return codes, sums, scales

    if rows == 0:
        private = _private_workspace(device, rows, kpad, groups)
        return result(*private, None, None)
    stream_id = _stream(device) if return_stream else None
    capturing = bool(torch.cuda.is_current_stream_capturing())
    if capturing:
        private = _private_workspace(device, rows, kpad, groups)
        return result(*private, None, stream_id)
    key = (
        _workspace_key(device, kpad, groups)
        if stream_id is None
        else _workspace_key_for_stream(device, kpad, groups, stream_id)
    )
    ws = _WORKSPACES.get(key)
    if ws is None or ws.cap < rows:
        cap = max(rows, _DEFAULT_WORKSPACE_ROWS)
        cap = (cap + 63) // 64 * 64
        ws = _Workspace(cap, kpad, groups, device)
        _WORKSPACES[key] = ws
    code_mpad = (rows + 63) // 64 * 64
    sum_stride = (rows + 7) // 8 * 8
    codes = ws.codes[: code_mpad * kpad]
    sums = ws.sums[: groups * sum_stride]
    scales = ws.scales[:rows]
    return result(codes, sums, scales, ws, stream_id)


def quantize_activations(
    x: torch.Tensor,
    group_size: int = 0,
    *,
    k: Optional[int] = None,
    round_scale_fp16: bool = False,
    codes: Optional[torch.Tensor] = None,
    sums: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
) -> ActQuant:
    """Quantize FP16 activations ``x[m, k]`` to dynamic per-token INT8.

    With ``round_scale_fp16=False`` (default) the FP32 token scale uses
    ``max(amax / 127, 1e-30)`` and codes are ``round(v * (1 / scale))``,
    matching Humming's dynamic-token recipe.  With ``round_scale_fp16=True``
    the scale is rounded to FP16 (floor ``2^-24``) and codes are
    ``round(v / scale)``, matching Muse's W4A8 recipe.

    If ``codes``/``sums``/``scales`` are omitted a reusable per-device
    workspace is used.  Passing a subset is not supported.
    """
    _check_cuda(x, "x")
    if x.dtype != torch.float16:
        raise ValueError(f"sm75_wint8 requires FP16 activations, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [m, k], got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        x = x.contiguous()
    rows, width = int(x.shape[0]), int(x.shape[1])
    if k is not None and int(k) != width:
        raise ValueError(f"k={k} does not match x.shape[1]={width}")
    if width <= 0:
        raise ValueError(f"k must be positive, got {width}")
    gs = _validate_group_size(group_size)
    groups = group_count(width, gs)
    kp = padded_k(width)
    device = x.device
    workspace = None
    stream = None
    if codes is None and sums is None and scales is None:
        codes, sums, scales, workspace, stream = _workspace_for(
            device,
            rows,
            kp,
            groups,
            return_workspace=True,
            return_stream=True,
        )
    elif codes is None or sums is None or scales is None:
        raise ValueError("pass all of codes/sums/scales or none of them")
    else:
        _check_scratch_buffer(codes, device, "codes")
        _check_scratch_buffer(sums, device, "sums")
        _check_scratch_buffer(scales, device, "scales")
        code_mpad = (rows + 63) // 64 * 64
        sum_stride = (rows + 7) // 8 * 8
        if codes.dtype != torch.uint8 or codes.numel() < code_mpad * kp:
            raise ValueError(
                f"codes needs >= {code_mpad * kp} uint8 elements, "
                f"got {codes.dtype} with {codes.numel()}"
            )
        if sums.dtype != torch.int32 or sums.numel() < groups * sum_stride:
            raise ValueError(
                f"sums needs >= {groups * sum_stride} int32 elements, "
                f"got {sums.dtype} with {sums.numel()}"
            )
        if scales.dtype != torch.float32 or scales.numel() < rows:
            raise ValueError(
                f"scales needs >= {rows} float32 elements, "
                f"got {scales.dtype} with {scales.numel()}"
            )
    if rows == 0:
        return ActQuant(codes, sums, scales, 0, width, kp, groups, gs, workspace)
    if stream is None:
        stream = _stream(device)
    rc = _LIB.sm75_wint8_quantize(
        x.data_ptr(),
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
        rows,
        width,
        kp,
        groups,
        gs,
        1 if round_scale_fp16 else 0,
        stream,
    )
    if rc:
        raise RuntimeError(f"sm75_wint8 quantize failed: CUDA error {rc}")
    if workspace is not None:
        workspace.gen += 1
    return ActQuant(
        codes, sums, scales, rows, width, kp, groups, gs, workspace
    )


def gemm(
    weight: PackedWeight,
    act: ActQuant,
    *,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the SM75 W4/W8 x INT8 GEMM for packed weights and activations."""
    if weight.k != act.k:
        raise ValueError(f"weight k={weight.k} != activation k={act.k}")
    if weight.group_size != act.group_size:
        raise ValueError(
            f"weight group_size={weight.group_size} != activation "
            f"group_size={act.group_size}"
        )
    if weight.groups != act.groups:
        raise ValueError(
            f"weight groups={weight.groups} != activation groups={act.groups}"
        )
    rows, n = act.rows, weight.n
    if rows == 0 or n == 0:
        if out is not None:
            return out
        return torch.empty((rows, n), dtype=torch.float16, device=act.codes.device)
    device = act.codes.device
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor or None")
        b = bias.to(device=device, dtype=torch.float16).contiguous()
        if b.ndim != 1 or b.numel() != n:
            raise ValueError(f"bias shape {tuple(bias.shape)} != ({n},)")
        bias_ptr = b.data_ptr()
    else:
        bias_ptr = None
    if out is None:
        out = torch.empty((rows, n), dtype=torch.float16, device=device)
    else:
        if out.dtype != torch.float16 or out.shape != (rows, n):
            raise ValueError(
                f"out must be float16 ({rows}, {n}), got {out.dtype} {tuple(out.shape)}"
            )
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
    stream = _stream(device)
    rc = _LIB.sm75_wint8_gemm(
        weight.codes.data_ptr(),
        weight.params.data_ptr(),
        act.codes.data_ptr(),
        act.sums.data_ptr(),
        act.scales.data_ptr(),
        bias_ptr,
        out.data_ptr(),
        rows,
        n,
        weight.kpad,
        weight.npad,
        weight.groups,
        weight.group_size,
        1 if weight.is_w8 else 0,
        stream,
    )
    if rc:
        raise RuntimeError(f"sm75_wint8 gemm failed: CUDA error {rc}")
    return out


def linear(
    weight: PackedWeight,
    x: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    round_scale_fp16: bool = False,
    act_buffers: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Convenience wrapper: quantize activations then run the GEMM.

    ``act_buffers`` may pass explicit ``(codes, sums, scales)`` scratch
    tensors; they are validated like the direct ``quantize_activations``
    arguments.  Without it a stream-scoped workspace is used.
    """
    if act_buffers is not None and (
        not isinstance(act_buffers, tuple) or len(act_buffers) != 3
    ):
        raise ValueError("act_buffers must be (codes, sums, scales)")
    x2d = x.reshape(-1, x.size(-1))
    if act_buffers is None:
        act = quantize_activations(
            x2d,
            weight.group_size,
            round_scale_fp16=round_scale_fp16,
        )
    else:
        act = quantize_activations(
            x2d,
            weight.group_size,
            round_scale_fp16=round_scale_fp16,
            codes=act_buffers[0],
            sums=act_buffers[1],
            scales=act_buffers[2],
        )
    out = gemm(weight, act, bias=bias)
    return out.view(*x.shape[:-1], weight.n)


def clear_workspace() -> None:
    """Drop cached activation workspaces (useful in tests)."""
    global _WORKSPACE_EPOCH
    _WORKSPACES.clear()
    _WORKSPACE_EPOCH += 1


def workspace_generation(act: ActQuant) -> int:
    """Return a write-generation token for the shared workspace backing ``act``.

    The generation is tracked per workspace, so quantizing into an unrelated
    workspace, stream, device, or an explicit caller-provided buffer does not
    invalidate this activation.  ``clear_workspace()`` advances the epoch part
    of the token so a recycled key cannot alias an earlier workspace.
    """
    workspace = getattr(act, "_workspace", None)
    if workspace is None:
        return 0
    return (_WORKSPACE_EPOCH << 32) | workspace.gen


__all__ = [
    "PackedWeight",
    "ActQuant",
    "padded_k",
    "padded_n",
    "group_count",
    "pack_w4_weights",
    "pack_w4_signed_weights",
    "pack_w8_weights",
    "pack_w8_uint8_weights",
    "quantize_activations",
    "gemm",
    "linear",
    "clear_workspace",
    "workspace_generation",
]
