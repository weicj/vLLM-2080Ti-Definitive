# SPDX-License-Identifier: Apache-2.0
"""ctypes bridge to the self-developed SM75 W4A8 CUDA kernel."""

from __future__ import annotations

import ctypes as ct
import operator
import os
import struct
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name("libw4a8.so")))

_lib.muse_w4a8_padded_n.argtypes = [ct.c_int]
_lib.muse_w4a8_padded_n.restype = ct.c_int

_lib.muse_w4a8_repack.argtypes = [ct.c_void_p] * 5 + [
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_void_p,
]
_lib.muse_w4a8_repack.restype = ct.c_int

_lib.muse_w4a8_quantize.argtypes = [ct.c_void_p] * 4 + [
    ct.c_int,
    ct.c_int,
    ct.c_void_p,
]
_lib.muse_w4a8_quantize.restype = ct.c_int

_lib.muse_w4a8_norm_quantize.argtypes = [ct.c_void_p] * 5 + [
    ct.c_int,
    ct.c_float,
    ct.c_void_p,
]
_lib.muse_w4a8_norm_quantize.restype = ct.c_int

_lib.muse_w4a8_silu_quantize.argtypes = [ct.c_void_p] * 4 + [
    ct.c_int,
    ct.c_void_p,
]
_lib.muse_w4a8_silu_quantize.restype = ct.c_int

_lib.muse_w4a8_gemm.argtypes = [ct.c_void_p] * 6 + [
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_void_p,
]
_lib.muse_w4a8_gemm.restype = ct.c_int

_lib.muse_w4a8_gemm_pipeline.argtypes = [ct.c_void_p] * 6 + [
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_int,
] + [ct.c_void_p] * 4 + [ct.c_int] * 5 + [ct.c_void_p] * 2
_lib.muse_w4a8_gemm_pipeline.restype = ct.c_int

_lib.muse_w4a8_gemm_pipeline_copy.argtypes = list(
    _lib.muse_w4a8_gemm_pipeline.argtypes
)
_lib.muse_w4a8_gemm_pipeline_copy.restype = ct.c_int

_lib.muse_w4a8_fused_post_attn_norm_quant.argtypes = (
    [ct.c_void_p] * 5
    + [ct.c_void_p, ct.c_int, ct.c_int]
    + [ct.c_void_p] * 4
    + [ct.c_int, ct.c_float, ct.c_float, ct.c_void_p]
)
_lib.muse_w4a8_fused_post_attn_norm_quant.restype = ct.c_int

_lib.muse_w4a8_fused_norm_residual.argtypes = (
    [ct.c_void_p] * 4
    + [ct.c_void_p, ct.c_int, ct.c_int]
    + [ct.c_void_p, ct.c_int, ct.c_float, ct.c_void_p]
)
_lib.muse_w4a8_fused_norm_residual.restype = ct.c_int

_lib.muse_w4a8_alloc_exchange.argtypes = [
    ct.c_size_t,
    ct.POINTER(ct.c_void_p),
    ct.c_void_p,
]
_lib.muse_w4a8_alloc_exchange.restype = ct.c_int

_lib.muse_w4a8_open_exchange.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
_lib.muse_w4a8_open_exchange.restype = ct.c_int

_lib.muse_w4a8_enable_peer.argtypes = [ct.c_int]
_lib.muse_w4a8_enable_peer.restype = ct.c_int

_lib.muse_w4a8_zero.argtypes = [ct.c_void_p, ct.c_size_t]
_lib.muse_w4a8_zero.restype = ct.c_int

try:
    _lib.muse_w4a8_free_exchange.argtypes = [ct.c_void_p]
    _lib.muse_w4a8_free_exchange.restype = ct.c_int
except AttributeError:
    pass

try:
    _lib.muse_w4a8_close_exchange.argtypes = [ct.c_void_p]
    _lib.muse_w4a8_close_exchange.restype = ct.c_int
except AttributeError:
    pass


def padded_n(n: int) -> int:
    return int(_lib.muse_w4a8_padded_n(int(n)))


def repack_weights(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    out_codes: torch.Tensor,
    out_params: torch.Tensor,
    n: int,
    npad: int,
    k: int,
    stream: int,
) -> None:
    rc = _lib.muse_w4a8_repack(
        weight_packed.data_ptr(),
        weight_scale.data_ptr(),
        weight_offset.data_ptr(),
        out_codes.data_ptr(),
        out_params.data_ptr(),
        n,
        npad,
        k,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_repack failed: CUDA error {rc}")


def quantize_activations(
    x: torch.Tensor,
    codes: torch.Tensor,
    sums: torch.Tensor,
    scales: torch.Tensor,
    m: int,
    k: int,
    stream: int,
) -> None:
    global _WORKSPACE_WRITE_GEN
    rc = _lib.muse_w4a8_quantize(
        x.data_ptr(),
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
        m,
        k,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_quantize failed: CUDA error {rc}")
    _WORKSPACE_WRITE_GEN += 1


def norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    codes: torch.Tensor,
    sums: torch.Tensor,
    scales: torch.Tensor,
    m: int,
    eps: float,
    stream: int,
) -> None:
    global _WORKSPACE_WRITE_GEN
    rc = _lib.muse_w4a8_norm_quantize(
        x.data_ptr(),
        weight.data_ptr(),
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
        m,
        eps,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_norm_quantize failed: CUDA error {rc}")
    _WORKSPACE_WRITE_GEN += 1


def silu_quantize(
    gate_up: torch.Tensor,
    codes: torch.Tensor,
    sums: torch.Tensor,
    scales: torch.Tensor,
    m: int,
    stream: int,
) -> None:
    global _WORKSPACE_WRITE_GEN
    rc = _lib.muse_w4a8_silu_quantize(
        gate_up.data_ptr(),
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
        m,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_silu_quantize failed: CUDA error {rc}")
    _WORKSPACE_WRITE_GEN += 1


def fused_post_attn_norm_quant(
    x_local: torch.Tensor,
    x_peer_ptr: int,
    hidden: torch.Tensor,
    w_post: torch.Tensor,
    w_preff: torch.Tensor,
    flag_ptr: int,
    base_seq: int,
    chunk_rows: int,
    residual_out: torch.Tensor,
    codes: torch.Tensor,
    sums: torch.Tensor,
    scales: torch.Tensor,
    m: int,
    eps_post: float,
    eps_preff: float,
    stream: int,
) -> None:
    global _WORKSPACE_WRITE_GEN
    rc = _lib.muse_w4a8_fused_post_attn_norm_quant(
        x_local.data_ptr(),
        x_peer_ptr,
        hidden.data_ptr(),
        w_post.data_ptr(),
        w_preff.data_ptr(),
        flag_ptr,
        base_seq,
        chunk_rows,
        residual_out.data_ptr(),
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
        m,
        eps_post,
        eps_preff,
        stream,
    )
    if rc:
        raise RuntimeError(
            f"muse_w4a8_fused_post_attn_norm_quant failed: CUDA error {rc}"
        )
    _WORKSPACE_WRITE_GEN += 1


def fused_norm_residual(
    x_local: torch.Tensor,
    x_peer_ptr: int,
    residual: torch.Tensor,
    w: torch.Tensor,
    flag_ptr: int,
    base_seq: int,
    chunk_rows: int,
    y: torch.Tensor,
    m: int,
    eps: float,
    stream: int,
) -> None:
    rc = _lib.muse_w4a8_fused_norm_residual(
        x_local.data_ptr(),
        x_peer_ptr,
        residual.data_ptr(),
        w.data_ptr(),
        flag_ptr,
        base_seq,
        chunk_rows,
        y.data_ptr(),
        m,
        eps,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_fused_norm_residual failed: CUDA error {rc}")


def gemm(
    weight_codes: torch.Tensor,
    params: torch.Tensor,
    act_codes: torch.Tensor,
    group_sums: torch.Tensor,
    token_scales: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    npad: int,
    stream: int,
) -> None:
    rc = _lib.muse_w4a8_gemm(
        weight_codes.data_ptr(),
        params.data_ptr(),
        act_codes.data_ptr(),
        group_sums.data_ptr(),
        token_scales.data_ptr(),
        out.data_ptr(),
        m,
        n,
        k,
        npad,
        stream,
    )
    if rc:
        raise RuntimeError(f"muse_w4a8_gemm failed: CUDA error {rc}")


class _Workspace:
    __slots__ = ("cap", "codes", "sums", "scales")

    def __init__(self, cap: int, k: int, device: torch.device):
        self.cap = cap
        mpad = (cap + 63) // 64 * 64
        self.codes = torch.empty(mpad * k, dtype=torch.uint8, device=device)
        groups = k // 256
        sum_stride = (cap + 7) // 8 * 8
        self.sums = torch.empty(
            groups * sum_stride, dtype=torch.int32, device=device
        )
        self.scales = torch.empty(cap, dtype=torch.float32, device=device)


# Scratch tensors are reused only on the CUDA stream that allocated them: a
# quantization on stream A must never write into scratch another stream is
# still reading for its GEMM.  Keys include the device index and current
# stream.  Non-captured calls may grow a stream's workspace; graph capture
# always gets private allocations so a captured pointer is never retired.
_WORKSPACES: dict[tuple[int, int, int], _Workspace] = {}
_WORKSPACE_WRITE_GEN = 0
_DEFAULT_WORKSPACE_ROWS = 2048


def _check_scratch_input(
    x: torch.Tensor, rows: int, k: int, *, input_width: int | None = None
) -> None:
    """Validate a quantized-activation scratch request before allocation.

    ``k`` is the width of the *quantized output* / scratch.  Ordinary
    quantizers consume a tensor of the same width, but the fused SwiGLU path
    (``muse_fast.silu_quant``) consumes a ``[rows, 2 * k]`` gate/up stack and
    writes the post-SwiGLU activations into a half-width ``[rows, k]``
    scratch.  Callers that pre-transform the activation pass the consumed
    input width explicitly via ``input_width``; everything else keeps the
    strict ``x.shape == (rows, k)`` check.
    """
    if input_width is None:
        input_width = k
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
        raise ValueError(f"rows must be a non-negative int, got {rows!r}")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0 or k % 256 != 0:
        raise ValueError(
            f"width must be a positive multiple of 256, got {k!r}"
        )
    if (
        not isinstance(input_width, int)
        or isinstance(input_width, bool)
        or input_width < k
        or input_width % k != 0
    ):
        raise ValueError(
            f"input_width must be a positive multiple of k, got {input_width!r}"
        )
    if x.dtype != torch.float16:
        raise ValueError(
            f"Muse W4A8 requires FP16 scratch input, got {x.dtype}"
        )
    if x.ndim != 2 or tuple(x.shape) != (rows, input_width):
        raise ValueError(
            f"scratch input shape {tuple(x.shape)} != ({rows}, {input_width})"
        )
    if not x.is_contiguous():
        raise ValueError("scratch input must be contiguous")


def _current_stream_id(device: torch.device) -> int:
    stream = torch.cuda.current_stream(device)
    return int(stream.cuda_stream)


def _workspace_device_index(x: torch.Tensor) -> int:
    device = x.device
    if getattr(device, "type", None) != "cuda":
        raise ValueError(f"scratch input must be a CUDA tensor, got {device}")
    if device.index is None:
        raise ValueError(
            f"scratch input must have an explicit CUDA ordinal, got {device}"
        )
    return int(device.index)


def workspace_key(x: torch.Tensor, k: int) -> tuple[int, int, int]:
    """Return the (device index, current stream, width) scratch key."""
    device_index = _workspace_device_index(x)
    return (device_index, _current_stream_id(x.device), int(k))


def _private_workspace(x: torch.Tensor, rows: int, k: int):
    mpad = (rows + 63) // 64 * 64
    codes = torch.empty(mpad * k, dtype=torch.uint8, device=x.device)
    groups = k // 256
    sums = torch.empty(
        groups * ((rows + 7) // 8 * 8),
        dtype=torch.int32,
        device=x.device,
    )
    scales = torch.empty(rows, dtype=torch.float32, device=x.device)
    return codes, sums, scales


def clear_workspaces() -> None:
    """Drop cached activation workspaces (useful in tests)."""
    global _WORKSPACE_WRITE_GEN
    _WORKSPACES.clear()
    _WORKSPACE_WRITE_GEN += 1


def workspace_generation() -> int:
    """Return a counter bumped whenever shared scratch contents are written."""
    return _WORKSPACE_WRITE_GEN


def get_workspace(
    x: torch.Tensor,
    rows: int,
    k: int,
    *,
    input_width: int | None = None,
    return_stream: bool = False,
):
    """Return reusable scratch tensors.

    A shared workspace avoids per-call allocation in decode and keeps CUDA
    graph replay stable.  The cache is isolated per CUDA device and current
    stream, so a quantization on one stream can never overwrite scratch a
    GEMM on another stream is still reading.  If a non-captured call needs
    more rows than the stream's cached capacity we grow it; during graph
    capture we always fall back to private allocations so a captured pointer
    is never retired by a later eager growth.

    ``k`` is always the quantized output (scratch) width; fused inputs that
    feed a wider tensor (e.g. ``silu_quant`` reading a ``2 * k`` gate/up
    stack) pass ``input_width``.  Callers that also launch on the current
    stream can pass ``return_stream=True`` to get ``(codes, sums, scales,
    stream_id)`` from a single ``current_stream`` query instead of passing an
    arbitrary stream id.
    """
    _check_scratch_input(x, rows, k, input_width=input_width)
    device_index = _workspace_device_index(x)
    stream_id = _current_stream_id(x.device)
    capturing = bool(torch.cuda.is_current_stream_capturing())
    if rows == 0 or capturing:
        private = _private_workspace(x, rows, k)
        return (*private, stream_id) if return_stream else private
    key = (device_index, stream_id, int(k))
    ws = _WORKSPACES.get(key)
    if ws is None or ws.cap < rows:
        cap = max(rows, _DEFAULT_WORKSPACE_ROWS)
        cap = (cap + 63) // 64 * 64
        ws = _Workspace(cap, k, x.device)
        _WORKSPACES[key] = ws
    mpad = (rows + 63) // 64 * 64
    groups = k // 256
    sum_stride = (rows + 7) // 8 * 8
    codes = ws.codes[: mpad * k]
    sums = ws.sums[: groups * sum_stride]
    scales = ws.scales[:rows]
    result = (codes, sums, scales)
    return (*result, stream_id) if return_stream else result


# ---------------------------------------------------------------------------
# TP2 peer all-reduce pipeline: split the row-parallel GEMM across row chunks
# and overlap each chunk's peer copy (copy engine) with the remaining GEMM
# chunks.  Flags use release/acquire system-scope memory ordering because the
# two T10 GPUs exchange data through mapped peer memory.
# ---------------------------------------------------------------------------

_FLAG_REGION_BYTES = 4096
_PEER_SLOTS = 8
_HANDLE_BYTES = 64
_PEER_META_BYTES = _HANDLE_BYTES + 8
_PEER_COMMS: dict[tuple, "PeerAllReduce"] = {}
_PEER_DISABLED: dict[tuple, str] = {}
_PEER_TRUST_ENV = "VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED"


def _peer_pipeline_allowed() -> bool:
    """Conservative entry gate for the private CUDA-IPC peer pipeline.

    Launcher-side P2P / custom-all-reduce disable switches make the private
    peer path unsafe: the exchange buffer is allocated with raw ``cudaMalloc``
    and never counted in the KV budget.  When such switches are present the
    caller falls back to NCCL.  ``VLLM_MUSE_W4A8_PEER=0`` is an unconditional
    opt-out.
    """
    for name in (
        "VLLM_DISABLE_CUSTOM_ALL_REDUCE",
        "VLLM_DISABLE_P2P",
        "NCCL_P2P_DISABLE",
    ):
        if os.getenv(name, "").strip().lower() in {"1", "true", "yes"}:
            return False
    peer_env = os.getenv("VLLM_MUSE_W4A8_PEER")
    if peer_env is not None:
        return peer_env.strip() not in {"0", "false", "False", "off", "OFF"}
    return True


def _fused_peer_reduce_trusted() -> bool:
    """Fused peer reduce is opt-in until the flag watchdog is GPU-validated."""
    return os.getenv(_PEER_TRUST_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _get_tp_group(tp_group=None):
    """Return the active TP GroupCoordinator, or None when unavailable."""
    if tp_group is not None:
        return tp_group
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group()
    except Exception:
        return None


def _require_tp2_group(tp_group=None):
    group = _get_tp_group(tp_group)
    if group is None:
        raise RuntimeError("peer all-reduce requires an initialized TP2 group")
    world_size = int(getattr(group, "world_size", 0))
    if world_size != 2:
        raise RuntimeError(
            f"peer all-reduce requires a TP2 group, got TP{world_size}"
        )
    rank_in_group = getattr(group, "rank_in_group", None)
    if rank_in_group not in (0, 1):
        raise RuntimeError(
            "peer all-reduce requires TP rank_in_group 0 or 1, "
            f"got {rank_in_group!r}"
        )
    return group


def _require_tp2_coord_group(tp_group=None):
    group = _require_tp2_group(tp_group)
    if getattr(group, "cpu_group", None) is None:
        raise RuntimeError(
            "peer all-reduce requires a TP cpu_group for coordinated init"
        )
    return group


def _tp_peer_rank(tp_group) -> int:
    return 1 - int(tp_group.rank_in_group)


def _validate_device_ordinal(dev, label: str = "device") -> int:
    if isinstance(dev, torch.device):
        if dev.type != "cuda":
            raise ValueError(f"{label} must be a CUDA device, got {dev}")
        if dev.index is None:
            raise ValueError(
                f"{label} must have an explicit CUDA ordinal, got {dev}"
            )
        dev = dev.index
    if isinstance(dev, bool):
        raise ValueError(f"{label} ordinal must be an integer, got {dev!r}")
    try:
        ordinal = operator.index(dev)
    except TypeError as exc:
        raise ValueError(
            f"{label} ordinal must be an integer, got {dev!r}"
        ) from exc
    if ordinal < 0:
        raise ValueError(f"{label} ordinal must be non-negative, got {ordinal}")
    count = int(torch.cuda.device_count())
    if count > 0 and ordinal >= count:
        raise ValueError(
            f"{label} ordinal {ordinal} is outside the {count} visible "
            "CUDA devices"
        )
    return ordinal


def _tp_comm_group(tp_group):
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is not None:
        return cpu_group, False
    device_group = getattr(tp_group, "device_group", None)
    if device_group is not None:
        return device_group, True
    raise RuntimeError("TP group has no process group for peer metadata")


def _all_gather_meta(payload: bytes, device: int, tp_group) -> list[bytes]:
    import torch.distributed as dist

    group, use_device = _tp_comm_group(tp_group)
    if use_device:
        t = torch.tensor(list(payload), dtype=torch.uint8, device=device)
        gathered = [torch.empty_like(t) for _ in range(2)]
        with torch.cuda.device(device):
            dist.all_gather(gathered, t, group=group)
    else:
        t = torch.tensor(list(payload), dtype=torch.uint8)
        gathered = [torch.empty_like(t) for _ in range(2)]
        dist.all_gather(gathered, t, group=group)
    return [bytes(item.cpu().tolist()) for item in gathered]


def _encode_peer_meta(handle: bytes, local_dev: int) -> bytes:
    if len(handle) != _HANDLE_BYTES:
        raise ValueError(
            f"peer handle must be {_HANDLE_BYTES} bytes, got {len(handle)}"
        )
    return bytes(handle) + struct.pack("<q", int(local_dev))


def _decode_peer_meta(payload: bytes) -> tuple[bytes, int]:
    if len(payload) != _PEER_META_BYTES:
        raise RuntimeError(
            f"peer metadata must be {_PEER_META_BYTES} bytes, "
            f"got {len(payload)}"
        )
    peer_handle = bytes(payload[:_HANDLE_BYTES])
    peer_dev = _validate_device_ordinal(
        struct.unpack("<q", payload[_HANDLE_BYTES:])[0], "peer device"
    )
    return peer_handle, peer_dev


def exchange_tp_peer_device(
    local_dev: int,
    device: int | None = None,
    tp_group=None,
    *,
    local_error: BaseException | None = None,
) -> int:
    """Exchange local CUDA device ordinals within the TP2 subgroup.

    The peer rank comes from ``rank_in_group`` and the peer device ordinal is
    the one reported by that rank. This works for DP>1 where global ranks are
    not 0/1 and supports arbitrary TP-to-GPU mappings.

    Eligibility and post-exchange validation are agreed over the TP CPU
    subgroup before either rank advances or falls back, so asymmetric CUDA
    visibility cannot leave one rank blocked in a one-sided collective.
    """
    group = _require_tp2_coord_group(tp_group)
    prep_error = local_error
    local_ord = None
    device_ord = None
    if prep_error is None:
        try:
            if int(torch.cuda.device_count()) < 2:
                raise RuntimeError("fewer than two visible CUDA devices")
            local_ord = _validate_device_ordinal(local_dev, "local device")
            device_ord = (
                local_ord
                if device is None
                else _validate_device_ordinal(device, "device")
            )
        except Exception as exc:
            prep_error = exc

    # Always pair the eligibility decision over the TP CPU subgroup first.
    # Either side seeing <2 devices, an invalid local/current device, or a
    # local preparation error makes both ranks fall back without entering the
    # device exchange collective.
    _coordinated_init_check(prep_error, group, "device_eligibility")

    gathered = _all_gather_meta(
        struct.pack("<q", int(local_ord)),
        int(device_ord),
        group,
    )
    peer_payload = gathered[_tp_peer_rank(group)]
    post_error = None
    peer_dev = None
    try:
        if len(peer_payload) != 8:
            raise RuntimeError(
                f"peer device payload must be 8 bytes, got {len(peer_payload)}"
            )
        local_ord = _validate_device_ordinal(local_ord, "local device")
        peer_dev = _validate_device_ordinal(
            struct.unpack("<q", peer_payload)[0], "peer device"
        )
        if peer_dev == local_ord:
            raise ValueError(
                "peer device ordinal must differ from local device "
                f"{local_ord}"
            )
    except Exception as exc:
        post_error = exc
    # Each rank validates the received ordinal against its own visible device
    # set, then both ranks agree before returning or raising.  Thus an
    # asymmetric visibility rejection fails both sides together.
    _coordinated_init_check(post_error, group, "device_validation")
    return int(peer_dev)


def _exchange_peer_info(
    handle: bytes,
    device: torch.device | int,
    *,
    local_dev: int | None = None,
    tp_group=None,
    expected_peer_dev: int | None = None,
) -> tuple[bytes, int]:
    group = _require_tp2_coord_group(tp_group)
    local_error = None
    device_ord = None
    local_ord = None
    expected = None
    payload = b""
    try:
        if int(torch.cuda.device_count()) < 2:
            raise RuntimeError("fewer than two visible CUDA devices")
        device_ord = _validate_device_ordinal(device, "device")
        local_ord = (
            int(torch.cuda.current_device())
            if local_dev is None
            else _validate_device_ordinal(local_dev, "local device")
        )
        local_ord = _validate_device_ordinal(local_ord, "local device")
        if expected_peer_dev is not None:
            expected = _validate_device_ordinal(
                expected_peer_dev, "peer device"
            )
        payload = _encode_peer_meta(handle, local_ord)
    except Exception as exc:
        local_error = exc
    # Agree on local readiness before entering the handle exchange collective.
    _coordinated_init_check(local_error, group, "handle_exchange_ready")

    gathered = _all_gather_meta(payload, int(device_ord), group)
    post_error = None
    peer_handle = None
    peer_dev = None
    try:
        local_ord = _validate_device_ordinal(local_ord, "local device")
        _validate_device_ordinal(device_ord, "device")
        peer_handle, peer_dev = _decode_peer_meta(
            gathered[_tp_peer_rank(group)]
        )
        if peer_dev == local_ord:
            raise RuntimeError(
                f"peer rank reported the same CUDA device ordinal {peer_dev}"
            )
        if expected is not None and peer_dev != expected:
            raise RuntimeError(
                f"peer CUDA device mismatch: expected {expected}, "
                f"got {peer_dev}"
            )
    except Exception as exc:
        post_error = exc
    # Post-gather validation is also paired so a one-rank mismatch cannot let
    # the partner proceed to peer open/zero/barrier alone.
    _coordinated_init_check(post_error, group, "handle_exchange_validation")
    return peer_handle, peer_dev


def _exchange_handles(
    handle: bytes,
    device: torch.device | int,
    *,
    local_dev: int | None = None,
    tp_group=None,
    expected_peer_dev: int | None = None,
) -> bytes:
    peer_handle, _peer_dev = _exchange_peer_info(
        handle,
        device,
        local_dev=local_dev,
        tp_group=tp_group,
        expected_peer_dev=expected_peer_dev,
    )
    return peer_handle


def _tp_barrier(tp_group) -> None:
    import torch.distributed as dist

    group = _require_tp2_group(tp_group)
    cpu_group = getattr(group, "cpu_group", None)
    process_group = (
        cpu_group
        if cpu_group is not None
        else getattr(group, "device_group", None)
    )
    if process_group is None:
        raise RuntimeError("TP group has no process group for barrier")
    dist.barrier(group=process_group)


class _PeerInitError(RuntimeError, ValueError):
    pass


def _exchange_tp_status(code: int, tp_group, phase: str) -> int:
    """Exchange one status byte with the TP peer over the CPU subgroup."""
    import torch.distributed as dist

    group = _require_tp2_coord_group(tp_group)
    t = torch.tensor([int(code) & 0xFF], dtype=torch.uint8)
    gathered = [torch.empty_like(t) for _ in range(2)]
    try:
        dist.all_gather(gathered, t, group=group.cpu_group)
    except Exception as exc:
        raise RuntimeError(
            f"TP2 peer {phase} status exchange failed: {exc}"
        ) from exc
    return int(gathered[_tp_peer_rank(group)].item())


def _coordinated_init_check(
    local_error: BaseException | None, tp_group, phase: str
) -> None:
    """Agree on init success/failure over the TP CPU subgroup.

    Every rank in the pair must call this after each local init phase.  If
    either side failed, both raise before entering the next collective (or the
    final barrier), so neither rank can remain blocked in a one-sided
    collective while the other falls back locally.
    """
    local_failed = 1 if local_error is not None else 0
    peer_failed = _exchange_tp_status(local_failed, tp_group, phase)
    if local_failed or peer_failed:
        details = []
        if local_error is not None:
            details.append(f"local={local_error!r}")
        if peer_failed:
            details.append("peer=initialization failed")
        raise _PeerInitError(
            f"TP2 peer {phase} failed; coordinated fallback: "
            + ", ".join(details)
        )


def _peer_cache_key(device, local_dev, peer_dev, tp_group) -> tuple:
    try:
        ranks = tuple(int(r) for r in getattr(tp_group, "ranks", ()))
    except Exception:
        ranks = ()
    try:
        rank_in_group = int(getattr(tp_group, "rank_in_group", -1))
    except Exception:
        rank_in_group = -1
    return (
        int(device),
        int(local_dev),
        int(peer_dev),
        ranks,
        rank_in_group,
        getattr(tp_group, "unique_name", None),
    )


class PeerAllReduce:
    """Two-rank peer exchange buffer and pipelined GEMM/all-reduce entry."""

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        # ``__new__`` bypasses ``__init__``; default the fused guard closed so
        # a partially built instance never silently enables fused reduce.
        obj.fused_supported = False
        return obj

    def __init__(
        self,
        device: int,
        local_dev: int,
        peer_dev: int,
        max_rows: int = 2048,
        max_cols: int = 8192,
        chunk_rows: int = 128,
        tp_group=None,
        *,
        _validated: bool = False,
    ) -> None:
        self.tp_group = _require_tp2_coord_group(tp_group)
        if _validated:
            # get_peer_comm already validated and coordinated visibility for
            # all three ordinals; avoid a redundant uncoordinated recheck.
            self.device = int(device)
            self.local_dev = int(local_dev)
            self.peer_dev = int(peer_dev)
        else:
            self.device = _validate_device_ordinal(device, "device")
            self.local_dev = _validate_device_ordinal(local_dev, "local device")
            self.peer_dev = _validate_device_ordinal(peer_dev, "peer device")
        if self.peer_dev == self.local_dev:
            raise ValueError(
                "peer device ordinal must differ from local device "
                f"{self.local_dev}"
            )
        self.max_rows = int(max_rows)
        self.max_cols = int(max_cols)
        self.chunk_rows = int(chunk_rows)
        self.slot_bytes = self.max_rows * self.max_cols * 2
        self.flags_off = _PEER_SLOTS * self.slot_bytes
        self.local_base = 0
        self.peer_base = 0
        self.copy_stream = None
        self._local_allocated = False
        self._peer_opened = False

        # Phase 1: allocate the local exchange buffer.  A local failure is
        # recorded and shared with the TP peer before any handle exchange.
        handle_bytes = None
        local_error = None
        try:
            with torch.cuda.device(self.device):
                local = ct.c_void_p()
                handle = (ct.c_ubyte * 64)()
                rc = _lib.muse_w4a8_alloc_exchange(
                    self.flags_off + _FLAG_REGION_BYTES,
                    ct.byref(local),
                    handle,
                )
                if rc:
                    raise RuntimeError(
                        f"alloc_exchange failed: CUDA error {rc}"
                    )
                self.local_base = int(local.value)
                self._local_allocated = True
                handle_bytes = bytes(handle)
        except Exception as exc:
            local_error = exc
        try:
            _coordinated_init_check(
                local_error, self.tp_group, "allocation"
            )
        except Exception:
            self._cleanup_peer_state()
            raise

        # Phase 2: both ranks allocated successfully; exchange handles.  Any
        # post-gather validation failure is also agreed before proceeding.
        peer_bytes = None
        exchange_error = None
        try:
            peer_bytes = _exchange_handles(
                handle_bytes,
                self.device,
                local_dev=self.local_dev,
                tp_group=self.tp_group,
                expected_peer_dev=self.peer_dev,
            )
        except Exception as exc:
            exchange_error = exc
        try:
            _coordinated_init_check(
                exchange_error, self.tp_group, "handle_exchange"
            )
        except Exception:
            self._cleanup_peer_state()
            raise

        # Phase 3: enable/open/zero are local operations that can fail
        # independently on either GPU.  Capture the first failure and agree on
        # it over the TP CPU group before entering the final barrier.
        prep_error = None
        try:
            with torch.cuda.device(self.device):
                rc = _lib.muse_w4a8_enable_peer(self.peer_dev)
                if rc:
                    raise RuntimeError(
                        f"enable_peer failed: CUDA error {rc}"
                    )
                peer = ct.c_void_p()
                peer_handle = (ct.c_ubyte * 64).from_buffer_copy(peer_bytes)
                rc = _lib.muse_w4a8_open_exchange(
                    peer_handle, ct.byref(peer)
                )
                if rc:
                    raise RuntimeError(
                        f"open_exchange failed: CUDA error {rc}"
                    )
                self.peer_base = int(peer.value)
                self._peer_opened = True
                rc = _lib.muse_w4a8_zero(
                    self.local_base + self.flags_off, _FLAG_REGION_BYTES
                )
                if rc:
                    raise RuntimeError(f"zero flags failed: CUDA error {rc}")
                torch.cuda.synchronize(self.device)
                self.copy_stream = torch.cuda.Stream(device=self.device)
        except Exception as exc:
            prep_error = exc
        try:
            _coordinated_init_check(
                prep_error, self.tp_group, "peer_prepare"
            )
        except Exception:
            self._cleanup_peer_state()
            raise

        # Both ranks must finish zeroing their own flag slots before either
        # rank can signal the other; otherwise a late memset can erase a signal
        # written during the first pipeline call and deadlock the pair.
        # Both ranks only reach this barrier after the peer_prepare agreement;
        # barrier/sync failures are coordinated again before committing.
        barrier_error = None
        try:
            _tp_barrier(self.tp_group)
            torch.cuda.synchronize(self.device)
        except Exception as exc:
            barrier_error = exc
        try:
            _coordinated_init_check(
                barrier_error, self.tp_group, "peer_barrier"
            )
        except Exception:
            self._cleanup_peer_state()
            raise

        self.local_flags = self.local_base + self.flags_off
        self.remote_flags = self.peer_base + self.flags_off
        self.seq = 1
        self.bslot = 0
        # `fused_supported` defaults to False in __new__; it stays closed
        # unless the runtime is explicitly trusted to use the peer flag
        # watchdog (not yet GPU-validated).
        self.fused_supported = _fused_peer_reduce_trusted()

    def _cleanup_peer_state(self) -> None:
        """Close imported mappings, agree closure, then free exports.

        CUDA IPC requires every imported mapping to be closed before the
        exporting rank frees the allocation.  Both ranks always enter the
        closure agreement collective (even if this rank opened nothing), then
        free their local export only when both ranks confirm closure.  If a
        close symbol is missing or fails, closure is not established and the
        export is intentionally leaked instead of risking a dangling peer
        mapping.
        """
        peer_base = int(getattr(self, "peer_base", 0) or 0)
        local_base = int(getattr(self, "local_base", 0) or 0)
        peer_opened = bool(getattr(self, "_peer_opened", False))
        local_allocated = bool(getattr(self, "_local_allocated", False))
        self.peer_base = 0
        self.local_base = 0
        self._peer_opened = False
        self._local_allocated = False
        self.copy_stream = None

        close_ok = True
        if peer_opened:
            close_ok = False
            try:
                close_fn = getattr(_lib, "muse_w4a8_close_exchange", None)
                if close_fn is not None:
                    with torch.cuda.device(self.device):
                        rc = close_fn(ct.c_void_p(peer_base))
                    close_ok = rc in (0, None)
            except Exception:
                close_ok = False

        # Closure completion is always a two-rank agreement.  A status
        # exchange failure is treated as unconfirmed closure (no free).
        try:
            peer_close_ok = _exchange_tp_status(
                1 if close_ok else 0,
                self.tp_group,
                "cleanup_close",
            )
        except Exception:
            return

        if (
            local_allocated
            and local_base
            and close_ok
            and peer_close_ok == 1
        ):
            try:
                free_fn = getattr(_lib, "muse_w4a8_free_exchange", None)
                if free_fn is not None:
                    with torch.cuda.device(self.device):
                        free_fn(ct.c_void_p(local_base))
            except Exception:
                pass

    def fits(self, rows: int, n: int) -> bool:
        return rows <= self.max_rows and n <= self.max_cols

    def run(
        self,
        layer: torch.nn.Module,
        codes: torch.Tensor,
        sums: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        rows: int,
        n: int,
        k: int,
        npad: int,
        compute_stream: int,
    ) -> None:
        chunk_rows = self.chunk_rows
        if rows <= 0 or n <= 0 or not self.fits(rows, n):
            raise RuntimeError(
                f"peer pipeline shape {rows}x{n} is outside the "
                f"allocated {self.max_rows}x{self.max_cols} exchange buffer"
            )
        if chunk_rows <= 0:
            raise RuntimeError(f"invalid peer pipeline chunk_rows {chunk_rows}")
        nchunks = (rows + chunk_rows - 1) // chunk_rows
        if nchunks > 16:
            raise RuntimeError(f"peer pipeline chunk count {nchunks} > 16")
        recv = self.local_base + self.bslot * self.slot_bytes
        dst = self.peer_base + self.bslot * self.slot_bytes
        rc = _lib.muse_w4a8_gemm_pipeline(
            layer._w4a8_codes.data_ptr(),
            layer._w4a8_params.data_ptr(),
            codes.data_ptr(),
            sums.data_ptr(),
            scales.data_ptr(),
            out.data_ptr(),
            rows,
            n,
            k,
            npad,
            recv,
            dst,
            self.local_flags,
            self.remote_flags,
            self.seq,
            chunk_rows,
            0,
            self.local_dev,
            self.peer_dev,
            compute_stream,
            self.copy_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"muse_w4a8_gemm_pipeline failed: CUDA error {rc}")
        self.seq += nchunks
        self.bslot = (self.bslot + 1) % _PEER_SLOTS

    def run_fused(
        self,
        layer: torch.nn.Module,
        codes: torch.Tensor,
        sums: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        rows: int,
        n: int,
        k: int,
        npad: int,
        compute_stream: int,
    ) -> dict:
        if not self.fused_supported:
            raise RuntimeError(
                "fused peer reduce disabled until the peer flag watchdog is "
                "GPU-validated"
            )
        chunk_rows = self.chunk_rows
        if rows <= 0 or n <= 0 or not self.fits(rows, n):
            raise RuntimeError(
                f"peer pipeline shape {rows}x{n} is outside the "
                f"allocated {self.max_rows}x{self.max_cols} exchange buffer"
            )
        if chunk_rows <= 0:
            raise RuntimeError(f"invalid peer pipeline chunk_rows {chunk_rows}")
        nchunks = (rows + chunk_rows - 1) // chunk_rows
        if nchunks > 16:
            raise RuntimeError(f"peer pipeline chunk count {nchunks} > 16")
        recv = self.local_base + self.bslot * self.slot_bytes
        dst = self.peer_base + self.bslot * self.slot_bytes
        seq_last = self.seq + nchunks - 1
        rc = _lib.muse_w4a8_gemm_pipeline_copy(
            layer._w4a8_codes.data_ptr(),
            layer._w4a8_params.data_ptr(),
            codes.data_ptr(),
            sums.data_ptr(),
            scales.data_ptr(),
            out.data_ptr(),
            rows,
            n,
            k,
            npad,
            recv,
            dst,
            self.local_flags,
            self.remote_flags,
            self.seq,
            chunk_rows,
            0,
            self.local_dev,
            self.peer_dev,
            compute_stream,
            self.copy_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(
                f"muse_w4a8_gemm_pipeline_copy failed: CUDA error {rc}"
            )
        pending = {
            "peer_recv": recv,
            "flag_ptr": self.local_flags,
            "base_seq": self.seq,
            "chunk_rows": chunk_rows,
        }
        self.seq += nchunks
        self.bslot = (self.bslot + 1) % _PEER_SLOTS
        return pending


def get_peer_comm(
    device: int,
    local_dev: int,
    peer_dev: int,
    max_rows: int = 2048,
    max_cols: int = 8192,
    chunk_rows: int = 128,
    tp_group=None,
) -> PeerAllReduce | None:
    group = _get_tp_group(tp_group)
    # A TP2 group with a CPU process group is required to coordinate entry
    # cache state, validation, and initialization.  Structural group errors
    # (non-TP2, uninitialized, no CPU group) are rejected locally without any
    # collective and are symmetric across a valid TP2 pair.
    try:
        coord_group = _require_tp2_coord_group(group)
    except Exception as exc:
        try:
            key = _peer_cache_key(device, local_dev, peer_dev, group)
        except Exception:
            key = ("invalid", repr(device), repr(local_dev), repr(peer_dev))
        _PEER_DISABLED[key] = repr(exc)
        return None

    key = None
    key_error = None
    try:
        key = _peer_cache_key(device, local_dev, peer_dev, coord_group)
    except Exception as exc:
        key_error = exc

    pipeline_allowed = _peer_pipeline_allowed()
    cached = None
    if key_error is not None:
        entry_state = 3  # local key/argument error
    elif not pipeline_allowed:
        entry_state = 2  # locally gated off by launcher/env switches
    elif key in _PEER_COMMS:
        entry_state = 1  # cache hit
        cached = _PEER_COMMS[key]
    elif key in _PEER_DISABLED:
        entry_state = 2  # previously disabled
    else:
        entry_state = 0  # fresh init

    # Never return from local cache/disabled state without agreeing with the
    # TP peer; otherwise one rank could return while its partner enters the
    # validation or initialization collectives.
    try:
        peer_state = _exchange_tp_status(
            entry_state, coord_group, "entry_state"
        )
    except Exception as exc:
        if key is not None:
            _PEER_DISABLED[key] = repr(exc)
        return None

    if entry_state == 1 and peer_state == 1 and cached is not None:
        return cached
    if entry_state != 0 or peer_state != 0:
        if not pipeline_allowed:
            reason = (
                "peer pipeline disabled by launcher P2P/custom-AR switches "
                "or VLLM_MUSE_W4A8_PEER"
            )
        else:
            reason = (
                "TP2 peer cache/disabled state mismatch "
                f"(local={entry_state}, peer={peer_state})"
            )
        if key is not None:
            _PEER_DISABLED[key] = reason
            if entry_state == 1:
                _PEER_COMMS.pop(key, None)
        else:
            _PEER_DISABLED[
                ("invalid", repr(device), repr(local_dev), repr(peer_dev))
            ] = repr(key_error)
        return None

    device_ord = None
    local_ord = None
    peer_ord = None
    local_error = None
    try:
        device_ord = _validate_device_ordinal(device, "device")
        local_ord = _validate_device_ordinal(local_dev, "local device")
        peer_ord = _validate_device_ordinal(peer_dev, "peer device")
        if peer_ord == local_ord:
            raise ValueError(
                "peer device ordinal must differ from local device "
                f"{local_ord}"
            )
        if torch.cuda.device_count() < 2:
            raise RuntimeError("peer device not visible")
    except Exception as exc:
        local_error = exc
    try:
        _coordinated_init_check(local_error, coord_group, "validation")
    except Exception as exc:
        _PEER_DISABLED[key] = repr(exc)
        return None

    try:
        comm = PeerAllReduce(
            device_ord,
            local_ord,
            peer_ord,
            max_rows=max_rows,
            max_cols=max_cols,
            chunk_rows=chunk_rows,
            tp_group=coord_group,
            _validated=True,
        )
    except Exception as exc:  # keep NCCL fallback for non-TP2 or init failure
        _PEER_DISABLED[key] = repr(exc)
        return None
    _PEER_COMMS[key] = comm
    return comm


def peer_comm_disabled() -> bool:
    return bool(_PEER_DISABLED)
