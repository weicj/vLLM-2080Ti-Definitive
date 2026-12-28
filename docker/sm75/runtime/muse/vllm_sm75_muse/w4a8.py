# SPDX-License-Identifier: Apache-2.0
"""ctypes bridge to the self-developed SM75 W4A8 CUDA kernel."""

from __future__ import annotations

import ctypes as ct
import operator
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


def silu_quantize(
    gate_up: torch.Tensor,
    codes: torch.Tensor,
    sums: torch.Tensor,
    scales: torch.Tensor,
    m: int,
    stream: int,
) -> None:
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


_WORKSPACES: dict[tuple[torch.device, int], _Workspace] = {}
_DEFAULT_WORKSPACE_ROWS = 2048


def get_workspace(x: torch.Tensor, rows: int, k: int):
    """Return reusable scratch tensors.

    A shared workspace avoids per-call allocation in decode and keeps CUDA
    graph replay stable.  If a non-captured call needs more rows than the
    cached capacity we grow it; during graph capture we fall back to private
    allocations so a captured pointer is never retired.
    """
    key = (x.device, int(k))
    ws = _WORKSPACES.get(key)
    if ws is None or ws.cap < rows:
        if ws is not None and torch.cuda.is_current_stream_capturing():
            mpad = (rows + 63) // 64 * 64
            codes = torch.empty(
                mpad * k, dtype=torch.uint8, device=x.device
            )
            groups = k // 256
            sums = torch.empty(
                groups * ((rows + 7) // 8 * 8),
                dtype=torch.int32,
                device=x.device,
            )
            scales = torch.empty(rows, dtype=torch.float32, device=x.device)
            return codes, sums, scales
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
    return codes, sums, scales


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
    local_dev: int, device: int | None = None, tp_group=None
) -> int:
    """Exchange local CUDA device ordinals within the TP2 subgroup.

    The peer rank comes from ``rank_in_group`` and the peer device ordinal is
    the one reported by that rank. This works for DP>1 where global ranks are
    not 0/1 and supports arbitrary TP-to-GPU mappings.
    """
    group = _require_tp2_group(tp_group)
    local_error = None
    local_ord = None
    device_ord = None
    try:
        local_ord = _validate_device_ordinal(local_dev, "local device")
        device_ord = (
            local_ord
            if device is None
            else _validate_device_ordinal(device, "device")
        )
    except Exception as exc:
        local_error = exc
    # Encode local validation failure as a sentinel so the peer still enters
    # the same collective and also fails locally instead of hanging.
    payload_ord = (
        local_ord
        if local_error is None and local_ord is not None
        else -1
    )
    gathered = _all_gather_meta(
        struct.pack("<q", payload_ord),
        device_ord if device_ord is not None else 0,
        group,
    )
    peer_payload = gathered[_tp_peer_rank(group)]
    peer_error = None
    peer_dev = None
    if len(peer_payload) != 8:
        peer_error = RuntimeError(
            f"peer device payload must be 8 bytes, got {len(peer_payload)}"
        )
    else:
        try:
            peer_dev = _validate_device_ordinal(
                struct.unpack("<q", peer_payload)[0], "peer device"
            )
        except Exception as exc:
            peer_error = exc
    if local_error is not None:
        raise local_error
    if peer_error is not None:
        raise peer_error
    return int(peer_dev)


def _exchange_peer_info(
    handle: bytes,
    device: torch.device | int,
    *,
    local_dev: int | None = None,
    tp_group=None,
) -> tuple[bytes, int]:
    group = _require_tp2_group(tp_group)
    device_ord = _validate_device_ordinal(device, "device")
    local_ord = (
        int(torch.cuda.current_device())
        if local_dev is None
        else _validate_device_ordinal(local_dev, "local device")
    )
    local_ord = _validate_device_ordinal(local_ord, "local device")
    payload = _encode_peer_meta(handle, local_ord)
    gathered = _all_gather_meta(payload, device_ord, group)
    peer_handle, peer_dev = _decode_peer_meta(gathered[_tp_peer_rank(group)])
    if peer_dev == local_ord:
        raise RuntimeError(
            f"peer rank reported the same CUDA device ordinal {peer_dev}"
        )
    return peer_handle, peer_dev


def _exchange_handles(
    handle: bytes,
    device: torch.device | int,
    *,
    local_dev: int | None = None,
    tp_group=None,
    expected_peer_dev: int | None = None,
) -> bytes:
    peer_handle, peer_dev = _exchange_peer_info(
        handle,
        device,
        local_dev=local_dev,
        tp_group=tp_group,
    )
    if expected_peer_dev is not None:
        expected = _validate_device_ordinal(expected_peer_dev, "peer device")
        if peer_dev != expected:
            raise RuntimeError(
                f"peer CUDA device mismatch: expected {expected}, "
                f"got {peer_dev}"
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


class _PeerInitError(RuntimeError):
    pass


def _coordinated_init_check(
    local_error: BaseException | None, tp_group, phase: str
) -> None:
    """Agree on init success/failure over the TP CPU subgroup.

    Every rank in the pair must call this after each local init phase.  If
    either side failed, both raise before entering the next collective (or the
    final barrier), so neither rank can remain blocked in a one-sided
    collective while the other falls back locally.
    """
    import torch.distributed as dist

    group = _require_tp2_coord_group(tp_group)
    local_failed = 1 if local_error is not None else 0
    t = torch.tensor([local_failed], dtype=torch.uint8)
    gathered = [torch.empty_like(t) for _ in range(2)]
    dist.all_gather(gathered, t, group=group.cpu_group)
    peer_failed = int(gathered[_tp_peer_rank(group)].item())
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

    def __init__(
        self,
        device: int,
        local_dev: int,
        peer_dev: int,
        max_rows: int = 2048,
        max_cols: int = 8192,
        chunk_rows: int = 128,
        tp_group=None,
    ) -> None:
        self.tp_group = _require_tp2_coord_group(tp_group)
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

    def _cleanup_peer_state(self) -> None:
        """Best-effort cleanup of buffers/handles from a failed init."""
        peer_base = int(getattr(self, "peer_base", 0) or 0)
        local_base = int(getattr(self, "local_base", 0) or 0)
        peer_opened = bool(getattr(self, "_peer_opened", False))
        local_allocated = bool(getattr(self, "_local_allocated", False))
        self.peer_base = 0
        self.local_base = 0
        self._peer_opened = False
        self._local_allocated = False
        self.copy_stream = None
        if not peer_opened and not local_allocated:
            return
        try:
            with torch.cuda.device(self.device):
                if peer_opened and peer_base:
                    close_fn = getattr(
                        _lib, "muse_w4a8_close_exchange", None
                    )
                    if close_fn is not None:
                        try:
                            close_fn(ct.c_void_p(peer_base))
                        except Exception:
                            pass
                if local_allocated and local_base:
                    free_fn = getattr(
                        _lib, "muse_w4a8_free_exchange", None
                    )
                    if free_fn is not None:
                        try:
                            free_fn(ct.c_void_p(local_base))
                        except Exception:
                            pass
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
        chunk_rows = self.chunk_rows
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
    try:
        key = _peer_cache_key(device, local_dev, peer_dev, group)
    except (TypeError, ValueError) as exc:
        key = ("invalid", repr(device), repr(local_dev), repr(peer_dev))
        _PEER_DISABLED[key] = repr(exc)
        return None
    if key in _PEER_COMMS:
        return _PEER_COMMS[key]
    if key in _PEER_DISABLED:
        return None

    # A TP2 group with a CPU process group is required for coordinated init.
    # Reject group/config problems before entering any collective; non-TP2 and
    # missing-cpu_group are symmetric across the ranks of the failing group.
    coord_group = None
    group_error = None
    try:
        coord_group = _require_tp2_coord_group(group)
    except Exception as exc:
        group_error = exc
    if coord_group is None:
        _PEER_DISABLED[key] = repr(group_error)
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
        )
    except Exception as exc:  # keep NCCL fallback for non-TP2 or init failure
        _PEER_DISABLED[key] = repr(exc)
        return None
    _PEER_COMMS[key] = comm
    return comm


def peer_comm_disabled() -> bool:
    return bool(_PEER_DISABLED)
