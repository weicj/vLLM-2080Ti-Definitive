# SPDX-License-Identifier: Apache-2.0
"""ctypes bridge to the self-developed SM75 W4A8 CUDA kernel."""

from __future__ import annotations

import ctypes as ct
import os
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


# Scratch tensors are reused only on the CUDA stream that allocated them: a
# quantization on stream A must never write into scratch another stream is
# still reading for its GEMM.  Keys include the device index and current
# stream.  Non-captured calls may grow a stream's workspace; graph capture
# always gets private allocations so a captured pointer is never retired.
_WORKSPACES: dict[tuple[int, int, int], _Workspace] = {}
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


def workspace_key(x: torch.Tensor, k: int) -> tuple[int, int, int]:
    """Return the (device index, current stream, width) scratch key."""
    device = x.device
    if getattr(device, "type", None) != "cuda":
        raise ValueError(f"scratch input must be a CUDA tensor, got {device}")
    if device.index is None:
        raise ValueError(
            f"scratch input must have an explicit CUDA ordinal, got {device}"
        )
    return (int(device.index), _current_stream_id(device), int(k))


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
    _WORKSPACES.clear()


def get_workspace(
    x: torch.Tensor, rows: int, k: int, *, input_width: int | None = None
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
    stack) pass ``input_width``.
    """
    _check_scratch_input(x, rows, k, input_width=input_width)
    key = workspace_key(x, k)
    capturing = bool(torch.cuda.is_current_stream_capturing())
    if rows == 0 or capturing:
        return _private_workspace(x, rows, k)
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
    return codes, sums, scales


# ---------------------------------------------------------------------------
# TP2 peer all-reduce pipeline: split the row-parallel GEMM across row chunks
# and overlap each chunk's peer copy (copy engine) with the remaining GEMM
# chunks.  Flags use release/acquire system-scope memory ordering because the
# two T10 GPUs exchange data through mapped peer memory.
# ---------------------------------------------------------------------------

_FLAG_REGION_BYTES = 4096
_PEER_SLOTS = 8
_PEER_COMMS: dict[tuple[int, int], "PeerAllReduce"] = {}
_PEER_DISABLED: dict[tuple[int, int], str] = {}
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


def _exchange_handles(handle: bytes, device: torch.device | int) -> bytes:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise RuntimeError("peer all-reduce requires an initialized TP2 group")
    backend = str(dist.get_backend()).lower()
    if "nccl" in backend:
        t = torch.tensor(list(handle), dtype=torch.uint8, device=device)
        gathered = [torch.empty_like(t) for _ in range(2)]
        with torch.cuda.device(device):
            dist.all_gather(gathered, t)
        return bytes(gathered[1 - dist.get_rank()].cpu().tolist())
    t = torch.tensor(list(handle), dtype=torch.uint8)
    gathered = [torch.empty_like(t) for _ in range(2)]
    dist.all_gather(gathered, t)
    return bytes(gathered[1 - dist.get_rank()].tolist())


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
    ) -> None:
        self.device = int(device)
        self.local_dev = int(local_dev)
        self.peer_dev = int(peer_dev)
        self.max_rows = int(max_rows)
        self.max_cols = int(max_cols)
        self.chunk_rows = int(chunk_rows)
        self.slot_bytes = self.max_rows * self.max_cols * 2
        self.flags_off = _PEER_SLOTS * self.slot_bytes
        with torch.cuda.device(self.device):
            local = ct.c_void_p()
            handle = (ct.c_ubyte * 64)()
            rc = _lib.muse_w4a8_alloc_exchange(
                self.flags_off + _FLAG_REGION_BYTES, ct.byref(local), handle
            )
            if rc:
                raise RuntimeError(f"alloc_exchange failed: CUDA error {rc}")
            self.local_base = int(local.value)
            handle_bytes = bytes(handle)
            peer_bytes = _exchange_handles(handle_bytes, device)
            rc = _lib.muse_w4a8_enable_peer(self.peer_dev)
            if rc:
                raise RuntimeError(f"enable_peer failed: CUDA error {rc}")
            peer = ct.c_void_p()
            peer_handle = (ct.c_ubyte * 64).from_buffer_copy(peer_bytes)
            rc = _lib.muse_w4a8_open_exchange(peer_handle, ct.byref(peer))
            if rc:
                raise RuntimeError(f"open_exchange failed: CUDA error {rc}")
            self.peer_base = int(peer.value)
            rc = _lib.muse_w4a8_zero(
                self.local_base + self.flags_off, _FLAG_REGION_BYTES
            )
            if rc:
                raise RuntimeError(f"zero flags failed: CUDA error {rc}")
            torch.cuda.synchronize(self.device)
            self.copy_stream = torch.cuda.Stream(device=self.device)
        # Both ranks must finish zeroing their own flag slots before either
        # rank can signal the other; otherwise a late memset can erase a signal
        # written during the first pipeline call and deadlock the pair.
        import torch.distributed as dist

        if dist.is_initialized():
            dist.barrier()
            torch.cuda.synchronize(self.device)
        self.local_flags = self.local_base + self.flags_off
        self.remote_flags = self.peer_base + self.flags_off
        self.seq = 1
        self.bslot = 0
        # `fused_supported` defaults to False in __new__; it stays closed
        # unless the runtime is explicitly trusted to use the peer flag
        # watchdog (not yet GPU-validated).
        self.fused_supported = _fused_peer_reduce_trusted()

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
        if not self.fused_supported:
            raise RuntimeError(
                "fused peer reduce disabled until the peer flag watchdog is "
                "GPU-validated"
            )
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
) -> PeerAllReduce | None:
    if not _peer_pipeline_allowed():
        return None
    key = (int(device), int(local_dev))
    if key in _PEER_COMMS:
        return _PEER_COMMS[key]
    if key in _PEER_DISABLED:
        return None
    try:
        import torch.distributed as dist

        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise RuntimeError("distributed TP2 not initialized")
        if torch.cuda.device_count() < 2:
            raise RuntimeError("peer device not visible")
        comm = PeerAllReduce(
            device,
            local_dev,
            peer_dev,
            max_rows=max_rows,
            max_cols=max_cols,
            chunk_rows=chunk_rows,
        )
    except Exception as exc:  # keep NCCL fallback for non-TP2 or init failure
        _PEER_DISABLED[key] = repr(exc)
        return None
    _PEER_COMMS[key] = comm
    return comm


def peer_comm_disabled() -> bool:
    return bool(_PEER_DISABLED)
