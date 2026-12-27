# SPDX-License-Identifier: Apache-2.0
"""Fast SM75 CUDA mma.sync grouped-Q split-KV decode for INT4_GROUP32 KV cache."""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_MMA_Q_LEN = 8
MAX_MMA_Q_PER_KV = 16
MAX_MMA_ROWS = 128

_ext = None
_ext_tried = False


def default_segments(device: torch.device) -> int:
    """One full wave across SMs, capped to keep split-K reduction scratch small."""
    props = torch.cuda.get_device_properties(device)
    return max(16, min(68, int(props.multi_processor_count)))


def get_ext():
    global _ext, _ext_tried
    if _ext_tried:
        return _ext
    _ext_tried = True
    try:
        from vllm.v1.attention.ops import int4_g32_gqa_mma_ext as ext

        _ext = ext
        logger.info_once(
            "Loaded SM75 int4_g32_gqa_mma CUDA extension.",
            scope="global",
        )
    except Exception as exc:
        logger.warning_once(
            "int4_g32_gqa_mma_ext unavailable (%s); falling back to Triton.",
            exc,
            scope="global",
        )
        _ext = None
    return _ext


def alloc_scratch(
    max_tokens: int,
    num_q_heads: int,
    device: torch.device,
    num_segs: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if get_ext() is None or max_tokens <= 0 or num_q_heads <= 0:
        return None
    if num_segs is None:
        num_segs = default_segments(device)
    segm_out = torch.empty(
        (max_tokens, num_q_heads, num_segs, 128),
        dtype=torch.float32,
        device=device,
    )
    segm_max = torch.empty(
        (max_tokens, num_q_heads, num_segs),
        dtype=torch.float32,
        device=device,
    )
    segm_exp = torch.empty(
        (max_tokens, num_q_heads, num_segs),
        dtype=torch.float32,
        device=device,
    )
    return (segm_out, segm_max, segm_exp)


def run_int4_g32_gqa_mma(
    out: torch.Tensor,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_q: torch.Tensor,
    scale: float,
) -> None:
    ext = _ext
    if ext is None:
        raise RuntimeError("int4_g32_gqa_mma_ext is not loaded")
    segm_out, segm_max, segm_exp = scratch
    num_segs = segm_max.shape[2]
    block_size = v.shape[1]
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_q_per_kv = num_q_heads // num_kv_heads
    ext.int4_g32_gqa_mma_fwd(
        out,
        segm_out,
        segm_max,
        segm_exp,
        q,
        k,
        v,
        block_table,
        seq_lens,
        cu_q,
        float(scale),
        int(block_size),
        int(num_q_heads),
        int(num_q_per_kv),
        int(num_kv_heads),
        int(num_segs),
    )
