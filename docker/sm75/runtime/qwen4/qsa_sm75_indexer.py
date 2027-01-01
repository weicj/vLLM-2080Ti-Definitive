# SPDX-License-Identifier: Apache-2.0
# Ported from cghgoe's SM75 WMMA QSA indexer in PR #292.
"""Dispatch native SM75 WMMA QSA paged indexer decode kernel."""

from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_CARVEOUT_DONE: set[int] = set()
_SM_COUNT_CACHE: dict[int, int] = {}


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from . import qwen4_sm75_qsa_indexer
    except ImportError as exc:
        logger.warning("SM75 QSA indexer WMMA extension unavailable: %s", exc)
        return None
    return qwen4_sm75_qsa_indexer


def _ensure_carveout(extension, device: torch.device) -> None:
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if device_index in _CARVEOUT_DONE:
        return
    with torch.cuda.device(device_index):
        if torch.cuda.is_current_stream_capturing():
            return
        extension.configure_carveout()
    _CARVEOUT_DONE.add(device_index)


def _get_sm_count(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def launch_qsa_indexer_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    decode_query_len: int,
) -> bool:
    if q.dtype != torch.float16 or k_cache.dtype != torch.float16:
        return False
    if q.dim() != 3 or q.shape[1:] != (4, 128):
        return False
    if q.stride(2) != 1 or q.stride(0) % 2 or q.stride(1) % 2 or q.data_ptr() % 4:
        return False
    if k_cache.dim() != 4 or k_cache.shape[2:] != (1, 128) or k_cache.stride(3) != 1:
        return False
    if (
        k_cache.data_ptr() % 16
        or k_cache.stride(0) % 8
        or k_cache.stride(1) % 8
    ):
        return False
    if page_table.dtype != torch.int32 or page_table.stride(1) != 1:
        return False
    if visible_blocks.dtype != torch.int32 or not visible_blocks.is_contiguous():
        return False
    if logits.dtype != torch.float32 or logits.stride(1) != 1:
        return False
    if not (1 <= decode_query_len <= 8):
        return False

    extension = _load_extension()
    if extension is None:
        return False

    _ensure_carveout(extension, q.device)

    num_requests = int(page_table.shape[0])
    columns = int(page_table.shape[1] * k_cache.shape[1])
    if num_requests == 0 or columns == 0:
        return True

    max_tiles = (columns + 31) // 32
    sm_count = _get_sm_count(q.device)
    target_ctas = (sm_count * 4 + num_requests - 1) // num_requests
    grid_y = min(max_tiles, max(1, target_ctas))

    extension.qsa_indexer_wmma_launch(
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        int(decode_query_len),
        int(grid_y),
    )

    if torch.cuda.is_current_stream_capturing():
        logger.info_once(
            "Using SM75 WMMA paged QSA indexer decode "
            "(CUDA graph capture, rows=%d, dql=%d, grid_y=%d)",
            q.shape[0],
            decode_query_len,
            grid_y,
        )
    else:
        logger.info_once(
            "Using SM75 WMMA paged QSA indexer decode "
            "(eager, rows=%d, dql=%d, grid_y=%d)",
            q.shape[0],
            decode_query_len,
            grid_y,
        )
    return True
