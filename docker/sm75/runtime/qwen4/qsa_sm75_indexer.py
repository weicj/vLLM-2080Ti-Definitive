# SPDX-License-Identifier: Apache-2.0
# Ported from cghgoe's SM75 WMMA QSA indexer in PR #292.
"""Dispatch native SM75 WMMA QSA paged indexer decode kernel."""

from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_CARVEOUT_DONE: set[int] = set()
_SM_COUNT_CACHE: dict[int, int] = {}
_INT32_MAX = (1 << 31) - 1
_MAX_COLUMNS = _INT32_MAX - 32
_LOGGED_DECODE_CAPTURE = False
_LOGGED_DECODE_EAGER = False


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
    idx = int(device.index) if device.index is not None else int(
        torch.cuda.current_device()
    )
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = int(
            torch.cuda.get_device_properties(idx).multi_processor_count
        )
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def prepare_qsa_indexer_decode(device: torch.device) -> bool:
    """Load the extension and set the carveout before CUDA graph capture."""
    if device.type != "cuda":
        return False
    extension = _load_extension()
    if extension is None:
        return False
    _get_sm_count(device)
    _ensure_carveout(extension, device)
    return True


def launch_qsa_indexer_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
    decode_query_len: int,
) -> bool:
    if not q.is_cuda:
        return False
    device = q.device
    if (
        k_cache.device != device
        or page_table.device != device
        or visible_blocks.device != device
        or logits.device != device
    ):
        return False
    if q.dtype != torch.float16 or k_cache.dtype != torch.float16:
        return False
    if q.dim() != 3 or q.shape[1:] != (4, 128):
        return False
    if (
        q.stride(2) != 1
        or q.stride(0) < 0
        or q.stride(1) < 0
        or q.stride(0) % 2
        or q.stride(1) % 2
        or q.data_ptr() % 4
    ):
        return False
    if (
        k_cache.dim() != 4
        or k_cache.shape[2:] != (1, 128)
        or k_cache.stride(3) != 1
        or k_cache.stride(0) < 0
        or k_cache.stride(1) < 0
    ):
        return False
    if (
        k_cache.data_ptr() % 16
        or k_cache.stride(0) % 8
        or k_cache.stride(1) % 8
        or k_cache.size(0) > _INT32_MAX
        or k_cache.size(1) > _INT32_MAX
    ):
        return False
    if (
        page_table.dtype != torch.int32
        or page_table.dim() != 2
        or page_table.stride(1) != 1
        or page_table.stride(0) < 0
        or page_table.size(0) > _INT32_MAX
        or page_table.size(1) > _INT32_MAX
    ):
        return False
    if (
        visible_blocks.dtype != torch.int32
        or visible_blocks.dim() != 1
        or not visible_blocks.is_contiguous()
    ):
        return False
    if (
        logits.dtype != torch.float32
        or logits.dim() != 2
        or logits.stride(1) != 1
        or logits.stride(0) < 0
    ):
        return False
    if not (1 <= decode_query_len <= 8):
        return False

    num_requests = int(page_table.shape[0])
    num_rows = num_requests * int(decode_query_len)
    columns = int(page_table.shape[1]) * int(k_cache.shape[1])
    if (
        q.shape[0] != num_rows
        or visible_blocks.shape[0] != num_rows
        or logits.shape[0] != num_rows
        or logits.shape[1] < columns
        or logits.stride(0) < columns
        or columns > _MAX_COLUMNS
    ):
        return False

    device_index = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    if (
        _load_extension.cache_info().currsize == 0
        or device_index not in _CARVEOUT_DONE
        or device_index not in _SM_COUNT_CACHE
    ) and torch.cuda.is_current_stream_capturing():
        # Never load the extension or mutate driver state during capture;
        # warmup_qsa_mqa_paged_decode prepares these before graph capture.
        return False

    extension = _load_extension()
    if extension is None:
        return False

    _ensure_carveout(extension, device)

    if num_requests == 0 or columns == 0:
        return True

    max_tiles = (columns + 31) // 32
    sm_count = _get_sm_count(device)
    target_ctas = (sm_count * 4 + num_requests - 1) // num_requests
    grid_y = min(65535, max_tiles, max(1, target_ctas))

    extension.qsa_indexer_wmma_launch(
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        int(decode_query_len),
        int(grid_y),
    )

    global _LOGGED_DECODE_CAPTURE, _LOGGED_DECODE_EAGER
    if not (_LOGGED_DECODE_CAPTURE and _LOGGED_DECODE_EAGER):
        if torch.cuda.is_current_stream_capturing():
            if not _LOGGED_DECODE_CAPTURE:
                _LOGGED_DECODE_CAPTURE = True
                logger.info_once(
                    "Using SM75 WMMA paged QSA indexer decode "
                    "(CUDA graph capture, rows=%d, dql=%d, grid_y=%d)",
                    q.shape[0],
                    decode_query_len,
                    grid_y,
                )
        elif not _LOGGED_DECODE_EAGER:
            _LOGGED_DECODE_EAGER = True
            logger.info_once(
                "Using SM75 WMMA paged QSA indexer decode "
                "(eager, rows=%d, dql=%d, grid_y=%d)",
                q.shape[0],
                decode_query_len,
                grid_y,
            )
    return True
