# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA index selection."""

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

_QSA_DET_TOPK_API_VERSION = 2
_QSA_DET_TOPK_API_CONTRACT = "qsa_det_topk.v2"
_QSA_DET_TOPK_FAILURE_SENTINEL = -1
_QSA_DET_TOPK_FALLBACK_ENV = "QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK"
_fallback_warning_emitted = False
_CANONICALIZER_UNSET = object()
_canonicalizer_cache = _CANONICALIZER_UNSET


@lru_cache(maxsize=1)
def _is_sm75_platform() -> bool:
    return current_platform.get_device_capability() == (7, 5)


@lru_cache(maxsize=1)
def _sm75_wmma_decode_enabled() -> bool:
    return (
        os.environ.get("VLLM_SM75_QSA_INDEXER_DECODE_WMMA") == "1"
        and _is_sm75_platform()
    )


@lru_cache(maxsize=1)
def _sm75_qsa_cublas_enabled() -> bool:
    return (
        os.environ.get("VLLM_SM75_QSA_INDEXER_CUBLAS") == "1"
        and _is_sm75_platform()
    )


@lru_cache(maxsize=1)
def _launch_qsa_indexer_decode():
    from .qsa_sm75_indexer import launch_qsa_indexer_decode

    return launch_qsa_indexer_decode


def _qsa_det_topk_candidates() -> list[Path]:
    """Return extension candidate paths in resolution order.

    ``QSA_DET_TOPK_DIR`` is an explicit override for development builds: when
    set, only that path is considered (so a bad override fails instead of
    silently loading a different build). Without it, the package-bundled
    extension is preferred, followed by the legacy ``/opt/qsa_det`` location.
    """
    override_dir = os.environ.get("QSA_DET_TOPK_DIR")
    if override_dir:
        return [Path(override_dir) / "qsa_det_topk.so"]
    package_dir = Path(__file__).resolve().parent
    return [
        package_dir / "qsa_det_topk.so",
        Path("/opt/qsa_det") / "qsa_det_topk.so",
    ]


def _validate_qsa_det_topk_module(module: object, so_path: Path) -> None:
    """Reject stale extensions that merely expose the same attribute name."""
    if not callable(getattr(module, "canonicalize_topk", None)):
        raise ImportError(f"{so_path}: missing callable canonicalize_topk")
    version = getattr(module, "API_VERSION", None)
    contract = getattr(module, "API_CONTRACT", None)
    sentinel = getattr(module, "FAILURE_SENTINEL", None)
    if (
        version != _QSA_DET_TOPK_API_VERSION
        or contract != _QSA_DET_TOPK_API_CONTRACT
        or sentinel != _QSA_DET_TOPK_FAILURE_SENTINEL
    ):
        raise ImportError(
            f"{so_path}: ABI/API mismatch (expected API_VERSION="
            f"{_QSA_DET_TOPK_API_VERSION}, API_CONTRACT="
            f"{_QSA_DET_TOPK_API_CONTRACT!r}, FAILURE_SENTINEL="
            f"{_QSA_DET_TOPK_FAILURE_SENTINEL}; got API_VERSION={version!r}, "
            f"API_CONTRACT={contract!r}, FAILURE_SENTINEL={sentinel!r}); "
            "rebuild with tools/build_qsa_det_topk.py from the current tree"
        )


def _load_qsa_det_topk():
    """Load the deterministic top-k extension bundled with the vLLM package.

    The production SM75 image compiles ``qsa_det_topk.so`` next to this file in
    ``vllm/models/qwen4_exp/nvidia/ops``. The loader is lazy so importing this
    module does not require the CUDA extension or block test collection /
    unrelated model imports; the Qwen4 execution path calls
    :func:`_get_qsa_det_topk` and fails fast if the extension is missing or
    ABI-incompatible.
    """
    errors = []
    seen = set()
    for so_path in _qsa_det_topk_candidates():
        key = str(so_path)
        if key in seen:
            continue
        seen.add(key)
        if not so_path.is_file():
            errors.append(f"{key}: not found")
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                "qsa_det_topk", str(so_path)
            )
            if spec is None or spec.loader is None:
                raise ImportError("could not create module spec")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _validate_qsa_det_topk_module(module, so_path)
            sys.modules.setdefault("qsa_det_topk", module)
            return module
        except Exception as exc:  # noqa: BLE001 - report all candidate failures
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
    raise ImportError(
        "deterministic QSA top-k extension could not be loaded "
        f"(required API_VERSION={_QSA_DET_TOPK_API_VERSION}, "
        f"API_CONTRACT={_QSA_DET_TOPK_API_CONTRACT!r}); checked: "
        + "; ".join(errors)
    )


def _get_qsa_det_topk():
    module = globals().get("_qsa_det_topk")
    if module is None:
        module = _load_qsa_det_topk()
        globals()["_qsa_det_topk"] = module
    return module


def __getattr__(name: str):
    # Preserve the historical ``qsa_indexer._qsa_det_topk`` attribute without
    # loading at import time.
    if name == "_qsa_det_topk":
        return _get_qsa_det_topk()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _allow_uncanonicalized_fallback() -> bool:
    value = os.environ.get(_QSA_DET_TOPK_FALLBACK_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _warn_fallback_once() -> None:
    global _fallback_warning_emitted
    if not _fallback_warning_emitted:
        logger.warning(
            "QSA deterministic top-k canonicalization is DISABLED because %s=1; "
            "QSA output may be nondeterministic. This is an explicit debug-only "
            "opt-in and must not be used for release/production.",
            _QSA_DET_TOPK_FALLBACK_ENV,
        )
        _fallback_warning_emitted = True


def _require_canonicalizer():
    """Return the canonicalize_topk callable, or None for explicit fallback."""
    global _canonicalizer_cache
    if _canonicalizer_cache is not _CANONICALIZER_UNSET:
        return _canonicalizer_cache
    try:
        canonicalizer = _get_qsa_det_topk().canonicalize_topk
    except ImportError as exc:
        if not _allow_uncanonicalized_fallback():
            raise ImportError(
                "Qwen4 QSA deterministic top-k canonicalization is required "
                "but the extension is unavailable or ABI-incompatible; failing "
                "fast (default safe behavior). Rebuild qsa_det_topk.so for "
                f"API_VERSION={_QSA_DET_TOPK_API_VERSION} "
                f"(API_CONTRACT={_QSA_DET_TOPK_API_CONTRACT!r}), or set "
                f"{_QSA_DET_TOPK_FALLBACK_ENV}=1 to explicitly opt into an "
                "unsafe nondeterministic fallback."
            ) from exc
        _warn_fallback_once()
        canonicalizer = None
    _canonicalizer_cache = canonicalizer
    return canonicalizer

_TOPK_WORKSPACE_BYTES = 1024 * 1024
_DECODE_BLOCK_N = 64


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


@triton.jit(do_not_specialize=["num_rows", "query_offset"])
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    visible_blocks = tl.load(visible_blocks_ptr + row)
    complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    # TRAILING COUNT COLUMN: the packed buffer is OUTPUT_WIDTH+1 wide; the
    # last column holds this row's valid-entry count (expanded blocks plus
    # causal tail). It is NOT a token index — the sparse attention kernel
    # reads it as the row's tile-loop bound.
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            expanded_count + tail_count,
        )


def _decode_tiles_per_program(num_requests: int, columns: int) -> int:
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N)
    if programs < 16384:
        return 1
    if programs < 32768:
        return 2
    if programs < 131072:
        return 4
    return 8


def _qsa_decode_warmup_profiles(
    max_dql: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    columns: int,
) -> tuple[tuple[int, int], ...]:
    profiles: list[tuple[int, int]] = []
    for dql in range(1, max_dql + 1):
        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)
        requests_by_grouping: dict[int, int] = {}
        for num_requests in range(1, max_reqs + 1):
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            requests_by_grouping.setdefault(tiles_per_program, num_requests)
        profiles.extend(
            (dql, num_requests) for num_requests in requests_by_grouping.values()
        )
    return tuple(profiles)


def _decode_kernel_launch(
    dtype: torch.dtype, num_heads: int, head_dim: int, query_len: int, tune_sm75: bool
) -> tuple[int, int]:
    # SM75 DFlash2 verification scores eight rows of four 128-dim heads.
    # N32 with four warps uses 32 KiB of shared memory and avoids spilling.
    if (
        tune_sm75
        and dtype == torch.float16
        and (num_heads, head_dim) == (4, 128)
        and query_len in (4, 8)
        and current_platform.get_device_capability() == (7, 5)
    ):
        return 32, 4
    return _DECODE_BLOCK_N, 1 if dtype == torch.float8_e4m3fn else 2


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    tune_sm75: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Compile every reachable decode specialization without launching it.

    Also configure the opt-in SM75 WMMA indexer carveout before CUDA graph
    capture, since launches during capture cannot call cudaFuncSetAttribute.
    """
    page_size = k_cache.shape[1]
    page_table_width = page_table.shape[1]
    columns = page_table_width * page_size
    profiles = _qsa_decode_warmup_profiles(
        max_decode_query_len,
        max_num_reqs,
        max_num_batched_tokens,
        columns,
    )
    if not profiles:
        return ()

    if (
        tune_sm75
        and os.environ.get("VLLM_SM75_QSA_INDEXER_DECODE_WMMA") == "1"
        and k_cache.dtype == torch.float16
        and (num_heads, head_dim) == (4, 128)
        and current_platform.get_device_capability() == (7, 5)
    ):
        from .qsa_sm75_indexer import prepare_qsa_indexer_decode

        prepare_qsa_indexer_decode(k_cache.device)

    k_cache_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
    page_table_ptr = TritonWarmupTensor(
        page_table.dtype,
        shape=(max_num_reqs, page_table_width),
    )
    visible_blocks_ptr = TritonWarmupTensor(torch.int32)

    for decode_query_len, num_requests in profiles:
        num_rows = decode_query_len * num_requests
        q_ptr = TritonWarmupTensor(
            k_cache.dtype,
            shape=(num_rows, num_heads, head_dim),
        )
        logits_ptr = TritonWarmupTensor(
            torch.float32,
            shape=(num_rows, columns),
        )
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        block_n, num_warps = _decode_kernel_launch(
            k_cache.dtype, num_heads, head_dim, decode_query_len, tune_sm75
        )
        _qsa_mqa_paged_uniform_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            page_table_ptr,
            visible_blocks_ptr,
            logits_ptr,
            num_heads * head_dim,
            head_dim,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table_width,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=block_n,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            num_warps=num_warps,
            grid=(
                num_requests,
                triton.cdiv(columns, block_n * tiles_per_program),
            ),
        )
    return profiles


def _prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits_workspace: torch.Tensor,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
    tune_sm75: bool,
) -> torch.Tensor:
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    # slice from pre-allocated workspace
    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )

    BLOCK_N = 64
    K_TILES = 16
    if current_platform.get_device_capability() == (7, 5):
        # Bound shared memory for FP16 indexer Q/K on Turing.
        TILE_R, STAGES, num_warps = 16, 1, 4
        BLOCK_N = 32
        K_TILES = 8
        if tune_sm75 and q.dtype == torch.float16 and q.shape[1:] == (4, 128):
            TILE_R = 8
    elif k_cache.dtype == torch.float8_e4m3fn:
        TILE_R, STAGES, num_warps = 32, 2, 8
    else:
        TILE_R, STAGES, num_warps = 64, 2, 4
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    _qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        num_warps=num_warps,
    )
    return logits


# Adapted from cghgoe's QSA changes in weicj/vLLM-2080Ti-Definitive#279.
def _prefill_logits_cublas(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_offsets: list[int],
    visible: list[int],
    logits: torch.Tensor,
    query_start: int,
    query_end: int,
) -> torch.Tensor:
    row_tile, column_tile = 256, 4096
    num_heads, head_dim = q.shape[1:]
    page_size = k_cache.shape[1]
    query_base = request_offsets[0]
    for request, (start, end) in enumerate(
        zip(request_offsets[:-1], request_offsets[1:])
    ):
        start = max(start - query_base, query_start)
        end = min(end - query_base, query_end)
        if start >= end:
            continue
        tiles = [
            (row, min(row + row_tile, end))
            for row in range(start, end, row_tile)
        ]
        tiles = [(first, last, max(visible[first:last])) for first, last in tiles]
        max_columns = min(logits.shape[1], max(limit for _, _, limit in tiles))
        for first_col in range(0, max_columns, column_tile):
            last_col = min(first_col + column_tile, max_columns)
            columns = torch.arange(first_col, last_col, device=q.device)
            pages = page_table[request, columns // page_size]
            # Gather bounded tiles from the paged layout, including strided KV.
            keys = k_cache[pages, columns % page_size, 0].t()
            for first, last, limit in tiles:
                if limit <= first_col:
                    continue
                queries = q[first:last].reshape(-1, head_dim)
                # Keep the dots in FP32 through ReLU, as in the Triton indexer.
                scores = torch.mm(queries, keys, out_dtype=torch.float32)
                scores.clamp_min_(0)
                reduced = scores.view(last - first, num_heads, -1).sum(dim=1)
                logits[first - query_start:last - query_start, first_col:last_col].copy_(
                    reduced
                )
    return logits


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
) -> None:
    """Expand compressed blocks and compact the causal tail of the open group."""
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert visible_blocks.shape == query_positions.shape
    # +1: the packed buffer's trailing column holds each row's valid-entry
    # count (never a token index); the index region below only writes
    # columns [0, output_width).
    assert out.shape == (block_indices.shape[0], output_width + 1)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        visible_blocks,
        out,
        *block_indices.stride(),
        *out.stride(),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor,
) -> None:
    # similar dispatch logic as DeepSeek indexer
    block_topk = token_topk // compress_ratio
    canonicalize_topk = _require_canonicalizer()
    use_cooperative_topk = (
        logits.shape[0] <= 64
        and logits.stride(0) % 4 == 0
        and current_platform.has_device_capability(90)
        and not current_platform.is_device_capability_family(110)
        and not current_platform.is_device_capability_family(120)
    )
    topk_op = (
        torch.ops._C.cooperative_topk
        if use_cooperative_topk
        else torch.ops._C.persistent_topk
    )
    topk_op(
        logits,
        visible_blocks,
        block_indices,
        topk_workspace,
        block_topk,
        logits.shape[1],
    )
    # Deterministic, graph-safe canonicalization (ascending block indices +
    # lowest-index tie-break) for eviction rows; no host sync, no dynamic shape.
    if canonicalize_topk is not None:
        canonicalize_topk(logits, visible_blocks, block_indices, block_topk)


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
    *,
    tune_sm75: bool = False,
) -> None:
    """Score and select compressed blocks for a request-major decode batch.

    Args:
        q: Query tensor shaped ``[num_requests * decode_query_len, heads,
            head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Request block table shaped ``[num_requests, max_pages]``.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        decode_query_len: Number of query tokens per request.
        block_indices: Compressed-index output buffer.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)

    dcp = None
    if (
        tune_sm75
        and num_requests == 1
        and q.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and decode_query_len == 8
        and _is_sm75_platform()
    ):
        from vllm.distributed.parallel_state import get_dcp_group

        group = get_dcp_group()
        if group.world_size == 2:
            # Indexer keys and queries are replicated across the DCP ranks.
            dcp = group
            decode_query_len //= 2
            begin = decode_query_len * dcp.rank_in_group
            end = begin + decode_query_len
            q = q[begin:end]
            visible_blocks = visible_blocks[begin:end]
            all_indices = block_indices
            block_indices = block_indices[begin:end]

    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    use_sm75_wmma = False
    if (
        tune_sm75
        and _sm75_wmma_decode_enabled()
        and q.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and 1 <= decode_query_len <= 8
    ):
        use_sm75_wmma = _launch_qsa_indexer_decode()(
            q, k_cache, page_table, visible_blocks, logits, decode_query_len
        )
    if not use_sm75_wmma:
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        block_n, num_warps = _decode_kernel_launch(
            k_cache.dtype, q.shape[1], q.shape[2], decode_query_len, tune_sm75
        )
        grid = (
            num_requests,
            triton.cdiv(columns, block_n * tiles_per_program),
        )
        _qsa_mqa_paged_uniform_kernel[grid](
            q,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            *q.stride()[:-1],
            *k_cache.stride()[:2],
            *page_table.stride()[:-1],
            *logits.stride()[:-1],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=block_n,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            num_warps=num_warps,
        )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
    )

    if dcp is not None:
        all_indices.copy_(dcp.all_gather(block_indices, dim=0))


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
    *,
    tune_sm75: bool = False,
) -> None:
    """Score and select compressed prefill blocks in bounded chunks.

    Args:
        q: Packed prefill query tensor shaped ``[num_tokens, heads, head_dim]``.
        k_cache: Compressed key cache shaped ``[blocks, page_size, 1,
            head_dim]``.
        page_table: Block table shaped ``[num_requests, max_pages]``.
        query_start_loc: Packed prefill query offsets with a terminal offset.
            Offsets may share the base of a larger backing tensor.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        max_query_len: Maximum number of query tokens in one request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Longest context length in the batch this step.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    rows = q.shape[0]
    # No row scores beyond cdiv(max_seq_len, compress_ratio) compressed
    # columns. Round up to 64 to keep the logits row stride
    # cooperative_topk-compatible.
    logits_width = round_up(triton.cdiv(max_seq_len, compress_ratio), 64)
    logits_width = min(max(64, logits_width), page_table.shape[1] * k_cache.shape[1])

    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    # always allocate the worst case to avoid memory fragmentation.
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))

    budget_bytes = max(max_logits_bytes, page_table.shape[1] * k_cache.shape[1] * 4)
    logits_workspace = q.new_empty(budget_bytes // 4, dtype=torch.float32)

    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )

    shard_start = 0
    shard_end = rows
    group = None
    if (
        tune_sm75
        and q.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and rows >= 1024
        and rows % 64 == 0
        and max_seq_len >= 16384
        and _is_sm75_platform()
    ):
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        if tp_group.world_size in (2, 4):
            # Score disjoint query rows against the replicated indexer cache.
            group = tp_group
            shard_rows = rows // group.world_size
            shard_start = group.rank_in_group * shard_rows
            shard_end = shard_start + shard_rows

    use_cublas = (
        tune_sm75
        and _sm75_qsa_cublas_enabled()
        and q.dtype == torch.float16
        and q.shape[1:] == (4, 128)
        and max_seq_len >= 16384
        and not torch.cuda.is_current_stream_capturing()
    )
    if use_cublas:
        # Read batch metadata once per layer, even when logits are row-chunked.
        request_offsets = query_start_loc.tolist()
        visible = visible_blocks.tolist()
    for query_start in range(shard_start, shard_end, rows_per_chunk):
        query_end = min(query_start + rows_per_chunk, shard_end)
        query_slice = slice(query_start, query_end)
        if use_cublas:
            num_queries = query_end - query_start
            logits = logits_workspace[:num_queries * logits_width].view(
                num_queries, logits_width
            )
            _prefill_logits_cublas(
                q, k_cache, page_table, request_offsets, visible,
                logits, query_start, query_end,
            )
        else:
            logits = _prefill_logits(
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible_blocks,
                logits_workspace,
                max_query_len,
                logits_width,
                query_offset=query_start,
                num_queries=query_end - query_start,
                tune_sm75=tune_sm75,
            )
        _topk(
            logits,
            visible_blocks[query_slice],
            token_topk,
            compress_ratio,
            block_indices[query_slice],
            topk_workspace,
        )

    if group is not None:
        local_indices = block_indices[shard_start:shard_end]
        block_indices.copy_(group.all_gather(local_indices, dim=0))


__all__ = [
    "expand_qsa_block_indices",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "warmup_qsa_mqa_paged_decode",
]
