# SPDX-License-Identifier: Apache-2.0
"""Dispatch cghgoe's SM75 paged QSA kernel from GitHub issue #279."""

from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from . import qwen4_sm75_qsa_paged
    except ImportError as exc:
        logger.warning("SM75 paged QSA extension unavailable: %s", exc)
        return None
    return qwen4_sm75_qsa_paged


@lru_cache(maxsize=None)
def _fp8_lut(device: torch.device, nvfp4: bool) -> torch.Tensor:
    # Match Triton's E4M3 byte decode, whose scale is folded into the launch.
    codes = torch.arange(256, dtype=torch.int16, device="cpu")
    if nvfp4:
        return codes.to(torch.uint8).view(torch.float8_e4m3fn).half().to(device)
    bits = ((codes & 0x80) << 8) | ((codes & 0x78) << 7) | ((codes & 7) << 7)
    return bits.view(torch.float16).to(device)


def launch_paged_wmma(
    query,
    key_cache,
    value_cache,
    indices,
    block_table,
    token_to_req,
    partial_output,
    partial_lse,
    output,
    output_gate,
    softmax_scale,
    output_scale,
    num_splits,
    return_lse,
):
    if key_cache.dtype not in (torch.uint8, torch.float16):
        return False
    if num_splits > (indices.shape[1] - 1 + 31) // 32:
        return False
    for cache in (key_cache, value_cache):
        if cache.data_ptr() % 16 or any(
            stride * cache.element_size() % 16 for stride in cache.stride()[:3]
        ):
            return False
    extension = _load_extension()
    if extension is None:
        return False
    lut = (
        _fp8_lut(query.device, key_cache.shape[-1] == 144)
        if key_cache.dtype == torch.uint8
        else query.new_empty(0)
    )
    extension.qsa_attn_wmma_launch(
        query, key_cache, value_cache, indices, block_table, token_to_req,
        partial_output, partial_lse, output, output_gate, softmax_scale,
        output_scale, num_splits, return_lse, lut,
    )
    logger.info_once("Using SM75 WMMA paged QSA prefill")
    return True
