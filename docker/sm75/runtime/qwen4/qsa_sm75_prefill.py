# SPDX-License-Identifier: Apache-2.0
"""SM75 QSA prefill using bounded score matrices."""
import math

import torch
import triton
import triton.language as tl

from .qsa_kv_scale import (
    E4M3_HALF_EXPONENT,
    decode_scale_factors,
    validate_scale_for_prefill,
)


@triton.jit
def _masked_softmax(
    Scores, Mask, Prob, Scale, LSE,
    score_scale, value_scale,
    HEADS: tl.constexpr, CTX: tl.constexpr, MASK_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, WIDTH)
    allowed = tl.load(Mask + row // HEADS * MASK_STRIDE + columns,
                      columns < CTX, other=False)
    logits = tl.load(Scores + row * CTX + columns, allowed, other=0)
    logits = tl.where(allowed, logits * score_scale, -float("inf"))
    max_logit = tl.max(logits, 0)
    present = max_logit != -float("inf")
    p = tl.exp2(logits - tl.where(present, max_logit, 0.0))
    total = tl.sum(p, 0)
    tl.store(Prob + row * CTX + columns, p, columns < CTX)
    tl.store(Scale + row, value_scale / tl.maximum(total, 1.0))
    tl.store(LSE + row, max_logit + tl.log2(tl.maximum(total, 1.0)))


@triton.jit
def _fill_selection_mask(
    Selected, ValidPages, Mask,
    SELECTION_STRIDE: tl.constexpr, ENTRIES: tl.constexpr,
    CONTEXT: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, TILE)
    count = tl.load(Selected + row * SELECTION_STRIDE + ENTRIES)
    selected = tl.load(
        Selected + row * SELECTION_STRIDE + offsets,
        (offsets < ENTRIES) & (offsets < count),
        other=-1,
    )
    has_slot = (selected >= 0) & (selected < CONTEXT)
    is_valid = tl.load(ValidPages + selected, has_slot, other=False)
    tl.store(Mask + row * CONTEXT + selected, True, has_slot & is_valid)


def qsa_short_prefill(
    query, key_cache, value_cache, selected, block_table, context_length, k_scale, v_scale,
    *, output=None, output_gate=None, nvfp4=False, kv_cache_dtype=None,
):
    """Compute a DCP shard's attention over the same selected tokens.

    The indexer and the persistent paged KV cache are shared with the sparse
    kernel. Only single-request prefill with a small local KV range uses this
    implementation. The caller handles the inter-rank output merge.
    """
    rows, heads, dim = query.shape
    page_size = key_cache.shape[1]
    slots = torch.arange(context_length, device=query.device)
    pages = block_table[0, slots // page_size].long()
    valid_pages = (pages >= 0) & (pages < key_cache.shape[0])
    pages = pages.clamp(0, key_cache.shape[0] - 1)
    page_slots = slots % page_size
    key = key_cache[pages, page_slots, 0]
    value = value_cache[pages, page_slots, 0]

    return qsa_short_prefill_rows(
        query, key, value, valid_pages, selected, k_scale, v_scale,
        output=output, output_gate=output_gate, nvfp4=nvfp4,
        kv_cache_dtype=kv_cache_dtype,
    )


def qsa_short_prefill_rows(
    query, key, value, valid_pages, selected, k_scale, v_scale, *,
    causal_suffix=False, output=None, output_gate=None, nvfp4=False,
    kv_cache_dtype=None,
):
    rows, heads, dim = query.shape
    context_length = key.shape[0]
    # Invalid mappings must not contribute NaNs to PV even when P is zero.
    key.masked_fill_(~valid_pages[:, None], 0)
    value.masked_fill_(~valid_pages[:, None], 0)

    if nvfp4:
        from .ops.qsa_nvfp4 import unpack_nvfp4_rows

        key = unpack_nvfp4_rows(key, dim)
        value = unpack_nvfp4_rows(value, dim)
        log2_scale = math.log2(math.e) / math.sqrt(dim)
        out_scale = 1.0
    else:
        # FP8 E4M3 path: the caller passes the same per-layer dequant scales
        # that decode resolves (VLLM_SM75_KV_SCALE_FILE -> layer scales ->
        # default 1.0).  Re-validate finite/positive here so a stale or
        # corrupted scale can never reach softmax, and reject non-FP8 caches
        # instead of byte-decoding arbitrary dtype bits as E4M3.
        k_scale, v_scale = validate_scale_for_prefill(
            kv_cache_dtype, "qsa_sm75_prefill", k_scale, v_scale,
        )
        if key.dtype != torch.uint8 or value.dtype != torch.uint8:
            raise ValueError(
                "qsa_sm75_prefill FP8 path expects uint8 E4M3 caches, got "
                f"key={key.dtype} value={value.dtype}"
            )
        # Follow the sparse SM75 kernel's exact exponent rebias before its
        # dot: e4m3 bytes are decoded at 2**-8 in fp16 (exact) and the
        # matching 2**8 factor multiplies the dequant scales below.  The
        # 2**-8/256 pair nets to 1, so the effective dequant scale is exactly
        # k_scale/v_scale (identical to decode's host-side scales).
        key = key.view(torch.float8_e4m3fn).to(torch.float16).mul_(
            2.0 ** E4M3_HALF_EXPONENT
        )
        value = value.view(torch.float8_e4m3fn).to(torch.float16).mul_(
            2.0 ** E4M3_HALF_EXPONENT
        )
        log2_scale, out_scale = decode_scale_factors(
            k_scale, v_scale, dim, validate=False,
        )
    tile_rows = 256
    if output is None:
        output = torch.empty(query.shape, device=query.device, dtype=torch.float32)
    else:
        # TP2 keeps all eight local query heads. Bound its transient FP32
        # scores separately from the persistent KV pool.
        tile_rows = min(tile_rows, max(1, (8 << 20) // (4 * heads * context_length)))
    lse = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    entries = selected.shape[1] - 1
    use_causal_bound = causal_suffix and rows <= context_length
    if use_causal_bound:
        mask = torch.zeros((rows, context_length), device=query.device, dtype=torch.bool)
        _fill_selection_mask[(rows,)](
            selected, valid_pages, mask, selected.stride(0), entries,
            context_length, triton.next_power_of_2(entries), num_warps=8,
        )
    prefix_length = context_length - rows
    for start in range(0, rows, tile_rows):
        end = min(rows, start + tile_rows)
        q = query[start:end]
        columns = context_length
        if use_causal_bound:
            # The last row in this block bounds every causal selection.
            bound = prefix_length + start + len(q)
            columns = min(context_length, triton.cdiv(bound, 64) * 64)
            block_mask = mask[start : start + len(q)]
        else:
            selection = selected[start : start + len(q)]
            block_mask = torch.zeros(
                (len(q), context_length), device=query.device, dtype=torch.bool
            )
            _fill_selection_mask[(len(q),)](
                selection, valid_pages, block_mask, selection.stride(0), entries,
                context_length, triton.next_power_of_2(entries), num_warps=8,
            )
        scores = torch.mm(q.reshape(-1, dim), key[:columns].T, out_dtype=torch.float32)
        probs = torch.empty_like(scores, dtype=query.dtype)
        scale = torch.empty((len(q), heads, 1), device=query.device, dtype=torch.float32)
        _masked_softmax[(len(q) * heads,)](
            scores, block_mask, probs, scale, lse[start : start + len(q)],
            log2_scale, out_scale, heads, columns, block_mask.stride(0),
            triton.next_power_of_2(columns), num_warps=4,
        )
        ans = torch.mm(probs, value[:columns], out_dtype=torch.float32).reshape(q.shape)
        ans = ans.mul_(scale)
        if output_gate is not None:
            gate = output_gate[start:end].view_as(ans).float().sigmoid_()
            ans.mul_(gate)
        output[start:end].copy_(ans)
    return output, lse
