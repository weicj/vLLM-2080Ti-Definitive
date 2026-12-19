# SPDX-License-Identifier: Apache-2.0
"""Asymmetric group-32 KV cache for the Muse-Glimmer INT4 checkpoint."""

from vllm.triton_utils import tl, triton


def int4_group32_row_bytes(head_dim: int) -> int:
    if head_dim % 32:
        raise ValueError("Group-32 INT4 KV requires a head dimension divisible by 32")
    return head_dim // 32 * 20


@triton.jit
def load_int4_group32(row, dim, mask):
    group = row + (dim // 32) * 20
    codes = tl.load(group + dim % 16, mask, other=0).to(tl.int32)
    code = (codes >> ((dim % 32 // 16) * 4)) & 15
    scale = tl.load((group + 16).to(tl.pointer_type(tl.float16)), mask, other=0)
    minimum = tl.load((group + 18).to(tl.pointer_type(tl.float16)), mask, other=0)
    return tl.fma(code.to(tl.float32), scale.to(tl.float32), minimum.to(tl.float32))


@triton.jit
def _store(
    source, cache, slots,
    token_stride, head_stride, dim_stride,
    page_stride, slot_stride, cache_head_stride,
    PAGE_SIZE: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    group = tl.program_id(2)
    slot = tl.load(slots + token)
    if slot < 0:
        return

    cols = tl.arange(0, 16)
    base = source + token * token_stride + head * head_stride
    low = tl.load(base + (group * 32 + cols) * dim_stride).to(tl.float32)
    high = tl.load(base + (group * 32 + 16 + cols) * dim_stride).to(tl.float32)
    minimum = tl.minimum(tl.min(low, 0), tl.min(high, 0))
    maximum = tl.maximum(tl.max(low, 0), tl.max(high, 0))
    scale = (maximum - minimum) / 15.0
    denom = tl.where(scale > 0.0, scale, 1.0)
    lo = tl.extra.cuda.libdevice.rint(tl.div_rn(low - minimum, denom))
    hi = tl.extra.cuda.libdevice.rint(tl.div_rn(high - minimum, denom))
    lo = tl.minimum(tl.maximum(lo, 0), 15).to(tl.int32)
    hi = tl.minimum(tl.maximum(hi, 0), 15).to(tl.int32)

    row = (
        cache + slot // PAGE_SIZE * page_stride
        + slot % PAGE_SIZE * slot_stride
        + head * cache_head_stride + group * 20
    )
    tl.store(row + cols, lo | (hi << 4))
    tl.store((row + 16).to(tl.pointer_type(tl.float16)), scale.to(tl.float16))
    tl.store((row + 18).to(tl.pointer_type(tl.float16)), minimum.to(tl.float16))


def store_int4_group32(source, cache, slots):
    _, heads, head_dim = source.shape
    assert slots.is_contiguous() and cache.stride(-1) == 1
    assert cache.shape[-1] == int4_group32_row_bytes(head_dim)
    _store[(slots.numel(), heads, head_dim // 32)](
        source, cache, slots,
        *source.stride(), *cache.stride()[:3],
        PAGE_SIZE=cache.shape[1],
        num_warps=1,
    )
