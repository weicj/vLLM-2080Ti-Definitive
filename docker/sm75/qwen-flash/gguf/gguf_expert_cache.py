# SPDX-License-Identifier: Apache-2.0
"""CUDA Graph-safe staging of host-backed GGUF experts with a bounded GPU cache."""

import torch
import triton
import triton.language as tl


@triton.jit
def _plan_routes(ids, tags, flags, COUNT: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.arange(0, BLOCK)
    expert = tl.load(ids + route, route < COUNT, other=0)
    slot = expert % SLOTS
    # Routes sharing a slot bypass it for this step. Each remaining slot
    # has a single writer and no concurrent readers during promotion.
    same_slot = (slot[:, None] == slot[None, :]) & (route[None, :] < COUNT)
    unique = (route < COUNT) & (tl.sum(same_slot.to(tl.int32), axis=1) == 1)
    resident = tl.load(tags + slot, unique, other=-1)
    candidate = tl.load(tags + SLOTS + slot, unique, other=-1)
    hit = unique & (resident == expert)
    promote = unique & ~hit & (candidate == expert)
    tl.store(tags + slot, expert, promote)
    tl.store(tags + SLOTS + slot, expert, unique & ~hit)
    tl.store(flags + route, tl.where(hit, 1, tl.where(promote, 2, 0)), route < COUNT)


@triton.jit
def _stage_routes(
    bank, ids, cache, flags, output,
    WIDTH: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr,
):
    route = tl.program_id(0)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(ids + route)
    flag = tl.load(flags + route)
    slot = (expert % SLOTS) * WIDTH + column
    valid = column < WIDTH
    if flag == 1:
        packed = tl.load(cache + slot, valid, other=0)
    else:
        packed = tl.load(bank + expert.to(tl.int64) * WIDTH + column, valid, other=0)
        if flag == 2:
            tl.store(cache + slot, packed, valid)
    tl.store(output + route * WIDTH + column, packed, valid)


def stage_experts(
    bank: torch.Tensor,
    ids: torch.Tensor,
    cache: torch.Tensor | None,
    tags: torch.Tensor | None,
) -> torch.Tensor:
    if cache is None:
        return bank.index_select(0, ids)
    assert tags is not None
    count = ids.numel()
    slots = cache.shape[0]
    flags = torch.empty(count, device=bank.device, dtype=torch.uint8)
    output = torch.empty((count, *bank.shape[1:]), device=bank.device, dtype=bank.dtype)
    _plan_routes[(1,)](ids, tags, flags, count, slots, triton.next_power_of_2(count))
    width = bank.shape[1] * bank.shape[2]
    block = 1024
    _stage_routes[(count, triton.cdiv(width, block))](
        bank, ids, cache, flags, output, width, slots, block
    )
    return output


def attach_cache(layer, name, slots):
    bank = getattr(layer, name)
    if not getattr(bank, "_vllm_is_uva_offloaded", False):
        return 0
    if not bank.is_contiguous():
        raise ValueError("GGUF expert caching requires contiguous packed weights")
    slots = min(slots, bank.shape[0])
    storage = torch.empty((slots, *bank.shape[1:]), device=bank.device, dtype=bank.dtype)
    tags = torch.full((2, slots), -1, device=bank.device, dtype=torch.int32)
    layer.register_buffer(name + "_cache", storage, persistent=False)
    layer.register_buffer(name + "_cache_tags", tags, persistent=False)
    return storage.nbytes + tags.nbytes
