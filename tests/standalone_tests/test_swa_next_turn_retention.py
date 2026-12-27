# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for opt-in SWA next-turn prefix-cache retention.

Runs against the patched vLLM runtime inside the built image:
    python3 tests/standalone_tests/test_swa_next_turn_retention.py

The retention hook and free-queue refresh were adapted from
lepoulet1/VLLM-SM75-lepoulet (docker/sm75/lepoulet/01-swa-next-turn.patch,
Apache-2.0).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from vllm import envs
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

BLOCK_SIZE = 16
WINDOW = 32  # 2 blocks needed for a sliding-window hit


def set_feature(value: str | None) -> None:
    if value is None:
        os.environ.pop("VLLM_SWA_NEXT_TURN_RETENTION", None)
    else:
        os.environ["VLLM_SWA_NEXT_TURN_RETENTION"] = value
    envs.disable_envs_cache()


def tokens(tag: int, count: int, start: int = 0) -> list[int]:
    return [tag * 100_000 + i for i in range(start, start + count)]


def hashes_for(token_ids: list[int]) -> list[bytes]:
    out = []
    for end in range(BLOCK_SIZE, len(token_ids) + 1, BLOCK_SIZE):
        payload = ",".join(str(t) for t in token_ids[:end]).encode()
        out.append(hashlib.sha256(payload).digest())
    return out


def make_request(
    request_id: str,
    token_ids: list[int],
    *,
    prompt_tokens: int | None = None,
    shared_prefix_boundary: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=request_id,
        block_hashes=hashes_for(token_ids),
        num_prompt_tokens=(
            len(token_ids) if prompt_tokens is None else prompt_tokens
        ),
        num_tokens=len(token_ids),
        shared_prefix_boundary=shared_prefix_boundary,
    )


def full_spec() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
    )


def swa_spec(spec_cls: type[SlidingWindowSpec] = SlidingWindowSpec) -> SlidingWindowSpec:
    return spec_cls(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float16,
        sliding_window=WINDOW,
    )


def make_manager(
    *,
    num_blocks: int = 64,
    retention_interval: int | None = 0,
    enable_caching: bool = True,
    use_eagle: bool = False,
    hybrid: bool = True,
    spec_cls: type[SlidingWindowSpec] = SlidingWindowSpec,
) -> KVCacheManager:
    groups = []
    if hybrid:
        groups.append(
            KVCacheGroupSpec(layer_names=["full"], kv_cache_spec=full_spec())
        )
    groups.append(
        KVCacheGroupSpec(layer_names=["swa"], kv_cache_spec=swa_spec(spec_cls))
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        kv_cache_config=config,
        max_model_len=4096,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        max_in_flight_tokens=4096,
        enable_caching=enable_caching,
        use_eagle=use_eagle,
    )


def fill_request(
    manager: KVCacheManager,
    request: SimpleNamespace,
    *,
    prompt_blocks: int,
    total_blocks: int,
) -> None:
    """Allocate and compute a prompt, then a reply, with normal SWA skipping."""
    prompt_tokens = prompt_blocks * BLOCK_SIZE
    total_tokens = total_blocks * BLOCK_SIZE
    for mgr in manager.coordinator.single_type_managers:
        mgr.allocate_new_blocks(request.request_id, prompt_tokens, prompt_tokens)
    manager.cache_blocks(request, prompt_tokens)

    for mgr in manager.coordinator.single_type_managers:
        mgr.allocate_new_blocks(request.request_id, total_tokens, total_tokens)
    manager.remove_skipped_blocks(
        request.request_id,
        total_tokens,
        num_prompt_tokens=prompt_tokens,
    )
    manager.cache_blocks(request, total_tokens)


def hit_blocks_and_length(
    manager: KVCacheManager, request: SimpleNamespace
) -> tuple[tuple[list, ...], int]:
    blocks, hit, _ = manager.coordinator.find_longest_cache_hit(
        request.block_hashes, request.num_tokens - 1
    )
    return blocks, hit


def build_turn1_case() -> tuple[KVCacheManager, SimpleNamespace, list[int], list[int]]:
    # 10 prompt blocks + 4 reply blocks = 14 full blocks.
    prompt = tokens(1, 10 * BLOCK_SIZE)
    reply = tokens(1, 4 * BLOCK_SIZE, start=10 * BLOCK_SIZE)
    turn1_tokens = prompt + reply
    turn1 = make_request("turn1", turn1_tokens, prompt_tokens=len(prompt))
    manager = make_manager()
    fill_request(manager, turn1, prompt_blocks=10, total_blocks=14)
    return manager, turn1, turn1_tokens, reply


def test_gate_default_and_next_turn_reuse() -> None:
    # Default: off, only the prompt-boundary window is reusable.
    set_feature(None)
    assert envs.VLLM_SWA_NEXT_TURN_RETENTION is False
    manager, turn1, turn1_tokens, reply = build_turn1_case()
    swa_mgr = manager.coordinator.single_type_managers[-1]
    manager.free(turn1)

    question = tokens(9, 2 * BLOCK_SIZE)
    turn2 = make_request("turn2", turn1_tokens + question, prompt_tokens=len(turn1_tokens) + len(question))
    blocks, hit = hit_blocks_and_length(manager, turn2)
    assert hit == 9 * BLOCK_SIZE, (hit, "baseline should stop at prompt checkpoint")
    assert len(blocks[-1]) == 9

    # Feature on: the reply tail is cached before free and reused next turn.
    set_feature("1")
    manager, turn1, turn1_tokens, reply = build_turn1_case()
    swa_mgr = manager.coordinator.single_type_managers[-1]
    tail_ids = [b.block_id for b in swa_mgr.req_to_blocks["turn1"][-2:]]
    manager.free(turn1)

    blocks, hit = hit_blocks_and_length(manager, turn2)
    assert hit == 14 * BLOCK_SIZE, (hit, "reply tail should be reused")
    assert len(blocks[-1]) == 14
    reused_tail = [blocks[-1][i].block_id for i in (12, 13)]
    assert reused_tail == tail_ids, (reused_tail, tail_ids)
    assert all(not blocks[-1][i].is_null for i in (12, 13))
    # No cache leak into an unrelated conversation.
    other = make_request("other", tokens(7, 16 * BLOCK_SIZE))
    _, other_hit = hit_blocks_and_length(manager, other)
    assert other_hit == 0, other_hit


def test_partial_prefix_hit_and_resend() -> None:
    set_feature("1")
    manager, turn1, turn1_tokens, _ = build_turn1_case()
    manager.free(turn1)

    # Same prefix of 10 blocks (160 tokens), different suffix.
    partial_tokens = turn1_tokens[: 10 * BLOCK_SIZE] + tokens(8, 4 * BLOCK_SIZE)
    partial = make_request(
        "partial", partial_tokens, prompt_tokens=len(partial_tokens)
    )
    _, partial_hit = hit_blocks_and_length(manager, partial)
    assert partial_hit == 9 * BLOCK_SIZE, partial_hit

    # Exact resend must not regress and cannot use the last block (logits).
    resend_tokens = tokens(1, 14 * BLOCK_SIZE)
    resend = make_request("resend", resend_tokens, prompt_tokens=len(resend_tokens))
    _, resend_hit = hit_blocks_and_length(manager, resend)
    assert resend_hit == 9 * BLOCK_SIZE, resend_hit


def test_abort_and_preemption() -> None:
    set_feature("1")
    manager = make_manager()
    pool = manager.block_pool
    cached_before = len(pool.cached_block_hash_to_block)
    free_before = pool.get_num_free_blocks()
    aborted = make_request("aborted", [])
    manager.free(aborted)
    assert pool.get_num_free_blocks() == free_before
    assert len(pool.cached_block_hash_to_block) == cached_before
    assert "aborted" not in manager.coordinator.single_type_managers[-1].req_to_blocks

    # Deferred free / preemption path: pop_blocks_for_free retains first.
    manager, turn1, turn1_tokens, _ = build_turn1_case()
    swa_mgr = manager.coordinator.single_type_managers[-1]
    tail_ids = [b.block_id for b in swa_mgr.req_to_blocks["turn1"][-2:]]
    popped = manager.pop_blocks_for_free(turn1)
    assert popped, "preemption must return the request's blocks"
    assert "turn1" not in swa_mgr.req_to_blocks
    assert "turn1" not in swa_mgr.num_cached_block
    # The tail hash entries exist before the deferred blocks return to the pool.
    assert swa_mgr.block_pool.get_cached_block(
        turn1.block_hashes[12], [swa_mgr.kv_cache_group_id]
    ) is not None
    manager.block_pool.free_blocks(reversed(popped))

    question = tokens(9, 2 * BLOCK_SIZE)
    turn2 = make_request("turn2", turn1_tokens + question, prompt_tokens=len(turn1_tokens) + len(question))
    _, hit = hit_blocks_and_length(manager, turn2)
    assert hit == 14 * BLOCK_SIZE, hit


def test_refresh_cached_blocks_ordering_and_guards() -> None:
    set_feature("1")
    pool = BlockPool(
        num_gpu_blocks=12, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    assert pool.free_block_queue.num_free_blocks == 11
    request = make_request("r", tokens(3, 3 * BLOCK_SIZE))
    blocks = pool.get_new_blocks(3)
    pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=3,
        block_size=BLOCK_SIZE,
        kv_cache_group_id=0,
    )
    # Keep the middle block in use so refresh must skip it.
    pool.free_blocks([blocks[2], blocks[0]])
    assert blocks[1].ref_cnt == 1
    bystander_req = make_request("bystander", tokens(8, BLOCK_SIZE))
    bystander = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=bystander_req,
        blocks=[bystander],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=BLOCK_SIZE,
        kv_cache_group_id=0,
    )
    pool.free_blocks([bystander])
    free_before = pool.free_block_queue.num_free_blocks
    queue_before = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    before_pos = {b_id: i for i, b_id in enumerate(queue_before)}

    pool.refresh_cached_blocks(
        [request.block_hashes[2], request.block_hashes[1], request.block_hashes[0]],
        kv_cache_group_id=0,
    )
    queue_after = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    after_pos = {b_id: i for i, b_id in enumerate(queue_after)}
    assert pool.free_block_queue.num_free_blocks == free_before
    assert len(queue_after) == len(queue_before)
    assert before_pos[blocks[0].block_id] < after_pos[blocks[0].block_id]
    assert before_pos[blocks[2].block_id] < after_pos[blocks[2].block_id]
    assert blocks[1].block_id not in after_pos
    assert queue_after.index(bystander.block_id) < queue_after.index(blocks[0].block_id)
    assert queue_after.index(bystander.block_id) < queue_after.index(blocks[2].block_id)
    assert blocks[1].ref_cnt == 1
    # Missing hashes are ignored without touching the queue or counts.
    pool.refresh_cached_blocks([b"missing"], kv_cache_group_id=0)
    assert pool.free_block_queue.num_free_blocks == free_before
    assert [b.block_id for b in pool.free_block_queue.get_all_free_blocks()] == queue_after

    # Under allocation pressure the unrefreshed cached bystander is evicted
    # before the refreshed checkpoint blocks.
    tracked = {
        "bystander": bystander_req.block_hashes[0],
        "checkpoint0": request.block_hashes[0],
        "checkpoint2": request.block_hashes[2],
    }
    evicted: list[str] = []
    while pool.get_num_free_blocks() > 0:
        pool.get_new_blocks(1)
        for label, block_hash in tracked.items():
            if label not in evicted and pool.get_cached_block(block_hash, [0]) is None:
                evicted.append(label)
    assert evicted[:1] == ["bystander"], evicted
    assert set(evicted) == set(tracked), evicted


def test_manager_refreshes_idle_checkpoints_before_eviction() -> None:
    set_feature("1")
    manager = make_manager(hybrid=False, retention_interval=64, num_blocks=48)
    req = make_request("r1", tokens(5, 10 * BLOCK_SIZE), prompt_tokens=10 * BLOCK_SIZE)
    swa_mgr = manager.coordinator.single_type_managers[0]
    swa_mgr.allocate_new_blocks("r1", 10 * BLOCK_SIZE, 10 * BLOCK_SIZE)
    manager.cache_blocks(req, 10 * BLOCK_SIZE)
    # Blocks 2,3 are the 64-token checkpoint tail. Free them mid-request.
    swa_mgr._remove_blocks_in_range("r1", 0, 4)
    pool = manager.block_pool
    checkpoint_ids = [
        b.block_id for b in (
            pool.get_cached_block(req.block_hashes[2], [0])[0],
            pool.get_cached_block(req.block_hashes[3], [0])[0],
        )
    ]
    # A bystander idle cached block sits after them in the queue.
    bystander_req = make_request("r2", tokens(6, BLOCK_SIZE))
    bystander_block = pool.get_new_blocks(1)[0]
    pool.cache_full_blocks(
        request=bystander_req,
        blocks=[bystander_block],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=BLOCK_SIZE,
        kv_cache_group_id=0,
    )
    pool.free_blocks([bystander_block])
    before = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    assert before.index(checkpoint_ids[0]) < before.index(bystander_block.block_id)

    manager.coordinator.retain_for_next_turn(req)
    after = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    assert pool.free_block_queue.num_free_blocks == len(before)
    for b_id in checkpoint_ids:
        assert after.index(bystander_block.block_id) < after.index(b_id), (after, checkpoint_ids)

    # Gate off: the same idle checkpoints are not moved or cached.
    set_feature("0")
    manager_off = make_manager(hybrid=False, retention_interval=64, num_blocks=48)
    req_off = make_request("r1", tokens(5, 10 * BLOCK_SIZE), prompt_tokens=10 * BLOCK_SIZE)
    mgr_off = manager_off.coordinator.single_type_managers[0]
    mgr_off.allocate_new_blocks("r1", 10 * BLOCK_SIZE, 10 * BLOCK_SIZE)
    manager_off.cache_blocks(req_off, 10 * BLOCK_SIZE)
    mgr_off._remove_blocks_in_range("r1", 0, 4)
    pool_off = manager_off.block_pool
    checkpoint_off = [
        pool_off.get_cached_block(req_off.block_hashes[2], [0])[0].block_id,
        pool_off.get_cached_block(req_off.block_hashes[3], [0])[0].block_id,
    ]
    bystander_off = pool_off.get_new_blocks(1)[0]
    pool_off.cache_full_blocks(
        request=bystander_req,
        blocks=[bystander_off],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=BLOCK_SIZE,
        kv_cache_group_id=0,
    )
    pool_off.free_blocks([bystander_off])
    before_off = [b.block_id for b in pool_off.free_block_queue.get_all_free_blocks()]
    manager_off.coordinator.retain_for_next_turn(req_off)
    after_off = [b.block_id for b in pool_off.free_block_queue.get_all_free_blocks()]
    assert after_off == before_off
    assert all(b_id in after_off for b_id in checkpoint_off)


def test_multi_turn_shared_prefix_no_contamination() -> None:
    set_feature("1")
    manager = make_manager(num_blocks=128)
    system_prompt = tokens(2, 6 * BLOCK_SIZE)

    # Conversation A: system prompt + 4-block reply.
    a_tokens = system_prompt + tokens(10, 4 * BLOCK_SIZE)
    a = make_request("a", a_tokens, prompt_tokens=len(system_prompt))
    fill_request(manager, a, prompt_blocks=6, total_blocks=10)
    manager.free(a)

    # Conversation B shares only the system prompt and has its own reply.
    b_tokens = system_prompt + tokens(20, 2 * BLOCK_SIZE)
    b = make_request("b", b_tokens, prompt_tokens=len(system_prompt))
    _, b_hit = hit_blocks_and_length(manager, b)
    assert b_hit == 5 * BLOCK_SIZE, b_hit
    fill_request(manager, b, prompt_blocks=6, total_blocks=8)
    manager.free(b)

    # Next turns resume each conversation's own reply tail.
    c_tokens = b_tokens + tokens(30, 2 * BLOCK_SIZE)
    c = make_request("c", c_tokens, prompt_tokens=len(b_tokens) + 2 * BLOCK_SIZE)
    _, c_hit = hit_blocks_and_length(manager, c)
    assert c_hit == 8 * BLOCK_SIZE, c_hit

    d_tokens = a_tokens + tokens(31, 2 * BLOCK_SIZE)
    d = make_request("d", d_tokens, prompt_tokens=len(a_tokens) + 2 * BLOCK_SIZE)
    _, d_hit = hit_blocks_and_length(manager, d)
    assert d_hit == 10 * BLOCK_SIZE, d_hit


@dataclass(frozen=True, kw_only=True)
class NonCacheableSlidingWindowSpec(SlidingWindowSpec):
    @property
    def prefix_cacheable(self) -> bool:
        return False


def _direct_tail_manager(
    *,
    enable_caching: bool = True,
    use_eagle: bool = False,
    spec_cls: type[SlidingWindowSpec] = SlidingWindowSpec,
    num_blocks: int = 32,
) -> tuple[KVCacheManager, SimpleNamespace]:
    manager = make_manager(
        hybrid=False,
        num_blocks=num_blocks,
        enable_caching=enable_caching,
        use_eagle=use_eagle,
        spec_cls=spec_cls,
    )
    request = make_request("r", tokens(4, 6 * BLOCK_SIZE))
    mgr = manager.coordinator.single_type_managers[0]
    if enable_caching:
        mgr.allocate_new_blocks("r", 6 * BLOCK_SIZE, 6 * BLOCK_SIZE)
        mgr.num_cached_block["r"] = 6
    else:
        # Still exercise the manager hook directly with a block table.
        mgr.req_to_blocks["r"] = [
            mgr.block_pool.null_block for _ in range(6)
        ]
        mgr.num_cached_block["r"] = 6
    return manager, request


def test_no_leak_when_disabled_or_unsupported() -> None:
    # Feature off.
    set_feature("0")
    manager, request = _direct_tail_manager()
    mgr = manager.coordinator.single_type_managers[0]
    mgr.retain_for_next_turn(request, 0)
    assert all(b.block_hash is None for b in mgr.req_to_blocks["r"])
    assert len(manager.block_pool.cached_block_hash_to_block) == 0

    # Non-prefix-cacheable spec.
    set_feature("1")
    manager, request = _direct_tail_manager(spec_cls=NonCacheableSlidingWindowSpec)
    mgr = manager.coordinator.single_type_managers[0]
    mgr.retain_for_next_turn(request, 0)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0

    # EAGLE/MTP lookahead groups keep their own replay boundaries.
    manager, request = _direct_tail_manager(use_eagle=True)
    mgr = manager.coordinator.single_type_managers[0]
    mgr.use_eagle = True
    mgr.retain_for_next_turn(request, 0)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0

    # Dense retention (None) has nothing extra to retain.
    manager, request = _direct_tail_manager()
    mgr = manager.coordinator.single_type_managers[0]
    mgr.retain_for_next_turn(request, None)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0

    # Prefix caching disabled.
    manager, request = _direct_tail_manager(enable_caching=False)
    mgr = manager.coordinator.single_type_managers[0]
    assert mgr.enable_caching is False
    mgr.retain_for_next_turn(request, 0)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0

    # Null blocks in the tail are not cached.
    manager, request = _direct_tail_manager()
    mgr = manager.coordinator.single_type_managers[0]
    mgr.req_to_blocks["r"][-1] = mgr.block_pool.null_block
    mgr.retain_for_next_turn(request, 0)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0


def main() -> None:
    tests = [
        test_gate_default_and_next_turn_reuse,
        test_partial_prefix_hit_and_resend,
        test_abort_and_preemption,
        test_refresh_cached_blocks_ordering_and_guards,
        test_manager_refreshes_idle_checkpoints_before_eviction,
        test_multi_turn_shared_prefix_no_contamination,
        test_no_leak_when_disabled_or_unsupported,
    ]
    try:
        for test in tests:
            test()
            print(f"PASS {test.__name__}")
    finally:
        set_feature(None)


if __name__ == "__main__":
    main()
