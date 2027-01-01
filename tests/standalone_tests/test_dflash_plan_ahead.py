#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for the cached plan-ahead schedules. Needs one GPU.

Run in the built vLLM environment:

    python3 tests/standalone_tests/test_dflash_plan_ahead.py

A fake planner writes the page count into each schedule, so a reused slot that
another plan of the same step still needs is detected.
"""

import random
from types import SimpleNamespace

import torch

from vllm.v1.attention.backends import flashinfer as fi


def main() -> None:
    builder = next(
        cls
        for cls in vars(fi).values()
        if isinstance(cls, type) and "_pages_plan" in vars(cls)
    )
    calls = []

    def plan(_float, device, pinned, _qo, indptr, *_args):
        calls.append(int(indptr[1]))
        pinned.view(torch.int32)[0] = int(indptr[1])
        device.copy_(pinned, non_blocking=True)
        return [1, 2, 3]

    def wrapper():
        return SimpleNamespace(
            _cached_module=SimpleNamespace(plan=plan),
            _float_workspace_buffer=None,
            _plan_info=[1, 2, 3],
        )

    me = SimpleNamespace(
        device=torch.device("cuda"),
        page_size=16,
        num_qo_heads=16,
        num_kv_heads=1,
        head_dim=128,
        window_left=-1,
        decode_fixed_split_size=-1,
        disable_split_kv=True,
    )

    def step(w, counts):
        plans = [builder._pages_plan(me, w, 8, n) for n in counts]
        got = [int(p.view(torch.int32)[0]) for p in plans]
        assert got == list(counts), (got, list(counts))

    # The oldest plan is needed again next to one that is not cached yet.
    w = wrapper()
    step(w, [500])
    for n in range(1000, 1000 + fi._PLAN_AHEAD_SLOTS - 1):
        step(w, [n])
    step(w, [500, 501])

    # Chats of different lengths taking turns.
    rng = random.Random(0)
    w = wrapper()
    for _ in range(3000):
        low = rng.choice([10, 500, 2000]) + rng.randrange(20)
        step(w, range(low, low + rng.randint(1, 3)))
    assert len(w._pages_plans) <= fi._PLAN_AHEAD_SLOTS

    # Cached plans are reused; a different layout falls back and frees its slot.
    calls.clear()
    w = wrapper()
    step(w, [7, 8])
    step(w, [7, 8])
    assert calls == [7, 8]
    w._plan_info = [9, 9, 9]
    free = len(w._pages_slots)
    assert builder._pages_plan(me, w, 8, 9) is None
    assert len(w._pages_slots) == free and 9 not in w._pages_plans
    print("DFlash plan-ahead standalone checks passed")


if __name__ == "__main__":
    main()
