#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python checks for the disk prefix cache scope policy helper."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "docker" / "sm75" / "runtime" / "shared" / "prefix_cache_scope.py"

spec = importlib.util.spec_from_file_location("prefix_cache_scope", HELPER)
assert spec is not None and spec.loader is not None
scope_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scope_mod)

PrefixCacheScope = scope_mod.PrefixCacheScope
PrefixScopeHistory = scope_mod.PrefixScopeHistory
parse_prefix_cache_scope = scope_mod.parse_prefix_cache_scope
select_prefix_scope_tokens = scope_mod.select_prefix_scope_tokens


def test_parse_prefix_cache_scope() -> None:
    assert parse_prefix_cache_scope("full") == PrefixCacheScope()
    assert parse_prefix_cache_scope("all") == PrefixCacheScope()
    assert parse_prefix_cache_scope("") == PrefixCacheScope()

    auto = parse_prefix_cache_scope("auto")
    assert (auto.mode, auto.auto_window, auto.ratio, auto.min_tokens) == (
        "auto",
        30,
        0.75,
        512,
    )
    assert parse_prefix_cache_scope("auto:7").auto_window == 7
    assert parse_prefix_cache_scope(
        "auto:12", ratio=80, min_tokens=1024, default_window=5
    ) == PrefixCacheScope(
        mode="auto", ratio=0.8, auto_window=12, min_tokens=1024
    )

    fixed = parse_prefix_cache_scope("fixed:2048")
    assert (fixed.mode, fixed.fixed_tokens) == ("fixed", 2048)
    assert parse_prefix_cache_scope("4096").fixed_tokens == 4096

    ratio = parse_prefix_cache_scope("ratio:0.5")
    assert (ratio.mode, ratio.ratio) == ("ratio", 0.5)
    assert parse_prefix_cache_scope("ratio:80").ratio == 0.8
    assert parse_prefix_cache_scope("ratio:80%").ratio == 0.8
    assert parse_prefix_cache_scope("ratio:100%").ratio == 1.0
    assert parse_prefix_cache_scope("ratio:1").ratio == 1.0
    assert parse_prefix_cache_scope("ratio:1.5").ratio == 0.015
    assert parse_prefix_cache_scope("full", ratio=25).ratio == 0.25
    assert parse_prefix_cache_scope("full", ratio=1.5).ratio == 0.015
    assert parse_prefix_cache_scope("auto:1").auto_window == 1
    assert parse_prefix_cache_scope("auto:64").auto_window == 64

    for invalid in (
        "auto:0",
        "auto:65",
        "auto:x",
        "fixed:0",
        "fixed:-1",
        "ratio:0",
        "ratio:0%",
        "ratio:150",
        "ratio:150%",
        "ratio:nan",
        "ratio:inf",
        "nonsense",
        "0",
    ):
        try:
            parse_prefix_cache_scope(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {invalid!r}")
    for invalid_ratio in (0, -0.1, 101):
        try:
            parse_prefix_cache_scope("auto", ratio=invalid_ratio)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for ratio={invalid_ratio!r}")


def test_select_fixed_and_ratio_alignment() -> None:
    fixed = parse_prefix_cache_scope("fixed:1000")
    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=4096,
        block_hashes=[1, 2, 3],
        tokens_per_hash=16,
        alignment_tokens=16,
        history=None,
    ) == 992

    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=4096,
        block_hashes=[1, 2, 3],
        tokens_per_hash=16,
        alignment_tokens=None,
        history=None,
    ) == 992

    # An alignment that is not a multiple of the hash stride is raised to
    # their least common multiple, so both chunk boundaries stay intact.
    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=4096,
        block_hashes=[1, 2, 3],
        tokens_per_hash=16,
        alignment_tokens=24,
        history=None,
    ) == 960

    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=10,
        block_hashes=[],
        tokens_per_hash=16,
        alignment_tokens=16,
        history=None,
    ) == 0
    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=0,
        block_hashes=[],
        tokens_per_hash=16,
        alignment_tokens=16,
        history=None,
    ) == 0
    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=4096,
        block_hashes=[],
        tokens_per_hash=16,
        alignment_tokens=16,
        history=None,
    ) == 992

    ratio_full = parse_prefix_cache_scope("ratio:1")
    assert select_prefix_scope_tokens(
        ratio_full,
        prompt_tokens=4100,
        block_hashes=[],
        tokens_per_hash=16,
        alignment_tokens=64,
        history=None,
    ) == 4096

    ratio = parse_prefix_cache_scope("ratio:0.75")
    assert select_prefix_scope_tokens(
        ratio,
        prompt_tokens=4096,
        block_hashes=[1, 2, 3],
        tokens_per_hash=16,
        alignment_tokens=64,
        history=None,
    ) == 3072

    full = parse_prefix_cache_scope("full")
    assert select_prefix_scope_tokens(
        full,
        prompt_tokens=4096,
        block_hashes=[1, 2, 3],
        tokens_per_hash=16,
        alignment_tokens=64,
        history=None,
    ) == 4096

    assert select_prefix_scope_tokens(
        fixed,
        prompt_tokens=4096,
        block_hashes=[],
        tokens_per_hash=16,
        alignment_tokens=None,
        history=None,
    ) == 992


def test_auto_uses_shared_prefix_and_falls_back_to_ratio() -> None:
    history = PrefixScopeHistory()
    policy = parse_prefix_cache_scope("auto", ratio=0.75, min_tokens=512)
    current = list(range(1, 65))  # 64 blocks * 64 tokens = 4096 tokens

    # No history: fall back to 75% of the prompt.
    assert select_prefix_scope_tokens(
        policy,
        prompt_tokens=4096,
        block_hashes=current,
        tokens_per_hash=64,
        alignment_tokens=64,
        history=history,
    ) == 3072

    # A 3072-token shared prefix (48 blocks) is above min_tokens.
    history.add(list(range(1, 49)) + [1000, 1001, 1002, 1003])
    assert select_prefix_scope_tokens(
        policy,
        prompt_tokens=4096,
        block_hashes=current,
        tokens_per_hash=64,
        alignment_tokens=64,
        history=history,
    ) == 3072

    # A shorter 768-token shared prefix selects only the shared boundary.
    short_history = PrefixScopeHistory()
    short_history.add([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] + [2000] * 4)
    assert select_prefix_scope_tokens(
        policy,
        prompt_tokens=4096,
        block_hashes=current,
        tokens_per_hash=64,
        alignment_tokens=64,
        history=short_history,
    ) == 768

    # The most recent matching request is the LCP source, and the window
    # only inspects the newest entries.
    history2 = PrefixScopeHistory()
    history2.add([1, 2] + [3000] * 6)
    history2.add([1, 2, 3, 4] + [4000] * 4)
    policy_window1 = parse_prefix_cache_scope(
        "auto:1", ratio=0.75, min_tokens=128
    )
    assert select_prefix_scope_tokens(
        policy_window1,
        prompt_tokens=4096,
        block_hashes=list(range(1, 17)),
        tokens_per_hash=64,
        alignment_tokens=64,
        history=history2,
    ) == 256
    assert history2.best_lcp_blocks(list(range(1, 17)), 30) == 4

    # Shared prefixes below min_tokens fall back to ratio.
    policy_min = parse_prefix_cache_scope(
        "auto", ratio=0.5, min_tokens=512
    )
    history3 = PrefixScopeHistory()
    history3.add([1, 2, 3] + [5000] * 5)
    assert select_prefix_scope_tokens(
        policy_min,
        prompt_tokens=4096,
        block_hashes=list(range(1, 17)),
        tokens_per_hash=64,
        alignment_tokens=64,
        history=history3,
    ) == 2048

    # Short prompts clamp to prompt_tokens and align down.
    assert select_prefix_scope_tokens(
        policy_min,
        prompt_tokens=100,
        block_hashes=[1],
        tokens_per_hash=16,
        alignment_tokens=16,
        history=None,
    ) == 48

    # Shared prefixes exactly at min_tokens use the shared boundary; shared
    # prefixes one block shorter fall back to the ratio.
    exact_history = PrefixScopeHistory()
    exact_history.add([1, 2, 3, 4, 5, 6, 7, 8] + [6000] * 8)
    policy_exact = parse_prefix_cache_scope(
        "auto", ratio=0.25, min_tokens=512
    )
    assert select_prefix_scope_tokens(
        policy_exact,
        prompt_tokens=4096,
        block_hashes=list(range(1, 17)),
        tokens_per_hash=64,
        alignment_tokens=64,
        history=exact_history,
    ) == 512
    below_history = PrefixScopeHistory()
    below_history.add([1, 2, 3, 4, 5, 6, 7] + [7000] * 9)
    assert select_prefix_scope_tokens(
        policy_exact,
        prompt_tokens=4096,
        block_hashes=list(range(1, 17)),
        tokens_per_hash=64,
        alignment_tokens=64,
        history=below_history,
    ) == 1024

    # The selection never consumes the current prompt into history and the
    # history is isolated per instance and never mutates on lookup.
    assert len(history._recent) == 1
    assert len(exact_history._recent) == 1
    assert exact_history.best_lcp_blocks(list(range(1, 17)), 30) == 8
    assert exact_history.best_lcp_blocks(list(range(1, 17)), 30) == 8

    # Property checks across short prompts, ratios, and alignments.
    for prompt in (0, 1, 16, 17, 63, 64, 100, 511, 512, 513, 4096):
        for scope in ("full", "auto", "fixed:1", "fixed:512", "ratio:0.5", "ratio:1"):
            for alignment in (None, 1, 16, 24, 64):
                selected = select_prefix_scope_tokens(
                    parse_prefix_cache_scope(scope),
                    prompt_tokens=prompt,
                    block_hashes=current,
                    tokens_per_hash=16,
                    alignment_tokens=alignment,
                    history=None,
                )
                assert 0 <= selected <= prompt
                expected_alignment = (
                    16 if alignment is None else math.lcm(alignment, 16)
                )
                if scope != "full":
                    assert selected % expected_alignment == 0


def test_history_is_bounded() -> None:
    history = PrefixScopeHistory(maxlen=3)
    for marker in range(5):
        history.add([marker])
    assert history.best_lcp_blocks([0], 10) == 0
    assert history.best_lcp_blocks([1], 10) == 0
    assert history.best_lcp_blocks([2], 10) == 1
    assert history.best_lcp_blocks([4], 10) == 1
    assert history.best_lcp_blocks([], 10) == 0


if __name__ == "__main__":
    test_parse_prefix_cache_scope()
    test_select_fixed_and_ratio_alignment()
    test_auto_uses_shared_prefix_and_falls_back_to_ratio()
    test_history_is_bounded()
    print("prefix_cache_scope_ok")
