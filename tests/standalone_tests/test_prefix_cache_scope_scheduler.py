#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks for the patched offloading scheduler prefix-scope integration.

Run inside the built vLLM image after applying
docker/sm75/patches/shared/0023-disk-prefix-cache-scope.patch and installing
docker/sm75/runtime/shared/prefix_cache_scope.py into vLLM's package tree.
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler
from vllm.v1.kv_offload.prefix_cache_scope import (
    PrefixScopeHistory,
    parse_prefix_cache_scope,
)


class _Events:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def on_new_request(self, req_context, request, groups) -> None:
        self.seen.append(request.request_id)


class _Manager:
    def __init__(self) -> None:
        self.fail = False

    def on_new_request(self, req_context):
        if self.fail:
            raise RuntimeError("manager rejected request")
        return SimpleNamespace()


def _make_request(request_id: str, prompt_tokens: int, hashes, params=None):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt_tokens,
        block_hashes=hashes,
        kv_transfer_params=params,
        kv_hints=[],
    )


class PrefixScopeSchedulerTest(unittest.TestCase):
    def _make_self(self, scope: str, *, tokens_per_hash: int = 64):
        config = scheduler.SchedulerOffloadConfig(
            kv_group_configs=(),
            blocks_per_chunk=1,
            tokens_per_hash=tokens_per_hash,
            num_workers=1,
            offload_prompt_only=False,
            supports_partial_tail=False,
            alignment_tokens=tokens_per_hash,
            prefix_cache_scope=parse_prefix_cache_scope(
                scope, ratio=0.75, min_tokens=512
            ),
        )
        fake = SimpleNamespace(
            config=config,
            manager=_Manager(),
            _req_status={},
            _prefix_scope_history=PrefixScopeHistory(),
            _events_tracker=_Events(),
            _manager_locked=contextlib.nullcontext,
        )
        fake._apply_prefix_cache_scope = (
            lambda status: scheduler.OffloadingConnectorScheduler
            ._apply_prefix_cache_scope(fake, status)
        )
        return fake

    def test_fixed_scope_caps_offload_and_preserves_user_caps(self):
        patched = self._make_self("fixed:1000", tokens_per_hash=16)
        req = _make_request(
            "fixed",
            4096,
            list(range(1, 257)),
            params={"max_offload_tokens": 900, "max_load_tokens": 100},
        )
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, req)
        status = patched._req_status["fixed"]
        self.assertEqual(status.prefix_cache_scope_tokens, 992)
        self.assertEqual(status.max_offload_tokens, 900)
        self.assertEqual(status.max_load_tokens, 100)
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)
        self.assertEqual(patched._events_tracker.seen, ["fixed"])

    def test_auto_scope_records_history_only_after_success(self):
        patched = self._make_self("auto")
        first = _make_request(
            "first", 4096, [hash(index) for index in range(1, 65)]
        )
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, first)
        self.assertEqual(
            patched._req_status["first"].prefix_cache_scope_tokens, 3072
        )
        self.assertEqual(len(patched._prefix_scope_history._recent), 1)

        patched.manager.fail = True
        failed = _make_request(
            "failed", 4096, [hash(index) for index in range(1, 65)]
        )
        with self.assertRaises(RuntimeError):
            scheduler.OffloadingConnectorScheduler.on_new_request(patched, failed)
        self.assertNotIn("failed", patched._req_status)
        self.assertEqual(len(patched._prefix_scope_history._recent), 1)
        self.assertEqual(patched._events_tracker.seen, ["first"])

        patched.manager.fail = False
        second = _make_request(
            "second",
            4096,
            [hash(index) for index in range(1, 13)]
            + [hash(1000 + index) for index in range(52)],
        )
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, second)
        # 12 shared blocks * 64 tokens = 768, above min_tokens=512.
        self.assertEqual(
            patched._req_status["second"].prefix_cache_scope_tokens, 768
        )
        self.assertEqual(len(patched._prefix_scope_history._recent), 2)

    def test_full_scope_leaves_upstream_limits_untouched(self):
        patched = self._make_self("full")
        req = _make_request("full", 4096, list(range(1, 65)))
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, req)
        status = patched._req_status["full"]
        self.assertIsNone(status.prefix_cache_scope_tokens)
        self.assertIsNone(status.max_offload_tokens)
        self.assertIsNone(status.max_load_tokens)
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)


if __name__ == "__main__":
    unittest.main()
