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
            _jobs={},
            _block_id_to_pending_jobs={},
            _prefix_scope_history=PrefixScopeHistory(),
            _events_tracker=_Events(),
            _manager_locked=contextlib.nullcontext,
        )
        fake._apply_prefix_cache_scope = (
            lambda status: scheduler.OffloadingConnectorScheduler
            ._apply_prefix_cache_scope(fake, status)
        )
        fake._maybe_record_prefix_scope_history = (
            lambda status: scheduler.OffloadingConnectorScheduler
            ._maybe_record_prefix_scope_history(fake, status)
        )
        fake._maybe_observe_lookup_async_delay = lambda status: None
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

    def test_auto_scope_records_history_only_after_success_and_prefill(self):
        patched = self._make_self("auto")
        first = _make_request(
            "first", 4096, [hash(index) for index in range(1, 65)]
        )
        first.num_computed_tokens = 0
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, first)
        first_status = patched._req_status["first"]
        self.assertEqual(first_status.prefix_cache_scope_tokens, 3072)
        # Admission alone must not enter the comparison history.
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)
        # Aborted/unprefilled requests still do not enter.
        patched._maybe_record_prefix_scope_history(first_status)
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)
        # Completing the prompt prefill records the request once.
        first.num_computed_tokens = first.num_prompt_tokens
        first.num_tokens = first.num_prompt_tokens
        first.num_in_flight_tokens = 0
        scheduler.OffloadingConnectorScheduler.request_finished(patched, first)
        scheduler.OffloadingConnectorScheduler.request_finished(patched, first)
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
        second.num_computed_tokens = 0
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, second)
        # 12 shared blocks * 64 tokens = 768, above min_tokens=512.
        self.assertEqual(
            patched._req_status["second"].prefix_cache_scope_tokens, 768
        )
        self.assertEqual(len(patched._prefix_scope_history._recent), 1)

    def test_scope_cap_rounds_to_group_chunk_in_lookup(self):
        patched = self._make_self("fixed:96", tokens_per_hash=64)
        group = SimpleNamespace(
            tokens_per_chunk=64,
            sliding_window_size_in_chunks=None,
            is_eagle_group=False,
        )
        patched.config = patched.config._replace(kv_group_configs=(group,))
        patched._sliding_window_groups = ()
        patched._mamba_align_size = None
        patched._full_attention_groups = (0,)
        patched._lookup_groups = (0,)
        patched._chunks_being_loaded = set()
        patched._maximal_prefix_lookup = lambda keys, *args: len(keys)
        status = SimpleNamespace(
            num_locally_computed_tokens=0,
            max_load_tokens=None,
            prefix_cache_scope_tokens=96,
            req=SimpleNamespace(
                request_id="lookup",
                num_tokens=128,
                block_hashes=list(range(8)),
            ),
            req_context=SimpleNamespace(),
            group_states=[
                SimpleNamespace(offload_keys=list(range(8)), lookup_hit_end_chunk_idx=0)
            ],
        )
        hit_tokens, _ = scheduler.OffloadingConnectorScheduler._lookup_complete_chunks(
            patched, status
        )
        self.assertEqual(hit_tokens, 64)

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
