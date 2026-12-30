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

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec
from vllm.v1.kv_offload.prefix_cache_scope import (
    PrefixScopeHistory,
    parse_prefix_cache_scope,
)
from vllm.v1.request import RequestStatus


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
        first.status = RequestStatus.FINISHED_STOPPED
        first.num_computed_tokens = 0
        scheduler.OffloadingConnectorScheduler.on_new_request(patched, first)
        first_status = patched._req_status["first"]
        self.assertEqual(first_status.prefix_cache_scope_tokens, 3072)
        # Admission alone must not enter the comparison history.
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)
        # Unprefilled requests still do not enter.
        patched._maybe_record_prefix_scope_history(first_status)
        self.assertEqual(len(patched._prefix_scope_history._recent), 0)
        # Completing the prompt prefill records the request once.
        first.num_computed_tokens = first.num_prompt_tokens
        first.num_tokens = first.num_prompt_tokens
        first.num_in_flight_tokens = 0
        scheduler.OffloadingConnectorScheduler.request_finished(patched, first)
        scheduler.OffloadingConnectorScheduler.request_finished(patched, first)
        self.assertEqual(len(patched._prefix_scope_history._recent), 1)

        # Aborted, failed, and ignored requests that completed their prompt
        # prefill must not pollute the auto comparison history.
        for index, status in enumerate(
            (
                RequestStatus.FINISHED_ABORTED,
                RequestStatus.FINISHED_ERROR,
                RequestStatus.FINISHED_IGNORED,
            )
        ):
            bad = _make_request(
                f"bad-{index}",
                4096,
                [hash(5000 + index * 100 + token) for token in range(1, 65)],
            )
            bad.status = status
            bad.num_computed_tokens = bad.num_prompt_tokens
            bad.num_tokens = bad.num_prompt_tokens
            bad.num_in_flight_tokens = 0
            scheduler.OffloadingConnectorScheduler.on_new_request(patched, bad)
            scheduler.OffloadingConnectorScheduler.request_finished(patched, bad)
            self.assertEqual(len(patched._prefix_scope_history._recent), 1)
        self.assertEqual(
            patched._events_tracker.seen,
            ["first", "bad-0", "bad-1", "bad-2"],
        )

        patched.manager.fail = True
        failed = _make_request(
            "failed", 4096, [hash(index) for index in range(1, 65)]
        )
        with self.assertRaises(RuntimeError):
            scheduler.OffloadingConnectorScheduler.on_new_request(patched, failed)
        self.assertNotIn("failed", patched._req_status)
        self.assertEqual(len(patched._prefix_scope_history._recent), 1)
        self.assertEqual(
            patched._events_tracker.seen, ["first", "bad-0", "bad-1", "bad-2"]
        )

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


class _NoSparseMask:
    @classmethod
    def reachable_block_mask(cls, **kwargs):
        return None


class _StoreEvents:
    def __init__(self) -> None:
        self.stored: list[tuple[int, int, object]] = []

    def record_store(self, req, group_config, chunk_idx, key) -> None:
        self.stored.append((group_config.group_idx, chunk_idx, key))

    def record_lookup(self, *args, **kwargs) -> None:
        pass


class _ScopeManager:
    def __init__(self) -> None:
        self.stored: set[object] = set()

    def prepare_store(self, keys, req_context):
        return SimpleNamespace(keys_to_store=list(keys), store_spec=None)

    def lookup(self, key, req_context):
        if key in self.stored:
            return scheduler.LookupResult.HIT
        return scheduler.LookupResult.MISS


def _make_scope_scheduler(
    scope: str,
    *,
    eagle: bool = False,
    eagle_full: bool = False,
    alignment: int = 64,
    tokens_per_hash: int = 64,
    window_tokens: int = 2048,
):
    swa_spec = SlidingWindowSpec(
        block_size=tokens_per_hash,
        dcp_sharded=False,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float16,
        sliding_window=window_tokens,
    )
    full_group = scheduler.GroupOffloadConfig(
        group_idx=0,
        tokens_per_block=tokens_per_hash,
        tokens_per_chunk=tokens_per_hash,
        hashes_per_chunk=1,
        kv_event_group_spec=SimpleNamespace(),
        sliding_window_size_in_chunks=None,
        kv_cache_spec=SimpleNamespace(),
        manager_cls=_NoSparseMask,
        is_eagle_group=eagle_full,
    )
    swa_group = scheduler.GroupOffloadConfig(
        group_idx=1,
        tokens_per_block=tokens_per_hash,
        tokens_per_chunk=tokens_per_hash,
        hashes_per_chunk=1,
        kv_event_group_spec=SimpleNamespace(),
        sliding_window_size_in_chunks=window_tokens // tokens_per_hash,
        kv_cache_spec=swa_spec,
        manager_cls=SlidingWindowManager,
        is_eagle_group=eagle,
    )
    config = scheduler.SchedulerOffloadConfig(
        kv_group_configs=(full_group, swa_group),
        blocks_per_chunk=1,
        tokens_per_hash=tokens_per_hash,
        num_workers=1,
        offload_prompt_only=False,
        supports_partial_tail=False,
        alignment_tokens=alignment,
        retention_interval=0,
        prefix_cache_scope=parse_prefix_cache_scope(scope),
    )
    patched = object.__new__(scheduler.OffloadingConnectorScheduler)
    patched.config = config
    patched.manager = _ScopeManager()
    patched._events_tracker = _StoreEvents()
    patched._connector_stats = SimpleNamespace(increase_counter=lambda *a: None)
    patched._jobs = {}
    patched._job_counter = 0
    patched._block_id_to_pending_jobs = {}
    patched._current_batch_allocated_block_ids = set()
    patched._current_batch_jobs_to_flush = set()
    patched._prefix_scope_history = PrefixScopeHistory()
    patched.use_lookahead_block_hashes = False
    patched._full_attention_groups = (0,)
    patched._sliding_window_groups = (1,)
    patched._lookup_groups = (0, 1)
    patched._mamba_align_size = None
    patched._partial_tail_block_size = 0
    patched._eagle_proof_margins = {}
    patched._cow_source_groups = frozenset()
    patched._chunks_being_loaded = set()
    patched._req_status = {}
    return patched


def _make_scope_request(
    request_id: str,
    prompt_tokens: int,
    hashes,
    *,
    finished: bool,
    computed: int,
):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt_tokens,
        num_tokens=prompt_tokens,
        num_computed_tokens=computed,
        block_hashes=list(hashes),
        kv_transfer_params=None,
        shared_prefix_boundary=0,
        status=None,
        is_finished=lambda: finished,
    )


def _make_scope_status(patched, req, *, apply_scope: bool):
    ctx = SimpleNamespace(
        set_offload_key_position=lambda *args: None,
        set_state=lambda *args: None,
    )
    status = scheduler.RequestOffloadState(
        config=patched.config,
        req=req,
        req_context=ctx,
        offloading_context=SimpleNamespace(),
    )
    if apply_scope:
        patched._apply_prefix_cache_scope(status)
    blocks_per_chunk = patched.config.blocks_per_chunk
    for group_config, group_state in zip(
        patched.config.kv_group_configs, status.group_states
    ):
        n_chunks = req.num_prompt_tokens // group_config.tokens_per_chunk
        keys = []
        for chunk in range(n_chunks):
            hash_idx = (chunk + 1) * group_config.hashes_per_chunk - 1
            block_hash = req.block_hashes[hash_idx]
            if not isinstance(block_hash, (bytes, bytearray)):
                block_hash = str(block_hash).encode()
            keys.append(
                scheduler.make_offload_key(
                    bytes(block_hash), group_config.group_idx
                )
            )
        group_state.offload_keys = keys
        group_state.block_ids = [
            group_config.group_idx * 100000 + index + 1
            for index in range(n_chunks * blocks_per_chunk)
        ]
    return status


class PrefixScopeSparseStoreTest(unittest.TestCase):
    """Regression tests for retention_interval=0 SWA stores at the scope cap.

    With the default retention interval (0), sliding-window groups only store
    the tail at reachable boundaries. The scope cap must be pinned as one of
    those boundaries; otherwise a fixed/ratio/auto lookup at the stored scope
    boundary finds zero contiguous SWA chunks and returns a full miss.
    """

    def _store_then_restart_lookup(
        self,
        patched,
        *,
        prompt_tokens: int,
        store_hashes,
        lookup_hashes=None,
    ):
        req = _make_scope_request(
            "store",
            prompt_tokens,
            store_hashes,
            finished=True,
            computed=prompt_tokens,
        )
        status = _make_scope_status(patched, req, apply_scope=True)
        patched._req_status[req.request_id] = status
        scheduled = SimpleNamespace(
            num_scheduled_tokens={}, finished_req_ids=[req.request_id]
        )
        self.assertTrue(patched._build_store_jobs(scheduled))
        swa_stored = [
            key
            for group_idx, _, key in patched._events_tracker.stored
            if group_idx == 1
        ]
        self.assertTrue(swa_stored, "SWA group stored no chunks at the scope cap")
        patched.manager.stored = {
            key for _, _, key in patched._events_tracker.stored
        }

        # Simulate a restart: fresh engine, GPU cache, and auto history.
        patched._prefix_scope_history = PrefixScopeHistory()
        lookup_req = _make_scope_request(
            "lookup",
            prompt_tokens,
            store_hashes if lookup_hashes is None else lookup_hashes,
            finished=False,
            computed=0,
        )
        restart = _make_scope_status(patched, lookup_req, apply_scope=True)
        return restart, status

    def test_fixed_scope_at_store_boundary_hits_after_restart(self):
        patched = _make_scope_scheduler("fixed:32768", alignment=64)
        restart, status = self._store_then_restart_lookup(
            patched,
            prompt_tokens=64000,
            store_hashes=range(1, 1001),
        )
        self.assertEqual(status.prefix_cache_scope_tokens, 32768)
        hit, full_boundary = patched._lookup_complete_chunks(restart)
        self.assertEqual(hit, 32768)
        self.assertEqual(full_boundary, 32768)

    def test_fixed_scope_non_chunk_aligned_uses_aligned_boundary(self):
        patched = _make_scope_scheduler("fixed:1000", alignment=256)
        restart, status = self._store_then_restart_lookup(
            patched,
            prompt_tokens=64000,
            store_hashes=range(1, 1001),
        )
        self.assertEqual(status.prefix_cache_scope_tokens, 768)
        hit, _ = patched._lookup_complete_chunks(restart)
        self.assertEqual(hit, 768)

    def test_ratio_scope_at_store_boundary_hits_after_restart(self):
        patched = _make_scope_scheduler("ratio:0.5", alignment=256)
        restart, status = self._store_then_restart_lookup(
            patched,
            prompt_tokens=64000,
            store_hashes=range(1, 1001),
        )
        self.assertEqual(status.prefix_cache_scope_tokens, 32000)
        hit, _ = patched._lookup_complete_chunks(restart)
        self.assertEqual(hit, 32000)

    def test_auto_shared_boundary_then_restart_ratio_fallback(self):
        patched = _make_scope_scheduler("auto", alignment=64)
        shared_hashes = list(range(1, 1001))
        previous_hashes = list(range(1, 513)) + list(range(9000, 9488))
        patched._prefix_scope_history.add(previous_hashes)
        restart, status = self._store_then_restart_lookup(
            patched,
            prompt_tokens=64000,
            store_hashes=shared_hashes,
            lookup_hashes=list(range(1, 513)) + list(range(5000, 5488)),
        )
        self.assertEqual(status.prefix_cache_scope_tokens, 32768)
        # Fresh engine history falls back to ratio 0.75 (48000 tokens) while
        # the stored SWA tail is at the learned 32768-token boundary.
        self.assertEqual(restart.prefix_cache_scope_tokens, 48000)
        hit, _ = patched._lookup_complete_chunks(restart)
        self.assertEqual(hit, 32768)

    def test_legacy_eagle_scope_verifies_next_token_without_stale_reuse(self):
        tokens_per_hash = 64
        prompt_tokens = 4096
        n_chunks = prompt_tokens // tokens_per_hash
        shared = [f"shared-{index}".encode() for index in range(n_chunks)]

        def lookup_hashes(diverge_chunk: int | None):
            if diverge_chunk is None:
                return shared
            return [
                (
                    shared[index]
                    if index < diverge_chunk
                    else f"diverged-{index}".encode()
                )
                for index in range(n_chunks)
            ]

        def run(eagle: bool, eagle_full: bool, diverge_chunk: int | None):
            patched = _make_scope_scheduler(
                "fixed:1024",
                eagle=eagle,
                eagle_full=eagle_full,
                alignment=tokens_per_hash,
                window_tokens=256,
            )
            restart, status = self._store_then_restart_lookup(
                patched,
                prompt_tokens=prompt_tokens,
                store_hashes=shared,
                lookup_hashes=lookup_hashes(diverge_chunk),
            )
            self.assertEqual(status.prefix_cache_scope_tokens, 1024)
            hit, _ = patched._lookup_complete_chunks(restart)
            return hit

        # Identical prompt: legacy EAGLE conservatively drops the boundary
        # chunk because the next-chunk proof is not stored past the cap.
        for eagle, eagle_full in ((True, False), (False, True), (True, True)):
            with self.subTest(eagle=eagle, eagle_full=eagle_full):
                self.assertEqual(run(eagle, eagle_full, None), 960)
                # A difference after the 1024-token cap cannot stale-reuse
                # the 960-token prefix.
                self.assertEqual(run(eagle, eagle_full, 16), 960)
                # Diverging at the 960-token hit boundary's next-chunk proof
                # must drop the unverified tail to 896.
                self.assertEqual(run(eagle, eagle_full, 15), 896)
                # Diverging earlier inside the retained tail remains a safe
                # miss (or shorter prefix), never a stale hit at 960.
                self.assertLessEqual(run(eagle, eagle_full, 14), 832)

    def test_legacy_eagle_non_chunk_aligned_scope_is_aligned_and_hits(self):
        patched = _make_scope_scheduler(
            "fixed:1000", eagle=True, alignment=64, window_tokens=256
        )
        restart, status = self._store_then_restart_lookup(
            patched,
            prompt_tokens=4096,
            store_hashes=range(1, 65),
        )
        self.assertEqual(status.prefix_cache_scope_tokens, 960)
        hit, _ = patched._lookup_complete_chunks(restart)
        # One conservative EAGLE alignment unit below the selected 960 cap.
        self.assertEqual(hit, 896)


if __name__ == "__main__":
    unittest.main()
