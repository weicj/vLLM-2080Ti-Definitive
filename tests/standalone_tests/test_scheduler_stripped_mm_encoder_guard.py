# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for issue #346 scheduler-side missing MM encoder guard.

When a prefix-cache hit covers a multimodal placeholder span,
``NewRequestData.from_request`` strips that item's payload from the
worker-bound copy via ``strip_covered_mm_data``. If a later step schedules a
local encode for that stripped input and neither the local encoder cache nor
the EC connector covers it, the worker raises ``Encoder cache miss`` and kills
EngineCore. The scheduler must fail only the offending request instead.
"""

from types import SimpleNamespace

from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.sched.scheduler import Scheduler


class _FakeEncoderCacheManager:
    def __init__(self, *, cached: bool = False, can_allocate: bool = True):
        self.cached = cached
        self.can_allocate_result = can_allocate

    def get_cached_num_encoder_embeds(self, request, input_id):
        return None

    def check_and_update_cache(self, request, input_id):
        return self.cached

    def can_allocate(
        self,
        request,
        input_id,
        encoder_compute_budget,
        num_embeds_to_schedule,
    ):
        return self.can_allocate_result


class _FakeECConnector:
    def has_cache_item(self, mm_hash):
        return True


def _feature(identifier: str = "mm-stripped"):
    return SimpleNamespace(
        identifier=identifier,
        modality="image",
        mm_position=PlaceholderRange(offset=0, length=4),
        data=None,
    )


def _request(req_id: str, feature):
    return SimpleNamespace(
        request_id=req_id,
        has_encoder_inputs=True,
        mm_features=[feature],
        get_num_encoder_embeds=lambda input_id: 4,
    )


def _scheduler(*, stripped, cache_manager, ec_connector=None):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.is_encoder_decoder = False
    scheduler.scheduler_config = SimpleNamespace(disable_chunked_mm_input=False)
    scheduler.encoder_cache_manager = cache_manager
    scheduler.ec_connector = ec_connector
    scheduler._worker_stripped_mm_inputs = stripped
    scheduler.encoder_cache_mismatch_reqs = set()
    return scheduler


def _schedule(scheduler, request):
    return Scheduler._try_schedule_encoder_inputs(
        scheduler,
        request,
        num_computed_tokens=0,
        num_new_tokens=4,
        encoder_compute_budget=4096,
        shift_computed_tokens=0,
    )


def test_stripped_mm_input_is_rejected_before_local_encode():
    request = _request("mm-stripped", _feature())
    scheduler = _scheduler(
        stripped={request.request_id: {0}},
        cache_manager=_FakeEncoderCacheManager(),
    )
    result = _schedule(scheduler, request)
    assert result == ([], 0, 4096, [], [])
    assert request.request_id in scheduler.encoder_cache_mismatch_reqs


def test_present_mm_payload_still_schedules_local_encode():
    request = _request("mm-present", _feature("mm-present"))
    scheduler = _scheduler(
        stripped={},
        cache_manager=_FakeEncoderCacheManager(),
    )
    result = _schedule(scheduler, request)
    assert result == ([0], 4, 4096 - 4, [], [])
    assert not scheduler.encoder_cache_mismatch_reqs


def test_cached_or_connector_covered_stripped_input_is_not_rejected():
    request = _request("mm-cached", _feature())
    scheduler = _scheduler(
        stripped={request.request_id: {0}},
        cache_manager=_FakeEncoderCacheManager(cached=True),
    )
    assert _schedule(scheduler, request) == ([], 4, 4096, [], [])
    assert not scheduler.encoder_cache_mismatch_reqs

    request = _request("mm-ec", _feature())
    scheduler = _scheduler(
        stripped={request.request_id: {0}},
        cache_manager=_FakeEncoderCacheManager(),
        ec_connector=_FakeECConnector(),
    )
    assert _schedule(scheduler, request) == ([], 4, 4096, [0], [])
    assert not scheduler.encoder_cache_mismatch_reqs


if __name__ == "__main__":
    test_stripped_mm_input_is_rejected_before_local_encode()
    test_present_mm_payload_still_schedules_local_encode()
    test_cached_or_connector_covered_stripped_input_is_not_rejected()
