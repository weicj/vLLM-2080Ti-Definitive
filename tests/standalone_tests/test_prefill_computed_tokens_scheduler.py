#!/usr/bin/env python3
"""Scheduler unit checks for the live prefill-computed-token metric.

Run inside an image built with
``docker/sm75/patches/shared/0021-prefill-computed-tokens-metric.patch``.
The metric counts prompt tokens scheduled for prefill compute in each engine
step; cached prompt tokens and decode tokens are excluded, and prompt tokens
recomputed after preemption are counted again.
"""

import unittest
from types import SimpleNamespace

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.metrics.stats import SchedulerStats


def _request(prompt_tokens: int, computed_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=computed_tokens,
    )


class PrefillComputedTokenCounterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scheduler = Scheduler.__new__(Scheduler)
        self.scheduler.requests = {}

    def count(self, scheduled: dict[str, int]) -> int:
        return self.scheduler._count_scheduled_prefill_tokens(scheduled)

    def test_chunked_prefill_and_decode_step(self) -> None:
        request = _request(prompt_tokens=10, computed_tokens=0)
        self.scheduler.requests["req"] = request

        self.assertEqual(self.count({"req": 4}), 4)
        request.num_computed_tokens = 4
        self.assertEqual(self.count({"req": 6}), 6)

        # A decode-only step has no prompt tokens left to compute.
        request.num_computed_tokens = 10
        self.assertEqual(self.count({"req": 1}), 0)

    def test_prefix_cache_hit_is_excluded(self) -> None:
        request = _request(prompt_tokens=10, computed_tokens=7)
        self.scheduler.requests["req"] = request

        # Only the uncached tail is scheduled for prefill compute.
        self.assertEqual(self.count({"req": 3}), 3)
        # Decode/speculative tokens scheduled alongside a prompt tail are not
        # credited as prompt prefill compute.
        self.assertEqual(self.count({"req": 8}), 3)

    def test_multiple_requests_and_unknown_ids(self) -> None:
        self.scheduler.requests["prefill"] = _request(10, 2)
        self.scheduler.requests["decode"] = _request(5, 5)
        self.scheduler.requests["partial"] = _request(3, 1)

        self.assertEqual(
            self.count(
                {
                    "prefill": 4,
                    "decode": 1,
                    "partial": 10,
                    "missing": 8,
                    "negative": -2,
                }
            ),
            4 + 0 + 2,
        )

    def test_preemption_recompute_is_counted_again(self) -> None:
        request = _request(prompt_tokens=10, computed_tokens=10)
        self.scheduler.requests["req"] = request
        self.assertEqual(self.count({"req": 1}), 0)

        # Preemption resets progress; the recomputed prompt is scheduled and
        # counted again in chunks.
        request.num_computed_tokens = 0
        self.assertEqual(self.count({"req": 10}), 10)
        request.num_computed_tokens = 4
        self.assertEqual(self.count({"req": 6}), 6)

    def test_metric_fields_default_to_zero(self) -> None:
        self.assertEqual(SchedulerStats().num_prefill_computed_tokens, 0)
        self.assertEqual(
            SchedulerStats(num_prefill_computed_tokens=5)
            .num_prefill_computed_tokens,
            5,
        )
        self.assertEqual(
            SchedulerOutput.make_empty().num_prefill_computed_tokens, 0
        )


if __name__ == "__main__":
    unittest.main()
