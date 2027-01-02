# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for tools/launcher_monitor.py (no GPU, no vLLM runtime)."""

from __future__ import annotations

import http.server
import os
import pty
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import launcher_monitor as lm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "launcher_monitor.py"


def metric_text(
    prompt: float,
    generation: float,
    requests: float,
    prefill_computed: float | None = None,
) -> str:
    computed_lines = ""
    if prefill_computed is not None:
        computed_lines = f"""# HELP vllm:prefill_computed_tokens_total Live prefill tokens.
# TYPE vllm:prefill_computed_tokens_total counter
vllm:prefill_computed_tokens_total{{engine="0",model_name="Fake"}} {prefill_computed}
"""
    return f"""# HELP vllm:prompt_tokens_total Prompt tokens.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0",model_name="Fake"}} {prompt}
vllm:prompt_tokens_total{{engine="1",model_name="Fake"}} 0
{computed_lines}# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{{engine="0",model_name="Fake"}} {generation}
# TYPE vllm:request_success_total counter
vllm:request_success_total{{engine="0",model_name="Fake",finished_reason="stop"}} {requests}
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0",model_name="Fake"}} 2
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{engine="0",model_name="Fake"}} 1
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0",model_name="Fake"}} 0.42
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{{engine="0",model_name="Fake"}} 1000
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{{engine="0",model_name="Fake"}} 710
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{{engine="0",model_name="Fake"}} 640
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{{block_size="832",cache_dtype="float16",enable_prefix_caching="True",num_gpu_blocks="591",kv_cache_size_tokens="4096",kv_cache_max_concurrency="2.5",engine="0",model_name="Fake"}} 1
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_count{{engine="0",model_name="Fake"}} 2
vllm:time_to_first_token_seconds_sum{{engine="0",model_name="Fake"}} 0.25
# TYPE vllm:request_prompt_tokens histogram
vllm:request_prompt_tokens_count{{engine="0",model_name="Fake"}} 2
vllm:request_prompt_tokens_sum{{engine="0",model_name="Fake"}} 2000
"""


def synthetic_route(**overrides: object) -> lm.RouteView:
    now = time.time()
    route = lm.RouteView(
        name="Qwen3.8-27B-FP8",
        display_name="Qwen3.8-27B-FP8",
        status="live",
        pid=1234,
        port=8000,
        api_root="http://127.0.0.1:8000",
        layout="TP2 x PP1",
        mode="fast",
        profile="2x2080Ti/qwen27b.env",
        log_file="/tmp/vllm-Qwen3.8-27B-FP8-20261225.log",
        prefill=1234.5,
        decode=123.4,
        total=1357.9,
        req_rate=3.21,
        running=2,
        waiting=1,
        kv=42.3,
        prefix=71.2,
        kv_total=4096,
        max_model_len=16384,
        max_num_seqs=4,
        cache_blocks=591,
        cache_block_size=832,
        cache_dtype="float16",
        prefix_caching=True,
        kv_cache_max_concurrency=2.5,
        prefix_hits=710,
        prefix_queries=1000,
        cached_tokens=640,
        kv_used_tokens=1732.6,
        context_total_tokens=1732.6,
        slots=[
            lm.SlotView(1, True, 866.3, 16384, 617.2, 61.7),
            lm.SlotView(2, True, 866.3, 16384, 617.2, 61.7),
        ],
        ttft_ms=123.4,
        itl_ms=12.3,
        avg_prompt=1000.0,
        avg_gen=256.0,
        completed=1042,
        peak_prefill=1600.0,
        peak_decode=160.0,
        history=[
            lm.HistoryPoint(now - 60 + index, 600.0 + index * 5, 60.0 + index, 660.0 + index * 6)
            for index in range(60)
        ],
        recent=[
            lm.SpeedSample(now - 1, 1234.5, 123.4, 3.21, 2, 1, 42.3, 71.2),
            lm.SpeedSample(now - 2, 1180.2, 118.0, 3.0, 2, 1, 41.0, 70.0),
            lm.SpeedSample(now - 3, 1100.0, 112.0, 2.8, 1, 0, 39.5, 69.0),
        ],
        requests=[
            lm.RequestRecord(
                now - 0.5,
                time.strftime("%H:%M:%S", time.localtime(now - 0.5)),
                "stop",
                1,
                866,
                128,
                324.1,
                3859,
                176.4,
                549.0,
                22.4,
            ),
            lm.RequestRecord(
                now - 1.5,
                time.strftime("%H:%M:%S", time.localtime(now - 1.5)),
                "length",
                2,
                512,
                0,
                410.0,
                1024,
                120.5,
                300.0,
                8.2,
            ),
        ],
        request_totals=lm.RequestTotals(
            now - 3600,
            1042,
            866,
            128,
            19296,
            324.1,
            176.4,
            549.0,
            22.4,
        ),
    )
    for key, value in overrides.items():
        setattr(route, key, value)
    return route


class MetricsParsingTests(unittest.TestCase):
    def test_sums_counters_and_tracks_gauges_and_histograms(self):
        data = lm.parse_prometheus(metric_text(1000, 200, 10))
        self.assertTrue(data.has_vllm)
        self.assertTrue(data.has_throughput_stats)
        self.assertEqual(data.counter("vllm:prompt_tokens"), 1000)
        self.assertEqual(data.counter("vllm:generation_tokens"), 200)
        self.assertEqual(data.counter("vllm:request_success"), 10)
        self.assertEqual(data.gauge("vllm:num_requests_running"), 2)
        self.assertEqual(data.gauge("vllm:num_requests_waiting"), 1)
        self.assertAlmostEqual(data.gauge("vllm:kv_cache_usage_perc"), 0.42)
        self.assertAlmostEqual(data.hist_avg("vllm:time_to_first_token_seconds"), 0.125)
        self.assertAlmostEqual(data.hist_avg("vllm:request_prompt_tokens"), 1000)

    def test_gauge_uses_max_across_engines_and_ignores_non_vllm(self):
        text = """
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0"} 0.2
vllm:kv_cache_usage_perc{engine="1"} 0.7
# TYPE other_metric counter
other_metric 99
"""
        data = lm.parse_prometheus(text)
        self.assertAlmostEqual(data.gauge("vllm:kv_cache_usage_perc"), 0.7)
        self.assertNotIn("other_metric", data.counters)

    def test_counter_without_total_suffix_is_supported(self):
        data = lm.parse_prometheus(
            'vllm:prompt_tokens{engine="0"} 12\nvllm:generation_tokens{engine="0"} 4\n'
        )
        self.assertEqual(data.counter("vllm:prompt_tokens"), 12)
        self.assertEqual(data.counter("vllm:generation_tokens"), 4)


class RateTrackerTests(unittest.TestCase):
    def test_computes_rates_over_window_and_handles_reset(self):
        tracker = lm.RateTracker(window=1.0)
        self.assertEqual(tracker.update(0.0, {"vllm:prompt_tokens": 0.0}), {})
        rates = tracker.update(0.5, {"vllm:prompt_tokens": 100.0})
        self.assertAlmostEqual(rates["vllm:prompt_tokens"], 200.0)
        rates = tracker.update(1.0, {"vllm:prompt_tokens": 200.0})
        self.assertAlmostEqual(rates["vllm:prompt_tokens"], 200.0)
        rates = tracker.update(1.5, {"vllm:prompt_tokens": 250.0})
        self.assertAlmostEqual(rates["vllm:prompt_tokens"], 150.0)
        rates = tracker.update(2.0, {"vllm:prompt_tokens": 10.0})
        self.assertGreaterEqual(rates["vllm:prompt_tokens"], 0.0)
        tracker.reset()
        self.assertEqual(tracker.update(3.0, {"vllm:prompt_tokens": 1.0}), {})


class LogAndDiscoveryTests(unittest.TestCase):
    def test_parses_stats_line_and_cleans_log_prefix(self):
        line = (
            "(EngineCore pid=1) INFO 12-25 06:50:05 [loggers.py:70] "
            "Avg prompt throughput: 850.0 tokens/s, Avg generation throughput: 75.0 tokens/s, "
            "Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 35.0%, "
            "Prefix cache hit rate: 60.0%"
        )
        sample = lm.parse_log_stats_line(line, time.time())
        assert sample is not None
        self.assertEqual(sample.prefill, 850.0)
        self.assertEqual(sample.decode, 75.0)
        self.assertEqual(sample.total, 925.0)
        self.assertEqual(sample.running, 1)
        self.assertEqual(sample.kv, 35.0)
        self.assertEqual(sample.prefix, 60.0)
        self.assertEqual(sample.source, "log")
        cleaned = lm.clean_log_line(line)
        self.assertTrue(cleaned.startswith("Avg prompt throughput:"))

    def test_discovers_running_service_and_seeds_log_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pid_file = root / "vllm-Fake-Model.pid"
            pid_file.write_text(str(os.getpid()))
            stale_file = root / "vllm-stale.pid"
            stale_file.write_text("99999999")
            log_file = root / "vllm-Fake-Model-20261225-065000.log"
            log_file.write_text(
                "Served name: Fake-Model\n"
                "Model: /models/Fake-Model\n"
                "Profile: fake.env\n"
                "Mode: fast\n"
                "Parallel layout: TP2 x PP1\n"
                "Port: 8123\n"
                "============================================================\n"
                "(APIServer pid=1) INFO 12-25 06:50:01 [entry.py:139] "
                "Starting vLLM server on http://0.0.0.0:8123\n"
                "(EngineCore pid=2) INFO 12-25 06:50:05 [loggers.py:70] "
                "Avg prompt throughput: 850.0 tokens/s, Avg generation throughput: 75.0 tokens/s, "
                "Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 35.0%, "
                "Prefix cache hit rate: 60.0%\n"
            )
            state_file = root / "start-manager.state"
            state_file.write_text(
                f"LAST_PID_FILE='{pid_file}'\n"
                f"LAST_LOG_FILE='{log_file}'\n"
                "LAST_API_LOCAL='http://127.0.0.1:8123/v1'\n"
                "SERVED_NAME='Fake-Model'\n"
            )
            refs, state, stale = lm.discover_services(root, state_file)
            self.assertEqual(len(refs), 1)
            self.assertEqual(stale, 1)
            self.assertEqual(refs[0].name, "Fake-Model")
            self.assertEqual(refs[0].pid, os.getpid())
            self.assertEqual(refs[0].log_file, log_file)
            self.assertEqual(state["LAST_API_LOCAL"], "http://127.0.0.1:8123/v1")

            route = lm.RouteState(refs[0], state)
            self.assertEqual(route.display_name, "Fake-Model")
            self.assertEqual(route.port, 8123)
            self.assertEqual(route.api_root, "http://127.0.0.1:8123")
            self.assertTrue(route.startup_complete)
            self.assertEqual(route.kv_total, None)
            self.assertEqual(len(route.recent), 1)
            self.assertEqual(route.recent[0].prefill, 850.0)
            route.snap_display()
            view = route.view()
            self.assertAlmostEqual(view.prefill, 850.0)
            self.assertAlmostEqual(view.decode, 75.0)

    def test_state_file_uses_bash_quoted_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state"
            path.write_text(
                "GPU_DEVICES=0\\,1\n"
                "LAST_LOG_FILE=/tmp/a\\ b.log\n"
                "SERVED_NAME='Fake Model'\n"
            )
            state = lm.read_state_file(path)
            self.assertEqual(state["GPU_DEVICES"], "0,1")
            self.assertEqual(state["LAST_LOG_FILE"], "/tmp/a b.log")
            self.assertEqual(state["SERVED_NAME"], "Fake Model")


class RouteStateTests(unittest.TestCase):
    def make_route(self) -> lm.RouteState:
        ref = lm.ServiceRef(
            name="Fake",
            pid=os.getpid(),
            pid_file=Path("/tmp/vllm-Fake.pid"),
            log_file=None,
        )
        return lm.RouteState(ref, {})

    def test_metrics_rates_are_eased_into_view(self):
        route = self.make_route()
        first = lm.parse_prometheus(metric_text(1000, 200, 10))
        second = lm.parse_prometheus(metric_text(1100, 220, 12))
        route.apply_metrics(first, 100.0, 1000.0)
        route.apply_metrics(second, 101.0, 1001.0)
        self.assertAlmostEqual(route.targets["prefill"], 100.0)
        self.assertAlmostEqual(route.targets["decode"], 20.0)
        self.assertAlmostEqual(route.targets["total"], 120.0)
        self.assertAlmostEqual(route.targets["req"], 2.0)
        self.assertAlmostEqual(route.targets["kv"], 42.0)
        self.assertEqual(route.targets["running"], 2.0)
        self.assertAlmostEqual(route.targets["prefix"], 71.0)
        self.assertAlmostEqual(route.ttft_ms, 125.0)
        self.assertTrue(route.recent)
        self.assertEqual(route.recent[-1].source, "live")
        route.snap_display()
        view = route.view()
        self.assertAlmostEqual(view.prefill, 100.0)
        self.assertAlmostEqual(view.decode, 20.0)
        self.assertEqual(view.recent[0].prefill, 100.0)

    def test_live_sampling_follows_poll_interval(self):
        route = self.make_route()
        route.sample_interval = 0.5
        for index in range(4):
            data = lm.parse_prometheus(
                metric_text(
                    1000 + index * 100,
                    200 + index * 20,
                    10 + index,
                )
            )
            route.apply_metrics(
                data,
                100.0 + index * 0.5,
                1000.0 + index * 0.5,
            )
        # The first poll only seeds the rate tracker; every later 0.5s poll
        # contributes a history point and a recent sample.
        self.assertEqual(len(route.history), 3)
        self.assertEqual(len(route.recent), 3)
        self.assertAlmostEqual(route.history[-1].decode, 40.0)

    def test_ease_spans_poll_interval_instead_of_snapping(self):
        route = self.make_route()
        route.sample_interval = 0.5
        route.targets["decode"] = 100.0
        route.disp["decode"] = 0.0
        route.ease(0.1)
        first = route.disp["decode"]
        route.ease(0.1)
        second = route.disp["decode"]
        route.ease(0.3)
        third = route.disp["decode"]
        self.assertLess(0.0, first)
        self.assertLess(first, second)
        self.assertLess(second, third)
        self.assertGreater(third, 50.0)
        self.assertLess(third, 95.0)

    def test_transient_metrics_failure_keeps_live_state_until_repeated(self):
        route = self.make_route()
        controller = lm.MonitorController(
            Path("/tmp"), Path("/tmp/start-manager.state"), interval=0.5
        )
        first = lm.parse_prometheus(metric_text(1000, 200, 10))
        second = lm.parse_prometheus(metric_text(1100, 220, 12))
        controller._apply_fetch_locked(route, first, None, 100.0, 1000.0)
        controller._apply_fetch_locked(route, second, None, 100.5, 1000.5)
        self.assertEqual(route.status, "live")
        before_samples = len(route.rate_tracker.samples)
        before_decode = route.targets["decode"]
        controller._apply_fetch_locked(route, None, "timed out", 101.0, 1001.0)
        self.assertEqual(route.status, "live")
        self.assertEqual(route.fail_count, 1)
        self.assertEqual(len(route.rate_tracker.samples), before_samples)
        self.assertEqual(route.targets["decode"], before_decode)
        # A second consecutive failure falls back to the log stream and only
        # then clears the rolling-rate history.
        route.log_stream_seen = True
        controller._apply_fetch_locked(route, None, "timed out", 101.5, 1001.5)
        self.assertEqual(route.status, "log")
        self.assertEqual(route.fail_count, 2)
        self.assertEqual(len(route.rate_tracker.samples), 0)

    def test_live_prefill_uses_computed_token_counter_before_prompt_total_jumps(self):
        route = self.make_route()
        first = lm.parse_prometheus(
            metric_text(1000, 200, 10, prefill_computed=0)
        )
        second = lm.parse_prometheus(
            metric_text(2000, 200, 10, prefill_computed=300)
        )
        self.assertEqual(first.counter("vllm:prefill_computed_tokens"), 0.0)
        self.assertEqual(second.counter("vllm:prefill_computed_tokens"), 300.0)
        route.apply_metrics(first, 100.0, 1000.0)
        route.apply_metrics(second, 101.0, 1001.0)
        self.assertAlmostEqual(route.targets["prefill"], 300.0)
        route.snap_display()
        self.assertAlmostEqual(route.view().prefill, 300.0)

    def test_live_prefill_zero_metric_does_not_fall_back_to_prompt_tokens(self):
        route = self.make_route()
        first = lm.parse_prometheus(
            metric_text(1000, 200, 10, prefill_computed=0)
        )
        second = lm.parse_prometheus(
            metric_text(2000, 200, 10, prefill_computed=0)
        )
        route.apply_metrics(first, 100.0, 1000.0)
        route.apply_metrics(second, 101.0, 1001.0)
        self.assertEqual(route.targets["prefill"], 0.0)
        route.snap_display()
        self.assertEqual(route.view().prefill, 0.0)

    def test_cache_metadata_and_per_slot_context_are_exposed(self):
        route = lm.RouteState(
            lm.ServiceRef(
                name="Fake",
                pid=os.getpid(),
                pid_file=Path("/tmp/vllm-Fake.pid"),
                log_file=None,
            ),
            {
                "LAST_PID_FILE": "/tmp/vllm-Fake.pid",
                "MAX_MODEL_LEN": "16384",
                "MAX_NUM_SEQS": "4",
            },
        )
        route.apply_metrics(lm.parse_prometheus(metric_text(1000, 200, 10)), 100.0, 1000.0)
        route.apply_metrics(lm.parse_prometheus(metric_text(1100, 220, 12)), 101.0, 1001.0)
        route.snap_display()
        view = route.view()
        self.assertEqual(view.cache_blocks, 591)
        self.assertEqual(view.cache_block_size, 832)
        self.assertEqual(view.cache_dtype, "float16")
        self.assertTrue(view.prefix_caching)
        self.assertEqual(view.kv_total, 4096)
        self.assertEqual(view.max_model_len, 16384)
        self.assertEqual(view.max_num_seqs, 4)
        self.assertAlmostEqual(view.kv_cache_max_concurrency, 2.5)
        self.assertEqual(view.prefix_hits, 710)
        self.assertEqual(view.prefix_queries, 1000)
        self.assertEqual(view.cached_tokens, 640)
        self.assertAlmostEqual(view.kv_used_tokens, 4096 * 0.42)
        self.assertEqual(len(view.slots), 2)
        self.assertTrue(all(slot.active for slot in view.slots))
        self.assertAlmostEqual(sum(slot.context_tokens for slot in view.slots), 4096 * 0.42)
        self.assertAlmostEqual(sum(slot.prefill_tok_s for slot in view.slots), 100.0)
        self.assertAlmostEqual(sum(slot.decode_tok_s for slot in view.slots), 20.0)
        self.assertEqual(view.slots[0].max_context_tokens, 16384)

    def test_log_stream_fallback_updates_targets(self):
        route = self.make_route()
        route.status = "log"
        sample = lm.SpeedSample(
            when=time.time(),
            prefill=500.0,
            decode=50.0,
            running=1,
            waiting=0,
            kv=30.0,
            prefix=40.0,
            source="log",
        )
        route._ingest_log_sample(sample, 10.0, sample.when)
        route.snap_display()
        view = route.view()
        self.assertTrue(route.log_stream_seen)
        self.assertAlmostEqual(view.prefill, 500.0)
        self.assertAlmostEqual(view.decode, 50.0)
        self.assertTrue(view.recent)

    def test_request_deltas_reconstruct_request_rows_and_totals(self):
        route = self.make_route()
        first_text = f"""# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0"}} 1000
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{{engine="0"}} 500
# TYPE vllm:request_success_total counter
vllm:request_success_total{{engine="0",finished_reason="stop"}} 1
# TYPE vllm:request_success_created gauge
vllm:request_success_created{{engine="0",finished_reason="stop"}} 1700000000
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{{engine="0"}} 200
# TYPE vllm:request_prompt_tokens histogram
vllm:request_prompt_tokens_count{{engine="0"}} 1
vllm:request_prompt_tokens_sum{{engine="0"}} 1000
# TYPE vllm:request_generation_tokens histogram
vllm:request_generation_tokens_count{{engine="0"}} 1
vllm:request_generation_tokens_sum{{engine="0"}} 500
# TYPE vllm:request_prefill_kv_computed_tokens histogram
vllm:request_prefill_kv_computed_tokens_count{{engine="0"}} 1
vllm:request_prefill_kv_computed_tokens_sum{{engine="0"}} 800
# TYPE vllm:request_prefill_time_seconds histogram
vllm:request_prefill_time_seconds_count{{engine="0"}} 1
vllm:request_prefill_time_seconds_sum{{engine="0"}} 0.2
# TYPE vllm:request_decode_time_seconds histogram
vllm:request_decode_time_seconds_count{{engine="0"}} 1
vllm:request_decode_time_seconds_sum{{engine="0"}} 2.0
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_count{{engine="0"}} 1
vllm:e2e_request_latency_seconds_sum{{engine="0"}} 2.2
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_count{{engine="0"}} 1
vllm:time_to_first_token_seconds_sum{{engine="0"}} 0.2
"""
        route.apply_metrics(lm.parse_prometheus(first_text), 100.0, 1000.0)
        view = route.view()
        self.assertEqual(view.requests, [])
        totals = view.request_totals
        self.assertIsNotNone(totals)
        self.assertEqual(totals.requests, 1)
        self.assertEqual(totals.prompt_tokens, 1000)
        self.assertEqual(totals.reused_tokens, 200)
        self.assertEqual(totals.output_tokens, 500)
        self.assertAlmostEqual(totals.prefill_tok_s, 4000.0)
        self.assertAlmostEqual(totals.decode_tok_s, 250.0)

        second_text = f"""# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0"}} 1300
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{{engine="0"}} 800
# TYPE vllm:request_success_total counter
vllm:request_success_total{{engine="0",finished_reason="stop"}} 2
# TYPE vllm:request_success_created gauge
vllm:request_success_created{{engine="0",finished_reason="stop"}} 1700000000
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{{engine="0"}} 300
# TYPE vllm:request_prompt_tokens histogram
vllm:request_prompt_tokens_count{{engine="0"}} 2
vllm:request_prompt_tokens_sum{{engine="0"}} 1300
# TYPE vllm:request_generation_tokens histogram
vllm:request_generation_tokens_count{{engine="0"}} 2
vllm:request_generation_tokens_sum{{engine="0"}} 800
# TYPE vllm:request_prefill_kv_computed_tokens histogram
vllm:request_prefill_kv_computed_tokens_count{{engine="0"}} 2
vllm:request_prefill_kv_computed_tokens_sum{{engine="0"}} 1100
# TYPE vllm:request_prefill_time_seconds histogram
vllm:request_prefill_time_seconds_count{{engine="0"}} 2
vllm:request_prefill_time_seconds_sum{{engine="0"}} 0.5
# TYPE vllm:request_decode_time_seconds histogram
vllm:request_decode_time_seconds_count{{engine="0"}} 2
vllm:request_decode_time_seconds_sum{{engine="0"}} 4.0
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_count{{engine="0"}} 2
vllm:e2e_request_latency_seconds_sum{{engine="0"}} 4.5
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_count{{engine="0"}} 2
vllm:time_to_first_token_seconds_sum{{engine="0"}} 0.5
"""
        route.apply_metrics(lm.parse_prometheus(second_text), 101.0, 1001.0)
        view = route.view()
        self.assertEqual(len(view.requests), 1)
        record = view.requests[0]
        self.assertEqual(record.finish, "stop")
        self.assertEqual(record.count, 1)
        self.assertEqual(record.prompt_tokens, 300)
        self.assertEqual(record.reused_tokens, 100)
        self.assertEqual(record.output_tokens, 300)
        self.assertAlmostEqual(record.prefill_tok_s, 200 / 0.3)
        self.assertAlmostEqual(record.decode_tok_s, 150.0)
        self.assertAlmostEqual(record.ttft_ms, 300.0)
        self.assertAlmostEqual(record.took_s, 2.3)
        totals = view.request_totals
        self.assertEqual(totals.requests, 2)
        self.assertEqual(totals.prompt_tokens, 1300)
        self.assertEqual(totals.reused_tokens, 300)
        self.assertEqual(totals.output_tokens, 800)
        self.assertAlmostEqual(totals.prefill_tok_s, 1000 / 0.5)
        self.assertAlmostEqual(totals.decode_tok_s, 200.0)
        self.assertEqual(totals.since, 1700000000)
        self.assertEqual(totals.ttft_ms, 250.0)
        self.assertAlmostEqual(totals.took_s, 2.25)


class RenderTests(unittest.TestCase):
    def render(self, routes, width=104, height=30, **kwargs):
        options = dict(
            paused=False,
            help_open=False,
            log_dir=Path("/tmp/run-logs"),
            interval=0.5,
            glyphs=lm.Glyphs(),
            poll_count=2,
        )
        options.update(kwargs)
        lines = lm.render_dashboard(
            routes,
            0,
            width,
            height,
            kwargs.get("t", 1.2),
            time.time(),
            paused=options["paused"],
            help_open=options["help_open"],
            log_dir=options["log_dir"],
            interval=options["interval"],
            glyphs=options["glyphs"],
            poll_count=options["poll_count"],
        )
        return lines

    def test_live_dashboard_is_aligned_and_contains_metrics(self):
        route = synthetic_route()
        lines = self.render([route], 104, 30)
        self.assertEqual(len(lines), 30)
        self.assertTrue(all(lm.line_width(line) == 104 for line in lines))
        renderer = lm.StyleRenderer("none", lm.BG)
        text = "\n".join(renderer.render_line(line) for line in lines)
        self.assertNotIn("\x1b", text)
        for expected in (
            "VLLM 2080 Ti",
            "LIVE MONITOR",
            "THROUGHPUT",
            "RECENT REQUESTS",
            "Qwen3.8-27B-FP8",
            "123.4",
            "1,234.5",
            "42.3%",
            "71.2%",
            "TP2xPP1",
            "Done",
            "Max tok x2",
            "22.4s",
            "SINCE",
        ):
            self.assertIn(expected, text)
        self.assertIn("DECODE ↓", text)
        self.assertIn("PREFILL ↑", text)
        self.assertIn("peak ", text)
        self.assertTrue(any(ch in text for ch in "▂▃▄▅▆▇"))
        self.assertIn("Cache  cached 640 · hits 710/1.0k", text)
        self.assertIn("Slots 2/4", text)
        self.assertIn("591 blk · 832 tok · float16", text)
        self.assertIn("S1", text)
        self.assertIn("S2", text)
        self.assertIn("P617 D61.7", text)

    def test_waveform_helper_fills_rows_and_pads_left(self):
        rows = lm.waveform(
            [0.0, 50.0, 100.0],
            8,
            3,
            glyphs=lm.Glyphs(),
            start=lm.DECODE_COLOR,
            end=lm.ACCENT,
            peak=100.0,
        )
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(lm.line_width(row) == 8 for row in rows))
        plain = [
            lm.StyleRenderer("none", lm.BG).render_line(row) for row in rows
        ]
        self.assertEqual(plain[0][-1], "█")
        self.assertTrue(any(ch in "".join(plain) for ch in "▂▃▄▅▆▇"))

    def test_multi_route_strip_shows_each_route_speed(self):
        first = synthetic_route()
        second = synthetic_route(
            name="Muse-30B",
            display_name="Muse-30B",
            port=8001,
            prefill=640.0,
            decode=88.2,
            total=728.2,
            history=[],
            recent=[],
        )
        lines = self.render([first, second], 104, 28)
        text = "\n".join(lm.StyleRenderer("none", lm.BG).render_line(line) for line in lines)
        self.assertIn("Muse-30B", text)
        self.assertIn("TOTAL", text)
        self.assertIn("640", text)
        self.assertTrue(all(lm.line_width(line) == 104 for line in lines))

    def test_narrow_layout_and_help_and_empty_state(self):
        route = synthetic_route()
        narrow = self.render([route], 60, 20)
        self.assertEqual(len(narrow), 20)
        self.assertTrue(all(lm.line_width(line) == 60 for line in narrow))
        help_lines = self.render([route], 100, 26, help_open=True)
        help_text = "\n".join(
            lm.StyleRenderer("none", lm.BG).render_line(line) for line in help_lines
        )
        self.assertIn("LIVE MONITOR · KEYS", help_text)
        self.assertIn("LIVE_METRICS=1", help_text)
        empty = self.render([], 100, 26)
        empty_text = "\n".join(
            lm.StyleRenderer("none", lm.BG).render_line(line) for line in empty
        )
        self.assertIn("No managed service is running", empty_text)

    def test_status_panels_explain_disabled_stats_and_unreachable_endpoint(self):
        disabled = synthetic_route(
            status="stats-off",
            stats_disabled=True,
            prefill=0,
            decode=0,
            total=0,
            recent=[],
            history=[],
        )
        text = "\n".join(
            lm.StyleRenderer("none", lm.BG).render_line(line)
            for line in self.render([disabled], 100, 26)
        )
        self.assertIn("METRICS DISABLED", text)
        self.assertIn("LIVE_METRICS=1", text)

        unreachable = synthetic_route(
            status="unreachable",
            error="[Errno 111] Connection refused",
            prefill=0,
            decode=0,
            total=0,
            recent=[],
            history=[],
            log_tail="Starting vLLM server on http://0.0.0.0:8000",
        )
        text = "\n".join(
            lm.StyleRenderer("none", lm.BG).render_line(line)
            for line in self.render([unreachable], 100, 26)
        )
        self.assertIn("METRICS UNREACHABLE", text)
        self.assertIn("Connection refused", text)

    def test_color_renderer_emits_ansi_and_supports_ascii_glyphs(self):
        route = synthetic_route()
        lines = self.render([route], 100, 26)
        colored = lm.StyleRenderer("truecolor", lm.BG).render_line(lines[0])
        self.assertIn("\x1b[", colored)
        self.assertEqual(lm._xterm256("#2e3440"), 237)
        self.assertEqual(lm._xterm256("#1a1b26"), 234)
        fallback = lm.StyleRenderer("256", lm.BG).render_line(
            [("theme-background", lm.Style(bg="#2e3440"))]
        )
        self.assertIn("48;5;237", fallback)
        ascii_lines = self.render([route], 80, 24, glyphs=lm.Glyphs.ascii())
        ascii_text = "\n".join(
            lm.StyleRenderer("none", lm.BG).render_line(line) for line in ascii_lines
        )
        self.assertNotIn("╭", ascii_text)
        self.assertIn("+", ascii_text)


class FakeMetricsServer:
    def __init__(self, responder):
        self.responder = responder
        self.requests = 0

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.requests += 1
                body, status = outer.responder(self.path, outer.requests)
                self.send_response(status)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))

            def log_message(self, *_args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def prepare_service(
    root: Path,
    port: int,
    *,
    name: str = "Fake-Model",
    extra_log: str = "",
    header_extra: str = "",
) -> tuple[Path, Path]:
    pid_file = root / f"vllm-{name}.pid"
    pid_file.write_text(str(os.getpid()))
    log_file = root / f"vllm-{name}-20261225-065000.log"
    log_file.write_text(
        f"Served name: {name}\n"
        "Model: /models/Fake-Model\n"
        "Profile: fake.env\n"
        "Mode: fast\n"
        "Parallel layout: TP2 x PP1\n"
        f"{header_extra}"
        f"Port: {port}\n"
        "============================================================\n"
        "(APIServer pid=1) INFO 12-25 06:50:01 [entry.py:139] "
        f"Starting vLLM server on http://0.0.0.0:{port}\n"
        f"{extra_log}"
    )
    state_file = root / "start-manager.state"
    state_file.write_text(
        f"LAST_PID_FILE='{pid_file}'\n"
        f"LAST_LOG_FILE='{log_file}'\n"
        f"LAST_API_LOCAL='http://127.0.0.1:{port}/v1'\n"
        f"SERVED_NAME='{name}'\n"
    )
    return log_file, state_file


class IntegrationTests(unittest.TestCase):
    def run_once(self, root: Path, state_file: Path, width: int = 104, height: int = 28):
        result = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--log-dir",
                str(root),
                "--state-file",
                str(state_file),
                "--once",
                "--plain",
                "--width",
                str(width),
                "--height",
                str(height),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            env={**os.environ, "NO_COLOR": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        return result.stdout

    def test_once_snapshot_reads_live_metrics(self):
        def respond(path: str, request_count: int) -> tuple[str, int]:
            if path != "/metrics":
                return "not found", 404
            # The second poll sees a counter delta, so a rate is available.
            prompt = 1000.0 + request_count * 120.0
            generation = 200.0 + request_count * 12.0
            requests = 10.0 + request_count * 2.0
            return metric_text(prompt, generation, requests), 200

        with tempfile.TemporaryDirectory() as directory, FakeMetricsServer(respond) as server:
            root = Path(directory)
            _log, state = prepare_service(root, server.port)
            output = self.run_once(root, state)
            self.assertIn("Fake-Model", output)
            self.assertIn("LIVE", output)
            self.assertIn("THROUGHPUT", output)
            self.assertIn("RECENT REQUESTS", output)
            self.assertRegex(output, r"prefill [1-9][0-9,.]* tok/s")
            self.assertGreaterEqual(server.requests, 2)

    def test_once_snapshot_reports_disabled_stats(self):
        def respond(_path: str, _count: int) -> tuple[str, int]:
            return "# TYPE go_goroutines gauge\ngo_goroutines 12\n", 200

        with tempfile.TemporaryDirectory() as directory, FakeMetricsServer(respond) as server:
            root = Path(directory)
            _log, state = prepare_service(
                root,
                server.port,
                header_extra="Command: vllm --disable-log-stats\n",
            )
            output = self.run_once(root, state)
            self.assertIn("METRICS OFF", output)
            self.assertIn("LIVE_METRICS=1", output)

    def test_once_snapshot_falls_back_to_existing_log(self):
        def respond(_path: str, _count: int) -> tuple[str, int]:
            return "metrics unavailable", 503

        with tempfile.TemporaryDirectory() as directory, FakeMetricsServer(respond) as server:
            root = Path(directory)
            _, state = prepare_service(
                root,
                server.port,
                extra_log=(
                    "Avg prompt throughput: 850.0 tokens/s, "
                    "Avg generation throughput: 75.0 tokens/s, "
                    "Running: 1 reqs, Waiting: 0 reqs, "
                    "GPU KV cache usage: 10.0%, Prefix cache hit rate: 0.0%\n"
                ),
            )
            output = self.run_once(root, state)
            self.assertIn("LOG STREAM", output)
            self.assertNotIn("UNREACHABLE", output)

    def test_once_snapshot_reports_unreachable_metrics(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _log, state = prepare_service(root, dead_port)
            output = self.run_once(root, state)
            self.assertIn("UNREACHABLE", output)
            self.assertIn("Connection refused", output)

    @unittest.skipUnless(os.name == "posix", "PTY test needs POSIX")
    def test_interactive_loop_quits_cleanly_and_restores_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            master, slave = pty.openpty()
            env = os.environ.copy()
            env.update(
                {
                    "TERM": "xterm-256color",
                    "COLORTERM": "truecolor",
                    "COLUMNS": "100",
                    "LINES": "26",
                }
            )
            env.pop("NO_COLOR", None)
            process = subprocess.Popen(
                [sys.executable, str(TOOL), "--log-dir", str(root)],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
                close_fds=True,
            )
            os.close(slave)
            output = bytearray()

            def drain(duration: float) -> None:
                end = time.time() + duration
                while time.time() < end:
                    ready, _, _ = select.select([master], [], [], 0.05)
                    if not ready:
                        continue
                    try:
                        output.extend(os.read(master, 65536))
                    except OSError:
                        return

            try:
                drain(0.8)
                os.write(master, b"q")
                drain(0.5)
                try:
                    code = process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait()
                drain(0.1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                os.close(master)
            self.assertEqual(code, 0)
            self.assertIn(b"\x1b[?1049h", output)
            self.assertIn(b"\x1b[?1049l", output)
            self.assertIn(b"\x1b[?25h", output)
            self.assertNotIn(b"Traceback", output)
            self.assertIn(b"No managed service is running", output)


if __name__ == "__main__":
    unittest.main()
