"""Offline checks for the synthetic Qwen4 tool-turn probe."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import probe_qwen4_repetition as probe


def event(delta, **fields):
    payload = {"choices": [{"delta": delta, **fields}]}
    return b"data: " + json.dumps(payload).encode() + b"\n"


def call(**fields):
    return {"tool_calls": [{"index": 0, "function": fields}]}


DONE = b"data: [DONE]\n"


class ProbeTests(unittest.TestCase):
    def test_stream(self):
        text = "Hmm. " * 20
        lines = [
            event({"reasoning_content": text[:7]}),
            event({"reasoning": text[7:]}),
            event(call(name="write", arguments='{"text":"D-')),
            event(call(arguments='825 June"}'), finish_reason="tool_calls"),
            b'data: {"choices":[],"usage":{"completion_tokens":44,"prompt_tokens_details":{"cached_tokens":128}}}',
            DONE,
        ]
        row = probe.summarize(lines, 0)
        self.assertEqual(row["hmm"], 20)
        self.assertEqual(row["reasoning_chars"], 100)
        self.assertEqual(row["suffix50_count"], 2)
        self.assertEqual(row["cached_tokens"], 128)
        self.assertEqual(row["completion_tokens"], 44)
        self.assertTrue(row["expected_write"])
        self.assertFalse(probe.summarize(lines, 1)["expected_write"])
        self.assertFalse(probe.summarize(lines[:-1], 0)["expected_write"])
        for private in ("Hmm", "June", "D-825"):
            self.assertNotIn(private, json.dumps(row))

    def test_reject_incomplete_or_ambiguous_calls(self):
        good = '{"text":"D-825 June"}'
        for args, finish, stop in (
            (good, "repetition", "repetition_detected"),
            (good, "tool_calls", "repetition_detected"),
            (good, "length", None),
            (good[:-1], "tool_calls", None),
            ('{"text":"D-825 June D-905 Kai"}', "tool_calls", None),
        ):
            lines = [
                event(
                    call(name="write", arguments=args),
                    finish_reason=finish,
                    stop_reason=stop,
                ),
                DONE,
            ]
            self.assertFalse(probe.summarize(lines, 0)["expected_write"])
        with self.assertRaises(RuntimeError):
            probe.summarize([b'data: {"error":"failure"}'], 0)

    def test_repeated_history_and_extra_search(self):
        messages = probe.history("Amber", 175)
        turns = [m for m in messages if m["role"] == "assistant"]
        self.assertEqual(len(turns), 4)
        self.assertEqual(turns[-1]["reasoning"].count("Hmm"), 175)
        self.assertEqual(sum(len(m["tool_calls"]) for m in turns), 7)
        lines = [
            event(
                call(name="grep", arguments='{"query":"Amber"}'),
                finish_reason="tool_calls",
            ),
            DONE,
        ]
        row = probe.summarize(lines, 0)
        self.assertEqual(row["grep_calls"], 1)
        self.assertFalse(row["expected_write"])

    def test_timeout_keeps_partial_counts(self):
        def lost_stream():
            yield event({"reasoning": "Hmm. Hmm."})
            raise TimeoutError()

        row = probe.summarize(probe.stream_lines(lost_stream()), 0)
        self.assertEqual(row["hmm"], 2)
        self.assertIsNone(row["finish_reason"])
        self.assertFalse(probe.valid_run(row))
        self.assertFalse(row["expected_write"])

    def test_control_and_replay(self):
        requests = []

        def respond(request, timeout):
            body = json.loads(request.data)
            requests.append(body)
            guarded = "repetition_detection" in body
            finish, stop, count = (
                ("repetition", "repetition_detected", 24)
                if guarded
                else ("length", None, 128)
            )
            usage = {"choices": [], "usage": {"completion_tokens": count}}
            return io.BytesIO(
                event({}, finish_reason=finish, stop_reason=stop)
                + b"data: "
                + json.dumps(usage).encode()
                + b"\n"
                + DONE
            )

        args = [
            "--model",
            "test",
            "--concurrency",
            "1",
            "--max-tokens",
            "128",
            "--force-token-id",
            "42",
        ]
        with patch.object(probe, "urlopen", respond), redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main(args), 0)
        self.assertEqual(len(requests), 8)
        self.assertEqual(requests[:2], requests[2:4])
        self.assertEqual(requests[4:6], requests[6:])
        self.assertNotEqual(requests[0]["cache_salt"], requests[4]["cache_salt"])
        self.assertNotIn("repetition_detection", requests[0])
        self.assertEqual(requests[4]["repetition_detection"], probe.GUARD)
        self.assertEqual(requests[4]["allowed_token_ids"], [42])
        self.assertEqual(requests[0]["messages"], requests[4]["messages"])
        self.assertEqual(len(requests[0]["messages"][-5]["tool_calls"]), 4)

    def test_missing_guard_is_an_error_in_positive_control(self):
        row = {
            "done": True,
            "finish_reason": "length",
            "stop_reason": None,
            "completion_tokens": 128,
        }
        with (
            patch.object(probe, "run", return_value=row),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                probe.main(
                    ["--model", "m", "--max-tokens", "128", "--force-token-id", "42"]
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
