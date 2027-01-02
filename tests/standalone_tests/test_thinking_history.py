# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for shared chat history handling."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docker/sm75/runtime/shared"))
from thinking_history import filter_thinking_history

LOOP = "Hmm — hmm, hmm. " * 43 + "Search the next section."


class ThinkingHistoryTests(unittest.TestCase):
    def setUp(self):
        self.messages = [
            {"role": "system", "content": "Find the decision."},
            {"role": "user", "content": LOOP},
            {
                "role": "assistant",
                "reasoning": "Check the signed record.",
                "content": "<think>literal content</think>",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "grep", "arguments": '{"q":"ID"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": LOOP},
            {
                "role": "assistant",
                "reasoning_content": LOOP,
                "reasoning": LOOP,
                "content": "Found it.",
            },
            {"role": "user", "content": "Confirm."},
            {"role": "assistant", "reasoning": "  ", "content": "Yes."},
        ]

    def test_native_identity(self):
        self.assertIs(filter_thinking_history(self.messages, "native"), self.messages)

    def test_off_preserves_payload_and_does_not_mutate(self):
        original = deepcopy(self.messages)
        expected = deepcopy(self.messages)
        del expected[2]["reasoning"], expected[6]["reasoning"]
        del expected[4]["reasoning_content"], expected[4]["reasoning"]
        self.assertEqual(filter_thinking_history(self.messages, "off"), expected)
        self.assertEqual(self.messages, original)

    def test_last_skips_empty_turns_and_keeps_latest_even_if_repetitive(self):
        del self.messages[4]["reasoning"]
        result = filter_thinking_history(self.messages, "last")
        self.assertNotIn("reasoning", result[2])
        self.assertEqual(result[4]["reasoning_content"], LOOP)
        self.messages[4]["reasoning_content"] = None
        self.assertEqual(
            filter_thinking_history(self.messages, "last")[2], self.messages[2]
        )

    def test_adaptive_removes_only_dominated_fields(self):
        expected = deepcopy(self.messages)
        del expected[4]["reasoning_content"], expected[4]["reasoning"]
        self.assertEqual(filter_thinking_history(self.messages, "adaptive"), expected)
        for text in [
            "h" * 511,
            "-" * 1024,
            "".join(f'{{"id": {n}, "answer": "pending"}}' for n in range(100)),
            LOOP + str(list(range(500))),
        ]:
            with self.subTest(length=len(text)):
                msg = [{"role": "assistant", "reasoning": text}]
                self.assertEqual(filter_thinking_history(msg, "adaptive"), msg)

    def test_adaptive_threshold_and_text_parts(self):
        for text in ["h" * 512, "先查资料。" * 150, "short preamble. " + LOOP]:
            parts = [{"type": "text", "text": text}]
            msg = [{"role": "assistant", "reasoning_content": parts}]
            self.assertEqual(
                filter_thinking_history(msg, "adaptive"), [{"role": "assistant"}]
            )

    def test_adaptive_unaligned_runs_and_bounded_scan(self):
        unit = "alpha-42/"
        repeated = unit * 90
        for offset in (0, 1, 41, 127):
            field = "prefix " * offset + repeated + " suffix"
            msg = [{"role": "assistant", "reasoning": field}]
            result = filter_thinking_history(msg, "adaptive")
            self.assertEqual(result, [{"role": "assistant"}])
        for text in [("alpha-42/" * 7) + "." * 100, "a" * 511]:
            msg = [{"role": "assistant", "reasoning": text}]
            self.assertEqual(filter_thinking_history(msg, "adaptive"), msg)

    def test_invalid_policy(self):
        with self.assertRaisesRegex(ValueError, "THINKING_HISTORY"):
            filter_thinking_history([], "unknown")


if __name__ == "__main__":
    unittest.main()
