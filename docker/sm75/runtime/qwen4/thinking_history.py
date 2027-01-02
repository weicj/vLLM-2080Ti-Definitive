# SPDX-License-Identifier: Apache-2.0
"""Optional history filtering for the fork's native Qwen4 chat renderer."""

from collections.abc import Mapping
from typing import TypeVar, cast

_Message = TypeVar("_Message", bound=Mapping[str, object])
_FIELDS = ("reasoning", "reasoning_content")


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            part["text"]
            for part in value
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _repetitive(text: str) -> bool:
    """Look for short loops dominating the field, even with a normal ending."""
    size = len(text)
    if size < 512:
        return False
    # Fixed probes bound the work on large inputs. Count only non-overlapping
    # blocks of eight exact copies, ignoring pure whitespace and separators.
    for start in (0, size // 4, size // 2, 3 * size // 4):
        for width in range(1, min(64, (size - start) // 8) + 1):
            unit = text[start : start + width]
            block = unit * 8
            if (
                text.startswith(block, start)
                and any(c.isalnum() for c in unit)
                and text.count(block) * len(block) * 2 >= size
            ):
                return True
    return False


def filter_thinking_history(messages: list[_Message], policy: str) -> list[_Message]:
    """Filter explicit assistant reasoning without mutating the caller's history."""
    if policy == "native":
        return messages
    if policy not in ("off", "last", "adaptive"):
        raise ValueError(f"Invalid QWEN4_THINKING_HISTORY: {policy!r}")

    result = messages.copy()
    kept_last = False
    for index in reversed(range(len(messages))):
        message = messages[index]
        if message.get("role") != "assistant" or not any(
            key in message for key in _FIELDS
        ):
            continue
        if (
            policy == "last"
            and not kept_last
            and any(_text(message.get(key)).strip() for key in _FIELDS)
        ):
            kept_last = True
            continue
        if policy == "adaptive" and not any(
            _repetitive(_text(message.get(key))) for key in _FIELDS
        ):
            continue
        # Remove both aliases so the parser cannot fall back to the other one.
        result[index] = cast(
            _Message, {k: v for k, v in message.items() if k not in _FIELDS}
        )
    return result
