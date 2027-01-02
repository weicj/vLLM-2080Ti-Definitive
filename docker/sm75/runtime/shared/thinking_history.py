# SPDX-License-Identifier: Apache-2.0
"""Filter explicit assistant reasoning before model-specific chat rendering."""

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


def _dominant_run(text: str, start: int, unit: str) -> bool:
    """Check one bounded periodic run without repeated whole-field counting."""
    width = len(unit)
    if not width:
        return False
    left = right = start
    # The start may be inside a cycle. Extend at most one field in each
    # direction and compare against the phase of the candidate unit.
    while left and text[left - 1] == unit[(left - 1 - start) % width]:
        left -= 1
    while right < len(text) and text[right] == unit[(right - start) % width]:
        right += 1
    return right - left >= (len(text) + 1) // 2


def _repetitive(text: str) -> bool:
    """Detect short exact loops dominating an explicit reasoning field."""
    size = len(text)
    if size < 512:
        return False
    # Find one period per bounded probe from a 128-character window, then
    # extend that candidate once. This keeps long fields linear in their size.
    for start in (0, size // 4, size // 2, 3 * size // 4):
        window = text[start : start + 128]
        for width in range(1, min(64, len(window) // 2) + 1):
            if window[width:] != window[:-width]:
                continue
            unit = window[:width]
            if any(c.isalnum() for c in unit) and _dominant_run(text, start, unit):
                return True
            break
    return False

def filter_thinking_history(messages: list[_Message], policy: str) -> list[_Message]:
    """Filter explicit assistant reasoning without mutating the caller's history."""
    if policy == "native":
        return messages
    if policy not in ("off", "last", "adaptive"):
        raise ValueError(f"Invalid THINKING_HISTORY: {policy!r}")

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
