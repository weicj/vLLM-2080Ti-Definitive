# SPDX-License-Identifier: Apache-2.0
"""Prefix scope selection for the vLLM disk KV offload connector.

The filesystem tier keys each KV chunk by its content-addressed block-hash
chain, so matching prompt prefixes already share cache entries independent of
their tails. This policy controls how much of each prompt is persisted and
looked up:

* ``full``: cache the full prompt prefix (upstream behavior).
* ``fixed:N`` (or plain ``N``): cache the first N prompt tokens.
* ``ratio:R``: cache the first R fraction of the prompt.
* ``auto`` / ``auto:W``: compare the current prompt against the last W
  completed prompt prefills and cache their longest common token prefix.
  When no shared prefix reaching ``min_tokens`` is found, fall back to
  ``ratio:R``.

``auto`` mirrors the scoped-prefix idea from Lucebox PR #364 for vLLM's
per-block disk cache: agent requests keep a large stable system prompt and a
dynamic tail, so caching the shared boundary avoids writing the changing tail
while making the stable prefix reusable after a restart or GPU eviction. It is
opt-in because capping the stored suffix can delay multi-turn cache coverage;
``full`` remains the default.
"""

import math
from collections import deque
from dataclasses import dataclass

DEFAULT_AUTO_WINDOW = 30
DEFAULT_RATIO = 0.75
DEFAULT_MIN_TOKENS = 512
MAX_RECENT_PROMPTS = 64


@dataclass(frozen=True)
class PrefixCacheScope:
    mode: str = "full"
    fixed_tokens: int = 0
    ratio: float = DEFAULT_RATIO
    auto_window: int = DEFAULT_AUTO_WINDOW
    min_tokens: int = DEFAULT_MIN_TOKENS

    def describe(self) -> str:
        if self.mode == "fixed":
            return f"fixed:{self.fixed_tokens}"
        if self.mode == "ratio":
            return f"ratio:{self.ratio:.4g}"
        if self.mode == "auto":
            return (
                f"auto:{self.auto_window}"
                f"(fallback ratio={self.ratio:.4g}, min_tokens={self.min_tokens})"
            )
        return "full"


def _parse_ratio(raw: str) -> float:
    text = raw.strip().lower()
    if text.endswith("%"):
        value = float(text[:-1]) / 100.0
    else:
        value = float(text)
        # Bare values above 1 are the legacy percentage form, e.g. "80".
        # "ratio:1.5" therefore means 1.5%, matching the documented
        # ratio:<percent> form rather than rejecting a valid percentage.
        if value > 1.0:
            value /= 100.0
    return value


def parse_prefix_cache_scope(
    value: object,
    *,
    ratio: float = DEFAULT_RATIO,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    default_window: int = DEFAULT_AUTO_WINDOW,
) -> PrefixCacheScope:
    text = str(value if value is not None else "full").strip().lower()
    fixed_tokens = 0
    auto_window = int(default_window)
    parsed_ratio = float(ratio)
    if parsed_ratio > 1.0:
        parsed_ratio /= 100.0

    if not text or text in {"full", "all"}:
        mode = "full"
    elif text == "auto":
        mode = "auto"
    elif text.startswith("auto:"):
        raw = text[len("auto:") :].strip()
        if not raw.isdigit():
            raise ValueError(
                f"invalid prefix cache scope auto window {value!r}; "
                "expected auto:<positive integer>"
            )
        auto_window = int(raw)
        mode = "auto"
    elif text.startswith("fixed:"):
        raw = text[len("fixed:") :].strip()
        if not raw.isdigit():
            raise ValueError(
                f"invalid prefix cache scope {value!r}; "
                "expected fixed:<positive integer>"
            )
        fixed_tokens = int(raw)
        mode = "fixed"
    elif text.isdigit():
        fixed_tokens = int(text)
        mode = "fixed"
    elif text.startswith("ratio:"):
        parsed_ratio = _parse_ratio(text[len("ratio:") :])
        mode = "ratio"
    else:
        raise ValueError(
            f"invalid prefix cache scope {value!r}; expected full, auto, "
            "auto:<window>, fixed:<tokens>, ratio:<fraction>, or <tokens>"
        )

    if mode == "fixed" and fixed_tokens <= 0:
        raise ValueError("prefix cache fixed token count must be positive")
    if not (0.0 < parsed_ratio <= 1.0):
        raise ValueError("prefix cache ratio must be in (0, 1]")
    if mode == "auto" and not (1 <= auto_window <= MAX_RECENT_PROMPTS):
        raise ValueError(
            f"prefix cache auto window must be in [1, {MAX_RECENT_PROMPTS}]"
        )
    if int(min_tokens) <= 0:
        raise ValueError("prefix cache min tokens must be positive")

    return PrefixCacheScope(
        mode=mode,
        fixed_tokens=fixed_tokens,
        ratio=parsed_ratio,
        auto_window=auto_window,
        min_tokens=int(min_tokens),
    )


def _floor_to_alignment(value: int, alignment: int) -> int:
    if value <= 0:
        return 0
    return (value // alignment) * alignment


class PrefixScopeHistory:
    """Recent prompt block-hash chains used by the ``auto`` policy."""

    def __init__(self, maxlen: int = MAX_RECENT_PROMPTS) -> None:
        self._recent: deque[tuple[object, ...]] = deque(maxlen=maxlen)

    def add(self, block_hashes: object) -> None:
        self._recent.appendleft(tuple(block_hashes))  # type: ignore[arg-type]

    def best_lcp_blocks(self, block_hashes: object, window: int) -> int:
        if not self._recent or window <= 0:
            return 0
        current = tuple(block_hashes)  # type: ignore[arg-type]
        if not current:
            return 0
        best = 0
        for prev in list(self._recent)[:window]:
            limit = min(len(current), len(prev))
            if limit <= best:
                continue
            idx = 0
            while idx < limit and current[idx] == prev[idx]:
                idx += 1
            if idx > best:
                best = idx
                if best == len(current):
                    break
        return best


def select_prefix_scope_tokens(
    policy: PrefixCacheScope,
    *,
    prompt_tokens: int,
    block_hashes: object,
    tokens_per_hash: int,
    alignment_tokens: int | None,
    history: PrefixScopeHistory | None,
) -> int:
    """Return the token cap to persist and look up for one request."""
    if prompt_tokens <= 0:
        return 0
    if policy.mode == "full":
        return prompt_tokens

    tokens_per_hash = max(1, int(tokens_per_hash or 1))
    alignment = (
        int(alignment_tokens)
        if alignment_tokens is not None and alignment_tokens > 0
        else tokens_per_hash
    )
    alignment = math.lcm(max(1, alignment), tokens_per_hash)
    if policy.mode == "fixed":
        cap = policy.fixed_tokens
    elif policy.mode == "ratio":
        cap = int(prompt_tokens * policy.ratio)
    else:
        shared_blocks = (
            history.best_lcp_blocks(block_hashes, policy.auto_window)
            if history is not None
            else 0
        )
        shared_tokens = shared_blocks * tokens_per_hash
        if shared_tokens >= policy.min_tokens:
            cap = shared_tokens
        else:
            cap = int(prompt_tokens * policy.ratio)

    cap = min(prompt_tokens, int(cap))
    return max(0, _floor_to_alignment(cap, alignment))
