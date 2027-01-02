#!/usr/bin/env python3
"""Minimal smoke test for the external runtime-review API.

The script sends no repository content. It only verifies that the configured
OpenAI-compatible endpoint accepts the configured model and credentials.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def redact(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return " ".join(text.split())[:400]


def main() -> int:
    base = os.environ.get("AI_REVIEW_API_BASE", "").strip().rstrip("/")
    model = os.environ.get("AI_REVIEW_MODEL", "").strip()
    token = os.environ.get("AI_REVIEW_API_KEY", "")
    scheme = os.environ.get("AI_REVIEW_AUTH_SCHEME", "Bearer").strip()
    if not base or not model or not token:
        print("AI_REVIEW_API_BASE, AI_REVIEW_MODEL, and AI_REVIEW_API_KEY are required.", file=sys.stderr)
        return 2

    endpoint = f"{base}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 1,
        "temperature": 0,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"{scheme} {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            status = response.status
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"AI review API returned HTTP {exc.code}: {redact(body, token)}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"AI review API connection failed: {exc.reason}", file=sys.stderr)
        return 1

    try:
        result = json.loads(body)
    except json.JSONDecodeError:
        print("AI review API returned a non-JSON response.", file=sys.stderr)
        return 1

    choices = result.get("choices")
    if status < 200 or status >= 300 or not isinstance(choices, list) or not choices:
        print("AI review API response did not contain a non-empty choices array.", file=sys.stderr)
        return 1

    print(json.dumps({
        "status": "ok",
        "http_status": status,
        "model": result.get("model", model),
        "response_id": result.get("id"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
