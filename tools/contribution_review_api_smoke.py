#!/usr/bin/env python3
"""Minimal smoke test for the external contribution-review API.

The script sends no repository content. It only verifies that the configured
OpenAI-compatible endpoint accepts the configured model and credentials.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward an Authorization header to a redirected destination."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "redirect refused for credentialed request",
            headers,
            None,
        )


def redact(text: str, secret: str) -> str:
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return " ".join(text.split())[:400]


def normalize_base(raw_base: str) -> str:
    parsed = urllib.parse.urlsplit(raw_base)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("AI_REVIEW_API_BASE must be an HTTPS URL with a host")
    if parsed.query or parsed.fragment:
        raise ValueError("AI_REVIEW_API_BASE must not contain a query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path = f"{path}/v1" if path else "/v1"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def main() -> int:
    raw_base = os.environ.get("AI_REVIEW_API_BASE", "").strip()
    model = os.environ.get("AI_REVIEW_MODEL", "").strip()
    token = os.environ.get("AI_REVIEW_API_KEY", "")
    scheme = os.environ.get("AI_REVIEW_AUTH_SCHEME", "Bearer").strip()
    if not raw_base or not model or not token:
        print(
            "AI_REVIEW_API_BASE, AI_REVIEW_MODEL, and AI_REVIEW_API_KEY are required.",
            file=sys.stderr,
        )
        return 2
    try:
        base = normalize_base(raw_base)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    endpoint = f"{base}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly OK and no reasoning."}],
        "max_tokens": 32,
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
    opener = urllib.request.build_opener(NoRedirectHandler())
    try:
        with opener.open(request, timeout=30) as response:
            status = response.status
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"contribution review API returned HTTP {exc.code}: {redact(body, token)}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"contribution review API connection failed: {exc.reason}", file=sys.stderr)
        return 1

    try:
        result = json.loads(body)
    except json.JSONDecodeError:
        print("contribution review API returned a non-JSON response.", file=sys.stderr)
        return 1
    if not isinstance(result, dict):
        print("contribution review API returned a non-object JSON response.", file=sys.stderr)
        return 1

    choices = result.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices else None
    message = first_choice.get("message") if isinstance(first_choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    reasoning_content = (
        message.get("reasoning_content") if isinstance(message, dict) else None
    )
    generated_text = any(
        isinstance(value, str) and value.strip()
        for value in (content, reasoning_content)
    )
    if (
        status < 200
        or status >= 300
        or not isinstance(choices, list)
        or not choices
        or not isinstance(message, dict)
        or not generated_text
    ):
        print("contribution review API response did not contain generated message content.", file=sys.stderr)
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
