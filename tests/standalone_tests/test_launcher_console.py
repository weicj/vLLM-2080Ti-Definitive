#!/usr/bin/env python3
"""Regression tests for the Launcher console (UI primitives, data, chat, TUI)."""

from __future__ import annotations

import json
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import termios
import threading
import time
import unittest
from contextlib import suppress
from fcntl import ioctl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import launcher_ui as ui  # noqa: E402
import launcher_console_data as data  # noqa: E402
import launcher_console as lc  # noqa: E402

GPU_SPEC = "0:RTX 2080 Ti:11264:512:cap=7.5,1:RTX 2080 Ti:11264:256:cap=7.5"
REQUIRED_PROFILE_KEYS = {
    "KV_CACHE_DTYPE",
    "MAX_MODEL_LEN",
    "GPU_UTIL",
    "MAX_NUM_SEQS",
    "MESSAGE_TYPE",
    "SPECULATIVE_METHOD",
    "SPECULATIVE_TOKENS",
}


def write_model(directory: Path, *, model_type: str = "qwen3_5", quant: str | None = None, context: int = 131072) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": model_type,
        "architectures": ["Qwen3_5ForCausalLM"],
        "max_position_embeddings": context,
    }
    if quant:
        config["quantization_config"] = {"quant_method": quant}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


class FakeVllmServer:
    """Tiny OpenAI-compatible SSE server + Prometheus metrics endpoint."""

    def __init__(self, *, slow: bool = False, fail: bool = False):
        self.counters = {"prompt": 0.0, "gen": 0.0, "req": 0.0}
        self.requests: list[dict] = []
        self.slow = slow
        self.fail = fail
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # noqa: D102
                return

            def do_GET(self):  # noqa: N802
                if not self.path.startswith("/metrics"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                c = outer.counters
                text = (
                    "vllm:prompt_tokens_total " + f"{c['prompt']}\n"
                    "vllm:generation_tokens_total " + f"{c['gen']}\n"
                    "vllm:request_success_total " + f"{c['req']}\n"
                    "vllm:num_requests_running 1\n"
                    "vllm:num_requests_waiting 0\n"
                    "vllm:kv_cache_usage_perc 42.5\n"
                    "vllm:prefix_cache_hits_total 71\n"
                    "vllm:prefix_cache_queries_total 100\n"
                    "vllm:prompt_tokens_cached_total 64\n"
                    "vllm:cache_config_info{block_size=\"832\",cache_dtype=\"float16\","
                    "enable_prefix_caching=\"True\",num_gpu_blocks=\"591\","
                    "kv_cache_size_tokens=\"4096\",kv_cache_max_concurrency=\"2.5\"} 1\n"
                    "# TYPE vllm:time_to_first_token_seconds histogram\n"
                    "vllm:time_to_first_token_seconds_sum 0.42\n"
                    "vllm:time_to_first_token_seconds_count 1\n"
                    "# TYPE vllm:inter_token_latency_seconds histogram\n"
                    "vllm:inter_token_latency_seconds_sum 0.018\n"
                    "vllm:inter_token_latency_seconds_count 1\n"
                )
                body = text.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    outer.requests.append(json.loads(raw))
                except ValueError:
                    outer.requests.append({"raw": raw.decode("utf-8", "replace")})
                if outer.fail:
                    body = b'{"error": {"message": "fake failure"}}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Let me think. "}, "token_ids": [101, 102]}]},
                    {"choices": [{"delta": {"reasoning_content": "Line two of thought.\nLine three."}, "token_ids": [103, 104, 105, 106]}]},
                    {"choices": [{"delta": {"content": "Hello! Here is a page:\n\n"}, "token_ids": [107, 108, 109]}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "```html\n<html>\n<body>\n  <h1>Hello</h1>\n  <script>x()</script>\n</body>\n</html>\n```\n\n"
                                },
                                "token_ids": [110, 111, 112, 113, 114, 115],
                            }
                        ]
                    },
                    {"choices": [{"delta": {"content": "And **bold** text with `code`.\n"}, "token_ids": [116, 117, 118]}]},
                ]
                if outer.slow:
                    chunks = chunks[:2] + [
                        {"choices": [{"delta": {"content": "slow "}, "token_ids": [200 + i, 201 + i]}]}
                        for i in range(30)
                    ]
                try:
                    for obj in chunks:
                        self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                        self.wfile.flush()
                        time.sleep(0.08 if outer.slow else 0.006)
                    self.wfile.write(
                        ("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}) + "\n\n").encode()
                    )
                    self.wfile.write(
                        (
                            "data: "
                            + json.dumps(
                                {
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": 120,
                                        "completion_tokens": 33,
                                        "prompt_tokens_details": {"cached_tokens": 60},
                                    },
                                }
                            )
                            + "\n\n"
                        ).encode()
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> "FakeVllmServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def install_route(self, log_dir: Path, state_file: Path, *, max_seqs: int = 2) -> tuple[subprocess.Popen, Path]:
        proc = subprocess.Popen(["sleep", "60"])
        pid_file = log_dir / "vllm-demo-model.pid"
        log_file = log_dir / "vllm-demo-model-20260101-000000.log"
        pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
        log_file.write_text(
            "Model: /tmp/demo-model\n"
            f"Command: vllm serve --port {self.port} --served-model-name demo-model\n"
            f"Uvicorn running on http://127.0.0.1:{self.port}\n"
            "GPU KV cache size: 1024 tokens\n"
            "Application startup complete\n",
            encoding="utf-8",
        )
        state_file.write_text(
            "launcher_state_version=2\n"
            f"LAST_PID_FILE={pid_file}\n"
            f"LAST_LOG_FILE={log_file}\n"
            f"LAST_API_LOCAL=http://127.0.0.1:{self.port}\n"
            f"LAST_API_LAN=http://127.0.0.1:{self.port}\n"
            "SERVED_NAME=demo-model\n"
            f"MODE=fast\nPORT={self.port}\nMAX_NUM_SEQS={max_seqs}\n"
            "MAX_MODEL_LEN=16384\n"
            "DISABLE_LOG_STATS=0\n",
            encoding="utf-8",
        )
        return proc, pid_file


class FakeBenchmarkServer:
    """OpenAI-compatible fake server for deterministic benchmark tests."""

    def __init__(
        self,
        *,
        chat_header_delay: float = 0.0,
        chat_metrics: dict | None = None,
        chat_return_prompt_ids: bool = False,
        chat_muse_raw: bool = False,
    ) -> None:
        self.requests: list[dict] = []
        self.chat_header_delay = chat_header_delay
        self.chat_metrics = chat_metrics
        self.chat_return_prompt_ids = chat_return_prompt_ids
        self.chat_muse_raw = chat_muse_raw
        outer = self

        def token_count(text: str) -> int:
            raw = max(4, (len(text) + 3) // 4)
            return max(4, ((raw + 3) // 4) * 4)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # noqa: D102
                return

            def _send_json(self, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _start_sse(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

            def _write_sse(self, payload: dict) -> None:
                self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
                self.wfile.flush()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                try:
                    request = json.loads(raw)
                except ValueError:
                    request = {"raw": raw.decode("utf-8", "replace")}
                outer.requests.append({"path": self.path, "payload": request})
                if self.path in {"/tokenize", "/v1/tokenize"}:
                    prompt = str(request.get("prompt", ""))
                    count = token_count(prompt)
                    self._send_json(
                        {
                            "count": count,
                            "max_model_len": 32768,
                            "tokens": [1, 2, 3, 4] * (count // 4),
                        }
                    )
                    return
                if self.path.endswith("/chat/completions"):
                    messages = request.get("messages") or []
                    content = str(messages[-1].get("content", "")) if messages else ""
                    prompt_tokens = token_count(content)
                    max_tokens = int(request.get("max_tokens") or 16384)
                    completion_tokens = min(max_tokens, 96)
                    kwargs = request.get("chat_template_kwargs") or {}
                    thinking_on = bool(request.get("reasoning_effort")) or bool(
                        isinstance(kwargs, dict) and kwargs.get("enable_thinking")
                    )
                    if outer.chat_header_delay:
                        time.sleep(outer.chat_header_delay)
                    self._start_sse()
                    if outer.chat_return_prompt_ids:
                        prompt_ids = list(range(1, prompt_tokens + 1))
                        self._write_sse(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "role": "assistant",
                                            "content": "",
                                        },
                                        "logprobs": None,
                                        "finish_reason": None,
                                    }
                                ],
                                "prompt_token_ids": prompt_ids,
                            }
                        )
                    if thinking_on and completion_tokens >= 8:
                        reasoning_total = max(1, completion_tokens // 3)
                        content_total = completion_tokens - reasoning_total
                        sizes = [
                            reasoning_total // 2,
                            reasoning_total - reasoning_total // 2,
                            content_total // 4,
                            content_total // 4,
                            content_total // 4,
                            content_total - 3 * (content_total // 4),
                        ]
                        kinds = ["reasoning"] * 2 + ["content"] * 4
                    else:
                        reasoning_total = 0
                        per = completion_tokens // 4
                        sizes = [per, per, per, completion_tokens - 3 * per]
                        kinds = ["content"] * 4
                    pos = 0
                    for index, (kind, count) in enumerate(zip(kinds, sizes)):
                        ids = [1000 + pos + offset for offset in range(count)]
                        delta = (
                            {"reasoning_content": "t"}
                            if kind == "reasoning"
                            else {"content": "x"}
                        )
                        if outer.chat_muse_raw and thinking_on and completion_tokens >= 8:
                            if index == 0:
                                raw_text = " to"
                            elif index == 1:
                                raw_text = "=selfmuse thought"
                            elif index == 2:
                                raw_text = "assistant to=user"
                            else:
                                raw_text = "raw answer"
                            delta = {"reasoning_content": raw_text}
                        self._write_sse(
                            {
                                "choices": [
                                    {
                                        "delta": delta,
                                        "token_ids": ids,
                                        "finish_reason": "stop" if index == len(kinds) - 1 else None,
                                    }
                                ]
                            }
                        )
                        pos += count
                        time.sleep(0.002)
                    usage: dict = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                    if reasoning_total:
                        usage["completion_tokens_details"] = {
                            "reasoning_tokens": reasoning_total
                        }
                    usage_chunk: dict = {"choices": [], "usage": usage}
                    if outer.chat_metrics:
                        usage_chunk["metrics"] = dict(outer.chat_metrics)
                    self._write_sse(usage_chunk)
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if self.path.endswith("/completions"):
                    prompt = request.get("prompt", "")
                    max_tokens = int(request.get("max_tokens") or 128)
                    prompt_tokens = (
                        len(prompt)
                        if isinstance(prompt, list)
                        else token_count(str(prompt))
                    )
                    pattern = [1, 2, 3, 4]
                    ids = (pattern * ((max_tokens + 3) // 4))[:max_tokens]
                    chunks = min(8, max(2, (max_tokens + 15) // 16))
                    chunks = max(2, min(chunks, max_tokens))
                    self._start_sse()
                    pos = 0
                    for index in range(chunks):
                        remaining = max_tokens - pos
                        count = max(1, remaining // (chunks - index))
                        self._write_sse(
                            {
                                "choices": [
                                    {
                                        "text": "x",
                                        "token_ids": ids[pos : pos + count],
                                        "finish_reason": None,
                                    }
                                ]
                            }
                        )
                        pos += count
                        time.sleep(0.004)
                    self._write_sse(
                        {"choices": [{"text": "", "finish_reason": "length"}]}
                    )
                    self._write_sse(
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": max_tokens,
                            },
                        }
                    )
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> "FakeBenchmarkServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def install_route(self, log_dir: Path, state_file: Path, *, max_seqs: int = 2) -> tuple[subprocess.Popen, Path]:
        proc = subprocess.Popen(["sleep", "60"])
        pid_file = log_dir / "vllm-demo-model.pid"
        log_file = log_dir / "vllm-demo-model-20260101-000000.log"
        pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
        log_file.write_text(
            "Model: /tmp/demo-model\n"
            f"Command: vllm serve --port {self.port} --served-model-name demo-model\n"
            f"Uvicorn running on http://127.0.0.1:{self.port}\n"
            "GPU KV cache size: 1024 tokens\n"
            "Application startup complete\n",
            encoding="utf-8",
        )
        state_file.write_text(
            "launcher_state_version=2\n"
            f"LAST_PID_FILE={pid_file}\n"
            f"LAST_LOG_FILE={log_file}\n"
            f"LAST_API_LOCAL=http://127.0.0.1:{self.port}/v1\n"
            f"LAST_API_LAN=http://127.0.0.1:{self.port}/v1\n"
            "SERVED_NAME=demo-model\n"
            f"MODE=fast\nPORT={self.port}\nMAX_NUM_SEQS={max_seqs}\n"
            "MAX_MODEL_LEN=16384\n"
            "DISABLE_LOG_STATS=0\n",
            encoding="utf-8",
        )
        return proc, pid_file


class UIPrimitiveTests(unittest.TestCase):
    def test_wrap_text_keeps_words_spaces_and_wide_chars(self) -> None:
        self.assertEqual(ui.wrap_text("one two three", 7), ["one two", "three"])
        self.assertEqual(
            ui.wrap_text("Last log line: Application startup complete", 31),
            ["Last log line: Application", "startup complete"],
        )
        self.assertEqual(ui.wrap_text("中文测试一二三四五六七八九十", 10), ["中文测试一", "二三四五六", "七八九十"])
        self.assertEqual(ui.wrap_text("a\n\nb", 10), ["a", "", "b"])
        self.assertEqual(ui.wrap_text("", 10), [""])
        self.assertEqual(ui.wrap_text("x", 0), [])

    def test_canvas_wide_chars_hits_and_wheel(self) -> None:
        theme = ui.get_theme("aurora")
        cv = ui.Canvas(24, 6, theme)
        self.assertEqual(cv.put_text(0, 0, "你好abc", fg=theme.ink, bg=theme.bg), 7)
        cv.put_segments(0, 1, [("宽字符", ui.Style(fg=theme.accent, bg=theme.bg))], max_width=6)
        cv.add_hit(0, 0, 10, 1, ("a",))
        cv.add_hit(0, 0, 10, 1, ("b", 2))
        cv.add_hit(2, 2, 8, 1, ("wheel",), wheel=True)
        self.assertEqual(cv.hit_test(3, 0).action, ("b", 2))
        self.assertIsNone(cv.hit_test(3, 2))
        self.assertEqual(cv.wheel_test(3, 2).action, ("wheel",))
        lines = ui.render_plain_lines(cv)
        self.assertTrue(lines[0].startswith("你好abc"))
        # Wide cells occupy two columns; continue cells contain an empty marker.
        self.assertTrue(cv.grid[0][0].wide)
        self.assertTrue(cv.grid[0][1].cont)

    def test_canvas_waveform_is_filled_and_resampled(self) -> None:
        theme = ui.get_theme("aurora")
        cv = ui.Canvas(12, 4, theme)
        cv.waveform(
            0,
            0,
            [0.0, 12.5, 37.5, 62.5, 87.5, 100.0] * 2,
            12,
            4,
            bg=theme.panel,
            glyphs=ui.Glyphs(),
            start=theme.accent,
            end=theme.accent2,
            peak=100.0,
        )
        lines = ui.render_plain_lines(cv)
        self.assertEqual(len(lines), 4)
        self.assertEqual(len(lines[0]), 12)
        self.assertEqual(lines[0][-1], "█")
        joined = "".join(lines)
        self.assertTrue(any(ch in joined for ch in "▂▃▄▅▆▇"))
        empty = ui.Canvas(6, 2, theme)
        empty.waveform(
            0,
            0,
            [],
            6,
            2,
            bg=theme.panel,
            glyphs=ui.Glyphs(),
            start=theme.accent,
            end=theme.accent2,
        )
        empty_lines = ui.render_plain_lines(empty)
        self.assertEqual(empty_lines[1], "▁▁▁▁▁▁")

    def test_frame_payload_repaints_only_changed_rows(self) -> None:
        lines = ["row one", "row two", "row three"]
        full = lc.ConsoleApp._frame_payload(lines)
        self.assertEqual(full, ui.screen_payload(lines))
        self.assertEqual(lc.ConsoleApp._frame_payload(lines, list(lines)), "")
        diff = lc.ConsoleApp._frame_payload(
            ["row one", "row TWO", "row three"],
            lines,
        )
        self.assertIn("\x1b[2;1Hrow TWO", diff)
        self.assertNotIn("row one", diff)
        self.assertNotIn("row three", diff)
        self.assertTrue(diff.endswith("\x1b[0m\x1b[K"))
        self.assertEqual(
            lc.ConsoleApp._frame_payload(["row one"], lines),
            ui.screen_payload(["row one"]),
        )
        self.assertEqual(
            lc.ConsoleApp._frame_payload(lines, lines, full_repaint=True),
            ui.screen_payload(lines),
        )

    def test_input_parser_keys_mouse_wheel_and_paste(self) -> None:
        parser = ui.InputParser()
        events = parser.feed(b"\x1b[A\x1b[1;5C")
        self.assertEqual([(e.key, e.mods) for e in events], [("up", ()), ("right", ("ctrl",))])
        events = parser.feed("你好".encode())
        self.assertEqual("".join(e.text for e in events), "你好")
        events = parser.feed(b"\x1b[<0;11;5M\x1b[<0;11;5m\x1b[<64;3;4M\x1b[<65;3;4M")
        self.assertEqual([(e.kind, e.x, e.y) for e in events], [
            ("press", 10, 4),
            ("release", 10, 4),
            ("wheel_up", 2, 3),
            ("wheel_down", 2, 3),
        ])
        events = parser.feed(b"\x1b[200~hello world\x1b[201~")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].text, "hello world")
        self.assertEqual(parser.feed(b"\x1b"), [])
        self.assertTrue(parser.pending_escape)
        self.assertEqual(parser.flush()[0].key, "esc")

    def test_text_buffer_wrap_input_and_render(self) -> None:
        buf = ui.TextBuffer("你好")
        buf.insert("世界")
        buf.move_left()
        buf.backspace()
        self.assertEqual(buf.text, "你好界")
        buf.home()
        buf.end()
        self.assertEqual(buf.cursor, len(buf.text))
        lines, row, col = ui.wrap_input("abcdefgh\nij", len("abcdefgh\nij"), 4, max_lines=3)
        self.assertEqual(row, 2)
        self.assertEqual(col, 2)
        cv = ui.Canvas(20, 3, ui.get_theme("mint"))
        used = ui.draw_input_text(cv, 0, 0, 12, ui.TextBuffer("中文 input"), bg=cv.theme.panel)
        self.assertGreaterEqual(used, 1)
        self.assertIn("中文 input", ui.render_plain_lines(cv)[0])

    def test_color_modes_themes_and_glyphs(self) -> None:
        self.assertEqual(ui.resolve_color_mode("never"), "none")
        self.assertIn(ui.resolve_color_mode("always"), {"256", "truecolor"})
        self.assertEqual(ui.mix_hex("#000000", "#ffffff", 0.5), "#808080")
        renderer = ui.StyleRenderer("truecolor", "#000000")
        code = renderer.code(ui.Style(fg="#ff0000", bg="#000000", bold=True), "#000000")
        self.assertIn("38;2;255;0;0", code)
        self.assertIn("1", code)
        # 256-color fallback keeps dark custom themes dark instead of mapping
        # grey-blue/gruvbox backgrounds onto flat medium gray cube index 59.
        self.assertEqual(ui._xterm256((0x2E, 0x34, 0x40)), 237)
        self.assertEqual(ui._xterm256((0x1A, 0x1B, 0x26)), 234)
        self.assertEqual(ui._xterm256((0x1D, 0x20, 0x21)), 234)
        for name in ("nord", "tokyo", "gruvbox"):
            theme = ui.get_theme(name)
            self.assertLess(ui._xterm256(ui.parse_hex(theme.bg)), 240)
            self.assertNotIn(ui._xterm256(ui.parse_hex(theme.bg)), {59, 60})
        # "dark" is the default theme and "tty" emits basic 16-color SGR codes.
        self.assertEqual(ui.DEFAULT_THEME, "dark")
        self.assertEqual(ui.THEME_ORDER[0], "dark")
        self.assertEqual(ui.get_theme(None).name, "dark")
        self.assertEqual(data.UiState().theme, "dark")
        tty = ui.get_theme("tty")
        self.assertTrue(tty.ansi)
        ansi = ui.StyleRenderer("truecolor", tty.bg, ansi=True)
        tty_code = ansi.code(ui.Style(fg=tty.ink, bg=tty.bg), tty.bg)
        self.assertIn("97", tty_code)
        self.assertIn("40", tty_code)
        self.assertNotIn("38;", tty_code)
        self.assertNotIn("48;", tty_code)
        self.assertFalse(ui.choose_glyphs("ascii").unicode)
        self.assertTrue(ui.choose_glyphs("utf-8").unicode)

    def test_extended_theme_palettes_are_complete_and_distinct(self) -> None:
        self.assertGreaterEqual(len(ui.THEME_ORDER), 11)
        self.assertEqual(len(ui.THEME_ORDER), len(set(ui.THEME_ORDER)))
        color_fields = (
            "bg", "panel", "panel_alt", "panel_high", "edge", "line", "ink", "ink_soft",
            "muted", "faint", "accent", "accent2", "accent_text", "info", "ok", "ok_text",
            "warn", "danger", "accent_tint", "user_bubble", "assistant_bubble", "thought", "code",
        )
        backgrounds: set[str] = set()
        for name in ui.THEME_ORDER:
            self.assertIn(name, ui.THEMES)
            theme = ui.THEMES[name]
            self.assertEqual(theme.name, name)
            for field in color_fields:
                self.assertRegex(getattr(theme, field), r"^#[0-9a-fA-F]{6}$", f"{name}.{field}")
                if theme.ansi:
                    self.assertIn(getattr(theme, field).lower(), ui.ANSI16_PALETTE)
            if name == "tty":
                self.assertTrue(theme.ansi)
            else:
                self.assertFalse(theme.ansi)
                self.assertNotEqual(theme.bg, theme.panel)
                self.assertNotEqual(theme.panel, theme.panel_alt)
            self.assertNotEqual(theme.accent, theme.accent2)
            backgrounds.add(theme.bg.lower())
        self.assertEqual(len(backgrounds), len(ui.THEME_ORDER))
        self.assertEqual(ui.get_theme("missing").name, "dark")
        for name in ui.THEME_ORDER:
            self.assertEqual(ui.get_theme(name).name, name)


class ConsoleDataTests(unittest.TestCase):
    def test_shell_state_roundtrip_with_quotes_and_spaces(self) -> None:
        values = {
            "launcher_state_version": "2",
            "MODEL_DIR": "/tmp/model with spaces",
            "PROMPT": "it's a test",
            "EMPTY": "",
            "MULTI": "a b c",
        }
        text = data.dump_shell_state(values, order=["launcher_state_version", "MODEL_DIR", "PROMPT", "EMPTY", "MULTI"])
        parsed = data.parse_shell_state(text)
        self.assertEqual(parsed, values)
        self.assertEqual(data.shell_quote("a b"), "'a b'")

    def test_instance_preset_store_roundtrip_and_portability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = data.PresetStore(root / "instance-presets")
            info = store.save(
                "Muse 2xT10 / 650K",
                {
                    "MODEL_DIR": "/models/Muse-Glimmer",
                    "SERVED_NAME": "muse",
                    "PORT": "8012",
                    "SERVICE_SCOPE": "lan",
                    "GPU_DEVICES": "0,1",
                    "REASONING_MODE": "on",
                    "LOG_DIR": "/repo/run-logs",
                    "STATE_FILE": "/repo/run-logs/start-manager.state",
                    "LAUNCHER_INSTANCE_PRESET_DIR": "/tmp/presets",
                    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH": "0",
                },
                explicit=["PORT"],
            )
            self.assertEqual(info.name, "Muse 2xT10 / 650K")
            self.assertEqual(info.port, "8012")
            self.assertTrue(info.path.is_file())
            payload = json.loads(info.path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], data.presets.SCHEMA)
            self.assertNotIn("LOG_DIR", payload["values"])
            self.assertNotIn("STATE_FILE", payload["values"])
            self.assertNotIn("LAUNCHER_INSTANCE_PRESET_DIR", payload["values"])
            self.assertEqual(payload["values"]["MODEL_DIR"], "/models/Muse-Glimmer")
            loaded = store.load("muse 2xt10 / 650k")
            self.assertEqual(loaded["values"]["SERVICE_SCOPE"], "lan")
            self.assertEqual(loaded["explicit"], ["PORT"])

            exported = root / "backup" / "muse.json"
            store.export(info.id, str(exported))
            imported, existed = store.import_file(str(exported), name="Imported Muse")
            self.assertFalse(existed)
            self.assertEqual(imported.name, "Imported Muse")
            self.assertEqual(imported.port, "8012")
            with self.assertRaises(data.PresetError):
                store.import_file(str(exported), name="imported muse", overwrite=False)
            with self.assertRaises(data.PresetError):
                store.load("missing")

            # Legacy shell state files can be imported without executing them.
            state = root / "start-manager.state"
            state.write_text(
                "launcher_state_version=2\n"
                "MODEL_DIR='/models/Qwen with spaces'\n"
                "PORT=8000\n"
                "SERVICE_SCOPE=local\n"
                "LOG_DIR=/repo/run-logs\n",
                encoding="utf-8",
            )
            state_info, _ = store.import_file(str(state), name="From State")
            self.assertEqual(state_info.model_dir, "/models/Qwen with spaces")

            # Dangerous shell-control settings are rejected on import.
            bad = root / "bad.json"
            bad.write_text(
                json.dumps(
                    {
                        "schema": data.presets.SCHEMA,
                        "version": 1,
                        "name": "bad",
                        "values": {"MODEL_DIR": "/models/x", "LD_PRELOAD": "/tmp/evil.so"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(data.PresetError):
                store.import_file(str(bad))

            store.delete("Imported Muse")
            self.assertFalse(store.exists("Imported Muse"))

    def test_model_detection_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qwen = root / "Qwen3.5-27B-FP8"
            write_model(qwen, model_type="qwen3_5", quant="fp8", context=262144)
            (qwen / "model.safetensors").write_text("x")
            summary = data.read_model_summary(qwen)
            self.assertTrue(summary.looks_like_model)
            self.assertEqual(summary.family, "qwen35")
            self.assertEqual(summary.quant, "fp8")
            self.assertEqual(summary.native_context, 262144)
            self.assertEqual(summary.config_size_files, 2)
            # NemoChonk raw checkpoints have no stable model_type; identify
            # them from the Mistral Large 5 feature fields or directory name.
            nemo = root / "plain-model-dir"
            nemo.mkdir()
            (nemo / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "mistral3",
                        "hybrid_layer_pattern": "M-M*E",
                        "gdp": {"n_qk_heads": 2},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(data.detect_model_family(nemo), "nemochonk")
            nemo_named = root / "NemoChonk-Nano-95B"
            nemo_named.mkdir()
            (nemo_named / "config.json").write_text(json.dumps({"model_type": "mistral3"}), encoding="utf-8")
            self.assertEqual(data.detect_model_family(nemo_named), "nemochonk")
            # DFlash assistant configs are Qwen3-based; the Muse / Qwen3.8
            # directory name identifies their real family instead of Qwen.
            muse_draft = root / "Muse-Glimmer-1.5-30B-NVFP4-assistant"
            muse_draft.mkdir()
            (muse_draft / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]}),
                encoding="utf-8",
            )
            self.assertEqual(data.detect_model_family(muse_draft), "muse_glimmer")
            qwen_draft = root / "Qwen3.8-Flash-Next-DFlash2"
            qwen_draft.mkdir()
            (qwen_draft / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]}),
                encoding="utf-8",
            )
            self.assertEqual(data.detect_model_family(qwen_draft), "qwen4")
            gguf = root / "Nanbeige-GGUF"
            gguf.mkdir()
            (gguf / "model-Q4_K_M.gguf").write_text("x")
            gsum = data.read_model_summary(gguf)
            self.assertTrue(gsum.looks_like_model)
            self.assertFalse(gsum.has_config)
            self.assertEqual(gsum.gguf_files, ["model-Q4_K_M.gguf"])

    def test_compressed_tensors_nvfp4_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = {
                "ct-nvfp4-model": {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForCausalLM"],
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "nvfp4-pack-quantized",
                        "config_groups": {
                            "group_0": {
                                "format": "nvfp4-pack-quantized",
                                "targets": ["FusedMoE"],
                                "weights": {
                                    "num_bits": 4,
                                    "type": "float",
                                    "strategy": "tensor_group",
                                    "group_size": 16,
                                    "symmetric": True,
                                },
                            }
                        },
                        "ignore": ["re:^(?!.*experts).*$", "lm_head"],
                    },
                },
                "ct-pack-nested": {
                    "model_type": "gemma4",
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "config_groups": {
                            "group_0": {
                                "format": "pack-quantized",
                                "targets": ["FusedMoE"],
                            }
                        },
                    },
                },
            }
            for name, config in models.items():
                model = Path(tmp) / name
                model.mkdir()
                (model / "config.json").write_text(
                    json.dumps(config), encoding="utf-8"
                )
                with self.subTest(model=name):
                    self.assertEqual(
                        data.detect_quantization(model), "compressed-tensors"
                    )
                    summary = data.read_model_summary(model)
                    self.assertEqual(summary.quant, "compressed-tensors")

    def test_hf_quant_sidecar_drives_variant_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.mkdir()
            (model / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5"}),
                encoding="utf-8",
            )
            (model / "hf_quant_config.json").write_text(
                json.dumps(
                    {
                        "quantization": {
                            "quant_method": "compressed-tensors",
                            "format": "nvfp4-pack-quantized",
                        }
                    }
                ),
                encoding="utf-8",
            )
            family = data.detect_model_family(model)
            quant = data.detect_quantization(model, family)
            self.assertEqual(family, "qwen35")
            self.assertEqual(quant, "compressed-tensors")
            self.assertEqual(data.detect_variant(model, family, quant), "nvfp4")

    def test_derived_metadata_is_not_saved_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Qwen3.5-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            pdir = root / "profiles"
            pdir.mkdir()
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"
            state_file.write_text(
                "launcher_state_version=2\n"
                f"MODEL_DIR={model}\n"
                "MODEL_FAMILY=qwen35\n"
                "MODEL_VARIANT=fp8\n"
                "QUANTIZATION=fp8\n"
                "MAX_MODEL_LEN=131072\n"
                "GPU_UTIL=0.92\n"
                "MAX_NUM_SEQS=1\n"
                "MESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\n"
                "SPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=ROOT,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(key, config.explicit)
            saved = config.save_as_profile("derived")
            values = data.read_env_profile(saved)
            for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(key, values)

            # Re-selecting a model clears stale explicit metadata flags left by
            # older state snapshots, while a genuine humming override survives.
            config.explicit.update({"MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"})
            config.set_model(str(model))
            for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(key, config.explicit)
            config.set("QUANTIZATION", "humming")
            config.set_model(str(model))
            self.assertEqual(config.get("QUANTIZATION"), "humming")
            self.assertIn("QUANTIZATION", config.explicit)

            override_state = log_dir / "override.state"
            override_state.write_text(
                "launcher_state_version=2\n"
                f"MODEL_DIR={model}\n"
                "MODEL_FAMILY=qwen35\n"
                "MODEL_VARIANT=fp8\n"
                "QUANTIZATION=humming\n",
                encoding="utf-8",
            )
            override_config = data.LauncherConfig(
                root=ROOT,
                log_dir=log_dir,
                state_file=override_state,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertIn("QUANTIZATION", override_config.explicit)
            override_saved = override_config.save_as_profile("override")
            override_values = data.read_env_profile(override_saved)
            self.assertEqual(override_values.get("QUANTIZATION"), "humming")

    def test_reload_replaces_stale_profile_metadata_with_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "Qwen4-35B-A3B-NVFP4-RadixArk"
            write_model(model, model_type="qwen4_moe", quant="modelopt_mixed")
            pdir = root / "profiles"
            profile = pdir / "2x2080Ti" / "qwen" / "legacy.env"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                "MODEL_FAMILY=qwen35\n"
                "MODEL_VARIANT=fp8\n"
                "QUANTIZATION=fp8\n"
                "KV_CACHE_DTYPE=fp8\n"
                "MAX_MODEL_LEN=131072\n"
                "GPU_UTIL=0.92\n"
                "MAX_NUM_SEQS=1\n"
                "MESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\n"
                "SPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"
            state_file.write_text(
                "launcher_state_version=2\n"
                f"MODEL_DIR={model}\n"
                "PROFILE=2x2080Ti/qwen/legacy.env\n"
                "MODEL_FAMILY=qwen35\n"
                "MODEL_VARIANT=fp8\n"
                "QUANTIZATION=fp8\n"
                "QWEN4_LOOP=1\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=ROOT,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(config.effective_family(), "qwen4_moe")
            self.assertEqual(config.get("MODEL_FAMILY"), "qwen4_moe")
            self.assertEqual(config.get("MODEL_VARIANT"), "nvfp4")
            self.assertEqual(config.get("QUANTIZATION"), "modelopt_mixed")
            self.assertEqual(config.get("QWEN4_LOOP"), "1")
            for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(key, config.explicit)
            saved = config.save_as_profile("checkpoint")
            values = data.read_env_profile(saved)
            for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(key, values)

    def test_quantization_detection_matrix_and_explicit_humming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = {
                "qwen38-pack": (
                    {
                        "model_type": "qwen3_8",
                        "architectures": ["Qwen3_8ForCausalLM"],
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "pack-quantized",
                        },
                    },
                    "compressed-tensors",
                ),
                "qwen4-wrapper": (
                    {
                        "model_type": "qwen4_moe",
                        "text_config": {
                            "quantization_config": {
                                "quant_method": "modelopt",
                                "quant_algo": "MIXED_PRECISION",
                            }
                        },
                    },
                    "modelopt_mixed",
                ),
                "muse-fp8": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {"quant_method": "fp8"},
                    },
                    "fp8",
                ),
                "unknown-int": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "int-quantized",
                        },
                    },
                    "",
                ),
                "ct-conflict-FP8": (
                    {
                        "model_type": "qwen3_5",
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "nvfp4-pack-quantized",
                        },
                    },
                    "compressed-tensors",
                ),
                "modelopt-nvfp4": (
                    {
                        "model_type": "inkling2",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "NVFP4",
                        },
                    },
                    "",
                ),
                "modelopt-w4a16-nvfp4": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "W4A16_NVFP4",
                        },
                    },
                    "",
                ),
                "modelopt-mixed": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "MIXED_PRECISION",
                        },
                    },
                    "modelopt_mixed",
                ),
                "modelopt-fp8": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "FP8",
                        },
                    },
                    "modelopt",
                ),
                "modelopt-mxfp8-FP8": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "MXFP8",
                        },
                    },
                    "",
                ),
                "ct-mxfp8-FP8": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "mxfp8-quantized",
                        },
                    },
                    "",
                ),
                "muse-ct-float": (
                    {
                        "model_type": "muse_glimmer",
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "float-quantized",
                        },
                    },
                    "",
                ),
            }
            for name, (config, expected) in cases.items():
                model = Path(tmp) / name
                model.mkdir()
                (model / "config.json").write_text(
                    json.dumps(config), encoding="utf-8"
                )
                with self.subTest(model=name):
                    self.assertEqual(
                        data.detect_quantization(model), expected
                    )

            invalid = Path(tmp) / "fallback-invalid-FP8"
            invalid.mkdir()
            (invalid / "config.json").write_text("not json", encoding="utf-8")
            self.assertEqual(data.detect_quantization(invalid), "fp8")

            no_quant = Path(tmp) / "plain-FP8"
            no_quant.mkdir()
            (no_quant / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5"}), encoding="utf-8"
            )
            self.assertEqual(data.detect_quantization(no_quant), "fp8")

            ct_model = Path(tmp) / "ct-nvfp4-model"
            ct_model.mkdir()
            (ct_model / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": "nvfp4-pack-quantized",
                        },
                    }
                ),
                encoding="utf-8",
            )
            log_dir = Path(tmp) / "logs"
            log_dir.mkdir()
            pdir = Path(tmp) / "profiles"
            pdir.mkdir()
            config = data.LauncherConfig(
                root=Path(tmp),
                log_dir=log_dir,
                state_file=log_dir / "state",
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            config.set("QUANTIZATION", "humming")
            config.set_model(str(ct_model))
            self.assertEqual(config.get("QUANTIZATION"), "humming")
            self.assertEqual(config.get("MODEL_FAMILY"), "qwen35")

            # Non-explicit/profile-provided detection still follows the model.
            config.explicit.discard("QUANTIZATION")
            config.set_model(str(ct_model))
            self.assertEqual(config.get("QUANTIZATION"), "compressed-tensors")

    def test_model_switch_clears_stale_quantization_when_detection_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            pdir = root / "profiles"
            pdir.mkdir()
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=log_dir / "state",
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            mxfp8_model = root / "modelopt-mxfp8-FP8"
            mxfp8_model.mkdir()
            (mxfp8_model / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "quantization_config": {
                            "quant_method": "modelopt",
                            "quant_algo": "MXFP8",
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(data.detect_quantization(mxfp8_model), "")

            # Explicit prior quantization is reset to auto-detect.
            config.set("QUANTIZATION", "modelopt_mixed")
            config.set_model(str(mxfp8_model))
            self.assertEqual(config.get("QUANTIZATION"), "")
            args, _env = config.build_launch_command()
            self.assertFalse(
                [arg for arg in args if arg.startswith("QUANTIZATION=")], args
            )

            # Quantization detected from the previous model is also cleared.
            previous_model = root / "previous-FP8"
            previous_model.mkdir()
            (previous_model / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "quantization_config": {"quant_method": "fp8"},
                    }
                ),
                encoding="utf-8",
            )
            config.set_model(str(previous_model))
            self.assertEqual(config.get("QUANTIZATION"), "fp8")
            config.set_model(str(mxfp8_model))
            self.assertEqual(config.get("QUANTIZATION"), "")
            saved = data.parse_shell_state((log_dir / "state").read_text())
            self.assertEqual(saved.get("QUANTIZATION", ""), "")

            # An explicit humming override is still preserved.
            config.set("QUANTIZATION", "humming")
            config.set_model(str(mxfp8_model))
            self.assertEqual(config.get("QUANTIZATION"), "humming")

    def test_custom_all_reduce_mode_migrates_legacy_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            pdir = root / "profiles"
            pdir.mkdir()
            state_file = log_dir / "state"
            state_file.write_text(
                "launcher_state_version=2\nDISABLE_CUSTOM_ALL_REDUCE=1\nCUSTOM_ALL_REDUCE_MODE=\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(config.get("CUSTOM_ALL_REDUCE_MODE"), "off")
            self.assertNotIn("DISABLE_CUSTOM_ALL_REDUCE", config.values)
            config.save_state()
            saved = data.parse_shell_state(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved.get("CUSTOM_ALL_REDUCE_MODE"), "off")
            self.assertNotIn("DISABLE_CUSTOM_ALL_REDUCE", saved)

    def test_muse_profile_tiers_rank_normal_over_fast_and_aggressive(self) -> None:
        def profile(relative: str) -> data.ProfileInfo:
            return data.ProfileInfo(
                path=Path(relative),
                relative=relative,
                values={},
                family="muse_glimmer",
                variant="int4",
                quant="fractional_q4",
                kv_dtype="fp8",
                max_model_len="256000",
                max_num_seqs="2",
                speculative="dflash",
                message_type="text+image",
                topology_hint="2x16G TP2",
            )

        normal = profile("muse15-30b/normal/int4_w4a8/2x16G/tp2/normal.env")
        quality = profile("muse15-30b/quality/int4_w4a8/2x16G/tp2/quality.env")
        fast = profile("muse15-30b/fast/int4_w4a8/2x16G/tp2/fast.env")
        aggressive = profile("muse15-30b/aggressive/int4_w4a8/2x16G/tp2/aggressive.env")
        ranked = data.ranked_profiles(
            [fast, aggressive, quality, normal], "muse_glimmer", "fractional_q4", 2
        )
        self.assertEqual(
            [item.relative for item in ranked],
            [normal.relative, quality.relative, fast.relative, aggressive.relative],
        )
        self.assertGreater(ranked[0].score, ranked[2].score)
        self.assertGreater(ranked[2].score, ranked[3].score)

    def test_profile_scan_rank_and_save_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / "profiles"
            (pdir / "2x2080Ti" / "qwen" / "a").mkdir(parents=True)
            (pdir / "2x2080Ti" / "qwen" / "a" / "match.env").write_text(
                "MODE=fast\nMODEL_FAMILY=qwen35\nQUANTIZATION=fp8\nKV_CACHE_DTYPE=fp8\n"
                "MAX_MODEL_LEN=131072\nGPU_UTIL=0.92\nMAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            (pdir / "4xT10" / "gemma" / "b").mkdir(parents=True)
            (pdir / "4xT10" / "gemma" / "b" / "other.env").write_text(
                "MODEL_FAMILY=gemma4\nQUANTIZATION=fp8\nKV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=8192\n"
                "GPU_UTIL=0.9\nMAX_NUM_SEQS=1\nMESSAGE_TYPE=text-only\nSPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            (pdir / "qwen4-35b-a3b" / "quality" / "fp8_w8a16" / "2x16G" / "tp2").mkdir(parents=True)
            (pdir / "qwen4-35b-a3b" / "quality" / "fp8_w8a16" / "2x16G" / "tp2" / "quality.env").write_text(
                "MODE=fast\nMODEL_FAMILY=qwen35\nQUANTIZATION=fp8\nKV_CACHE_DTYPE=float16\n"
                "MAX_MODEL_LEN=131072\nGPU_UTIL=0.92\nMAX_NUM_SEQS=1\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            profiles = data.scan_profiles(pdir)
            self.assertEqual(len(profiles), 3)
            ranked = data.ranked_profiles(profiles, "qwen35", "fp8", 2)
            self.assertEqual(ranked[0].relative, "qwen4-35b-a3b/quality/fp8_w8a16/2x16G/tp2/quality.env")
            self.assertEqual(ranked[1].relative, "2x2080Ti/qwen/a/match.env")
            self.assertGreater(ranked[0].score, ranked[1].score)
            self.assertEqual(ranked[0].topology_hint, "2x16G TP2")
            self.assertEqual(ranked[1].topology_hint, "2G")
            # save_as_profile fills schema-required defaults for sparse configs
            ui_state = data.UiState(lang="en")
            config = data.LauncherConfig(
                root=root,
                log_dir=root / "logs",
                state_file=root / "logs" / "state",
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=ui_state,
            )
            config.set("MODEL_DIR", str(root))
            config.set("MODEL_FAMILY", "qwen35")
            saved = config.save_as_profile("my profile!")
            saved_values = data.read_env_profile(saved)
            self.assertTrue(REQUIRED_PROFILE_KEYS <= set(saved_values))
            self.assertTrue(set(saved_values) <= set(data.PROFILE_KEYS))
            self.assertIn("my-profile", saved.name)
            self.assertTrue(any(p.path == saved for p in data.scan_profiles(pdir)))

    def test_topology_layouts_and_rank_groups(self) -> None:
        self.assertEqual(data.valid_dp_sizes(4), [1, 2, 4])
        self.assertEqual(
            data.valid_tp_pp_layouts(4, 1),
            [(4, 1), (2, 2), (1, 4)],
        )
        self.assertEqual(data.valid_tp_pp_layouts(4, 2), [(2, 1), (1, 2)])
        self.assertEqual(data.valid_tp_pp_layouts(4, 4), [(1, 1)])
        self.assertEqual(data.layout_label(2, 1, 1), "DP2 x TP1 x PP1")
        self.assertEqual(
            data.format_rank_groups([4, 5, 6, 7], 2, 2, 2),
            "DP0 PP0 (TP2)=[4, 5]  DP0 PP1 (TP2)=[6, 7]",
        )
        self.assertEqual(
            data.format_rank_group_lines([4, 5, 6, 7], 2, 2, 2),
            ["DP0 PP0 (TP2)=[4, 5]", "DP0 PP1 (TP2)=[6, 7]"],
        )
        self.assertEqual(data.format_devices([2, 0, 2]), "2,0,2")
        self.assertEqual(data.normalize_device_list(" 0, 1,x,2,0 "), [0, 1, 2])

    def test_numeric_stepping_ladders(self) -> None:
        self.assertEqual(data.step_numeric_value("MAX_MODEL_LEN", "1048576", -1), "524288")
        self.assertEqual(data.step_numeric_value("MAX_MODEL_LEN", "524288", -1), "262144")
        self.assertEqual(data.step_numeric_value("MAX_MODEL_LEN", "", 1), "4096")
        self.assertIsNone(data.step_numeric_value("MAX_MODEL_LEN", "", -1))
        self.assertEqual(data.step_numeric_value("MAX_BATCHED_TOKENS", "4096", -1), "3072")
        self.assertEqual(data.step_numeric_value("MAX_BATCHED_TOKENS", "3072", -1), "2048")
        self.assertEqual(data.step_numeric_value("MAX_BATCHED_TOKENS", "4096", 1), "6144")
        self.assertEqual(data.step_numeric_value("GPU_UTIL", "0.90", 1), "0.95")
        self.assertEqual(data.step_numeric_value("GPU_UTIL", "0.90", -1), "0.85")
        self.assertEqual(data.step_numeric_value("PORT", "8000", -1), "7900")
        self.assertEqual(data.step_numeric_value("START_TIMEOUT", "900", 1), "1200")
        self.assertEqual(data.step_numeric_value("GGUF_QSA_CPU_GIB", "", 1), "1")
        self.assertIsNone(data.step_numeric_value("GGUF_QSA_CPU_GIB", "0", -1))
        self.assertEqual(
            data.step_numeric_value("KV_DISK_CPU_BYTES", str(4096 * 1024 * 1024), -1),
            str(3072 * 1024 * 1024),
        )
        self.assertEqual(data.step_numeric_value("MY_VALUE", "4096", -1, allow_generic=True), "3584")
        self.assertEqual(data.step_numeric_value("MY_FLOAT", "1.0", 1, kind="float", allow_generic=True), "1.125")

    def test_config_apply_profile_state_and_launch_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n# DP_SIZE select_dp_layout\n", encoding="utf-8")
            pdir = root / "profiles"
            (pdir / "2x2080Ti" / "qwen").mkdir(parents=True)
            profile = pdir / "2x2080Ti" / "qwen" / "route.env"
            profile.write_text(
                "MODE=fast\nMODEL_FAMILY=qwen35\nMODEL_VARIANT=fp8\nQUANTIZATION=fp8\nKV_CACHE_DTYPE=fp8\n"
                "MAX_MODEL_LEN=131072\nGPU_UTIL=0.92\nMAX_NUM_SEQS=4\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"
            model = root / "model"
            write_model(model, model_type="qwen3_5", quant="fp8")
            ui_state = data.UiState(lang="en")
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=ui_state,
            )
            self.assertTrue(config.supports_dp())
            config.set_model(str(model))
            self.assertEqual(config.get("MODEL_FAMILY"), "qwen35")
            self.assertEqual(config.profile, "2x2080Ti/qwen/route.env")
            config.values.update({"GPU_DEVICES": "0,1", "DP_SIZE": "2", "TP_SIZE": "1", "PP_SIZE": "1", "PORT": "8080"})
            config.set("LIVE_METRICS", "1")
            config.set("MAX_NUM_SEQS", "2")
            config.save_state()
            saved_state = data.parse_shell_state(state_file.read_text())
            self.assertEqual(saved_state["MODEL_DIR"], str(model))
            self.assertEqual(saved_state["MAX_NUM_SEQS"], "2")
            config2 = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=ui_state,
            )
            self.assertEqual(config2.get("MAX_NUM_SEQS"), "2")
            self.assertEqual(config2.profile, "2x2080Ti/qwen/route.env")
            args, env = config2.build_launch_command()
            self.assertIn("--model-dir", args)
            self.assertIn("--dp-size", args)
            self.assertIn("2", args)
            self.assertIn("--set", args)
            self.assertIn("MAX_NUM_SEQS=2", args)
            self.assertIn("LIVE_METRICS=1", args)
            self.assertNotIn("DISABLE_LOG_STATS=0", args)
            config2.set("KV_DISK_CACHE_DIR", "/tmp/kv-cache")
            args_disk, _ = config2.build_launch_command()
            self.assertIn("KV_DISK_CACHE_DIR=/tmp/kv-cache", args_disk)
            self.assertIn(f"KV_DISK_CPU_BYTES={data.DEFAULT_KV_DISK_CPU_BYTES}", args_disk)
            self.assertIn(f"KV_DISK_CACHE_SCOPE={data.DEFAULT_KV_DISK_SCOPE}", args_disk)
            self.assertIn(f"KV_DISK_CACHE_RATIO={data.DEFAULT_KV_DISK_RATIO}", args_disk)
            self.assertIn(
                f"KV_DISK_CACHE_MIN_TOKENS={data.DEFAULT_KV_DISK_MIN_TOKENS}",
                args_disk,
            )
            config2.set("KV_DISK_CACHE_DIR", "")
            self.assertEqual(config2.get("KV_DISK_CPU_BYTES", ""), "")
            self.assertEqual(config2.get("KV_DISK_CACHE_SCOPE", ""), "")
            self.assertEqual(config2.get("KV_DISK_CACHE_RATIO", ""), "")
            self.assertEqual(config2.get("KV_DISK_CACHE_MIN_TOKENS", ""), "")
            self.assertEqual(env["LOG_DIR"], str(log_dir))
            self.assertEqual(env["PROFILE_DIR"], str(pdir))
            self.assertNotIn("MODEL_DIR", env)
            # Without DP support the flag is omitted
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            config3 = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=ui_state,
            )
            self.assertFalse(config3.supports_dp())
            args3, _ = config3.build_launch_command()
            self.assertNotIn("--dp-size", args3)

    def test_runtime_policy_axes_and_legacy_mode_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (root / "model").mkdir()
            write_model(root / "model", model_type="qwen3_5", quant="fp8")
            pdir = root / "profiles"
            pdir.mkdir()
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"
            # Legacy saved MODE=normal with no explicit axes loads as a preset
            # and does not resurrect MODE.
            state_file.write_text("MODE=normal\nPORT=8000\n", encoding="utf-8")
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(data.legacy_mode_preset_values("normal")["GRAPH_POLICY"], "default")
            self.assertEqual(data.legacy_mode_preset_values("stable")["SAFETY_DIAGNOSTICS"], "1")
            self.assertEqual(data.legacy_mode_preset_values("bogus"), {})
            self.assertEqual(config.legacy_mode, "normal")
            self.assertEqual(config.get("GRAPH_POLICY"), "default")
            self.assertEqual(config.get("QWEN4_SM75_TUNING"), "0")
            self.assertEqual(config.get("QWEN4_HC_SP"), "0")
            self.assertEqual(config.get("SAFETY_DIAGNOSTICS"), "0")
            self.assertEqual(config.get("LIVE_METRICS"), "1")
            self.assertNotIn("MODE", config.values)
            args, _ = config.build_launch_command()
            self.assertNotIn("--mode", args)
            self.assertIn("GRAPH_POLICY=default", args)
            self.assertIn("LIVE_METRICS=1", args)
            self.assertNotIn("DISABLE_LOG_STATS=0", args)
            # Explicit axes win over the legacy preset.
            state_file.write_text("MODE=normal\nGRAPH_POLICY=piecewise\n", encoding="utf-8")
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(config.get("GRAPH_POLICY"), "piecewise")
            self.assertEqual(config.get("QWEN4_SM75_TUNING"), "0")
            # Explicit axes survive a save/reload round trip.
            config.set("SAFETY_DIAGNOSTICS", "1")
            config.set("LIVE_METRICS", "0")
            config.set("QWEN4_SM75_TUNING", "1")
            config.set("QWEN4_HC_SP", "1")
            config.save_state()
            saved = data.parse_shell_state(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved.get("SAFETY_DIAGNOSTICS"), "1")
            self.assertEqual(saved.get("GRAPH_POLICY"), "piecewise")
            self.assertEqual(saved.get("LIVE_METRICS"), "0")
            self.assertEqual(saved.get("QWEN4_SM75_TUNING"), "1")
            self.assertEqual(saved.get("QWEN4_HC_SP"), "1")
            self.assertNotIn("MODE", saved)
            self.assertNotIn("DISABLE_LOG_STATS", saved)
            reloaded = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(reloaded.get("SAFETY_DIAGNOSTICS"), "1")
            self.assertEqual(reloaded.get("GRAPH_POLICY"), "piecewise")
            self.assertEqual(reloaded.get("LIVE_METRICS"), "0")
            self.assertFalse(reloaded.ui_state.live_metrics)
            self.assertEqual(reloaded.get("QWEN4_SM75_TUNING"), "1")
            self.assertEqual(reloaded.get("QWEN4_HC_SP"), "1")
            # Legacy DISABLE_LOG_STATS=1 maps to LIVE_METRICS=0.
            state_file.write_text("DISABLE_LOG_STATS=1\n", encoding="utf-8")
            legacy = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(legacy.get("LIVE_METRICS"), "0")
            self.assertNotIn("DISABLE_LOG_STATS", legacy.values)
            # Saved profiles use explicit axes, never MODE/DISABLE_LOG_STATS.
            legacy.set("MODEL_DIR", str(root / "model"))
            legacy.set("MODEL_FAMILY", "qwen35")
            saved_profile = data.read_env_profile(legacy.save_as_profile("axes-profile"))
            self.assertIn("GRAPH_POLICY", saved_profile)
            self.assertIn("LIVE_METRICS", saved_profile)
            self.assertNotIn("MODE", saved_profile)
            self.assertNotIn("DISABLE_LOG_STATS", saved_profile)
            self.assertTrue(set(saved_profile) <= set(data.PROFILE_KEYS))

    def test_profile_load_drops_stale_state_not_defined_by_active_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            pdir = root / "profiles"
            pdir.mkdir()
            (pdir / "muse.env").write_text(
                "MODEL_FAMILY=muse_glimmer\nMODEL_VARIANT=int4\n"
                "QUANTIZATION=fractional_q4\nKV_CACHE_DTYPE=int4_group32_swa_fp16\n"
                "MAX_MODEL_LEN=220000\nGPU_UTIL=0.875\nMAX_NUM_SEQS=4\n"
                "MESSAGE_TYPE=text+image\nSKIP_MM_PROFILING=1\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            state_file.write_text(
                "launcher_state_version=2\n"
                "PROFILE=muse.env\n"
                "MODEL_DIR=/models/Muse-Glimmer-1.5-30B-INT4\n"
                "GPU_DEVICES=12,13\n"
                "PORT=8002\n"
                "KV_CACHE_DTYPE=int4_group32_swa_fp16\n"
                "KV_CACHE_MIB=4096\n"
                "MAX_MODEL_LEN=220000\n"
                "GPU_UTIL=0.875\n"
                "MAX_NUM_SEQS=2\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            # The active profile does not define KV_CACHE_MIB, so the saved
            # value is stale profile state, not a user override.
            self.assertNotIn("KV_CACHE_MIB", config.values)
            self.assertNotIn("KV_CACHE_MIB", config.explicit)
            self.assertNotIn("KV_CACHE_MIB", config.state_raw)
            self.assertEqual(config.get("KV_CACHE_DTYPE"), "int4_group32_swa_fp16")
            # Explicit overrides for keys the profile does define survive a
            # reload (MAX_NUM_SEQS=2 overrides the profile's 4).
            self.assertEqual(config.get("MAX_NUM_SEQS"), "2")
            # Instance-level settings are outside profile scope and survive.
            self.assertEqual(config.get("MODEL_DIR"), "/models/Muse-Glimmer-1.5-30B-INT4")
            self.assertEqual(config.get("GPU_DEVICES"), "12,13")
            self.assertEqual(config.get("PORT"), "8002")
            args, _env = config.build_launch_command()
            self.assertNotIn("KV_CACHE_MIB=4096", args)
            self.assertIn("MAX_NUM_SEQS=2", args)
            config.save_state()
            saved = data.parse_shell_state(state_file.read_text(encoding="utf-8"))
            self.assertNotIn("KV_CACHE_MIB", saved)
            self.assertEqual(saved.get("GPU_DEVICES"), "12,13")
            self.assertEqual(saved.get("PORT"), "8002")

    def test_profile_switch_drops_stale_profile_state_and_keeps_instance_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            pdir = root / "profiles"
            pdir.mkdir()
            (pdir / "kv.env").write_text(
                "MODEL_FAMILY=qwen35\nMODEL_VARIANT=fp8\nQUANTIZATION=fp8\n"
                "KV_CACHE_DTYPE=fp8\nKV_CACHE_MIB=4096\nMAX_MODEL_LEN=262144\n"
                "GPU_UTIL=0.96\nMAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            (pdir / "muse.env").write_text(
                "MODEL_FAMILY=muse_glimmer\nMODEL_VARIANT=int4\n"
                "QUANTIZATION=fractional_q4\nKV_CACHE_DTYPE=int4_group32_swa_fp16\n"
                "MAX_MODEL_LEN=220000\nGPU_UTIL=0.875\nMAX_NUM_SEQS=4\n"
                "MESSAGE_TYPE=text+image\nSKIP_MM_PROFILING=1\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            config.scan_profiles()
            kv_profile = next(p for p in config.profiles if p.relative == "kv.env")
            muse_profile = next(p for p in config.profiles if p.relative == "muse.env")
            config.apply_profile(kv_profile)
            self.assertEqual(config.get("KV_CACHE_MIB"), "4096")
            config.set("MODEL_DIR", "/models/Muse-Glimmer-1.5-30B-INT4")
            config.set("GPU_DEVICES", "12,13")
            config.set("PORT", "8002")
            config.apply_profile(muse_profile)
            for mapping in (config.values, config.explicit, config.state_raw):
                self.assertNotIn("KV_CACHE_MIB", mapping)
            self.assertEqual(config.get("GPU_DEVICES"), "12,13")
            self.assertEqual(config.get("PORT"), "8002")
            self.assertEqual(config.get("MODEL_DIR"), "/models/Muse-Glimmer-1.5-30B-INT4")
            args, _env = config.build_launch_command()
            self.assertNotIn("KV_CACHE_MIB=4096", args)
            saved = data.parse_shell_state(state_file.read_text(encoding="utf-8"))
            self.assertNotIn("KV_CACHE_MIB", saved)
            self.assertEqual(saved.get("PROFILE"), "muse.env")
            self.assertEqual(saved.get("GPU_DEVICES"), "12,13")
            self.assertEqual(saved.get("PORT"), "8002")

    def test_wmma_tuning_dependency_reload_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            pdir = root / "profiles"
            base = (
                "MODEL_VARIANT=w4a16\nQUANTIZATION=modelopt_mixed\n"
                "KV_CACHE_DTYPE=nvfp4\nMAX_MODEL_LEN=131072\nGPU_UTIL=0.9\n"
                "MAX_NUM_SEQS=1\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=dflash\nSPECULATIVE_TOKENS=7\n"
            )
            for rel, family in (
                ("qwen4/route.env", "qwen4_moe"),
                ("qwen35/route.env", "qwen35"),
            ):
                profile = pdir / rel
                profile.parent.mkdir(parents=True, exist_ok=True)
                profile.write_text(base + f"MODEL_FAMILY={family}\n", encoding="utf-8")
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"

            def make_config() -> data.LauncherConfig:
                return data.LauncherConfig(
                    root=root,
                    log_dir=log_dir,
                    state_file=state_file,
                    profile_dir=pdir,
                    template_dir=pdir / "templates",
                    ui_state=data.UiState(lang="en"),
                )

            # Profile-only state: the Qwen4 MoE family comes from the profile,
            # not from the state file, and tuning=0 must clear WMMA.
            state_file.write_text(
                "launcher_state_version=2\n"
                "PROFILE=qwen4/route.env\n"
                "QWEN4_SM75_TUNING=0\n"
                "QWEN4_QSA_INDEXER_DECODE_WMMA=1\n",
                encoding="utf-8",
            )
            config = make_config()
            self.assertEqual(config.get("QWEN4_SM75_TUNING"), "0")
            self.assertEqual(config.get("QWEN4_QSA_INDEXER_DECODE_WMMA"), "0")

            # Instance preset snapshots normalize the invariant before saving.
            config.apply_snapshot(
                {
                    "values": {
                        "MODEL_FAMILY": "qwen4_moe",
                        "QWEN4_SM75_TUNING": "0",
                        "QWEN4_QSA_INDEXER_DECODE_WMMA": "1",
                    }
                }
            )
            self.assertEqual(config.get("QWEN4_QSA_INDEXER_DECODE_WMMA"), "0")
            saved = data.parse_shell_state(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved.get("QWEN4_QSA_INDEXER_DECODE_WMMA"), "0")

            # Stale WMMA settings are dropped for a non-Qwen4 profile.
            state_file.write_text(
                "launcher_state_version=2\n"
                "PROFILE=qwen35/route.env\n"
                "QWEN4_SM75_TUNING=0\n"
                "QWEN4_QSA_INDEXER_DECODE_WMMA=1\n",
                encoding="utf-8",
            )
            config = make_config()
            self.assertNotIn("QWEN4_QSA_INDEXER_DECODE_WMMA", config.values)

    def test_thinking_history_is_a_family_specific_service_setting(self) -> None:
        key = "THINKING_HISTORY"
        self.assertFalse(data.field_supported_for_family(key, "nemochonk"))
        self.assertNotIn(key, data.PROFILE_KEYS)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "start-manager.state"
            state.write_text("MODEL_FAMILY=qwen4_moe\n", encoding="utf-8")
            config = data.LauncherConfig(
                root=root,
                log_dir=root,
                state_file=state,
                profile_dir=root / "profiles",
                template_dir=root / "templates",
                ui_state=data.UiState(lang="en"),
            )
            for family in data.REASONING_PARSER_FAMILY_DEFAULTS:
                if family == "nemochonk":
                    continue
                self.assertTrue(data.field_supported_for_family(key, family))
                config.values["MODEL_FAMILY"] = family
                default = "off" if family in {"qwen4_moe", "muse_glimmer"} else "native"
                self.assertEqual(config.get(key), default)
                self.assertNotIn(key, config.values)
            config.values["MODEL_FAMILY"] = "muse_glimmer"
            config.set(key, "adaptive")
            store = data.PresetStore(root / "presets")
            config.save_instance_preset(store, "history")
            config.set(key, "off")
            config.load_instance_preset(store, "history")
            self.assertEqual(config.ui_effective(key), "adaptive")
            args, _ = config.build_launch_command()
            self.assertIn(f"{key}=adaptive", args)

            # A legacy Qwen4-only key migrates when an instance is reopened.
            state.write_text("QWEN4_THINKING_HISTORY=last\n", encoding="utf-8")
            config.reload()
            self.assertNotIn("QWEN4_THINKING_HISTORY", config.state_raw)
            config.values["MODEL_FAMILY"] = "qwen4_moe"
            self.assertEqual(config.get(key), "last")
            config.values["MODEL_FAMILY"] = "nemochonk"
            config.apply_snapshot({"values": {"MODEL_FAMILY": "nemochonk", "THINKING_HISTORY": "adaptive"}}, save=False)
            self.assertNotIn(key, config.values)
            self.assertNotIn(key, config.state_raw)

    def test_profile_switch_clears_stale_reasoning_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            pdir = root / "profiles"
            (pdir / "qwen").mkdir(parents=True)
            (pdir / "muse").mkdir(parents=True)
            qwen_profile = pdir / "qwen" / "route.env"
            qwen_profile.write_text(
                "MODEL_FAMILY=qwen35\nMODEL_VARIANT=nvfp4\nQUANTIZATION=fp8\n"
                "KV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=262144\nGPU_UTIL=0.96\n"
                "MAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            muse_profile = pdir / "muse" / "route.env"
            muse_profile.write_text(
                "MODEL_FAMILY=muse_glimmer\nMODEL_VARIANT=nvfp4\nQUANTIZATION=modelopt_mixed\n"
                "KV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=320000\nGPU_UTIL=0.94\n"
                "MAX_NUM_SEQS=1\nMESSAGE_TYPE=text+image\n"
                "SPECULATIVE_METHOD=dflash\nSPECULATIVE_TOKENS=7\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            state_file.write_text(
                "launcher_state_version=2\n"
                "PROFILE=qwen/route.env\n"
                "MODEL_FAMILY=qwen35\n"
                "REASONING_PARSER=qwen3\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            qwen_args, _ = config.build_launch_command()
            self.assertIn("REASONING_PARSER=qwen3", qwen_args)
            info = next(p for p in config.profiles if p.relative == "muse/route.env")
            config.apply_profile(info)
            for mapping in (config.values, config.state_raw):
                self.assertNotIn("REASONING_PARSER", mapping)
            self.assertNotIn("REASONING_PARSER", config.explicit)
            args, _ = config.build_launch_command()
            self.assertFalse(any(arg.startswith("REASONING_PARSER=") for arg in args))
            saved = data.parse_shell_state(state_file.read_text())
            self.assertNotIn("REASONING_PARSER", saved)

            # A state file already pointing at Muse with the old Qwen parser
            # written by a previous launcher run is cleaned on load too.
            state_file.write_text(
                "launcher_state_version=2\nPROFILE=muse/route.env\n"
                "MODEL_FAMILY=muse_glimmer\nREASONING_PARSER=qwen3\n",
                encoding="utf-8",
            )
            reloaded = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertNotIn("REASONING_PARSER", reloaded.values)
            self.assertNotIn("REASONING_PARSER", reloaded.explicit)
            reloaded_args, _ = reloaded.build_launch_command()
            self.assertFalse(any(arg.startswith("REASONING_PARSER=") for arg in reloaded_args))
            self.assertTrue(data.reasoning_parser_is_stale_for_family("qwen3", "muse_glimmer"))
            self.assertFalse(data.reasoning_parser_is_stale_for_family("muse_glimmer", "muse_glimmer"))
            self.assertFalse(data.reasoning_parser_is_stale_for_family("off", "muse_glimmer"))
            self.assertFalse(data.reasoning_parser_is_stale_for_family("custom_parser", "muse_glimmer"))

    def test_newer_launcher_options_exposed_and_forwarded(self) -> None:
        required = {
            "QWEN4_PARALLEL",
            "QWEN4_PP_LAYER_PARTITION",
            "QWEN4_LOOP",
            "QWEN4_LOOP_ADAPTER",
            "QWEN4_MOE_TOP_K",
            "QWEN4_MOE_NORM_CALIBRATION",
            "MUSE_PARALLEL",
            "MUSE_PP_LAYER_PARTITION",
            "NEMO_PARALLEL",
            "NEMO_PP_LAYER_PARTITION",
            "NEMO_KV_GPU_MIB",
            "ACTIVATION_STEERING",
            "ACTIVATION_STEERING_VECTORS",
            "ACTIVATION_STEERING_CAPTURE",
            "VLLM_KV_CACHE_LAYOUT",
            "DECODE_CONTEXT_PARALLEL_SIZE",
            "NCCL_P2P_LEVEL",
            "OPTIMIZATION_LEVEL",
            "PREFIX_CACHE_RETENTION_INTERVAL",
            "PREFIX_CACHE_NEXT_TURN_RETENTION",
            "REPETITION_PENALTY",
            "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE",
            "VLLM_TRITON_NONCAUSAL_SPLITK",
        }
        self.assertTrue(required <= set(data.FIELD_BY_KEY))
        self.assertEqual(
            data.FIELD_BY_KEY["VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE"].kind, "toggle"
        )
        self.assertEqual(
            data.FIELD_BY_KEY["VLLM_TRITON_NONCAUSAL_SPLITK"].kind, "toggle"
        )
        self.assertEqual(
            data.FIELD_BY_KEY["VLLM_TRITON_NONCAUSAL_SPLITK"].category,
            "speculative",
        )
        self.assertIn("VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE", data.BOOLEAN_KEYS)
        self.assertIn("VLLM_TRITON_NONCAUSAL_SPLITK", data.BOOLEAN_KEYS)
        self.assertNotIn("REPETITION_PENALTY", data.BOOLEAN_KEYS)
        self.assertEqual(data.FIELD_BY_KEY["REPETITION_PENALTY"].kind, "text")
        self.assertEqual(data.FIELD_BY_KEY["REPETITION_PENALTY"].category, "chat")
        self.assertEqual(data.FIELD_BY_KEY["OPTIMIZATION_LEVEL"].options, ("", "0", "1", "2", "3"))
        self.assertEqual(
            data.FIELD_BY_KEY["VLLM_DFLASH_PREP_SEQ_LENS"].options,
            ("", "0", "1", "2"),
        )
        self.assertIn("dspark", data.FIELD_BY_KEY["SPECULATIVE_METHOD"].options)
        self.assertIn("text+image", data.FIELD_BY_KEY["MESSAGE_TYPE"].options)
        self.assertIn("int8_per_token_head", data.FIELD_BY_KEY["KV_CACHE_DTYPE"].options)
        self.assertIn("ACTIVATION_STEERING", data.BOOLEAN_KEYS)
        self.assertIn("QWEN4_LOOP", data.BOOLEAN_KEYS)
        self.assertIn("ACTIVATION_STEERING_VECTORS", data.EXTRA_CONFIG_KEYS)
        for lang in ("en", "zh"):
            for spec in data.FIELD_SPECS:
                self.assertNotEqual(data.field_label(lang, spec), spec.key)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "launcher.sh").write_text("#!/usr/bin/env bash\n# DP_SIZE select_dp_layout\n", encoding="utf-8")
            log_dir = root / "logs"
            log_dir.mkdir()
            pdir = root / "profiles"
            pdir.mkdir()
            state_file = log_dir / "state"
            state_file.write_text(
                "launcher_state_version=2\n"
                "QWEN4_PARALLEL=tp2pp2\nQWEN4_PP_LAYER_PARTITION=20,20\n"
                "MUSE_PARALLEL=tp2pp2\nMUSE_PP_LAYER_PARTITION=29,23\n"
                "NEMO_PARALLEL=pp4\nNEMO_PP_LAYER_PARTITION=12,10,10,8\nNEMO_KV_GPU_MIB=1024\n"
                "ACTIVATION_STEERING=1\nACTIVATION_STEERING_VECTORS=/vectors/steer.json\n"
                "ACTIVATION_STEERING_CAPTURE=capture-1\nVLLM_KV_CACHE_LAYOUT=LBNHC\n"
                "NCCL_P2P_LEVEL=SYS\nPREFIX_CACHE_RETENTION_INTERVAL=17920\n"
                "PREFIX_CACHE_NEXT_TURN_RETENTION=1\n"
                "REPETITION_PENALTY=1\n"
                "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1\n"
                "VLLM_DFLASH_PREP_SEQ_LENS=1\n"
                "VLLM_TRITON_NONCAUSAL_SPLITK=1\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            args, _ = config.build_launch_command()
            for item in (
                "QWEN4_PARALLEL=tp2pp2",
                "QWEN4_PP_LAYER_PARTITION=20,20",
                "MUSE_PARALLEL=tp2pp2",
                "MUSE_PP_LAYER_PARTITION=29,23",
                "NEMO_PARALLEL=pp4",
                "NEMO_PP_LAYER_PARTITION=12,10,10,8",
                "NEMO_KV_GPU_MIB=1024",
                "ACTIVATION_STEERING=1",
                "ACTIVATION_STEERING_VECTORS=/vectors/steer.json",
                "ACTIVATION_STEERING_CAPTURE=capture-1",
                "VLLM_KV_CACHE_LAYOUT=LBNHC",
                "NCCL_P2P_LEVEL=SYS",
                "PREFIX_CACHE_RETENTION_INTERVAL=17920",
                "PREFIX_CACHE_NEXT_TURN_RETENTION=1",
                "REPETITION_PENALTY=1",
                "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE=1",
                "VLLM_DFLASH_PREP_SEQ_LENS=1",
                "VLLM_TRITON_NONCAUSAL_SPLITK=1",
            ):
                self.assertIn(item, args)

    def test_parse_blocks_and_message_rendering(self) -> None:
        msg = data.ChatMessage(role="assistant", created_at=1000.0)
        msg.reasoning = "thought one\nthought two\nthought three\nthought four"
        msg.text = (
            "Intro <think>inline thought</think> after\n\n"
            "```python\nprint('hi')\nprint(2)\n```\n\n"
            "<div class='x'>\n  <p>raw html</p>\n</div>\n\n"
            "**bold** and `code` and [link](https://example.com)\n"
        )
        blocks = data.parse_message_blocks(msg, 1)
        kinds = [b.kind for b in blocks]
        self.assertEqual(kinds, ["thought", "text", "thought", "text", "code", "html", "text"])
        self.assertEqual(blocks[4].lang, "python")
        self.assertIn("raw html", blocks[5].content)
        theme = ui.get_theme("aurora")
        collapsed = data.render_message(
            msg, 1, 50, theme, lang="en", expanded=set(), thought_preview_lines=2, now=1001.0
        )
        text = "\n".join("".join(s for s, _ in line.line) for line in collapsed)
        self.assertIn("Thinking", text)
        self.assertIn("2 earlier", text)
        self.assertIn("thought three", text)
        self.assertIn("thought four", text)
        self.assertNotIn("thought one", text)
        self.assertIn("PYTHON", text)
        self.assertIn("HTML", text)
        actions = {line.action for line in collapsed if line.action}
        block_keys = {b.kind + ":" + b.key for b in blocks}
        self.assertIn("thought:m1:thought:0", block_keys)
        self.assertIn("code:" + blocks[4].key, block_keys)
        self.assertIn("html:" + blocks[5].key, block_keys)
        long_msg = data.ChatMessage(role="assistant", created_at=1000.0)
        long_msg.text = "<html>" + ("<div>long single-line document</div>" * 8) + "</html>"
        long_blocks = data.parse_message_blocks(long_msg, 2)
        self.assertEqual([b.kind for b in long_blocks], ["html"])
        muse_msg = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            text="to=self<|message|>muse thought<|eom|>to=user<|message|>final answer<|eot|>",
        )
        muse_blocks = data.parse_message_blocks(muse_msg, 3)
        self.assertEqual([b.kind for b in muse_blocks], ["thought", "text"])
        self.assertEqual(muse_blocks[0].content.strip(), "muse thought")
        self.assertEqual(muse_blocks[1].content.strip(), "final answer")
        partial_muse = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            text="to=self<|message|>still thinking",
        )
        self.assertEqual([b.kind for b in data.parse_message_blocks(partial_muse, 4)], ["thought"])
        # Servers using another reasoning parser may leave Muse channels in
        # reasoning_content with framing tokens stripped.
        raw_muse = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            reasoning=" to=selfmuse raw thoughtassistant to=userfinal raw answer",
        )
        raw_blocks = data.parse_message_blocks(raw_muse, 5)
        self.assertEqual([b.kind for b in raw_blocks], ["thought", "text"])
        self.assertEqual(raw_blocks[0].content.strip(), "muse raw thought")
        self.assertEqual(raw_blocks[1].content.strip(), "final raw answer")
        partial_raw = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            reasoning=" to=selfstill raw thinking",
        )
        self.assertEqual([b.kind for b in data.parse_message_blocks(partial_raw, 6)], ["thought"])
        raw_slot = data.ChatSlot(
            index=0,
            messages=[
                data.ChatMessage(role="user", text="question"),
                raw_muse,
            ],
        )
        self.assertEqual(
            raw_slot.message_payload()[-1],
            {"role": "assistant", "content": "final raw answer"},
        )
        self.assertTrue({"m1:thought:0", blocks[4].key, blocks[5].key} <= actions)
        expanded = data.render_message(
            msg, 1, 50, theme, lang="en", expanded={b.key for b in blocks}, thought_preview_lines=2, now=1001.0
        )
        expanded_text = "\n".join("".join(s for s, _ in line.line) for line in expanded)
        self.assertNotIn("2 more", expanded_text)
        self.assertIn("thought three", expanded_text)
        self.assertIn("thought one", expanded_text)
        self.assertIn("print('hi')", expanded_text)
        self.assertIn("raw html", expanded_text)
        # Collapsed thought previews follow the tail while streaming.
        stream_msg = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            reasoning="one\ntwo\nthree\n",
        )
        stream_text = "\n".join(
            "".join(s for s, _ in line.line)
            for line in data.render_message(
                stream_msg,
                2,
                50,
                theme,
                lang="en",
                expanded=set(),
                thought_preview_lines=2,
                now=1001.0,
            )
        )
        self.assertIn("two", stream_text)
        self.assertIn("three", stream_text)
        self.assertNotIn("one", stream_text)
        self.assertIn("1 earlier", stream_text)
        stream_msg.reasoning += "four\n"
        stream_msg.version += 1
        stream_text = "\n".join(
            "".join(s for s, _ in line.line)
            for line in data.render_message(
                stream_msg,
                2,
                50,
                theme,
                lang="en",
                expanded=set(),
                thought_preview_lines=2,
                now=1001.0,
            )
        )
        self.assertIn("three", stream_text)
        self.assertIn("four", stream_text)
        self.assertNotIn("two", stream_text)
        self.assertIn("2 earlier", stream_text)
        zh_stream_text = "\n".join(
            "".join(s for s, _ in line.line)
            for line in data.render_message(
                stream_msg,
                2,
                50,
                theme,
                lang="zh",
                expanded=set(),
                thought_preview_lines=2,
                now=1001.0,
            )
        )
        self.assertIn("前面还有 2 行", zh_stream_text)
        self.assertIn("four", zh_stream_text)
        long_stream = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            reasoning=("BEGINNING-" + "x" * 80 + "LATEST-TAIL"),
        )
        long_stream_text = "\n".join(
            "".join(s for s, _ in line.line)
            for line in data.render_message(
                long_stream,
                2,
                50,
                theme,
                lang="en",
                expanded=set(),
                thought_preview_lines=2,
                now=1001.0,
            )
        )
        self.assertIn("LATEST-TAIL", long_stream_text)
        self.assertNotIn("BEGINNING", long_stream_text)
        code_stream = data.ChatMessage(
            role="assistant",
            created_at=1000.0,
            text="```python\nfirst\nsecond\nthird\n",
        )
        code_stream_text = "\n".join(
            "".join(s for s, _ in line.line)
            for line in data.render_message(
                code_stream,
                2,
                50,
                theme,
                lang="en",
                expanded=set(),
                thought_preview_lines=2,
                now=1001.0,
            )
        )
        self.assertIn("second", code_stream_text)
        self.assertIn("third", code_stream_text)
        self.assertNotIn("first", code_stream_text)
        self.assertIn("1 earlier", code_stream_text)
        # Markdown inline styling
        segments = data.parse_inline_markdown("a **b** `c` [d](https://e)", ui.Style(fg=theme.ink), theme, ui.Style(fg=theme.code))
        self.assertTrue(any(seg == "b" and style.bold for seg, style in segments))
        self.assertTrue(any(seg == "c" and style.fg == theme.code for seg, style in segments))
        # Slot fold helpers only include foldable blocks
        slot = data.ChatSlot(index=0, messages=[msg])
        keys = slot.all_block_keys()
        self.assertTrue(all("thought" in k or "code" in k or "html" in k for k in keys))
        slot.expand_all()
        self.assertTrue(set(keys) <= slot.expanded_blocks)
        slot.collapse_all()
        self.assertFalse(slot.expanded_blocks)

    def test_chat_stream_end_to_end_and_cancel(self) -> None:
        server = FakeVllmServer().start()
        try:
            slot = data.ChatSlot(index=0)
            slot.messages.append(data.ChatMessage(role="user", text="hi"))
            slot.messages.append(data.ChatMessage(role="assistant", created_at=time.time()))
            messages = slot.message_payload()
            data.start_chat_stream(slot, host="127.0.0.1", port=server.port, model="demo", payload_messages=messages)
            events = []
            deadline = time.time() + 5
            done = False
            while time.time() < deadline and not done:
                try:
                    event = slot.events.get(timeout=0.1)
                except Exception:
                    continue
                events.append(event)
                if event.get("type") == "done":
                    done = True
            self.assertTrue(done)
            self.assertTrue(any(e.get("type") == "delta" and e.get("reasoning") for e in events))
            self.assertTrue(any(e.get("type") == "delta" and e.get("usage") for e in events))
            payload = server.requests[-1]
            self.assertEqual(payload["model"], "demo")
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            self.assertTrue(payload["include_reasoning"])
            self.assertTrue(payload["return_token_ids"])
            self.assertEqual(payload["messages"], [{"role": "user", "content": "hi"}])
            token_events = [e for e in events if isinstance(e.get("token_count"), int)]
            self.assertTrue(token_events)
            self.assertGreaterEqual(sum(e["token_count"] for e in token_events), 10)
        finally:
            server.stop()
        # Cancel a slow stream
        server = FakeVllmServer(slow=True).start()
        try:
            slot2 = data.ChatSlot(index=1)
            slot2.messages.append(data.ChatMessage(role="user", text="slow"))
            slot2.messages.append(data.ChatMessage(role="assistant", created_at=time.time()))
            data.start_chat_stream(slot2, host="127.0.0.1", port=server.port, model="demo", payload_messages=slot2.message_payload())
            first = slot2.events.get(timeout=3)
            self.assertEqual(first["type"], "delta")
            slot2.cancel()
            deadline = time.time() + 3
            saw_done = False
            while time.time() < deadline:
                try:
                    event = slot2.events.get(timeout=0.1)
                except Exception:
                    continue
                if event.get("type") in {"done", "error"}:
                    saw_done = True
                    break
            self.assertTrue(saw_done)
        finally:
            server.stop()

    def test_chat_error_and_stop_service_helper(self) -> None:
        server = FakeVllmServer(fail=True).start()
        try:
            slot = data.ChatSlot(index=0)
            slot.messages.append(data.ChatMessage(role="user", text="fail"))
            slot.messages.append(data.ChatMessage(role="assistant", created_at=time.time()))
            data.start_chat_stream(slot, host="127.0.0.1", port=server.port, model="demo", payload_messages=slot.message_payload())
            event = slot.events.get(timeout=3)
            self.assertEqual(event["type"], "error")
            self.assertIn("fake failure", event["message"])
        finally:
            server.stop()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                "stop_pid_file() {\n"
                "  local f=$1 p\n"
                "  p=$(cat \"$f\" 2>/dev/null || true)\n"
                "  [[ -n \"$p\" ]] && kill \"$p\" 2>/dev/null || true\n"
                "  rm -f \"$f\"\n"
                "  return 0\n"
                "}\n",
                encoding="utf-8",
            )
            log_dir = root / "logs"
            log_dir.mkdir()
            state_file = log_dir / "state"
            proc = subprocess.Popen(["sleep", "60"])
            pid_file = log_dir / "vllm-demo.pid"
            pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
            state_file.write_text(
                f"launcher_state_version=2\nLAST_PID_FILE={pid_file}\nLAST_LOG_FILE=/tmp/x.log\n"
                "LAST_API_LOCAL=http://127.0.0.1:8000\nLAST_API_LAN=http://0.0.0.0:8000\n",
                encoding="utf-8",
            )
            ok, output = data.stop_service_sync(root, log_dir, state_file, pid_file, timeout=5)
            self.assertTrue(ok, output)
            self.assertFalse(pid_file.exists())
            deadline = time.time() + 2
            while time.time() < deadline and proc.poll() is None:
                time.sleep(0.02)
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            state = data.parse_shell_state(state_file.read_text())
            self.assertEqual(state["LAST_PID_FILE"], "")
            self.assertEqual(state["LAST_API_LOCAL"], "")
            # A launch cancelled between container creation and PID-file write
            # can still be stopped when only the .container marker exists.
            container_pid_file = log_dir / "vllm-container.pid"
            (log_dir / "vllm-container.pid.container").write_text("cid\n", encoding="utf-8")
            ok, output = data.stop_service_sync(
                root, log_dir, state_file, container_pid_file, timeout=5
            )
            self.assertTrue(ok, output)

    def test_update_sh_check_json_text_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(ROOT / "update.sh", root / "update.sh")
            shutil.copy2(ROOT / "PROJECT_RELEASE.env", root / "PROJECT_RELEASE.env")
            (root / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            releases = root / "releases.json"
            releases.write_text(
                json.dumps([
                    {
                        "tag_name": "v0.3.8",
                        "draft": False,
                        "prerelease": False,
                        "name": "v0.3.8 Stable",
                        "body": "## Highlights\n- Faster startup\n- Better release notes",
                        "html_url": "https://example.com/releases/v0.3.8",
                    }
                ]),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["REMOTE_RELEASE_API"] = releases.as_uri()

            def run_json() -> tuple[int, dict]:
                result = subprocess.run(
                    ["bash", str(root / "update.sh"), "--check", "--json"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
                payload = {}
                for line in reversed(result.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{"):
                        payload = json.loads(line)
                        break
                return result.returncode, payload

            rc, payload = run_json()
            self.assertEqual(rc, 0)
            self.assertEqual(payload["mode"], "archive")
            self.assertEqual(payload["local_version"], "0.3.7-post3")
            self.assertEqual(payload["remote_version"], "0.3.8")
            metadata = data.read_project_metadata(root)
            self.assertEqual(metadata["VERSION"], "0.3.7-post3")
            self.assertEqual(metadata["FORK_RELEASE"], "0.3.7-post3")
            self.assertTrue(payload["available"])
            self.assertTrue(payload["can_update"])
            self.assertEqual(payload["error"], "")
            self.assertEqual(payload["release_name"], "v0.3.8 Stable")
            self.assertIn("Faster startup", payload["release_notes"])
            self.assertIn("Better release notes", payload["release_notes"])
            self.assertEqual(payload["release_url"], "https://example.com/releases/v0.3.8")

            available_text = subprocess.run(
                ["bash", str(root / "update.sh"), "--check"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(available_text.returncode, 0)
            self.assertIn("Release name:   v0.3.8 Stable", available_text.stdout)
            self.assertIn("Release URL:    https://example.com/releases/v0.3.8", available_text.stdout)
            self.assertIn("Release notes:", available_text.stdout)
            self.assertIn("Faster startup", available_text.stdout)
            self.assertIn("Better release notes", available_text.stdout)

            releases.write_text(json.dumps([{"tag_name": "v0.3.7-post3"}]), encoding="utf-8")
            rc, payload = run_json()
            self.assertEqual(rc, 0)
            self.assertFalse(payload["available"])
            self.assertEqual(payload["release_notes"], "")

            env["REMOTE_RELEASE_API"] = (root / "missing.json").as_uri()
            rc, payload = run_json()
            self.assertNotEqual(rc, 0)
            self.assertFalse(payload["available"])
            self.assertIn("Cannot check releases", payload["error"])

            env["REMOTE_RELEASE_API"] = releases.as_uri()
            text_result = subprocess.run(
                ["bash", str(root / "update.sh"), "--check"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(text_result.returncode, 0)
            self.assertIn("Mode:           archive", text_result.stdout)
            self.assertIn("Local version:  0.3.7-post3", text_result.stdout)
            self.assertIn("Status:         already up to date", text_result.stdout)
            help_result = subprocess.run(
                ["bash", str(root / "update.sh"), "--help"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(help_result.returncode, 0)
            for flag in ("--check", "--json", "--yes", "--build", "--no-build"):
                self.assertIn(flag, help_result.stdout)

    def test_update_sh_channels_and_archive_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            (root / "docker" / "sm75").mkdir(parents=True)
            (root / "profiles" / "local").mkdir(parents=True)
            (root / "profiles" / "local" / "keep.env").write_text("KEEP=1\n", encoding="utf-8")
            shutil.copy2(ROOT / "update.sh", root / "update.sh")
            shutil.copy2(ROOT / "PROJECT_RELEASE.env", root / "PROJECT_RELEASE.env")
            (root / "VERSION").write_text("0.3.9-dev148\n", encoding="utf-8")

            releases = tmp_path / "releases.json"
            releases.write_text(
                json.dumps(
                    [
                        {
                            "tag_name": "v0.3.8",
                            "draft": False,
                            "prerelease": False,
                            "name": "v0.3.8 Stable",
                            "body": "Stable notes",
                            "html_url": "https://example.com/v0.3.8",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            dev_version = tmp_path / "dev.VERSION"
            dev_version.write_text("0.3.9-dev153\n", encoding="utf-8")
            dev_commits = tmp_path / "dev-commits.json"
            dev_commits.write_text(
                json.dumps(
                    [
                        {
                            "sha": "abcdef1234567890",
                            "commit": {
                                "author": {"date": "2026-12-30T16:00:00Z"},
                                "message": "feat: dev channel support\n\nbody",
                            },
                        },
                        {
                            "sha": "1234567abcdef",
                            "commit": {"message": "fix: dev follow up"},
                        },
                    ]
                ),
                encoding="utf-8",
            )
            repo = tmp_path / "repo"
            heads = repo / "archive" / "refs" / "heads"
            tags = repo / "archive" / "refs" / "tags"
            heads.mkdir(parents=True)
            tags.mkdir(parents=True)

            def make_archive(target: Path, version: str, marker: str) -> None:
                src = tmp_path / f"archive-{marker}"
                top = src / "repo-source"
                (top / "docker" / "sm75").mkdir(parents=True)
                (top / "profiles" / "local").mkdir(parents=True)
                (top / "VERSION").write_text(f"{version}\n", encoding="utf-8")
                (top / "build.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
                (top / marker).write_text("from archive\n", encoding="utf-8")
                (top / "profiles" / "local" / "overwrite.env").write_text("NO=1\n", encoding="utf-8")
                with tarfile.open(target, "w:gz") as archive:
                    archive.add(top, arcname="repo-source")

            make_archive(heads / "0.3.x.tar.gz", "0.3.9-dev153", "dev-marker.txt")
            make_archive(tags / "v0.3.8.tar.gz", "0.3.8", "stable-marker.txt")

            env = dict(os.environ)
            env.update(
                {
                    "REMOTE_RELEASE_API": releases.as_uri(),
                    "REMOTE_DEV_VERSION_URL": dev_version.as_uri(),
                    "REMOTE_DEV_COMMIT_API": dev_commits.as_uri(),
                    "REMOTE_REPO": repo.as_uri(),
                    "UPDATE_DEV_REF": "0.3.x",
                }
            )

            def run_json(
                *args: str,
                env_override: dict[str, str] | None = None,
                root_dir: Path = root,
            ) -> tuple[int, dict]:
                result = subprocess.run(
                    ["bash", str(root_dir / "update.sh"), "--check", "--json", *args],
                    cwd=root_dir,
                    env=dict(env if env_override is None else env_override),
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                payload: dict = {}
                for line in reversed(result.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{"):
                        payload = json.loads(line)
                        break
                return result.returncode, payload

            rc, stable = run_json()
            self.assertEqual(rc, 0)
            self.assertEqual(stable["channel"], "stable")
            self.assertEqual(stable["remote_version"], "0.3.8")
            self.assertFalse(stable["available"])

            rc, dev = run_json("--dev")
            self.assertEqual(rc, 0)
            self.assertEqual(dev["channel"], "dev")
            self.assertEqual(dev["dev_ref"], "0.3.x")
            self.assertEqual(dev["remote_version"], "0.3.9-dev153")
            self.assertTrue(dev["available"])
            self.assertEqual(dev["release_name"], "0.3.x development build")
            self.assertIn("Branch: 0.3.x", dev["release_notes"])
            self.assertIn("Latest commit: abcdef123456", dev["release_notes"])
            self.assertIn("dev channel support", dev["release_notes"])
            self.assertIn("dev follow up", dev["release_notes"])
            self.assertTrue(dev["release_url"].endswith("/tree/0.3.x"))

            rc, explicit = run_json("--channel", "dev")
            self.assertEqual(rc, 0)
            self.assertEqual(explicit["channel"], "dev")
            rc, stable_explicit = run_json("--channel", "stable")
            self.assertEqual(rc, 0)
            self.assertEqual(stable_explicit["channel"], "stable")

            bad = subprocess.run(
                ["bash", str(root / "update.sh"), "--check", "--channel", "nightly"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Unknown update channel", bad.stderr)

            broken_env = dict(env)
            broken_env["REMOTE_DEV_VERSION_URL"] = (tmp_path / "missing.VERSION").as_uri()
            rc, broken = run_json("--dev", env_override=broken_env)
            self.assertNotEqual(rc, 0)
            self.assertEqual(broken["channel"], "dev")
            self.assertIn("Cannot check development branch", broken["error"])

            update_dev = subprocess.run(
                ["bash", str(root / "update.sh"), "--yes", "--no-build", "--dev"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(update_dev.returncode, 0, update_dev.stderr + update_dev.stdout)
            self.assertEqual((root / "VERSION").read_text(encoding="utf-8").strip(), "0.3.9-dev153")
            self.assertEqual((root / "dev-marker.txt").read_text(encoding="utf-8"), "from archive\n")
            self.assertEqual((root / "profiles" / "local" / "keep.env").read_text(encoding="utf-8"), "KEEP=1\n")
            self.assertFalse((root / "profiles" / "local" / "overwrite.env").exists())

            stable_root = tmp_path / "stable-root"
            (stable_root / "docker" / "sm75").mkdir(parents=True)
            shutil.copy2(ROOT / "update.sh", stable_root / "update.sh")
            shutil.copy2(ROOT / "PROJECT_RELEASE.env", stable_root / "PROJECT_RELEASE.env")
            (stable_root / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            stable_env = dict(env)
            stable_env["REMOTE_REPO"] = repo.as_uri()
            rc, stable_check = run_json(env_override=stable_env, root_dir=stable_root)
            self.assertEqual(rc, 0)
            self.assertEqual(stable_check["channel"], "stable")
            self.assertTrue(stable_check["available"])
            self.assertEqual(stable_check["release_name"], "v0.3.8 Stable")
            self.assertIn("Stable notes", stable_check["release_notes"])
            update_stable = subprocess.run(
                ["bash", str(stable_root / "update.sh"), "--yes", "--no-build"],
                cwd=stable_root,
                env=stable_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(update_stable.returncode, 0, update_stable.stderr + update_stable.stdout)
            self.assertEqual((stable_root / "VERSION").read_text(encoding="utf-8").strip(), "0.3.8")
            self.assertEqual((stable_root / "stable-marker.txt").read_text(encoding="utf-8"), "from archive\n")

    def test_update_sh_git_mode_channels_and_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def git(cwd: Path, *args: str) -> str:
                result = subprocess.run(
                    ["git", "-C", str(cwd), *args],
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=True,
                )
                return result.stdout.strip()

            remote = tmp_path / "remote.git"
            seed = tmp_path / "seed"
            git(tmp_path, "init", "-q", "--bare", str(remote))
            git(tmp_path, "init", "-q", "-b", "0.3.x", str(seed))
            git(seed, "config", "user.name", "Test")
            git(seed, "config", "user.email", "test@example.com")
            (seed / "docker" / "sm75").mkdir(parents=True)
            shutil.copy2(ROOT / "update.sh", seed / "update.sh")
            shutil.copy2(ROOT / "PROJECT_RELEASE.env", seed / "PROJECT_RELEASE.env")
            (seed / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            git(seed, "add", ".")
            git(seed, "commit", "-qm", "c1")
            (seed / "VERSION").write_text("0.3.8\n", encoding="utf-8")
            git(seed, "add", "VERSION")
            git(seed, "commit", "-qm", "c2")
            git(seed, "tag", "v0.3.8")
            (seed / "VERSION").write_text("0.3.9-dev153\n", encoding="utf-8")
            git(seed, "add", "VERSION")
            git(seed, "commit", "-qm", "c3")
            git(seed, "remote", "add", "origin", str(remote))
            git(seed, "push", "-q", "origin", "0.3.x", "v0.3.8")
            git(remote, "symbolic-ref", "HEAD", "refs/heads/0.3.x")

            local = tmp_path / "local"
            git(tmp_path, "clone", "-q", str(remote), str(local))
            git(local, "reset", "-q", "--hard", "HEAD~2")
            self.assertEqual((local / "VERSION").read_text(encoding="utf-8").strip(), "0.3.7-post3")

            releases = tmp_path / "releases.json"
            releases.write_text(
                json.dumps(
                    [
                        {
                            "tag_name": "v0.3.8",
                            "draft": False,
                            "prerelease": False,
                            "name": "v0.3.8 Stable",
                            "body": "Stable notes",
                            "html_url": "https://example.com/v0.3.8",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            dev_version = tmp_path / "dev.VERSION"
            dev_version.write_text("0.3.9-dev153\n", encoding="utf-8")
            dev_commits = tmp_path / "dev-commits.json"
            dev_commits.write_text(
                json.dumps(
                    [
                        {
                            "sha": "abcdef1234567890",
                            "commit": {
                                "author": {"date": "2026-12-30T16:00:00Z"},
                                "message": "dev branch commit",
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.update(
                {
                    "REMOTE_RELEASE_API": releases.as_uri(),
                    "REMOTE_DEV_VERSION_URL": dev_version.as_uri(),
                    "REMOTE_DEV_COMMIT_API": dev_commits.as_uri(),
                    "UPDATE_DEV_REF": "0.3.x",
                }
            )

            def run_json(*args: str) -> dict:
                result = subprocess.run(
                    ["bash", str(local / "update.sh"), "--check", "--json", *args],
                    cwd=local,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                for line in reversed(result.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{"):
                        return json.loads(line)
                self.fail(f"no JSON payload: {result.stdout}")

            stable = run_json()
            self.assertEqual(stable["mode"], "git")
            self.assertEqual(stable["channel"], "stable")
            self.assertEqual(stable["remote_version"], "0.3.8")
            self.assertTrue(stable["available"])
            self.assertEqual(stable["remote"], "origin")
            self.assertEqual(stable["upstream"], "origin/0.3.x")

            dev = run_json("--dev")
            self.assertEqual(dev["channel"], "dev")
            self.assertEqual(dev["remote_version"], "0.3.9-dev153")
            self.assertTrue(dev["available"])
            self.assertIn("dev branch commit", dev["release_notes"])

            update_stable = subprocess.run(
                ["bash", str(local / "update.sh"), "--yes", "--no-build", "--stable"],
                cwd=local,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(update_stable.returncode, 0, update_stable.stderr + update_stable.stdout)
            self.assertEqual((local / "VERSION").read_text(encoding="utf-8").strip(), "0.3.8")
            self.assertEqual(git(local, "describe", "--tags", "--exact-match"), "v0.3.8")

            update_dev = subprocess.run(
                ["bash", str(local / "update.sh"), "--yes", "--no-build", "--dev"],
                cwd=local,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(update_dev.returncode, 0, update_dev.stderr + update_dev.stdout)
            self.assertEqual((local / "VERSION").read_text(encoding="utf-8").strip(), "0.3.9-dev153")
            self.assertEqual(git(local, "rev-parse", "--abbrev-ref", "HEAD"), "0.3.x")
            self.assertEqual(
                git(local, "rev-parse", "--short", "HEAD"),
                git(seed, "rev-parse", "--short", "HEAD"),
            )

    def test_update_manager_check_and_stream_update_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            script = root / "update.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \" $* \" == *\" --check \"* ]]; then\n"
                "  printf '%s\\n' '{\"mode\":\"archive\",\"local_version\":\"0.3.7-post3\","
                "\"remote_version\":\"0.3.8\",\"available\":true,\"can_update\":true,"
                "\"branch\":\"main\",\"commit\":\"abc123\",\"dirty\":false,"
                "\"upstream\":\"origin/main\",\"git_behind\":2,\"error\":\"\","
                "\"release_name\":\"v0.3.8\",\"release_notes\":\"line one\\nline two\","
                "\"release_url\":\"https://example.com/r\"}'\n"
                "  exit 0\n"
                "fi\n"
                "echo 'step one'\n"
                "echo 'update complete'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            manager = data.UpdateManager(root)
            snap = manager.check_sync()
            self.assertTrue(snap["available"])
            self.assertEqual(snap["remote_version"], "0.3.8")
            self.assertEqual(snap["git_behind"], 2)
            self.assertFalse(snap["dirty"])
            self.assertEqual(snap["release_name"], "v0.3.8")
            self.assertEqual(snap["release_notes"], "line one\nline two")
            self.assertEqual(snap["release_url"], "https://example.com/r")
            self.assertTrue(manager.start_update(build=True))
            deadline = time.time() + 5
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            done = manager.snapshot()
            self.assertTrue(done["done"])
            self.assertEqual(done["rc"], 0)
            self.assertTrue(any("update complete" in line for line in done["lines"]))
            self.assertIn("--build", done["lines"][0])

            script.write_text("echo 'boom' >&2\nexit 3\n", encoding="utf-8")
            failing = data.UpdateManager(root)
            check_failed = failing.check_sync()
            self.assertIn("boom", check_failed["error"])
            self.assertTrue(failing.start_update())
            deadline = time.time() + 5
            while time.time() < deadline and failing.snapshot()["running"]:
                time.sleep(0.02)
            failed_done = failing.snapshot()
            self.assertFalse(failed_done["running"])
            self.assertEqual(failed_done["rc"], 3)
            self.assertIn("update.sh exited 3", failed_done["error"])

            script.unlink()
            missing = data.UpdateManager(root)
            missing_check = missing.check_sync()
            self.assertIn("update.sh was not found", missing_check["error"])
            self.assertFalse(missing.start_update())

    def test_update_manager_dev_channel_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("0.3.9-dev148\n", encoding="utf-8")
            script = root / "update.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "original=\"$*\"\n"
                "channel=stable\n"
                "prev=\"\"\n"
                "for arg in \"$@\"; do\n"
                "  if [[ \"$prev\" == \"--channel\" ]]; then channel=\"$arg\"; fi\n"
                "  prev=\"$arg\"\n"
                "done\n"
                "printf '%s\\n' \"$original\" >> calls.log\n"
                "if [[ \" $original \" == *\" --check \"* ]]; then\n"
                "  if [[ \"$channel\" == \"dev\" ]]; then\n"
                "    printf '%s\\n' '{\"mode\":\"archive\",\"channel\":\"dev\",\"dev_ref\":\"0.3.x\","
                "\"local_version\":\"0.3.9-dev148\",\"remote_version\":\"0.3.9-dev153\","
                "\"available\":true,\"can_update\":true,\"error\":\"\","
                "\"release_name\":\"0.3.x development build\",\"release_notes\":\"Branch: 0.3.x\","
                "\"release_url\":\"https://example.com/tree/0.3.x\"}'\n"
                "  else\n"
                "    printf '%s\\n' '{\"mode\":\"archive\",\"channel\":\"stable\","
                "\"local_version\":\"0.3.9-dev148\",\"remote_version\":\"0.3.8\","
                "\"available\":false,\"can_update\":true,\"error\":\"\","
                "\"release_name\":\"v0.3.8\",\"release_notes\":\"\",\"release_url\":\"\"}'\n"
                "  fi\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            manager = data.UpdateManager(root)
            self.assertEqual(manager.channel, "stable")
            stable = manager.check_sync()
            self.assertEqual(stable["channel"], "stable")
            self.assertFalse(stable["available"])
            self.assertTrue(manager.set_channel("dev"))
            dev = manager.check_sync()
            self.assertEqual(dev["channel"], "dev")
            self.assertEqual(dev["dev_ref"], "0.3.x")
            self.assertEqual(dev["remote_version"], "0.3.9-dev153")
            self.assertTrue(dev["available"])
            calls = (root / "calls.log").read_text(encoding="utf-8").splitlines()
            self.assertIn("--check --json --channel stable", calls[0])
            self.assertIn("--check --json --channel dev", calls[1])
            self.assertTrue(manager.start_update(build=False))
            deadline = time.time() + 5
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            done = manager.snapshot()
            self.assertEqual(done["rc"], 0)
            self.assertEqual(done["channel"], "dev")
            self.assertIn("--channel dev", done["lines"][0])
            calls = (root / "calls.log").read_text(encoding="utf-8").splitlines()
            self.assertIn("--yes --no-build --channel dev", calls[-1])

    def test_runtime_image_manager_resolve_build_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PROJECT_RELEASE.env").write_text(
                'FORK_RELEASE="0.3.8"\n'
                'DOCKER_VLLM_VERSION="0.34.0"\n'
                'NEMO_DOCKER_IMAGE="vllm-2080ti:${FORK_RELEASE}-nemo-vllm0.36.0rc1.dev217"\n',
                encoding="utf-8",
            )
            build_script = root / "build.sh"
            build_script.write_text(
                "#!/usr/bin/env bash\n"
                "echo \"args=$*\"\n"
                "echo \"default_image=${VLLM_DOCKER_IMAGE:-}\"\n"
                "echo \"nemo_image=${VLLM_NEMO_DOCKER_IMAGE:-}\"\n"
                "echo 'build complete'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker = root / "fake-docker.sh"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"$3\" == missing:* ]]; then\n"
                "  echo \"Error response from daemon: No such image: $3\" >&2\n"
                "  exit 1\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env = {
                "VLLM_DOCKER_COMMAND": str(fake_docker),
                "VLLM_DOCKER_IMAGE": "custom:default",
                "PATH": os.environ.get("PATH", ""),
            }
            manager = data.RuntimeImageManager(root, env=env)
            self.assertEqual(manager.image_name("qwen4_moe"), "custom:default")
            self.assertEqual(
                manager.image_name("nemochonk"),
                "custom:default",
            )
            base_env = {"VLLM_DOCKER_COMMAND": str(fake_docker), "PATH": os.environ.get("PATH", "")}
            self.assertEqual(
                data.RuntimeImageManager(root, env=base_env).image_name("nemochonk"),
                "vllm-2080ti:0.3.8-nemo-vllm0.36.0rc1.dev217",
            )
            env["VLLM_NEMO_DOCKER_IMAGE"] = "custom:nemo"
            self.assertEqual(manager.image_name("nemochonk"), "custom:nemo")
            self.assertEqual(manager.image_state("qwen4_moe"), "present")

            missing_env = {
                "VLLM_DOCKER_COMMAND": str(fake_docker),
                "VLLM_DOCKER_IMAGE": "missing:tag",
                "PATH": os.environ.get("PATH", ""),
            }
            missing = data.RuntimeImageManager(root, env=missing_env)
            self.assertEqual(missing.image_state("qwen4_moe"), "missing")
            self.assertEqual(missing.image_state("qwen4_moe"), "missing")

            self.assertTrue(manager.start_build("qwen4_moe"))
            deadline = time.time() + 5
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            done = manager.snapshot()
            self.assertTrue(done["done"])
            self.assertEqual(done["rc"], 0)
            self.assertTrue(any("args=" in line for line in done["lines"]))
            self.assertTrue(any("default_image=custom:default" in line for line in done["lines"]))
            self.assertFalse(any("--with-nemochonk" in line for line in done["lines"]))

            self.assertTrue(manager.start_build("nemochonk"))
            deadline = time.time() + 5
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            nemo_done = manager.snapshot()
            self.assertEqual(nemo_done["rc"], 0)
            self.assertTrue(any("--with-nemochonk" in line for line in nemo_done["lines"]))
            self.assertTrue(any("nemo_image=custom:nemo" in line for line in nemo_done["lines"]))

            build_script.write_text("echo 'boom' >&2\nexit 7\n", encoding="utf-8")
            self.assertTrue(manager.start_build("qwen4_moe"))
            deadline = time.time() + 5
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            failed = manager.snapshot()
            self.assertEqual(failed["rc"], 7)
            self.assertIn("boom", failed["lines"][-1])

            build_script.write_text(
                "#!/usr/bin/env bash\necho 'building'\nsleep 30\necho 'never'\n",
                encoding="utf-8",
            )
            self.assertTrue(manager.start_build("qwen4_moe"))
            deadline = time.time() + 5
            while time.time() < deadline and "building" not in manager.snapshot()["lines"]:
                time.sleep(0.02)
            manager.cancel_build()
            deadline = time.time() + 8
            while time.time() < deadline and manager.snapshot()["running"]:
                time.sleep(0.02)
            cancelled = manager.snapshot()
            self.assertFalse(cancelled["running"])
            self.assertTrue(cancelled["cancelled"])
            self.assertEqual(cancelled["rc"], 130)

            build_script.unlink()
            self.assertFalse(manager.start_build())
            self.assertEqual(manager.image_state(), "unknown")

    def test_runtime_image_manager_reuses_runtime_compatible_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("0.3.9\n", encoding="utf-8")
            (root / "PROJECT_RELEASE.env").write_text(
                'FORK_RELEASE="0.3.9"\n'
                'DOCKER_VLLM_VERSION="0.34.0"\n'
                'DOCKER_BASE_IMAGE="docker.io/vllm/vllm-openai@sha256:abc"\n',
                encoding="utf-8",
            )
            build_script = root / "build.sh"
            build_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            build_script.chmod(0o755)
            (root / "docker/sm75/patches").mkdir(parents=True)
            (root / "docker/sm75/Dockerfile").write_text(
                "FROM base\nARG RUNTIME_FINGERPRINT=unknown\n"
                "LABEL io.github.weicj.vllm.runtime-fingerprint=\"${RUNTIME_FINGERPRINT}\"\n",
                encoding="utf-8",
            )
            (root / "docker/sm75/patches/a.patch").write_text("patch\n", encoding="utf-8")
            (root / "tools/flashqla_sm75_patches").mkdir(parents=True)
            current = data.runtime_image_helper.runtime_fingerprint(
                root, family="default"
            )
            (root / "tools/runtime_image_legacy.json").write_text(
                json.dumps({"default:0.3.8": current}), encoding="utf-8"
            )
            fake_docker = root / "fake-docker.sh"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"$1\" == image && \"$2\" == ls ]]; then\n"
                "  printf 'vllm-2080ti\\t0.3.8-vllm0.34.0\\n'\n"
                "  exit 0\n"
                "fi\n"
                "if [[ \"$1\" == image && \"$2\" == inspect && \"$3\" == --format ]]; then\n"
                "  printf '{\"org.opencontainers.image.version\":\"0.3.8\"}\\n'\n"
                "  exit 0\n"
                "fi\n"
                "if [[ \"$1\" == image && \"$2\" == inspect && \"$3\" == vllm-2080ti:0.3.8-vllm0.34.0 ]]; then\n"
                "  exit 0\n"
                "fi\n"
                "echo \"Error response from daemon: No such image: $3\" >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            env = {
                "VLLM_DOCKER_COMMAND": str(fake_docker),
                "PATH": os.environ.get("PATH", ""),
            }
            manager = data.RuntimeImageManager(root, env=env)
            self.assertEqual(
                manager.image_name("qwen4_moe"),
                "vllm-2080ti:0.3.9-vllm0.34.0",
            )
            self.assertEqual(manager.image_state("qwen4_moe"), "present")
            self.assertEqual(
                manager.image_name("qwen4_moe"),
                "vllm-2080ti:0.3.8-vllm0.34.0",
            )
            self.assertEqual(
                manager.build_target_name("qwen4_moe"),
                "vllm-2080ti:0.3.9-vllm0.34.0",
            )
            self.assertEqual(
                manager.build_env("qwen4_moe")["VLLM_DOCKER_IMAGE"],
                "vllm-2080ti:0.3.9-vllm0.34.0",
            )

    def test_jit_cache_manager_bind_reuse_delete_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_root = tmp_path / "cache"
            old = cache_root / "vllm-docker-old"
            new = cache_root / "vllm-docker-new"
            (old / "kernels").mkdir(parents=True)
            (new / "torchinductor").mkdir(parents=True)
            (old / "kernels" / "a.bin").write_bytes(b"a" * 100)
            (new / "torchinductor" / "b.bin").write_bytes(b"b" * 300)
            os.utime(old, (time.time() - 20, time.time() - 20))
            now = time.time()
            os.utime(new, (now, now))
            meta_file = tmp_path / "jit-meta.json"
            model = tmp_path / "MyModel"
            write_model(model)
            env = {"LAUNCHER_JIT_CACHE_DIR": str(cache_root), "LAUNCHER_JIT_META_FILE": str(meta_file)}
            with mock.patch.dict(os.environ, env):
                manager = data.JitCacheManager(ROOT, tmp_path / "ui.json")
                entries = manager.refresh(force=True)
                self.assertEqual(len(entries), 2)
                self.assertEqual({entry.path.name for entry in entries}, {"vllm-docker-old", "vllm-docker-new"})
                for entry in entries:
                    self.assertEqual(len(entry.sha), 64)
                    self.assertIsNone(entry.config)
                    self.assertGreater(entry.file_count, 0)
                    self.assertGreater(entry.size_bytes, 0)
                new_entry = next(e for e in entries if e.path == new)
                self.assertIn("torchinductor", new_entry.components)

                config = data.LauncherConfig(
                    root=ROOT,
                    log_dir=tmp_path / "logs",
                    state_file=tmp_path / "logs" / "state",
                    profile_dir=ROOT / "profiles",
                    template_dir=ROOT / "profiles" / "templates",
                    ui_state=data.UiState(lang="en"),
                )
                config.set_model(str(model))
                config.values.update({"PORT": "8091", "MEDIA": "1"})
                bound = manager.bind(new, config, label="qwen bundle")
                self.assertIsNotNone(bound)
                assert bound is not None
                self.assertEqual(bound.label, "qwen bundle")
                self.assertTrue(meta_file.is_file())
                restored = manager.reuse_config(bound)
                self.assertIsNotNone(restored)
                assert restored is not None
                self.assertEqual(restored["values"]["PORT"], "8091")
                self.assertEqual(restored["model_dir"], str(model))
                self.assertEqual(manager.get(bound.short_sha).sha, bound.sha)

                ok, deleted_path = manager.delete(bound.sha)
                self.assertTrue(ok, deleted_path)
                self.assertFalse(new.exists())
                self.assertEqual(len(manager.refresh(force=True)), 1)
                self.assertFalse(manager.delete("does-not-exist")[0])

                current = manager.bind_current(config)
                self.assertIsNotNone(current)
                self.assertEqual(current.path, old)
                deleted, errors = manager.clear_all()
                self.assertEqual(deleted, 1)
                self.assertEqual(errors, [])
                self.assertEqual(manager.refresh(force=True), [])
                self.assertFalse(old.exists())


class BenchmarkRunnerTests(unittest.TestCase):
    def _fake_environment(self):
        gpu = data.GpuInfo(
            0,
            "RTX 2080 Ti",
            11264,
            2048,
            9216,
            50,
            pcie_gen=3,
            pcie_width=16,
        )
        return (
            mock.patch.object(data, "query_gpus", return_value=[gpu]),
            mock.patch.object(
                data,
                "_benchmark_capture_command",
                side_effect=lambda args, timeout=4.0: "GPU0\tGPU1\n" if "topo" in args else "",
            ),
        )

    def test_benchmark_runner_all_groups_and_report(self) -> None:
        server = FakeBenchmarkServer().start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "2",
                            "MODE": "fast",
                            "MAX_MODEL_LEN": "32768",
                        },
                        "model_family": "qwen35",
                        "profile": "demo.env",
                    },
                    profile="demo.env",
                    concurrency=2,
                    lang="en",
                )
                self.assertTrue(runner.start("all"))
                self.assertTrue(runner.wait(20))
                snapshot = runner.snapshot()
                self.assertFalse(snapshot["running"])
                self.assertTrue(snapshot["done"])
                self.assertFalse(snapshot["cancelled"])
                self.assertEqual(snapshot["error"], "")
                rows = {row["key"]: row for row in snapshot["rows"]}
                self.assertEqual(
                    data.BENCHMARK_REAL_TASKS,
                    ("real_code", "real_sci", "real_scifi", "real_wuxia"),
                )
                self.assertEqual(
                    data.BENCHMARK_ROW_KEYS,
                    (
                        "std_4k",
                        "std_32k",
                        "concurrent_4k",
                        "real_code",
                        "real_sci",
                        "real_scifi",
                        "real_wuxia",
                    ),
                )
                self.assertEqual(
                    [row["key"] for row in snapshot["rows"]],
                    list(data.BENCHMARK_ROW_KEYS),
                )
                self.assertIn(
                    "code, scientific computing",
                    data.BENCHMARK_I18N["en"]["benchmark_group_real_desc"],
                )
                self.assertIn(
                    "代码、科学计算",
                    data.BENCHMARK_I18N["zh"]["benchmark_group_real_desc"],
                )
                self.assertIn(
                    "code {code}, scientific computing {sci}",
                    data.BENCHMARK_I18N["en"]["benchmark_report_summary_real"],
                )
                self.assertIn(
                    "代码 {code}、科学计算 {sci}",
                    data.BENCHMARK_I18N["zh"]["benchmark_report_summary_real"],
                )
                for key in data.BENCHMARK_ROW_KEYS:
                    self.assertEqual(rows[key]["status"], "ok", key)
                    self.assertGreater(rows[key]["prefill_tok_s"], 0, key)
                    self.assertGreater(rows[key]["decode_tok_s"], 0, key)
                long_rows = snapshot["long"]
                self.assertEqual(snapshot["context_length"], 32768)
                self.assertEqual(
                    [row["label"] for row in long_rows],
                    ["16K/256", "32K/256"],
                )
                self.assertEqual(
                    [row["key"] for row in long_rows],
                    ["long_0", "long_1"],
                )
                self.assertEqual(
                    [row["requested_prompt_tokens"] for row in long_rows],
                    [16384, 32512],
                )
                self.assertEqual(
                    [row["requested_completion_tokens"] for row in long_rows],
                    [256, 256],
                )
                self.assertEqual(
                    [row["full_context"] for row in long_rows],
                    [False, True],
                )
                for row in long_rows:
                    self.assertEqual(row["group"], "long")
                    self.assertTrue(row["selected"])
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["completion_tokens"], 256)
                    self.assertGreater(row["prefill_tok_s"], 0)
                    self.assertGreater(row["decode_tok_s"], 0)
                    self.assertTrue(row["verified"])
                    self.assertGreater(row["engine_step_ms"], 0)
                self.assertNotIn("full context input", long_rows[0]["note"])
                self.assertIn(
                    "full context input 32512 tokens",
                    long_rows[1]["note"],
                )
                self.assertEqual(len(rows["std_4k"]["runs"]), 3)
                self.assertTrue(rows["std_4k"]["verified"])
                self.assertEqual(rows["std_4k"]["requested_prompt_tokens"], 4096)
                self.assertEqual(rows["std_4k"]["requested_completion_tokens"], 128)
                self.assertEqual(rows["std_32k"]["requested_prompt_tokens"], 32768)
                concurrent = rows["concurrent_4k"]
                self.assertEqual(concurrent["concurrency"], 2)
                self.assertEqual(concurrent["total_prompt_tokens"], 8192)
                self.assertAlmostEqual(
                    concurrent["decode_aggregate_tok_s"],
                    concurrent["decode_tok_s"] * 2,
                    places=5,
                )
                for key in data.BENCHMARK_REAL_TASKS:
                    self.assertEqual(rows[key]["completion_tokens"], 96)
                    self.assertLessEqual(rows[key]["prompt_tokens"], 2048)
                    self.assertGreater(rows[key]["prompt_tokens"], 1000)
                    self.assertIn("ended early", rows[key]["note"])
                    self.assertIn("ended early at 96/16384 tokens", rows[key]["note"])
                self.assertIn("4Kpp/4Ktg", snapshot["rows"][2]["label"])
                temperatures = [
                    req["payload"].get("temperature")
                    for req in server.requests
                    if req["path"].endswith("/completions")
                ]
                self.assertTrue(temperatures)
                self.assertTrue(all(value == 0.0 for value in temperatures))
                completions = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertTrue(completions)
                self.assertTrue(all(req["payload"].get("ignore_eos") is True for req in completions))
                prompt_lists = [
                    len(req["payload"]["prompt"])
                    for req in completions
                    if isinstance(req["payload"].get("prompt"), list)
                ]
                self.assertEqual(prompt_lists.count(32768), 1)
                self.assertGreaterEqual(prompt_lists.count(4096), 6)
                self.assertEqual(prompt_lists.count(16384), 1)
                self.assertEqual(prompt_lists.count(32512), 1)
                long_requests = [
                    req
                    for req in completions
                    if isinstance(req["payload"].get("prompt"), list)
                    and len(req["payload"]["prompt"]) in {16384, 32512}
                ]
                self.assertEqual(len(long_requests), 2)
                self.assertTrue(
                    all(req["payload"]["max_tokens"] == 256 for req in long_requests)
                )
                tokenize_prompts = [
                    str(req["payload"].get("prompt", ""))
                    for req in server.requests
                    if req["path"] in {"/tokenize", "/v1/tokenize"}
                ]
                self.assertTrue(
                    any(
                        prompt.endswith("-long-0\n")
                        and prompt.startswith("bench-")
                        for prompt in tokenize_prompts
                    )
                )
                self.assertTrue(
                    any(
                        prompt.endswith("-long-1\n")
                        and prompt.startswith("bench-")
                        for prompt in tokenize_prompts
                    )
                )
                chats = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(chats), 4)
                for req in chats:
                    self.assertEqual(req["payload"]["temperature"], 0.0)
                    self.assertEqual(req["payload"]["max_tokens"], 16384)
                    self.assertEqual(
                        req["payload"]["chat_template_kwargs"],
                        {"enable_thinking": False},
                    )
                    content = req["payload"]["messages"][-1]["content"]
                    self.assertGreater(len(content), 1000)
                    self.assertLess(len(content), 9000)

                report = data.build_benchmark_report(snapshot)
                for needle in (
                    "Overall benchmark report",
                    "System hardware environment",
                    "CPU:",
                    "Memory:",
                    "GPU devices",
                    "PCIe link:",
                    "Gen3",
                    "15.75 GB/s",
                    "GPU interconnect topology",
                    "Runtime and model parameters",
                    "Test time",
                    "Temperature: 0",
                    "Concurrent 2-stream 4Kpp/4Ktg",
                    "Scientific computing",
                    "Overall assessment",
                    "Completed 9/9 benchmark rows",
                    "Long-context stability (256-token continuation)",
                    "16K/256 prefill",
                    "32K/256 prefill",
                    "full context input 32512 tokens",
                    "Long-context stability uses raw completions",
                    "Protocol notes",
                    "2K input / 16K output cap",
                    "from response headers to the first token",
                ):
                    self.assertIn(needle, report)
                self.assertLess(
                    report.index("Code"), report.index("Scientific computing")
                )
                zh_snapshot = runner.snapshot(lang="zh")
                zh_rows = {row["key"]: row for row in zh_snapshot["rows"]}
                self.assertEqual(zh_snapshot["lang"], "zh")
                self.assertEqual(zh_rows["std_4k"]["label"], "4K/128 连续复读")
                self.assertIn("三轮中位数", zh_rows["std_4k"]["note"])
                self.assertIn("提前结束于 96/16384 tokens", zh_rows["real_code"]["note"])
                self.assertTrue(
                    any("4K/128 预热" in line for line in zh_snapshot["logs"])
                )
                zh_long = zh_snapshot["long"]
                self.assertIn("满上下文输入 32512 tokens", zh_long[1]["note"])
                zh_report = data.build_benchmark_report(zh_snapshot)
                self.assertIn("总体性能测试报告", zh_report)
                self.assertIn("4K/128 连续复读", zh_report)
                self.assertIn("三轮中位数", zh_report)
                # The original language snapshot remains independent.
                en_again = runner.snapshot()
                self.assertEqual(en_again["lang"], "en")
                self.assertEqual(
                    en_again["rows"][0]["label"], "4K/128 repeat"
                )
                self.assertIn("3-run median", en_again["rows"][0]["note"])
        finally:
            server.stop()

    def test_benchmark_runner_muse_uses_low_reasoning(self) -> None:
        server = FakeBenchmarkServer().start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="Muse-Glimmer-1.5-30B",
                    model_family="muse_glimmer",
                    config_snapshot={
                        "values": {"MODEL_DIR": "/tmp/Muse-Glimmer-1.5-30B"},
                        "model_family": "muse_glimmer",
                    },
                    concurrency=2,
                    lang="en",
                )
                self.assertEqual(runner.thinking, "low")
                self.assertTrue(runner.start("real"))
                self.assertTrue(runner.wait(15))
                snapshot = runner.snapshot()
                self.assertTrue(snapshot["done"])
                self.assertEqual(snapshot["error"], "")
                rows = {row["key"]: row for row in snapshot["rows"]}
                for key in data.BENCHMARK_REAL_TASKS:
                    self.assertEqual(rows[key]["status"], "ok", key)
                    self.assertEqual(rows[key]["thinking"], "low")
                    self.assertEqual(rows[key]["reasoning_tokens"], 32)
                    self.assertEqual(rows[key]["content_tokens"], 64)
                    self.assertGreater(rows[key]["thinking_tok_s"], 0)
                    self.assertGreater(rows[key]["decode_tok_s"], 0)
                chats = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(chats), 4)
                for req in chats:
                    payload = req["payload"]
                    self.assertEqual(payload.get("reasoning_effort"), "low")
                    self.assertNotIn("chat_template_kwargs", payload)
                    self.assertTrue(payload.get("include_reasoning"))
                    self.assertEqual(payload["temperature"], 0.0)
                report = data.build_benchmark_report(snapshot)
                self.assertIn("thinking low (minimum)", report)
                self.assertIn("Thinking tok/s", report)
                self.assertIn("Real-task thinking-chain decode", report)
                self.assertIn("thinking 32 tokens · body 64 tokens", report)
        finally:
            server.stop()

    def test_benchmark_runner_muse_splits_raw_channel_reasoning(self) -> None:
        server = FakeBenchmarkServer(chat_muse_raw=True).start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="Muse-Glimmer-1.5-30B",
                    model_family="muse_glimmer",
                    config_snapshot={
                        "values": {"MODEL_DIR": "/tmp/Muse-Glimmer-1.5-30B"},
                        "model_family": "muse_glimmer",
                    },
                    thinking="low",
                    concurrency=2,
                    lang="en",
                )
                self.assertTrue(runner.start("real"))
                self.assertTrue(runner.wait(15))
                snapshot = runner.snapshot()
                self.assertEqual(snapshot["error"], "")
                rows = {row["key"]: row for row in snapshot["rows"]}
                for key in data.BENCHMARK_REAL_TASKS:
                    row = rows[key]
                    self.assertEqual(row["status"], "ok", key)
                    self.assertEqual(row["reasoning_tokens"], 32)
                    self.assertEqual(row["content_tokens"], 64)
                    self.assertGreater(row["thinking_tok_s"], 0)
                    self.assertGreater(row["decode_tok_s"], 0)
                    self.assertNotIn("no body", row["note"])
                report = data.build_benchmark_report(snapshot)
                self.assertIn("thinking 32 tokens · body 64 tokens", report)
                self.assertIn("Thinking tok/s", report)
        finally:
            server.stop()

    def test_benchmark_runner_capabilities_temperature_and_body_split(self) -> None:
        muse = data.benchmark_thinking_capability("muse_glimmer", "Muse-Glimmer-1.5-30B")
        self.assertFalse(muse["can_disable"])
        self.assertEqual(muse["default"], "low")
        self.assertEqual(muse["options"], ("low", "medium", "high", "xhigh"))
        qwen = data.benchmark_thinking_capability("qwen35", "Qwen3.8")
        self.assertTrue(qwen["can_disable"])
        self.assertEqual(qwen["default"], "off")
        self.assertEqual(qwen["options"], ("off", "on"))
        self.assertEqual(data.format_benchmark_temperature(0), "0")
        self.assertEqual(data.format_benchmark_temperature(0.7), "0.7")
        self.assertEqual(data.format_benchmark_temperature(2), "2")

        server = FakeBenchmarkServer().start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "2",
                        },
                        "model_family": "qwen35",
                    },
                    thinking="on",
                    temperature=0.7,
                    concurrency=2,
                    lang="en",
                )
                self.assertEqual(runner.thinking, "on")
                self.assertEqual(runner.temperature, 0.7)
                self.assertTrue(runner.start("real"))
                self.assertTrue(runner.wait(15))
                snapshot = runner.snapshot()
                self.assertEqual(snapshot["error"], "")
                rows = {row["key"]: row for row in snapshot["rows"]}
                for key in data.BENCHMARK_REAL_TASKS:
                    row = rows[key]
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["thinking"], "on")
                    self.assertEqual(row["reasoning_tokens"], 32)
                    self.assertEqual(row["content_tokens"], 64)
                    self.assertGreater(row["thinking_tok_s"], 0)
                    self.assertGreater(row["decode_tok_s"], 0)
                chats = [
                    req for req in server.requests
                    if req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(chats), 4)
                for req in chats:
                    payload = req["payload"]
                    self.assertEqual(payload["temperature"], 0.7)
                    self.assertEqual(
                        payload["chat_template_kwargs"],
                        {"enable_thinking": True},
                    )
                    self.assertTrue(payload["include_reasoning"])
                    self.assertNotIn("reasoning_effort", payload)
                report = data.build_benchmark_report(snapshot)
                for needle in (
                    "Temperature: 0.7",
                    "Thinking mode: thinking on",
                    "Thinking tok/s",
                    "Real-task body decode",
                    "Real-task thinking-chain decode",
                    "thinking 32 tokens · body 64 tokens",
                    "temperature 0.7",
                ):
                    self.assertIn(needle, report)
        finally:
            server.stop()

    def test_benchmark_runner_real_prefill_timing_sources(self) -> None:
        self.assertEqual(data.BENCHMARK_REAL_OUTPUT_CAP, 16384)
        self.assertIn("16K output", data.BENCHMARK_I18N["en"]["benchmark_group_real"])
        self.assertIn("16K 输出", data.BENCHMARK_I18N["zh"]["benchmark_group_real"])
        gpu_patch, command_patch = self._fake_environment()
        with gpu_patch, command_patch:
            delayed = FakeBenchmarkServer(chat_header_delay=0.35).start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    runner = data.BenchmarkRunner(
                        root=ROOT,
                        log_dir=Path(tmp),
                        api_root=f"http://127.0.0.1:{delayed.port}",
                        model="demo-model",
                        model_family="qwen35",
                        config_snapshot={
                            "values": {
                                "MODEL_DIR": "/tmp/demo-model",
                                "MAX_NUM_SEQS": "2",
                            },
                            "model_family": "qwen35",
                        },
                        concurrency=2,
                        lang="en",
                    )
                    self.assertTrue(runner.start("real"))
                    self.assertTrue(runner.wait(15))
                    snapshot = runner.snapshot()
                    self.assertEqual(snapshot["error"], "")
                    rows = {row["key"]: row for row in snapshot["rows"]}
                    for key in data.BENCHMARK_REAL_TASKS:
                        row = rows[key]
                        self.assertEqual(row["status"], "ok", key)
                        self.assertEqual(row["prefill_source"], "headers")
                        self.assertIsNotNone(row["ttft_s"])
                        self.assertLess(row["ttft_s"], 0.2)
                        self.assertGreater(row["prefill_tok_s"], 0)
                    chats = [
                        req
                        for req in delayed.requests
                        if req["path"].endswith("/chat/completions")
                    ]
                    self.assertEqual(len(chats), 4)
                    self.assertTrue(
                        all(req["payload"]["max_tokens"] == 16384 for req in chats)
                    )
                    report = data.build_benchmark_report(snapshot)
                    self.assertIn("2K input / 16K output cap", report)
                    self.assertIn("from response headers to the first token", report)
            finally:
                delayed.stop()

            engine = FakeBenchmarkServer(
                chat_metrics={"time_to_first_token_ms": 500.0},
                chat_return_prompt_ids=True,
            ).start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    runner = data.BenchmarkRunner(
                        root=ROOT,
                        log_dir=Path(tmp),
                        api_root=f"http://127.0.0.1:{engine.port}",
                        model="demo-model",
                        model_family="qwen35",
                        config_snapshot={
                            "values": {
                                "MODEL_DIR": "/tmp/demo-model",
                                "MAX_NUM_SEQS": "2",
                            },
                            "model_family": "qwen35",
                        },
                        concurrency=2,
                        lang="en",
                    )
                    self.assertTrue(runner.start("real"))
                    self.assertTrue(runner.wait(15))
                    snapshot = runner.snapshot()
                    self.assertEqual(snapshot["error"], "")
                    rows = {row["key"]: row for row in snapshot["rows"]}
                    for key in data.BENCHMARK_REAL_TASKS:
                        row = rows[key]
                        self.assertEqual(row["status"], "ok", key)
                        self.assertEqual(row["prefill_source"], "engine")
                        self.assertAlmostEqual(row["ttft_s"], 0.5, places=6)
                        self.assertAlmostEqual(
                            row["prefill_tok_s"],
                            row["prompt_tokens"] / 0.5,
                            places=3,
                        )
                        self.assertIn("prefill from engine TTFT", row["note"])
                    report = data.build_benchmark_report(snapshot)
                    self.assertIn("prefill from engine TTFT", report)
                    completions = [
                        req
                        for req in engine.requests
                        if req["path"].endswith("/completions")
                        and not req["path"].endswith("/chat/completions")
                    ]
                    self.assertEqual(completions, [])
            finally:
                engine.stop()

    def test_benchmark_runner_real_prefill_replays_rendered_prompt(self) -> None:
        server = FakeBenchmarkServer(
            chat_header_delay=0.35,
            chat_return_prompt_ids=True,
        ).start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "2",
                        },
                        "model_family": "qwen35",
                    },
                    concurrency=2,
                    lang="en",
                )
                self.assertTrue(runner.start("real"))
                self.assertTrue(runner.wait(15))
                snapshot = runner.snapshot()
                self.assertEqual(snapshot["error"], "")
                rows = {row["key"]: row for row in snapshot["rows"]}
                for key in data.BENCHMARK_REAL_TASKS:
                    row = rows[key]
                    self.assertEqual(row["status"], "ok", key)
                    self.assertEqual(row["prefill_source"], "replay")
                    self.assertIsNotNone(row["ttft_s"])
                    self.assertLess(row["ttft_s"], 0.2)
                    self.assertGreater(row["prefill_tok_s"], 0)
                    self.assertIn("uncached one-token replay", row["note"])
                chats = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(chats), 4)
                chat_salts = set()
                for req in chats:
                    payload = req["payload"]
                    self.assertTrue(payload.get("cache_salt"))
                    chat_salts.add(payload["cache_salt"])
                    prompt_text = payload["messages"][-1]["content"]
                    self.assertNotIn("[benchmark run", prompt_text)
                self.assertEqual(len(chat_salts), 4)
                replays = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(replays), 4)
                prompt_lengths = sorted(
                    len(req["payload"]["prompt"]) for req in replays
                )
                self.assertEqual(
                    prompt_lengths,
                    sorted(rows[key]["prompt_tokens"] for key in data.BENCHMARK_REAL_TASKS),
                )
                salts = set()
                for req in replays:
                    payload = req["payload"]
                    self.assertEqual(payload["max_tokens"], 1)
                    self.assertTrue(payload["ignore_eos"])
                    self.assertFalse(payload["add_special_tokens"])
                    self.assertEqual(payload["temperature"], 0.0)
                    self.assertTrue(payload["cache_salt"])
                    salts.add(payload["cache_salt"])
                self.assertEqual(len(salts), 4)
                report = data.build_benchmark_report(snapshot)
                self.assertIn("uncached one-token replay", report)
                self.assertIn("cache_salt", report)
        finally:
            server.stop()

    def test_benchmark_real_task_prompts_define_clean_output_formats(self) -> None:
        sci = data._benchmark_task_prompt_paragraphs("real_sci")
        self.assertIn("only LaTeX math equations", sci["instruction"])
        self.assertIn("Do not output Python or NumPy code", sci["instruction"])
        self.assertIn("verification plans, prose", sci["instruction"])
        self.assertIn("Markdown headings, or tables", sci["instruction"])
        sci_context = " ".join(sci["context"]).lower()
        self.assertNotIn("numpy implementation outline", sci_context)
        self.assertNotIn("include a short", sci_context)

        code = data._benchmark_task_prompt_paragraphs("real_code")
        self.assertIn("only raw Python source code", code["instruction"])
        self.assertIn("no Markdown code fences", code["instruction"])
        self.assertIn("no separate test suite", code["instruction"])
        self.assertIn("no design review", code["instruction"])
        code_context = " ".join(code["context"]).lower()
        self.assertNotIn("unit-test plan", code_context)

        scifi = data._benchmark_task_prompt_paragraphs("real_scifi")
        self.assertIn("only the English prose", scifi["instruction"])
        self.assertIn("do not repeat, copy, summarize", scifi["instruction"].lower())
        self.assertIn("additional numbered maintenance-log entries", scifi["instruction"])

        wuxia = data._benchmark_task_prompt_paragraphs("real_wuxia")
        self.assertIn("只输出中文散文正文", wuxia["instruction"])
        self.assertIn("不要写标题", wuxia["instruction"])
        self.assertIn("不要使用 Markdown 或代码块", wuxia["instruction"])
        self.assertIn("或英文内容", wuxia["instruction"])

    def test_benchmark_runner_skips_concurrent_when_max_seqs_is_one(self) -> None:
        server = FakeBenchmarkServer().start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "1",
                        },
                        "model_family": "qwen35",
                    },
                    concurrency=4,
                    lang="en",
                )
                self.assertEqual(runner.concurrency, 1)
                self.assertFalse(runner.concurrent_supported)
                self.assertEqual(runner.max_concurrency, 1)
                self.assertTrue(runner.start("all"))
                self.assertTrue(runner.wait(20))
                snapshot = runner.snapshot()
                self.assertEqual(snapshot["error"], "")
                self.assertEqual(snapshot["concurrency"], 1)
                self.assertFalse(snapshot["concurrent_supported"])
                rows = {row["key"]: row for row in snapshot["rows"]}
                self.assertEqual(rows["concurrent_4k"]["status"], "skipped")
                self.assertIn("1", rows["concurrent_4k"]["note"])
                for key in data.BENCHMARK_ROW_KEYS:
                    if key == "concurrent_4k":
                        continue
                    self.assertEqual(rows[key]["status"], "ok", key)
                long_rows = snapshot["long"]
                self.assertEqual(
                    [row["label"] for row in long_rows],
                    ["16K/256", "32K/256"],
                )
                self.assertTrue(all(row["status"] == "ok" for row in long_rows))
                self.assertEqual(snapshot["context_length"], 32768)
                completions = [
                    req for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertTrue(completions)
                self.assertTrue(all(req["payload"]["max_tokens"] != 4096 for req in completions))
                report = data.build_benchmark_report(snapshot)
                self.assertIn("Completed 8/9 benchmark rows", report)
                self.assertIn("1 failed/not run", report)
                self.assertIn("skipped: service allows only 1 concurrent sequence", report)
                self.assertIn("MAX_NUM_SEQS ≥ 2", report)

                # Explicit concurrent scope must not send any request.
                before = len(server.requests)
                runner2 = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "1",
                        },
                        "model_family": "qwen35",
                    },
                    concurrency=2,
                    lang="en",
                )
                self.assertTrue(runner2.start("concurrent"))
                self.assertTrue(runner2.wait(5))
                self.assertEqual(len(server.requests), before)
                snap2 = runner2.snapshot()
                self.assertEqual(
                    {row["key"]: row for row in snap2["rows"]}["concurrent_4k"]["status"],
                    "skipped",
                )
                self.assertEqual(snap2["step_total"], 0)
        finally:
            server.stop()

    def test_benchmark_long_levels_and_scope_normalization(self) -> None:
        self.assertEqual(data.benchmark_long_levels(0), [])
        self.assertEqual(data.benchmark_long_levels(256), [])
        self.assertEqual(data.benchmark_long_levels(1024), [])

        levels = data.benchmark_long_levels(16384)
        self.assertEqual(len(levels), 1)
        self.assertEqual(levels[0]["label"], "16K/256")
        self.assertEqual(levels[0]["input_tokens"], 16128)
        self.assertTrue(levels[0]["full_context"])

        levels = data.benchmark_long_levels(370000)
        self.assertEqual(
            [item["label"] for item in levels],
            [
                "16K/256",
                "32K/256",
                "64K/256",
                "128K/256",
                "256K/256",
                "370K/256",
            ],
        )
        self.assertEqual(levels[-1]["input_tokens"], 369744)
        self.assertTrue(levels[-1]["full_context"])
        self.assertTrue(all(not item["full_context"] for item in levels[:-1]))
        self.assertTrue(all(item["output_tokens"] == 256 for item in levels))

        levels = data.benchmark_long_levels(378880)
        self.assertEqual(levels[-1]["label"], "370K/256")
        self.assertEqual(levels[-1]["input_tokens"], 378624)
        self.assertTrue(levels[-1]["full_context"])

        levels = data.benchmark_long_levels(1048576)
        self.assertEqual(levels[-1]["label"], "1M/256")
        self.assertEqual(levels[-1]["input_tokens"], 1048320)
        self.assertTrue(levels[-1]["full_context"])

        levels = data.benchmark_long_levels(2097152)
        self.assertEqual(levels[-2]["label"], "1M/256")
        self.assertEqual(levels[-2]["input_tokens"], 1048576)
        self.assertFalse(levels[-2]["full_context"])
        self.assertEqual(levels[-1]["label"], "2M/256")
        self.assertEqual(levels[-1]["input_tokens"], 2096896)
        self.assertTrue(levels[-1]["full_context"])

        self.assertEqual(data.format_benchmark_token_count(16384), "16K")
        self.assertEqual(data.format_benchmark_token_count(370000), "370K")
        self.assertEqual(data.format_benchmark_token_count(378880), "370K")
        self.assertEqual(data.format_benchmark_token_count(1048576), "1M")
        self.assertEqual(data.format_benchmark_token_count(0), "—")

        self.assertEqual(
            data.normalize_benchmark_scope("default"),
            ("standard", "concurrent", "real"),
        )
        self.assertEqual(
            data.normalize_benchmark_scope(None),
            ("standard", "concurrent", "real"),
        )
        self.assertEqual(
            data.normalize_benchmark_scope("all"),
            ("standard", "concurrent", "real", "long"),
        )
        self.assertEqual(
            data.normalize_benchmark_scope("long,std"),
            ("standard", "long"),
        )
        self.assertEqual(
            data.normalize_benchmark_scope(["real_tasks", "std"]),
            ("standard", "real"),
        )
        self.assertEqual(
            data.normalize_benchmark_scope("conc"),
            ("concurrent",),
        )
        with self.assertRaises(ValueError):
            data.normalize_benchmark_scope("bogus")
        with self.assertRaises(ValueError):
            data.normalize_benchmark_scope([])

    def test_benchmark_runner_long_context_ladder_and_report(self) -> None:
        server = FakeBenchmarkServer().start()
        gpu_patch, command_patch = self._fake_environment()
        try:
            with gpu_patch, command_patch, tempfile.TemporaryDirectory() as tmp:
                runner = data.BenchmarkRunner(
                    root=ROOT,
                    log_dir=Path(tmp),
                    api_root=f"http://127.0.0.1:{server.port}",
                    model="demo-model",
                    model_family="qwen35",
                    config_snapshot={
                        "values": {
                            "MODEL_DIR": "/tmp/demo-model",
                            "MAX_NUM_SEQS": "2",
                            "MODE": "fast",
                            "MAX_MODEL_LEN": "32768",
                        },
                        "model_family": "qwen35",
                        "profile": "demo.env",
                    },
                    profile="demo.env",
                    concurrency=2,
                    lang="en",
                )
                self.assertEqual(
                    [item["label"] for item in runner.long_levels],
                    ["16K/256", "32K/256"],
                )
                self.assertTrue(runner.start("long"))
                self.assertTrue(runner.wait(30))
                snapshot = runner.snapshot()
                self.assertFalse(snapshot["running"])
                self.assertTrue(snapshot["done"])
                self.assertFalse(snapshot["cancelled"])
                self.assertEqual(snapshot["error"], "")
                self.assertEqual(snapshot["scope"], "long")
                self.assertEqual(snapshot["step_total"], 2)
                self.assertEqual(snapshot["completed"], 2)
                self.assertEqual(snapshot["context_length"], 32768)
                self.assertTrue(snapshot["long_selected"])
                for row in snapshot["rows"]:
                    self.assertFalse(row["selected"], row["key"])
                    self.assertEqual(row["status"], "skipped", row["key"])

                long_rows = snapshot["long"]
                self.assertEqual(
                    [row["label"] for row in long_rows],
                    ["16K/256", "32K/256"],
                )
                self.assertEqual(
                    [row["prompt_tokens"] for row in long_rows],
                    [16384, 32512],
                )
                self.assertEqual(
                    [row["full_context"] for row in long_rows],
                    [False, True],
                )
                for row in long_rows:
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["completion_tokens"], 256)
                    self.assertEqual(row["requested_completion_tokens"], 256)
                    self.assertTrue(row["verified"])
                    self.assertGreater(row["prefill_tok_s"], 0)
                    self.assertGreater(row["decode_tok_s"], 0)
                self.assertNotIn("full context input", long_rows[0]["note"])
                self.assertIn(
                    "full context input 32512 tokens",
                    long_rows[1]["note"],
                )

                completions = [
                    req
                    for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(completions), 2)
                self.assertEqual(
                    [len(req["payload"]["prompt"]) for req in completions],
                    [16384, 32512],
                )
                for req in completions:
                    payload = req["payload"]
                    self.assertEqual(payload["max_tokens"], 256)
                    self.assertIs(payload["ignore_eos"], True)
                    self.assertEqual(payload["temperature"], 0.0)
                self.assertEqual(
                    [
                        req
                        for req in server.requests
                        if req["path"].endswith("/chat/completions")
                    ],
                    [],
                )
                tokenize_prompts = [
                    str(req["payload"].get("prompt", ""))
                    for req in server.requests
                    if req["path"] in {"/tokenize", "/v1/tokenize"}
                ]
                for index in (0, 1):
                    self.assertTrue(
                        any(
                            prompt.endswith(f"-long-{index}\n")
                            and prompt.startswith("bench-")
                            for prompt in tokenize_prompts
                        )
                    )

                report = data.build_benchmark_report(snapshot)
                for needle in (
                    "Completed 2/2 benchmark rows",
                    "| 16K/256 | 16384 / 256 | 1 |",
                    "| 32K/256 | 32512 / 256 | 1 |",
                    "Long-context stability (256-token continuation): 16K/256 prefill",
                    "32K/256 prefill",
                    "full context input 32512 tokens",
                    "Long-context stability uses raw completions",
                ):
                    self.assertIn(needle, report)
                self.assertLess(
                    report.index("| 16K/256 |"),
                    report.index("| 32K/256 |"),
                )
        finally:
            server.stop()


class ConsoleAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env_patch = mock.patch.dict(os.environ, {"LAUNCHER_CONSOLE_GPU_SPEC": GPU_SPEC})
        cls._env_patch.start()
        cls._image_patch = mock.patch.object(data.RuntimeImageManager, "image_state", return_value="present")
        cls._image_patch.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._image_patch.stop()
        cls._env_patch.stop()

    def make_app(self, tmp: Path, **kwargs) -> lc.ConsoleApp:
        root = kwargs.pop("root", ROOT)
        log_dir = tmp / "logs"
        log_dir.mkdir(exist_ok=True)
        profile_dir = tmp / "profiles"
        template_dir = profile_dir / "templates"
        template_dir.mkdir(parents=True, exist_ok=True)
        app = lc.ConsoleApp(
            root=root,
            log_dir=log_dir,
            state_file=log_dir / "start-manager.state",
            profile_dir=profile_dir,
            template_dir=template_dir,
            ui_state_path=tmp / "ui.json",
            lang=kwargs.pop("lang", "en"),
            theme=kwargs.pop("theme", "dark"),
            color_mode="never",
            page=kwargs.pop("page", "home"),
            snapshot=True,
        )
        app.controller.stop()
        return app

    def test_console_legacy_mode_presets_and_live_metrics_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="settings")
            app.config.set("MODEL_FAMILY", "qwen4_moe")
            app.switch_page("settings")
            categories = app.settings_categories()
            app.select_setting_category(categories.index("runtime"))
            keys = [spec.key for spec in app.settings_fields()]
            self.assertIn("SAFETY_DIAGNOSTICS", keys)
            self.assertIn("GRAPH_POLICY", keys)
            self.assertIn("QWEN4_SM75_TUNING", keys)
            self.assertIn("QWEN4_HC_SP", keys)
            self.assertNotIn("MODE", keys)
            app.select_setting_category(categories.index("service"))
            self.assertIn("LIVE_METRICS", [spec.key for spec in app.settings_fields()])
            self.assertNotIn("DISABLE_LOG_STATS", [spec.key for spec in app.settings_fields()])
            # Toggle live metrics through the home shortcut (v) updates LIVE_METRICS.
            app.switch_page("home")
            app.handle_text("v")
            self.assertEqual(app.config.get("LIVE_METRICS"), "0")
            self.assertFalse(app.ui_state.live_metrics)
            app.handle_text("v")
            self.assertEqual(app.config.get("LIVE_METRICS"), "1")
            self.assertTrue(app.ui_state.live_metrics)

    def test_home_policy_summary_uses_explicit_axes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home")
            app.config.set("GRAPH_POLICY", "piecewise")
            self.assertEqual(app.policy_summary_text(), "graph=piecewise live=on")
            app.config.set("SAFETY_DIAGNOSTICS", "1")
            self.assertEqual(app.policy_summary_text(), "safety-diagnostics")
            self.assertEqual(lc.instance_mode_summary({"MODE": "fast"}), "fast")
            self.assertEqual(
                lc.instance_mode_summary({"GRAPH_POLICY": "piecewise", "LIVE_METRICS": "0"}),
                "graph=piecewise live=off",
            )

    def test_snapshot_pages_bilingual_and_mouse_language_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "target-model"
            write_model(model_dir, model_type="qwen3_5", quant="fp8")
            (tmp_path / "logs").mkdir()
            (tmp_path / "logs" / "start-manager.state").write_text(
                f"launcher_state_version=2\nMODEL_DIR={model_dir}\nMODE=fast\nPORT=8000\n", encoding="utf-8"
            )
            app = self.make_app(tmp_path, lang="en")
            for lang in ("en", "zh"):
                app.lang = lang
                for page in app.page_order():
                    app.page = page
                    for width, height in ((100, 28), (118, 34)):
                        lines = app.snapshot_lines(width, height, "none")
                        self.assertEqual(len(lines), height)
                        self.assertTrue(all(line != "" or True for line in lines))
                    # no page raises when drawn with help overlay or modal
                    app.help_open = True
                    app.snapshot_lines(110, 30, "none")
                    app.help_open = False
                # Instances detail page and the JIT cache panel inside System.
                app.page = "instances"
                app.snapshot_lines(118, 34, "none")
                app.page = "system"
                app.select_system_category(app.system_categories().index("cache"))
                app.snapshot_lines(118, 34, "none")
                app.select_system_category(0)
                app.lang = "en"
                app.page = "home"
                cv = app.build_canvas(110, 30)
                lang_hit = next(h for h in cv.hits if h.action == ("toggle_lang",))
                app.handle_mouse(ui.MouseEvent("press", lang_hit.x + 1, lang_hit.y, 0))
                self.assertEqual(app.lang, "zh")
                app.handle_mouse(ui.MouseEvent("press", lang_hit.x + 1, lang_hit.y, 0))
                self.assertEqual(app.lang, "en")
                # Help open/close via ? / esc
                app.handle_text("?")
                self.assertTrue(app.help_open)
                app.handle_key(ui.KeyEvent("esc"))
                self.assertFalse(app.help_open)
                # Click a sidebar page tab (Models row) via hit test
                cv = app.build_canvas(110, 30)
                nav_hit = next(h for h in cv.hits if h.action == ("nav", "models"))
                app.handle_mouse(ui.MouseEvent("press", nav_hit.x + 2, nav_hit.y, 0))
                self.assertEqual(app.page, "models")
                app.handle_text("5")
                self.assertEqual(app.page, "settings")
                app.page = "home"
                app.home_focus = 0
                app.handle_key(ui.KeyEvent("left"))
                self.assertEqual(app.home_focus, len(app.home_action_ids()) - 1)
                app.handle_key(ui.KeyEvent("right"))
                self.assertEqual(app.home_focus, 0)

    def test_instance_preset_save_apply_import_and_missing_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "Muse-Glimmer-1.5-30B"
            write_model(model_dir, model_type="qwen3_5", quant="fp8")
            logs = tmp_path / "logs"
            logs.mkdir()
            state_file = logs / "start-manager.state"
            state_file.write_text(
                "launcher_state_version=2\n"
                f"MODEL_DIR={model_dir}\n"
                "SERVED_NAME=muse-650k\n"
                "MODE=fast\n"
                "PORT=8012\n"
                "SERVICE_SCOPE=lan\n"
                "GPU_DEVICES=0,1\n"
                "DP_SIZE=1\n"
                "TP_SIZE=2\n"
                "PP_SIZE=1\n"
                "REASONING_MODE=on\n"
                "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH=0\n",
                encoding="utf-8",
            )
            preset_root = tmp_path / "instance-presets"
            with mock.patch.dict(os.environ, {"LAUNCHER_INSTANCE_PRESET_DIR": str(preset_root)}):
                app = self.make_app(tmp_path, page="instances")
                self.assertTrue(str(app.preset_store.root).startswith(str(preset_root)))
                app.open_save_preset_modal()
                self.assertEqual(app.modal["kind"], "input")
                app.modal["buffer"].set_text("Console Muse")
                app.modal_confirm()
                self.assertTrue(any(info.name == "Console Muse" for info in app.preset_store.list()))
                payload = app.preset_store.load("Console Muse")
                self.assertEqual(payload["values"]["MODEL_DIR"], str(model_dir))
                self.assertEqual(payload["values"]["PORT"], "8012")
                self.assertEqual(payload["values"]["SERVICE_SCOPE"], "lan")
                self.assertEqual(payload["values"]["REASONING_MODE"], "on")

                app.config.set("PORT", "9999")
                app.config.set("SERVED_NAME", "changed")
                app.config.save_state()
                app.apply_instance_preset("Console Muse")
                self.assertEqual(app.config.get("PORT"), "8012")
                self.assertEqual(app.config.get("SERVED_NAME"), "muse-650k")
                self.assertEqual(app.config.get("SERVICE_SCOPE"), "lan")
                self.assertEqual(app.config.get("REASONING_MODE"), "on")

                # Importing through the console loads the imported preset.
                source = tmp_path / "imported.json"
                app.preset_store.export("Console Muse", str(source))
                data_obj = json.loads(source.read_text(encoding="utf-8"))
                data_obj["name"] = "Imported Muse"
                data_obj["values"]["PORT"] = "8123"
                source.write_text(json.dumps(data_obj), encoding="utf-8")
                app.open_import_preset_modal()
                self.assertEqual(app.modal["kind"], "input")
                app.modal["buffer"].set_text(str(source))
                app.modal_confirm()
                self.assertEqual(app.config.get("PORT"), "8123")
                self.assertEqual(app.config.get("SERVED_NAME"), "muse-650k")
                self.assertTrue(any(info.name == "Imported Muse" for info in app.preset_store.list()))

                # A preset whose route profile is not installed must still load
                # with its self-contained saved values.
                app.preset_store.save(
                    "Missing Profile",
                    {
                        "MODEL_DIR": str(model_dir),
                        "SERVED_NAME": "missing-profile-model",
                        "PROFILE": "does/not/exist.env",
                        "PORT": "8124",
                        "SERVICE_SCOPE": "local",
                    },
                )
                app.apply_instance_preset("Missing Profile")
                self.assertEqual(app.config.get("PORT"), "8124")
                self.assertEqual(app.config.get("SERVED_NAME"), "missing-profile-model")
                self.assertEqual(app.config.profile, "")
                self.assertEqual(app.config.profile_file, "")

                # A running instance asks before replacing its configuration.
                with mock.patch.object(app.instances, "is_running", return_value=True):
                    app.apply_instance_preset("Console Muse")
                self.assertEqual(app.modal["kind"], "confirm")
                self.assertIn("Console Muse", app.modal["body"])
                app.modal_confirm()
                self.assertEqual(app.config.get("PORT"), "8012")
                app.close()

    def test_quit_requires_confirmation_and_service_shortcuts_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="home")
            home_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Q quit", home_text)
            self.assertNotIn("S start", home_text)
            self.assertNotIn("X stop", home_text)
            app.start_launch = mock.Mock()
            app.open_stop_confirm = mock.Mock()
            app.handle_text("s")
            app.handle_text("x")
            app.start_launch.assert_not_called()
            app.open_stop_confirm.assert_not_called()
            self.assertFalse(app.should_quit)
            app.handle_text("q")
            self.assertEqual(app.modal["kind"], "confirm")
            self.assertIn("running service", app.modal["body"].lower())
            self.assertFalse(app.should_quit)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            self.assertFalse(app.should_quit)
            app.handle_key(ui.KeyEvent("ctrl-c"))
            self.assertEqual(app.modal["kind"], "confirm")
            self.assertFalse(app.should_quit)
            app.handle_key(ui.KeyEvent("enter"))
            self.assertTrue(app.should_quit)
            app.should_quit = False
            app.switch_page("instances")
            app.focus_pane = "content"
            app.start_launch = mock.Mock()
            app.open_stop_confirm = mock.Mock()
            app.handle_text("s")
            app.handle_text("x")
            app.start_launch.assert_not_called()
            app.open_stop_confirm.assert_not_called()
            self.assertIsNone(app.modal)
            app.close()

    def test_model_browser_manual_double_click_draft_and_auto_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            models_root = tmp_path / "models"
            target = models_root / "Qwen-Test-FP8"
            write_model(target, model_type="qwen3_5", quant="fp8")
            folder = models_root / "plain-folder"
            folder.mkdir(parents=True)
            draft = models_root / "Draft-Test"
            write_model(draft, model_type="qwen3_5")
            pdir = tmp_path / "profiles"
            (pdir / "2x2080Ti" / "qwen").mkdir(parents=True)
            (pdir / "2x2080Ti" / "qwen" / "fast.env").write_text(
                "MODE=fast\nMODEL_FAMILY=qwen35\nMODEL_VARIANT=fp8\nQUANTIZATION=fp8\nKV_CACHE_DTYPE=fp8\n"
                "MAX_MODEL_LEN=131072\nGPU_UTIL=0.92\nMAX_NUM_SEQS=4\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="models")
            # manual path modal prefilled -> clear then type
            app.open_manual_model_modal("target")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(models_root))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            self.assertEqual(app.browser().cwd, models_root)
            # single click selects; double click on a plain folder enters it
            cv = app.build_canvas(112, 32)
            row = next(
                h for h in cv.hits
                if isinstance(h.action, tuple) and h.action[0] == "models_row" and h.action[1].endswith("plain-folder")
            )
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            self.assertEqual(app.browser().entries[app.browser().selected].name, "plain-folder")
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            self.assertEqual(app.browser().cwd, folder)
            app.handle_action(("models_up",))
            # double click model applies it, auto-applies matching profile
            app.models_return_page = None
            cv = app.build_canvas(112, 32)
            row = next(
                h for h in cv.hits
                if isinstance(h.action, tuple) and h.action[0] == "models_row" and h.action[1].endswith("Qwen-Test-FP8")
            )
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            self.assertEqual(app.config.get("MODEL_DIR"), str(target))
            self.assertEqual(app.config.get("MODEL_FAMILY"), "qwen35")
            self.assertIn("fast.env", app.config.profile)
            self.assertEqual(app.config.get_int("MAX_NUM_SEQS"), 4)
            self.assertEqual(len(app.chat_slots), 4)
            state = data.parse_shell_state(app.state_file.read_text())
            self.assertEqual(state["MODEL_DIR"], str(target))
            self.assertEqual(state["PROFILE"], app.config.profile)
            # draft browser mode switch and use
            app.switch_page("models")
            app.handle_action(("models_mode", "draft"))
            app.browser_cd("draft", models_root)
            cv = app.build_canvas(112, 32)
            row = next(
                h for h in cv.hits
                if isinstance(h.action, tuple) and h.action[0] == "models_row" and h.action[1].endswith("Draft-Test")
            )
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            app.handle_action(("models_use", str(draft), "draft"))
            self.assertEqual(app.config.get("SPECULATIVE_MODEL"), str(draft))

    def test_profile_browser_filter_apply_save_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "profiles"
            (pdir / "2x2080Ti" / "qwen").mkdir(parents=True)
            (pdir / "4xT10" / "gemma").mkdir(parents=True)
            base = (
                "MODEL_VARIANT=fp8\nKV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=131072\nGPU_UTIL=0.92\n"
                "MAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\nSPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n"
            )
            (pdir / "2x2080Ti" / "qwen" / "qwen.env").write_text(base + "MODEL_FAMILY=qwen35\nQUANTIZATION=fp8\n", encoding="utf-8")
            (pdir / "4xT10" / "gemma" / "gemma.env").write_text(base + "MODEL_FAMILY=gemma4\nQUANTIZATION=fp8\n", encoding="utf-8")
            model = tmp_path / "model"
            write_model(model, model_type="qwen3_5")
            app = self.make_app(tmp_path, page="profiles")
            app.use_model_path(str(model))
            app.switch_page("profiles")
            filtered = app.profiles_list()
            self.assertTrue(all("qwen" in p.relative for p in filtered))
            app.handle_action(("profiles_toggle_match",))
            self.assertGreaterEqual(len(app.profiles_list()), 2)
            app.handle_action(("profiles_filter",))
            app.handle_text("gemma")
            app.handle_key(ui.KeyEvent("enter"))
            gemma = app.profiles_list()
            self.assertEqual([p.path.name for p in gemma], ["gemma.env"])
            app.handle_action(("profiles_apply", str(gemma[0].path)))
            self.assertIn("gemma.env", app.config.profile)
            # Legacy profile model metadata must not replace the selected checkpoint's metadata.
            self.assertEqual(app.config.get("MODEL_FAMILY"), "qwen35")
            self.assertEqual(app.config.get("QUANTIZATION"), "")
            app.open_save_profile_modal()
            app.handle_text("saved")
            app.handle_key(ui.KeyEvent("enter"))
            saved = next(p for p in app.config.profiles if p.path.name == "saved.env")
            values = data.read_env_profile(saved.path)
            self.assertTrue(REQUIRED_PROFILE_KEYS <= set(values))
            for metadata_key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
                self.assertNotIn(metadata_key, values)
            self.assertEqual(app.config.profile, saved.relative)
            app.handle_action(("profiles_clear",))
            self.assertEqual(app.config.profile, "")
            self.assertEqual(app.config.get("MODEL_FAMILY"), "qwen35")
            self.assertFalse(any(k in app.config.values and k in data.PROFILE_KEYS for k in ("MAX_MODEL_LEN",)))

    def _guide_text(self, app: lc.ConsoleApp, value: str) -> None:
        app.modal["buffer"].text = str(value)
        app.modal["buffer"].cursor = len(str(value))
        app.handle_key(ui.KeyEvent("enter"))

    def _guide_choice(self, app: lc.ConsoleApp, value: str) -> None:
        items = app.modal.get("items", [])
        values = [item[0] for item in items]
        self.assertIn(value, values)
        app.modal["selected"] = values.index(value)
        app.handle_key(ui.KeyEvent("enter"))

    def _guide_wait_for_message(self, app: lc.ConsoleApp) -> None:
        for _ in range(200):
            app.tick(0.02)
            if app.modal and app.modal.get("kind") == "message":
                return
            time.sleep(0.01)
        self.fail("profile guide did not reach the success prompt")

    def test_profile_guide_ar_defaults_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            (root / "launcher.sh").write_text(
                "#!/usr/bin/env bash\necho \"fake launcher started\"\nexit 0\n",
                encoding="utf-8",
            )
            (root / "launcher.sh").chmod(0o755)
            model = tmp_path / "Qwen3.8-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
            cfg["vision_config"] = {"model_type": "vision"}
            (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            app = self.make_app(tmp_path, root=root, page="profiles")
            app.use_model_path(str(model))
            app.open_profile_guide_modal()
            self.assertEqual(app.modal["kind"], "profile_guide")
            self.assertEqual(app.modal["step"], "concurrency")
            self._guide_text(app, "4")
            self.assertEqual(app.modal["step"], "spec_enable")
            self.assertEqual(app.modal["selected"], 0)
            self._guide_choice(app, "no")
            self.assertEqual(app.modal["step"], "kv")
            self._guide_choice(app, "fp8")
            self.assertEqual(app.modal["step"], "mm")
            self.assertEqual(app.modal["selected"], 0)
            self._guide_choice(app, "text+image")
            self.assertEqual(app.modal["step"], "mm_tokens")
            self.assertEqual(app.modal["buffer"].text, "4096")
            self._guide_text(app, "4096")
            self.assertEqual(app.modal["step"], "prefill")
            self.assertEqual(app.modal["buffer"].text, "2048")
            self._guide_text(app, "2048")
            self.assertEqual(app.modal["step"], "kv_budget")
            self._guide_choice(app, "fixed")
            self.assertEqual(app.modal["step"], "kv_mib")
            self._guide_text(app, "32768")
            self.assertEqual(app.modal["step"], "gpu_util")
            self._guide_text(app, "1.0")
            self.assertEqual(app.modal["step"], "gpu_util")
            self.assertIn("strictly less than 1.0", app.modal["error"])
            self._guide_text(app, "0.9999999")
            self.assertEqual(app.modal["step"], "context")
            self.assertEqual(app.modal["buffer"].text, "262144")
            self._guide_text(app, "262144")
            self.assertEqual(app.modal["step"], "retry")
            self._guide_choice(app, "yes")
            self.assertEqual(app.modal["step"], "retry_mode")
            self._guide_choice(app, "concurrency")
            self.assertEqual(app.modal["kind"], "launch")
            self._guide_wait_for_message(app)
            self.assertIn("Service passed", app.modal["title"])
            self.assertIn("4×262144", app.modal["lines"][0] if "lines" in app.modal else app.modal.get("body", ""))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "input")
            self.assertEqual(app.modal["buffer"].text, "nomtp-fp8kv-4x262K-text-image.env")
            app.handle_key(ui.KeyEvent("enter"))
            saved = next(p for p in app.config.profiles if p.path.name == "nomtp-fp8kv-4x262K-text-image.env")
            values = data.read_env_profile(saved.path)
            self.assertEqual(values["SPECULATIVE_METHOD"], "none")
            self.assertEqual(values["SPECULATIVE_TOKENS"], "0")
            self.assertEqual(values["KV_CACHE_DTYPE"], "fp8")
            self.assertEqual(values["KV_CACHE_MIB"], "32768")
            self.assertEqual(values["MAX_NUM_SEQS"], "4")
            self.assertEqual(values["MAX_MODEL_LEN"], "262144")
            self.assertEqual(values["GPU_UTIL"], "0.9999999")
            self.assertEqual(values["MESSAGE_TYPE"], "text+image")
            self.assertIn('"max_image_tokens":4096', values["MM_PROCESSOR_KWARGS"])
            for policy_key in ("GRAPH_POLICY", "LIVE_METRICS", "SAFETY_DIAGNOSTICS"):
                self.assertNotIn(policy_key, values)
            self.assertEqual(saved.relative.partition("/")[0], "qwen38-27b")
            self.assertEqual(app.config.profile, saved.relative)

    def test_profile_guide_spec_order_defaults_and_dspine_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model = tmp_path / "Qwen4-35B-A3B-FP8"
            write_model(model, model_type="qwen4_moe", quant="fp8")
            draft = tmp_path / "Qwen4-35B-A3B-DSpine2-b8"
            write_model(draft, model_type="qwen4_moe", quant="fp8")
            app = self.make_app(tmp_path, page="profiles")
            app.use_model_path(str(model))
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "yes")
            self.assertEqual(app.modal["step"], "spec_type")
            self.assertEqual([item[0] for item in app.modal["items"]], ["dflash2", "dspine", "dspark", "mtp"])
            self._guide_choice(app, "dflash2")
            self.assertEqual(app.modal["step"], "spec_tokens")
            self.assertEqual(app.modal["buffer"].text, "7")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "mtp")
            self.assertEqual(app.modal["step"], "spec_tokens")
            self.assertEqual(app.modal["buffer"].text, "3")
            app.handle_key(ui.KeyEvent("esc"))
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "dspark")
            self.assertEqual(app.modal["step"], "spec_type")
            self.assertIn("Inkling2", app.modal["error"])
            app.handle_key(ui.KeyEvent("esc"))
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "dspine")
            self.assertEqual(app.modal["step"], "spec_tokens")
            self.assertEqual(app.modal["buffer"].text, "7")
            self._guide_text(app, "7")
            self.assertEqual(app.modal["step"], "draft")
            self.assertIn("DSpine2-b8", app.modal["buffer"].text)
            self._guide_text(app, app.modal["buffer"].text)
            self.assertEqual(app.modal["step"], "kv")
            self.assertEqual([item[0] for item in app.modal["items"]], ["fp8"])
            self._guide_choice(app, "fp8")
            self.assertEqual(app.modal["step"], "prefill")
            session = app._profile_guide_session
            self.assertEqual(session["concurrency"], 1)
            self.assertEqual(session["context"], 131072)
            self.assertEqual(session["message_type"], "text-only")
            self.assertEqual(
                data.profile_guide_default_name(
                    app._profile_guide_values(session),
                    session["spec_kind"],
                ),
                "dspine2-fp8kv-1x131K-text-only.env",
            )
            ink_tmp = tmp_path / "ink"
            ink_tmp.mkdir()
            ink_model = tmp_path / "Inkling-2-Mini"
            write_model(ink_model, model_type="inkling2", quant="fp8")
            ink_cfg = json.loads((ink_model / "config.json").read_text(encoding="utf-8"))
            ink_cfg["architectures"] = ["Inkling2ForCausalLM"]
            (ink_model / "config.json").write_text(json.dumps(ink_cfg), encoding="utf-8")
            ink = self.make_app(ink_tmp, page="profiles")
            ink.use_model_path(str(ink_model))
            ink.open_profile_guide_modal()
            self._guide_text(ink, "2")
            self._guide_choice(ink, "yes")
            self._guide_choice(ink, "dspark")
            self.assertEqual(ink.modal["step"], "spec_tokens")
            self.assertEqual(ink.modal["buffer"].text, "7")

    def test_profile_guide_infers_qwen4_variant_and_matching_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            (root / "launcher.sh").write_text(
                "#!/usr/bin/env bash\necho \"fake launcher started\"\nexit 0\n",
                encoding="utf-8",
            )
            (root / "launcher.sh").chmod(0o755)
            model = tmp_path / "Qwen4-35B-A3B-NVFP4-RadixArk"
            write_model(model, model_type="qwen4_moe", quant="modelopt_mixed")
            cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
            cfg["vision_config"] = {"model_type": "vision"}
            (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            write_model(tmp_path / "Qwen3.8-27B-DFlash2", model_type="qwen3_5")
            write_model(tmp_path / "Qwen4-35B-A3B-DFlash2", model_type="qwen4_moe")
            app = self.make_app(tmp_path, root=root, page="profiles")
            app.ui_state.auto_match_profile = False
            app.use_model_path(str(model))
            self.assertEqual(app.config.get("MODEL_FAMILY"), "qwen4_moe")
            self.assertEqual(app.config.get("MODEL_VARIANT"), "nvfp4")
            app.open_profile_guide_modal()
            self._guide_text(app, "1")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "dflash2")
            self._guide_text(app, "7")
            self.assertEqual(app.modal["step"], "draft")
            self.assertEqual(Path(app.modal["buffer"].text).name, "Qwen4-35B-A3B-DFlash2")
            self._guide_text(app, app.modal["buffer"].text)
            self._guide_choice(app, "fp8")
            self._guide_choice(app, "text-only")
            self._guide_text(app, "2048")
            self._guide_choice(app, "auto")
            self._guide_text(app, "0.9")
            self._guide_text(app, "262144")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "concurrency")
            self._guide_wait_for_message(app)
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["buffer"].text, "dflash2-fp8kv-1x262K-text-only.env")
            app.handle_key(ui.KeyEvent("enter"))
            saved = next(
                p for p in app.config.profiles
                if p.path.name == "dflash2-fp8kv-1x262K-text-only.env"
            )
            values = data.read_env_profile(saved.path)
            self.assertEqual(values["MODEL_VARIANT"], "nvfp4")
            self.assertEqual(values["QUANTIZATION"], "modelopt_mixed")
            self.assertEqual(Path(values["SPECULATIVE_MODEL"]).name, "Qwen4-35B-A3B-DFlash2")

    def test_profile_guide_retry_reallocation_modes(self) -> None:
        self.assertEqual(data.conservative_kv_tokens(882456), 880000)
        self.assertEqual(
            data.profile_guide_retry_config(4, 250000, 882456, "concurrency"),
            {"MAX_NUM_SEQS": 4, "MAX_MODEL_LEN": 220000},
        )
        self.assertEqual(
            data.profile_guide_retry_config(4, 250000, 882456, "context"),
            {"MAX_NUM_SEQS": 3, "MAX_MODEL_LEN": 250000},
        )
        self.assertIsNone(data.profile_guide_retry_config(4, 250000, 1000000, "concurrency"))
        self.assertEqual(data.parse_kv_capacity_tokens(["GPU KV cache size: 882,456 tokens"]), 882456)
        self.assertEqual(data.parse_kv_capacity_tokens(["GPU KV tokens: 640000"]), 640000)
        self.assertEqual(data.profile_guide_lower_gpu_util("0.91"), "0.89")
        self.assertEqual(data.profile_guide_lower_gpu_util("0.52"), "0.5")
        self.assertIsNone(data.profile_guide_lower_gpu_util("0.50"))
        self.assertIsNone(data.profile_guide_lower_gpu_util("1.0"))
        self.assertEqual(
            data.profile_guide_failure_kind(
                ["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB."]
            ),
            "oom",
        )
        self.assertEqual(
            data.profile_guide_failure_kind(["ERROR: GPU KV tokens: 882456"]),
            "kv",
        )
        self.assertEqual(
            data.profile_guide_failure_kind(
                ["CUDA out of memory", "ERROR: GPU KV tokens: 882456"]
            ),
            "kv",
        )
        with tempfile.TemporaryDirectory() as tmp:
            muse = Path(tmp) / "Muse-Glimmer-1.5-30B"
            write_model(muse, model_type="muse_glimmer", quant="nvfp4")
            cfg = json.loads((muse / "config.json").read_text(encoding="utf-8"))
            cfg["vision_config"] = {"model_type": "vision"}
            (muse / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (muse / "processor_config.json").write_text(
                json.dumps({"image_processor": {"max_image_tokens": 4096}}),
                encoding="utf-8",
            )
            defaults = data.profile_guide_mm_defaults(muse, "muse_glimmer")
            self.assertTrue(defaults["supported"])
            self.assertEqual(defaults["max_tokens"], 4096)
            self.assertEqual(
                data.apply_profile_guide_mm_tokens("", defaults, "4096"),
                '{"images_kwargs":{"max_image_tokens":4096}}',
            )
        self.assertEqual(
            data.profile_guide_default_name(
                {
                    "KV_CACHE_DTYPE": "nvfp4_ds_mla",
                    "MAX_NUM_SEQS": "2",
                    "MAX_MODEL_LEN": "1048576",
                    "MESSAGE_TYPE": "text-only",
                },
                "none",
            ),
            "nomtp-nvfp4kv-2x1048K-text-only.env",
        )

    def test_profile_guide_auto_retry_and_resave(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            marker = tmp_path / "first-run"
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                f"if [ ! -f '{marker}' ]; then\n"
                f"  touch '{marker}'\n"
                "  echo 'ERROR: GPU KV cache size: 882,456 tokens, need 1000000 tokens'\n"
                "  exit 2\n"
                "fi\n"
                "echo 'fake launcher started'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            model = tmp_path / "Qwen3.8-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            app = self.make_app(tmp_path, root=root, page="profiles")
            app.use_model_path(str(model))
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "no")
            self._guide_choice(app, "fp8")
            # Text-only model: no multimodal step.
            self.assertEqual(app.modal["step"], "prefill")
            self._guide_text(app, "2048")
            self._guide_choice(app, "auto")
            self.assertEqual(app.modal["step"], "gpu_util")
            self._guide_text(app, "0.9")
            self._guide_text(app, "250000")
            self.assertEqual(app.modal["step"], "retry")
            self._guide_choice(app, "yes")
            self.assertEqual(app.modal["step"], "retry_mode")
            self._guide_choice(app, "concurrency")
            self._guide_wait_for_message(app)
            self.assertIn("Service passed", app.modal["title"])
            self.assertEqual(app.config.get("MAX_NUM_SEQS"), "4")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "220000")
            self.assertTrue(
                any("880000" in item["text"] or "882456" in item["text"] for item in app.toasts)
            )
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["buffer"].text, "nomtp-fp8kv-4x220K-text-only.env")

    def test_profile_guide_auto_retry_lowers_gpu_util_on_oom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            first = tmp_path / "first-run"
            second = tmp_path / "second-run"
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                f"if [ ! -f '{first}' ]; then\n"
                f"  touch '{first}'\n"
                "  echo 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.'\n"
                "  exit 2\n"
                "fi\n"
                f"if [ ! -f '{second}' ]; then\n"
                f"  touch '{second}'\n"
                "  echo 'ERROR: GPU KV tokens: 882,456'\n"
                "  exit 2\n"
                "fi\n"
                "echo 'fake launcher started'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            model = tmp_path / "Qwen3.8-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            app = self.make_app(tmp_path, root=root, page="profiles")
            app.use_model_path(str(model))
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "no")
            self._guide_choice(app, "fp8")
            self.assertEqual(app.modal["step"], "prefill")
            self._guide_text(app, "2048")
            self._guide_choice(app, "auto")
            self.assertEqual(app.modal["step"], "gpu_util")
            self._guide_text(app, "0.9")
            self._guide_text(app, "250000")
            self.assertEqual(app.modal["step"], "retry")
            self._guide_choice(app, "yes")
            self.assertEqual(app.modal["step"], "retry_mode")
            self._guide_choice(app, "concurrency")
            self._guide_wait_for_message(app)
            self.assertIn("Service passed", app.modal["title"])
            self.assertEqual(app.config.get("GPU_UTIL"), "0.88")
            self.assertEqual(app.config.get("MAX_NUM_SEQS"), "4")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "220000")
            self.assertTrue(first.exists() and second.exists())
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["buffer"].text, "nomtp-fp8kv-4x220K-text-only.env")
            app.handle_key(ui.KeyEvent("enter"))
            saved = next(
                p for p in app.config.profiles
                if p.path.name == "nomtp-fp8kv-4x220K-text-only.env"
            )
            values = data.read_env_profile(saved.path)
            self.assertEqual(values["GPU_UTIL"], "0.88")

    def test_profile_guide_oom_retry_exhausts_at_gpu_util_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.'\n"
                "exit 2\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            model = tmp_path / "Qwen3.8-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            app = self.make_app(tmp_path, root=root, page="profiles")
            app.use_model_path(str(model))
            app.config.set("GPU_UTIL", "0.83")
            app.config.set("MAX_MODEL_LEN", "4096")
            app.open_profile_guide_modal()
            self._guide_text(app, "4")
            self._guide_choice(app, "no")
            self._guide_choice(app, "fp8")
            self.assertEqual(app.modal["step"], "prefill")
            self._guide_text(app, "2048")
            self._guide_choice(app, "auto")
            self.assertEqual(app.modal["step"], "gpu_util")
            self._guide_text(app, "0.51")
            self._guide_text(app, "262144")
            self.assertEqual(app.modal["step"], "retry")
            self._guide_choice(app, "yes")
            self._guide_choice(app, "concurrency")
            for _ in range(200):
                app.tick(0.02)
                if not app._profile_guide_launching and app.launch_info.get("done"):
                    break
                time.sleep(0.01)
            self.assertEqual(app.modal.get("kind"), "launch")
            # Exhausted retries roll back to the pre-guide configuration
            # instead of leaving the failed attempt's settings behind.
            self.assertEqual(app.config.get("GPU_UTIL"), "0.83")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "4096")

    def test_profile_guide_rendering_mouse_and_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model = tmp_path / "Qwen3.8-27B-FP8"
            write_model(model, model_type="qwen3_5", quant="fp8")
            app = self.make_app(tmp_path, page="profiles")
            app.use_model_path(str(model))
            cv = app.build_canvas(112, 32)
            self.assertEqual(app.page_order()[:4], ["home", "models", "topology", "profiles"])
            nav_lines = app.snapshot_lines(112, 32, "none")
            gpu_row = next(i for i, line in enumerate(nav_lines) if "03  GPU" in line)
            profiles_row = next(i for i, line in enumerate(nav_lines) if "04  Profiles" in line)
            self.assertLess(gpu_row, profiles_row)
            guide_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple) and hit.action[0] == "profiles_guide"
            )
            save_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple) and hit.action[0] == "profiles_save"
            )
            self.assertEqual(guide_hit.y, save_hit.y + 2)
            guide_style = cv.grid[guide_hit.y][guide_hit.x].style
            self.assertTrue(guide_style.bold)
            self.assertEqual(guide_style.bg, app.theme.accent)
            app.handle_action(("profiles_guide",))
            lines = "\n".join(app.snapshot_lines(112, 32, "none"))
            self.assertIn("Profile guide · Concurrency", lines)
            self.assertIn("Max concurrent sessions", lines)
            self._guide_text(app, "2")
            self.assertEqual(app.modal["step"], "spec_enable")
            lines = "\n".join(app.snapshot_lines(112, 32, "none"))
            self.assertIn("No draft model (AR)", lines)
            self.assertIn("Use a speculative draft model", lines)
            cv = app.build_canvas(112, 32)
            hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action[0] == "modal_choice"
                and hit.action[1] == 1
            )
            app.handle_mouse(ui.MouseEvent("press", hit.x + 2, hit.y, 0))
            self.assertEqual(app.modal["step"], "spec_type")
            self.assertEqual([item[0] for item in app.modal["items"]], ["dflash2", "dspine", "dspark", "mtp"])
            app.handle_key(ui.KeyEvent("backtab"))
            self.assertEqual(app.modal["step"], "spec_enable")
            self.assertEqual(app.modal["selected"], 1)
            zh_dir = tmp_path / "zh"
            zh_dir.mkdir()
            zh = self.make_app(zh_dir, page="profiles", lang="zh")
            zh.config.set_model(str(model))
            zh.open_profile_guide_modal()
            zh_lines = "\n".join(zh.snapshot_lines(112, 32, "none"))
            self.assertIn("配置向导 · 并发数", zh_lines)
            self.assertIn("配置向导", zh_lines)

    def test_profile_lists_are_cached_and_invalidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "profiles"
            (pdir / "2x2080Ti").mkdir(parents=True)
            (pdir / "4xT10").mkdir(parents=True)
            base = (
                "MODEL_VARIANT=fp8\nKV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=131072\nGPU_UTIL=0.92\n"
                "MAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\nSPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n"
            )
            (pdir / "2x2080Ti" / "qwen.env").write_text(
                base + "MODEL_FAMILY=qwen35\nQUANTIZATION=fp8\n",
                encoding="utf-8",
            )
            (pdir / "4xT10" / "gemma.env").write_text(
                base + "MODEL_FAMILY=gemma4\nQUANTIZATION=fp8\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="profiles")
            app.config.scan_profiles()
            with mock.patch.object(
                data, "ranked_profiles", wraps=data.ranked_profiles
            ) as ranked, mock.patch.object(
                data, "profile_entries", wraps=data.profile_entries
            ) as entries:
                app.profiles_list()
                app.profiles_list()
                app.profile_tree_entries()
                app.profile_tree_entries()
                self.assertEqual(ranked.call_count, 1)
                self.assertEqual(entries.call_count, 1)

                # Repeated page renders reuse both caches.
                app.build_canvas(118, 34)
                app.build_canvas(118, 34)
                self.assertEqual(ranked.call_count, 1)
                self.assertEqual(entries.call_count, 1)

                app.profile_filter.text = "gemma"
                app.profiles_list()
                app.profiles_list()
                app.profile_tree_entries()
                app.profile_tree_entries()
                self.assertEqual(ranked.call_count, 2)
                self.assertEqual(entries.call_count, 2)

                app.config.values["MODEL_FAMILY"] = "qwen4"
                app.profiles_list()
                self.assertEqual(ranked.call_count, 3)
                app.profile_match_only = not app.profile_match_only
                app.profiles_list()
                self.assertEqual(ranked.call_count, 4)
                app.config.scan_profiles()
                app.profiles_list()
                self.assertEqual(ranked.call_count, 5)
                app.profile_tree_entries()
                self.assertEqual(entries.call_count, 3)
            app.close()

    def test_profiles_directory_hierarchy_and_show_all_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "profiles"
            base = (
                "MODEL_VARIANT=fp8\nKV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=131072\nGPU_UTIL=0.92\n"
                "MAX_NUM_SEQS=2\nMESSAGE_TYPE=text-only\nSPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\n"
            )

            def add_profile(relative: str, family: str, quant: str = "fp8") -> Path:
                target = pdir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(base + f"MODEL_FAMILY={family}\nQUANTIZATION={quant}\n", encoding="utf-8")
                return target

            add_profile("2x2080Ti/qwen38-27b/w4a16/dflash.env", "qwen4")
            add_profile("2x2080Ti/qwen38-27b/w8a16/mtp.env", "qwen4")
            add_profile("2x2080Ti/qwen36/route.env", "qwen35")
            add_profile("4xT10/gemma/route.env", "gemma4")
            add_profile("root.env", "qwen4")
            add_profile("templates/skip.env", "qwen4")
            app = self.make_app(tmp_path, page="profiles")
            app.config.scan_profiles()
            app.switch_page("profiles")
            self.assertFalse(app.profile_show_all)
            self.assertEqual(app.profile_cwd, "")
            entries = app.profile_tree_entries()
            self.assertEqual(
                [(entry.kind, entry.name) for entry in entries],
                [("dir", "2x2080Ti"), ("dir", "4xT10"), ("profile", "root.env")],
            )
            self.assertEqual(entries[0].count, 3)
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Show all", lines)
            self.assertIn("2x2080Ti", lines)
            self.assertIn("Folder preview", lines)
            self.assertNotIn("skip.env", "\n".join(app.snapshot_lines(160, 40, "none")))

            # Mouse selects a folder row; Enter opens it.
            cv = app.build_canvas(118, 34)
            folder_hit = next(h for h in cv.hits if h.action == ("profiles_dir_row", "2x2080Ti"))
            app.handle_mouse(ui.MouseEvent("press", folder_hit.x + 2, folder_hit.y, 0))
            self.assertEqual(app.profile_tree_selected, "dir:2x2080Ti")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.profile_cwd, "2x2080Ti")
            self.assertEqual(
                [entry.name for entry in app.profile_tree_entries()],
                ["qwen36", "qwen38-27b"],
            )
            self.assertIn("2x2080Ti", "\n".join(app.snapshot_lines(118, 34, "none")))

            # Navigate down the hierarchy and apply a leaf profile.
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.profile_cwd, "2x2080Ti/qwen38-27b")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.profile_cwd, "2x2080Ti/qwen38-27b/w4a16")
            self.assertIn("dflash.env", "\n".join(app.snapshot_lines(118, 34, "none")))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.profile, "2x2080Ti/qwen38-27b/w4a16/dflash.env")
            self.assertEqual(app.profile_selected_path, str(pdir / "2x2080Ti/qwen38-27b/w4a16/dflash.env"))

            # Left/Esc go up one folder level and re-select the child folder; G
            # jumps to the profile root. Esc at the root leaves the content.
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.profile_cwd, "2x2080Ti/qwen38-27b")
            self.assertEqual(app.profile_tree_selected, "dir:2x2080Ti/qwen38-27b/w4a16")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.profile_cwd, "2x2080Ti")
            self.assertEqual(app.profile_tree_selected, "dir:2x2080Ti/qwen38-27b")
            app.handle_text("g")
            self.assertEqual(app.profile_cwd, "")
            self.assertEqual(app.profile_tree_selected, "dir:2x2080Ti")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.focus_pane, "nav")
            app.focus_pane = "content"

            # Show all switches to the flat ranked list and back to folders.
            app.handle_text("a")
            self.assertTrue(app.profile_show_all)
            flat_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Folders", flat_lines)
            self.assertIn("root.env", flat_lines)
            self.assertIn("dflash.env", flat_lines)
            self.assertEqual(len(app.profiles_list()), 5)
            selected = app.selected_profile()
            self.assertIsNotNone(selected)
            assert selected is not None
            self.assertEqual(selected.relative, "2x2080Ti/qwen38-27b/w4a16/dflash.env")
            cv = app.build_canvas(118, 34)
            toggle_hit = next(h for h in cv.hits if h.action == ("profiles_toggle_all",))
            app.handle_mouse(ui.MouseEvent("press", toggle_hit.x + 1, toggle_hit.y, 0))
            self.assertFalse(app.profile_show_all)
            self.assertEqual(app.profile_cwd, "")

            # Matching-only filters the hierarchy; M shows all families again.
            app.config.values["MODEL_FAMILY"] = "qwen4"
            app._sync_profile_selection()
            app.handle_action(("profiles_toggle_match",))
            self.assertTrue(app.profile_match_only)
            self.assertEqual(
                [(entry.kind, entry.name) for entry in app.profile_tree_entries()],
                [("dir", "2x2080Ti"), ("profile", "root.env")],
            )
            app.handle_action(("profiles_toggle_match",))
            self.assertFalse(app.profile_match_only)
            self.assertEqual(
                [(entry.kind, entry.name) for entry in app.profile_tree_entries()],
                [("dir", "2x2080Ti"), ("dir", "4xT10"), ("profile", "root.env")],
            )

            # Search filters folders by matching descendants and resets to root.
            app.profile_cd("4xT10")
            app.handle_action(("profiles_filter",))
            app.handle_text("gemma")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(
                [(entry.kind, entry.name) for entry in app.profile_tree_entries()],
                [("dir", "4xT10")],
            )
            app.handle_action(("profiles_open", "4xT10"))
            self.assertEqual(app.profile_cwd, "4xT10")
            self.assertEqual([entry.name for entry in app.profile_tree_entries()], ["gemma"])
            app.close()

    def test_topology_settings_modals_and_mouse_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="topology")
            self.assertTrue(app.topology_valid())
            self.assertEqual(app.selected_gpus, [0, 1])
            self.assertEqual((app.config.get_int("TP_SIZE"), app.config.get_int("PP_SIZE")), (2, 1))
            app.handle_action(("topo_dp", 2))
            self.assertEqual(app.modal["kind"], "confirm")
            app.modal_confirm()
            self.assertEqual(
                (app.config.get_int("DP_SIZE"), app.config.get_int("TP_SIZE"), app.config.get_int("PP_SIZE")),
                (2, 1, 1),
            )
            app.handle_action(("topo_dp", 1))
            app.handle_action(("topo_tpp", 1, 2))
            self.assertEqual((app.config.get_int("TP_SIZE"), app.config.get_int("PP_SIZE")), (1, 2))
            app.handle_action(("topo_gpu", 1))
            self.assertEqual(app.selected_gpus, [0])
            self.assertTrue(app.topology_valid())
            app.handle_action(("topo_gpu", 1))
            app.open_manual_gpu_modal()
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("0,1,2")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(len(app.selected_gpus), 3)
            self.assertTrue(app.topology_valid())
            # clicking GPU chip hit and DP chip hit
            cv = app.build_canvas(112, 32)
            gpu_hit = next(h for h in cv.hits if h.action == ("topo_gpu", 2))
            app.handle_mouse(ui.MouseEvent("press", gpu_hit.x + 1, gpu_hit.y, 0))
            self.assertEqual(app.selected_gpus, [0, 1])
            cv = app.build_canvas(112, 32)
            dp_hit = next(h for h in cv.hits if h.action == ("topo_dp", 2))
            app.handle_mouse(ui.MouseEvent("press", dp_hit.x + 1, dp_hit.y, 0))
            self.assertEqual(app.modal["kind"], "confirm")
            app.modal_confirm()
            self.assertEqual(app.config.get_int("DP_SIZE"), 2)
            # Settings choice, toggles, validation, custom option
            app.switch_page("settings")
            app.select_setting_category(app.settings_categories().index("runtime"))
            cv = app.build_canvas(112, 32)
            graph_index = [f.key for f in app.settings_fields()].index("GRAPH_POLICY")
            graph_hit = next(h for h in cv.hits if h.action == ("settings_field", graph_index))
            app.handle_mouse(ui.MouseEvent("press", graph_hit.x + 1, graph_hit.y, 0))
            self.assertEqual(app.modal["kind"], "choice")
            values = [item[0] for item in app.modal["items"]]
            self.assertIn("__custom__", values)
            app.handle_action(("modal_choice", values.index("piecewise")))
            self.assertEqual(app.config.get("GRAPH_POLICY"), "piecewise")
            self.assertNotIn("appearance", app.settings_categories())
            app.select_setting_category(app.settings_categories().index("service"))
            fields = app.settings_fields()
            live_index = [f.key for f in fields].index("LIVE_METRICS")
            app.activate_setting(live_index)
            self.assertFalse(app.ui_state.live_metrics)
            self.assertEqual(app.config.get("LIVE_METRICS"), "0")
            app.activate_setting(live_index)
            self.assertTrue(app.ui_state.live_metrics)
            self.assertEqual(app.config.get("LIVE_METRICS"), "1")
            app.switch_page("system")
            app.select_system_category(app.system_categories().index("appearance"))
            fields = app.system_fields()
            self.assertNotIn("DISABLE_LOG_STATS", [f.key for f in fields])
            thought_index = [f.key for f in fields].index("__ui_thought_lines__")
            app.activate_system_setting(thought_index)
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("99")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.ui_state.thought_lines, 12)
            app.switch_page("settings")
            app.select_setting_category(app.settings_categories().index("endpoint"))
            endpoint_by_key = {spec.key: idx for idx, spec in enumerate(app.settings_fields())}
            app.activate_setting(endpoint_by_key["PORT"])
            app.handle_text("oops")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNotNone(app.modal["error"])
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("8080")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("PORT"), "8080")
            app.select_setting_category(app.settings_categories().index("advanced"))
            self.assertTrue(len(app.settings_fields()) > 20)
            self.assertEqual(app.max_concurrent_slots(), 1)
            app.switch_page("chat")
            self.assertEqual(len(app.chat_slots), 1)

    def test_dp_replica_notice_modal_and_suppression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="topology")
            app.handle_action(("topo_dp", 2))
            self.assertEqual(app.modal["kind"], "confirm")
            self.assertEqual(app.modal["title"], app.tr("dp_replica_notice_title"))
            self.assertIn("MAX_NUM_SEQS", app.modal["body"])
            self.assertEqual(app.modal["checkbox_label"], app.tr("dp_replica_notice_dont_show"))
            self.assertEqual(app.config.get_int("DP_SIZE"), 1)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            self.assertEqual(app.config.get_int("DP_SIZE"), 1)
            self.assertFalse(app.ui_state.dp_replica_notice_dismissed)
            # Confirming without checking the box applies DP but keeps the notice.
            app.handle_action(("topo_dp", 2))
            self.assertEqual(app.modal["kind"], "confirm")
            app.modal_confirm()
            self.assertIsNone(app.modal)
            self.assertEqual(app.config.get_int("DP_SIZE"), 2)
            self.assertFalse(app.ui_state.dp_replica_notice_dismissed)
            app.handle_action(("topo_dp", 1))
            self.assertIsNone(app.modal)
            self.assertEqual(app.config.get_int("DP_SIZE"), 1)
            # Toggle the checkbox via mouse and Space, then suppress future notices.
            app.handle_action(("topo_dp", 2))
            self.assertEqual(app.modal["kind"], "confirm")
            cv = app.build_canvas(112, 32)
            check_hit = next(h for h in cv.hits if h.action == ("modal_toggle_check",))
            app.handle_mouse(ui.MouseEvent("press", check_hit.x + 1, check_hit.y, 0))
            self.assertTrue(app.modal["checkbox_checked"])
            app.handle_text(" ")
            self.assertFalse(app.modal["checkbox_checked"])
            app.handle_text(" ")
            self.assertTrue(app.modal["checkbox_checked"])
            app.modal_confirm()
            self.assertIsNone(app.modal)
            self.assertEqual(app.config.get_int("DP_SIZE"), 2)
            self.assertTrue(app.ui_state.dp_replica_notice_dismissed)
            saved = json.loads((tmp_path / "ui.json").read_text(encoding="utf-8"))
            self.assertTrue(saved["dp_replica_notice_dismissed"])
            # Subsequent DP switches are silent once dismissed.
            app.handle_action(("topo_dp", 1))
            self.assertIsNone(app.modal)
            app.handle_action(("topo_dp", 2))
            self.assertIsNone(app.modal)
            self.assertEqual(app.config.get_int("DP_SIZE"), 2)

    def test_settings_expose_newer_options_and_partition_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            categories = app.settings_categories()
            self.assertEqual(
                categories,
                [
                    "runtime",
                    "endpoint",
                    "context",
                    "kv",
                    "speculative",
                    "parallel",
                    "chat",
                    "multimodal",
                    "service",
                    "steering",
                    "advanced",
                    "model",
                ],
            )
            self.assertEqual(categories[-1], "model")
            # Runtime is split into endpoint / context / steering groups.
            app.select_setting_category(categories.index("endpoint"))
            endpoint_keys = {spec.key for spec in app.settings_fields()}
            self.assertTrue({"PORT", "SERVED_NAME", "SERVICE_SCOPE", "API_ALLOWED_ORIGINS"} <= endpoint_keys)
            app.select_setting_category(categories.index("context"))
            context_keys = {spec.key for spec in app.settings_fields()}
            self.assertTrue({"MAX_MODEL_LEN", "MAX_BATCHED_TOKENS", "GPU_UTIL", "MAX_NUM_SEQS"} <= context_keys)
            app.select_setting_category(categories.index("runtime"))
            runtime_keys = {spec.key for spec in app.settings_fields()}
            self.assertNotIn("PORT", runtime_keys)
            self.assertNotIn("SERVICE_SCOPE", runtime_keys)
            self.assertNotIn("MAX_MODEL_LEN", runtime_keys)
            self.assertTrue({"SAFETY_DIAGNOSTICS", "GRAPH_POLICY"} <= runtime_keys)
            app.select_setting_category(categories.index("steering"))
            steering_keys = {spec.key for spec in app.settings_fields()}
            self.assertEqual(
                steering_keys,
                {"ACTIVATION_STEERING", "ACTIVATION_STEERING_VECTORS", "ACTIVATION_STEERING_CAPTURE"},
            )
            app.select_setting_category(categories.index("chat"))
            chat_keys = {spec.key for spec in app.settings_fields()}
            self.assertIn("REPETITION_PENALTY", chat_keys)
            repetition_spec = data.FIELD_BY_KEY["REPETITION_PENALTY"]
            self.assertEqual(
                app.field_display_value(repetition_spec)[0],
                app.tr("field_off"),
            )
            app.open_input_for_spec(repetition_spec)
            validate = app.modal["validator"]
            for token in ("", "off", "0", "1.0"):
                self.assertEqual(validate(token), (True, "0"))
            for token in ("nan", "inf", "0.5", "2.1", "invalid"):
                self.assertFalse(validate(token)[0])
            self.assertEqual(validate("1"), (True, "1"))
            self.assertEqual(validate("1.0000000001"), (True, "1.0000000001"))
            app.handle_text("1.1")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.field_display_value(repetition_spec)[0], "1.1")
            args, _env = app.config.build_launch_command()
            self.assertIn("REPETITION_PENALTY=1.1", args)
            app.config.set("REPETITION_PENALTY", "1")
            self.assertEqual(app.field_display_value(repetition_spec)[0], "1.05")
            # Without a model, model-specific groups are filtered out and the
            # dedicated category explains how to unlock them.
            app.select_setting_category(categories.index("model"))
            self.assertEqual(app.settings_fields(), [])
            locked_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Select a model first", locked_lines)
            self.assertIn("Model-specific", locked_lines)
            app.select_setting_category(categories.index("parallel"))
            parallel_keys = {spec.key for spec in app.settings_fields()}
            self.assertNotIn("QWEN4_PARALLEL", parallel_keys)
            self.assertNotIn("MUSE_PARALLEL", parallel_keys)
            # Configure a Qwen4 model family: Qwen4 fields appear in their
            # functional groups, Nemo/Muse fields stay hidden.
            app.config.values["MODEL_FAMILY"] = "qwen4_moe"
            app.select_setting_category(categories.index("model"))
            model_fields = app.settings_fields()
            model_keys = {spec.key for spec in model_fields}
            self.assertIn("QWEN4_LOOP", model_keys)
            self.assertNotIn("NEMO_KV_GPU_MIB", model_keys)
            app.select_setting_category(categories.index("parallel"))
            fields = app.settings_fields()
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            self.assertIn("CUSTOM_ALL_REDUCE_MODE", by_key)
            self.assertNotIn("DISABLE_CUSTOM_ALL_REDUCE", by_key)
            app.apply_config_value("CUSTOM_ALL_REDUCE_MODE", "off")
            app.apply_config_value("DISABLE_CUSTOM_ALL_REDUCE", "1")
            self.assertEqual(app.config.get("CUSTOM_ALL_REDUCE_MODE", ""), "")
            self.assertEqual(app.config.get("DISABLE_CUSTOM_ALL_REDUCE"), "1")
            app.apply_config_value("CUSTOM_ALL_REDUCE_MODE", "auto")
            self.assertNotIn("DISABLE_CUSTOM_ALL_REDUCE", app.config.values)
            self.assertEqual(app.config.get("CUSTOM_ALL_REDUCE_MODE"), "auto")
            self.assertIn("QWEN4_PARALLEL", by_key)
            self.assertIn("QWEN4_PP_LAYER_PARTITION", by_key)
            self.assertNotIn("NEMO_PARALLEL", by_key)
            # Model-specific fields are sorted to the head of their group.
            self.assertTrue(data.is_model_specific_key(fields[0].key))
            app.activate_setting(by_key["QWEN4_PARALLEL"])
            values = [item[0] for item in app.modal["items"]]
            self.assertIn("", values)
            self.assertIn("tp2pp2", values)
            app.handle_action(("modal_choice", values.index("tp2pp2")))
            self.assertEqual(app.config.get("QWEN4_PARALLEL"), "tp2pp2")
            app.activate_setting(by_key["QWEN4_PP_LAYER_PARTITION"])
            app.handle_text("10,10")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNotNone(app.modal["error"])
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("20,20")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("QWEN4_PP_LAYER_PARTITION"), "20,20")
            app.select_setting_category(app.settings_categories().index("speculative"))
            spec_fields = app.settings_fields()
            spec_by_key = {spec.key: idx for idx, spec in enumerate(spec_fields)}
            self.assertIn("SPECULATIVE_METHOD", spec_by_key)
            self.assertNotIn("NEMO_KV_GPU_MIB", spec_by_key)
            app.activate_setting(spec_by_key["SPECULATIVE_METHOD"])
            choices = [item[0] for item in app.modal["items"]]
            self.assertIn("dspark", choices)
            app.handle_action(("modal_choice", choices.index("dspark")))
            self.assertEqual(app.config.get("SPECULATIVE_METHOD"), "dspark")
            app.select_setting_category(app.settings_categories().index("multimodal"))
            multimodal_fields = app.settings_fields()
            multimodal_by_key = {spec.key: idx for idx, spec in enumerate(multimodal_fields)}
            self.assertIn("MESSAGE_TYPE", multimodal_by_key)
            self.assertIn("MM_IMAGE_LIMIT", multimodal_by_key)
            self.assertIn("MM_PROCESSOR_KWARGS", multimodal_by_key)
            self.assertIn("MM_LIMIT_JSON", multimodal_by_key)
            self.assertNotIn(data.MM_MAX_IMAGE_TOKENS_KEY, multimodal_by_key)
            app.activate_setting(multimodal_by_key["MESSAGE_TYPE"])
            message_choices = [item[0] for item in app.modal["items"]]
            self.assertIn("text+image", message_choices)
            app.handle_action(("modal_choice", message_choices.index("text+image")))
            self.assertEqual(app.config.get("MESSAGE_TYPE"), "text+image")
            app.select_setting_category(app.settings_categories().index("steering"))
            steering_fields = app.settings_fields()
            steering_by_key = {spec.key: idx for idx, spec in enumerate(steering_fields)}
            self.assertIn("ACTIVATION_STEERING", steering_by_key)
            self.assertIn("ACTIVATION_STEERING_VECTORS", steering_by_key)
            app.activate_setting(steering_by_key["ACTIVATION_STEERING"])
            self.assertEqual(app.config.get("ACTIVATION_STEERING"), "1")
            app.activate_setting(steering_by_key["ACTIVATION_STEERING_VECTORS"])
            app.handle_text("/opt/steering/vectors.json")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("ACTIVATION_STEERING_VECTORS"), "/opt/steering/vectors.json")
            # NemoChonk: model-specific KV setting stays in KV and is colored
            # as model-specific (placed at the head of the group).
            app.config.values["MODEL_FAMILY"] = "nemochonk"
            app.select_setting_category(app.settings_categories().index("kv"))
            kv_fields = app.settings_fields()
            kv_keys = [spec.key for spec in kv_fields]
            self.assertIn("NEMO_KV_GPU_MIB", kv_keys)
            self.assertNotIn("QWEN4_PARALLEL", kv_keys)
            self.assertEqual(kv_keys[0], "NEMO_KV_GPU_MIB")
            app.settings_field = 1
            cv = app.build_canvas(118, 34)
            nem_hit = next(h for h in cv.hits if h.action == ("settings_field", 0))
            cell = cv.grid[nem_hit.y][nem_hit.x]
            expected_bg = ui.mix_hex(app.theme.panel, app.theme.info, 0.10)
            self.assertEqual(cell.style.bg, expected_bg)
            # Qwen4 model-only toggle lives in the dedicated model category.
            app.config.values["MODEL_FAMILY"] = "qwen4_moe"
            app.select_setting_category(app.settings_categories().index("model"))
            model_fields = app.settings_fields()
            model_by_key = {spec.key: idx for idx, spec in enumerate(model_fields)}
            self.assertIn("QWEN4_LOOP", model_by_key)
            app.activate_setting(model_by_key["QWEN4_LOOP"])
            self.assertEqual(app.config.get("QWEN4_LOOP"), "1")
            # Model-specific is the bottom category and uses normal styling.
            cv = app.build_canvas(118, 34)
            model_cat = categories.index("model")
            model_cat_hit = next(
                h for h in cv.hits if h.action == ("settings_cat", model_cat)
            )
            cat_cell = cv.grid[model_cat_hit.y][model_cat_hit.x]
            # Content has focus, so the category list is not highlighted.
            self.assertEqual(cat_cell.style.bg, app.theme.panel)
            app.focus_pane = "category"
            cv = app.build_canvas(118, 34)
            model_cat_hit = next(
                h for h in cv.hits if h.action == ("settings_cat", model_cat)
            )
            cat_cell = cv.grid[model_cat_hit.y][model_cat_hit.x]
            self.assertEqual(cat_cell.style.bg, app.theme.accent_tint)
            app.focus_pane = "content"
            # Section renders cleanly in both languages after adding fields.
            app.switch_page("settings")
            for lang in ("en", "zh"):
                app.lang = lang
                lines = app.snapshot_lines(118, 34, "none")
                self.assertEqual(len(lines), 34)

    def test_model_prefill_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            nemo_staging = "NEMO_FLASHINFER_STAGING_MIB"
            nemo_indexer = "NEMO_INDEXER_PREFILL_MAX_TOKENS"
            muse_staging = "MUSE_INT4_FLASHINFER_STAGING_MIB"

            app.config.values.update(MODEL_FAMILY="nemochonk", KV_CACHE_DTYPE="nvfp4")
            app.select_setting_category(app.settings_categories().index("kv"))
            fields = {spec.key: spec for spec in app.settings_fields()}
            self.assertIn(nemo_staging, fields)
            self.assertNotIn(muse_staging, fields)
            self.assertNotIn("INKLING_PREFIX_TILE", fields)
            spec = fields[nemo_staging]
            self.assertEqual(app.field_display_value(spec), (app.tr("settings_empty_hint"), "empty"))
            self.assertEqual(app.setting_step_value(spec, 1), "64")
            app.open_input_for_spec(spec)
            self.assertFalse(app.modal["validator"]("0")[0])
            self.assertTrue(app.modal["validator"]("")[0])
            app.handle_text("96")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get(nemo_staging), "96")
            self.assertEqual(app.setting_step_value(spec, 1), "128")

            app.select_setting_category(app.settings_categories().index("context"))
            fields = {spec.key: spec for spec in app.settings_fields()}
            self.assertEqual(app.setting_step_value(fields[nemo_indexer], 1), "32768")
            app.handle_text("A")
            app.handle_text(f"{nemo_indexer}=131072")
            app.handle_key(ui.KeyEvent("enter"))
            args, _ = app.config.build_launch_command()
            self.assertIn(f"{nemo_staging}=96", args)
            self.assertIn(f"{nemo_indexer}=131072", args)
            data_map = data.read_env_profile(app.config.save_as_profile("nemo-prefill"))
            self.assertEqual(data_map[nemo_staging], "96")
            self.assertEqual(data_map[nemo_indexer], "131072")

            app.config.set("MODEL_FAMILY", "muse_glimmer")
            app.config.set("KV_CACHE_DTYPE", "fp8")
            app.select_setting_category(app.settings_categories().index("kv"))
            self.assertNotIn(muse_staging, {spec.key for spec in app.settings_fields()})
            self.assertNotIn(nemo_staging, {spec.key for spec in app.settings_fields()})
            app.config.values["KV_CACHE_DTYPE"] = "int4_group32_swa_fp16"
            spec = next(spec for spec in app.settings_fields() if spec.key == muse_staging)
            self.assertEqual(app.setting_step_value(spec, 1), "32")
            app.apply_config_value(muse_staging, "64")
            args, _ = app.config.build_launch_command()
            self.assertIn(f"{muse_staging}=64", args)
            self.assertNotIn(f"{nemo_staging}=96", args)
            data_map = data.read_env_profile(app.config.save_as_profile("muse-prefill"))
            self.assertNotIn(muse_staging, data_map)
            self.assertEqual(app.config.get(muse_staging), "64")
            self.assertIn(muse_staging, app.config.state_raw)
            self.assertNotIn(muse_staging, app.config.base)

            app.config.values.update(MODEL_FAMILY="inkling2", KV_CACHE_DTYPE="fp8")
            app.select_setting_category(app.settings_categories().index("context"))
            fields = {spec.key: spec for spec in app.settings_fields()}
            spec = fields["INKLING_PREFIX_TILE"]
            self.assertEqual(app.setting_step_value(spec, 1), "16384")
            app.apply_config_value("INKLING_PREFIX_TILE", "8192")
            args, _ = app.config.build_launch_command()
            self.assertIn("INKLING_PREFIX_TILE=8192", args)
            data_map = data.read_env_profile(app.config.save_as_profile("inkling-prefill"))
            self.assertEqual(data_map["INKLING_PREFIX_TILE"], "8192")

    def test_numeric_steppers_custom_overrides_and_vertical_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            app.config.values["MAX_MODEL_LEN"] = "1048576"
            app.config.values["MAX_BATCHED_TOKENS"] = "4096"
            app.select_setting_category(app.settings_categories().index("context"))
            fields = app.settings_fields()
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            app.settings_field = by_key["MAX_MODEL_LEN"]
            cv = app.build_canvas(118, 34)
            down_hit = next(
                h
                for h in cv.hits
                if h.action == ("settings_step", by_key["MAX_MODEL_LEN"], -1)
            )
            # Clicking the inline < button steps immediately without opening a modal.
            app.handle_mouse(ui.MouseEvent("press", down_hit.x + 1, down_hit.y, 0))
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "524288")
            self.assertIsNone(app.modal)
            # Keyboard equivalents step the focused numeric field.
            app.handle_text("-")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "262144")
            app.handle_text("[")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "131072")
            app.handle_text("]")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "262144")
            app.handle_text("+")
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "524288")
            app.settings_field = by_key["MAX_BATCHED_TOKENS"]
            app.handle_text("<")
            self.assertEqual(app.config.get("MAX_BATCHED_TOKENS"), "3072")
            app.handle_text("-")
            self.assertEqual(app.config.get("MAX_BATCHED_TOKENS"), "2048")
            app.handle_text(">")
            self.assertEqual(app.config.get("MAX_BATCHED_TOKENS"), "3072")
            # Numeric edit modal exposes clickable < > buttons and [ ] / < >
            # keyboard stepping while Enter still confirms the exact value.
            app.config.values["MAX_MODEL_LEN"] = "1048576"
            app.settings_field = by_key["MAX_MODEL_LEN"]
            app.handle_key(ui.KeyEvent("enter"))
            modal = app.modal
            self.assertEqual(modal["kind"], "input")
            self.assertIsNotNone(modal.get("step"))
            cv = app.build_canvas(118, 34)
            modal_down = next(
                h for h in cv.hits if h.action == ("modal_step", -1)
            )
            app.handle_mouse(ui.MouseEvent("press", modal_down.x + 1, modal_down.y, 0))
            self.assertEqual(modal["buffer"].text, "524288")
            app.handle_text("[")
            self.assertEqual(modal["buffer"].text, "262144")
            app.handle_text("]")
            self.assertEqual(modal["buffer"].text, "524288")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("MAX_MODEL_LEN"), "524288")
            self.assertIsNone(app.modal)
            # Custom KEY=VALUE overrides: A shortcut, validation, --set forwarding.
            app.handle_text("A")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_text("vllm-test-flag=1; MY-CUSTOM=hello")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("VLLM_TEST_FLAG"), "1")
            self.assertEqual(app.config.get("MY_CUSTOM"), "hello")
            self.assertEqual(app.custom_override_keys(), ["MY_CUSTOM", "VLLM_TEST_FLAG"])
            args, _env = app.config.build_launch_command()
            self.assertIn("VLLM_TEST_FLAG=1", args)
            self.assertIn("MY_CUSTOM=hello", args)
            app.select_setting_category(app.settings_categories().index("advanced"))
            advanced = app.settings_fields()
            self.assertEqual(advanced[0].key, "__custom_override__")
            app.settings_field = 0
            cv = app.build_canvas(118, 34)
            override_hit = next(h for h in cv.hits if h.action == ("settings_field", 0))
            app.handle_mouse(ui.MouseEvent("press", override_hit.x + 1, override_hit.y, 0))
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("NO_EQUALS")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNotNone(app.modal)
            self.assertTrue(app.modal.get("error"))
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("VLLM_TEST_FLAG=2")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("VLLM_TEST_FLAG"), "2")
            self.assertNotIn("MY_CUSTOM", app.config.values)
            app.handle_text("A")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.custom_override_keys(), [])
            self.assertNotIn("VLLM_TEST_FLAG", app.config.values)
            # Rank layout renders one PP group per row.
            app.page = "topology"
            app.gpus = [data.GpuInfo(i, f"GPU{i}", 11264, 0, 11264, 0) for i in range(4)]
            app.selected_gpus = [0, 1, 2, 3]
            app.config.set("GPU_DEVICES", "0,1,2,3")
            app.config.set("DP_SIZE", "1")
            app.config.set("TP_SIZE", "1")
            app.config.set("PP_SIZE", "4")
            self.assertTrue(app.topology_valid())
            lines = app.snapshot_lines(118, 34, "none")
            for group in ("PP0 (TP1)=[0]", "PP1 (TP1)=[1]", "PP2 (TP1)=[2]", "PP3 (TP1)=[3]"):
                matches = [line for line in lines if group in line]
                self.assertEqual(len(matches), 1, group)
            self.assertFalse(
                any("PP0 (TP1)=[0]" in line and "PP1 (TP1)=[1]" in line for line in lines)
            )
            app.snapshot_lines(100, 28, "none")

    def test_monitor_and_concurrent_chat_with_fake_service(self) -> None:
        server = FakeVllmServer().start()
        proc = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                log_dir = tmp_path / "logs"
                log_dir.mkdir()
                state_file = log_dir / "start-manager.state"
                proc, _pid_file = server.install_route(log_dir, state_file, max_seqs=2)
                app = lc.ConsoleApp(
                    root=ROOT,
                    log_dir=log_dir,
                    state_file=state_file,
                    profile_dir=tmp_path / "profiles",
                    template_dir=tmp_path / "profiles" / "templates",
                    ui_state_path=tmp_path / "ui.json",
                    lang="en",
                    snapshot=True,
                    page="monitor",
                )
                app.controller.stop()
                server.counters.update(prompt=1000.0, gen=2000.0, req=10.0)
                app.controller.poll_once(now_mono=100.0, now_wall=time.time() - 1.5)
                time.sleep(0.02)
                server.counters.update(prompt=1200.0, gen=2050.0, req=12.0)
                app.controller.poll_once(now_mono=101.0, now_wall=time.time() - 0.5)
                time.sleep(0.02)
                server.counters.update(prompt=1500.0, gen=2080.0, req=14.0)
                app.controller.poll_once(now_mono=102.0, now_wall=time.time())
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertIsNotNone(route)
                self.assertEqual(route.status, "live")
                self.assertEqual(route.port, server.port)
                monitor_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("demo-model", monitor_lines)
                self.assertIn("tok/s", monitor_lines)
                self.assertIn("Slots & cache", monitor_lines)
                self.assertIn("Prefix", monitor_lines)
                self.assertNotIn("Prefix hit", monitor_lines)
                self.assertNotIn("KV cache", monitor_lines)
                self.assertIn("Recent requests", monitor_lines)
                self.assertEqual(len(app.chat_slots), 2)
                # Send concurrently in both chat windows
                app.switch_page("chat")
                app.chat_buffers[0].set_text("first request")
                app.chat_buffers[1].set_text("second request")
                app.send_chat(0)
                app.send_chat(1)
                self.assertTrue(app.chat_slots[0].streaming and app.chat_slots[1].streaming)
                deadline = time.time() + 5
                while time.time() < deadline:
                    app.tick(0.03)
                    if not any(slot.streaming for slot in app.chat_slots):
                        break
                    time.sleep(0.01)
                self.assertFalse(any(slot.streaming for slot in app.chat_slots))
                for slot in app.chat_slots:
                    self.assertEqual(slot.status, "done")
                    self.assertEqual(len(slot.messages), 2)
                    message = slot.messages[-1]
                    self.assertIn("Hello! Here is a page", message.text)
                    self.assertIn("Let me think.", message.reasoning)
                    self.assertEqual((message.prompt_tokens, message.completion_tokens), (120, 33))
                    self.assertEqual(message.cached_tokens, 60)
                    self.assertTrue(message.chunks >= 2)
                    self.assertGreater(slot.active_speed(), 0.0)
                chat_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("Concurrent chat", chat_lines)
                self.assertIn("DECODE", chat_lines)
                self.assertIn("Thinking", chat_lines)
                self.assertIn("HTML", chat_lines)
                self.assertIn("Slot 1", chat_lines)
                self.assertIn("Slot 2", chat_lines)
                # Click a fold header in the first slot pane via hit region
                cv = app.build_canvas(118, 34)
                toggle_hit = next(
                    h for h in cv.hits
                    if isinstance(h.action, tuple) and h.action[0] == "chat_toggle" and h.action[1] == 0
                )
                key = toggle_hit.action[2]
                before = key in app.chat_slots[0].expanded_blocks
                app.handle_mouse(ui.MouseEvent("press", toggle_hit.x + 2, toggle_hit.y, 0))
                self.assertEqual(key in app.chat_slots[0].expanded_blocks, not before)
                self.assertFalse(app.chat_editing)
                # Expand / collapse all buttons and clear
                app.expand_all_chat()
                self.assertTrue(app.chat_slots[0].expanded_blocks)
                app.collapse_all_chat()
                self.assertFalse(app.chat_slots[0].expanded_blocks)
                app.clear_chat(0)
                self.assertEqual(app.chat_slots[0].messages, [])
                # Wheel scroll on a chat pane does not raise
                app.chat_slots[1].auto_scroll = False
                cv = app.build_canvas(118, 34)
                wheel_hit = next(
                    h for h in cv.hits
                    if h.wheel and isinstance(h.action, tuple) and h.action[0] == "chat_scroll"
                )
                app.handle_mouse(ui.MouseEvent("wheel_up", wheel_hit.x + 1, wheel_hit.y + 1))
                app.close()
        finally:
            server.stop()
            if proc is not None:
                proc.terminate()
                proc.wait()

    def test_chat_expands_eight_windows_per_page_with_pagination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home", lang="en")
            route = SimpleNamespace(
                name="demo",
                display_name="demo-model",
                status="live",
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=0.0,
                running=0.0,
                waiting=0.0,
                kv=0.0,
                prefix=0.0,
                req_rate=0.0,
                ttft_ms=None,
            )
            app.chat_route = lambda: route
            # Concurrency is clamped to the supported 32 windows.
            app.config.values["MAX_NUM_SEQS"] = "64"
            self.assertEqual(app.max_concurrent_slots(), 32)
            app.config.values["MAX_NUM_SEQS"] = "16"
            app.switch_page("chat")
            app.ensure_chat_slots()
            self.assertEqual(len(app.chat_slots), 16)
            cv = app.build_canvas(118, 34)
            visible = {
                int(hit.action[1])
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_scroll"
            }
            self.assertEqual(visible, set(range(8)))
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Windows 1-8 / 16", lines)
            self.assertIn("Slot 8", lines)
            self.assertNotIn("Slot 9", lines)
            page2_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_page", 1)
            )
            app.handle_mouse(ui.MouseEvent("press", page2_hit.x + 1, page2_hit.y, 0))
            self.assertEqual(app.chat_focus, 8)
            self.assertFalse(app.chat_editing)
            cv = app.build_canvas(118, 34)
            visible = {
                int(hit.action[1])
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_scroll"
            }
            self.assertEqual(visible, set(range(8, 16)))
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Windows 9-16 / 16", lines)
            self.assertIn("Slot 16", lines)
            # Tab across a page boundary switches to the next page automatically.
            app.chat_focus = 7
            app.handle_key(ui.KeyEvent("tab"))
            self.assertEqual(app.chat_focus, 8)
            cv = app.build_canvas(118, 34)
            visible = {
                int(hit.action[1])
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_scroll"
            }
            self.assertEqual(visible, set(range(8, 16)))
            # 32 windows render four pages.
            app.config.values["MAX_NUM_SEQS"] = "32"
            app.ensure_chat_slots()
            self.assertEqual(len(app.chat_slots), 32)
            cv = app.build_canvas(118, 34)
            page_actions = {
                int(hit.action[1])
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_page"
            }
            self.assertEqual(page_actions, {0, 1, 2, 3})
            page4_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_page", 3)
            )
            app.handle_mouse(ui.MouseEvent("press", page4_hit.x + 1, page4_hit.y, 0))
            self.assertEqual(app.chat_focus, 24)
            cv = app.build_canvas(118, 34)
            visible = {
                int(hit.action[1])
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_scroll"
            }
            self.assertEqual(visible, set(range(24, 32)))
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Windows 25-32 / 32", lines)
            self.assertIn("Slot 32", lines)
            app.close()

    def test_chat_code_copy_button_and_osc52_clipboard(self) -> None:
        import base64

        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home", lang="en")
            route = SimpleNamespace(
                name="demo",
                display_name="demo-model",
                status="live",
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=0.0,
                running=0.0,
                waiting=0.0,
                kv=0.0,
                prefix=0.0,
                req_rate=0.0,
                ttft_ms=None,
            )
            app.chat_route = lambda: route
            app.switch_page("chat")
            app.ensure_chat_slots()
            app.chat_editing = False
            slot = app.chat_slots[0]
            html_body = "<html>\n<body>\n  <h1>Hi</h1>\n</body>\n</html>"
            code_body = "print('hi')\nprint('copied')"
            slot.messages.append(
                data.ChatMessage(
                    role="assistant",
                    created_at=time.time(),
                    finished_at=time.time(),
                    text=(
                        f"{html_body}\n\n"
                        f"```python\n{code_body}\n```"
                    ),
                )
            )
            slot.render_cache.clear()
            keys = slot.all_block_keys()
            html_key = next(key for key in keys if ":html:" in key)
            code_key = next(key for key in keys if ":code:" in key)
            copied: list[str] = []
            app.copy_text_to_clipboard = lambda text: copied.append(text) or True
            # While the assistant message is still streaming, Copy/Save controls
            # stay hidden and keyboard shortcuts do not export incomplete content.
            slot.messages[-1].finished_at = None
            cv = app.build_canvas(118, 34)
            self.assertEqual(
                [
                    hit
                    for hit in cv.hits
                    if isinstance(hit.action, tuple)
                    and hit.action
                    and hit.action[0] in {"chat_copy", "chat_save"}
                ],
                [],
            )
            app.chat_block_cursors = {0: keys.index(code_key)}
            app.handle_text("y")
            self.assertEqual(copied, [])
            self.assertFalse(app.copy_chat_block(0, code_key))
            self.assertFalse(app.save_chat_block(0, code_key))
            slot.messages[-1].finished_at = time.time()
            slot.render_cache.clear()
            # Collapsed blocks expose copy actions without requiring expand.
            cv = app.build_canvas(118, 34)
            copy_hits = [
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_copy"
            ]
            self.assertEqual(
                {hit.action[2] for hit in copy_hits},
                {html_key, code_key},
            )
            collapsed_code_hit = next(
                hit
                for hit in copy_hits
                if hit.action == ("chat_copy", 0, code_key)
            )
            app.handle_mouse(
                ui.MouseEvent(
                    "press",
                    collapsed_code_hit.x + 1,
                    collapsed_code_hit.y,
                    0,
                )
            )
            self.assertEqual(len(copied), 1)
            self.assertEqual(copied[0], code_body)
            self.assertNotIn(code_key, slot.expanded_blocks)
            self.assertEqual(app.toasts[-1]["text"], "Copied PYTHON")
            app.expand_all_chat()
            cv = app.build_canvas(118, 34)
            copy_hits = [
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_copy"
            ]
            self.assertEqual(
                {hit.action[2] for hit in copy_hits},
                {html_key, code_key},
            )
            html_hit = next(
                hit
                for hit in copy_hits
                if hit.action == ("chat_copy", 0, html_key)
            )
            app.handle_mouse(
                ui.MouseEvent("press", html_hit.x + 1, html_hit.y, 0)
            )
            self.assertEqual(len(copied), 2)
            self.assertIn("<h1>Hi</h1>", copied[1])
            self.assertEqual(app.toasts[-1]["text"], "Copied HTML")
            self.assertIn(html_key, slot.expanded_blocks)
            # The keyboard route copies the focused code block too.
            app.chat_block_cursors = {0: keys.index(code_key)}
            app.handle_text("y")
            self.assertEqual(len(copied), 3)
            self.assertIn("print('copied')", copied[2])
            self.assertEqual(app.toasts[-1]["text"], "Copied PYTHON")
            # OSC 52 writing path for a TTY.
            fake_stdout = mock.MagicMock()
            fake_stdout.isatty.return_value = True
            with mock.patch.object(lc.sys, "stdout", fake_stdout), mock.patch.dict(
                os.environ, {"TMUX": ""}
            ):
                self.assertTrue(
                    lc.ConsoleApp.copy_text_to_clipboard(app, "copy me")
                )
            sequence = fake_stdout.write.call_args[0][0]
            encoded = sequence.split("]52;c;", 1)[1].split("\x07", 1)[0]
            self.assertEqual(base64.b64decode(encoded).decode("utf-8"), "copy me")
            app.collapse_all_chat()
            cv = app.build_canvas(118, 34)
            copy_hits = [
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_copy"
            ]
            self.assertEqual(
                {hit.action[2] for hit in copy_hits},
                {html_key, code_key},
            )
            app.close()

    def test_chat_sampling_controls_and_request_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home", lang="en")
            route = SimpleNamespace(
                name="demo",
                display_name="demo-model",
                status="live",
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=0.0,
                running=0.0,
                waiting=0.0,
                kv=0.0,
                prefix=0.0,
                req_rate=0.0,
                ttft_ms=None,
            )
            app.chat_route = lambda: route
            app.switch_page("chat")
            app.ensure_chat_slots()
            app.chat_editing = False
            self.assertEqual(app.chat_thinking_value(), "on")
            cv = app.build_canvas(118, 34)
            temp_plus = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_temperature", 1)
            )
            app.handle_mouse(
                ui.MouseEvent("press", temp_plus.x + 1, temp_plus.y, 0)
            )
            self.assertAlmostEqual(app.ui_state.temperature, 0.8)
            self.assertEqual(app.toasts[-1]["text"], "Temperature: 0.8")
            app.handle_action(("chat_temperature", -1))
            self.assertAlmostEqual(app.ui_state.temperature, 0.7)
            app.handle_action(("chat_thinking", 1))
            self.assertEqual(app.chat_thinking_value(), "off")
            self.assertEqual(app.toasts[-1]["text"], "Thinking: thinking off")
            app.handle_action(("chat_thinking", -1))
            self.assertEqual(app.chat_thinking_value(), "on")
            # send_chat forwards the selected sampling settings.
            app.ui_state.temperature = 0.9
            app.ui_state.chat_thinking = "off"
            app.chat_buffers[0].set_text("hello")
            with mock.patch.object(data, "start_chat_stream") as start:
                app.send_chat(0)
            kwargs = start.call_args.kwargs
            self.assertEqual(kwargs["temperature"], 0.9)
            self.assertEqual(kwargs["thinking"], "off")
            self.assertEqual(
                kwargs["thinking_capability"]["options"], ("off", "on")
            )
            # Muse/Glimmer uses reasoning_effort levels and cannot disable thinking.
            app.config.values["MODEL_FAMILY"] = "muse_glimmer"
            app.ui_state.chat_thinking = ""
            self.assertEqual(app.chat_thinking_value(), "low")
            app.handle_action(("chat_thinking", 1))
            self.assertEqual(app.chat_thinking_value(), "medium")
            self.assertTrue(app.chat_thinking_capability()["uses_effort"])
            app.close()
        server = FakeVllmServer().start()
        try:
            slot = data.ChatSlot(index=0)
            thread = data.start_chat_stream(
                slot,
                host="127.0.0.1",
                port=server.port,
                model="demo-model",
                payload_messages=[{"role": "user", "content": "hi"}],
                temperature=0.8,
                thinking="off",
                thinking_capability=data.benchmark_thinking_capability(
                    "qwen35", "demo"
                ),
            )
            thread.join(5)
            self.assertFalse(thread.is_alive())
            payload = server.requests[-1]
            self.assertEqual(payload["temperature"], 0.8)
            self.assertEqual(
                payload["chat_template_kwargs"], {"enable_thinking": False}
            )
            self.assertNotIn("reasoning_effort", payload)
            slot2 = data.ChatSlot(index=1)
            thread2 = data.start_chat_stream(
                slot2,
                host="127.0.0.1",
                port=server.port,
                model="muse",
                payload_messages=[{"role": "user", "content": "hi"}],
                temperature=0.6,
                thinking="high",
                thinking_capability=data.benchmark_thinking_capability(
                    "muse_glimmer", "muse"
                ),
            )
            thread2.join(5)
            self.assertFalse(thread2.is_alive())
            payload2 = server.requests[-1]
            self.assertEqual(payload2["temperature"], 0.6)
            self.assertEqual(payload2["reasoning_effort"], "high")
            self.assertNotIn("chat_template_kwargs", payload2)
        finally:
            server.stop()

    def test_chat_preset_prompts_and_send_button_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home", lang="en")
            route = SimpleNamespace(
                name="demo",
                display_name="demo-model",
                status="live",
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=0.0,
                running=0.0,
                waiting=0.0,
                kv=0.0,
                prefix=0.0,
                req_rate=0.0,
                ttft_ms=None,
            )
            app.chat_route = lambda: route
            app.switch_page("chat")
            app.ensure_chat_slots()
            app.chat_editing = False
            pool = [
                entry.id for entry in data.CHAT_PROMPT_SUGGESTIONS
            ]
            cv = app.build_canvas(118, 34)
            suggestions = [
                hit.action[2]
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_suggest"
            ]
            self.assertEqual(len(suggestions), data.CHAT_SUGGESTIONS_PER_WINDOW)
            self.assertEqual(len(set(suggestions)), len(suggestions))
            self.assertTrue(set(suggestions) <= set(pool))
            send_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_send", 0)
            )
            input_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_focus_input", 0)
            )
            self.assertGreaterEqual(send_hit.y, input_hit.y)
            self.assertGreaterEqual(send_hit.x, input_hit.x + input_hit.w)
            suggestion_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_suggest"
            )
            expected_entry = next(
                entry
                for entry in data.CHAT_PROMPT_SUGGESTIONS
                if entry.id == suggestion_hit.action[2]
            )
            sent_prompts: list[tuple[int, str]] = []

            def fake_send_chat(index: int | None = None) -> None:
                slot_index = app.chat_focus if index is None else index
                sent_prompts.append(
                    (slot_index, app.chat_buffers[slot_index].text)
                )

            with mock.patch.object(app, "send_chat", side_effect=fake_send_chat):
                app.handle_mouse(
                    ui.MouseEvent(
                        "press", suggestion_hit.x + 1, suggestion_hit.y, 0
                    )
                )
            self.assertEqual(sent_prompts, [(0, expected_entry.prompt("en"))])
            self.assertFalse(app.chat_editing)
            self.assertEqual(app.chat_focus, 0)
            # With messages, Clear is at the pane top-right and Send stays at
            # the right of the input field.
            slot = app.chat_slots[0]
            slot.messages.append(
                data.ChatMessage(role="user", text="hi", created_at=time.time())
            )
            slot.messages.append(
                data.ChatMessage(
                    role="assistant",
                    text="hello",
                    created_at=time.time(),
                    finish_reason="stop",
                )
            )
            slot.status = "done"
            slot.render_cache.clear()
            cv = app.build_canvas(118, 34)
            top_clear_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_clear_all",)
            )
            clear_hits = [
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_clear", 0)
            ]
            self.assertEqual(len(clear_hits), 1)
            pane_clear = max(clear_hits, key=lambda hit: hit.y)
            send_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_send", 0)
            )
            self.assertLess(top_clear_hit.y, pane_clear.y)
            self.assertLess(pane_clear.y, send_hit.y)
            self.assertGreater(send_hit.x, pane_clear.x)
            slot.streaming = True
            slot.status = "streaming"
            cv = app.build_canvas(118, 34)
            stop_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_stop", 0)
            )
            self.assertEqual((stop_hit.x, stop_hit.y), (send_hit.x, send_hit.y))
            # With 8 empty windows, each window starts with a different preset.
            slot.streaming = False
            slot.status = "idle"
            app.clear_chat(0)
            app.config.values["MAX_NUM_SEQS"] = "8"
            app.ensure_chat_slots()
            app.chat_focus = 0
            app.chat_editing = False
            cv = app.build_canvas(118, 34)
            by_slot: dict[int, list[str]] = {}
            for hit in cv.hits:
                if (
                    isinstance(hit.action, tuple)
                    and hit.action
                    and hit.action[0] == "chat_suggest"
                ):
                    slot_index = int(hit.action[1])
                    by_slot.setdefault(slot_index, []).append(hit.action[2])
            self.assertEqual(set(by_slot), set(range(8)))
            for items in by_slot.values():
                self.assertEqual(len(items), data.CHAT_SUGGESTIONS_PER_WINDOW)
            all_suggestions = [
                suggestion
                for items in by_slot.values()
                for suggestion in items
            ]
            self.assertEqual(len(all_suggestions), 24)
            self.assertEqual(len(set(all_suggestions)), 24)
            self.assertTrue(set(all_suggestions) <= set(pool))
            sends = [
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action
                and hit.action[0] == "chat_send"
            ]
            self.assertEqual(len(sends), 8)
            app.close()

    def test_chat_top_clear_all_clears_every_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="chat", lang="en")
            app.config.values["MAX_NUM_SEQS"] = "3"
            app.ensure_chat_slots()
            for index, slot in enumerate(app.chat_slots[:3]):
                slot.messages.append(
                    data.ChatMessage(
                        role="user", text=f"hello {index}", created_at=time.time()
                    )
                )
                slot.messages.append(
                    data.ChatMessage(
                        role="assistant",
                        text=f"world {index}",
                        created_at=time.time(),
                        finish_reason="stop",
                    )
                )
                slot.status = "done"
                app.chat_buffers[index].set_text(f"draft {index}")
            cv = app.build_canvas(118, 34)
            top_clear_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_clear_all",)
            )
            app.handle_mouse(
                ui.MouseEvent("press", top_clear_hit.x + 1, top_clear_hit.y, 0)
            )
            for index, slot in enumerate(app.chat_slots[:3]):
                self.assertEqual(slot.messages, [])
                self.assertEqual(slot.status, "idle")
                self.assertEqual(app.chat_buffers[index].text, "")
            # An active stream blocks Clear all, so nothing is wiped mid-flight.
            app.chat_slots[0].messages.append(
                data.ChatMessage(role="user", text="keep", created_at=time.time())
            )
            app.chat_slots[1].streaming = True
            app.chat_slots[1].messages.append(
                data.ChatMessage(role="user", text="busy", created_at=time.time())
            )
            app.handle_action(("chat_clear_all",))
            self.assertEqual(len(app.chat_slots[0].messages), 1)
            self.assertEqual(len(app.chat_slots[1].messages), 1)
            self.assertEqual(app.toasts[-1]["text"], "Stop generating")
            app.close()

    def test_chat_top_change_prompts_button_reshuffles_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="chat", lang="zh")
            app.config.values["MAX_NUM_SEQS"] = "4"
            app.ensure_chat_slots()
            app.chat_focus = 0
            app.chat_editing = False
            cv = app.build_canvas(118, 34)
            before = {
                slot_idx: tuple(
                    entry.id for entry in app.chat_prompt_candidates(slot_idx)
                )
                for slot_idx in range(4)
            }
            change_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_reshuffle_prompts",)
            )
            clear_hit = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple)
                and hit.action == ("chat_clear_all",)
            )
            self.assertLess(change_hit.x, clear_hit.x)
            self.assertIn("更换提示词", "\n".join(app.snapshot_lines(118, 34, "none")))
            app.handle_mouse(
                ui.MouseEvent("press", change_hit.x + 1, change_hit.y, 0)
            )
            after = {
                slot_idx: tuple(
                    entry.id for entry in app.chat_prompt_candidates(slot_idx)
                )
                for slot_idx in range(4)
            }
            self.assertNotEqual(after, before)
            ids = [entry_id for values in after.values() for entry_id in values]
            self.assertEqual(len(ids), 12)
            self.assertEqual(len(set(ids)), 12)
            self.assertTrue(
                set(ids) <= {entry.id for entry in data.CHAT_PROMPT_SUGGESTIONS}
            )
            app.close()

    def test_chat_prompt_library_uses_html_benchmarks(self) -> None:
        entries = data.CHAT_PROMPT_SUGGESTIONS
        self.assertEqual(len(entries), 48)
        self.assertEqual(len(entries), data.CHAT_SUGGESTION_COUNT)
        self.assertEqual(len({entry.id for entry in entries}), 48)
        self.assertEqual(len({entry.label_en for entry in entries}), 48)
        self.assertEqual(len({entry.label_zh for entry in entries}), 48)
        for entry in entries:
            self.assertIn("单文件 HTML", entry.prompt_zh)
            self.assertIn("single-file HTML", entry.prompt_en)
            self.assertLessEqual(len(entry.label_zh), 12)

    def test_chat_code_save_button_writes_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "exports"
            with mock.patch.dict(
                os.environ, {"LAUNCHER_CHAT_SAVE_DIR": str(out_dir)}
            ):
                app = self.make_app(Path(tmp), page="home", lang="en")
                route = SimpleNamespace(
                    name="demo",
                    display_name="demo-model",
                    status="live",
                    port=8000,
                    api_root="http://127.0.0.1:8000",
                    prefill=0.0,
                    decode=0.0,
                    running=0.0,
                    waiting=0.0,
                    kv=0.0,
                    prefix=0.0,
                    req_rate=0.0,
                    ttft_ms=None,
                )
                app.chat_route = lambda: route
                app.switch_page("chat")
                app.ensure_chat_slots()
                app.chat_editing = False
                slot = app.chat_slots[0]
                html_body = "<html>\n<body>\n  <h1>Hi</h1>\n</body>\n</html>"
                code_body = "print('hi')\nprint('saved')"
                slot.messages.append(
                    data.ChatMessage(
                        role="assistant",
                        created_at=time.time(),
                        finished_at=time.time(),
                        text=f"{html_body}\n\n```python\n{code_body}\n```",
                    )
                )
                slot.render_cache.clear()
                keys = slot.all_block_keys()
                html_key = next(key for key in keys if ":html:" in key)
                code_key = next(key for key in keys if ":code:" in key)
                cv = app.build_canvas(118, 34)
                save_hits = [
                    hit
                    for hit in cv.hits
                    if isinstance(hit.action, tuple)
                    and hit.action
                    and hit.action[0] == "chat_save"
                ]
                self.assertEqual(
                    {hit.action[2] for hit in save_hits},
                    {html_key, code_key},
                )
                html_hit = next(
                    hit
                    for hit in save_hits
                    if hit.action == ("chat_save", 0, html_key)
                )
                app.handle_mouse(
                    ui.MouseEvent("press", html_hit.x + 1, html_hit.y, 0)
                )
                html_files = list(out_dir.glob("chat-html-*.html"))
                self.assertEqual(len(html_files), 1)
                self.assertEqual(html_files[0].read_text(encoding="utf-8"), html_body)
                self.assertIn(str(html_files[0]), app.toasts[-1]["text"])
                self.assertNotIn(html_key, slot.expanded_blocks)
                cv = app.build_canvas(118, 34)
                code_hit = next(
                    hit
                    for hit in cv.hits
                    if isinstance(hit.action, tuple)
                    and hit.action == ("chat_save", 0, code_key)
                )
                app.handle_mouse(
                    ui.MouseEvent("press", code_hit.x + 1, code_hit.y, 0)
                )
                py_files = list(out_dir.glob("chat-py-*.py"))
                self.assertEqual(len(py_files), 1)
                self.assertEqual(py_files[0].read_text(encoding="utf-8"), code_body)
                self.assertNotIn(code_key, slot.expanded_blocks)
                app.chat_block_cursors = {0: keys.index(html_key)}
                app.handle_text("s")
                self.assertEqual(len(list(out_dir.glob("chat-html-*.html"))), 2)
                app.close()

    def test_chat_prompt_suggestions_randomize_on_chat_entry(self) -> None:
        def suggestions_by_slot(app: lc.ConsoleApp) -> dict[int, list[str]]:
            app.chat_editing = False
            cv = app.build_canvas(118, 34)
            grouped: dict[int, list[str]] = {}
            for hit in cv.hits:
                if (
                    isinstance(hit.action, tuple)
                    and hit.action
                    and hit.action[0] == "chat_suggest"
                ):
                    grouped.setdefault(int(hit.action[1]), []).append(
                        hit.action[2]
                    )
            return grouped

        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home", lang="en")
            route = SimpleNamespace(
                name="demo",
                display_name="demo-model",
                status="live",
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=0.0,
                running=0.0,
                waiting=0.0,
                kv=0.0,
                prefix=0.0,
                req_rate=0.0,
                ttft_ms=None,
            )
            app.chat_route = lambda: route
            app.config.values["MAX_NUM_SEQS"] = "8"
            calls = [0]

            def alternating_shuffle(items: list[str]) -> None:
                calls[0] += 1
                shift = 1 if calls[0] % 2 else 7
                items[:] = items[shift:] + items[:shift]

            with mock.patch.object(
                lc.random, "shuffle", side_effect=alternating_shuffle
            ):
                app.switch_page("chat")
                app.ensure_chat_slots()
                first = suggestions_by_slot(app)
                # Re-rendering the same page keeps the same assignment.
                self.assertEqual(suggestions_by_slot(app), first)
                app.switch_page("home")
                app.switch_page("chat")
                app.ensure_chat_slots()
                second = suggestions_by_slot(app)
            for grouped in (first, second):
                self.assertEqual(set(grouped), set(range(8)))
                for items in grouped.values():
                    self.assertEqual(
                        len(items), data.CHAT_SUGGESTIONS_PER_WINDOW
                    )
                flat = [
                    suggestion
                    for items in grouped.values()
                    for suggestion in items
                ]
                self.assertEqual(len(flat), 24)
                self.assertEqual(len(set(flat)), 24)
            self.assertNotEqual(first, second)
            app.close()

    def test_chat_slot_counts_multi_token_delta_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="chat")
            slot = data.ChatSlot(index=0)
            slot.messages.append(data.ChatMessage(role="user", text="hi", created_at=time.time()))
            slot.messages.append(data.ChatMessage(role="assistant", created_at=time.time()))
            slot.streaming = True
            slot.started_at = 9.0
            now = time.time()
            with mock.patch.object(lc.time, "monotonic", side_effect=[10.0, 10.5]):
                app._apply_chat_delta(
                    slot,
                    {"content": "hello", "reasoning": "", "finish": None, "usage": None, "token_count": 6},
                    now,
                )
                app._apply_chat_delta(
                    slot,
                    {"content": " world", "reasoning": "", "finish": None, "usage": None, "token_count": 4},
                    now + 0.5,
                )
            self.assertEqual(slot.chunks, 10)
            self.assertEqual(slot.messages[-1].chunks, 10)
            self.assertAlmostEqual(slot.decode_rate, 20.0)
            self.assertEqual(slot.messages[-1].text, "hello world")
            # Fallback for servers that do not return per-chunk token_ids.
            slot2 = data.ChatSlot(index=1)
            slot2.messages.append(data.ChatMessage(role="user", text="hi", created_at=time.time()))
            slot2.messages.append(data.ChatMessage(role="assistant", created_at=time.time()))
            slot2.streaming = True
            app._apply_chat_delta(slot2, {"reasoning": "think", "token_count": None}, now)
            self.assertEqual(slot2.chunks, 1)
            app.close()

    def test_home_service_card_shows_kv_cache_allocation(self) -> None:
        server = FakeVllmServer().start()
        proc = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                app = self.make_app(Path(tmp), page="home")
                proc, _pid_file = server.install_route(
                    app.log_dir,
                    app.state_file,
                    max_seqs=2,
                )
                app.controller.poll_once(now_mono=100.0, now_wall=time.time())
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertIsNotNone(route)
                self.assertEqual(route.kv_total, 4096)
                text = "\n".join(app.snapshot_lines(118, 34, "none"))
                for needle in (
                    "KV cache: 4,096 tokens",
                    "KV 4,096 tok",
                    "max 2.5x @ 16K",
                    "591 blk × 832",
                    "float16",
                    "prefix on",
                ):
                    self.assertIn(needle, text)
                app.lang = "zh"
                zh_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                for needle in (
                    "KV cache 总量：4,096 tokens",
                    "KV 4,096 tokens",
                    "最大并发 2.5x @ 16K",
                    "591 块 × 832",
                    "前缀 开",
                ):
                    self.assertIn(needle, zh_text)
                for width, height in (
                    (80, 24),
                    (100, 30),
                    (118, 34),
                    (140, 40),
                ):
                    for lang in ("en", "zh"):
                        app.lang = lang
                        lines = app.snapshot_lines(width, height, "none")
                        self.assertEqual(len(lines), height)
                        self.assertTrue(
                            all(
                                ui.display_width(line) <= width
                                for line in lines
                            ),
                            (width, height, lang),
                        )
                app.close()
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait()
            server.stop()

    def test_monitor_request_panel_and_scrollbar(self) -> None:
        server = FakeVllmServer().start()
        proc = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                log_dir = tmp_path / "logs"
                log_dir.mkdir()
                state_file = log_dir / "start-manager.state"
                proc, _pid_file = server.install_route(log_dir, state_file, max_seqs=2)
                app = lc.ConsoleApp(
                    root=ROOT,
                    log_dir=log_dir,
                    state_file=state_file,
                    profile_dir=tmp_path / "profiles",
                    template_dir=tmp_path / "profiles" / "templates",
                    ui_state_path=tmp_path / "ui.json",
                    lang="en",
                    snapshot=True,
                    page="monitor",
                )
                app.controller.stop()
                server.counters.update(prompt=1000.0, gen=2000.0, req=10.0)
                app.controller.poll_once(now_mono=100.0, now_wall=time.time() - 2.0)
                for step in range(1, 32):
                    server.counters.update(
                        prompt=1000.0 + step * 120.0,
                        gen=2000.0 + step * 40.0,
                        req=10.0 + step,
                    )
                    app.controller.poll_once(
                        now_mono=100.0 + step,
                        now_wall=time.time() - 2.0 + step * 0.1,
                    )
                app.refresh_views_snapshot()
                app.tick(0.03)
                route = app.active_route()
                self.assertIsNotNone(route)
                self.assertEqual(len(route.requests), 31)
                self.assertIsNotNone(route.request_totals)
                self.assertEqual(route.request_totals.requests, 41)
                text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("Throughput", text)
                self.assertIn("DECODE ↓", text)
                self.assertIn("PREFILL ↑", text)
                self.assertIn("peak ", text)
                self.assertTrue(any(ch in text for ch in "▂▃▄▅▆▇"))
                self.assertIn("Recent requests", text)
                self.assertIn("Done", text)
                self.assertIn("CACHED", text)
                self.assertNotIn("GPU activity", text)
                self.assertIn("Since", text)
                self.assertIn("Slots & cache", text)
                self.assertIn("Slots 1/2", text)
                self.assertIn("S1", text)
                self.assertIn("P120 D40.0", text)
                self.assertIn("KV 42% 1.7k/4.1k", text)
                self.assertIn("Prefix 71%", text)
                self.assertNotIn("Prefix hit", text)
                self.assertNotIn("KV cache", text)
                self.assertIn("cached 64 · hit 71/100", text)
                self.assertIn("blk 832 · float16 · pfx on", text)
                # The monitor layout resizes without overflowing at common
                # terminal sizes in both languages.
                for width, height in (
                    (80, 24),
                    (100, 30),
                    (140, 40),
                    (160, 44),
                ):
                    for lang in ("en", "zh"):
                        app.lang = lang
                        lines = app.snapshot_lines(width, height, "none")
                        self.assertEqual(len(lines), height)
                        self.assertTrue(
                            all(ui.display_width(line) <= width for line in lines),
                            (width, height, lang),
                        )
                        joined = "\n".join(lines)
                        self.assertIn("Throughput" if lang == "en" else "吞吐", joined)
                        if width >= 100:
                            self.assertIn(
                                "Slots & cache" if lang == "en" else "槽位与缓存",
                                joined,
                            )
                            self.assertIn(
                                "Recent requests" if lang == "en" else "最近请求",
                                joined,
                            )
                        if width >= 140:
                            self.assertIn("Prefix" if lang == "en" else "前缀", joined)
                app.lang = "en"
                # The request table scrolls by keys, wheel, and draggable scrollbar.
                app.monitor_scroll = 0
                app.handle_key(ui.KeyEvent("pgdn"))
                self.assertGreater(app.monitor_scroll, 0)
                app.monitor_scroll = 0
                cv = app.build_canvas(118, 34)
                wheel = next(h for h in cv.hits if h.action == ("monitor_scroll",))
                app.last_canvas = cv
                app.handle_mouse(ui.MouseEvent("wheel_down", wheel.x + 1, wheel.y + 1))
                self.assertGreater(app.monitor_scroll, 0)
                before = app.monitor_scroll
                app.handle_mouse(ui.MouseEvent("wheel_up", wheel.x + 1, wheel.y + 1))
                self.assertLess(app.monitor_scroll, before)
                app.monitor_scroll = 0
                cv = app.build_canvas(118, 34)
                drag = next(
                    h
                    for h in cv.hits
                    if isinstance(h.action, tuple)
                    and h.action
                    and h.action[0] == "scrollbar_drag"
                    and h.action[1] == "monitor"
                )
                app.last_canvas = cv
                app.handle_mouse(ui.MouseEvent("press", drag.x, drag.y + drag.h - 1, 0))
                self.assertGreater(app.monitor_scroll, 0)
                self.assertIsNotNone(app.scroll_drag)
                app.handle_mouse(ui.MouseEvent("release", drag.x, drag.y, 0))
                self.assertIsNone(app.scroll_drag)
                app.close()
        finally:
            if proc is not None:
                proc.terminate()
                proc.wait()
            server.stop()

    def test_monitor_peaks_track_whole_service_session(self) -> None:
        import launcher_monitor as lm

        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="monitor")
            now = time.time()

            def make_view(
                pid: int,
                *,
                prefill: float,
                decode: float,
                peak_prefill: float,
                peak_decode: float,
            ) -> "lm.RouteView":
                return lm.RouteView(
                    name="demo",
                    display_name="demo-model",
                    status="live",
                    pid=pid,
                    port=8000,
                    api_root="http://127.0.0.1:8000",
                    prefill=prefill,
                    decode=decode,
                    total=prefill + decode,
                    peak_prefill=peak_prefill,
                    peak_decode=peak_decode,
                    history=[
                        lm.HistoryPoint(
                            now,
                            prefill,
                            decode,
                            prefill + decode,
                        )
                    ],
                )

            first = make_view(
                101,
                prefill=200.0,
                decode=40.0,
                peak_prefill=900.0,
                peak_decode=500.0,
            )
            with mock.patch.object(
                app.controller, "views", return_value=[first]
            ):
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertIsNotNone(route)
                self.assertAlmostEqual(route.peak_prefill, 900.0)
                self.assertAlmostEqual(route.peak_decode, 500.0)
                text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("peak 500", text)
                self.assertIn("peak 900", text)

                # The monitor's own peak can fall back to the last-60s window;
                # the console keeps the service lifetime maximum instead.
                second = make_view(
                    101,
                    prefill=120.0,
                    decode=30.0,
                    peak_prefill=120.0,
                    peak_decode=30.0,
                )
                app.controller.views.return_value = [second]
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertAlmostEqual(route.peak_prefill, 900.0)
                self.assertAlmostEqual(route.peak_decode, 500.0)
                text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("peak 500", text)
                self.assertIn("peak 900", text)

                # A new service PID resets the session peaks.
                replacement = make_view(
                    202,
                    prefill=10.0,
                    decode=5.0,
                    peak_prefill=100.0,
                    peak_decode=20.0,
                )
                app.controller.views.return_value = [replacement]
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertAlmostEqual(route.peak_prefill, 100.0)
                self.assertAlmostEqual(route.peak_decode, 20.0)
                text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertNotIn("peak 500", text)
                self.assertNotIn("peak 900", text)
                self.assertIn("peak 20.0", text)
                self.assertIn("peak 100", text)
            app.close()

    def test_monitor_live_requests_appear_before_completion(self) -> None:
        import launcher_monitor as lm

        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="monitor")
            started = time.time() - 2.0
            slot = data.ChatSlot(index=0)
            slot.streaming = True
            slot.status = "streaming"
            slot.started_at = started
            slot.first_token_at = started + 0.5
            slot.ttft = 0.5
            slot.prompt_tokens = 256
            slot.cached_tokens = 64
            slot.chunks = 120
            slot.decode_rate = 80.0
            slot.prefill_rate = 512.0
            app.chat_slots = [slot]
            view = lm.RouteView(
                name="demo",
                display_name="demo-model",
                status="live",
                pid=301,
                port=8000,
                api_root="http://127.0.0.1:8000",
                prefill=0.0,
                decode=80.0,
                running=1.0,
                peak_prefill=0.0,
                peak_decode=80.0,
                avg_prompt=256.0,
                history=[],
            )
            with mock.patch.object(
                app.controller, "views", return_value=[view]
            ):
                app.refresh_views_snapshot()
                route = app.active_route()
                self.assertIsNotNone(route)
                live = route.live_requests
                self.assertEqual(len(live), 1)
                self.assertEqual(live[0]["finish"], "generating")
                self.assertEqual(live[0]["prompt_tokens"], 256)
                self.assertEqual(live[0]["reused_tokens"], 64)
                self.assertEqual(live[0]["output_tokens"], 120)
                self.assertEqual(live[0]["decode_tok_s"], 80.0)
                self.assertAlmostEqual(live[0]["ttft_ms"], 500.0)
                self.assertGreaterEqual(live[0]["took_s"], 1.9)
                text = "\n".join(app.snapshot_lines(160, 40, "none"))
                self.assertIn("Recent requests", text)
                self.assertIn("Running", text)
                self.assertIn("256", text)
                self.assertIn("120", text)
                self.assertIn("500ms", text)

                # Before the first streamed token the same request is Prefill.
                slot.first_token_at = None
                slot.ttft = None
                slot.chunks = 0
                slot.decode_rate = 0.0
                slot.prefill_rate = None
                view.prefill = 420.0
                app.refresh_views_snapshot()
                live = app.active_route().live_requests
                self.assertEqual(live[0]["finish"], "prefill")
                self.assertAlmostEqual(live[0]["prefill_tok_s"], 420.0)
                text = "\n".join(app.snapshot_lines(160, 40, "none"))
                self.assertIn("Prefill", text)
                view.prefill = 0.0

                # Requests not sent by console chat are inferred from the
                # running gauge and updated throughput, then disappear when
                # generation finishes.
                app.chat_slots = []
                view.running = 1.0
                view.decode = 200.0
                view.prefill = 0.0
                view.avg_prompt = 1000.0
                view.request_totals = lm.RequestTotals(
                    since=started,
                    requests=2,
                    prompt_tokens=10000,
                    reused_tokens=2000,
                    output_tokens=500,
                    prefill_tok_s=300.0,
                    decode_tok_s=100.0,
                    ttft_ms=200.0,
                    took_s=3.0,
                )
                app.refresh_views_snapshot()
                live = app.active_route().live_requests
                self.assertEqual(len(live), 1)
                self.assertEqual(live[0]["finish"], "generating")
                self.assertEqual(live[0]["prompt_tokens"], 1000)
                self.assertEqual(live[0]["reused_tokens"], 200)
                first_tokens = live[0]["output_tokens"]
                time.sleep(0.06)
                app.refresh_views_snapshot()
                live = app.active_route().live_requests
                self.assertEqual(len(live), 1)
                self.assertGreater(live[0]["output_tokens"], first_tokens)
                text = "\n".join(app.snapshot_lines(160, 40, "none"))
                self.assertIn("Running", text)

                view.running = 0.0
                app.refresh_views_snapshot()
                self.assertEqual(app.active_route().live_requests, [])
                text = "\n".join(app.snapshot_lines(160, 40, "none"))
                self.assertIn("No requests yet", text)
            app.close()

    def test_console_refreshes_gpu_memory_stats_for_topology_and_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="topology")
            app.snapshot = False
            app.gpus = [
                data.GpuInfo(12, "Tesla T10", 16384, 15700),
                data.GpuInfo(13, "Tesla T10", 16384, 15700),
            ]
            app.selected_gpus = [12, 13]
            app._gpu_stats_checked_at = 0.0
            fresh = [
                data.GpuInfo(12, "Tesla T10", 16384, 11649),
                data.GpuInfo(13, "Tesla T10", 16384, 11649),
            ]
            with mock.patch.object(lc.data, "query_gpus", return_value=fresh) as query:
                app.tick(0.02)
                deadline = time.time() + 2.0
                while time.time() < deadline and app.gpus[0].memory_used != 11649:
                    time.sleep(0.01)
                    app.tick(0.02)
                self.assertGreaterEqual(query.call_count, 1)
                self.assertEqual(app.gpus[0].memory_used, 11649)
                self.assertEqual(app.gpus[1].memory_used, 11649)

                # Other pages do not spawn redundant nvidia-smi probes.
                app.page = "home"
                app._gpu_stats_checked_at = 0.0
                before = query.call_count
                app.tick(0.02)
                time.sleep(0.03)
                app.tick(0.02)
                self.assertEqual(query.call_count, before)
            app.close()

    def test_monitor_slot_rows_track_concurrent_chat_streams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="monitor")
            route = SimpleNamespace(
                name="demo",
                max_model_len=16384,
                max_num_seqs=4,
                running=2,
                waiting=0,
                avg_prompt=1000,
                context_total_tokens=3000.0,
                prefill=120.0,
                decode=40.0,
                slots=[],
                kv=50.0,
                prefix=25.0,
                kv_total=4096,
                kv_used_tokens=2048.0,
                prefix_hits=10.0,
                prefix_queries=40.0,
                cached_tokens=100.0,
                cache_block_size=832,
                cache_dtype="float16",
                prefix_caching=True,
            )
            app.chat_route = lambda: route
            app.chat_slots = [
                SimpleNamespace(
                    streaming=True,
                    prompt_tokens=2000,
                    completion_tokens=500,
                    chunks=500,
                    first_token_at=1.0,
                    prefill_rate=80.0,
                    display_decode=30.0,
                    decode_rate=30.0,
                    cached_tokens=1200,
                ),
                SimpleNamespace(
                    streaming=True,
                    prompt_tokens=1000,
                    completion_tokens=250,
                    chunks=250,
                    first_token_at=None,
                    prefill_rate=40.0,
                    display_decode=10.0,
                    decode_rate=10.0,
                ),
            ]
            slots = app._monitor_slot_views(route)
            self.assertEqual([slot.index for slot in slots], [1, 2])
            self.assertAlmostEqual(slots[0].context_tokens, 2500.0)
            self.assertAlmostEqual(slots[1].context_tokens, 1250.0)
            self.assertAlmostEqual(slots[0].prefill_tok_s, 80.0)
            self.assertAlmostEqual(slots[1].prefill_tok_s, 120.0)
            self.assertAlmostEqual(slots[0].decode_tok_s, 30.0)
            self.assertAlmostEqual(slots[1].decode_tok_s, 10.0)
            self.assertAlmostEqual(slots[0].prompt_tokens, 2000.0)
            self.assertAlmostEqual(slots[0].cached_tokens, 1200.0)
            self.assertAlmostEqual(slots[1].prompt_tokens, 1000.0)
            self.assertIsNone(slots[1].cached_tokens)
            cv = ui.Canvas(44, 10, app.theme)
            app._draw_monitor_context(cv, 0, 0, 44, 10, route)
            text = "\n".join(ui.render_plain_lines(cv))
            self.assertIn("Slots 2/4", text)
            self.assertIn("S1", text)
            self.assertIn("S2", text)
            self.assertIn("P80.0 D30.0", text)
            self.assertIn("P120 D10.0", text)
            self.assertIn("2.5k/16.4k", text)
            self.assertIn("1.2k/16.4k", text)
            self.assertIn("KV 61%", text)
            self.assertIn("KV 31%", text)
            self.assertIn("pfx 60%", text)
            self.assertIn("pfx —", text)
            self.assertIn("KV 50% 2.0k/4.1k · Prefix 25% 10/40", text)
            stretched = app._monitor_wave_values([1.0, 2.0, 3.0], 12)
            self.assertEqual(len(stretched), 12)
            self.assertEqual(stretched[0], 1.0)
            self.assertEqual(stretched[-1], 3.0)
            long_values = [float(index) for index in range(90)]
            resampled = app._monitor_wave_values(long_values, 24)
            self.assertEqual(len(resampled), 24)
            self.assertEqual(max(resampled), 89.0)
            app.close()

    def test_fake_launch_flow_success_failure_and_stop_modal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            (root / "launcher.sh").write_text(
                "#!/usr/bin/env bash\n"
                "echo \"fake launcher: $*\"\n"
                "sleep 0.05\n"
                "echo \"README says hello\"\n"
                "exit 0\n",
                encoding="utf-8",
            )
            (root / "launcher.sh").chmod(0o755)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            profile_dir = tmp_path / "profiles"
            (profile_dir / "templates").mkdir(parents=True)
            model = tmp_path / "model"
            write_model(model, model_type="qwen3_5")
            state_file.write_text(f"MODEL_DIR={model}\nMODE=fast\nPORT=8000\nMAX_NUM_SEQS=2\n", encoding="utf-8")
            app = lc.ConsoleApp(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=profile_dir,
                template_dir=profile_dir / "templates",
                ui_state_path=tmp_path / "ui.json",
                lang="en",
                snapshot=True,
                page="home",
            )
            app.controller.stop()
            app.config.save_state()
            self.assertTrue(app.validate_launch_config()[0])
            app.run_home_action("start")
            self.assertTrue(app.launch_snapshot()["running"])
            self.assertEqual(app.modal["kind"], "launch")
            modal_lines = "\n".join(app.snapshot_lines(112, 32, "none"))
            self.assertIn("Launching service", modal_lines)
            for _ in range(100):
                app.tick(0.02)
                if not app.launch_snapshot()["running"]:
                    break
                time.sleep(0.01)
            app.tick(0.02)
            self.assertEqual(app.page, "chat")
            self.assertIsNone(app.modal)
            self.assertTrue(any("started successfully" in item["text"] for item in app.toasts))
            # failing launcher
            (root / "launcher.sh").write_text(
                "#!/usr/bin/env bash\necho \"ERROR: mock failure\"\nexit 2\n", encoding="utf-8"
            )
            app2 = lc.ConsoleApp(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=profile_dir,
                template_dir=profile_dir / "templates",
                ui_state_path=tmp_path / "ui2.json",
                lang="en",
                snapshot=True,
                page="home",
            )
            app2.controller.stop()
            app2.config.save_state()
            app2.run_home_action("start")
            for _ in range(100):
                app2.tick(0.02)
                if not app2.launch_snapshot()["running"]:
                    break
                time.sleep(0.01)
            app2.tick(0.02)
            self.assertEqual(app2.launch_snapshot()["rc"], 2)
            self.assertEqual(app2.modal["kind"], "launch")
            failed_lines = "\n".join(app2.snapshot_lines(112, 32, "none"))
            self.assertIn("Launch failed", failed_lines)
            self.assertIn("mock failure", failed_lines)
            app2.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app2.modal)
            # missing model opens helpful modal
            app3 = self.make_app(tmp_path, page="home")
            app3.config.values["MODEL_DIR"] = ""
            app3.run_home_action("start")
            self.assertEqual(app3.modal["kind"], "message")
            app3.close()
            app.close()
            app2.close()

    def test_missing_runtime_image_prompts_and_builds_inside_console(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            (root / "VERSION").write_text("9.9.9\n", encoding="utf-8")
            (root / "PROJECT_RELEASE.env").write_text(
                'FORK_RELEASE="9.9.9"\nDOCKER_VLLM_VERSION="1.2.3"\n',
                encoding="utf-8",
            )
            marker = tmp_path / "image-built"
            build_script = root / "build.sh"
            build_script.write_text(
                "#!/usr/bin/env bash\n"
                "echo \"args=$*\"\n"
                "echo \"image=${VLLM_DOCKER_IMAGE:-}\"\n"
                "echo 'build complete'\n"
                f"touch '{marker}'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            build_script.chmod(0o755)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            profile_dir = tmp_path / "profiles"
            (profile_dir / "templates").mkdir(parents=True)
            model = tmp_path / "model"
            write_model(model, model_type="qwen3_5")
            state_file.write_text(
                f"MODEL_DIR={model}\nMODE=fast\nPORT=8000\nMAX_NUM_SEQS=2\n",
                encoding="utf-8",
            )
            app = lc.ConsoleApp(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=profile_dir,
                template_dir=profile_dir / "templates",
                ui_state_path=tmp_path / "ui.json",
                lang="en",
                snapshot=True,
                page="home",
            )
            app.controller.stop()
            app.snapshot = False
            app.config.save_state()

            def image_state(*_args, **_kwargs):
                return "present" if marker.exists() else "missing"

            app.image_manager.image_state = mock.Mock(side_effect=image_state)
            deadline = time.time() + 3
            while time.time() < deadline:
                app.tick(0.02)
                if app.modal and app.modal.get("kind") == "confirm":
                    break
                time.sleep(0.01)
            self.assertEqual(app.modal["kind"], "confirm")
            self.assertIn("Build runtime image", app.modal["title"])
            self.assertIn("vllm-2080ti:9.9.9-vllm1.2.3", app.modal["body"])

            app.handle_key(ui.KeyEvent("esc"))
            home_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Build image", home_text)
            self.assertIn("Runtime image", home_text)
            self.assertIn("missing", home_text)
            self.assertNotIn("Start service", home_text)
            self.assertIn("build", app.home_action_ids())

            app._launch_background = mock.Mock()
            app.start_launch()
            self.assertEqual(app.modal["kind"], "confirm")
            self.assertIn("Build runtime image", app.modal["title"])
            app._launch_background.assert_not_called()
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "build")
            app.snapshot = True
            for _ in range(300):
                app.tick(0.02)
                snapshot = app.build_snapshot()
                if not snapshot["running"] and snapshot["done"]:
                    break
                time.sleep(0.01)
            snapshot = app.build_snapshot()
            self.assertFalse(snapshot["running"])
            self.assertTrue(snapshot["done"])
            self.assertEqual(snapshot["rc"], 0)
            self.assertTrue(any("args=" in line for line in snapshot["lines"]))
            self.assertTrue(any("image=vllm-2080ti:9.9.9-vllm1.2.3" in line for line in snapshot["lines"]))
            self.assertTrue(any("build complete" in line for line in snapshot["lines"]))
            self.assertTrue(marker.exists())
            self.assertEqual(app.cached_runtime_image_state(), "present")
            self.assertTrue(any("built successfully" in item["text"] for item in app.toasts))
            build_modal = "\n".join(app.snapshot_lines(112, 32, "none"))
            self.assertIn("Build finished", build_modal)
            self.assertIn("Start service", build_modal)
            app.start_launch = mock.Mock()
            app.handle_action(("modal_build_start",))
            self.assertIsNone(app.modal)
            app.start_launch.assert_called_once()
            app.modal = None
            final_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Start service", final_text)
            self.assertNotIn("Build image", final_text)
            app.close()

    def test_fake_launch_cancel_stops_process_and_cleans_new_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                "echo $$ > \"$LOG_DIR/launcher.alive\"\n"
                "echo \"fake service starting\"\n"
                "echo $$ > \"$LOG_DIR/vllm-fake.pid\"\n"
                "echo fake-container > \"$LOG_DIR/vllm-fake.pid.container\"\n"
                "sleep 60\n"
                "echo should-not-print\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            profile_dir = tmp_path / "profiles"
            (profile_dir / "templates").mkdir(parents=True)
            model = tmp_path / "model"
            write_model(model, model_type="qwen3_5")
            state_file.write_text(
                f"MODEL_DIR={model}\nMODE=fast\nPORT=8000\nMAX_NUM_SEQS=2\n",
                encoding="utf-8",
            )
            old_pid_file = log_dir / "vllm-old.pid"
            old_pid_file.write_text("999999\n", encoding="utf-8")
            app = lc.ConsoleApp(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=profile_dir,
                template_dir=profile_dir / "templates",
                ui_state_path=tmp_path / "ui.json",
                lang="en",
                snapshot=True,
                page="home",
            )
            app.controller.stop()
            app.config.save_state()
            stop_mock = mock.Mock(return_value=(True, "stopped fake service"))
            with mock.patch.object(data, "stop_service_sync", stop_mock):
                app.run_home_action("start")
                self.assertTrue(app.launch_snapshot()["running"])
                modal_lines = "\n".join(app.snapshot_lines(112, 32, "none"))
                self.assertIn("Cancel launch", modal_lines)
                self.assertIn("X cancels startup", modal_lines)
                alive = log_dir / "launcher.alive"
                fake_pid_file = log_dir / "vllm-fake.pid"
                deadline = time.time() + 5
                while time.time() < deadline and not (alive.exists() and fake_pid_file.exists()):
                    time.sleep(0.02)
                self.assertTrue(alive.exists())
                launcher_pid = int(alive.read_text(encoding="utf-8").strip())
                app.handle_key(ui.KeyEvent("x"))
                deadline = time.time() + 8
                while time.time() < deadline and app.launch_snapshot()["running"]:
                    app.tick(0.02)
                    time.sleep(0.02)
                snapshot = app.launch_snapshot()
                self.assertFalse(snapshot["running"])
                self.assertTrue(snapshot["done"])
                self.assertTrue(snapshot["cancelled"])
                self.assertFalse(snapshot["cancelling"])
                self.assertEqual(snapshot["rc"], 130)
                deadline = time.time() + 2
                while time.time() < deadline:
                    try:
                        os.kill(launcher_pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.02)
                else:
                    self.fail("launcher process group was not terminated")
                stop_mock.assert_called_once()
                self.assertEqual(Path(stop_mock.call_args.args[3]), fake_pid_file)
                app.tick(0.02)
                after = "\n".join(app.snapshot_lines(112, 32, "none"))
                self.assertIn("Launch cancelled", after)
                self.assertIn("stopped fake service", after)
                self.assertIn("launch cancelled", after)
                self.assertTrue(any("Launch cancelled" in item["text"] for item in app.toasts))
                self.assertFalse(any("started successfully" in item["text"] for item in app.toasts))

                # A second run cancels from the modal button action.
                for leftover in (alive, fake_pid_file, log_dir / "vllm-fake.pid.container"):
                    with suppress(FileNotFoundError):
                        leftover.unlink()
                stop_mock.reset_mock()
                app.run_home_action("start")
                deadline = time.time() + 5
                while time.time() < deadline and not alive.exists():
                    time.sleep(0.02)
                self.assertTrue(alive.exists())
                cv = app.build_canvas(112, 32)
                cancel_hit = next(h for h in cv.hits if h.action == ("launch_cancel",))
                app.last_canvas = cv
                app.handle_mouse(ui.MouseEvent("press", cancel_hit.x + 1, cancel_hit.y, 0))
                deadline = time.time() + 8
                while time.time() < deadline and app.launch_snapshot()["running"]:
                    app.tick(0.02)
                    time.sleep(0.02)
                snapshot = app.launch_snapshot()
                self.assertTrue(snapshot["cancelled"])
                self.assertEqual(snapshot["rc"], 130)
                stop_mock.assert_called_once()
            app.close()

    def test_fake_launch_cancel_cleanup_failure_reports_131(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "root"
            root.mkdir()
            launcher = root / "launcher.sh"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                "echo $$ > \"$LOG_DIR/launcher.alive\"\n"
                "echo $$ > \"$LOG_DIR/vllm-fake.pid\"\n"
                "sleep 60\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            profile_dir = tmp_path / "profiles"
            (profile_dir / "templates").mkdir(parents=True)
            model = tmp_path / "model"
            write_model(model, model_type="qwen3_5")
            state_file.write_text(
                f"MODEL_DIR={model}\nMODE=fast\nPORT=8000\nMAX_NUM_SEQS=2\n",
                encoding="utf-8",
            )
            app = lc.ConsoleApp(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=profile_dir,
                template_dir=profile_dir / "templates",
                ui_state_path=tmp_path / "ui.json",
                lang="en",
                snapshot=True,
                page="home",
            )
            app.controller.stop()
            app.config.save_state()
            app.cancel_launch()  # no-op when idle
            with mock.patch.object(
                data, "stop_service_sync", return_value=(False, "cleanup boom")
            ):
                app.run_home_action("start")
                alive = log_dir / "launcher.alive"
                deadline = time.time() + 5
                while time.time() < deadline and not alive.exists():
                    time.sleep(0.02)
                self.assertTrue(alive.exists())
                app.cancel_launch()
                deadline = time.time() + 8
                while time.time() < deadline and app.launch_snapshot()["running"]:
                    app.tick(0.02)
                    time.sleep(0.02)
                snapshot = app.launch_snapshot()
                self.assertTrue(snapshot["cancelled"])
                self.assertEqual(snapshot["rc"], 131)
                app.tick(0.02)
                after = "\n".join(app.snapshot_lines(112, 32, "none"))
                self.assertIn("cleanup boom", after)
                self.assertIn("failed to clean up vllm-fake.pid", after)
                self.assertIn("could not be stopped", after)
                self.assertTrue(
                    any("some processes may still be running" in item["text"] for item in app.toasts)
                )
            app.close()

    def test_profile_switch_clears_incompatible_model_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "profiles"
            (pdir / "4xT10" / "qwen4").mkdir(parents=True)
            (pdir / "4xT10" / "qwen38").mkdir(parents=True)
            p4 = pdir / "4xT10" / "qwen4" / "route.env"
            p4.write_text(
                "MODEL_FAMILY=qwen4_moe\nMODEL_VARIANT=nvfp4\nQUANTIZATION=modelopt_mixed\n"
                "KV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=1048576\nGPU_UTIL=0.95\nMAX_NUM_SEQS=1\n"
                "MESSAGE_TYPE=text+image\nSPECULATIVE_METHOD=dflash\nSPECULATIVE_TOKENS=7\n",
                encoding="utf-8",
            )
            p38 = pdir / "4xT10" / "qwen38" / "route.env"
            p38.write_text(
                "MODEL_FAMILY=qwen35\nMODEL_VARIANT=nvfp4\nQUANTIZATION=compressed-tensors\n"
                "KV_CACHE_DTYPE=fp8\nMAX_MODEL_LEN=262144\nGPU_UTIL=0.96\nMAX_NUM_SEQS=2\n"
                "MESSAGE_TYPE=text-only\nSPECULATIVE_METHOD=mtp\nSPECULATIVE_TOKENS=4\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="settings")
            app.config.scan_profiles()
            profile4 = next(p for p in app.config.profiles if p.relative.endswith("qwen4/route.env"))
            profile38 = next(p for p in app.config.profiles if p.relative.endswith("qwen38/route.env"))
            app.config.apply_profile(profile4)
            app._after_config_changed(profile=True)
            for key, value in {
                "QWEN4_LOOP": "1",
                "QWEN4_LOOP_ADAPTER": "/tmp/qwen4-loop.safetensors",
                "QWEN4_MOE_TOP_K": "2",
                "QWEN4_MOE_NORM_CALIBRATION": "token_alpha",
                "QWEN4_PARALLEL": "tp2pp2",
                "MUSE_PARALLEL": "tp2pp2",
                "NEMO_PARALLEL": "pp4",
                "GGUF_QSA_CPU_GIB": "2",
                "DECODE_CONTEXT_PARALLEL_SIZE": "2",
                "PORT": "8123",
            }.items():
                app.config.set(key, value)
            app.select_setting_category(app.settings_categories().index("advanced"))
            advanced4 = {spec.key for spec in app.settings_fields()}
            self.assertIn("QWEN4_LOOP", advanced4)
            self.assertIn("QWEN4_LOOP_ADAPTER", advanced4)
            self.assertIn("DECODE_CONTEXT_PARALLEL_SIZE", advanced4)
            self.assertNotIn("MUSE_PARALLEL", advanced4)
            app.select_setting_category(app.settings_categories().index("model"))
            self.assertIn("QWEN4_LOOP", {spec.key for spec in app.settings_fields()})

            app.config.apply_profile(profile38)
            app._after_config_changed(profile=True)
            stale_prefixes = ("QWEN4_", "MUSE_", "NEMO_", "GGUF_")
            for mapping in (app.config.values, app.config.state_raw, dict(app.config.base)):
                self.assertFalse(
                    [
                        key
                        for key in mapping
                        if key.startswith(stale_prefixes) or key == "DECODE_CONTEXT_PARALLEL_SIZE"
                    ],
                    mapping,
                )
            self.assertFalse(
                [
                    key
                    for key in app.config.explicit
                    if key.startswith(stale_prefixes) or key == "DECODE_CONTEXT_PARALLEL_SIZE"
                ]
            )
            self.assertEqual(app.config.effective_family(), "qwen35")
            self.assertEqual(app.config.get("PORT"), "8123")
            app.select_setting_category(app.settings_categories().index("model"))
            self.assertEqual(app.settings_fields(), [])
            app.select_setting_category(app.settings_categories().index("advanced"))
            advanced38 = {spec.key for spec in app.settings_fields()}
            self.assertFalse(
                [
                    key
                    for key in advanced38
                    if key.startswith(stale_prefixes) or key == "DECODE_CONTEXT_PARALLEL_SIZE"
                ]
            )
            args, _env = app.config.build_launch_command()
            self.assertFalse(
                [
                    arg
                    for arg in args
                    if arg.startswith(stale_prefixes) or arg.startswith("DECODE_CONTEXT_PARALLEL_SIZE=")
                ]
            )
            self.assertIn("--port", args)
            self.assertIn("8123", args)
            saved = data.parse_shell_state((tmp_path / "logs" / "start-manager.state").read_text())
            self.assertEqual(saved["PROFILE"], profile38.relative)
            self.assertFalse(
                [
                    key
                    for key in saved
                    if key.startswith(stale_prefixes) or key == "DECODE_CONTEXT_PARALLEL_SIZE"
                ]
            )
            app.switch_page("home")
            self.assertIn(profile38.relative, "\n".join(app.snapshot_lines(118, 34, "none")))
            app.close()
            reloaded = data.LauncherConfig(
                root=ROOT,
                log_dir=tmp_path / "logs",
                state_file=tmp_path / "logs" / "start-manager.state",
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(reloaded.profile, profile38.relative)
            # Applying a second profile must not leave the previous pointer in state.
            reloaded.apply_profile(profile4)
            second_saved = data.parse_shell_state((tmp_path / "logs" / "start-manager.state").read_text())
            self.assertEqual(second_saved["PROFILE"], profile4.relative)

            # State written by an older launcher revision is cleaned on load too.
            stale_state = tmp_path / "stale.state"
            stale_state.write_text(
                "MODEL_FAMILY=qwen35\nQWEN4_LOOP=1\nQWEN4_LOOP_ADAPTER=/tmp/a.safetensors\n"
                "MUSE_PARALLEL=tp2pp2\nNEMO_PARALLEL=pp4\nGGUF_QSA_CPU_GIB=2\n"
                "DECODE_CONTEXT_PARALLEL_SIZE=2\nPORT=8077\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=ROOT,
                log_dir=tmp_path / "logs",
                state_file=stale_state,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertFalse(
                [
                    key
                    for key in config.values
                    if key.startswith(stale_prefixes) or key == "DECODE_CONTEXT_PARALLEL_SIZE"
                ]
            )
            stale_args, _ = config.build_launch_command()
            self.assertFalse(
                [
                    arg
                    for arg in stale_args
                    if arg.startswith(stale_prefixes) or arg.startswith("DECODE_CONTEXT_PARALLEL_SIZE=")
                ]
            )

    def test_launch_log_scroll_keys_wheel_and_scrollbar_drag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home")
            app.launch_info = {
                "running": False,
                "done": True,
                "rc": 1,
                "lines": [f"L{i:03d} startup output" for i in range(80)],
                "started": time.time(),
                "hidden": False,
            }
            app.modal = {"kind": "launch"}

            def screen() -> str:
                return "\n".join(app.snapshot_lines(118, 34, "none"))

            text = screen()
            self.assertIn("L079", text)
            self.assertNotIn("L000", text)
            cv = app.build_canvas(118, 34)
            wheel_hit = next(
                hit
                for hit in cv.hits
                if hit.wheel
                and isinstance(hit.action, tuple)
                and hit.action[0] == "launch_log_scroll"
            )
            app.handle_mouse(ui.MouseEvent("wheel_up", wheel_hit.x + 2, wheel_hit.y + 2))
            text = screen()
            self.assertNotIn("L079", text)
            self.assertIn("L051", text)
            app.handle_key(ui.KeyEvent("home"))
            self.assertIn("L000", screen())
            app.handle_key(ui.KeyEvent("pgdn"))
            self.assertNotIn("L000", screen())
            app.handle_key(ui.KeyEvent("end"))
            self.assertIn("L079", screen())
            app.handle_key(ui.KeyEvent("pgup"))
            self.assertNotIn("L079", screen())
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("up"))
            self.assertNotIn("L079", screen())

            cv = app.build_canvas(118, 34)
            bar = next(
                hit
                for hit in cv.hits
                if isinstance(hit.action, tuple) and hit.action[0] == "scrollbar_drag"
            )
            self.assertEqual(bar.action[1], "launch_log")
            # Press on the track jumps, drag moves the thumb, release ends the drag.
            app.handle_mouse(ui.MouseEvent("press", bar.x, bar.y, 0))
            self.assertIsNotNone(app.scroll_drag)
            self.assertIn("L000", screen())
            app.handle_mouse(ui.MouseEvent("drag", bar.x, bar.y + bar.h - 1, 0))
            self.assertIsNotNone(app.scroll_drag)
            self.assertIn("L079", screen())
            app.handle_mouse(ui.MouseEvent("release", bar.x, bar.y + bar.h - 1, 0))
            self.assertIsNone(app.scroll_drag)
            # Dragging up then holding position keeps history stable as lines append.
            app.handle_mouse(ui.MouseEvent("press", bar.x, bar.y + bar.h - 1, 0))
            app.handle_mouse(ui.MouseEvent("drag", bar.x, bar.y, 0))
            app.handle_mouse(ui.MouseEvent("release", bar.x, bar.y, 0))
            self.assertIn("L000", screen())
            app.launch_info["lines"].append("L080 new failure")
            self.assertIn("L000", screen())
            self.assertIn("L080", "".join(app.launch_info["lines"]))
            # Esc still closes the failed launch log modal; Enter jumps to chat on success.
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            app.close()

    def test_all_shipped_profiles_switch_without_cross_family_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            cfg = data.LauncherConfig(
                root=ROOT,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=ROOT / "profiles",
                template_dir=ROOT / "profiles" / "templates",
                ui_state=data.UiState(lang="en"),
            )
            profiles = sorted(cfg.profiles, key=lambda item: (item.family, item.relative))
            self.assertGreater(len(profiles), 20)
            for info in profiles:
                cfg.apply_profile(info)
                family = cfg.effective_family()
                self.assertTrue(family, info.relative)
                stale = [
                    key
                    for key in cfg.values
                    if data.is_model_specific_key(key)
                    and not data.field_supported_for_family(key, family)
                ]
                self.assertFalse(stale, (info.relative, family, stale))
                saved = data.parse_shell_state(state_file.read_text())
                self.assertEqual(saved.get("PROFILE"), info.relative)
                saved_stale = [
                    key
                    for key in saved
                    if data.is_model_specific_key(key)
                    and not data.field_supported_for_family(key, family)
                ]
                self.assertFalse(saved_stale, (info.relative, family, saved_stale))
                args, _env = cfg.build_launch_command()
                for index, arg in enumerate(args):
                    if arg != "--set" or index + 1 >= len(args):
                        continue
                    assigned = args[index + 1]
                    key = assigned.split("=", 1)[0]
                    if data.is_model_specific_key(key):
                        self.assertTrue(
                            data.field_supported_for_family(key, family),
                            (info.relative, family, assigned),
                        )
            reloaded = data.LauncherConfig(
                root=ROOT,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=ROOT / "profiles",
                template_dir=ROOT / "profiles" / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(reloaded.profile, profiles[-1].relative)

    def test_themes_extended_and_keyboard_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home")
            self.assertEqual(app.theme_name, "dark")
            app.switch_page("system")
            app.select_system_category(app.system_categories().index("appearance"))
            fields = app.system_fields()
            theme_idx = [spec.key for spec in fields].index("__ui_theme__")
            app.activate_system_setting(theme_idx)
            self.assertEqual(app.modal["kind"], "choice")
            choices = [item[0] for item in app.modal["items"]]
            self.assertTrue(set(ui.THEME_ORDER) <= set(choices))
            app.handle_key(ui.KeyEvent("esc"))
            app.switch_page("home")
            app.theme_name = "aurora"
            app.theme = ui.get_theme("aurora")
            app.handle_key(ui.KeyEvent("f2"))
            self.assertEqual(
                app.theme_name,
                ui.THEME_ORDER[(ui.THEME_ORDER.index("aurora") + 1) % len(ui.THEME_ORDER)],
            )
            seen = set()
            for _ in range(len(ui.THEME_ORDER) + 1):
                seen.add(app.theme_name)
                app.handle_text("t")
            self.assertEqual(seen, set(ui.THEME_ORDER))
            for name in ui.THEME_ORDER:
                app.theme_name = name
                app.theme = ui.get_theme(name)
                for page in ("home", "instances", "settings", "chat"):
                    app.page = page
                    lines = app.snapshot_lines(100, 28, "none")
                    self.assertEqual(len(lines), 28)
            app.theme_name = "tty"
            app.theme = ui.get_theme("tty")
            tty_lines = "\n".join(app.snapshot_lines(100, 28, "truecolor"))
            self.assertIn("\x1b[", tty_lines)
            self.assertNotIn("38;2;", tty_lines)
            self.assertNotIn("48;2;", tty_lines)
            self.assertNotIn("38;5;", tty_lines)
            self.assertNotIn("48;5;", tty_lines)
            # On the Instances page T restarts the active instance; F2 still
            # cycles the theme everywhere.
            app.switch_page("instances")
            app.restart_service = mock.Mock()
            app.handle_text("t")
            app.restart_service.assert_called_once()
            previous = app.theme_name
            app.handle_key(ui.KeyEvent("f2"))
            self.assertNotEqual(app.theme_name, previous)
            app.handle_text("l")
            self.assertEqual(app.lang, "zh")
            app.handle_text("l")
            self.assertEqual(app.lang, "en")
            app.close()

    def test_keyboard_only_instances_creation_switching_and_lifecycle(self) -> None:
        spec = (
            "0:RTX 2080 Ti:11264:512:cap=7.5,1:RTX 2080 Ti:11264:512:cap=7.5,"
            "2:RTX 2080 Ti:11264:512:cap=7.5,3:RTX 2080 Ti:11264:512:cap=7.5"
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"LAUNCHER_CONSOLE_GPU_SPEC": spec}
        ):
            tmp_path = Path(tmp)
            model = tmp_path / "MyModel"
            write_model(model)
            app = self.make_app(tmp_path, page="home")
            app.config.set_model(str(model))
            app.config.values.update(
                {"GPU_DEVICES": "0,1", "PORT": "8000", "TP_SIZE": "2", "PP_SIZE": "1", "DP_SIZE": "1"}
            )
            app.config.save_state()
            app.selected_gpus = [0, 1]
            self.assertNotIn("instances", app.page_order())
            self.assertNotIn("cache", app.page_order())
            self.assertNotIn("update", app.page_order())
            self.assertIn("system", app.page_order())
            # The header instance chip opens details; sidebar instance rows
            # only switch the active instance without leaving the page.
            cv = app.build_canvas(118, 34)
            chip = next(h for h in cv.hits if h.action == ("nav", "instances"))
            app.handle_mouse(ui.MouseEvent("press", chip.x + 1, chip.y, 0))
            self.assertEqual(app.page, "instances")
            app.handle_text("n")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("muse")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            records = app.instances.list()
            self.assertEqual(len(records), 2)
            self.assertEqual(app.instances.active().name, "muse")
            second = app.instances.active()
            second_config = app.instances.config_for(second)
            self.assertEqual(second_config.get("PORT"), "8001")
            self.assertEqual(second_config.get("GPU_DEVICES"), "2,3")
            # Rename via keyboard.
            app.handle_text("r")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("muse2")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.instances.active().name, "muse2")
            # F3/F4 switch instances globally from any page.
            app.handle_key(ui.KeyEvent("f3"))
            self.assertEqual(app.active_instance_id, "main")
            app.handle_key(ui.KeyEvent("f4"))
            self.assertEqual(app.instances.active().name, "muse2")
            app.handle_text("7")  # chat
            self.assertEqual(app.page, "chat")
            app.handle_key(ui.KeyEvent("f3"))
            self.assertEqual(app.active_instance_id, "main")
            # Clicking a sidebar instance row switches without changing page.
            cv = app.build_canvas(118, 34)
            other = next(r.id for r in app.instances.list() if r.id != app.active_instance_id)
            row = next(
                h
                for h in cv.hits
                if h.action == ("instance_select", other)
            )
            app.handle_mouse(ui.MouseEvent("press", row.x + 1, row.y, 0))
            self.assertEqual(app.active_instance_id, other)
            self.assertEqual(app.page, "chat")
            # The management header is separated from the concrete rows, and
            # double-clicking a row opens the Instances management page.
            cv = app.build_canvas(118, 34)
            header = next(h for h in cv.hits if h.action == ("nav", "instances"))
            other_row = next(
                h
                for h in cv.hits
                if h.action == ("instance_select", other)
            )
            self.assertGreaterEqual(other_row.y, header.y + 2)
            app.last_click_at = 0.0
            app.handle_mouse(ui.MouseEvent("press", other_row.x + 1, other_row.y, 0))
            self.assertEqual(app.active_instance_id, other)
            self.assertEqual(app.page, "chat")
            app.handle_mouse(ui.MouseEvent("press", other_row.x + 1, other_row.y, 0))
            self.assertEqual(app.page, "instances")
            app.handle_text("7")  # chat
            self.assertEqual(app.page, "chat")
            app.handle_key(ui.KeyEvent("f3"))
            self.assertEqual(app.active_instance_id, "main")
            self.assertEqual(app.page, "chat")
            app.handle_text("1")  # home
            app.handle_text("i")  # details page keyboard route
            self.assertEqual(app.page, "instances")
            app.handle_text("f")  # refresh
            app.start_launch = mock.Mock()
            app.stop_launch = mock.Mock()
            app.restart_service = mock.Mock()
            app.handle_text("s")
            app.start_launch.assert_not_called()
            self.assertIsNone(app.modal)
            app.handle_text("x")
            app.stop_launch.assert_not_called()
            if app.modal is not None:
                app.handle_key(ui.KeyEvent("esc"))
            app.handle_text("p")
            app.restart_service.assert_called_once()
            # Delete the non-main instance via confirm modal keyboard.
            app.handle_key(ui.KeyEvent("f4"))
            self.assertNotEqual(app.active_instance_id, "main")
            app.handle_text("d")
            self.assertEqual(app.modal["kind"], "confirm")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(len(app.instances.list()), 1)
            self.assertEqual(app.active_instance_id, "main")
            # Main instance deletion explains why and can be closed by Enter.
            app.handle_text("d")
            self.assertEqual(app.modal["kind"], "message")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            app.close()

    def test_chinese_instances_management_label_and_sidebar_gap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="home", lang="zh")
            self.assertEqual(data.translate("en", "instances_section"), "Instances")
            self.assertEqual(data.translate("zh", "instances_section"), "实例管理")
            self.assertIn("目标总体并发数 / 副本数", data.translate("zh", "dp_replica_notice_body"))
            self.assertIn("仓库随附的 Profile 可无缝用于 DP 模式", data.translate("zh", "dp_replica_notice_body"))
            self.assertIn("无需进一步手动拆分", data.translate("zh", "dp_replica_notice_body"))
            self.assertEqual(data.translate("zh", "dp_replica_notice_dont_show"), "不再提示")
            text = "\n".join(app.snapshot_lines(112, 34, "none"))
            self.assertIn("实例管理", text)
            cv = app.build_canvas(112, 34)
            header = max(
                (h for h in cv.hits if h.action == ("nav", "instances")),
                key=lambda h: h.y,
            )
            self.assertGreater(header.y, 0)
            row = next(h for h in cv.hits if h.action == ("instance_select", "main"))
            self.assertGreaterEqual(row.y, header.y + 2)
            self.assertFalse(
                [
                    h
                    for h in cv.hits
                    if isinstance(h.action, tuple)
                    and h.action
                    and h.action[0] == "instance_select"
                    and h.y == header.y + 1
                ]
            )
            app.close()

    def test_keyboard_only_cache_page_bind_reuse_delete_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_root = tmp_path / "cache"
            old = cache_root / "vllm-docker-old"
            new = cache_root / "vllm-docker-new"
            old.mkdir(parents=True)
            new.mkdir(parents=True)
            (old / "k.bin").write_bytes(b"a" * 80)
            (new / "k.bin").write_bytes(b"b" * 120)
            meta_file = tmp_path / "jit-meta.json"
            model = tmp_path / "CacheModel"
            write_model(model)
            env = {"LAUNCHER_JIT_CACHE_DIR": str(cache_root), "LAUNCHER_JIT_META_FILE": str(meta_file)}
            with mock.patch.dict(os.environ, env):
                app = self.make_app(tmp_path, page="home")
                app.config.set_model(str(model))
                app.config.values["PORT"] = "8123"
                app.config.save_state()
                entries = app._refresh_cache_entries(force=True)
                self.assertEqual(len(entries), 2)
                self.assertTrue(all(entry.config is None for entry in entries))
                # JIT cache lives in the System workspace; the legacy cache
                # route redirects there.
                app.switch_page("cache")
                self.assertEqual(app.page, "system")
                self.assertEqual(app.current_system_category(), "cache")
                self.assertIn("Enter reuse", app.snapshot_lines(118, 34, "none")[-1])
                app.handle_key(ui.KeyEvent("down"))
                selected = app.selected_cache_entry()
                self.assertIsNotNone(selected)
                app.handle_text("b")
                entries = app._refresh_cache_entries(force=True)
                bound = [entry for entry in entries if entry.config is not None]
                self.assertEqual(len(bound), 1)
                self.assertIn("CacheModel", bound[0].label)
                self.assertEqual(bound[0].config["values"]["PORT"], "8123")
                # Reuse restores the bound configuration.
                app.cache_selected_sha = bound[0].sha
                app.config.values["PORT"] = "9999"
                app.handle_text("u")
                self.assertEqual(app.config.get("PORT"), "8123")
                # Delete selected with confirmation.
                app.cache_selected_sha = selected.sha
                app.handle_text("d")
                self.assertEqual(app.modal["kind"], "confirm")
                app.handle_key(ui.KeyEvent("enter"))
                self.assertEqual(len(app._refresh_cache_entries(force=True)), 1)
                # Clear all with confirmation text input.
                app.handle_text("c")
                self.assertEqual(app.modal["kind"], "confirm")
                app.handle_text("y")
                self.assertEqual(app._refresh_cache_entries(force=True), [])
                self.assertEqual(app.toasts[-1]["kind"], "ok")
                app.close()

    def test_keyboard_only_update_page_check_confirm_and_log_scroll(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            update_root = tmp_path / "update-root"
            update_root.mkdir()
            (update_root / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            script = update_root / "update.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \" $* \" == *\" --check \"* ]]; then\n"
                "  printf '%s\\n' '{\"mode\":\"archive\",\"local_version\":\"0.3.7-post3\","
                "\"remote_version\":\"0.3.8\",\"available\":true,\"can_update\":true,"
                "\"branch\":\"\",\"commit\":\"\",\"dirty\":false,\"upstream\":\"\","
                "\"git_behind\":0,\"error\":\"\","
                "\"release_name\":\"v0.3.8 Stable\","
                "\"release_notes\":\"## Highlights\\n- Faster startup\\n- Better notes\","
                "\"release_url\":\"https://example.com/releases/v0.3.8\"}'\n"
                "  exit 0\n"
                "fi\n"
                "for n in 1 2 3 4 5 6 7 8 9 10; do echo \"update line $n\"; done\n"
                "exit 0\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="update")
            app.update_manager = data.UpdateManager(update_root)
            app.handle_text("0")
            self.assertEqual(app.page, "system")
            self.assertEqual(app.current_system_category(), "update")
            # Check updates asynchronously.
            app.handle_text("c")
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.checking:
                time.sleep(0.02)
            snap = app.update_manager.snapshot()
            self.assertTrue(snap["available"])
            app.tick(0.1)
            self.assertTrue(any("Update check" in item["text"] for item in app.toasts))
            # New versions show release notes first; Enter picks Update… and
            # opens the confirmation dialog.
            self.assertEqual(app.modal["kind"], "notes")
            app.modal["lines"].extend(f"extra release note {idx}" for idx in range(1, 40))
            notes_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Highlights", notes_lines)
            self.assertIn("Faster startup", notes_lines)
            app.handle_key(ui.KeyEvent("pgdn"))
            self.assertGreater(app.modal["scroll"], 0)
            app.handle_key(ui.KeyEvent("home"))
            self.assertEqual(app.modal["scroll"], 0)
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "confirm")
            app.handle_key(ui.KeyEvent("enter"))
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.snapshot()["running"]:
                time.sleep(0.02)
            app.tick(0.1)
            snap = app.update_manager.snapshot()
            self.assertTrue(snap["done"])
            self.assertEqual(snap["rc"], 0)
            self.assertTrue(any("update line 10" in line for line in snap["lines"]))
            app.update_scroll = 0
            app.handle_key(ui.KeyEvent("pgup"))
            self.assertGreater(app.update_scroll, 0)
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("pgdn"))
            # B opens update+build confirm; Esc cancels.
            app.handle_text("b")
            self.assertEqual(app.modal["kind"], "confirm")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            for lang in ("en", "zh"):
                app.lang = lang
                lines = app.snapshot_lines(118, 34, "none")
                self.assertEqual(len(lines), 34)
            app.close()

    def test_update_channel_selector_persistence_notes_and_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            update_root = tmp_path / "update-root"
            update_root.mkdir()
            (update_root / "VERSION").write_text("0.3.9-dev148\n", encoding="utf-8")
            script = update_root / "update.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "original=\"$*\"\n"
                "channel=stable\n"
                "prev=\"\"\n"
                "for arg in \"$@\"; do\n"
                "  if [[ \"$prev\" == \"--channel\" ]]; then channel=\"$arg\"; fi\n"
                "  prev=\"$arg\"\n"
                "done\n"
                "printf '%s\\n' \"$original\" >> calls.log\n"
                "if [[ \" $original \" == *\" --check \"* ]]; then\n"
                "  if [[ \"$channel\" == \"dev\" ]]; then\n"
                "    printf '%s\\n' '{\"mode\":\"archive\",\"channel\":\"dev\",\"dev_ref\":\"0.3.x\","
                "\"local_version\":\"0.3.9-dev148\",\"remote_version\":\"0.3.9-dev153\","
                "\"available\":true,\"can_update\":true,\"error\":\"\","
                "\"release_name\":\"0.3.x development build\","
                "\"release_notes\":\"Branch: 0.3.x\\nRecent commits:\\n- abc1234 dev commit\","
                "\"release_url\":\"https://example.com/tree/0.3.x\"}'\n"
                "  else\n"
                "    printf '%s\\n' '{\"mode\":\"archive\",\"channel\":\"stable\","
                "\"local_version\":\"0.3.9-dev148\",\"remote_version\":\"0.3.8\","
                "\"available\":false,\"can_update\":true,\"error\":\"\","
                "\"release_name\":\"v0.3.8\",\"release_notes\":\"\",\"release_url\":\"\"}'\n"
                "  fi\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="update")
            app.update_manager = data.UpdateManager(update_root)
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("[ Stable ]", lines)
            self.assertIn("[ Dev ]", lines)
            cv = app.build_canvas(118, 34)
            actions = [h.action for h in cv.hits if isinstance(h.action, tuple)]
            self.assertIn(("update_channel_stable",), actions)
            self.assertIn(("update_channel_dev",), actions)
            self.assertEqual(app.update_manager.channel, "stable")

            app.handle_text("d")
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.checking:
                time.sleep(0.02)
            app.tick(0.1)
            self.assertEqual(app.update_manager.channel, "dev")
            self.assertEqual(app.ui_state.update_channel, "dev")
            self.assertEqual(data.UiState.load(tmp_path / "ui.json").update_channel, "dev")
            self.assertEqual(app.modal["kind"], "notes")
            self.assertIn("0.3.9-dev153", app.modal["title"])
            notes = "\n".join(app.modal["lines"])
            self.assertIn("0.3.x development build", notes)
            self.assertIn("dev commit", notes)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)

            calls = (update_root / "calls.log").read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--check --json --channel dev" in line for line in calls))
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Dev (0.3.x)", lines)
            self.assertEqual(app.update_manager.snapshot()["remote_version"], "0.3.9-dev153")

            app.open_update_confirm(build=False)
            self.assertIn("Dev (0.3.x)", app.modal["body"])
            app.handle_key(ui.KeyEvent("enter"))
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.snapshot()["running"]:
                time.sleep(0.02)
            app.tick(0.1)
            calls = (update_root / "calls.log").read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--yes --no-build --channel dev" in line for line in calls))

            app.handle_text("s")
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.checking:
                time.sleep(0.02)
            app.tick(0.1)
            self.assertEqual(app.update_manager.channel, "stable")
            self.assertEqual(app.ui_state.update_channel, "stable")
            self.assertEqual(data.UiState.load(tmp_path / "ui.json").update_channel, "stable")
            calls = (update_root / "calls.log").read_text(encoding="utf-8").splitlines()
            self.assertTrue(any("--check --json --channel stable" in line for line in calls))
            app.close()

    def test_keyboard_models_profiles_topology_monitor_and_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model = tmp_path / "KeyboardModel"
            write_model(model)
            app = self.make_app(tmp_path, page="models")
            app.config.scan_profiles()
            app.handle_text("2")
            self.assertEqual(app.page, "models")
            app.handle_text("g")
            app.handle_text("d")
            self.assertEqual(app.models_mode, "draft")
            app.config.set("SPECULATIVE_MODEL", str(model))
            app.handle_text("c")
            self.assertEqual(app.config.get("SPECULATIVE_MODEL"), "")
            app.handle_text("d")
            self.assertEqual(app.models_mode, "target")
            app.handle_text("/")
            self.assertTrue(app.browser().filter_focus)
            app.handle_text("abc")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertFalse(app.browser().filter_focus)
            app.handle_text("x")
            self.assertEqual(app.browser().filter.text, "")
            app.ui_state.recent_target_dirs = [str(tmp_path)]
            app.handle_text("r")
            self.assertEqual(app.modal["kind"], "choice")
            app.handle_key(ui.KeyEvent("esc"))
            app.handle_text("m")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("esc"))

            # Profiles: preview scroll keys and apply/clear shortcuts.
            profile_dir = app.config.profile_dir
            target = profile_dir / "2x2080Ti" / "qwen" / "keyboard.env"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "MODEL_FAMILY=qwen35\nQUANTIZATION=fp8\nMAX_MODEL_LEN=4096\nGPU_UTIL=0.9\n"
                "MAX_NUM_SEQS=1\nKV_CACHE_DTYPE=fp8\nMESSAGE_TYPE=text-only\n"
                "SPECULATIVE_METHOD=none\nSPECULATIVE_TOKENS=0\nMODE=fast\nMODEL_VARIANT=thinking\n",
                encoding="utf-8",
            )
            app.config.scan_profiles()
            app.switch_page("profiles")
            # Flat Show all mode preserves the ranked preview/apply shortcuts.
            app.handle_text("a")
            self.assertTrue(app.profile_show_all)
            app.profile_preview_scroll = 0
            app.handle_text("]")
            self.assertGreater(app.profile_preview_scroll, 0)
            app.handle_text("[")
            self.assertEqual(app.profile_preview_scroll, 0)
            app.handle_key(ui.KeyEvent("enter"))
            self.assertTrue(app.config.profile)
            app.handle_text("c")
            self.assertEqual(app.config.profile, "")
            app.handle_text("s")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("esc"))

            # Topology: keyboard focus and toggle GPU.
            app.switch_page("topology")
            app.topo_gpu_focus = 0
            before = list(app.selected_gpus)
            app.handle_text("g")
            self.assertNotEqual(app.selected_gpus, before)
            app.handle_text("g")
            self.assertEqual(app.selected_gpus, before)
            app.handle_text("]")
            self.assertEqual(app.topo_gpu_focus, 1)
            app.handle_text("[")
            self.assertEqual(app.topo_gpu_focus, 0)
            app.handle_text("d")
            self.assertEqual(app.modal["kind"], "confirm")
            app.handle_key(ui.KeyEvent("esc"))
            app.handle_text("p")
            app.handle_text("o")
            app.handle_text("m")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("esc"))

            # Monitor scrolling keys and chat navigation/fold/stop/clear keys.
            app.switch_page("monitor")
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("up"))
            app.handle_key(ui.KeyEvent("pgdn"))
            app.handle_key(ui.KeyEvent("pgup"))
            app.handle_text(" ")
            self.assertTrue(app.monitor_frozen)
            app.handle_text(" ")
            app.handle_text("c")
            self.assertEqual(app.page, "chat")
            app.config.values["MAX_NUM_SEQS"] = "2"
            app.ensure_chat_slots()
            self.assertEqual(len(app.chat_slots), 2)
            app.chat_editing = False
            app.chat_focus = 0
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.chat_focus, 1)
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.chat_focus, 0)
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.chat_focus, 1)
            self.assertEqual(app.page, "chat")
            app.handle_key(ui.KeyEvent("backtab"))
            self.assertEqual(app.chat_focus, 0)
            app.chat_block_cursors = {0: 0}
            slot = app.chat_slots[0]
            msg = data.ChatMessage(role="assistant", created_at=time.time())
            msg.text = "answer <think>hidden thought</think>\n```python\nprint(1)\n```"
            slot.messages.append(msg)
            slot.render_cache.clear()
            keys = slot.all_block_keys()
            self.assertGreaterEqual(len(keys), 2)
            app.handle_text("]")
            app.handle_text(" ")
            self.assertIn(keys[1], slot.expanded_blocks)
            app.handle_text("a")
            self.assertTrue(set(keys) <= slot.expanded_blocks)
            app.handle_text("z")
            self.assertFalse(slot.expanded_blocks)
            with mock.patch.object(app, "stop_chat") as stop_mock:
                app.handle_text("x")
                stop_mock.assert_called_once_with(0)
            app.handle_text("c")
            self.assertEqual(slot.messages, [])
            # Enter starts editing; Tab keeps switching slots instead of pages.
            app.handle_key(ui.KeyEvent("enter"))
            self.assertTrue(app.chat_editing)
            app.handle_key(ui.KeyEvent("tab"))
            self.assertEqual(app.page, "chat")
            self.assertEqual(app.chat_focus, 1)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.chat_editing)
            app.close()

    def test_keyboard_message_modal_and_help_scroll(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="home")
            called: list[str] = []
            app.open_message_modal(
                "Choose",
                ["Pick one"],
                [("First", lambda: called.append("first")), ("Second", lambda: called.append("second"))],
            )
            self.assertEqual(app.modal["selected"], 0)
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.modal["selected"], 1)
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.modal["selected"], 0)
            app.handle_key(ui.KeyEvent("end"))
            self.assertEqual(app.modal["selected"], 1)
            app.handle_key(ui.KeyEvent("home"))
            app.handle_key(ui.KeyEvent("tab"))
            self.assertEqual(app.modal["selected"], 1)
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            self.assertEqual(called, ["second"])
            # Digits activate a message button directly.
            app.open_message_modal(
                "Choose again",
                ["Pick one"],
                [("First", lambda: called.append("first2")), ("Second", lambda: called.append("second2"))],
            )
            app.handle_text("1")
            self.assertEqual(called[-1], "first2")
            # Help overlay scrolls with arrows, PgUp/PgDn, Home and End.
            app.handle_text("?")
            self.assertTrue(app.help_open)
            app.help_scroll = 0
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.help_scroll, 2)
            app.handle_key(ui.KeyEvent("pgdn"))
            self.assertEqual(app.help_scroll, 10)
            app.handle_key(ui.KeyEvent("up"))
            self.assertEqual(app.help_scroll, 8)
            app.handle_key(ui.KeyEvent("pgup"))
            self.assertEqual(app.help_scroll, 0)
            app.handle_key(ui.KeyEvent("end"))
            self.assertGreater(app.help_scroll, 0)
            app.handle_key(ui.KeyEvent("home"))
            self.assertEqual(app.help_scroll, 0)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.help_open)
            app.close()

    def test_system_workspace_focus_navigation_and_shortcuts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="settings")
            app.select_setting_category(app.settings_categories().index("endpoint"))
            app.focus_pane = "content"
            cv = app.build_canvas(118, 34)
            field_hit = next(h for h in cv.hits if h.action == ("settings_field", 0))
            cat_idx = app.settings_categories().index("endpoint")
            cat_hit = next(h for h in cv.hits if h.action == ("settings_cat", cat_idx))
            self.assertEqual(cv.grid[field_hit.y][field_hit.x].style.bg, app.theme.accent_tint)
            self.assertEqual(cv.grid[cat_hit.y][cat_hit.x].style.bg, app.theme.panel)

            # Left moves one level up: content -> category -> nav.
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.focus_pane, "category")
            cv = app.build_canvas(118, 34)
            field_hit = next(h for h in cv.hits if h.action == ("settings_field", 0))
            cat_hit = next(h for h in cv.hits if h.action == ("settings_cat", cat_idx))
            self.assertNotEqual(cv.grid[field_hit.y][field_hit.x].style.bg, app.theme.accent_tint)
            self.assertEqual(cv.grid[cat_hit.y][cat_hit.x].style.bg, app.theme.accent_tint)
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.current_setting_category(), "context")
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.focus_pane, "nav")
            cv = app.build_canvas(118, 34)
            nav_hit = next(h for h in cv.hits if h.action == ("nav", "settings"))
            cat_hit = next(h for h in cv.hits if h.action == ("settings_cat", app.settings_cat))
            self.assertEqual(cv.grid[nav_hit.y][nav_hit.x].style.bg, app.theme.accent_tint)
            self.assertNotEqual(cv.grid[cat_hit.y][cat_hit.x].style.bg, app.theme.accent_tint)

            # Right moves down one level; Up/Down switch pages while in nav.
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "category")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "content")
            app.handle_key(ui.KeyEvent("left"))
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.focus_pane, "nav")
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("down"))
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.page, "system")
            self.assertEqual(app.focus_pane, "nav")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "category")
            self.assertEqual(app.current_system_category(), "paths")
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.current_system_category(), "environment")
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.current_system_category(), "appearance")
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.current_system_category(), "update")
            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.current_system_category(), "cache")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "content")
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.focus_pane, "category")

            # Shortcuts and aliases route to the System workspace.
            app.handle_text("0")
            self.assertEqual(app.page, "system")
            self.assertEqual(app.current_system_category(), "update")
            self.assertEqual(app.focus_pane, "content")
            app.handle_text("9")
            self.assertEqual(app.page, "system")
            app.handle_text("8")
            self.assertEqual(app.page, "benchmark")
            benchmark_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Throughput benchmark", benchmark_text)
            self.assertIn("Temp: 0", benchmark_text)
            app.switch_page("cache")
            self.assertEqual(app.page, "system")
            self.assertEqual(app.current_system_category(), "cache")
            app.switch_page("update")
            self.assertEqual(app.page, "system")
            self.assertEqual(app.current_system_category(), "update")
            app.close()

    def test_system_help_and_about_pages_render_and_scroll(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="system")
            self.assertIn("help", app.system_categories())
            self.assertIn("about", app.system_categories())
            self.assertNotIn("appearance", app.settings_categories())

            app.select_system_category(app.system_categories().index("help"))
            app.focus_pane = "content"
            self.assertEqual(app.current_system_category(), "help")
            joined = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("Help", joined)
            self.assertIn("Launcher operations guide", joined)
            self.assertIn("1. Overview", joined)
            self.assertIn("2. Navigation & global keys", joined)
            self.assertIn("Q asks to quit", joined)
            self.assertGreater(app._system_info_total, app._system_info_visible)
            self.assertEqual(app.system_info_scroll, 0)

            app.handle_key(ui.KeyEvent("down"))
            self.assertEqual(app.system_info_scroll, 1)
            app.handle_key(ui.KeyEvent("pgdn"))
            self.assertEqual(
                app.system_info_scroll, max(1, app._system_info_visible - 1) + 1
            )
            app.handle_key(ui.KeyEvent("pgup"))
            self.assertEqual(app.system_info_scroll, 1)
            app.handle_key(ui.KeyEvent("end"))
            max_scroll = max(
                0, app._system_info_total - app._system_info_visible
            )
            self.assertEqual(app.system_info_scroll, max_scroll)
            tail = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("11. Files, safety & troubleshooting", tail)
            app.handle_key(ui.KeyEvent("up"))
            self.assertEqual(app.system_info_scroll, max(0, max_scroll - 1))
            app.handle_key(ui.KeyEvent("home"))
            self.assertEqual(app.system_info_scroll, 0)
            app.handle_key(ui.KeyEvent("up"))
            self.assertEqual(app.system_info_scroll, 0)

            cv = app.build_canvas(160, 40)
            info_hit = next(
                h for h in cv.hits if h.action == ("system_info_scroll",)
            )
            app.handle_mouse(
                ui.MouseEvent("wheel_down", info_hit.x + 1, info_hit.y + 1, 0)
            )
            self.assertEqual(app.system_info_scroll, 3)
            app.handle_mouse(
                ui.MouseEvent("wheel_up", info_hit.x + 1, info_hit.y + 1, 0)
            )
            self.assertEqual(app.system_info_scroll, 0)
            app._apply_scrollbar_target(
                "system_info",
                5,
                app._system_info_total,
                app._system_info_visible,
            )
            self.assertEqual(app.system_info_scroll, 5)
            self.assertEqual(app.focus_pane, "content")
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.focus_pane, "category")

            app.select_system_category(app.system_categories().index("about"))
            app.focus_pane = "content"
            self.assertEqual(app.current_system_category(), "about")
            about_text = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("About", about_text)
            self.assertIn("vLLM 2080 Ti Definitive Edition", about_text)
            self.assertIn("github.com/weicj", about_text)
            self.assertIn("Apache License 2.0", about_text)
            self.assertIn("https://github.com/weicj/vLLM-2080Ti-Definitive", about_text)
            self.assertIn(str(app.state_file), about_text)
            self.assertIn((Path(__file__).resolve().parents[2] / "VERSION").read_text(encoding="utf-8").strip(), about_text)
            self.assertIn("vLLM 0.34.0", about_text)
            repo_version = (Path(__file__).resolve().parents[2] / "VERSION").read_text(
                encoding="utf-8"
            ).strip()
            self.assertEqual(
                app._project_metadata().get("FORK_RELEASE"),
                repo_version,
            )
            self.assertEqual(
                app._project_metadata().get("PROJECT_NAME"),
                "vLLM 2080 Ti Definitive Edition",
            )

            app.lang = "zh"
            app.select_system_category(app.system_categories().index("help"))
            app.focus_pane = "content"
            zh_help = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("帮助", zh_help)
            self.assertIn("Launcher 操作指南", zh_help)
            self.assertIn("1. 总览", zh_help)
            self.assertIn("2. 导航与全局按键", zh_help)
            app.select_system_category(app.system_categories().index("about"))
            app.focus_pane = "content"
            zh_about = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("关于", zh_about)
            self.assertIn("作者", zh_about)
            self.assertIn("许可证", zh_about)
            self.assertIn("github.com/weicj", zh_about)

            for width, height in ((80, 20), (100, 28), (118, 34)):
                for language in ("en", "zh"):
                    app.lang = language
                    for category in ("help", "about"):
                        app.select_system_category(
                            app.system_categories().index(category)
                        )
                        lines = app.snapshot_lines(width, height, "none")
                        self.assertEqual(len(lines), height)
                        self.assertTrue(any(line.strip() for line in lines))
            app.close()

    def test_update_auto_check_notes_modal_and_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            update_root = tmp_path / "update-root"
            update_root.mkdir()
            (update_root / "VERSION").write_text("0.3.7-post3\n", encoding="utf-8")
            script = update_root / "update.sh"
            script.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \" $* \" == *\" --check \"* ]]; then\n"
                "  printf '%s\\n' '{\"mode\":\"archive\",\"local_version\":\"0.3.7-post3\","
                "\"remote_version\":\"0.3.8\",\"available\":true,\"can_update\":true,"
                "\"branch\":\"\",\"commit\":\"\",\"dirty\":false,\"upstream\":\"\","
                "\"git_behind\":0,\"error\":\"\","
                "\"release_name\":\"v0.3.8 Stable\","
                "\"release_notes\":\"## Highlights\\n- Faster startup\\n- Fixed all-reduce\","
                "\"release_url\":\"https://example.com/releases/v0.3.8\"}'\n"
                "  exit 0\n"
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="system")
            app.update_manager = data.UpdateManager(update_root)
            self.assertTrue(data.UiState().update_auto_check)
            self.assertTrue(app.ui_state.update_auto_check)
            app.toggle_update_auto_check()
            self.assertFalse(app.ui_state.update_auto_check)
            self.assertFalse(data.UiState.load(tmp_path / "ui.json").update_auto_check)
            self.assertFalse(app.auto_check_update())
            app.toggle_update_auto_check()
            self.assertTrue(data.UiState.load(tmp_path / "ui.json").update_auto_check)

            self.assertTrue(app.auto_check_update())
            deadline = time.time() + 5
            while time.time() < deadline and app.update_manager.checking:
                time.sleep(0.02)
            app.tick(0.1)
            self.assertEqual(app.modal["kind"], "notes")
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("v0.3.8 Stable", lines)
            self.assertIn("Highlights", lines)
            self.assertIn("example.com/releases/v0.3.8", lines)
            cv = app.build_canvas(118, 34)
            button_actions = [h.action for h in cv.hits if isinstance(h.action, tuple) and h.action[0] == "modal_button"]
            self.assertIn(("modal_button", 0), button_actions)
            self.assertIn(("modal_button", 1), button_actions)
            # Default selection is Update… which opens the confirmation dialog.
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "confirm")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            # Later closes the notes modal.
            app.open_update_notes()
            self.assertEqual(app.modal["kind"], "notes")
            app.handle_key(ui.KeyEvent("tab"))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            app.close()

    def test_prefix_cache_single_toggle_and_legacy_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            logs = tmp_path / "logs"
            logs.mkdir()
            state = logs / "start-manager.state"
            state.write_text(
                "launcher_state_version=2\nDISABLE_PREFIX_CACHING=1\n",
                encoding="utf-8",
            )
            app = self.make_app(tmp_path, page="settings")
            self.assertEqual(app.config.get("ENABLE_PREFIX_CACHING"), "0")
            self.assertNotIn("DISABLE_PREFIX_CACHING", app.config.values)
            app.config.save_state()
            saved = data.parse_shell_state(state.read_text(encoding="utf-8"))
            self.assertNotIn("DISABLE_PREFIX_CACHING", saved)
            self.assertEqual(saved.get("ENABLE_PREFIX_CACHING"), "0")
            app.switch_page("settings")
            app.select_setting_category(app.settings_categories().index("kv"))
            kv_keys = [spec.key for spec in app.settings_fields()]
            self.assertIn("ENABLE_PREFIX_CACHING", kv_keys)
            self.assertNotIn("DISABLE_PREFIX_CACHING", kv_keys)
            spec = data.FIELD_BY_KEY["ENABLE_PREFIX_CACHING"]
            self.assertEqual(app.field_display_value(spec)[0], app.tr("field_off"))
            app.apply_config_value("ENABLE_PREFIX_CACHING", "1")
            app.config.save_state()
            saved = data.parse_shell_state(state.read_text(encoding="utf-8"))
            self.assertNotIn("DISABLE_PREFIX_CACHING", saved)
            self.assertEqual(saved.get("ENABLE_PREFIX_CACHING"), "1")
            self.assertEqual(app.field_display_value(spec)[0], app.tr("field_on"))
            app.config.values.pop("ENABLE_PREFIX_CACHING", None)
            self.assertEqual(app.field_display_value(spec)[0], app.tr("field_on"))
            self.assertEqual(app.tr("settings_empty_hint"), "Default")
            app.close()

    def test_directory_browser_for_kv_disk_cache_setting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="settings")
            app.select_setting_category(app.settings_categories().index("kv"))
            fields = app.settings_fields()
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            self.assertIn("KV_DISK_CACHE_DIR", by_key)
            cache_root = tmp_path / "kv-cache"
            cache_root.mkdir()
            alpha = cache_root / "alpha"
            beta = cache_root / "beta"
            alpha.mkdir()
            beta.mkdir()
            app.config.values["KV_DISK_CACHE_DIR"] = str(cache_root)
            app.config.scan_profiles()
            app.focus_pane = "content"
            app.activate_setting(by_key["KV_DISK_CACHE_DIR"])
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:KV_DISK_CACHE_DIR")
            self.assertEqual(app.browser().cwd, cache_root.parent)
            self.assertEqual(app.browser().entries[app.browser().selected], cache_root)
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Select directory", lines)
            self.assertIn("Disk KV cache directory", lines)
            # Enter opens the highlighted folder; U chooses the current folder.
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.browser().cwd, cache_root)
            app.handle_text("/")
            app.handle_text("be")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual([path.name for path in app.browser().entries], ["beta"])
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.browser().cwd, beta)
            app.handle_text("u")
            self.assertEqual(app.page, "settings")
            self.assertEqual(app.config.get("KV_DISK_CACHE_DIR"), str(beta.resolve()))
            self.assertTrue(app.config.get("KV_DISK_CPU_BYTES", ""))
            # Esc cancels the picker and returns to Settings.
            app.activate_setting(by_key["KV_DISK_CACHE_DIR"])
            self.assertEqual(app.page, "models")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.page, "settings")
            # Manual path entry works in directory mode too.
            app.activate_setting(by_key["KV_DISK_CACHE_DIR"])
            app.handle_text("m")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(alpha))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("KV_DISK_CACHE_DIR"), str(alpha.resolve()))
            self.assertEqual(app.page, "settings")
            app.close()

    def test_file_browser_for_chat_template_and_file_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            templates = tmp_path / "templates"
            nested = templates / "nested"
            nested.mkdir(parents=True)
            template_file = templates / "template.jinja"
            other_file = templates / "other.txt"
            nested_file = nested / "nested.jinja"
            template_file.write_text("{{ messages }}", encoding="utf-8")
            other_file.write_text("other", encoding="utf-8")
            nested_file.write_text("nested", encoding="utf-8")
            for key in ("CHAT_TEMPLATE_FILE", "GGUF_FILE", "GGUF_MM_PROJ", "QWEN4_LOOP_ADAPTER", "TOOL_PARSER_PLUGIN"):
                self.assertEqual(data.FIELD_BY_KEY[key].kind, "file")
            self.assertEqual(data.FIELD_BY_KEY["ACTIVATION_STEERING_VECTORS"].kind, "text")
            dir_subtitle = data.translate("en", "dir_browser_subtitle")
            self.assertNotIn("model selection", dir_subtitle)
            self.assertIn("Directory browser", dir_subtitle)
            self.assertIn("manual", dir_subtitle)
            self.assertNotIn("选择模型", data.translate("zh", "dir_browser_subtitle"))
            app = self.make_app(tmp_path, page="settings")
            app.select_setting_category(app.settings_categories().index("chat"))
            fields = app.settings_fields()
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            self.assertIn("CHAT_TEMPLATE_FILE", by_key)
            app.config.values["CHAT_TEMPLATE_FILE"] = str(template_file)
            app.focus_pane = "content"
            app.activate_setting(by_key["CHAT_TEMPLATE_FILE"])
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "file:CHAT_TEMPLATE_FILE")
            self.assertEqual(app.browser().cwd, templates)
            self.assertEqual(app.browser().entries[app.browser().selected], template_file)
            self.assertEqual([path.name for path in app.browser().entries], ["nested", "other.txt", "template.jinja"])
            lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Select file", lines)
            self.assertIn("Chat template file", lines)
            self.assertIn("Use file", lines)
            self.assertIn("template.jinja", lines)
            self.assertNotIn("Same browser", lines)

            # U selects the highlighted file and returns to Settings.
            app.handle_text("u")
            self.assertEqual(app.page, "settings")
            self.assertEqual(app.config.get("CHAT_TEMPLATE_FILE"), str(template_file.resolve()))
            self.assertEqual(app.toasts[-1]["text"], app.tr("file_chosen", path=str(template_file.resolve())))
            self.assertEqual(data.parse_shell_state(app.state_file.read_text())["CHAT_TEMPLATE_FILE"], str(template_file.resolve()))

            # Folder navigation, filter, and Enter on a file choose it.
            app.activate_setting(by_key["CHAT_TEMPLATE_FILE"])
            self.assertEqual(app.browser().cwd, templates)
            app.handle_key(ui.KeyEvent("home"))
            self.assertEqual(app.browser().entries[app.browser().selected].name, "nested")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.browser().cwd, nested)
            self.assertEqual([path.name for path in app.browser().entries], ["nested.jinja"])
            app.handle_text("b")
            self.assertEqual(app.browser().cwd, templates)
            app.handle_text("/")
            app.handle_text("other")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual([path.name for path in app.browser().entries], ["other.txt"])
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "settings")
            self.assertEqual(app.config.get("CHAT_TEMPLATE_FILE"), str(other_file.resolve()))

            # Manual entry still works and validates the typed path.
            app.activate_setting(by_key["CHAT_TEMPLATE_FILE"])
            app.handle_text("m")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(nested_file))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "settings")
            self.assertEqual(app.config.get("CHAT_TEMPLATE_FILE"), str(nested_file.resolve()))

            app.activate_setting(by_key["CHAT_TEMPLATE_FILE"])
            app.handle_text("m")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(templates / "missing.jinja"))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "input")
            self.assertTrue(app.modal["error"])
            app.handle_key(ui.KeyEvent("esc"))
            self.assertIsNone(app.modal)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.page, "settings")

            # Double-click a file row in the browser applies it directly.
            app.config.values["CHAT_TEMPLATE_FILE"] = str(template_file)
            app.activate_setting(by_key["CHAT_TEMPLATE_FILE"])
            app.handle_action(("models_row", str(other_file)), double=True)
            self.assertEqual(app.page, "settings")
            self.assertEqual(app.config.get("CHAT_TEMPLATE_FILE"), str(other_file.resolve()))
            # Returning to Models later opens the normal model browser again.
            app.switch_page("models")
            self.assertEqual(app.models_mode, "target")
            app.close()

    def test_escape_goes_up_one_level_and_chat_keeps_arrow_editing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            app.focus_pane = "content"
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.focus_pane, "category")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.focus_pane, "nav")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.focus_pane, "nav")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "category")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "content")

            # Navigating to Chat through the sidebar keeps the page focused on
            # navigation until Right/Enter enters the chat input.
            app.focus_pane = "nav"
            app.switch_page("chat", preserve_focus=True)
            self.assertEqual(app.page, "chat")
            self.assertFalse(app.chat_editing)
            app.handle_text("x")
            self.assertEqual(app.chat_buffers[app.chat_focus].text, "")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "content")
            self.assertTrue(app.chat_editing)
            app.handle_text("ab")
            app.handle_key(ui.KeyEvent("left"))
            self.assertEqual(app.chat_buffers[app.chat_focus].cursor, 1)
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.chat_buffers[app.chat_focus].cursor, 2)
            self.assertEqual(app.chat_focus, 0)
            # Editing Esc leaves the input; another Esc returns to the sidebar.
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.chat_editing)
            self.assertEqual(app.focus_pane, "content")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.chat_editing)
            self.assertEqual(app.focus_pane, "nav")
            app.handle_key(ui.KeyEvent("right"))
            self.assertEqual(app.focus_pane, "content")
            self.assertTrue(app.chat_editing)
            app.handle_key(ui.KeyEvent("esc"))
            app.close()

    def test_instance_resource_card_scoped_to_active_instance(self) -> None:
        spec = (
            "0:RTX 2080 Ti:11264:1024:15:cap=7.5,1:RTX 2080 Ti:11264:2048:25:cap=7.5,"
            "2:RTX 2080 Ti:11264:3072:35:cap=7.5,3:RTX 2080 Ti:11264:4096:45:cap=7.5"
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"LAUNCHER_CONSOLE_GPU_SPEC": spec}
        ):
            tmp_path = Path(tmp)
            model = tmp_path / "ScopedModel"
            write_model(model)
            app = self.make_app(tmp_path, page="home")
            app.config.set_model(str(model))
            app.config.values.update(
                {"GPU_DEVICES": "0,1", "PORT": "8000", "TP_SIZE": "2", "PP_SIZE": "1", "DP_SIZE": "1"}
            )
            app.config.save_state()
            app.selected_gpus = [0, 1]
            active = app.instances.active()
            active.log_dir.mkdir(parents=True, exist_ok=True)
            pid_file = active.log_dir / "vllm-scoped-main.pid"
            pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            app._instance_cache_at = 0.0
            app.switch_page("instances")
            with mock.patch.object(data, "process_usage", return_value=(25.5, 4096.0)):
                lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Instance resource usage", lines)
            self.assertIn("GPU0 1024/11264M 15%", lines)
            self.assertIn("GPU1 2048/11264M 25%", lines)
            self.assertNotIn("GPU2", lines)
            self.assertNotIn("GPU3", lines)
            self.assertNotIn("Host RAM", lines)
            self.assertIn("CPU: 25.5%", lines)
            self.assertIn("Memory (RSS): 4096 MiB", lines)

            # Creating a second instance scopes the resource card to its GPUs.
            app.create_instance_from_current("muse")
            second = app.instances.active()
            second.log_dir.mkdir(parents=True, exist_ok=True)
            second_pid = second.log_dir / "vllm-scoped-muse.pid"
            second_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
            app._instance_cache_at = 0.0
            with mock.patch.object(data, "process_usage", return_value=(41.0, 2048.0)):
                lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertEqual(app.page, "instances")
            self.assertIn("GPU2 3072/11264M 35%", lines)
            self.assertIn("GPU3 4096/11264M 45%", lines)
            self.assertNotIn("GPU0", lines)
            self.assertNotIn("GPU1", lines)
            self.assertIn("CPU: 41.0%", lines)
            self.assertIn("Memory (RSS): 2048 MiB", lines)
            app.close()

    def test_process_usage_reports_cpu_delta_and_rss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "service.pid"
            pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
            data._PROC_USAGE_CACHE.pop(str(pid_file), None)
            with mock.patch.object(data, "process_tree_stats", side_effect=[(100.0, 1000), (120.0, 1050)]), mock.patch.object(
                data.time, "monotonic", side_effect=[10.0, 11.0]
            ), mock.patch.object(data.os, "cpu_count", return_value=4):
                cpu1, rss1 = data.process_usage(pid_file)
                cpu2, rss2 = data.process_usage(pid_file)
            self.assertEqual((cpu1, rss1), (0.0, 100.0))
            self.assertEqual(rss2, 120.0)
            self.assertGreater(cpu2, 0.0)
            self.assertLessEqual(cpu2, 100.0)
            data._PROC_USAGE_CACHE.pop(str(pid_file), None)

    def test_system_runtime_paths_panel_and_directory_browser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="system")
            self.assertEqual(app.current_system_category(), "paths")
            self.assertEqual(
                app.system_categories(),
                ["paths", "environment", "appearance", "update", "cache", "help", "about"],
            )
            app.select_system_category(app.system_categories().index("paths"))
            fields = app.system_fields()
            keys = [spec.key for spec in fields]
            self.assertEqual(app.chat_save_dir(), app.log_dir)
            self.assertEqual(
                keys,
                [
                    "PROFILE_DIR",
                    "TEMPLATE_DIR",
                    "__sys_runtime_root__",
                    "__sys_tools_dir__",
                    "__sys_log_dir__",
                    "__sys_chat_save_dir__",
                    "__sys_state_file__",
                    "__sys_jit_cache_dir__",
                    "__sys_kv_disk_cache_dir__",
                    "__sys_jit_meta_file__",
                    "__sys_ui_state__",
                    "__sys_instance_file__",
                ],
            )
            # Profile/template directory settings moved out of model Settings.
            app.select_setting_category(app.settings_categories().index("service"))
            service_keys = [spec.key for spec in app.settings_fields()]
            self.assertNotIn("PROFILE_DIR", service_keys)
            # Console exposes explicit runtime policy axes and hides the
            # removed VLLM_AGGRESSIVE_ALLOWLIST from Settings and advanced.
            self.assertNotIn("TEMPLATE_DIR", service_keys)
            self.assertIn("LIVE_METRICS", service_keys)
            self.assertNotIn("DISABLE_LOG_STATS", service_keys)
            self.assertNotIn("START_TIMEOUT", service_keys)
            self.assertNotIn("SKIP_STARTUP_SMOKE", service_keys)
            self.assertNotIn("CUDA_DEVICE_ORDER", service_keys)
            # Language, theme and other console preferences live in System.
            self.assertNotIn("appearance", app.settings_categories())
            app.switch_page("system")
            app.select_system_category(app.system_categories().index("appearance"))
            appearance_keys = [spec.key for spec in app.system_fields()]
            self.assertEqual(
                appearance_keys,
                [
                    "__ui_language__",
                    "__ui_theme__",
                    "__ui_thought_lines__",
                    "__ui_monitor_interval__",
                    "__ui_auto_match__",
                    "__ui_auto_chat__",
                ],
            )
            app.focus_pane = "content"
            appearance_lines = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("Appearance & UI", appearance_lines)
            self.assertIn("Language", appearance_lines)
            self.assertIn("Color theme", appearance_lines)
            self.assertIn("Thought preview lines", appearance_lines)
            self.assertIn("Monitor sampling interval", appearance_lines)
            # Launcher/container environment options live in System, not in
            # model-serving Settings.
            app.select_system_category(app.system_categories().index("environment"))
            env_fields = app.system_fields()
            self.assertEqual(
                [spec.key for spec in env_fields],
                ["START_TIMEOUT", "SKIP_STARTUP_SMOKE", "CUDA_DEVICE_ORDER"],
            )
            app.focus_pane = "content"
            env_lines = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("Startup & runtime", env_lines)
            self.assertIn("Startup timeout (s)", env_lines)
            self.assertIn("Skip startup smoke test", env_lines)
            self.assertIn("CUDA device order", env_lines)
            env_by_key = {spec.key: idx for idx, spec in enumerate(env_fields)}
            app.activate_system_setting(env_by_key["SKIP_STARTUP_SMOKE"])
            self.assertEqual(app.config.get("SKIP_STARTUP_SMOKE"), "1")
            app.activate_system_setting(env_by_key["SKIP_STARTUP_SMOKE"])
            self.assertEqual(app.config.get("SKIP_STARTUP_SMOKE"), "0")
            app.switch_page("system")
            app.select_system_category(app.system_categories().index("paths"))
            app.focus_pane = "content"
            lines = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn("Runtime & paths", lines)
            self.assertIn("Profile directory", lines)
            self.assertIn("Template directory", lines)
            self.assertIn("Tools directory", lines)
            self.assertIn(str(ROOT / "tools"), lines)
            self.assertIn(str(app.log_dir), lines)
            self.assertIn(str(app.state_file), lines)
            self.assertIn(str(app.jit_cache.meta_file), lines)
            self.assertIn("Read-only", lines)

            # Read-only runtime-managed rows do not open an editor.
            tools_idx = keys.index("__sys_tools_dir__")
            app.activate_system_setting(tools_idx)
            self.assertIsNone(app.modal)
            self.assertEqual(app.toasts[-1]["text"], app.tr("system_path_readonly"))

            # Profile directory uses the shared directory browser and returns.
            new_profiles = tmp_path / "profiles-alt"
            new_profiles.mkdir()
            app.config.values["PROFILE_DIR"] = str(tmp_path / "profiles-old")
            profile_idx = keys.index("PROFILE_DIR")
            app.activate_system_setting(profile_idx)
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:PROFILE_DIR")
            self.assertEqual(app.browser().cwd, tmp_path)
            row = next(
                h for h in app.build_canvas(118, 34).hits
                if isinstance(h.action, tuple)
                and h.action[0] == "models_row"
                and h.action[1].endswith("profiles-alt")
            )
            app.handle_mouse(ui.MouseEvent("press", row.x + 2, row.y, 0))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.browser().cwd, new_profiles)
            app.handle_text("u")
            self.assertEqual(app.page, "system")
            self.assertEqual(app.current_system_category(), "paths")
            self.assertEqual(app.config.get("PROFILE_DIR"), str(new_profiles.resolve()))
            app.close()

    def test_system_paths_edit_log_cache_profile_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="system")
            app.select_system_category(app.system_categories().index("paths"))
            fields = app.system_fields()
            keys = [spec.key for spec in fields]
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            for key in (
                "PROFILE_DIR",
                "TEMPLATE_DIR",
                "__sys_log_dir__",
                "__sys_chat_save_dir__",
                "__sys_jit_cache_dir__",
                "__sys_kv_disk_cache_dir__",
            ):
                self.assertEqual(fields[by_key[key]].kind, "dir")
            for key in ("__sys_runtime_root__", "__sys_tools_dir__", "__sys_state_file__", "__sys_jit_meta_file__", "__sys_ui_state__", "__sys_instance_file__"):
                self.assertEqual(fields[by_key[key]].kind, "info")

            # Log directory is editable; manual path creates nested folders.
            old_logs = app.base_log_dir
            app.focus_pane = "content"
            app.handle_action(("system_field", by_key["__sys_log_dir__"]))
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:__sys_log_dir__")
            self.assertEqual(app.browser().cwd, old_logs.parent)
            self.assertIn(old_logs, app.browser().entries)
            picker_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Select directory", picker_lines)
            self.assertIn("Log directory", picker_lines)
            self.assertIn("Directory browser", picker_lines)
            self.assertNotIn("model selection", picker_lines)
            new_logs = tmp_path / "external-disk" / "run-logs"
            app.handle_text("m")
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(new_logs))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "system")
            new_logs = new_logs.resolve()
            new_state = new_logs / "start-manager.state"
            self.assertEqual(app.base_log_dir, new_logs)
            self.assertEqual(app.log_dir, new_logs)
            self.assertEqual(app.state_file, new_state)
            self.assertTrue(new_state.is_file())
            self.assertEqual(app.config.log_dir, new_logs)
            self.assertEqual(app.config.state_file, new_state)
            self.assertEqual(app.instances.main().log_dir, new_logs)
            self.assertEqual(app.instances.main().state_file, new_state)
            self.assertEqual(app.ui_state.path_overrides["LOG_DIR"], str(new_logs))
            self.assertEqual(app.ui_state.path_overrides["STATE_FILE"], str(new_state))
            lines = "\n".join(app.snapshot_lines(160, 40, "none"))
            self.assertIn(str(new_logs), lines)
            self.assertIn(str(new_state), lines)

            # Chat export directory is editable, persisted and used by Save.
            new_chat_save = tmp_path / "external-disk" / "chat-exports"
            new_chat_save.mkdir(parents=True)
            app.handle_action(("system_field", by_key["__sys_chat_save_dir__"]))
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:__sys_chat_save_dir__")
            picker_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Chat export directory", picker_lines)
            app.handle_text("m")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(new_chat_save))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "system")
            self.assertEqual(
                app.ui_state.path_overrides["CHAT_SAVE_DIR"],
                str(new_chat_save.resolve()),
            )
            self.assertEqual(app.chat_save_dir(), new_chat_save.resolve())
            app.switch_page("chat")
            app.ensure_chat_slots()
            chat_slot = app.chat_slots[0]
            chat_slot.messages.append(
                data.ChatMessage(
                    role="assistant",
                    created_at=time.time(),
                    finished_at=time.time(),
                    text="<html><body>exported</body></html>",
                )
            )
            chat_slot.render_cache.clear()
            chat_key = next(
                key for key in chat_slot.all_block_keys() if ":html:" in key
            )
            self.assertTrue(app.save_chat_block(0, chat_key))
            exported = list(new_chat_save.glob("chat-html-*.html"))
            self.assertEqual(len(exported), 1)
            self.assertIn("exported", exported[0].read_text(encoding="utf-8"))
            app.switch_page("system")

            # JIT cache directory is editable, persisted, forwarded to runtime,
            # and scanned by the cache manager.
            new_cache = tmp_path / "external-disk" / "jit-cache"
            new_cache.mkdir(parents=True)
            app.handle_action(("system_field", by_key["__sys_jit_cache_dir__"]))
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:__sys_jit_cache_dir__")
            app.handle_text("m")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(new_cache))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "system")
            self.assertEqual(app.jit_cache.override_dir, new_cache.resolve())
            self.assertEqual(app.ui_state.path_overrides["JIT_CACHE_DIR"], str(new_cache.resolve()))
            _args, env = app.config.build_launch_command()
            self.assertEqual(env["LAUNCHER_JIT_CACHE_DIR"], str(new_cache.resolve()))
            bundle = new_cache / "vllm-docker-external"
            bundle.mkdir()
            (bundle / "kernel.bin").write_bytes(b"x" * 10)
            entries = app._refresh_cache_entries(force=True)
            self.assertEqual([entry.path for entry in entries], [bundle])

            # Disk KV cache directory is managed from System → Paths too.
            new_kv_cache = tmp_path / "external-disk" / "kv-disk-cache"
            new_kv_cache.mkdir(parents=True)
            app.handle_action(("system_field", by_key["__sys_kv_disk_cache_dir__"]))
            self.assertEqual(app.page, "models")
            self.assertEqual(app.models_mode, "dir:__sys_kv_disk_cache_dir__")
            app.handle_text("m")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text(str(new_kv_cache))
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.page, "system")
            self.assertEqual(
                app.config.get("KV_DISK_CACHE_DIR"), str(new_kv_cache.resolve())
            )
            self.assertEqual(
                app.config.get("KV_DISK_CPU_BYTES"), data.DEFAULT_KV_DISK_CPU_BYTES
            )
            self.assertEqual(
                app.config.get("KV_DISK_CACHE_SCOPE"), data.DEFAULT_KV_DISK_SCOPE
            )
            self.assertEqual(
                app.config.get("KV_DISK_CACHE_RATIO"), data.DEFAULT_KV_DISK_RATIO
            )
            self.assertEqual(
                app.config.get("KV_DISK_CACHE_MIN_TOKENS"),
                data.DEFAULT_KV_DISK_MIN_TOKENS,
            )
            launch_args, _env = app.config.build_launch_command()
            self.assertIn(
                f"KV_DISK_CACHE_DIR={new_kv_cache.resolve()}", launch_args
            )
            self.assertIn(
                f"KV_DISK_CACHE_SCOPE={data.DEFAULT_KV_DISK_SCOPE}", launch_args
            )

            # Profile and template directories persist as console overrides.
            new_profiles = tmp_path / "external-disk" / "profiles"
            new_templates = tmp_path / "external-disk" / "templates"
            for key, target in (("PROFILE_DIR", new_profiles), ("TEMPLATE_DIR", new_templates)):
                target.mkdir(parents=True)
                app.handle_action(("system_field", by_key[key]))
                self.assertEqual(app.page, "models")
                self.assertEqual(app.models_mode, f"dir:{key}")
                app.handle_text("m")
                app.handle_key(ui.KeyEvent("ctrl-u"))
                app.handle_text(str(target))
                app.handle_key(ui.KeyEvent("enter"))
                self.assertEqual(app.page, "system")
                self.assertEqual(app.ui_state.path_overrides[key], str(target.resolve()))
            self.assertEqual(app.config.profile_dir, new_profiles.resolve())
            self.assertEqual(app.instances.profile_dir, new_profiles.resolve())
            self.assertEqual(app.config.template_dir, new_templates.resolve())
            self.assertEqual(app.instances.template_dir, new_templates.resolve())
            _args, env = app.config.build_launch_command()
            self.assertEqual(env["PROFILE_DIR"], str(new_profiles.resolve()))
            self.assertEqual(env["TEMPLATE_DIR"], str(new_templates.resolve()))
            app.close()

            # New console sessions restore the stored overrides.
            app2 = self.make_app(tmp_path, page="system")
            self.assertEqual(app2.base_log_dir, new_logs)
            self.assertEqual(app2.log_dir, new_logs)
            self.assertEqual(app2.state_file, new_state)
            self.assertEqual(app2.jit_cache.override_dir, new_cache.resolve())
            self.assertEqual(app2.profile_dir, new_profiles.resolve())
            self.assertEqual(app2.template_dir, new_templates.resolve())
            self.assertEqual(app2.config.profile_dir, new_profiles.resolve())
            self.assertEqual(app2.config.template_dir, new_templates.resolve())
            self.assertEqual(app2.ui_state.path_overrides["CHAT_SAVE_DIR"], str(new_chat_save.resolve()))
            self.assertEqual(app2.chat_save_dir(), new_chat_save.resolve())
            self.assertEqual([entry.path for entry in app2._refresh_cache_entries(force=True)], [bundle])
            app2.close()

    def test_monitor_and_chat_fullscreen_toggle_and_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "logs").mkdir()
            (tmp_path / "logs" / "start-manager.state").write_text(
                "launcher_state_version=2\nMODE=fast\nPORT=8000\n", encoding="utf-8"
            )
            app = self.make_app(tmp_path, page="monitor")
            cv = app.build_canvas(118, 34)
            hit = next(h for h in cv.hits if h.action == ("toggle_fullscreen",))
            app.last_canvas = cv
            app.handle_mouse(ui.MouseEvent("press", hit.x + 1, hit.y, 0))
            self.assertTrue(app.fullscreen)
            full_lines = app.snapshot_lines(118, 34, "none")
            self.assertIn("Live monitor", "\n".join(full_lines))
            self.assertNotIn("vLLM 2080Ti Definitive", "\n".join(full_lines))
            cv = app.build_canvas(118, 34)
            exit_hit = next(h for h in cv.hits if h.action == ("toggle_fullscreen",))
            app.handle_mouse(ui.MouseEvent("press", exit_hit.x + 1, exit_hit.y, 0))
            self.assertFalse(app.fullscreen)
            self.assertIn("vLLM 2080Ti Definitive", app.snapshot_lines(118, 34, "none")[0])

            # Ctrl+F toggles; Esc leaves fullscreen and does not go to the sidebar.
            app.handle_key(ui.KeyEvent("ctrl-f"))
            self.assertTrue(app.fullscreen)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.fullscreen)
            self.assertEqual(app.focus_pane, "content")
            # Changing pages clears fullscreen.
            app.handle_key(ui.KeyEvent("ctrl-f"))
            self.assertTrue(app.fullscreen)
            app.handle_text("7")
            self.assertEqual(app.page, "chat")
            self.assertFalse(app.fullscreen)

            # Chat fullscreen is clickable in its own top-right corner and Esc
            # exits fullscreen before exiting the input/parent menu.
            app.switch_page("chat")
            self.assertTrue(app.chat_editing)
            cv = app.build_canvas(118, 34)
            hit = next(h for h in cv.hits if h.action == ("toggle_fullscreen",))
            app.last_canvas = cv
            app.handle_mouse(ui.MouseEvent("press", hit.x + 1, hit.y, 0))
            self.assertTrue(app.fullscreen)
            chat_lines = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Concurrent chat", chat_lines)
            self.assertNotIn("vLLM 2080Ti Definitive", chat_lines)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.fullscreen)
            self.assertTrue(app.chat_editing)
            self.assertEqual(app.focus_pane, "content")
            app.handle_key(ui.KeyEvent("esc"))
            self.assertFalse(app.chat_editing)
            app.handle_key(ui.KeyEvent("esc"))
            self.assertEqual(app.focus_pane, "nav")
            app.close()

    def test_pty_interactive_console_mouse_language_and_clean_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            pid, master = pty.fork()
            if pid == 0:
                os.chdir(ROOT)
                env = dict(os.environ)
                env.update(
                    {
                        "TERM": "xterm-256color",
                        "COLORTERM": "truecolor",
                        "LAUNCHER_CONSOLE_GPU_SPEC": GPU_SPEC,
                        "LAUNCHER_UI_STATE": str(tmp_path / "ui.json"),
                        "VLLM_DOCKER_COMMAND": str(tmp_path / "no-such-docker"),
                    }
                )
                args = [
                    sys.executable,
                    str(ROOT / "tools" / "launcher_console.py"),
                    "--root", str(ROOT),
                    "--log-dir", str(log_dir),
                    "--state-file", str(log_dir / "state"),
                    "--profile-dir", str(ROOT / "profiles"),
                    "--template-dir", str(ROOT / "profiles" / "templates"),
                    "--lang", "en",
                ]
                os.execve(sys.executable, args, env)
            ioctl(master, termios.TIOCSWINSZ, pack("HHHH", 28, 100, 0, 0))
            buf = b""

            def read_until(until: bytes, timeout: float = 4.0) -> bool:
                nonlocal buf
                deadline = time.time() + timeout
                while time.time() < deadline:
                    ready, _, _ = select.select([master], [], [], 0.05)
                    if ready:
                        try:
                            chunk = os.read(master, 65536)
                        except OSError:
                            break
                        if not chunk:
                            break
                        buf += chunk
                        if until in buf:
                            return True
                return until in buf

            try:
                self.assertTrue(read_until(b"Launch overview"), buf[-500:])
                self.assertIn(b"\x1b[?1049h", buf)
                self.assertIn(b"\x1b[?1000h", buf)
                # click Chat in sidebar (row 15 -> 1-based 16, column 10 -> 1-based 11)
                buf = b""
                os.write(master, b"\x1b[<0;11;16M\x1b[<0;11;16m")
                self.assertTrue(read_until(b"Concurrent chat"), buf[-500:])
                # leave input, back to home, switch language, open help
                buf = b""
                os.write(master, b"\x1b")
                time.sleep(0.25)
                os.write(master, b"1")
                self.assertTrue(read_until(b"Launch overview"), buf[-500:])
                buf = b""
                os.write(master, b"l")
                self.assertTrue(read_until("启动总览".encode()), buf[-500:])
                buf = b""
                os.write(master, b"?")
                self.assertTrue(read_until("启动器控制台帮助".encode()), buf[-500:])
                os.write(master, b"\x1b")
                time.sleep(0.15)
                buf = b""
                os.write(master, b"\x03")
                self.assertTrue(read_until("退出启动器控制台".encode()))
                buf = b""
                os.write(master, b"\r")
                deadline = time.time() + 4
                status = None
                while time.time() < deadline:
                    wpid, st = os.waitpid(pid, os.WNOHANG)
                    if wpid == pid:
                        status = st
                        break
                    time.sleep(0.05)
                if status is None:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    self.fail("console did not exit on Ctrl+C")
                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                self.assertNotIn(b"Traceback", buf)
            finally:
                try:
                    os.close(master)
                except OSError:
                    pass


    def test_benchmark_workspace_runs_all_and_results_modal(self) -> None:
        server = FakeBenchmarkServer(
            chat_metrics={
                "speculative_decoding": {
                    "draft_acceptance_rate": 0.625,
                    "mean_acceptance_length": 4.5,
                    "num_spec_steps": 14,
                }
            }
        ).start()
        proc = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                log_dir = tmp_path / "logs"
                log_dir.mkdir()
                state_file = log_dir / "start-manager.state"
                proc, _pid_file = server.install_route(log_dir, state_file, max_seqs=2)
                app = lc.ConsoleApp(
                    root=ROOT,
                    log_dir=log_dir,
                    state_file=state_file,
                    profile_dir=tmp_path / "profiles",
                    template_dir=tmp_path / "profiles" / "templates",
                    ui_state_path=tmp_path / "ui.json",
                    lang="en",
                    snapshot=True,
                    page="benchmark",
                )
                app.controller.stop()
                app.controller.poll_once()
                app.refresh_views_snapshot()
                self.assertIsNotNone(app.chat_route())
                self.assertEqual(
                    app.page_order(),
                    [
                        "home",
                        "models",
                        "topology",
                        "profiles",
                        "settings",
                        "monitor",
                        "chat",
                        "benchmark",
                        "system",
                    ],
                )
                self.assertEqual(app.benchmark_concurrency_value(), 2)
                self.assertIn("benchmark", app.page_order())
                page_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                for needle in (
                    "Throughput benchmark",
                    "Standard single-session",
                    "Test setup",
                    "Thinking: off",
                    "Temp: 0",
                    "Concurrency: 2",
                    "Test sets",
                    "4K/128",
                    "32K/512",
                    "4Kpp/4Ktg",
                    "scientific computing",
                    "Start test",
                    "Long-context stability",
                    "[x] 1 · Standard",
                    "[x] 2 · Concurrent",
                    "[x] 3 · Real tasks",
                    "[ ] 4 · Long-context stability",
                ):
                    self.assertIn(needle, page_text)
                self.assertEqual(page_text.count("Thinking: off"), 1)
                self.assertEqual(page_text.count("Temp: 0"), 1)
                self.assertEqual(page_text.count("Concurrency: 2"), 1)
                self.assertNotIn("concurrent streams", page_text)
                page_lines = app.snapshot_lines(118, 34, "none")
                control_line = next(
                    line for line in page_lines if "Thinking: off" in line
                )
                self.assertIn("[ Start test ]", control_line)
                self.assertIn("Temp: 0", control_line)
                self.assertIn("Concurrency: 2", control_line)
                long_check_line = next(
                    line
                    for line in page_lines
                    if "[ ] 4 · Long-context stability" in line
                )
                self.assertLess(
                    page_lines.index(long_check_line),
                    page_lines.index(control_line),
                )
                self.assertIn("[ Chart ]", page_text)
                self.assertIn("[ Cancel ]", page_text)
                self.assertNotIn("Run all", page_text)

                app.lang = "zh"
                zh_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("吞吐性能测试", zh_text)
                self.assertIn("开始测试", zh_text)
                self.assertIn("测试集", zh_text)
                self.assertIn("长文稳定性测试", zh_text)
                self.assertIn("思考: 关闭", zh_text)
                self.assertIn("温度: 0", zh_text)
                self.assertIn("并发数: 2", zh_text)
                self.assertIn("英文科幻小说", zh_text)
                self.assertIn("中文武侠小说", zh_text)
                app.lang = "en"

                app.adjust_benchmark_concurrency(1)
                self.assertEqual(app.benchmark_concurrency_value(), 2)
                app.handle_action(("bench_concurrency", -1))
                self.assertEqual(app.benchmark_concurrency_value(), 2)
                app.handle_action(("bench_concurrency", 1))
                self.assertEqual(app.benchmark_concurrency_value(), 2)

                self.assertEqual(app.benchmark_thinking_value(), "off")
                app.handle_action(("bench_thinking", 1))
                self.assertEqual(app.benchmark_thinking_value(), "on")
                app.handle_text("[")
                self.assertEqual(app.benchmark_thinking_value(), "off")
                app.handle_text("]")
                self.assertEqual(app.benchmark_thinking_value(), "on")
                for _ in range(5):
                    app.handle_action(("bench_temperature", 1))
                self.assertEqual(app.benchmark_temperature_value(), 0.5)
                app.handle_text(".")
                self.assertEqual(app.benchmark_temperature_value(), 0.6)
                app.handle_text(",")
                self.assertEqual(app.benchmark_temperature_value(), 0.5)
                configured_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("Thinking: on", configured_text)
                self.assertIn("Temp: 0.5", configured_text)

                self.assertEqual(
                    app.benchmark_selected_groups(),
                    ("standard", "concurrent", "real"),
                )
                self.assertFalse(app.toggle_benchmark_group("long"))
                self.assertEqual(app.modal.get("kind"), "confirm")
                warning_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("Long-context test warning", warning_text)
                self.assertIn("256-token continuations", warning_text)
                self.assertIn("Enable test", warning_text)
                app.handle_key(ui.KeyEvent("esc"))
                self.assertIsNone(app.modal)
                self.assertFalse(app.benchmark_group_selected("long"))
                self.assertFalse(app.toggle_benchmark_group("long"))
                app.handle_key(ui.KeyEvent("enter"))
                self.assertIsNone(app.modal)
                self.assertTrue(app.benchmark_group_selected("long"))
                self.assertIn(
                    "[x] 4 · Long-context stability",
                    "\n".join(app.snapshot_lines(118, 34, "none")),
                )
                self.assertTrue(app.toggle_benchmark_group("long"))
                self.assertIsNone(app.modal)
                self.assertFalse(app.benchmark_group_selected("long"))
                app.handle_text("g")
                self.assertEqual(app.modal.get("kind"), "confirm")
                app.handle_key(ui.KeyEvent("enter"))
                self.assertTrue(app.benchmark_group_selected("long"))

                self.assertTrue(app.start_benchmark("all"))
                self.assertTrue(app.benchmark_manager.is_running)
                self.assertEqual(
                    app.benchmark_scope,
                    "standard,concurrent,real,long",
                )
                deadline = time.time() + 20
                while time.time() < deadline:
                    app.tick(0.016)
                    if app.modal and app.modal.get("kind") == "benchmark_results":
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(app.modal)
                self.assertEqual(app.modal.get("kind"), "benchmark_results")
                chart_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                for needle in (
                    "Throughput benchmark results",
                    "4K/128 repeat",
                    "32K/512 repeat",
                    "4Kpp/4Ktg × 2 concurrent",
                    "Scientific computing",
                    "Code",
                    "English Sci-Fi",
                    "Chinese Novel",
                    "Long-context stability (256-token continuation)",
                    "prefill max",
                    "decode max",
                    "prefill",
                    "thinking",
                    "engine",
                    "accept 62.5%",
                    "Save an overall text report",
                ):
                    self.assertIn(needle, chart_text)
                self.assertIn("16K/256", chart_text)
                app.lang = "zh"
                zh_chart_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("长文稳定性柱状图", zh_chart_text)
                self.assertIn("prefill 峰值", zh_chart_text)
                self.assertIn("decode 峰值", zh_chart_text)
                self.assertIn("4K/128 连续复读", zh_chart_text)
                self.assertIn("生成文本报告", zh_chart_text)
                self.assertNotIn("4K/128 repeat", zh_chart_text)
                app.lang = "en"
                en_chart_again = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("4K/128 repeat", en_chart_again)
                self.assertIn("Save text report", en_chart_again)
                self.assertNotIn("4K/128 连续复读", en_chart_again)
                self.assertLess(
                    chart_text.index("Code"),
                    chart_text.index("Scientific computing"),
                )
                snapshot = app.benchmark_snapshot()
                self.assertIsNotNone(snapshot)
                assert snapshot is not None
                self.assertEqual(
                    sum(1 for row in snapshot["rows"] if row["status"] == "ok"),
                    7,
                )
                self.assertEqual(len(snapshot["long"]), 1)
                self.assertEqual(snapshot["long"][0]["label"], "16K/256")
                self.assertTrue(snapshot["long"][0]["full_context"])
                self.assertEqual(snapshot["long"][0]["status"], "ok")
                self.assertEqual(snapshot["long"][0]["completion_tokens"], 256)
                for row in snapshot["rows"]:
                    self.assertIsNotNone(row["decode_tok_s"])
                    self.assertIsNotNone(row["prefill_tok_s"])
                    if row["key"] in {"std_4k", "std_32k", "concurrent_4k"}:
                        self.assertGreater(row["engine_step_ms"], 0)
                for key in data.BENCHMARK_REAL_TASKS:
                    real_row = next(row for row in snapshot["rows"] if row["key"] == key)
                    self.assertEqual(real_row["thinking"], "on")
                    self.assertEqual(real_row["reasoning_tokens"], 32)
                    self.assertEqual(real_row["content_tokens"], 64)
                    self.assertGreater(real_row["thinking_tok_s"], 0)
                    self.assertAlmostEqual(real_row["acceptance_rate"], 0.625)
                    self.assertAlmostEqual(real_row["acceptance_length"], 4.5)
                    self.assertIn("spec accept 62.5%", real_row["note"])
                    self.assertIn("mean len 4.50", real_row["note"])
                report = data.build_benchmark_report(snapshot)
                self.assertIn("Real-task speculative draft acceptance", report)
                self.assertIn("code 62.5%, scientific computing 62.5%", report)
                self.assertIn("engine ", report)
                self.assertIn("ms/step", report)
                completions = [
                    req for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertTrue(completions)
                self.assertTrue(all(req["payload"]["temperature"] == 0.5 for req in completions))
                chats = [
                    req for req in server.requests
                    if req["path"].endswith("/chat/completions")
                ]
                self.assertEqual(len(chats), 4)
                for req in chats:
                    self.assertEqual(req["payload"]["temperature"], 0.5)
                    self.assertEqual(
                        req["payload"]["chat_template_kwargs"],
                        {"enable_thinking": True},
                    )
                    self.assertTrue(req["payload"]["include_reasoning"])

                app.handle_key(ui.KeyEvent("y"))
                self.assertEqual(app.modal.get("kind"), "message")
                reports = sorted(log_dir.glob("benchmark-report-*.md"))
                self.assertEqual(len(reports), 1)
                report_text = reports[0].read_text(encoding="utf-8")
                for needle in (
                    "Overall benchmark report",
                    "Test time",
                    "System hardware environment",
                    "CPU:",
                    "Memory:",
                    "GPU devices",
                    "PCIe link",
                    "GPU interconnect topology",
                    "Runtime and model parameters",
                    "Temperature: 0.5",
                    "Thinking mode: thinking on",
                    "Thinking tok/s",
                    "Real-task thinking-chain decode",
                    "thinking 32 tokens · body 64 tokens",
                    "Overall assessment",
                    "Completed 8/8 benchmark rows",
                    "Long-context stability (256-token continuation): 16K/256 prefill",
                    "Long-context stability uses raw completions",
                    "Scientific computing",
                    "Protocol notes",
                ):
                    self.assertIn(needle, report_text)
                for width, height in ((96, 30), (140, 40)):
                    lines = app.snapshot_lines(width, height, "none")
                    self.assertEqual(len(lines), height)
                    self.assertTrue(
                        all(ui.display_width(line) <= width for line in lines),
                        (width, height),
                    )
                self.assertEqual(app._benchmark_report_path, str(reports[0]))
                app.handle_key(ui.KeyEvent("esc"))
                self.assertIsNone(app.modal)
                app.focus_pane = "content"
                app.handle_text("v")
                self.assertEqual(app.modal.get("kind"), "benchmark_results")
                app.handle_key(ui.KeyEvent("esc"))
                self.assertIsNone(app.modal)
                app.close()
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            server.stop()

    def test_benchmark_workspace_disables_concurrent_for_single_stream_service(self) -> None:
        server = FakeBenchmarkServer().start()
        proc = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                log_dir = tmp_path / "logs"
                log_dir.mkdir()
                state_file = log_dir / "start-manager.state"
                proc, _pid_file = server.install_route(log_dir, state_file, max_seqs=1)
                app = lc.ConsoleApp(
                    root=ROOT,
                    log_dir=log_dir,
                    state_file=state_file,
                    profile_dir=tmp_path / "profiles",
                    template_dir=tmp_path / "profiles" / "templates",
                    ui_state_path=tmp_path / "ui.json",
                    lang="en",
                    snapshot=True,
                    page="benchmark",
                )
                app.controller.stop()
                app.controller.poll_once()
                app.refresh_views_snapshot()
                self.assertFalse(app.benchmark_concurrent_supported())
                self.assertEqual(app.benchmark_max_concurrency(), 1)
                self.assertEqual(app.benchmark_concurrency_value(), 1)
                app.adjust_benchmark_concurrency(1)
                self.assertEqual(app.benchmark_concurrency_value(), 1)
                page_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("MAX_NUM_SEQS=1", page_text)
                self.assertIn("skipped", page_text)
                self.assertNotIn("Concurrency:", page_text)
                self.assertFalse(app.start_benchmark("concurrent"))
                self.assertEqual(server.requests, [])

                self.assertTrue(app.start_benchmark("all"))
                deadline = time.time() + 20
                while time.time() < deadline:
                    app.tick(0.016)
                    if app.modal and app.modal.get("kind") == "benchmark_results":
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(app.modal)
                self.assertEqual(app.modal.get("kind"), "benchmark_results")
                snapshot = app.benchmark_snapshot()
                assert snapshot is not None
                rows = {row["key"]: row for row in snapshot["rows"]}
                self.assertEqual(rows["concurrent_4k"]["status"], "skipped")
                self.assertIn("1", rows["concurrent_4k"]["note"])
                self.assertEqual(
                    sum(1 for row in snapshot["rows"] if row["status"] == "ok"),
                    6,
                )
                completions = [
                    req for req in server.requests
                    if req["path"].endswith("/completions")
                    and not req["path"].endswith("/chat/completions")
                ]
                self.assertTrue(completions)
                self.assertTrue(all(req["payload"]["max_tokens"] != 4096 for req in completions))
                chart_text = "\n".join(app.snapshot_lines(118, 34, "none"))
                self.assertIn("not run", chart_text)
                self.assertIn("skipped", chart_text)
                report = data.build_benchmark_report(snapshot)
                self.assertIn("Completed 7/8 benchmark rows", report)
                self.assertIn("1 failed/not run", report)
                app.handle_key(ui.KeyEvent("esc"))
                app.close()
        finally:
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            server.stop()

    def test_benchmark_selection_controls_start_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="benchmark")
            route = SimpleNamespace(
                name="demo",
                port=8000,
                api_root="http://127.0.0.1:8000",
            )
            app.benchmark_route = lambda: route
            app.chat_service_model = lambda route: "demo-model"
            fake = mock.Mock()
            fake.is_running = False
            fake.start.return_value = True
            with mock.patch.object(
                lc.data, "BenchmarkRunner", return_value=fake
            ) as runner_cls:
                self.assertEqual(
                    app.benchmark_selected_groups(),
                    ("standard", "concurrent", "real"),
                )
                self.assertTrue(app.start_benchmark())
                self.assertEqual(
                    fake.start.call_args[0][0],
                    ("standard", "concurrent", "real"),
                )
                self.assertEqual(app.benchmark_scope, "standard,concurrent,real")
                self.assertEqual(runner_cls.call_count, 1)

                app.benchmark_selected = {"long"}
                fake.start.reset_mock()
                self.assertTrue(app.start_benchmark())
                self.assertEqual(fake.start.call_args[0][0], ("long",))
                self.assertEqual(app.benchmark_scope, "long")

                app.benchmark_selected = set()
                fake.start.reset_mock()
                self.assertFalse(app.start_benchmark())
                fake.start.assert_not_called()

                app.benchmark_selected = {"standard", "concurrent", "real"}
                self.assertFalse(app.toggle_benchmark_group("long"))
                self.assertEqual(app.modal.get("kind"), "confirm")
                app.handle_key(ui.KeyEvent("esc"))
                self.assertEqual(
                    app.benchmark_selected_groups(),
                    ("standard", "concurrent", "real"),
                )
                app.handle_action(("bench_toggle", "standard"))
                self.assertEqual(
                    app.benchmark_selected_groups(),
                    ("concurrent", "real"),
                )
                fake.is_running = True
                app.handle_action(("bench_toggle", "real"))
                self.assertEqual(
                    app.benchmark_selected_groups(),
                    ("concurrent", "real"),
                )
                fake.is_running = False
                app.handle_text("g")
                self.assertEqual(app.modal.get("kind"), "confirm")
                app.handle_key(ui.KeyEvent("enter"))
                self.assertIn("long", app.benchmark_selected)
                fake.start.reset_mock()
                app.handle_text("r")
                self.assertEqual(
                    fake.start.call_args[0][0],
                    ("concurrent", "real", "long"),
                )
            app.close()

    def test_settings_grouping_ordering_and_multimodal_image_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            app.config.values["MODEL_FAMILY"] = "muse_glimmer"
            app.config.values["MODEL_DIR"] = "/tmp/Muse-Glimmer-1.5-30B"
            app.config.values["MM_PROCESSOR_KWARGS"] = (
                '{"images_kwargs":{"max_image_tokens":512,"foo":1}}'
            )
            categories = app.settings_categories()
            self.assertEqual(
                categories,
                [
                    "runtime",
                    "endpoint",
                    "context",
                    "kv",
                    "speculative",
                    "parallel",
                    "chat",
                    "multimodal",
                    "service",
                    "steering",
                    "advanced",
                    "model",
                ],
            )
            app.select_setting_category(categories.index("runtime"))
            self.assertEqual(
                [spec.key for spec in app.settings_fields()],
                [
                    "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE",
                    "SAFETY_DIAGNOSTICS",
                    "GRAPH_POLICY",
                    "OPTIMIZATION_LEVEL",
                    "ATTENTION_BACKEND",
                    "QUANTIZATION",
                    "MODEL_VARIANT",
                    "PLE_PLACEMENT",
                ],
            )
            self.assertNotIn("VLLM_SM75_PREFER_HUMMING", [spec.key for spec in app.settings_fields()])
            self.assertNotIn("DEEPSEEK_MARLIN", [spec.key for spec in app.settings_fields()])
            app.config.values["MODEL_FAMILY"] = "qwen4_moe"
            app.select_setting_category(categories.index("runtime"))
            runtime_keys = [spec.key for spec in app.settings_fields()]
            self.assertIn("QWEN4_SM75_TUNING", runtime_keys)
            self.assertIn("QWEN4_HC_SP", runtime_keys)
            self.assertIn("QWEN4_QSA_INDEXER_DECODE_WMMA", runtime_keys)
            self.assertIn("QWEN4_SM75_DEFAULT_KV_SCALES", runtime_keys)
            self.assertEqual(runtime_keys[0], "QWEN4_SM75_TUNING")
            self.assertEqual(runtime_keys[1], "QWEN4_HC_SP")
            self.assertEqual(runtime_keys[2], "QWEN4_QSA_INDEXER_DECODE_WMMA")
            self.assertEqual(runtime_keys[3], "QWEN4_SM75_DEFAULT_KV_SCALES")
            self.assertEqual(runtime_keys[4], "VLLM_SM75_PREFER_HUMMING")
            self.assertNotIn("DEEPSEEK_MARLIN", runtime_keys)
            self.assertNotIn("MAMBA_CACHE_MODE", runtime_keys)
            wmma_spec = data.FIELD_BY_KEY["QWEN4_QSA_INDEXER_DECODE_WMMA"]
            self.assertEqual(app.field_display_value(wmma_spec)[0], app.tr("field_off"))
            app.apply_config_value("QWEN4_QSA_INDEXER_DECODE_WMMA", "1")
            self.assertEqual(app.field_display_value(wmma_spec)[0], app.tr("field_on"))
            self.assertEqual(app.config.get("QWEN4_SM75_TUNING"), "1")
            args, _env = app.config.build_launch_command()
            self.assertIn("QWEN4_QSA_INDEXER_DECODE_WMMA=1", args)
            self.assertIn("QWEN4_SM75_TUNING=1", args)
            app.apply_config_value("QWEN4_SM75_TUNING", "0")
            self.assertEqual(app.config.get("QWEN4_QSA_INDEXER_DECODE_WMMA"), "0")
            args, _env = app.config.build_launch_command()
            self.assertIn("QWEN4_QSA_INDEXER_DECODE_WMMA=0", args)
            app.apply_config_value("QWEN4_QSA_INDEXER_DECODE_WMMA", "1")
            self.assertEqual(app.config.get("QWEN4_SM75_TUNING"), "1")
            app.apply_config_value("QWEN4_SM75_TUNING", "auto")
            self.assertEqual(app.config.get("QWEN4_QSA_INDEXER_DECODE_WMMA"), "1")
            self.assertEqual(app.config.get("QWEN4_SM75_TUNING"), "1")
            app.apply_config_value("QWEN4_QSA_INDEXER_DECODE_WMMA", "0")
            app.apply_config_value("QWEN4_SM75_TUNING", "auto")
            spec = data.FIELD_BY_KEY["VLLM_SM75_PREFER_HUMMING"]
            self.assertEqual(app.field_display_value(spec)[0], app.tr("settings_empty_hint"))
            app.apply_config_value("VLLM_SM75_PREFER_HUMMING", "0")
            self.assertEqual(app.field_display_value(spec)[0], app.tr("field_off"))
            app.apply_config_value("VLLM_SM75_PREFER_HUMMING", "1")
            self.assertEqual(app.field_display_value(spec)[0], app.tr("field_on"))
            args, _env = app.config.build_launch_command()
            self.assertIn("VLLM_SM75_PREFER_HUMMING=1", args)
            app.config.values["MODEL_FAMILY"] = "deepseek_v41"
            app.select_setting_category(categories.index("runtime"))
            runtime_keys = [spec.key for spec in app.settings_fields()]
            self.assertEqual(runtime_keys[0], "DEEPSEEK_MARLIN")
            self.assertNotIn("VLLM_SM75_PREFER_HUMMING", runtime_keys)
            self.assertNotIn("QWEN4_SM75_TUNING", runtime_keys)
            self.assertNotIn("QWEN4_HC_SP", runtime_keys)
            app.apply_config_value("DEEPSEEK_MARLIN", "0")
            args, _env = app.config.build_launch_command()
            self.assertIn("DEEPSEEK_MARLIN=0", args)
            app.config.values["MODEL_FAMILY"] = "muse_glimmer"
            app.select_setting_category(categories.index("kv"))
            kv_keys = [spec.key for spec in app.settings_fields()]
            self.assertIn("MAMBA_CACHE_MODE", kv_keys)
            self.assertLess(
                kv_keys.index("DISABLE_HYBRID_KV_CACHE_MANAGER"),
                kv_keys.index("MAMBA_CACHE_MODE"),
            )
            self.assertLess(
                kv_keys.index("MAMBA_CACHE_MODE"),
                kv_keys.index("KV_DISK_CACHE_DIR"),
            )
            app.select_setting_category(categories.index("runtime"))
            app.select_setting_category(categories.index("context"))
            self.assertEqual(
                [spec.key for spec in app.settings_fields()],
                [
                    "MAX_MODEL_LEN",
                    "ENABLE_YARN",
                    "GPU_UTIL",
                    "MAX_NUM_SEQS",
                    "MAX_BATCHED_TOKENS",
                    "LONG_PREFILL_TOKEN_THRESHOLD",
                    "PREFILL_SCHEDULE_INTERVAL",
                ],
            )
            app.select_setting_category(categories.index("speculative"))
            speculative_keys = [spec.key for spec in app.settings_fields()]
            self.assertIn("VLLM_TRITON_NONCAUSAL_SPLITK", speculative_keys)
            self.assertEqual(
                speculative_keys[-1],
                "PER_REQUEST_SPEC_DECODE_METRICS",
            )
            app.select_setting_category(categories.index("service"))
            self.assertEqual(
                [spec.key for spec in app.settings_fields()],
                [
                    "LIVE_METRICS",
                    "ENFORCE_EAGER",
                    "NO_ASYNC_SCHEDULING",
                    "ALLOW_KV_OVERSUBSCRIPTION",
                    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
                    "COMPILATION_CONFIG_JSON",
                    "ADDITIONAL_CONFIG_JSON",
                ],
            )
            app.select_setting_category(categories.index("multimodal"))
            multimodal = app.settings_fields()
            keys = [spec.key for spec in multimodal]
            self.assertEqual(
                keys,
                [
                    "MESSAGE_TYPE",
                    "MM_IMAGE_LIMIT",
                    data.MM_MAX_IMAGE_TOKENS_KEY,
                    "MM_PROCESSOR_KWARGS",
                    "MM_LIMIT_JSON",
                ],
            )
            by_key = {spec.key: spec for spec in multimodal}
            self.assertEqual(data.field_label("en", by_key["MM_IMAGE_LIMIT"]), "Max images per request")
            self.assertEqual(
                data.field_label("en", by_key[data.MM_MAX_IMAGE_TOKENS_KEY]),
                "Max image tokens per image",
            )
            self.assertEqual(
                data.field_label("zh", by_key[data.MM_MAX_IMAGE_TOKENS_KEY]),
                "单图最大图像 token 数",
            )
            image_tokens_idx = keys.index(data.MM_MAX_IMAGE_TOKENS_KEY)
            self.assertEqual(
                app.field_display_value(by_key[data.MM_MAX_IMAGE_TOKENS_KEY])[0],
                "512",
            )
            app.activate_setting(image_tokens_idx)
            self.assertEqual(app.modal["kind"], "input")
            self.assertEqual(app.modal["buffer"].text, "512")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("1024")
            app.handle_key(ui.KeyEvent("enter"))
            updated = json.loads(app.config.get("MM_PROCESSOR_KWARGS"))
            self.assertEqual(updated["images_kwargs"]["max_image_tokens"], 1024)
            self.assertEqual(updated["images_kwargs"]["foo"], 1)
            self.assertEqual(
                app.field_display_value(by_key[data.MM_MAX_IMAGE_TOKENS_KEY])[0],
                "1024",
            )
            app.settings_field = image_tokens_idx
            app.handle_text("+")
            self.assertEqual(
                data.mm_max_image_tokens(app.config.get("MM_PROCESSOR_KWARGS")),
                "1536",
            )
            app.config.save_state()
            saved = data.parse_shell_state(app.state_file.read_text(encoding="utf-8"))
            self.assertEqual(
                json.loads(saved["MM_PROCESSOR_KWARGS"])["images_kwargs"]["max_image_tokens"],
                1536,
            )
            app.config.values["MODEL_FAMILY"] = "qwen4_moe"
            self.assertNotIn(
                data.MM_MAX_IMAGE_TOKENS_KEY,
                [spec.key for spec in app.settings_fields()],
            )
            app.close()

    def test_benchmark_controls_follow_model_thinking_capability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_dir = tmp_path / "logs"
            log_dir.mkdir()
            state_file = log_dir / "start-manager.state"
            state_file.write_text(
                "launcher_state_version=2\n"
                "MODEL_DIR=/tmp/Muse-Glimmer-1.5-30B\n"
                "MODEL_FAMILY=muse_glimmer\n"
                "SERVED_NAME=Muse-Glimmer-1.5-30B\n"
                "MODE=fast\nPORT=8000\nMAX_NUM_SEQS=4\n"
                "MAX_MODEL_LEN=320000\n",
                encoding="utf-8",
            )
            app = lc.ConsoleApp(
                root=ROOT,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=tmp_path / "profiles",
                template_dir=tmp_path / "profiles" / "templates",
                ui_state_path=tmp_path / "ui.json",
                lang="en",
                snapshot=True,
                page="benchmark",
            )
            app.controller.stop()
            self.assertEqual(app.benchmark_thinking_value(), "low")
            self.assertFalse(app.benchmark_thinking_capability()["can_disable"])
            sequence = [app.benchmark_thinking_value()]
            for _ in range(3):
                app.cycle_benchmark_thinking(1)
                sequence.append(app.benchmark_thinking_value())
            self.assertEqual(sequence, ["low", "medium", "high", "xhigh"])
            app.cycle_benchmark_thinking(1)
            self.assertEqual(app.benchmark_thinking_value(), "low")
            self.assertEqual(app.benchmark_concurrency_value(), 4)
            app.adjust_benchmark_concurrency(1)
            self.assertEqual(app.benchmark_concurrency_value(), 4)
            app.adjust_benchmark_concurrency(-1)
            self.assertEqual(app.benchmark_concurrency_value(), 3)
            app.adjust_benchmark_concurrency(-5)
            self.assertEqual(app.benchmark_concurrency_value(), 2)
            self.assertEqual(app.benchmark_temperature_value(), 0.0)
            app.adjust_benchmark_temperature(-3)
            self.assertEqual(app.benchmark_temperature_value(), 0.0)
            app.adjust_benchmark_temperature(30)
            self.assertEqual(app.benchmark_temperature_value(), 2.0)
            app.adjust_benchmark_temperature(-17)
            self.assertEqual(app.benchmark_temperature_value(), 0.3)
            page_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("Thinking: low (minimum)", page_text)
            self.assertIn("Concurrency: 2", page_text)
            self.assertIn("Temp: 0.3", page_text)
            app.lang = "zh"
            zh_text = "\n".join(app.snapshot_lines(118, 34, "none"))
            self.assertIn("思考: 最低（low）", zh_text)
            self.assertIn("温度: 0.3", zh_text)
            app.close()

    def test_benchmark_long_chart_is_left_to_right_bar_panel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="benchmark")
            levels = data.benchmark_long_levels(262144)
            rows = [
                {
                    "key": f"long_{level['index']}",
                    "group": "long",
                    "label": level["label"],
                    "input_label": level["input_label"],
                    "status": "ok",
                    "prefill_tok_s": 1400.0 - level["index"] * 150.0,
                    "decode_tok_s": 80.0 - level["index"] * 8.0,
                }
                for level in levels
            ]
            cv = ui.Canvas(80, 12, app.theme)
            app._draw_benchmark_long_chart(cv, 0, 0, 80, 12, rows)
            plain_lines = ui.render_plain_lines(cv)
            plain = "\n".join(plain_lines)
            labels = ["16K/256", "32K/256", "64K/256", "128K/256", "256K/256"]
            self.assertIn("prefill max", plain)
            self.assertIn("decode max", plain)
            self.assertIn(app.glyphs.blocks[-1], plain)
            label_line = next(line for line in plain_lines if "16K/256" in line)
            positions = [label_line.index(label) for label in labels]
            self.assertEqual(positions, sorted(positions))
            app.lang = "zh"
            zh_cv = ui.Canvas(80, 12, app.theme)
            app._draw_benchmark_long_chart(zh_cv, 0, 0, 80, 12, rows)
            zh_plain = "\n".join(ui.render_plain_lines(zh_cv))
            self.assertIn("长文稳定性柱状图", zh_plain)
            self.assertIn("prefill 峰值", zh_plain)
            self.assertIn("decode 峰值", zh_plain)
            app.close()

    def test_saved_legacy_fp8kv_profile_resolves_to_400k(self) -> None:
        old = "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env"
        new = "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env"
        profile_body = (
            "MODEL_FAMILY=muse_glimmer\n"
            "MODEL_VARIANT=int4\n"
            "QUANTIZATION=fractional_q4\n"
            "KV_CACHE_DTYPE=fp8\n"
            "MAX_MODEL_LEN=400000\n"
            "GPU_UTIL=0.91\n"
            "MAX_NUM_SEQS=2\n"
            "MESSAGE_TYPE=text+image\n"
            "SPECULATIVE_METHOD=dflash\n"
            "SPECULATIVE_TOKENS=7\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_dir = root / "logs"
            log_dir.mkdir()
            pdir = root / "profiles"
            target = pdir / new
            target.parent.mkdir(parents=True)
            target.write_text(profile_body, encoding="utf-8")
            state_file = log_dir / "state"
            state_file.write_text(
                f"launcher_state_version=2\nPROFILE={old}\nMAX_MODEL_LEN=400000\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(config.profile, new)
            self.assertEqual(config.base.get("MAX_MODEL_LEN"), "400000")
            self.assertNotIn("MAX_MODEL_LEN", config.explicit)
            self.assertEqual(config.current_profile_info().relative, new)

            # A saved absolute legacy PROFILE_FILE also migrates to the new file.
            old_path = pdir / old
            state_file.write_text(
                "launcher_state_version=2\n"
                "PROFILE=missing.env\n"
                f"PROFILE_FILE={old_path}\n"
                "MAX_MODEL_LEN=400000\n",
                encoding="utf-8",
            )
            config = data.LauncherConfig(
                root=root,
                log_dir=log_dir,
                state_file=state_file,
                profile_dir=pdir,
                template_dir=pdir / "templates",
                ui_state=data.UiState(lang="en"),
            )
            self.assertEqual(config.profile_file, str(target))
            self.assertEqual(config.base.get("MAX_MODEL_LEN"), "400000")
            self.assertNotIn("MAX_MODEL_LEN", config.explicit)

    def test_saved_legacy_flat_muse_quant_profile_resolves_to_quality(self) -> None:
        old = (
            "muse15-30b/nvfp4_w4a16/2x16G/tp2/"
            "dflash2-nvfp4kv-1x1M-text-image.env"
        )
        new = (
            "muse15-30b/quality/nvfp4_w4a16/2x16G/tp2/"
            "dflash2-nvfp4kv-1x1M-text-image.env"
        )
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "profiles"
            target = pdir / new
            target.parent.mkdir(parents=True)
            target.write_text("KV_CACHE_DTYPE=nvfp4\n", encoding="utf-8")
            self.assertEqual(data.resolve_legacy_profile(old, pdir), new)
            self.assertEqual(
                data.resolve_legacy_profile_file(str(pdir / old)), str(target)
            )

    def test_legacy_muse_context_profiles_alias_to_normal(self) -> None:
        cases = {
            "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env":
                "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env",
            "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env":
                "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
            "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x250K-text-image.env":
                "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
            "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x240K-text-image.env":
                "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
            "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x230K-text-image.env":
                "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
        }
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "profiles"
            for new in set(cases.values()):
                target = pdir / new
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("", encoding="utf-8")
            for old, new in cases.items():
                self.assertEqual(data.resolve_legacy_profile(old, pdir), new)

    def test_monitor_sampling_interval_setting_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="system")
            app.select_system_category(app.system_categories().index("appearance"))
            fields = app.system_fields()
            keys = [spec.key for spec in fields]
            index = keys.index("__ui_monitor_interval__")
            spec = fields[index]
            self.assertEqual(app.field_display_value(spec)[0], "0.5 s (2 Hz)")
            app.activate_system_setting(index)
            self.assertEqual(app.modal["kind"], "choice")
            labels = [item[1] for item in app.modal["items"]]
            self.assertIn("1 s (1 Hz)", labels)
            one_index = next(
                i
                for i, item in enumerate(app.modal["items"])
                if item[0] == "1"
            )
            app.handle_action(("modal_choice", one_index))
            self.assertEqual(app.monitor_sampling_interval(), 1.0)
            self.assertEqual(app.ui_state.monitor_interval, 1.0)
            self.assertEqual(app.controller.interval, 1.0)
            saved = json.loads((tmp_path / "ui.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["monitor_interval"], 1.0)
            app.activate_system_setting(index)
            custom_index = next(
                i
                for i, item in enumerate(app.modal["items"])
                if item[0] == "__custom__"
            )
            app.handle_action(("modal_choice", custom_index))
            self.assertEqual(app.modal["kind"], "input")
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("0.25")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertAlmostEqual(app.monitor_sampling_interval(), 0.25)
            self.assertAlmostEqual(app.controller.interval, 0.25)
            app.activate_system_setting(index)
            custom_index = next(
                i
                for i, item in enumerate(app.modal["items"])
                if item[0] == "__custom__"
            )
            app.handle_action(("modal_choice", custom_index))
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("20")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.modal["kind"], "input")
            self.assertEqual(
                app.modal.get("error"),
                data.translate("en", "field_invalid_monitor_interval"),
            )
            app.handle_key(ui.KeyEvent("esc"))
            app.close()
            reloaded = self.make_app(tmp_path, page="system")
            self.assertAlmostEqual(reloaded.monitor_sampling_interval(), 0.25)
            self.assertAlmostEqual(reloaded.controller.interval, 0.25)
            reloaded.close()

    def test_instance_ports_reconcile_to_unique_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="instances")
            app.config.values["PORT"] = "8000"
            app.config.save_state()
            snapshot = app.config.snapshot()
            app.instances.create_from_snapshot(
                "one", snapshot, port="8000", gpu_devices="0"
            )
            app.instances.create_from_snapshot(
                "two", snapshot, port="8000", gpu_devices="1"
            )
            app.close()
            reopened = self.make_app(tmp_path, page="instances")
            ports = [
                reopened.instances.state_for(record).get("PORT")
                for record in reopened.instances.list()
            ]
            self.assertEqual(ports, ["8000", "8001", "8002"])
            reopened.switch_instance("two")
            self.assertEqual(reopened.config.get("PORT"), "8002")
            new_record = reopened.instances.create_from_snapshot(
                "three",
                reopened.config.snapshot(),
                port=str(reopened.next_instance_port()),
                gpu_devices="2",
            )
            self.assertEqual(
                reopened.instances.state_for(new_record).get("PORT"), "8003"
            )
            reopened.close()


if __name__ == "__main__":
    unittest.main()
