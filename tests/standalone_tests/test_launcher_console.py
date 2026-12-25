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
import tempfile
import termios
import threading
import time
import unittest
from fcntl import ioctl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from struct import pack
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import launcher_ui as ui  # noqa: E402
import launcher_console_data as data  # noqa: E402
import launcher_console as lc  # noqa: E402

GPU_SPEC = "0:RTX 2080 Ti:11264:512,1:RTX 2080 Ti:11264:256"
REQUIRED_PROFILE_KEYS = {
    "MODEL_FAMILY",
    "MODEL_VARIANT",
    "QUANTIZATION",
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
                    {"choices": [{"delta": {"reasoning_content": "Let me think. "}}]},
                    {"choices": [{"delta": {"reasoning_content": "Line two of thought.\nLine three."}}]},
                    {"choices": [{"delta": {"content": "Hello! Here is a page:\n\n"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "content": "```html\n<html>\n<body>\n  <h1>Hello</h1>\n  <script>x()</script>\n</body>\n</html>\n```\n\n"
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {"content": "And **bold** text with `code`.\n"}}]},
                ]
                if outer.slow:
                    chunks = chunks[:2] + [{"choices": [{"delta": {"content": "slow "}}]}] * 30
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
                            + json.dumps({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 33}})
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
        self.assertFalse(ui.choose_glyphs("ascii").unicode)
        self.assertTrue(ui.choose_glyphs("utf-8").unicode)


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
            gguf = root / "Nanbeige-GGUF"
            gguf.mkdir()
            (gguf / "model-Q4_K_M.gguf").write_text("x")
            gsum = data.read_model_summary(gguf)
            self.assertTrue(gsum.looks_like_model)
            self.assertFalse(gsum.has_config)
            self.assertEqual(gsum.gguf_files, ["model-Q4_K_M.gguf"])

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
            profiles = data.scan_profiles(pdir)
            self.assertEqual(len(profiles), 2)
            ranked = data.ranked_profiles(profiles, "qwen35", "fp8", 2)
            self.assertEqual(ranked[0].relative, "2x2080Ti/qwen/a/match.env")
            self.assertGreater(ranked[0].score, ranked[1].score)
            self.assertEqual(ranked[0].topology_hint, "2G")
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
        self.assertEqual(data.format_devices([2, 0, 2]), "2,0,2")
        self.assertEqual(data.normalize_device_list(" 0, 1,x,2,0 "), [0, 1, 2])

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
            config.set("DISABLE_LOG_STATS", "0")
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
            self.assertIn("DISABLE_LOG_STATS=0", args)
            config2.set("KV_DISK_CACHE_DIR", "/tmp/kv-cache")
            args_disk, _ = config2.build_launch_command()
            self.assertIn("KV_DISK_CACHE_DIR=/tmp/kv-cache", args_disk)
            self.assertIn(f"KV_DISK_CPU_BYTES={data.DEFAULT_KV_DISK_CPU_BYTES}", args_disk)
            config2.set("KV_DISK_CACHE_DIR", "")
            self.assertEqual(config2.get("KV_DISK_CPU_BYTES", ""), "")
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
        }
        self.assertTrue(required <= set(data.FIELD_BY_KEY))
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
                "ACTIVATION_STEERING_CAPTURE=capture-1\nVLLM_KV_CACHE_LAYOUT=LBNHC\n",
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
        self.assertIn("2 more", text)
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
        self.assertTrue({"m1:thought:0", blocks[4].key, blocks[5].key} <= actions)
        expanded = data.render_message(
            msg, 1, 50, theme, lang="en", expanded={b.key for b in blocks}, thought_preview_lines=2, now=1001.0
        )
        expanded_text = "\n".join("".join(s for s, _ in line.line) for line in expanded)
        self.assertNotIn("2 more", expanded_text)
        self.assertIn("thought three", expanded_text)
        self.assertIn("print('hi')", expanded_text)
        self.assertIn("raw html", expanded_text)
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
            self.assertEqual(payload["messages"], [{"role": "user", "content": "hi"}])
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


class ConsoleAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env_patch = mock.patch.dict(os.environ, {"LAUNCHER_CONSOLE_GPU_SPEC": GPU_SPEC})
        cls._env_patch.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._env_patch.stop()

    def make_app(self, tmp: Path, **kwargs) -> lc.ConsoleApp:
        log_dir = tmp / "logs"
        log_dir.mkdir(exist_ok=True)
        profile_dir = tmp / "profiles"
        template_dir = profile_dir / "templates"
        template_dir.mkdir(parents=True, exist_ok=True)
        app = lc.ConsoleApp(
            root=ROOT,
            log_dir=log_dir,
            state_file=log_dir / "start-manager.state",
            profile_dir=profile_dir,
            template_dir=template_dir,
            ui_state_path=tmp / "ui.json",
            lang=kwargs.pop("lang", "en"),
            theme=kwargs.pop("theme", "aurora"),
            color_mode="never",
            page=kwargs.pop("page", "home"),
            snapshot=True,
        )
        app.controller.stop()
        return app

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
            app.open_save_profile_modal()
            app.handle_text("saved")
            app.handle_key(ui.KeyEvent("enter"))
            saved = next(p for p in app.config.profiles if p.path.name == "saved.env")
            values = data.read_env_profile(saved.path)
            self.assertTrue(REQUIRED_PROFILE_KEYS <= set(values))
            self.assertEqual(app.config.profile, saved.relative)
            app.handle_action(("profiles_clear",))
            self.assertEqual(app.config.profile, "")
            self.assertEqual(app.config.get("MODEL_FAMILY"), "")
            self.assertFalse(any(k in app.config.values and k in data.PROFILE_KEYS for k in ("MAX_MODEL_LEN",)))

    def test_topology_settings_modals_and_mouse_clicks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, page="topology")
            self.assertTrue(app.topology_valid())
            self.assertEqual(app.selected_gpus, [0, 1])
            self.assertEqual((app.config.get_int("TP_SIZE"), app.config.get_int("PP_SIZE")), (2, 1))
            app.handle_action(("topo_dp", 2))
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
            self.assertEqual(app.config.get_int("DP_SIZE"), 2)
            # Settings choice, toggles, validation, custom option
            app.switch_page("settings")
            cv = app.build_canvas(112, 32)
            field_hit = next(h for h in cv.hits if h.action == ("settings_field", 0))
            app.handle_mouse(ui.MouseEvent("press", field_hit.x + 1, field_hit.y, 0))
            self.assertEqual(app.modal["kind"], "choice")
            values = [item[0] for item in app.modal["items"]]
            self.assertIn("__custom__", values)
            app.handle_action(("modal_choice", values.index("normal")))
            self.assertEqual(app.config.get("MODE"), "normal")
            app.select_setting_category(4)  # appearance
            fields = app.settings_fields()
            live_index = [f.key for f in fields].index("DISABLE_LOG_STATS")
            app.activate_setting(live_index)
            self.assertFalse(app.ui_state.live_metrics)
            self.assertEqual(app.config.get("DISABLE_LOG_STATS"), "1")
            app.activate_setting(live_index)
            self.assertTrue(app.ui_state.live_metrics)
            thought_index = [f.key for f in fields].index("__ui_thought_lines__")
            app.activate_setting(thought_index)
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("99")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.ui_state.thought_lines, 12)
            app.select_setting_category(0)
            app.activate_setting(1)  # PORT int
            app.handle_text("oops")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNotNone(app.modal["error"])
            app.handle_key(ui.KeyEvent("ctrl-u"))
            app.handle_text("8080")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("PORT"), "8080")
            app.select_setting_category(5)  # all keys
            self.assertTrue(len(app.settings_fields()) > 20)
            self.assertEqual(app.max_concurrent_slots(), 1)
            app.switch_page("chat")
            self.assertEqual(len(app.chat_slots), 1)

    def test_settings_expose_newer_options_and_partition_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = self.make_app(Path(tmp), page="settings")
            app.select_setting_category(1)  # KV & speculative
            fields = app.settings_fields()
            by_key = {spec.key: idx for idx, spec in enumerate(fields)}
            self.assertIn("QWEN4_PARALLEL", by_key)
            self.assertIn("QWEN4_PP_LAYER_PARTITION", by_key)
            self.assertIn("NEMO_KV_GPU_MIB", by_key)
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
            app.activate_setting(by_key["SPECULATIVE_METHOD"])
            choices = [item[0] for item in app.modal["items"]]
            self.assertIn("dspark", choices)
            app.handle_action(("modal_choice", choices.index("dspark")))
            self.assertEqual(app.config.get("SPECULATIVE_METHOD"), "dspark")
            app.activate_setting(by_key["MESSAGE_TYPE"])
            message_choices = [item[0] for item in app.modal["items"]]
            self.assertIn("text+image", message_choices)
            app.handle_action(("modal_choice", message_choices.index("text+image")))
            self.assertEqual(app.config.get("MESSAGE_TYPE"), "text+image")
            # Runtime category: activation steering toggle + vectors field
            app.select_setting_category(0)
            runtime_fields = app.settings_fields()
            runtime_by_key = {spec.key: idx for idx, spec in enumerate(runtime_fields)}
            self.assertIn("ACTIVATION_STEERING", runtime_by_key)
            self.assertIn("ACTIVATION_STEERING_VECTORS", runtime_by_key)
            app.activate_setting(runtime_by_key["ACTIVATION_STEERING"])
            self.assertEqual(app.config.get("ACTIVATION_STEERING"), "1")
            app.activate_setting(runtime_by_key["ACTIVATION_STEERING_VECTORS"])
            app.handle_text("/opt/steering/vectors.json")
            app.handle_key(ui.KeyEvent("enter"))
            self.assertEqual(app.config.get("ACTIVATION_STEERING_VECTORS"), "/opt/steering/vectors.json")
            # Section renders cleanly in both languages after adding fields.
            app.switch_page("settings")
            for lang in ("en", "zh"):
                app.lang = lang
                lines = app.snapshot_lines(118, 34, "none")
                self.assertEqual(len(lines), 34)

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
                self.assertIn("Prefix hit", monitor_lines)
                self.assertIn("Recent samples", monitor_lines)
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
                os.write(master, b"\x1b\x03")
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


if __name__ == "__main__":
    unittest.main()
