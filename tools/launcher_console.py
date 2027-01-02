#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full-screen, mouse-aware bilingual Launcher console.

Run interactively with ``--console`` (or ``--tui``) from ``launcher.sh``.
The console shares the Launcher state/profile files with the classic menu,
non-interactive CLI and the live monitor, and renders with the same zero-
dependency terminal UI primitives used by the monitor.
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import queue
import random
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import launcher_ui as ui  # noqa: E402
import launcher_console_data as data  # noqa: E402
from launcher_monitor import MonitorController  # noqa: E402

try:  # pragma: no cover - only exists when the full console is installed
    from launcher_console_pages import RenderMixin
except ImportError:  # pragma: no cover
    class RenderMixin:  # type: ignore[no-redef]
        pass


HOME_ACTION_LABELS = {
    "start": "start",
    "replace": "restart",
    "stop": "stop",
    "restart": "restart",
    "chat": "open_chat",
    "monitor": "open_monitor",
}

UI_FIELD_SPECS: tuple[data.FieldSpec, ...] = (
    data.FieldSpec("__ui_language__", "field_language", "appearance", "choice", ("en", "zh")),
    data.FieldSpec("__ui_theme__", "field_theme", "appearance", "choice", tuple(ui.THEME_ORDER)),
    data.FieldSpec("__ui_thought_lines__", "field_thought_lines", "appearance", "int"),
    data.FieldSpec("__ui_monitor_interval__", "field_monitor_interval", "appearance", "choice", data.MONITOR_INTERVAL_OPTIONS),
    data.FieldSpec("__ui_auto_match__", "field_auto_match", "appearance", "toggle"),
    data.FieldSpec("__ui_auto_chat__", "field_auto_chat", "appearance", "toggle"),
)

SYSTEM_PATH_FIELD_SPECS: tuple[data.FieldSpec, ...] = (
    data.FieldSpec("__sys_runtime_root__", "sys_path_runtime_root", "system", "info"),
    data.FieldSpec("__sys_tools_dir__", "sys_path_tools", "system", "info"),
    data.FieldSpec("__sys_log_dir__", "sys_path_log_dir", "system", "dir"),
    data.FieldSpec("__sys_chat_save_dir__", "sys_path_chat_save", "system", "dir"),
    data.FieldSpec("__sys_state_file__", "sys_path_state_file", "system", "info"),
    data.FieldSpec("__sys_jit_cache_dir__", "sys_path_jit_cache", "system", "dir"),
    data.FieldSpec("__sys_kv_disk_cache_dir__", "sys_path_kv_disk_cache", "system", "dir"),
    data.FieldSpec("__sys_jit_meta_file__", "sys_path_jit_meta", "system", "info"),
    data.FieldSpec("__sys_ui_state__", "sys_path_ui_state", "system", "info"),
    data.FieldSpec("__sys_instance_file__", "sys_path_instance_file", "system", "info"),
)
SYSTEM_PATH_SPEC_BY_KEY = {spec.key: spec for spec in SYSTEM_PATH_FIELD_SPECS}


def instance_mode_summary(state: dict[str, str]) -> str:
    """Human-readable runtime policy summary for a saved launcher state."""
    mode = data.legacy_mode_label(state.get("MODE", ""))
    safety = str(state.get("SAFETY_DIAGNOSTICS", "0") or "0")
    graph = str(state.get("GRAPH_POLICY", "auto") or "auto")
    live = "on" if str(state.get("LIVE_METRICS", "1") or "1") != "0" else "off"
    if safety == "1":
        return "safety-diagnostics"
    if mode and not any(key in state for key in data.RUNTIME_POLICY_KEYS):
        return mode
    return f"graph={graph} live={live}"


@dataclass
class BrowserState:
    cwd: Path
    mode: str = "target"
    all_entries: list[Path] = field(default_factory=list)
    entries: list[Path] = field(default_factory=list)
    selected: int = 0
    scroll: int = 0
    filter: ui.TextBuffer = field(default_factory=ui.TextBuffer)
    filter_focus: bool = False
    error: str = ""


class ConsoleApp(RenderMixin):
    def __init__(
        self,
        *,
        root: Path,
        log_dir: Path,
        state_file: Path,
        profile_dir: Path,
        template_dir: Path,
        ui_state_path: Path,
        lang: str = "auto",
        theme: str = "",
        color_mode: str = "auto",
        page: str = "home",
        fps: float = 15.0,
        snapshot: bool = False,
    ):
        self.root = root.resolve()
        self.ui_state_path = ui_state_path
        self.color_mode = color_mode
        self.fps = max(2.0, min(60.0, fps))
        self.snapshot = snapshot

        self.ui_state = data.UiState.load(ui_state_path)
        det_lang = data.detect_default_lang()
        if lang in {"en", "zh"}:
            self.ui_state.lang = lang
        elif lang == "auto":
            # Persisted UI choice wins if the file already exists; otherwise
            # follow the environment locale.
            if not ui_state_path.is_file() and os.environ.get("LAUNCHER_UI_LANG") is None:
                self.ui_state.lang = det_lang
            elif os.environ.get("LAUNCHER_UI_LANG") in {"en", "zh"}:
                self.ui_state.lang = os.environ["LAUNCHER_UI_LANG"]
        if theme:
            self.ui_state.theme = theme
        self.lang = "zh" if self.ui_state.lang.startswith("zh") else "en"
        self.theme_name = self.ui_state.theme if self.ui_state.theme in ui.THEMES else ui.DEFAULT_THEME
        self.theme = ui.get_theme(self.theme_name)
        self.glyphs = ui.choose_glyphs()

        overrides = self.ui_state.path_overrides

        def effective_path(key: str, fallback: Path, env_name: str) -> Path:
            stored = overrides.get(key, "").strip()
            if stored:
                return Path(stored).expanduser()
            env_value = os.environ.get(env_name, "").strip()
            if env_value:
                return Path(env_value).expanduser()
            return fallback

        self.base_log_dir = effective_path("LOG_DIR", log_dir, "LOG_DIR")
        env_state = os.environ.get("STATE_FILE", "").strip()
        stored_state = overrides.get("STATE_FILE", "").strip()
        if stored_state:
            self.base_state_file = Path(stored_state).expanduser()
        elif overrides.get("LOG_DIR", "").strip():
            self.base_state_file = self.base_log_dir / "start-manager.state"
        elif env_state:
            self.base_state_file = Path(env_state).expanduser()
        else:
            self.base_state_file = state_file
        self.log_dir = self.base_log_dir
        self.state_file = self.base_state_file
        self.profile_dir = effective_path("PROFILE_DIR", profile_dir, "PROFILE_DIR")
        self.template_dir = effective_path("TEMPLATE_DIR", template_dir, "TEMPLATE_DIR")

        instance_meta = os.environ.get("LAUNCHER_INSTANCE_FILE", "").strip()
        self.instance_file = (
            Path(instance_meta).expanduser()
            if instance_meta
            else ui_state_path.with_name("launcher-instances.json")
        )
        self.instances = data.InstanceManager(
            root=self.root,
            base_log_dir=self.base_log_dir,
            base_state_file=self.base_state_file,
            meta_file=self.instance_file,
            profile_dir=self.profile_dir,
            template_dir=self.template_dir,
            ui_state=self.ui_state,
        )
        self._reconcile_instance_ports()
        self.active_instance_id = self.instances.active().id
        active_record = self.instances.active()
        self.log_dir = active_record.log_dir
        self.state_file = active_record.state_file
        self.config = self.instances.config_for(active_record)
        self.preset_store = data.PresetStore(ui_state_path=ui_state_path)
        self.controller = MonitorController(
            self.log_dir,
            self.state_file,
            interval=data.normalize_monitor_interval(self.ui_state.monitor_interval),
        )
        self._controller_started = False
        stored_jit = overrides.get("JIT_CACHE_DIR", "").strip()
        self.jit_cache = data.JitCacheManager(
            self.root,
            ui_state_path,
            cache_dir=Path(stored_jit).expanduser() if stored_jit else None,
        )
        self.update_manager = data.UpdateManager(self.root, channel=self.ui_state.update_channel)
        self.image_manager = data.RuntimeImageManager(self.root)
        self._image_lock = threading.Lock()
        self._image_state = "unknown"
        self._image_state_image = ""
        self._image_checked_at = 0.0
        self._image_checking = False
        self._image_check_key: tuple[str, str] | None = None
        self._image_prompt_pending = False
        self._image_prompted = False
        self._build_family = ""
        self._build_image = ""
        self._build_handled = True
        self.build_log_top: int | None = None
        self._update_handled = True
        self._update_was_checking = False
        self._update_check_auto = False
        self._update_prompt_pending: dict[str, Any] | None = None
        self._instance_cache_at = 0.0
        self._instance_cache: list[dict[str, Any]] = []
        self.cache_selected_sha: str | None = None
        self.cache_scroll = 0
        self.cache_message = ""
        self.instances_scroll = 0
        self.update_scroll = 0
        self._frame_views: list[Any] = []
        self.selected_route_name: str | None = None
        self._monitor_peak_cache: dict[tuple[str, str], tuple[int, float, float]] = {}
        self._monitor_live_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self.monitor_frozen = False
        self.monitor_scroll = 0

        open_alias = page if page in {"cache", "update"} else ""
        if open_alias:
            page = "system"
        self.page = page if page in self.page_order() or page == "instances" else "home"
        self.help_open = False
        self.help_scroll = 0
        self.modal: dict[str, Any] | None = None
        self._profile_guide_session: dict[str, Any] | None = None
        self._profile_guide_launching = False
        self.toasts: list[dict[str, Any]] = []
        self.t = 0.0
        self.spinner = self.glyphs.spinner[0]
        self.should_quit = False
        self.last_canvas: ui.Canvas | None = None
        self.last_geometry: dict[str, Any] = {}
        self.last_click_at = 0.0
        self.last_click_action: object = None
        self.last_click_xy = (-1, -1)
        self.pending_click_action: object = None
        self.scroll_drag: dict[str, Any] | None = None

        self._summary_cache: dict[str, tuple[float, data.ModelSummary]] = {}
        self._profiles_list_cache: tuple[Any, tuple[Any, ...], list[data.ProfileInfo]] | None = None
        self._profile_tree_cache: tuple[Any, str, str, list[data.ProfileEntry]] | None = None
        self._brief_cache: dict[str, tuple[float, tuple[bool, str, str, int]]] = {}
        self._launch_lock = threading.Lock()
        self._launch_handled = True
        self._launch_proc: subprocess.Popen[str] | None = None
        self._launch_cancel_event: threading.Event | None = None
        self._launch_file_baseline: dict[Path, int] = {}
        self._stop_lock = threading.Lock()
        self._stop_handled = True
        self.launch_info: dict[str, Any] = {
            "running": False,
            "done": False,
            "rc": None,
            "lines": deque(maxlen=600),
            "started": 0.0,
            "hidden": False,
            "cancelling": False,
            "cancelled": False,
        }
        self.launch_log_top: int | None = None
        self.stop_info: dict[str, Any] = {
            "running": False,
            "done": False,
            "ok": False,
            "message": "",
            "callback": None,
        }

        # Page state
        self.browsers: dict[str, BrowserState] = {}
        self.models_mode = "target"
        self.models_return_page: str | None = None
        self.profile_selected_path: str | None = None
        self.profile_scroll = 0
        self.profile_filter = ui.TextBuffer()
        self.profile_filter_focus = False
        self.profile_preview_scroll = 0
        self.profile_match_only = True
        self.profile_show_all = False
        self.profile_cwd = ""
        self.profile_tree_selected: str | None = None
        self.settings_cat = 0
        self.settings_field = 0
        self.settings_scroll = 0
        self.system_field = 0
        self.system_scroll = 0
        self.system_info_scroll = 0
        self._system_info_total = 0
        self._system_info_visible = 1
        self.benchmark_manager: data.BenchmarkRunner | None = None
        self.benchmark_selected: set[str] = set(data.BENCHMARK_DEFAULT_SCOPES)
        self.benchmark_scope = data.BENCHMARK_DEFAULT_SCOPE
        self._benchmark_handled = True
        self._benchmark_pending_result: dict[str, Any] | None = None
        self._benchmark_report_path = ""
        initial_max_seqs = max(1, self.config.get_int("MAX_NUM_SEQS", 1))
        self.benchmark_concurrency = (
            max(
                data.BENCHMARK_CONCURRENCY_MIN,
                min(
                    data.BENCHMARK_CONCURRENCY_MAX,
                    initial_max_seqs,
                ),
            )
            if initial_max_seqs >= data.BENCHMARK_CONCURRENCY_MIN
            else 1
        )
        self.benchmark_thinking = ""
        self.benchmark_temperature = data.BENCHMARK_TEMPERATURE_MIN
        self.system_cat = self.system_categories().index("paths")
        self.focus_pane = "content"
        self.fullscreen = False
        if open_alias:
            self.system_cat = self.system_categories().index(open_alias)
        self.gpus: list[data.GpuInfo] = []
        self.selected_gpus: list[int] = []
        self._gpu_stats_lock = threading.Lock()
        self._gpu_stats_thread: threading.Thread | None = None
        self._gpu_stats_result: list[data.GpuInfo] | None = None
        self._gpu_stats_checked_at = 0.0
        self.topo_message = ""
        self.topo_recommend_summary = ""
        self.topo_gpu_focus = 0
        self.home_focus = 0
        self.chat_slots: list[data.ChatSlot] = []
        self.chat_buffers: list[ui.TextBuffer] = []
        self.chat_focus = 0
        self.chat_editing = False
        self.chat_block_cursors: dict[int, int] = {}
        self.chat_prompt_pages: dict[int, tuple[tuple[int, ...], dict[int, list[str]]]] = {}
        self.chat_prompt_current: dict[int, list[str]] = {}
        self._chat_states: dict[str, dict[str, Any]] = {}
        self._save_chat_state()
        self._last_chat_settings = None

        self._init_runtime_state()
        self.ensure_chat_slots()
        self._init_browser("target")
        self._init_browser("draft")
        self._sync_profile_selection()
        if self.page == "chat":
            self.chat_editing = True
        self.refresh_views_snapshot()

    # -- basic text/UI helpers ------------------------------------------------

    def tr(self, key: str, **kwargs: Any) -> str:
        return data.translate(self.lang, key, **kwargs)

    @staticmethod
    def page_order() -> list[str]:
        return [
            "home",
            "models",
            "topology",
            "profiles",
            "settings",
            "monitor",
            "chat",
            "benchmark",
            "system",
        ]

    def toast(self, text: str, kind: str = "info", ttl: float = 3.6) -> None:
        now = time.monotonic()
        self.toasts = [item for item in self.toasts if item["expires"] > now]
        self.toasts.append({"text": text, "kind": kind, "expires": now + ttl, "created": now})
        self.toasts = self.toasts[-3:]

    def switch_page(self, page: str, *, preserve_focus: bool = False) -> None:
        open_alias = page if page in {"cache", "update"} else ""
        if open_alias:
            page = "system"
        if page not in self.page_order() and page != "instances":
            return
        if page != "models" and self.models_mode.startswith(("dir:", "file:")):
            # Leaving a picker returns future Models visits to the model browser.
            self.models_mode = "target"
            self.models_return_page = None
        self.page = page
        self.help_open = False
        self.fullscreen = False
        if not preserve_focus:
            self.focus_pane = "content"
        if page == "chat":
            self.ensure_chat_slots()
            self.chat_prompt_pages.clear()
            self.chat_prompt_current = {}
            if self.focus_pane == "content":
                self.chat_editing = True
                self._focus_chat_input(self.chat_focus)
            else:
                self.chat_editing = False
        elif page == "models":
            self._init_browser(self.models_mode)
        elif page == "profiles":
            self._sync_profile_selection()
        elif page == "settings":
            self._clamp_settings()
        elif page == "system":
            if open_alias:
                self.select_system_category(self.system_categories().index(open_alias))
            else:
                self._clamp_system()
        elif page == "monitor":
            self.monitor_scroll = 0
        elif page == "instances":
            self.instances_scroll = 0
            self._instance_cache_at = 0.0

    def toggle_lang(self) -> None:
        self.lang = "zh" if self.lang == "en" else "en"
        self.ui_state.lang = self.lang
        self.ui_state.save()
        self.toast(self.tr("language_switched"), "ok")

    def toggle_fullscreen(self) -> None:
        if self.page not in {"monitor", "chat"}:
            return
        self.fullscreen = not self.fullscreen
        self.help_open = False
        self.toast(
            self.tr("fullscreen_entered" if self.fullscreen else "fullscreen_exited"),
            "info",
            ttl=2.0,
        )

    def cycle_theme(self) -> None:
        order = ui.THEME_ORDER
        try:
            index = order.index(self.theme_name)
        except ValueError:
            index = 0
        self.theme_name = order[(index + 1) % len(order)]
        self.theme = ui.get_theme(self.theme_name)
        self.ui_state.theme = self.theme_name
        self.ui_state.save()
        self.toast(f"{self.tr('theme_switched')}: {self.theme_name}", "ok")

    # -- service / monitor views ---------------------------------------------

    def refresh_views_snapshot(self) -> None:
        try:
            self._frame_views = self.controller.views()
        except Exception:  # noqa: BLE001 - keep UI alive
            self._frame_views = []
        views = self._frame_views
        self._overlay_monitor_session_peaks(views)
        self._overlay_monitor_live_requests(views)
        if self.selected_route_name and not any(v.name == self.selected_route_name for v in views):
            self.selected_route_name = None
        if views and not self.selected_route_name:
            preferred = None
            state_last = self.config.state_raw.get("LAST_PID_FILE", "")
            for view in views:
                if view.pid and state_last and f"vllm-{view.name}.pid" in state_last:
                    preferred = view
                    break
            if preferred is None:
                for view in views:
                    if view.status in {"live", "log", "stats-off"}:
                        preferred = view
                        break
            if preferred is None:
                preferred = views[0]
            self.selected_route_name = preferred.name

    def _overlay_monitor_session_peaks(self, views: list[Any]) -> None:
        """Keep prefill/decode peaks for the whole service lifetime.

        MonitorController exposes peaks over its retained history window, which
        can fall back to the last 60 seconds. The console is long-lived, so it
        remembers the maximum observed for the current service PID and resets
        only when a new service replaces it.
        """
        cache = getattr(self, "_monitor_peak_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._monitor_peak_cache = cache
        scope = str(getattr(self, "active_instance_id", "") or "")
        for view in views:
            name = str(getattr(view, "name", "") or "")
            if not name:
                continue
            try:
                pid = int(getattr(view, "pid", 0) or 0)
            except (TypeError, ValueError):
                pid = 0
            prefill = max(
                0.0,
                float(getattr(view, "peak_prefill", 0.0) or 0.0),
                float(getattr(view, "raw_prefill", 0.0) or 0.0),
                float(getattr(view, "prefill", 0.0) or 0.0),
            )
            decode = max(
                0.0,
                float(getattr(view, "peak_decode", 0.0) or 0.0),
                float(getattr(view, "raw_decode", 0.0) or 0.0),
                float(getattr(view, "decode", 0.0) or 0.0),
            )
            for point in getattr(view, "history", None) or []:
                try:
                    prefill = max(prefill, float(getattr(point, "prefill", 0.0) or 0.0))
                    decode = max(decode, float(getattr(point, "decode", 0.0) or 0.0))
                except (TypeError, ValueError):
                    continue
            key = (scope, name)
            stored = cache.get(key)
            if stored is not None and stored[0] == pid:
                prefill = max(prefill, stored[1])
                decode = max(decode, stored[2])
            cache[key] = (pid, prefill, decode)
            try:
                view.peak_prefill = prefill
                view.peak_decode = decode
            except Exception:  # noqa: BLE001 - keep monitor rendering alive
                pass

    def _overlay_monitor_live_requests(self, views: list[Any]) -> None:
        """Attach live request rows for in-flight generations.

        Console chat streams carry exact token timing. Other active requests
        are inferred from the running gauge and accumulated throughput, since
        vLLM's Prometheus endpoint has no per-request live counters.
        """
        cache = getattr(self, "_monitor_live_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._monitor_live_cache = cache
        scope = str(getattr(self, "active_instance_id", "") or "")
        now_mono = time.monotonic()
        now_wall = time.time()
        try:
            chat_route = self.chat_route()
        except Exception:  # noqa: BLE001 - keep monitor rendering alive
            chat_route = None
        chat_route_name = getattr(chat_route, "name", None)
        chat_slots = [
            slot
            for slot in (getattr(self, "chat_slots", None) or [])
            if bool(getattr(slot, "streaming", False))
        ]
        for view in views:
            name = str(getattr(view, "name", "") or "")
            if not name:
                continue
            try:
                pid = int(getattr(view, "pid", 0) or 0)
            except (TypeError, ValueError):
                pid = 0
            local_slots = chat_slots if chat_route_name == name else []
            local_count = len(local_slots)
            try:
                active_total = max(
                    0,
                    int(round(float(getattr(view, "running", 0.0) or 0.0))),
                )
            except (TypeError, ValueError):
                active_total = 0
            active_total = max(active_total, local_count)
            per_active_decode = (
                max(0.0, float(getattr(view, "decode", 0.0) or 0.0))
                / max(1, active_total)
            )
            per_active_prefill = (
                max(0.0, float(getattr(view, "prefill", 0.0) or 0.0))
                / max(1, active_total)
            )
            live_rows: list[dict[str, Any]] = []
            for slot in local_slots:
                started = getattr(slot, "started_at", None)
                first_token = getattr(slot, "first_token_at", None)
                output = getattr(slot, "completion_tokens", None)
                if output is None:
                    output = int(getattr(slot, "chunks", 0) or 0)
                prompt = getattr(slot, "prompt_tokens", None)
                cached = getattr(slot, "cached_tokens", None)
                decode_rate = getattr(slot, "decode_rate", 0.0)
                prefill_rate = getattr(slot, "prefill_rate", None)
                if prefill_rate is None and per_active_prefill > 0:
                    prefill_rate = per_active_prefill
                ttft = getattr(slot, "ttft", None)
                took = (
                    max(0.0, now_wall - float(started))
                    if isinstance(started, (int, float))
                    else None
                )
                live_rows.append(
                    {
                        "label": (
                            time.strftime("%H:%M:%S", time.localtime(float(started)))
                            if isinstance(started, (int, float))
                            else time.strftime("%H:%M:%S", time.localtime(now_wall))
                        ),
                        "when": started if isinstance(started, (int, float)) else now_wall,
                        "finish": "generating" if first_token is not None else "prefill",
                        "count": 1,
                        "prompt_tokens": prompt,
                        "reused_tokens": cached,
                        "prefill_tok_s": prefill_rate,
                        "output_tokens": output,
                        "decode_tok_s": decode_rate,
                        "ttft_ms": (
                            float(ttft) * 1000.0
                            if isinstance(ttft, (int, float))
                            else None
                        ),
                        "took_s": took,
                    }
                )
            key = (scope, name)
            state = cache.get(key)
            if state is None or state.get("pid") != pid:
                state = {
                    "pid": pid,
                    "extra": 0,
                    "started": None,
                    "tokens": 0.0,
                    "last": now_mono,
                }
                cache[key] = state
            extra = max(0, active_total - local_count)
            if extra > 0:
                if int(state.get("extra", 0) or 0) <= 0 or state.get("started") is None:
                    state["started"] = now_wall
                    state["tokens"] = 0.0
                    state["last"] = now_mono
                else:
                    last = state.get("last", now_mono)
                    dt = max(0.0, min(2.0, now_mono - float(last or now_mono)))
                    share = extra / max(1, active_total)
                    decode_total = (
                        max(0.0, float(getattr(view, "decode", 0.0) or 0.0)) * share
                    )
                    state["tokens"] = (
                        float(state.get("tokens", 0.0) or 0.0) + decode_total * dt
                    )
                state["extra"] = extra
                state["last"] = now_mono
                avg_prompt = getattr(view, "avg_prompt", None)
                prompt_est = (
                    int(round(float(avg_prompt)))
                    if isinstance(avg_prompt, (int, float)) and avg_prompt > 0
                    else None
                )
                reused_est: int | None = None
                totals = getattr(view, "request_totals", None)
                if (
                    prompt_est is not None
                    and totals is not None
                    and getattr(totals, "prompt_tokens", 0)
                    and getattr(totals, "reused_tokens", 0) > 0
                ):
                    ratio = float(totals.reused_tokens) / float(totals.prompt_tokens)
                    reused_est = int(round(prompt_est * max(0.0, min(1.0, ratio))))
                started_wall = float(state.get("started") or now_wall)
                tokens_per = float(state.get("tokens", 0.0) or 0.0) / max(1, extra)
                status = (
                    "generating"
                    if per_active_decode > 0.01
                    else "prefill"
                )
                show_extra = min(extra, 16)
                for _index in range(show_extra):
                    live_rows.append(
                        {
                            "label": time.strftime(
                                "%H:%M:%S", time.localtime(started_wall)
                            ),
                            "when": started_wall,
                            "finish": status,
                            "count": 1,
                            "prompt_tokens": prompt_est,
                            "reused_tokens": reused_est,
                            "prefill_tok_s": (
                                per_active_prefill
                                if per_active_prefill > 0
                                else None
                            ),
                            "output_tokens": int(round(tokens_per)),
                            "decode_tok_s": (
                                per_active_decode
                                if per_active_decode > 0
                                else None
                            ),
                            "ttft_ms": None,
                            "took_s": max(0.0, now_wall - started_wall),
                        }
                    )
            else:
                state["extra"] = 0
                state["started"] = None
                state["tokens"] = 0.0
                state["last"] = now_mono
            try:
                view.live_requests = live_rows
            except Exception:  # noqa: BLE001 - keep monitor rendering alive
                pass

    def views(self) -> list[Any]:
        return list(self._frame_views)

    def active_route(self) -> Any | None:
        views = self.views()
        if not views:
            return None
        if self.selected_route_name:
            for view in views:
                if view.name == self.selected_route_name:
                    return view
        return views[0]

    def chat_route(self) -> Any | None:
        views = [v for v in self.views() if v.port or v.api_root]
        if not views:
            return None
        if self.selected_route_name:
            for view in views:
                if view.name == self.selected_route_name:
                    return view
        for view in views:
            if view.status in {"live", "log", "stats-off"}:
                return view
        return views[0]

    def running_routes(self) -> list[Any]:
        return self.views()

    def route_status_label(self, route: Any | None) -> tuple[str, str]:
        if route is None:
            return self.tr("service_stopped"), self.theme.muted
        status = getattr(route, "status", "")
        if status == "live":
            return self.tr("live"), self.theme.ok
        if status == "log":
            return self.tr("log_stream"), self.theme.info
        if status == "stats-off":
            return self.tr("metrics_off"), self.theme.warn
        if status == "starting":
            return self.tr("connecting"), self.theme.warn
        if status == "unreachable":
            return self.tr("unreachable"), self.theme.danger
        return status or self.tr("service_idle"), self.theme.muted

    def overall_speeds(self) -> tuple[float, float]:
        prefill = 0.0
        decode = 0.0
        for view in self.views():
            prefill += max(0.0, float(getattr(view, "prefill", 0.0) or 0.0))
            decode += max(0.0, float(getattr(view, "decode", 0.0) or 0.0))
        return prefill, decode

    # -- instances / cache / update -------------------------------------------

    def _save_chat_state(self) -> None:
        if not hasattr(self, "_chat_states"):
            return
        if not hasattr(self, "chat_slots"):
            return
        self._chat_states[self.active_instance_id] = {
            "slots": self.chat_slots,
            "buffers": self.chat_buffers,
            "focus": self.chat_focus,
            "editing": self.chat_editing,
            "block_cursors": dict(self.chat_block_cursors),
        }

    def _load_chat_state(self, ident: str) -> None:
        state = self._chat_states.get(ident)
        if state is None:
            self.chat_slots = []
            self.chat_buffers = []
            self.chat_focus = 0
            self.chat_editing = False
            self.chat_block_cursors = {}
        else:
            self.chat_slots = state["slots"]
            self.chat_buffers = state["buffers"]
            self.chat_focus = int(state.get("focus", 0))
            self.chat_editing = bool(state.get("editing", False))
            self.chat_block_cursors = dict(state.get("block_cursors") or {})
        self.ensure_chat_slots()
        self._save_chat_state()

    def all_chat_slots(self) -> list[data.ChatSlot]:
        out: list[data.ChatSlot] = []
        seen: set[int] = set()
        for state in self._chat_states.values():
            for slot in state.get("slots", []):
                if id(slot) not in seen:
                    seen.add(id(slot))
                    out.append(slot)
        for slot in self.chat_slots:
            if id(slot) not in seen:
                seen.add(id(slot))
                out.append(slot)
        return out

    def active_instance(self) -> data.InstanceRecord:
        return self.instances.get(self.active_instance_id) or self.instances.main()

    def instance_display_name(self, record: data.InstanceRecord) -> str:
        if record.is_main and record.name == "main":
            return self.tr("instances_main")
        return record.name

    def instance_infos(self, *, force: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not force and self._instance_cache and now - self._instance_cache_at < 1.0:
            return self._instance_cache
        launch_running = bool(self.launch_info.get("running"))
        launch_id = getattr(self, "_launch_instance_id", "")
        infos: list[dict[str, Any]] = []
        for record in self.instances.list():
            if record.id == self.active_instance_id:
                state = dict(self.instances.state_for(record))
                for key, value in self.config.values.items():
                    if not key.startswith("LAST_"):
                        state[key] = value
            else:
                state = self.instances.state_for(record)
            pid_file = self.instances.pid_file_for(record)
            pid = self.instances.pid_for(record)
            running = data.pid_is_running(pid)
            launching = bool(launch_running and launch_id == record.id)
            port = str(state.get("PORT") or "8000")
            gpus = data.normalize_device_list(state.get("GPU_DEVICES", ""))
            model = state.get("MODEL_DIR", "")
            served_name = state.get("SERVED_NAME", "") or (Path(model).name if model else "model")
            api_local = state.get("LAST_API_LOCAL", "") or f"http://127.0.0.1:{port}/v1"
            api_lan = state.get("LAST_API_LAN", "")
            if running or launching:
                cpu_pct, rss_mib = data.process_usage(pid_file)
            else:
                cpu_pct, rss_mib = 0.0, 0.0
            infos.append(
                {
                    "record": record,
                    "name": self.instance_display_name(record),
                    "state": state,
                    "pid_file": pid_file,
                    "pid": pid,
                    "running": running,
                    "launching": launching,
                    "gpus": gpus,
                    "port": port,
                    "scope": state.get("SERVICE_SCOPE", "local"),
                    "model_dir": model,
                    "model_name": Path(model).name if model else self.tr("model_missing"),
                    "served_name": served_name,
                    "profile": state.get("PROFILE", ""),
                    "family": state.get("MODEL_FAMILY", ""),
                    "quant": state.get("QUANTIZATION", ""),
                    "mode": instance_mode_summary(state),
                    "api_local": api_local,
                    "api_lan": api_lan,
                    "log_file": state.get("LAST_LOG_FILE", ""),
                    "rss_mib": rss_mib,
                    "cpu_pct": cpu_pct,
                }
            )
        self._instance_cache = infos
        self._instance_cache_at = now
        return infos

    def instance_info(self, ident: str) -> dict[str, Any] | None:
        for item in self.instance_infos(force=True):
            if item["record"].id == ident:
                return item
        return None

    def instance_reserved_gpus(self, *, exclude: str | None = None) -> set[int]:
        reserved: set[int] = set()
        for item in self.instance_infos(force=True):
            if item["record"].id == exclude:
                continue
            reserved.update(item["gpus"])
        return reserved

    def next_instance_port(self) -> int:
        used: set[int] = set()
        for item in self.instance_infos(force=True):
            try:
                used.add(int(item["port"]))
            except (TypeError, ValueError):
                pass
        for port in range(8000, 9000):
            if port not in used:
                return port
        return 8000

    def _reconcile_instance_ports(self) -> None:
        """Keep instance ports unique so instances never share an endpoint."""
        records = self.instances.list()
        if not records:
            return
        ports: dict[str, int | None] = {}
        running: dict[str, bool] = {}
        for record in records:
            state = self.instances.state_for(record)
            raw = str(state.get("PORT", "")).strip()
            try:
                port = int(raw)
                if not (1 <= port <= 65535):
                    port = None
            except (TypeError, ValueError):
                port = None
            ports[record.id] = port
            running[record.id] = self.instances.is_running(record)
        used: set[int] = set()
        assigned: dict[str, int] = {}

        def take_free() -> int:
            for candidate in range(8000, 9000):
                if candidate not in used:
                    return candidate
            for candidate in range(9000, 65536):
                if candidate not in used:
                    return candidate
            return 8000

        # Running instances keep their active endpoint first.
        for record in records:
            if not running[record.id]:
                continue
            port = ports[record.id]
            if port is None or port in used:
                port = take_free()
            assigned[record.id] = port
            used.add(port)
        for record in records:
            if record.id in assigned:
                continue
            port = ports[record.id]
            if port is None or port in used:
                port = take_free()
            assigned[record.id] = port
            used.add(port)
        for record in records:
            new_port = assigned[record.id]
            if ports[record.id] == new_port:
                continue
            if not record.state_file.parent.exists():
                continue
            config = self.instances.config_for(record)
            config.values["PORT"] = str(new_port)
            config.save_state()

    def monitor_sampling_interval(self) -> float:
        return data.normalize_monitor_interval(self.ui_state.monitor_interval)

    def set_monitor_interval(self, value: Any, *, save: bool = True) -> float:
        seconds = data.normalize_monitor_interval(value)
        self.ui_state.monitor_interval = seconds
        if save:
            self.ui_state.save()
        controller = getattr(self, "controller", None)
        if controller is not None:
            controller.interval = seconds
            controller.request_refresh()
        return seconds

    def _replace_controller(self) -> None:
        was_started = bool(self._controller_started)
        try:
            self.controller.stop()
        except Exception:  # noqa: BLE001
            pass
        self.controller = MonitorController(
            self.log_dir,
            self.state_file,
            interval=self.monitor_sampling_interval(),
        )
        if was_started:
            try:
                self.controller.start()
            except Exception:  # noqa: BLE001
                pass
        self._frame_views = []
        self.selected_route_name = None
        self.monitor_frozen = False

    def switch_instance(self, ident: str, *, open_page: bool = False) -> bool:
        record = self.instances.get(ident)
        if record is None:
            return False
        if ident != self.active_instance_id and self._profile_guide_transaction_active():
            self.toast(self.tr("profile_guide_switch_blocked"), "warn", ttl=4.5)
            return False
        if ident != self.active_instance_id:
            self.config.save_state()
            self._save_chat_state()
            self.active_instance_id = ident
            active = self.instances.set_active(ident)
            self.ui_state.save()
            self.log_dir = active.log_dir
            self.state_file = active.state_file
            self.config = self.instances.config_for(active)
            self.config.scan_profiles()
            self._apply_config_gpu_selection()
            self.profile_selected_path = None
            self._sync_profile_selection()
            self._replace_controller()
            self._load_chat_state(ident)
            self._instance_cache_at = 0.0
            self.refresh_views_snapshot()
            self.toast(self.tr("instances_switched", name=self.instance_display_name(active)), "ok")
        else:
            self.instances.set_active(ident)
        if open_page:
            self.switch_page("instances")
        return True

    def cycle_instance(self, delta: int) -> None:
        records = self.instances.list()
        if len(records) <= 1:
            return
        try:
            current = next(i for i, item in enumerate(records) if item.id == self.active_instance_id)
        except StopIteration:
            current = 0
        target = records[(current + delta) % len(records)]
        self.switch_instance(target.id)

    def _apply_config_gpu_selection(self) -> None:
        devices = data.normalize_device_list(self.config.get("GPU_DEVICES", ""))
        known = {gpu.index for gpu in self.gpus}
        for index in devices:
            if index not in known:
                self.gpus.append(data.GpuInfo(index, "GPU", compute_cap=""))
                known.add(index)
        self.selected_gpus = devices
        self._reset_force_on_pure_sm75(self.current_arch_policy(), notify=False)

    def current_arch_policy(self) -> data.ArchPolicy:
        return data.resolve_arch_policy(
            self.gpus,
            self.selected_gpus,
            force_sm75=str(self.config.get("FORCE_SM75_FEATURES", "0") or "0").strip() == "1",
        )

    def current_arch_mode(self) -> str:
        return self.current_arch_policy().arch_mode

    def is_setting_disabled(self, spec: data.FieldSpec) -> bool:
        return data.field_disabled_for_arch(spec.key, self.current_arch_mode())

    def _reset_force_on_pure_sm75(self, policy: data.ArchPolicy, *, notify: bool = True) -> None:
        if policy.gpu_arch_class != "sm75":
            return
        if str(self.config.get("FORCE_SM75_FEATURES", "0") or "0").strip() != "1":
            return
        self.config.values["FORCE_SM75_FEATURES"] = "0"
        self.config.save_state()
        if notify:
            self.toast(self.tr("arch_force_auto_reset"), "info", ttl=4.5)

    def toggle_force_sm75_features(self) -> None:
        policy = self.current_arch_policy()
        if policy.gpu_arch_class not in {"non_sm75", "unsupported_legacy", "unknown"}:
            self.toast(self.tr("arch_force_not_applicable"), "warn")
            return
        if str(self.config.get("FORCE_SM75_FEATURES", "0") or "0").strip() == "1":
            self.config.set("FORCE_SM75_FEATURES", "0", explicit=True)
            self.config.save_state()
            self.toast(self.tr("arch_force_off"), "info")
            return
        self.open_confirm_modal(
            self.tr("arch_force_confirm_title"),
            self.tr("arch_force_confirm_body"),
            self._enable_force_sm75_features,
            confirm_key="arch_force_confirm_ok",
            cancel_key="cancel",
            danger=True,
            default_cancel=True,
        )

    def _enable_force_sm75_features(self) -> None:
        self.config.set("FORCE_SM75_FEATURES", "1", explicit=True)
        self.config.save_state()
        self.toast(self.tr("arch_force_on"), "warn", ttl=4.5)

    def gpu_conflict(self) -> tuple[str, str] | None:
        selected = set(self.selected_gpus)
        if not selected:
            return None
        for item in self.instance_infos(force=True):
            if item["record"].id == self.active_instance_id:
                continue
            if not (item["running"] or item["launching"]):
                continue
            overlap = selected & set(item["gpus"])
            if overlap:
                return item["name"], data.format_devices(sorted(overlap))
        return None

    def instance_api_summary(self, info: dict[str, Any]) -> str:
        model = info.get("served_name") or info.get("model_name") or "model"
        return f"{model}  ·  {info.get('api_local') or self.tr('instances_no_api')}"

    def _refresh_cache_entries(self, *, force: bool = True) -> list[data.JitCacheEntry]:
        entries = self.jit_cache.refresh(force=force)
        if self.cache_selected_sha:
            if not any(entry.sha == self.cache_selected_sha for entry in entries):
                self.cache_selected_sha = entries[0].sha if entries else None
        elif entries:
            self.cache_selected_sha = entries[0].sha
        self.cache_scroll = max(0, min(max(0, len(entries) - 1), self.cache_scroll))
        return entries

    def selected_cache_entry(self) -> data.JitCacheEntry | None:
        entries = self._refresh_cache_entries(force=False)
        if not entries:
            return None
        for entry in entries:
            if entry.sha == self.cache_selected_sha:
                return entry
        return entries[0]

    # -- topology -------------------------------------------------------------

    def _init_runtime_state(self) -> None:
        self.refresh_gpus(save=False, initial=True)
        self.config.scan_profiles()
        self.topo_message = ""

    def refresh_gpus(self, *, save: bool = True, initial: bool = False) -> None:
        existing = data.normalize_device_list(self.config.get("GPU_DEVICES", ""))
        found = data.query_gpus()
        self._gpu_stats_checked_at = time.monotonic()
        if found:
            self.gpus = found
            valid_indices = {gpu.index for gpu in found}
            selected = [idx for idx in existing if idx in valid_indices]
        else:
            self.gpus = []
            valid_indices = set()
            selected = existing[:]
        if initial:
            if not selected and self.gpus:
                count = len(self.gpus)
                # Prefer a GPU count hinted by the best matching profile.
                try:
                    profiles = self.config.recommended_profiles(count)
                    for profile in profiles:
                        match = re.match(r"^(\d+)G", profile.topology_hint)
                        if match and 1 <= int(match.group(1)) <= count:
                            count = int(match.group(1))
                            break
                except Exception:  # noqa: BLE001
                    pass
                selected = [gpu.index for gpu in self.gpus[:count]]
            elif not selected and not self.gpus:
                # Keep configured devices visible even without nvidia-smi.
                selected = existing[:]
            if self.gpus and selected:
                by_index = {gpu.index: gpu for gpu in self.gpus}
                self.selected_gpus = [idx for idx in selected if idx in by_index]
            else:
                self.selected_gpus = selected
                if not self.gpus and selected:
                    self.gpus = [data.GpuInfo(idx, "GPU", compute_cap="") for idx in selected]
            self.reconcile_topology(save=False, initial=True)
        else:
            if not self.gpus and selected:
                self.gpus = [data.GpuInfo(idx, "GPU", compute_cap="") for idx in selected]
            self.selected_gpus = selected
            self.reconcile_topology(save=save)
            self.toast(self.tr("toast_gpus", count=len(self.selected_gpus)), "info")

    def _apply_gpu_stats(self, found: list[data.GpuInfo]) -> None:
        if not found:
            return
        fresh = {gpu.index: gpu for gpu in found}
        merged: list[data.GpuInfo] = []
        seen: set[int] = set()
        for gpu in self.gpus:
            seen.add(gpu.index)
            merged.append(fresh.get(gpu.index, gpu))
        for gpu in found:
            if gpu.index not in seen:
                merged.append(gpu)
        merged.sort(key=lambda gpu: gpu.index)
        self.gpus = merged

    def _collect_gpu_stats(self) -> None:
        try:
            found = data.query_gpus()
        except Exception:  # noqa: BLE001 - keep the console alive
            found = []
        with self._gpu_stats_lock:
            self._gpu_stats_result = found

    def _poll_gpu_stats(self) -> None:
        now = time.monotonic()
        with self._gpu_stats_lock:
            result = self._gpu_stats_result
            self._gpu_stats_result = None
            worker = self._gpu_stats_thread
            if worker is not None and not worker.is_alive():
                self._gpu_stats_thread = None
        if result:
            self._apply_gpu_stats(result)
            self._reset_force_on_pure_sm75(self.current_arch_policy(), notify=True)
        if self.snapshot or self.page not in {"topology", "instances"}:
            return
        if worker is not None and worker.is_alive():
            return
        if now - self._gpu_stats_checked_at < 1.5:
            return
        self._gpu_stats_checked_at = now
        worker = threading.Thread(
            target=self._collect_gpu_stats,
            name="launcher-console-gpu-stats",
            daemon=True,
        )
        with self._gpu_stats_lock:
            if self._gpu_stats_thread is not None and self._gpu_stats_thread.is_alive():
                return
            self._gpu_stats_thread = worker
        worker.start()

    def _topology_changed(self) -> None:
        self.config.save_state()

    def reconcile_topology(self, *, save: bool = True, initial: bool = False) -> None:
        count = len(self.selected_gpus)
        supports_dp = self.config.supports_dp()
        dp = self.config.get_int("DP_SIZE", 1)
        if not supports_dp:
            dp = 1
        if count <= 0:
            if self.config.get("GPU_DEVICES", "") != "":
                self.config.values["GPU_DEVICES"] = ""
                if save:
                    self._topology_changed()
            return
        if dp <= 0 or count % dp != 0:
            dp = 1
        tp = self.config.get_int("TP_SIZE", 0)
        pp = self.config.get_int("PP_SIZE", 0)
        if initial or tp <= 0 or pp <= 0 or dp * tp * pp != count:
            per = count // dp
            tp, pp = per, 1
        self.config.values["GPU_DEVICES"] = data.format_devices(self.selected_gpus)
        self.config.values["TP_SIZE"] = str(tp)
        self.config.values["PP_SIZE"] = str(pp)
        if supports_dp:
            self.config.values["DP_SIZE"] = str(dp)
        else:
            self.config.values.pop("DP_SIZE", None)
        self._reset_force_on_pure_sm75(self.current_arch_policy(), notify=not initial)
        self.topo_message = ""
        if save:
            self._topology_changed()

    def topology_summary(self) -> str:
        count = len(self.selected_gpus)
        if count <= 0:
            return self.tr("topology_need_gpu")
        dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        tp = self.config.get_int("TP_SIZE", 0)
        pp = self.config.get_int("PP_SIZE", 0)
        if dp <= 0 or tp <= 0 or pp <= 0 or dp * tp * pp != count:
            return self.tr("topology_invalid")
        policy = self.current_arch_policy()
        if policy.gpu_arch_class == "sm75":
            arch_key = "arch_summary_sm75"
        elif policy.gpu_arch_class == "unsupported_legacy":
            arch_key = "arch_summary_legacy"
        elif policy.mixed_arch:
            arch_key = "arch_summary_mixed"
        elif policy.gpu_arch_class == "unknown":
            arch_key = "arch_summary_unknown"
        elif policy.force_sm75:
            arch_key = "arch_summary_forced"
        else:
            arch_key = "arch_summary_compat"
        return f"{count} GPU · {data.layout_label(dp, tp, pp)} · {self.tr(arch_key)}"

    def topology_valid(self) -> bool:
        count = len(self.selected_gpus)
        if count <= 0:
            return False
        dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        tp = self.config.get_int("TP_SIZE", 0)
        pp = self.config.get_int("PP_SIZE", 0)
        return dp > 0 and tp > 0 and pp > 0 and dp * tp * pp == count

    def toggle_gpu(self, index: int) -> None:
        for pos, gpu in enumerate(self.gpus):
            if gpu.index == index:
                self.topo_gpu_focus = pos
                break
        if index in self.selected_gpus:
            self.selected_gpus.remove(index)
        else:
            self.selected_gpus.append(index)
            self.selected_gpus.sort()
        self.reconcile_topology(save=True)
        self.topo_recommend_summary = ""

    def move_topo_gpu_focus(self, delta: int) -> None:
        if not self.gpus:
            return
        self.topo_gpu_focus = max(0, min(len(self.gpus) - 1, self.topo_gpu_focus + delta))

    def toggle_focused_gpu(self) -> None:
        if not self.gpus:
            self.toast(self.tr("topology_no_gpu"), "warn")
            return
        self.topo_gpu_focus = max(0, min(len(self.gpus) - 1, self.topo_gpu_focus))
        self.toggle_gpu(self.gpus[self.topo_gpu_focus].index)

    def set_dp(self, dp: int) -> None:
        if not self.config.supports_dp():
            self.toast(self.tr("topology_dp_unsupported"), "warn")
            return
        count = len(self.selected_gpus)
        if count <= 0 or dp <= 0 or count % dp != 0:
            self.toast(self.tr("topology_invalid"), "warn")
            return
        current = self.config.get_int("DP_SIZE", 1)
        if (
            dp > 1
            and dp != current
            and not self.ui_state.dp_replica_notice_dismissed
        ):
            self.open_confirm_modal(
                self.tr("dp_replica_notice_title"),
                self.tr("dp_replica_notice_body"),
                lambda: self._apply_dp(dp),
                confirm_key="dp_replica_notice_continue",
                checkbox_label=self.tr("dp_replica_notice_dont_show"),
                on_confirm_checked=lambda checked: self._confirm_dp_replica_notice(dp, checked),
            )
            return
        self._apply_dp(dp)

    def _confirm_dp_replica_notice(self, dp: int, dont_show: bool) -> None:
        if dont_show:
            self.ui_state.dp_replica_notice_dismissed = True
            self.ui_state.save()
        self._apply_dp(dp)

    def _apply_dp(self, dp: int) -> None:
        count = len(self.selected_gpus)
        self.config.values["DP_SIZE"] = str(dp)
        per = count // dp
        layouts = data.valid_tp_pp_layouts(count, dp)
        tp = self.config.get_int("TP_SIZE", 0)
        pp = self.config.get_int("PP_SIZE", 0)
        if not layouts:
            self.reconcile_topology(save=True)
            return
        if (tp, pp) not in layouts:
            tp, pp = layouts[0]
        self.config.values["TP_SIZE"] = str(tp)
        self.config.values["PP_SIZE"] = str(pp)
        self.reconcile_topology(save=True)
        self.topo_recommend_summary = ""

    def cycle_dp(self) -> None:
        if not self.config.supports_dp():
            self.toast(self.tr("topology_dp_unsupported"), "warn")
            return
        options = data.valid_dp_sizes(len(self.selected_gpus))
        if not options:
            return
        current = self.config.get_int("DP_SIZE", 1)
        try:
            index = options.index(current)
        except ValueError:
            index = -1
        self.set_dp(options[(index + 1) % len(options)])

    def set_tp_pp(self, tp: int, pp: int) -> None:
        count = len(self.selected_gpus)
        dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        if count <= 0 or (tp, pp) not in data.valid_tp_pp_layouts(count, dp):
            self.toast(self.tr("topology_invalid"), "warn")
            return
        self.config.values["TP_SIZE"] = str(tp)
        self.config.values["PP_SIZE"] = str(pp)
        self.reconcile_topology(save=True)
        self.topo_recommend_summary = ""

    def cycle_tp_pp(self) -> None:
        count = len(self.selected_gpus)
        dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        options = data.valid_tp_pp_layouts(count, dp)
        if not options:
            return
        current = (self.config.get_int("TP_SIZE", 0), self.config.get_int("PP_SIZE", 0))
        try:
            index = options.index(current)
        except ValueError:
            index = -1
        tp, pp = options[(index + 1) % len(options)]
        self.set_tp_pp(tp, pp)

    def recommend_topology_order(self) -> None:
        if not self.selected_gpus:
            self.toast(self.tr("topology_need_gpu"), "warn")
            return
        dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        tp = self.config.get_int("TP_SIZE", 0)
        pp = self.config.get_int("PP_SIZE", 0)
        ordered, summary = data.recommend_topology(
            self.root,
            self.selected_gpus,
            tp,
            pp,
            dp,
            self.config.supports_dp(),
        )
        if ordered:
            new_order = data.normalize_device_list(ordered)
            if set(new_order) == set(self.selected_gpus):
                self.selected_gpus = new_order
                self.config.values["GPU_DEVICES"] = data.format_devices(new_order)
                self.config.save_state()
                self.topo_recommend_summary = summary
                self.toast(self.tr("toast_recommendation"), "ok")
                return
        self.topo_recommend_summary = summary
        self.toast(self.tr("toast_recommendation_failed"), "warn")

    def open_manual_gpu_modal(self) -> None:
        initial = self.config.get("GPU_DEVICES", "") or data.format_devices(self.selected_gpus)
        self.open_input_modal(
            self.tr("topology_manual"),
            "GPU_DEVICES (comma separated)",
            initial,
            on_confirm=self._apply_manual_gpu_modal,
            validator=self._validate_gpu_devices,
        )

    def _validate_gpu_devices(self, value: str) -> tuple[bool, str]:
        value = value.strip()
        if not value:
            return True, ""
        if not re.match(r"^\d+(?:\s*,\s*\d+)*$", value):
            return False, "Example: 0,1,2,3"
        return True, ",".join(str(x) for x in data.normalize_device_list(value))

    def _apply_manual_gpu_modal(self, value: str) -> None:
        indices = data.normalize_device_list(value)
        known = {gpu.index: gpu for gpu in self.gpus}
        added = [known.get(idx) or data.GpuInfo(idx, "GPU", compute_cap="") for idx in indices]
        extras = [gpu for gpu in self.gpus if gpu.index not in set(indices)]
        self.gpus = sorted(added + extras, key=lambda gpu: gpu.index)
        self.selected_gpus = indices
        self.reconcile_topology(save=True)
        self.toast(self.tr("topology_applied", layout=self.topology_summary()), "ok")

    # -- model browser --------------------------------------------------------

    def _browser_default_root(self, mode: str) -> tuple[Path, Path | None]:
        if mode.startswith(("dir:", "file:")):
            file_mode = mode.startswith("file:")
            key = mode.split(":", 1)[1]
            current = self.picker_current_path(key)
            if current:
                path = Path(current).expanduser()
                if file_mode and path.is_file():
                    return path.parent, path
                if path.is_dir():
                    return (path, None) if file_mode else (path.parent, path)
                probe = path if path.is_dir() else path.parent
                while probe != probe.parent and not probe.is_dir():
                    probe = probe.parent
                if probe.is_dir():
                    return probe, None
            history = self.log_dir / f"{'file' if file_mode else 'dir'}-{key}-history"
            if history.is_file():
                try:
                    for line in history.read_text(encoding="utf-8", errors="replace").splitlines():
                        candidate = line.strip()
                        path = Path(candidate).expanduser() if candidate else None
                        if path is None:
                            continue
                        if path.is_dir():
                            return path, None
                        if file_mode and path.is_file():
                            return path.parent, None
                except OSError:
                    pass
            if Path("/mnt").is_dir():
                return Path("/mnt"), None
            return Path.home(), None
        current = self.config.get("SPECULATIVE_MODEL" if mode == "draft" else "MODEL_DIR", "")
        if current and Path(current).expanduser().is_dir():
            path = Path(current).expanduser()
            return path.parent, path
        history = self.log_dir / f"model-{mode}-history"
        if history.is_file():
            try:
                for line in history.read_text(encoding="utf-8", errors="replace").splitlines():
                    candidate = line.strip()
                    if candidate and Path(candidate).expanduser().is_dir():
                        path = Path(candidate).expanduser()
                        return path.parent, path
            except OSError:
                pass
        candidates = [
            Path.home() / "models",
            self.root / "models",
            self.root.parent / "models",
            Path.home() / "workspace" / "models",
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate, None
        return Path.home(), None

    def _init_browser(self, mode: str, *, force: bool = False) -> BrowserState:
        if mode in self.browsers and not force:
            return self.browsers[mode]
        root, select = self._browser_default_root(mode)
        if not root.exists():
            root = Path.home() if Path.home().exists() else Path("/")
        state = BrowserState(cwd=root, mode=mode)
        self.browsers[mode] = state
        self._refresh_browser(mode)
        if select is not None:
            try:
                index = state.entries.index(select)
            except ValueError:
                index = -1
            if index >= 0:
                state.selected = index
        return state

    def browser(self, mode: str | None = None) -> BrowserState:
        mode = mode or self.models_mode
        if mode not in self.browsers:
            return self._init_browser(mode)
        return self.browsers[mode]

    def _refresh_browser(self, mode: str | None = None) -> None:
        state = self.browser(mode)
        file_mode = state.mode.startswith("file:")
        directories: list[Path] = []
        files: list[Path] = []
        try:
            if state.cwd.is_dir():
                with os.scandir(state.cwd) as entries:
                    for entry in entries:
                        if entry.name.startswith("."):
                            continue
                        try:
                            if entry.is_dir():
                                directories.append(Path(entry.path))
                            elif file_mode and entry.is_file():
                                files.append(Path(entry.path))
                        except OSError:
                            continue
                state.error = ""
            else:
                state.error = self.tr("model_scan_failed")
        except OSError as exc:
                state.error = f"{self.tr('model_scan_failed')}: {exc}"
        directories.sort(key=lambda path: path.name.lower())
        files.sort(key=lambda path: path.name.lower())
        all_entries = [*directories, *files] if file_mode else directories
        state.all_entries = all_entries
        needle = state.filter.text.strip().lower()
        if needle:
            state.entries = [path for path in all_entries if needle in path.name.lower()]
        else:
            state.entries = list(all_entries)
        if state.entries:
            state.selected = max(0, min(state.selected, len(state.entries) - 1))
        else:
            state.selected = 0
            state.scroll = 0

    def browser_cd(self, mode: str | None, path: str | Path) -> None:
        state = self.browser(mode)
        target = Path(path).expanduser()
        try:
            target = target.resolve()
        except OSError:
            pass
        if not target.is_dir():
            self.toast(self.tr("model_scan_failed"), "warn")
            return
        state.cwd = target
        state.selected = 0
        state.scroll = 0
        state.filter.clear()
        state.filter_focus = False
        self._refresh_browser(mode)

    def browser_parent(self, mode: str | None = None) -> None:
        state = self.browser(mode)
        parent = state.cwd.parent
        if parent != state.cwd:
            self.browser_cd(mode, parent)

    def browser_cd_default(self, mode: str | None = None) -> None:
        state = self.browser(mode)
        root, _ = self._browser_default_root(mode or state.mode)
        self.browser_cd(mode, root)

    def browser_model_folder(self, mode: str | None = None) -> Path | None:
        state = self.browser(mode)
        if state.entries:
            selected = _safe_entry(state)
            if selected is not None:
                summary = self.model_summary(selected)
                if summary.looks_like_model:
                    return selected
        summary = self.model_summary(state.cwd)
        if summary.looks_like_model:
            return state.cwd
        return None

    def browser_use(self, mode: str | None = None, *, from_selection: bool = True) -> None:
        mode = mode or self.models_mode
        state = self.browser(mode)
        if mode.startswith("file:"):
            selected = _safe_entry(state) if from_selection else None
            if selected is not None and selected.is_file():
                self.use_file_path(str(selected), mode.split(":", 1)[1])
            else:
                self.toast(self.tr("file_choose"), "info")
            return
        if mode.startswith("dir:"):
            self.use_dir_path(str(state.cwd), mode.split(":", 1)[1])
            return
        chosen: Path | None = None
        if from_selection and state.entries:
            selected = _safe_entry(state)
            if selected is not None and self.model_summary(selected).looks_like_model:
                chosen = selected
        if chosen is None:
            summary = self.model_summary(state.cwd)
            if summary.looks_like_model:
                chosen = state.cwd
        if chosen is None:
            self.toast(self.tr("no_models_here"), "warn")
            return
        self.use_model_path(str(chosen), draft=(mode == "draft"))
        if self.models_return_page:
            target_page = self.models_return_page
            self.models_return_page = None
            self.switch_page(target_page)

    def use_model_path(self, path: str, *, draft: bool = False) -> None:
        self.config.set_model(path, draft=draft)
        self.config.save_state()
        self.ui_state.save()
        state = self.browser("draft" if draft else "target")
        chosen = Path(path).expanduser()
        state.cwd = chosen.parent if chosen.parent.is_dir() else chosen
        state.filter.clear()
        state.filter_focus = False
        state.selected = 0
        self._refresh_browser(state.mode)
        try:
            index = state.entries.index(chosen)
        except ValueError:
            index = -1
        if index >= 0:
            state.selected = index
        name = chosen.name
        if draft:
            self.toast(self.tr("draft_selected", name=name), "ok")
        else:
            self.toast(self.tr("model_selected", name=name), "ok")
            if self.ui_state.auto_match_profile:
                info = self.config.current_profile_info()
                if info and info.relative:
                    self.toast(self.tr("profile_auto_applied", name=info.relative), "info")
        self._sync_profile_selection()
        self.ensure_chat_slots()

    def browser_enter_selected(self, mode: str | None = None) -> None:
        state = self.browser(mode)
        selected = _safe_entry(state)
        if selected is None:
            return
        if state.mode.startswith(("dir:", "file:")):
            if state.mode.startswith("file:") and selected.is_file():
                self.use_file_path(str(selected), state.mode.split(":", 1)[1])
                return
            self.browser_cd(state.mode, selected)
            return
        summary = self.model_summary(selected)
        if summary.looks_like_model:
            self.use_model_path(str(selected), draft=(state.mode == "draft"))
        else:
            self.browser_cd(state.mode, selected)

    def browser_recent_dirs(self, mode: str) -> list[Path]:
        candidates: list[str] = []
        file_mode = mode.startswith("file:")
        if mode.startswith(("dir:", "file:")):
            key = mode.split(":", 1)[1]
            history = self.log_dir / f"{'file' if file_mode else 'dir'}-{key}-history"
        else:
            ui_recent = self.ui_state.recent_draft_dirs if mode == "draft" else self.ui_state.recent_target_dirs
            candidates.extend(ui_recent)
            history = self.log_dir / f"model-{mode}-history"
        if history.is_file():
            try:
                candidates.extend(
                    line.strip()
                    for line in history.read_text(encoding="utf-8", errors="replace").splitlines()
                    if line.strip()
                )
            except OSError:
                pass
        out: list[Path] = []
        seen: set[str] = set()
        for item in candidates:
            path = Path(item).expanduser()
            if not (path.is_dir() or (file_mode and path.is_file())):
                continue
            key = str(path)
            if key in seen:
                continue
            seen.add(key)
            out.append(path)
        return out[:20]

    def open_dir_browser_for_spec(self, spec: data.FieldSpec) -> None:
        mode = f"dir:{spec.key}"
        self.models_mode = mode
        self.models_return_page = self.page
        state = self._init_browser(mode, force=True)
        current_text = self.picker_current_path(spec.key)
        if current_text:
            current_path = Path(current_text).expanduser()
            if current_path.is_dir():
                try:
                    state.selected = state.entries.index(current_path)
                except ValueError:
                    pass
        self.switch_page("models")

    def open_file_browser_for_spec(self, spec: data.FieldSpec) -> None:
        mode = f"file:{spec.key}"
        self.models_mode = mode
        self.models_return_page = self.page
        state = self._init_browser(mode, force=True)
        current_text = self.picker_current_path(spec.key)
        if current_text:
            current_path = Path(current_text).expanduser()
            if current_path.is_file():
                try:
                    state.selected = state.entries.index(current_path)
                except ValueError:
                    try:
                        resolved = current_path.resolve()
                        state.selected = next(
                            idx for idx, path in enumerate(state.entries) if path.resolve() == resolved
                        )
                    except (OSError, StopIteration):
                        pass
        self.switch_page("models")

    def use_dir_path(self, path: str, key: str, *, create: bool = False) -> None:
        target = Path(path).expanduser()
        if create and not target.exists():
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
        if not target.is_dir():
            self.toast(self.tr("model_scan_failed"), "warn")
            return
        resolved = str(target.resolve())
        if key == "__sys_log_dir__":
            self.apply_log_directory(resolved)
        elif key == "__sys_chat_save_dir__":
            self.ui_state.path_overrides["CHAT_SAVE_DIR"] = resolved
            self.ui_state.save()
        elif key == "__sys_jit_cache_dir__":
            self.apply_jit_cache_directory(resolved)
        elif key == "__sys_kv_disk_cache_dir__":
            self.apply_config_value("KV_DISK_CACHE_DIR", resolved, explicit=True)
        else:
            self.apply_config_value(key, resolved, explicit=True)
        try:
            history = self.log_dir / f"dir-{key}-history"
            history.parent.mkdir(parents=True, exist_ok=True)
            existing = history.read_text(encoding="utf-8", errors="replace").splitlines() if history.is_file() else []
            entries = [resolved] + [item for item in existing if item != resolved]
            history.write_text("\n".join(entries[:20]) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.toast(self.tr("dir_chosen", path=resolved), "ok", ttl=4.0)
        if self.models_return_page:
            target_page = self.models_return_page
            self.models_return_page = None
            self.switch_page(target_page)

    def use_file_path(self, path: str, key: str) -> None:
        target = Path(path).expanduser()
        if not target.is_file():
            self.toast(self.tr("file_not_found", path=target), "warn")
            return
        resolved = str(target.resolve())
        self.apply_config_value(key, resolved, explicit=True)
        try:
            history = self.log_dir / f"file-{key}-history"
            history.parent.mkdir(parents=True, exist_ok=True)
            existing = history.read_text(encoding="utf-8", errors="replace").splitlines() if history.is_file() else []
            entries = [resolved] + [item for item in existing if item != resolved]
            history.write_text("\n".join(entries[:20]) + "\n", encoding="utf-8")
        except OSError:
            pass
        self.toast(self.tr("file_chosen", path=resolved), "ok", ttl=4.0)
        if self.models_return_page:
            target_page = self.models_return_page
            self.models_return_page = None
            self.switch_page(target_page)

    def open_manual_dir_modal(self, mode: str) -> None:
        key = mode.split(":", 1)[1]
        spec = self.field_spec_for_key(key)
        label = self.field_label(spec) if spec is not None else key
        state = self.browser(mode)
        initial = self.picker_current_path(key) or str(state.cwd)

        def confirm(value: str) -> None:
            value = value.strip()
            if not value:
                return
            self.use_dir_path(value, key, create=True)

        self.open_input_modal(self.tr("dir_choose"), label, initial, confirm)

    def open_manual_file_modal(self, mode: str) -> None:
        key = mode.split(":", 1)[1]
        spec = self.field_spec_for_key(key)
        label = self.field_label(spec) if spec is not None else key
        state = self.browser(mode)
        initial = self.picker_current_path(key) or str(state.cwd)

        def validate(value: str) -> tuple[bool, str]:
            text = value.strip()
            if not text:
                return False, self.tr("file_path_required")
            path = Path(text).expanduser()
            if not path.is_file():
                return False, self.tr("file_not_found", path=path)
            return True, text

        def confirm(value: str) -> None:
            self.use_file_path(value.strip(), key)

        self.open_input_modal(self.tr("file_choose"), label, initial, confirm, validator=validate)

    def open_recent_dirs_modal(self, mode: str) -> None:
        dirs = self.browser_recent_dirs(mode)
        if not dirs:
            self.toast(self.tr("no_matches"), "info")
            return
        items = [(str(path), path.name, str(path)) for path in dirs]

        def choose(value: str) -> None:
            path = Path(value)
            state = self.browser(mode)
            if mode.startswith("file:") and path.is_file():
                self.use_file_path(str(path), mode.split(":", 1)[1])
                return
            if mode.startswith("dir:"):
                self.browser_cd(mode, path)
                return
            if self.model_summary(path).looks_like_model:
                self.use_model_path(str(path), draft=(mode == "draft"))
                if self.models_return_page:
                    target_page = self.models_return_page
                    self.models_return_page = None
                    self.switch_page(target_page)
            else:
                self.browser_cd(mode, path)

        self.open_choice_modal(self.tr("recent"), items, choose, subtitle=self.tr("recent"))

    def open_manual_model_modal(self, mode: str) -> None:
        state = self.browser(mode)
        initial = self.config.get("SPECULATIVE_MODEL" if mode == "draft" else "MODEL_DIR", "") or str(state.cwd)

        def confirm(value: str) -> None:
            value = value.strip()
            if not value:
                return
            path = Path(value).expanduser()
            if not path.is_dir():
                self.toast(self.tr("model_scan_failed"), "warn")
                return
            if self.model_summary(path).looks_like_model:
                self.use_model_path(str(path), draft=(mode == "draft"))
            else:
                self.browser_cd(mode, path)

        self.open_input_modal(self.tr("model_manual"), self.tr("model_path"), initial, confirm)

    def model_summary(self, path: str | Path) -> data.ModelSummary:
        key = str(path)
        directory = Path(path)
        mtime = 0.0
        try:
            mtime = directory.stat().st_mtime
        except OSError:
            pass
        cached = self._summary_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        summary = data.read_model_summary(directory)
        self._summary_cache[key] = (mtime, summary)
        return summary

    def model_brief(self, path: Path) -> tuple[bool, str, str, int]:
        key = str(path)
        mtime = 0.0
        try:
            mtime = path.stat().st_mtime
        except OSError:
            pass
        cached = self._brief_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        config_file = path / "config.json"
        has_config = config_file.is_file()
        family = ""
        quant = ""
        gguf = 0
        if has_config:
            summary = self.model_summary(path)
            family = summary.family
            quant = summary.quant
            gguf = len(summary.gguf_files)
        else:
            try:
                with os.scandir(path) as entries:
                    for entry in entries:
                        if entry.is_file() and entry.name.lower().endswith(".gguf"):
                            gguf += 1
            except OSError:
                pass
        brief = (has_config, family, quant, gguf)
        self._brief_cache[key] = (mtime, brief)
        return brief

    def _browser_text(self, text: str) -> None:
        state = self.browser()
        if not state.filter_focus:
            return
        state.filter.insert(text)
        state.selected = 0
        state.scroll = 0
        self._refresh_browser(state.mode)

    def _browser_key(self, event: ui.KeyEvent) -> bool:
        state = self.browser()
        key = event.key
        if state.filter_focus:
            if key == "esc":
                state.filter_focus = False
                return True
            if key == "enter":
                state.filter_focus = False
                return True
            if key == "backspace":
                state.filter.backspace()
                state.selected = 0
                self._refresh_browser(state.mode)
                return True
            if key == "delete":
                state.filter.delete()
                self._refresh_browser(state.mode)
                return True
            if key == "left":
                state.filter.move_left()
                return True
            if key == "right":
                state.filter.move_right()
                return True
            if key == "home":
                state.filter.home()
                return True
            if key == "end":
                state.filter.end()
                return True
            if key == "ctrl-u":
                state.filter.clear()
                self._refresh_browser(state.mode)
                return True
            if key == "up":
                self._browser_move(state, -1)
                return True
            if key == "down":
                self._browser_move(state, 1)
                return True
            return True
        if key == "up":
            self._browser_move(state, -1)
            return True
        if key == "down":
            self._browser_move(state, 1)
            return True
        if key == "pgup":
            self._browser_move(state, -8)
            return True
        if key == "pgdn":
            self._browser_move(state, 8)
            return True
        if key == "home":
            state.selected = 0
            return True
        if key == "end":
            state.selected = max(0, len(state.entries) - 1)
            return True
        if key == "enter":
            self.browser_enter_selected()
            return True
        if key in {"backspace", "left"}:
            if key == "left" or event.mods:
                self.browser_parent()
                return True
            self.browser_parent()
            return True
        if key == "right":
            selected = _safe_entry(state)
            if selected is not None:
                if state.mode.startswith("file:") and selected.is_file():
                    self.use_file_path(str(selected), state.mode.split(":", 1)[1])
                else:
                    self.browser_cd(state.mode, selected)
            return True
        if key == "esc":
            if state.mode.startswith(("dir:", "file:")) and self.models_return_page:
                target_page = self.models_return_page
                self.models_return_page = None
                self.switch_page(target_page)
            else:
                self.models_return_page = None
                if not state.mode.startswith(("dir:", "file:")):
                    self.focus_pane = "nav"
            return True
        return False

    def _browser_move(self, state: BrowserState, delta: int) -> None:
        if not state.entries:
            return
        state.selected = max(0, min(len(state.entries) - 1, state.selected + delta))

    # -- profile browser ------------------------------------------------------

    def _profile_root(self) -> Path:
        return Path(self.config.profile_dir or self.profile_dir).expanduser()

    def _resolve_profile_dir(self, relative: str) -> str | None:
        raw = str(relative).replace("\\", "/").strip("/")
        parts = [part for part in raw.split("/") if part and part != "."]
        if not parts:
            return ""
        if any(part == ".." for part in parts):
            return None
        if not self._profile_root().joinpath(*parts).is_dir():
            return None
        return "/".join(parts)

    def _clamp_profile_cwd(self) -> str:
        resolved = self._resolve_profile_dir(self.profile_cwd)
        self.profile_cwd = resolved if resolved is not None else ""
        return self.profile_cwd

    def profile_tree_entries(self) -> list[data.ProfileEntry]:
        cwd = self._clamp_profile_cwd()
        root = self._profile_root()
        root_text = str(root)
        profiles = self.profiles_list()
        cached = self._profile_tree_cache
        if (
            cached is not None
            and cached[0] is profiles
            and cached[1] == root_text
            and cached[2] == cwd
        ):
            return cached[3]
        entries = data.profile_entries(root, profiles, cwd)
        self._profile_tree_cache = (profiles, root_text, cwd, entries)
        return entries

    def selected_profile_entry(self) -> data.ProfileEntry | None:
        entries = self.profile_tree_entries()
        if not entries:
            return None
        for entry in entries:
            if entry.key == self.profile_tree_selected:
                return entry
        return entries[0]

    def _profile_filter_changed(self) -> None:
        if not self.profile_show_all:
            self.profile_cwd = ""
            self.profile_tree_selected = None
            self.profile_scroll = 0
        self._sync_profile_selection()

    def profiles_list(self) -> list[data.ProfileInfo]:
        profiles = self.config.profiles
        gpu_count = len(self.selected_gpus)
        needle = self.profile_filter.text.strip().lower()
        key = (
            self.config.get("MODEL_FAMILY", ""),
            self.config.get("QUANTIZATION", ""),
            self.config.get("MODEL_DIR", ""),
            gpu_count,
            self.profile_match_only,
            needle,
        )
        cached = self._profiles_list_cache
        if cached is not None and cached[0] is profiles and cached[1] == key:
            return cached[2]
        family = self.config.get("MODEL_FAMILY", "")
        quant = self.config.get("QUANTIZATION", "")
        if not family:
            model_dir = self.config.get("MODEL_DIR", "")
            if model_dir and Path(model_dir).is_dir():
                family = data.detect_model_family(model_dir)
                quant = quant or data.detect_quantization(model_dir, family)
        if self.profile_match_only and family:
            filtered = [p for p in profiles if not p.family or p.family == family]
            if not filtered:
                filtered = profiles
        else:
            filtered = profiles
        if needle:
            filtered = [
                p
                for p in filtered
                if needle in p.relative.lower()
                or needle in p.family.lower()
                or needle in p.quant.lower()
                or needle in p.speculative.lower()
            ]
        ranked = data.ranked_profiles(filtered, family, quant, gpu_count)
        self._profiles_list_cache = (profiles, key, ranked)
        return ranked

    def _sync_profile_selection(self) -> None:
        if self.profile_show_all:
            self.profile_tree_selected = None
            profiles = self.profiles_list()
            if not profiles:
                self.profile_selected_path = None
                self.profile_scroll = 0
                return
            paths = [str(p.path) for p in profiles]
            if self.config.profile in [p.relative for p in profiles]:
                current = next(p for p in profiles if p.relative == self.config.profile)
                if self.profile_selected_path is None:
                    self.profile_selected_path = str(current.path)
            if self.profile_selected_path not in paths:
                self.profile_selected_path = str(profiles[0].path)
                self.profile_preview_scroll = 0
            return
        entries = self.profile_tree_entries()
        if not entries and self.profile_cwd and self.profiles_list():
            self.profile_cwd = ""
            self.profile_tree_selected = None
            entries = self.profile_tree_entries()
        if not entries:
            self.profile_tree_selected = None
            self.profile_selected_path = None
            self.profile_scroll = 0
            return
        keys = [entry.key for entry in entries]
        if self.profile_tree_selected not in keys:
            preferred = None
            if self.config.profile:
                for entry in entries:
                    if entry.profile is not None and entry.profile.relative == self.config.profile:
                        preferred = entry.key
                        break
            self.profile_tree_selected = preferred or entries[0].key
            self.profile_preview_scroll = 0
        selected = next(entry for entry in entries if entry.key == self.profile_tree_selected)
        self.profile_selected_path = str(selected.profile.path) if selected.profile is not None else None

    def selected_profile(self) -> data.ProfileInfo | None:
        if self.profile_show_all:
            profiles = self.profiles_list()
            for profile in profiles:
                if str(profile.path) == self.profile_selected_path:
                    return profile
            return profiles[0] if profiles else None
        entry = self.selected_profile_entry()
        return entry.profile if entry is not None else None

    def _profile_move(self, delta: int) -> None:
        if self.profile_show_all:
            profiles = self.profiles_list()
            if not profiles:
                return
            current_path = self.profile_selected_path
            index = 0
            for idx, profile in enumerate(profiles):
                if str(profile.path) == current_path:
                    index = idx
                    break
            index = max(0, min(len(profiles) - 1, index + delta))
            self.profile_selected_path = str(profiles[index].path)
            self.profile_preview_scroll = 0
            return
        entries = self.profile_tree_entries()
        if not entries:
            return
        index = next((idx for idx, entry in enumerate(entries) if entry.key == self.profile_tree_selected), 0)
        index = max(0, min(len(entries) - 1, index + delta))
        entry = entries[index]
        self.profile_tree_selected = entry.key
        self.profile_selected_path = str(entry.profile.path) if entry.profile is not None else None
        self.profile_preview_scroll = 0

    def _profile_select_edge(self, *, first: bool) -> None:
        if self.profile_show_all:
            profiles = self.profiles_list()
            if profiles:
                self.profile_selected_path = str((profiles[0] if first else profiles[-1]).path)
                self.profile_preview_scroll = 0
            return
        entries = self.profile_tree_entries()
        if not entries:
            return
        entry = entries[0] if first else entries[-1]
        self.profile_tree_selected = entry.key
        self.profile_selected_path = str(entry.profile.path) if entry.profile is not None else None
        self.profile_preview_scroll = 0

    def profile_cd(self, relative: str) -> None:
        target = self._resolve_profile_dir(relative)
        if target is None:
            return
        old = self.profile_cwd
        self.profile_cwd = target
        self.profile_tree_selected = None
        self.profile_selected_path = None
        self.profile_scroll = 0
        self.profile_preview_scroll = 0
        self._sync_profile_selection()
        if old and old != target and (not target or old.startswith(target + "/")):
            remainder = old if not target else old[len(target) + 1 :]
            child = remainder.split("/", 1)[0]
            child_rel = f"{target}/{child}" if target else child
            if any(entry.key == f"dir:{child_rel}" for entry in self.profile_tree_entries()):
                self.profile_tree_selected = f"dir:{child_rel}"
                self.profile_selected_path = None
                self.profile_scroll = 0
                self.profile_preview_scroll = 0

    def profile_parent(self) -> None:
        if self.profile_show_all or not self.profile_cwd:
            return
        self.profile_cd(self.profile_cwd.rsplit("/", 1)[0] if "/" in self.profile_cwd else "")

    def profile_root(self) -> None:
        if not self.profile_show_all:
            self.profile_cd("")

    def profile_enter_selected(self) -> None:
        if self.profile_show_all:
            self.apply_selected_profile()
            return
        entry = self.selected_profile_entry()
        if entry is None:
            return
        if entry.kind == "dir":
            self.profile_cd(entry.relative)
        else:
            self.apply_selected_profile()

    def toggle_profile_show_all(self) -> None:
        self.profile_show_all = not self.profile_show_all
        self.profile_tree_selected = None
        self.profile_cwd = ""
        self.profile_scroll = 0
        self.profile_preview_scroll = 0
        if self.profile_show_all:
            # "Show all" flattens the browser into all profiles, not only the
            # family matched to the current model. M can still re-enable it.
            self.profile_match_only = False
        if not self.profile_show_all:
            self.profile_selected_path = None
        self._sync_profile_selection()

    def _profiles_text(self, text: str) -> None:
        if not self.profile_filter_focus:
            return
        self.profile_filter.insert(text)
        self._profile_filter_changed()

    def _profiles_key(self, event: ui.KeyEvent) -> bool:
        key = event.key
        if self.profile_filter_focus:
            if key == "esc":
                self.profile_filter_focus = False
                return True
            if key == "enter":
                self.profile_filter_focus = False
                return True
            if key == "backspace":
                self.profile_filter.backspace()
                self._profile_filter_changed()
                return True
            if key == "delete":
                self.profile_filter.delete()
                self._profile_filter_changed()
                return True
            if key == "left":
                self.profile_filter.move_left()
                return True
            if key == "right":
                self.profile_filter.move_right()
                return True
            if key == "home":
                self.profile_filter.home()
                return True
            if key == "end":
                self.profile_filter.end()
                return True
            if key == "ctrl-u":
                self.profile_filter.clear()
                self._profile_filter_changed()
                return True
            if key == "up":
                self._profile_move(-1)
                return True
            if key == "down":
                self._profile_move(1)
                return True
            return True
        if not self.profile_show_all:
            if key in {"left", "backspace"}:
                self.profile_parent()
                return True
            if key == "right":
                entry = self.selected_profile_entry()
                if entry is not None and entry.kind == "dir":
                    self.profile_cd(entry.relative)
                return True
            if key == "esc" and self.profile_cwd:
                self.profile_parent()
                return True
        if key == "up":
            self._profile_move(-1)
            return True
        if key == "down":
            self._profile_move(1)
            return True
        if key == "pgup":
            self._profile_move(-8)
            return True
        if key == "pgdn":
            self._profile_move(8)
            return True
        if key == "home":
            self._profile_select_edge(first=True)
            return True
        if key == "end":
            self._profile_select_edge(first=False)
            return True
        if key == "enter":
            self.profile_enter_selected()
            return True
        return False

    def apply_selected_profile(self) -> None:
        profile = self.selected_profile()
        if profile is None:
            return
        self.config.apply_profile(profile)
        self._after_config_changed(profile=True)
        self.profile_preview_scroll = 0
        self.toast(self.tr("profile_applied", name=profile.relative), "ok")
        self._warn_profile_compat(profile)

    def _warn_profile_compat(self, profile: data.ProfileInfo) -> None:
        if not self.current_arch_policy().compatibility_mode:
            return
        ignored = data.profile_compat_ignored_keys(profile.values)
        if not ignored:
            return
        keys = ", ".join(ignored[:6])
        if len(ignored) > 6:
            keys += " …"
        self.toast(self.tr("profile_compat_warning", keys=keys), "warn", ttl=6.0)

    def toggle_profile_match_only(self) -> None:
        self.profile_match_only = not self.profile_match_only
        self.profile_selected_path = None
        self._sync_profile_selection()

    def clear_profile(self) -> None:
        self.config.clear_profile()
        self._after_config_changed(profile=True)
        self.toast(self.tr("profile_cleared"), "info")

    def open_save_profile_modal(self) -> None:
        def confirm(name: str) -> None:
            target = self._profile_save_target(name)
            if target.exists():
                self.open_confirm_modal(
                    self.tr("profiles_overwrite_title"),
                    self.tr("profiles_overwrite_body", path=target),
                    lambda: self._do_save_profile(name),
                )
            else:
                self._do_save_profile(name)

        self.open_input_modal(self.tr("profiles_save"), self.tr("profiles_name_label"), "", confirm)

    def _profile_save_target(self, name: str) -> Path:
        raw = name.strip()
        if raw.lower().endswith(".env"):
            raw = raw[:-4]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip(".-") or "user-profile"
        family = self.config.get("MODEL_FAMILY", "")
        if not family:
            model_dir = self.config.get("MODEL_DIR", "")
            if model_dir and Path(model_dir).is_dir():
                family = data.detect_model_family(model_dir)
        family = family or "qwen35"
        target_dir = (
            self.config.profile_dir
            / data.profile_model_dir_for_family(
                family,
                self.config.get("MODEL_DIR", ""),
                self.config.get("SERVED_NAME", ""),
            )
            / "user"
        )
        return target_dir / f"{safe}.env"

    def _do_save_profile(self, name: str, *, schema_only: bool = False) -> None:
        arch_mode = self.current_arch_mode()
        try:
            target = self.config.save_as_profile(
                name,
                include_runtime_policy=not schema_only,
                arch_mode=arch_mode,
            )
        except OSError as exc:
            self.toast(str(exc), "danger")
            return
        self.config.scan_profiles()
        self.profile_selected_path = str(target)
        self.profile_tree_selected = None
        if not self.profile_show_all:
            try:
                rel = target.resolve().relative_to(self._profile_root().resolve())
                self.profile_cwd = rel.parent.as_posix()
            except ValueError:
                self.profile_cwd = ""
            self.profile_tree_selected = f"file:{target}"
        self._sync_profile_selection()
        self.profile_preview_scroll = 0
        toast_key = "profile_saved_compat" if arch_mode == "mainline_compat" else "profile_saved"
        self.toast(self.tr(toast_key, name=target.name), "ok")

    # -- profile guide --------------------------------------------------------

    def _profile_guide_transaction_active(self) -> bool:
        return bool(
            self._profile_guide_session is not None
            or getattr(self, "_profile_guide_launching", False)
            or getattr(self, "_profile_guide_rollback", None) is not None
        )

    def open_profile_guide_modal(self) -> None:
        if self._profile_guide_transaction_active():
            self.toast(self.tr("profile_guide_busy"), "warn", ttl=4.0)
            return
        launch = self.launch_snapshot()
        if launch.get("running") or (launch.get("done") and not getattr(self, "_launch_handled", True)):
            self.toast(self.tr("profile_guide_launch_busy"), "warn", ttl=4.0)
            return
        model_dir = self.config.get("MODEL_DIR", "")
        if not model_dir or not Path(model_dir).is_dir():
            self.open_message_modal(
                self.tr("profiles_guide"),
                [self.tr("model_missing"), self.tr("model_missing_hint")],
                [(self.tr("nav_models"), lambda: self.open_models_from_home()), (self.tr("close"), None)],
            )
            return
        family = self.config.get("MODEL_FAMILY", "") or data.detect_model_family(model_dir)
        quant = self.config.get("QUANTIZATION", "") or data.detect_quantization(model_dir, family)
        variant = self.config.get("MODEL_VARIANT", "")
        if not variant:
            variant = data.profile_guide_infer_variant(model_dir, quant)
        mm_defaults = data.profile_guide_mm_defaults(model_dir, family)
        mm_supported = bool(mm_defaults.get("supported"))
        arch_mode = self.current_arch_mode()
        current_kind = data.profile_guide_spec_kind_from_values(self.config.values, self.config.profile)
        if arch_mode == "mainline_compat" and current_kind not in {"none", "mtp"}:
            current_kind = "none"
        current_kv = self.config.get("KV_CACHE_DTYPE", "")
        kv_options = data.profile_guide_kv_options(family, current_kv, arch_mode=arch_mode)
        try:
            concurrency = int(self.config.get("MAX_NUM_SEQS", "") or "1")
        except (TypeError, ValueError):
            concurrency = 1
        if concurrency < 1:
            concurrency = 1
        try:
            prefill = int(self.config.get("MAX_BATCHED_TOKENS", "") or "2048")
        except (TypeError, ValueError):
            prefill = 2048
        if prefill < 1:
            prefill = 2048
        gpu_util = self.config.get("GPU_UTIL", "")
        try:
            gpu_value = float(gpu_util)
        except (TypeError, ValueError):
            gpu_value = 0.0
        if not (math.isfinite(gpu_value) and 0.0 < gpu_value < 1.0):
            gpu_util = "0.9"
        try:
            kv_mib = str(int(self.config.get("KV_CACHE_MIB", "") or "0") or "")
        except (TypeError, ValueError):
            kv_mib = ""
        spec_tokens = 0
        try:
            spec_tokens = int(self.config.get("SPECULATIVE_TOKENS", "") or "0")
        except (TypeError, ValueError):
            spec_tokens = 0
        if current_kind == "none":
            spec_tokens = 0
        elif spec_tokens <= 0:
            spec_tokens = data.PROFILE_GUIDE_SPEC_DEFAULTS.get(current_kind, 7)
        self._profile_guide_session = {
            "owner_id": self.active_instance_id,
            "model_dir": model_dir,
            "served_name": self.config.get("SERVED_NAME", ""),
            "family": family,
            "quantization": quant or "auto",
            "variant": variant or "custom",
            "mm_defaults": mm_defaults,
            "mm_supported": mm_supported,
            "mm_processor_base": self.config.get("MM_PROCESSOR_KWARGS", ""),
            "concurrency": concurrency,
            "spec_enabled": current_kind != "none",
            "spec_kind": current_kind
            if current_kind != "none"
            else ("mtp" if arch_mode == "mainline_compat" else "dflash2"),
            "spec_tokens": spec_tokens
            if current_kind != "none"
            else data.PROFILE_GUIDE_SPEC_DEFAULTS[
                "mtp" if arch_mode == "mainline_compat" else "dflash2"
            ],
            "draft_model": self.config.get("SPECULATIVE_MODEL", "") if current_kind != "none" else "",
            "kv": current_kv if any(value == current_kv for value, _label in kv_options) else kv_options[0][0],
            "kv_options": kv_options,
            "kv_user_selected": False,
            "spec_user_selected": False,
            "multimodal": mm_supported,
            "message_type": "text+image" if mm_supported else "text-only",
            "mm_tokens": str(mm_defaults.get("max_tokens") or 4096) if mm_supported else "",
            "prefill": prefill,
            "kv_auto": not bool(kv_mib),
            "kv_mib": kv_mib,
            "gpu_util": gpu_util,
            "context": 262144,
            "retry_enabled": True,
            "retry_mode": "concurrency",
            "attempts": 0,
            "oom_attempts": 0,
            "history": [],
            "arch_mode": arch_mode,
        }
        self._profile_guide_show("concurrency")

    @staticmethod
    def _profile_guide_topic_key(step: str) -> str:
        return {
            "concurrency": "profile_guide_concurrency_title",
            "spec_enable": "profile_guide_spec_enable_title",
            "spec_type": "profile_guide_spec_type_title",
            "spec_tokens": "profile_guide_spec_tokens_title",
            "draft": "profile_guide_draft_title",
            "kv": "profile_guide_kv_title",
            "mm": "profile_guide_mm_title",
            "mm_tokens": "profile_guide_mm_tokens_title",
            "prefill": "profile_guide_prefill_title",
            "kv_budget": "profile_guide_kv_budget_title",
            "kv_mib": "profile_guide_kv_mib_title",
            "gpu_util": "profile_guide_gpu_util_title",
            "context": "profile_guide_context_title",
            "retry": "profile_guide_retry_title",
            "retry_mode": "profile_guide_retry_mode_title",
        }.get(step, "profile_guide_title")

    def _profile_guide_kv_items(self, session: dict[str, Any]) -> list[tuple[str, str, str]]:
        items: list[tuple[str, str, str]] = []
        for value, label in session.get("kv_options", ()):
            if session.get("spec_kind") == "dspine" and value != "fp8":
                continue
            text = label if label == value else f"{label} ({value})"
            items.append((value, text, ""))
        return items

    def _profile_guide_choice_items(
        self,
        step: str,
        session: dict[str, Any],
    ) -> list[tuple[str, str, str]]:
        tr = self.tr
        if step == "spec_enable":
            return [
                ("no", tr("profile_guide_spec_ar"), tr("profile_guide_spec_ar_desc")),
                ("yes", tr("profile_guide_spec_enable"), tr("profile_guide_spec_enable_desc")),
            ]
        if step == "spec_type":
            items: list[tuple[str, str, str]] = []
            for kind in data.profile_guide_spec_order(str(session.get("arch_mode") or "sm75_native")):
                items.append(
                    (
                        kind,
                        tr(f"profile_guide_spec_{kind}"),
                        tr(f"profile_guide_spec_{kind}_desc"),
                    )
                )
            return items
        if step == "kv":
            return self._profile_guide_kv_items(session)
        if step == "mm":
            return [
                ("text+image", tr("profile_guide_mm_yes"), tr("profile_guide_mm_yes_desc")),
                ("text-only", tr("profile_guide_mm_no"), tr("profile_guide_mm_no_desc")),
            ]
        if step == "kv_budget":
            return [
                ("auto", tr("profile_guide_kv_auto"), tr("profile_guide_kv_auto_desc")),
                ("fixed", tr("profile_guide_kv_fixed"), tr("profile_guide_kv_fixed_desc")),
            ]
        if step == "retry":
            return [
                ("yes", tr("profile_guide_retry_yes"), tr("profile_guide_retry_yes_desc")),
                ("no", tr("profile_guide_retry_no"), tr("profile_guide_retry_no_desc")),
            ]
        if step == "retry_mode":
            return [
                ("concurrency", tr("profile_guide_retry_concurrency"), tr("profile_guide_retry_concurrency_desc")),
                ("context", tr("profile_guide_retry_context"), tr("profile_guide_retry_context_desc")),
            ]
        return []

    def _profile_guide_text_spec(self, step: str, session: dict[str, Any]) -> dict[str, Any]:
        tr = self.tr
        spec_kind = str(
            session.get("spec_kind")
            or ("mtp" if session.get("arch_mode") == "mainline_compat" else "dflash2")
        )
        default_tokens = data.PROFILE_GUIDE_SPEC_DEFAULTS.get(spec_kind, 7)
        if step == "concurrency":
            return {
                "initial": str(session.get("concurrency", 1)),
                "label": tr("profile_guide_concurrency_label"),
                "note": "",
            }
        if step == "spec_tokens":
            kind_label = tr(f"profile_guide_spec_{spec_kind}")
            return {
                "initial": str(session.get("spec_tokens") or default_tokens),
                "label": tr("profile_guide_spec_tokens_label", kind=kind_label, default=default_tokens),
                "note": tr("profile_guide_spec_dspine_tokens") if spec_kind == "dspine" else "",
            }
        if step == "draft":
            initial = str(session.get("draft_model") or "")
            if not initial:
                initial = data.find_profile_guide_draft_model(
                    session.get("model_dir", ""),
                    spec_kind,
                    self.config.get("SPECULATIVE_MODEL", ""),
                )
                session["draft_model"] = initial
            return {
                "initial": initial,
                "label": tr("profile_guide_draft_label"),
                "note": tr("profile_guide_dspine_locked_note") if spec_kind == "dspine" else "",
            }
        if step == "mm_tokens":
            mm_defaults = session.get("mm_defaults") or {}
            max_tokens = mm_defaults.get("max_tokens")
            return {
                "initial": str(session.get("mm_tokens") or max_tokens or 4096),
                "label": tr("profile_guide_mm_tokens_label", max=max_tokens),
                "note": tr("profile_guide_mm_tokens_note"),
            }
        if step == "prefill":
            return {
                "initial": str(session.get("prefill", 2048)),
                "label": tr("profile_guide_prefill_label"),
                "note": "",
            }
        if step == "kv_mib":
            return {
                "initial": str(session.get("kv_mib") or ""),
                "label": tr("profile_guide_kv_mib_label"),
                "note": "",
            }
        if step == "gpu_util":
            return {
                "initial": str(session.get("gpu_util") or "0.9"),
                "label": tr("profile_guide_gpu_util_label"),
                "note": tr("profile_guide_gpu_util_note"),
            }
        if step == "context":
            return {
                "initial": str(session.get("context", 262144)),
                "label": tr("profile_guide_context_label"),
                "note": tr("profile_guide_context_note"),
            }
        return {"initial": "", "label": "", "note": ""}

    def _profile_guide_step_kind(self, step: str) -> str:
        if step in {"spec_enable", "spec_type", "kv", "mm", "kv_budget", "retry", "retry_mode"}:
            return "choice"
        return "text"

    def _profile_guide_total_steps(self, session: dict[str, Any]) -> int:
        total = 8
        if session.get("spec_enabled"):
            total += 3
            if session.get("spec_kind") == "mtp":
                total -= 1
        if session.get("mm_supported") and session.get("spec_kind") != "dspine":
            total += 1
            if session.get("multimodal"):
                total += 1
        if not session.get("kv_auto"):
            total += 1
        if session.get("retry_enabled"):
            total += 1
        return max(1, total)

    def _profile_guide_show(self, step: str) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        tr = self.tr
        topic = tr(self._profile_guide_topic_key(step))
        modal: dict[str, Any] = {
            "kind": "profile_guide",
            "step": step,
            "mode": self._profile_guide_step_kind(step),
            "title": tr("profile_guide_step_title", topic=topic),
            "error": "",
            "note": "",
        }
        progress = len(session.get("history", [])) + 1
        total = self._profile_guide_total_steps(session)
        modal["progress"] = tr("profile_guide_progress", step=progress, total=total)
        if modal["mode"] == "choice":
            items = self._profile_guide_choice_items(step, session)
            modal["items"] = items
            modal["selected"] = 0
            if step == "spec_enable":
                modal["selected"] = 1 if session.get("spec_enabled") else 0
            elif step == "spec_type":
                order = [item[0] for item in items]
                current = session.get("spec_kind") or (
                    "mtp" if session.get("arch_mode") == "mainline_compat" else "dflash2"
                )
                modal["selected"] = order.index(current) if current in order else 0
            elif step == "kv":
                order = [item[0] for item in items]
                modal["selected"] = order.index(session.get("kv")) if session.get("kv") in order else 0
            elif step == "mm":
                modal["selected"] = 0 if session.get("multimodal") else 1
            elif step == "kv_budget":
                modal["selected"] = 0 if session.get("kv_auto") else 1
            elif step == "retry":
                modal["selected"] = 0 if session.get("retry_enabled") else 1
            elif step == "retry_mode":
                modal["selected"] = 1 if session.get("retry_mode") == "context" else 0
            modal["subtitle"] = ""
            if step == "spec_type":
                modal["subtitle"] = tr("profile_guide_spec_type_subtitle")
            elif step == "kv":
                modal["subtitle"] = tr("profile_guide_kv_subtitle")
            if session.get("arch_mode") == "mainline_compat" and step in {
                "spec_enable",
                "spec_type",
                "kv",
            }:
                modal["note"] = tr("profile_guide_arch_compat_note")
            if step == "spec_type" and session.get("spec_kind") == "dspine":
                modal["note"] = tr("profile_guide_dspine_locked_note")
        else:
            text = self._profile_guide_text_spec(step, session)
            modal["buffer"] = ui.TextBuffer(str(text.get("initial", "")))
            modal["label"] = text.get("label", "")
            modal["note"] = text.get("note", "")
            modal["placeholder"] = ""
        self.modal = modal

    def _profile_guide_next(self, step: str) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        current = self.modal.get("step") if self.modal else None
        history = session.setdefault("history", [])
        if current and (not history or history[-1] != current):
            history.append(current)
        self._profile_guide_show(step)

    def _profile_guide_back(self) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        history = session.get("history") or []
        if not history:
            return
        step = history.pop()
        self._profile_guide_show(step)

    def _profile_guide_parse_int(self, text: str, message: str) -> tuple[bool, str]:
        value = str(text).strip()
        if not re.fullmatch(r"[1-9][0-9]*", value):
            return False, message
        return True, str(int(value))

    def _profile_guide_validate_text(
        self,
        step: str,
        text: str,
        session: dict[str, Any],
    ) -> tuple[bool, str]:
        tr = self.tr
        if step == "concurrency":
            return self._profile_guide_parse_int(text, tr("profile_guide_positive_int"))
        if step == "spec_tokens":
            ok, parsed = self._profile_guide_parse_int(text, tr("profile_guide_positive_int"))
            if not ok:
                return False, parsed
            if session.get("spec_kind") == "dspine" and parsed != "7":
                return False, tr("profile_guide_spec_dspine_tokens")
            return True, parsed
        if step == "draft":
            value = str(text).strip()
            if not value:
                return False, tr("model_missing_hint")
            return True, value
        if step == "mm_tokens":
            return self._profile_guide_parse_int(text, tr("profile_guide_positive_int"))
        if step == "prefill":
            return self._profile_guide_parse_int(text, tr("profile_guide_positive_int"))
        if step == "kv_mib":
            return self._profile_guide_parse_int(text, tr("profile_guide_positive_mib"))
        if step == "gpu_util":
            raw = str(text).strip()
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return False, tr("profile_guide_gpu_util_invalid")
            if not (math.isfinite(value) and 0.0 < value < 1.0):
                return False, tr("profile_guide_gpu_util_invalid")
            formatted = f"{value:.15f}".rstrip("0").rstrip(".")
            if not formatted or formatted == "0":
                return False, tr("profile_guide_gpu_util_invalid")
            return True, formatted
        if step == "context":
            ok, parsed = self._profile_guide_parse_int(text, tr("profile_guide_positive_int"))
            if not ok:
                return False, parsed
            if session.get("spec_kind") == "dspine" and int(parsed) > 131072:
                return False, tr("profile_guide_context_dspine_limit")
            return True, parsed
        return True, str(text).strip()

    def _profile_guide_confirm(self) -> None:
        modal = self.modal
        if not modal or modal.get("kind") != "profile_guide":
            return
        session = self._profile_guide_session
        if session is None:
            self.modal = None
            return
        step = str(modal.get("step") or "")
        if modal.get("mode") == "choice":
            items = modal.get("items", [])
            index = int(modal.get("selected", 0))
            if not (0 <= index < len(items)):
                return
            value: Any = items[index][0]
        else:
            raw = modal["buffer"].text
            ok, result = self._profile_guide_validate_text(step, raw, session)
            if not ok:
                modal["error"] = str(result)
                return
            value = result
        tr = self.tr
        if step == "concurrency":
            session["concurrency"] = int(value)
            self._profile_guide_next("spec_enable")
            return
        if step == "spec_enable":
            session["spec_user_selected"] = True
            enabled = value == "yes"
            session["spec_enabled"] = enabled
            if not enabled:
                session["spec_kind"] = "none"
                session["spec_tokens"] = 0
                session["draft_model"] = ""
                self._profile_guide_next("kv")
            else:
                if session.get("spec_kind") == "none":
                    default_kind = (
                        "mtp"
                        if session.get("arch_mode") == "mainline_compat"
                        else "dflash2"
                    )
                    session["spec_kind"] = default_kind
                    session["spec_tokens"] = data.PROFILE_GUIDE_SPEC_DEFAULTS[default_kind]
                self._profile_guide_next("spec_type")
            return
        if step == "spec_type":
            session["spec_user_selected"] = True
            kind = str(value)
            if (
                session.get("arch_mode") == "mainline_compat"
                and kind not in {"mtp"}
            ):
                modal["error"] = tr("profile_guide_arch_compat_note")
                return
            if kind == "dspine":
                if session.get("family") != "qwen4_moe":
                    modal["error"] = tr("profile_guide_dspine_requires")
                    return
                session["kv"] = "fp8"
                session["concurrency"] = 1
                session["multimodal"] = False
                session["message_type"] = "text-only"
                if int(session.get("context", 262144)) > 131072:
                    session["context"] = 131072
            elif kind == "dspark":
                if session.get("family") not in {"inkling2", "deepseek_v41"}:
                    modal["error"] = tr("profile_guide_dspark_requires")
                    return
            previous = session.get("spec_kind")
            session["spec_kind"] = kind
            if kind != previous or int(session.get("spec_tokens") or 0) <= 0:
                session["spec_tokens"] = data.PROFILE_GUIDE_SPEC_DEFAULTS.get(kind, 7)
            self._profile_guide_next("spec_tokens")
            return
        if step == "spec_tokens":
            session["spec_user_selected"] = True
            session["spec_tokens"] = int(value)
            if session.get("spec_kind") == "mtp":
                self._profile_guide_next("kv")
            else:
                if not session.get("draft_model"):
                    session["draft_model"] = data.find_profile_guide_draft_model(
                        session.get("model_dir", ""),
                        str(
                            session.get("spec_kind")
                            or ("mtp" if session.get("arch_mode") == "mainline_compat" else "dflash2")
                        ),
                        self.config.get("SPECULATIVE_MODEL", ""),
                    )
                self._profile_guide_next("draft")
            return
        if step == "draft":
            session["draft_model"] = str(value)
            self._profile_guide_next("kv")
            return
        if step == "kv":
            session["kv_user_selected"] = True
            session["kv"] = str(value)
            if session.get("spec_kind") == "dspine":
                session["multimodal"] = False
                session["message_type"] = "text-only"
                self._profile_guide_next("prefill")
            elif not session.get("mm_supported"):
                session["multimodal"] = False
                session["message_type"] = "text-only"
                self._profile_guide_next("prefill")
            else:
                self._profile_guide_next("mm")
            return
        if step == "mm":
            message_type = str(value)
            session["message_type"] = message_type
            session["multimodal"] = message_type == "text+image"
            if session["multimodal"]:
                self._profile_guide_next("mm_tokens")
            else:
                self._profile_guide_next("prefill")
            return
        if step == "mm_tokens":
            session["mm_tokens"] = str(value)
            self._profile_guide_next("prefill")
            return
        if step == "prefill":
            session["prefill"] = int(value)
            self._profile_guide_next("kv_budget")
            return
        if step == "kv_budget":
            auto = value == "auto"
            session["kv_auto"] = auto
            if auto:
                session["kv_mib"] = ""
                self._profile_guide_next("gpu_util")
            else:
                self._profile_guide_next("kv_mib")
            return
        if step == "kv_mib":
            session["kv_mib"] = str(value)
            self._profile_guide_next("gpu_util")
            return
        if step == "gpu_util":
            session["gpu_util"] = str(value)
            self._profile_guide_next("context")
            return
        if step == "context":
            session["context"] = int(value)
            self._profile_guide_next("retry")
            return
        if step == "retry":
            enabled = value == "yes"
            session["retry_enabled"] = enabled
            if enabled:
                self._profile_guide_next("retry_mode")
            else:
                session["retry_mode"] = ""
                self._profile_guide_finish()
            return
        if step == "retry_mode":
            session["retry_mode"] = str(value)
            self._profile_guide_finish()
            return

    def _profile_guide_values(self, session: dict[str, Any]) -> dict[str, str]:
        return {
            "KV_CACHE_DTYPE": str(session.get("kv", "")),
            "MAX_NUM_SEQS": str(session.get("concurrency", 1)),
            "MAX_MODEL_LEN": str(session.get("context", 262144)),
            "MESSAGE_TYPE": str(session.get("message_type") or "text-only"),
            "SPECULATIVE_TOKENS": str(session.get("spec_tokens", 0)),
        }

    def _profile_guide_summary(self, session: dict[str, Any]) -> str:
        kind = str(session.get("spec_kind") or "none")
        tokens = int(session.get("spec_tokens") or 0)
        if kind == "none":
            spec = self.tr("profile_guide_spec_ar")
        elif kind in {"mtp", "dspark"}:
            spec = f"{self.tr(f'profile_guide_spec_{kind}')} {tokens}"
        else:
            spec = self.tr(f"profile_guide_spec_{kind}")
        summary = self.tr(
            "profile_guide_summary",
            spec=spec,
            kv=session.get("kv", ""),
            concurrency=session.get("concurrency", 1),
            context=session.get("context", 262144),
            message=session.get("message_type") or "text-only",
        )
        return summary

    def _profile_guide_apply_session(self, *, clear_profile: bool = False) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        if str(session.get("owner_id") or self.active_instance_id) != self.active_instance_id:
            return
        config = self.config
        legacy_snapshot = {
            key: str(value)
            for key, value in config.values.items()
            if data.is_sm75_only_key(key)
            or key
            in {
                "QUANTIZATION",
                "KV_CACHE_DTYPE",
                "SPECULATIVE_METHOD",
                "SPECULATIVE_TOKENS",
                "SPECULATIVE_MODEL",
                "SPECULATIVE_ATTENTION_BACKEND",
                "SPECULATIVE_DRAFT_TP_SIZE",
                "SPECULATIVE_MAX_MODEL_LEN",
                "SPECULATIVE_KV_CACHE_DTYPE",
            }
        }
        if clear_profile:
            self.config.clear_profile()
        kind = str(session.get("spec_kind") or "none")
        arch_mode = str(session.get("arch_mode") or self.current_arch_mode())
        if arch_mode == "mainline_compat" and kind not in {"none", "mtp"}:
            kind = "none"
            session["spec_kind"] = "none"
            session["spec_tokens"] = 0
            session["draft_model"] = ""
        draft = ""
        if kind in {"dflash2", "dspine", "dspark"}:
            draft = str(session.get("draft_model") or "")
        method = data.PROFILE_GUIDE_SPEC_METHODS.get(kind, "none")
        tokens = 0 if kind == "none" else int(session.get("spec_tokens") or 0)
        message_type = str(session.get("message_type") or "text-only")
        for key, value in legacy_snapshot.items():
            if data.is_sm75_only_key(key):
                # clear_profile() must not erase legacy SM75 settings; keep
                # them stored/inactive for a later switch back to SM75.
                config.values[key] = value
        raw_quant = legacy_snapshot.get("QUANTIZATION", "")
        raw_kv = legacy_snapshot.get("KV_CACHE_DTYPE", "")
        raw_method = legacy_snapshot.get("SPECULATIVE_METHOD", "")
        preserve_quant = bool(
            arch_mode == "mainline_compat"
            and raw_quant
            and data.option_disabled_for_arch("QUANTIZATION", raw_quant, arch_mode)
        )
        preserve_kv = bool(
            arch_mode == "mainline_compat"
            and raw_kv
            and data.option_disabled_for_arch("KV_CACHE_DTYPE", raw_kv, arch_mode)
            and not session.get("kv_user_selected")
        )
        preserve_spec = bool(
            arch_mode == "mainline_compat"
            and raw_method
            and data.option_disabled_for_arch("SPECULATIVE_METHOD", raw_method, arch_mode)
            and not session.get("spec_user_selected")
        )
        config.set("MODEL_FAMILY", str(session.get("family") or config.effective_family() or "qwen35"))
        config.set("MODEL_VARIANT", str(session.get("variant") or "custom"))
        quantization, _changed = data.effective_value_for_arch(
            "QUANTIZATION",
            str(session.get("quantization") or "auto"),
            arch_mode,
        )
        if preserve_quant:
            config.set("QUANTIZATION", raw_quant)
        else:
            config.set("QUANTIZATION", quantization)
        config.set("MAX_NUM_SEQS", str(session.get("concurrency", 1)))
        if preserve_spec:
            config.set("SPECULATIVE_METHOD", raw_method)
            config.set(
                "SPECULATIVE_TOKENS",
                legacy_snapshot.get("SPECULATIVE_TOKENS", "0"),
            )
            config.set(
                "SPECULATIVE_MODEL",
                legacy_snapshot.get("SPECULATIVE_MODEL", ""),
            )
            for key in (
                "SPECULATIVE_ATTENTION_BACKEND",
                "SPECULATIVE_DRAFT_TP_SIZE",
                "SPECULATIVE_MAX_MODEL_LEN",
                "SPECULATIVE_KV_CACHE_DTYPE",
            ):
                if key in legacy_snapshot:
                    config.set(key, legacy_snapshot[key])
        else:
            config.set("SPECULATIVE_METHOD", method)
            config.set("SPECULATIVE_TOKENS", str(tokens))
            config.set("SPECULATIVE_MODEL", draft)
        kv_dtype, _changed = data.effective_value_for_arch(
            "KV_CACHE_DTYPE",
            str(session.get("kv") or "fp8"),
            arch_mode,
        )
        if preserve_kv:
            config.set("KV_CACHE_DTYPE", raw_kv)
        else:
            config.set("KV_CACHE_DTYPE", kv_dtype or "fp8")
        config.set("KV_CACHE_MIB", "" if session.get("kv_auto", True) else str(session.get("kv_mib") or ""))
        config.set("MESSAGE_TYPE", message_type)
        mm_processor = ""
        if message_type == "text+image" and session.get("mm_supported"):
            base = str(self.config.get("MM_PROCESSOR_KWARGS", "") or session.get("mm_processor_base", ""))
            mm_processor = data.apply_profile_guide_mm_tokens(
                base,
                session.get("mm_defaults") or {},
                str(session.get("mm_tokens") or ""),
            )
        config.set("MM_PROCESSOR_KWARGS", mm_processor)
        if message_type != "text+image":
            config.set("MM_IMAGE_LIMIT", "")
            config.set("MM_LIMIT_JSON", "")
        config.set("MAX_BATCHED_TOKENS", str(session.get("prefill", 2048)))
        config.set("GPU_UTIL", str(session.get("gpu_util") or "0.9"))
        config.set("MAX_MODEL_LEN", str(session.get("context", 262144)))
        if kind == "dspine" and arch_mode != "mainline_compat":
            config.set("VLLM_KV_CACHE_LAYOUT", "BLNHC")
            config.set("DECODE_CONTEXT_PARALLEL_SIZE", "1")
            config.set("QWEN4_LOOP", "0")
            config.set("DISABLE_PREFIX_CACHING", "1")
            config.set("ENABLE_PREFIX_CACHING", "0")
            config.set("LANGUAGE_MODEL_ONLY", "1")
            config.set("SPECULATIVE_DRAFT_SAMPLE_METHOD", "greedy")
        config.save_state()
        self._after_config_changed(profile=True)

    def _profile_guide_capture_rollback(self) -> None:
        if getattr(self, "_profile_guide_rollback", None) is not None:
            return
        cfg = self.config
        session = self._profile_guide_session or {}
        self._profile_guide_rollback = {
            "owner_id": str(session.get("owner_id") or self.active_instance_id),
            "config": cfg,
            "values": dict(cfg.values),
            "base": dict(cfg.base),
            "explicit": set(cfg.explicit),
            "profile": cfg.profile,
            "profile_file": cfg.profile_file,
            "state_raw": dict(cfg.state_raw),
            "state_order": list(cfg.state_order),
            "force": cfg.get("FORCE_SM75_FEATURES", "0"),
        }

    def _profile_guide_restore_rollback(self) -> None:
        rollback = getattr(self, "_profile_guide_rollback", None)
        if not rollback:
            return
        self._profile_guide_rollback = None
        owner_id = str(rollback.get("owner_id") or self.active_instance_id)
        cfg = rollback.get("config")
        if not isinstance(cfg, data.LauncherConfig):
            cfg = self.config
        cfg.values = dict(rollback["values"])
        cfg.base = dict(rollback["base"])
        cfg.explicit = set(rollback["explicit"])
        cfg.profile = str(rollback["profile"])
        cfg.profile_file = str(rollback["profile_file"])
        cfg.state_raw = dict(rollback["state_raw"])
        cfg.state_order = list(rollback["state_order"])
        cfg.values["FORCE_SM75_FEATURES"] = (
            "1" if str(rollback.get("force", "0")).strip() == "1" else "0"
        )
        if hasattr(cfg, "_known_keys"):
            cfg._known_keys = None
        cfg.save_state()
        if owner_id == self.active_instance_id:
            self._after_config_changed(profile=True)

    def _profile_guide_finish(self) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        if self.launch_snapshot().get("running"):
            # A regular launch (possibly hidden and from another instance) is
            # still active.  Do not apply the guide result or hijack that
            # launch completion.
            self._profile_guide_launching = False
            self._profile_guide_session = None
            self._profile_guide_rollback = None
            self.launch_info["hidden"] = False
            self.modal = {"kind": "launch"}
            self.toast(self.tr("profile_guide_launch_busy"), "warn", ttl=4.5)
            return
        self._profile_guide_capture_rollback()
        self._profile_guide_apply_session(clear_profile=True)
        session["attempts"] = 0
        session["running"] = False
        self._profile_guide_launching = True
        replace = bool(self.active_route())
        self._launch_background(replace=replace)

    def _profile_guide_launch_matches(self) -> bool:
        session = self._profile_guide_session
        if not getattr(self, "_profile_guide_launching", False) or session is None:
            return False
        owner = str(session.get("owner_id") or "")
        launch_id = str(getattr(self, "_launch_instance_id", self.active_instance_id))
        return bool(owner) and owner == self.active_instance_id and launch_id == owner

    def _profile_guide_launch_done(self) -> None:
        snapshot = self.launch_snapshot()
        rc = snapshot.get("rc")
        session = self._profile_guide_session
        launch_id = str(getattr(self, "_launch_instance_id", self.active_instance_id))
        self._launch_handled = True
        if session is None:
            self._profile_guide_launching = False
            return
        session_owner = str(session.get("owner_id") or "")
        if (
            session_owner != self.active_instance_id
            or launch_id != session_owner
        ):
            self._profile_guide_launching = False
            self._profile_guide_session = None
            if rc == 0:
                self._profile_guide_rollback = None
            else:
                self._profile_guide_restore_rollback()
            self.modal = None
            return
        if snapshot.get("cancelled") or rc in {130, 131}:
            self._profile_guide_launching = False
            self._profile_guide_session = None
            self._profile_guide_restore_rollback()
            if rc == 131:
                self.toast(self.tr("launch_cancel_failed"), "danger", ttl=5.0)
            else:
                self.toast(self.tr("launch_cancelled"), "info", ttl=4.0)
            self.modal = {"kind": "launch"}
            return
        self._instance_cache_at = 0.0
        self.controller.request_refresh()
        if rc == 0:
            self._profile_guide_launching = False
            self._profile_guide_rollback = None
            session["running"] = True
            self.toast(self.tr("service_started"), "ok", ttl=4.5)
            summary = self._profile_guide_summary(session)
            self.open_message_modal(
                self.tr("profile_guide_success_title"),
                [self.tr("profile_guide_success_body", summary=summary)],
                [
                    (self.tr("profile_guide_save_profile"), self._profile_guide_open_save_modal),
                    (self.tr("profile_guide_not_now"), self._profile_guide_not_now),
                ],
            )
            return
        self.toast(self.tr("service_start_failed"), "danger", ttl=5.0)
        if not session.get("retry_enabled"):
            self._profile_guide_launching = False
            self._profile_guide_restore_rollback()
            self._profile_guide_session = None
            self.modal = {"kind": "launch"}
            return
        lines = snapshot.get("lines", [])
        failure_kind = data.profile_guide_failure_kind(lines)
        if failure_kind == "oom":
            oom_attempts = int(session.get("oom_attempts") or 0)
            retry_util = None
            if oom_attempts < data.PROFILE_GUIDE_GPU_UTIL_MAX_RETRIES:
                retry_util = data.profile_guide_lower_gpu_util(
                    session.get("gpu_util") or ""
                )
            if retry_util is None:
                self._profile_guide_launching = False
                self._profile_guide_restore_rollback()
                self._profile_guide_session = None
                self.modal = {"kind": "launch"}
                self.toast(self.tr("profile_guide_retry_exhausted"), "danger", ttl=5.0)
                return
            session["gpu_util"] = retry_util
            session["oom_attempts"] = oom_attempts + 1
            self._profile_guide_apply_session()
            self.toast(
                self.tr("profile_guide_retry_gpu_util_toast", gpu_util=retry_util),
                "warn",
                ttl=5.0,
            )
            self._launch_background(replace=False)
            return
        total = data.parse_kv_capacity_tokens(lines)
        attempts = int(session.get("attempts") or 0)
        retry = None
        if total is not None and attempts < 5:
            retry = data.profile_guide_retry_config(
                int(session.get("concurrency") or 1),
                int(session.get("context") or 1),
                total,
                str(session.get("retry_mode") or "concurrency"),
            )
        if retry is None:
            self._profile_guide_launching = False
            self._profile_guide_restore_rollback()
            self._profile_guide_session = None
            self.modal = {"kind": "launch"}
            if total is not None:
                self.toast(self.tr("profile_guide_retry_exhausted"), "danger", ttl=5.0)
            return
        session["concurrency"] = int(retry["MAX_NUM_SEQS"])
        session["context"] = int(retry["MAX_MODEL_LEN"])
        session["attempts"] = attempts + 1
        self._profile_guide_apply_session()
        self.toast(
            self.tr(
                "profile_guide_retry_toast",
                total=total,
                concurrency=session["concurrency"],
                context=session["context"],
            ),
            "warn",
            ttl=5.0,
        )
        self._launch_background(replace=False)

    def _profile_guide_open_save_modal(self) -> None:
        session = self._profile_guide_session
        if session is None:
            return
        default_name = data.profile_guide_default_name(
            self._profile_guide_values(session),
            str(session.get("spec_kind") or "none"),
        )

        def confirm(name: str) -> None:
            target = self._profile_save_target(name)
            if target.exists():
                self.open_confirm_modal(
                    self.tr("profiles_overwrite_title"),
                    self.tr("profiles_overwrite_body", path=target),
                    lambda: self._profile_guide_save(name),
                )
            else:
                self._profile_guide_save(name)

        self.open_input_modal(
            self.tr("profile_guide_save_title"),
            self.tr("profile_guide_save_label", name=default_name),
            default_name,
            confirm,
        )

    def _profile_guide_save(self, name: str) -> None:
        self._do_save_profile(name, schema_only=True)
        self._profile_guide_launching = False
        self._profile_guide_session = None
        self._profile_guide_rollback = None

    def _profile_guide_not_now(self) -> None:
        self._profile_guide_launching = False
        self._profile_guide_session = None
        self._profile_guide_rollback = None
        self.modal = None

    def policy_summary_text(self) -> str:
        safety = str(self.config.get("SAFETY_DIAGNOSTICS", "0") or "0")
        graph = str(self.config.get("GRAPH_POLICY", "auto") or "auto")
        live = "on" if str(self.config.get("LIVE_METRICS", "1") or "1") != "0" else "off"
        if self.config.legacy_mode and not any(key in self.config.state_raw for key in data.RUNTIME_POLICY_KEYS):
            return self.config.legacy_mode
        if safety == "1":
            return "safety-diagnostics"
        return f"graph={graph} live={live}"

    # -- settings fields ------------------------------------------------------

    def settings_categories(self) -> list[str]:
        return [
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
        ]

    def current_setting_category(self) -> str:
        categories = self.settings_categories()
        if not (0 <= self.settings_cat < len(categories)):
            self.settings_cat = 0
        return categories[self.settings_cat]

    def settings_fields(self) -> list[data.FieldSpec]:
        categories = self.settings_categories()
        if not (0 <= self.settings_cat < len(categories)):
            self.settings_cat = 0
        category = categories[self.settings_cat]
        family = self.config.effective_family()
        muse_int4 = self.config.get("KV_CACHE_DTYPE") == "int4_group32_swa_fp16"
        if category == "advanced":
            keys = set(self.config.known_keys()) | set(self.config.values) | set(self.config.base)
            excluded = set(data.META_KEYS) | {"LOG_DIR", "STATE_FILE", "RUNTIME_ROOT", "launcher_state_version"}
            if not muse_int4:
                excluded.add("MUSE_INT4_FLASHINFER_STAGING_MIB")
            keys = sorted(
                key
                for key in keys
                if re.match(r"^[A-Z][A-Z0-9_]*$", key)
                and key not in excluded
                and not key.startswith("LAST_")
                and data.field_supported_for_family(key, family)
            )
            specs = [
                data.FieldSpec(
                    key,
                    key,
                    "advanced",
                    "toggle" if key in data.BOOLEAN_KEYS else "text",
                )
                for key in keys
            ]
            # Explicit custom-override editor at the top of the Advanced category.
            specs.insert(0, data.FieldSpec("__custom_override__", "field_custom_override", "advanced", "text"))
            return specs
        if category == "model":
            return [
                spec
                for spec in data.FIELD_SPECS
                if spec.category == "model"
                and data.field_supported_for_family(spec.key, family)
            ]
        specs = [
            spec
            for spec in data.FIELD_SPECS
            if spec.category == category
            and data.field_supported_for_family(spec.key, family)
            and (spec.key != "MUSE_INT4_FLASHINFER_STAGING_MIB" or muse_int4)
        ]
        # Keep model-specific settings at the head of their functional group
        # so their special coloring is immediately visible.
        specs.sort(key=lambda spec: (0 if data.is_model_specific_key(spec.key) else 1, data.FIELD_SPECS.index(spec)))
        return specs

    def _clamp_settings(self) -> None:
        fields = self.settings_fields()
        if not fields:
            self.settings_field = 0
            self.settings_scroll = 0
            return
        self.settings_field = max(0, min(len(fields) - 1, self.settings_field))
        self.settings_scroll = max(0, min(max(0, len(fields) - 1), self.settings_scroll))

    def select_setting_category(self, idx: int) -> None:
        categories = self.settings_categories()
        if 0 <= idx < len(categories):
            self.settings_cat = idx
            self.settings_field = 0
            self.settings_scroll = 0

    def system_categories(self) -> list[str]:
        return ["paths", "environment", "appearance", "update", "cache", "help", "about"]

    def current_system_category(self) -> str:
        categories = self.system_categories()
        if not (0 <= self.system_cat < len(categories)):
            self.system_cat = categories.index("paths")
        return categories[self.system_cat]

    def _clamp_system(self) -> None:
        categories = self.system_categories()
        if not (0 <= self.system_cat < len(categories)):
            self.system_cat = categories.index("paths")
        else:
            self.system_cat = max(0, min(len(categories) - 1, self.system_cat))

    def select_system_category(self, idx: int) -> None:
        categories = self.system_categories()
        if 0 <= idx < len(categories):
            self.system_cat = idx
            self.system_field = 0
            self.system_scroll = 0
            if categories[idx] == "update":
                self.update_scroll = 0
            elif categories[idx] == "cache":
                self._refresh_cache_entries(force=False)
            elif categories[idx] in {"help", "about"}:
                self.system_info_scroll = 0
                self._system_info_total = 0
                self._system_info_visible = 1

    def system_fields(self) -> list[data.FieldSpec]:
        category = self.current_system_category()
        if category == "environment":
            return [
                spec
                for spec in data.FIELD_SPECS
                if spec.category == "environment"
            ]
        if category == "appearance":
            return list(UI_FIELD_SPECS)
        if category != "paths":
            return []
        return [
            data.FIELD_BY_KEY["PROFILE_DIR"],
            data.FIELD_BY_KEY["TEMPLATE_DIR"],
            *SYSTEM_PATH_FIELD_SPECS,
        ]

    def system_field_value(self, spec: data.FieldSpec) -> str:
        key = spec.key
        if key == "PROFILE_DIR":
            return self.config.get("PROFILE_DIR", "") or str(self.config.profile_dir or self.profile_dir)
        if key == "TEMPLATE_DIR":
            return self.config.get("TEMPLATE_DIR", "") or str(self.config.template_dir or self.template_dir)
        if key == "__sys_runtime_root__":
            return str(self.root)
        if key == "__sys_tools_dir__":
            return str(self.root / "tools")
        if key == "__sys_log_dir__":
            return str(self.base_log_dir)
        if key == "__sys_chat_save_dir__":
            return str(self.chat_save_dir())
        if key == "__sys_state_file__":
            return str(self.base_state_file)
        if key == "__sys_jit_cache_dir__":
            return str(self.jit_cache.override_dir or (self.root / ".cache"))
        if key == "__sys_kv_disk_cache_dir__":
            return self.config.get("KV_DISK_CACHE_DIR", "").strip() or self.tr("system_path_disabled")
        if key == "__sys_jit_meta_file__":
            return str(self.jit_cache.meta_file)
        if key == "__sys_ui_state__":
            return str(self.ui_state_path)
        if key == "__sys_instance_file__":
            return str(self.instance_file)
        return self.config.get(key, "")

    def _clamp_system_fields(self) -> None:
        fields = self.system_fields()
        if not fields:
            self.system_field = 0
            self.system_scroll = 0
            return
        self.system_field = max(0, min(len(fields) - 1, self.system_field))
        self.system_scroll = max(0, min(max(0, len(fields) - 1), self.system_scroll))

    def _system_move(self, delta: int) -> None:
        fields = self.system_fields()
        if not fields:
            return
        self.system_field = max(0, min(len(fields) - 1, self.system_field + delta))

    def _system_info_scroll_by(self, delta: int) -> None:
        total = max(0, int(getattr(self, "_system_info_total", 0)))
        visible = max(1, int(getattr(self, "_system_info_visible", 1)))
        max_scroll = max(0, total - visible)
        current = max(0, min(max_scroll, int(getattr(self, "system_info_scroll", 0))))
        self.system_info_scroll = max(0, min(max_scroll, current + delta))

    def activate_system_setting(self, idx: int) -> None:
        category = self.current_system_category()
        fields = self.system_fields()
        if not (0 <= idx < len(fields)):
            return
        self.system_field = idx
        spec = fields[idx]
        if category in {"environment", "appearance"}:
            self._activate_field_spec(spec)
            return
        if spec.kind == "dir":
            self.open_dir_browser_for_spec(spec)
            return
        if spec.kind == "file":
            self.open_file_browser_for_spec(spec)
            return
        self.toast(self.tr("system_path_readonly"), "info")

    def _settings_move(self, delta: int) -> None:
        fields = self.settings_fields()
        if not fields:
            return
        self.settings_field = max(0, min(len(fields) - 1, self.settings_field + delta))

    def field_label(self, spec: data.FieldSpec) -> str:
        if spec.category == "advanced" and spec.key != "__custom_override__":
            return spec.key
        return data.field_label(self.lang, spec)

    def field_spec_for_key(self, key: str) -> data.FieldSpec | None:
        spec = data.FIELD_BY_KEY.get(key) or SYSTEM_PATH_SPEC_BY_KEY.get(key)
        return spec

    def picker_current_path(self, key: str) -> str:
        if key == "__sys_log_dir__":
            return str(self.base_log_dir)
        if key == "__sys_chat_save_dir__":
            return str(self.chat_save_dir())
        if key == "__sys_jit_cache_dir__":
            return str(self.jit_cache.override_dir or (self.root / ".cache"))
        if key == "__sys_kv_disk_cache_dir__":
            return self.config.get("KV_DISK_CACHE_DIR", "").strip()
        if key == "PROFILE_DIR":
            return self.config.get("PROFILE_DIR", "") or str(self.config.profile_dir or self.profile_dir)
        if key == "TEMPLATE_DIR":
            return self.config.get("TEMPLATE_DIR", "") or str(self.config.template_dir or self.template_dir)
        return self.config.get(key, "").strip()

    def field_display_value(self, spec: data.FieldSpec) -> tuple[str, str]:
        """Return (text, kind) where kind is normal/on/off/empty."""
        key = spec.key
        if key == "__ui_language__":
            return ("简体中文" if self.lang == "zh" else "English"), "normal"
        if key == "__ui_theme__":
            return self.theme_name, "normal"
        if key == "__ui_thought_lines__":
            return str(self.ui_state.thought_lines), "normal"
        if key == "__ui_monitor_interval__":
            return data.format_monitor_interval(self.ui_state.monitor_interval), "normal"
        if key == "__ui_auto_match__":
            return (self.tr("field_on") if self.ui_state.auto_match_profile else self.tr("field_off")), (
                "on" if self.ui_state.auto_match_profile else "off"
            )
        if key == "__ui_auto_chat__":
            return (self.tr("field_on") if self.ui_state.auto_open_chat else self.tr("field_off")), (
                "on" if self.ui_state.auto_open_chat else "off"
            )
        if key == "__custom_override__":
            text = self.custom_override_text()
            if text:
                return text, "normal"
            return self.tr("custom_overrides_entry_hint"), "normal"
        if key == "LIVE_METRICS":
            on = str(self.config.get("LIVE_METRICS", "1") or "1") != "0"
            return (self.tr("field_on") if on else self.tr("field_off")), ("on" if on else "off")
        if key == "SAFETY_DIAGNOSTICS":
            on = str(self.config.get("SAFETY_DIAGNOSTICS", "0") or "0") == "1"
            return (self.tr("field_on") if on else self.tr("field_off")), ("on" if on else "off")
        if key == data.MM_MAX_IMAGE_TOKENS_KEY:
            value = data.mm_max_image_tokens(self.config.get("MM_PROCESSOR_KWARGS", ""))
            if not value:
                return self.tr("settings_empty_hint"), "empty"
            return value, "normal"
        value = self.config.get(key, "")
        arch_mode = self.current_arch_mode()
        if data.field_disabled_for_arch(key, arch_mode):
            if value == "":
                return self.tr("settings_arch_disabled_empty"), "empty"
            return self.tr("arch_value_inactive", value=value), "disabled"
        if data.option_disabled_for_arch(key, value, arch_mode):
            fallback, _changed = data.effective_value_for_arch(key, value, arch_mode)
            if not fallback:
                return self.tr("arch_value_inactive", value=value), "disabled"
            return self.tr(
                "arch_value_inactive_fallback",
                value=value,
                fallback=fallback,
            ), "disabled"
        if key == "REPETITION_PENALTY":
            try:
                penalty = data.normalize_repetition_penalty(value)
            except ValueError:
                return value, "normal"
            if penalty == "0":
                return self.tr("field_off"), "off"
            return ("1.05" if penalty == "1" else penalty), "normal"
        if key in {"VLLM_SM75_PREFER_HUMMING", "DEEPSEEK_MARLIN"}:
            if value == "":
                return self.tr("settings_empty_hint"), "empty"
            if value == "1":
                return self.tr("field_on"), "normal"
            if value == "0":
                return self.tr("field_off"), "normal"
            return value, "normal"
        if spec.kind == "toggle":
            on = self.config.is_on(key, key == "ENABLE_PREFIX_CACHING")
            return (self.tr("field_on") if on else self.tr("field_off")), ("on" if on else "off")
        if value == "":
            return self.tr("settings_empty_hint"), "empty"
        return value, "normal"

    # -- numeric stepping + custom overrides -----------------------------------

    def _builtin_config_keys(self) -> set[str]:
        return (
            set(data.PROFILE_KEYS)
            | set(data.EXTRA_CONFIG_KEYS)
            | set(data.FIELD_BY_KEY)
            | set(data.PATH_KEYS)
            | set(data.META_KEYS)
            | set(data.BASIC_FLAG_KEYS)
            | {
                "MODEL_DIR",
                "MODEL_FAMILY",
                "QUANTIZATION",
                "SERVICE_SCOPE",
                "PROFILE_DIR",
                "TEMPLATE_DIR",
            }
        )

    def custom_override_keys(self) -> list[str]:
        builtin = self._builtin_config_keys()
        return sorted(
            key
            for key in self.config.values
            if re.match(r"^[A-Z][A-Z0-9_]*$", key)
            and key not in builtin
            and key not in data.META_KEYS
            and key != "launcher_state_version"
            and not key.startswith("LAST_")
        )

    def custom_override_text(self) -> str:
        return "; ".join(f"{key}={self.config.values.get(key, '')}" for key in self.custom_override_keys())

    def parse_custom_overrides(self, text: str) -> tuple[dict[str, str] | None, str]:
        raw = str(text or "").strip()
        if not raw:
            return {}, ""
        parts = re.split(
            r"[;\n]+(?=\s*-{0,2}[A-Za-z_][A-Za-z0-9_-]*\s*=)",
            raw.replace("\r\n", "\n").replace("\r", "\n"),
        )
        parsed: dict[str, str] = {}
        for part in parts:
            entry = part.strip()
            if not entry:
                continue
            if "=" not in entry:
                return None, self.tr("custom_overrides_invalid", entry=entry)
            raw_key, value = entry.split("=", 1)
            key = raw_key.strip()
            if key.startswith("--"):
                key = key[2:]
            key = key.upper().replace("-", "_")
            if not re.match(r"^[A-Z][A-Z0-9_]*$", key):
                return None, self.tr(
                    "custom_overrides_invalid_key",
                    name=raw_key.strip() or entry,
                )
            if key == "FORCE_SM75_FEATURES":
                return None, self.tr("arch_force_key_reserved")
            if key == "launcher_state_version" or key.startswith("LAST_") or key in data.META_KEYS:
                return None, self.tr("custom_overrides_invalid_key", name=key)
            parsed[key] = value.strip()
        return parsed, ""

    def validate_custom_overrides(self, text: str) -> tuple[bool, Any]:
        parsed, error = self.parse_custom_overrides(text)
        if parsed is None:
            return False, error
        return True, "; ".join(f"{key}={value}" for key, value in parsed.items())

    def apply_custom_overrides(self, text: str) -> None:
        parsed, error = self.parse_custom_overrides(text)
        if parsed is None:
            self.toast(error, "danger")
            return
        arch_mode = self.current_arch_mode()
        blocked = sorted(
            key
            for key, value in parsed.items()
            if data.field_disabled_for_arch(key, arch_mode)
            or data.option_disabled_for_arch(key, value, arch_mode)
        )
        if blocked:
            self.toast(
                self.tr("arch_custom_override_blocked", keys=", ".join(blocked)),
                "warn",
                ttl=5.0,
            )
            return
        old_keys = set(self.custom_override_keys())
        for key in old_keys - set(parsed):
            self.config.values.pop(key, None)
            self.config.explicit.discard(key)
        for key, value in parsed.items():
            self.config.set(key, value, explicit=True)
        if "GPU_DEVICES" in parsed:
            self._apply_config_gpu_selection()
            self.reconcile_topology(save=False)
        if hasattr(self.config, "_known_keys"):
            self.config._known_keys = None
        self.config.save_state()
        self.ui_state.save()
        self._after_config_changed()
        self.toast(self.tr("custom_overrides_saved", count=len(parsed)), "ok")

    def open_custom_override_modal(self) -> None:
        self.open_input_modal(
            self.tr("custom_overrides_title"),
            self.tr("custom_overrides_label"),
            self.custom_override_text(),
            self.apply_custom_overrides,
            validator=self.validate_custom_overrides,
            placeholder="VLLM_FOO=1; MY_CUSTOM=value",
        )

    def setting_is_numeric(self, spec: data.FieldSpec) -> bool:
        if spec.key == "__custom_override__":
            return False
        if spec.key == "__ui_thought_lines__":
            return True
        if spec.kind in {"int", "float"}:
            return True
        if spec.category == "advanced" and spec.kind == "text":
            value = self.config.get(spec.key, "").strip()
            return bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value))
        return False

    def setting_step_value(self, spec: data.FieldSpec, direction: int) -> str | None:
        if spec.key == "__ui_thought_lines__":
            current = int(self.ui_state.thought_lines)
            new_value = max(1, min(12, current + direction))
            return str(new_value) if new_value != current else None
        key = spec.key
        if key == data.MM_MAX_IMAGE_TOKENS_KEY:
            current = data.mm_max_image_tokens(self.config.get("MM_PROCESSOR_KWARGS", ""))
            return data.step_numeric_value(key, current, direction, kind="int")
        current = self.config.get(key, "")
        if spec.category == "advanced" and spec.kind not in {"int", "float"}:
            current_clean = current.strip()
            if not current_clean:
                return "1" if direction > 0 else None
            kind = "float" if ("." in current_clean or "e" in current_clean.lower()) else "int"
            return data.step_numeric_value(key, current_clean, direction, kind=kind, allow_generic=True)
        return self.setting_step_text(spec, current, direction)

    def setting_step_text(self, spec: data.FieldSpec, text: str, direction: int) -> str | None:
        if spec.key == "__ui_thought_lines__":
            try:
                current = int(str(text).strip())
            except ValueError:
                current = int(self.ui_state.thought_lines)
            new_value = max(1, min(12, current + direction))
            return str(new_value) if new_value != current else None
        if spec.key == data.MM_MAX_IMAGE_TOKENS_KEY:
            return data.step_numeric_value(spec.key, str(text or ""), direction, kind="int")
        if spec.category == "advanced" and spec.kind not in {"int", "float"}:
            clean = str(text or "").strip()
            kind = "float" if ("." in clean or "e" in clean.lower()) else "int"
            return data.step_numeric_value(spec.key, clean, direction, kind=kind, allow_generic=True)
        if (
            spec.key == "NEMO_FLASHINFER_STAGING_MIB"
            and not text.strip()
            and direction > 0
            and self.config.get("KV_CACHE_DTYPE") == "nvfp4"
        ):
            return "64"
        return data.step_numeric_value(spec.key, str(text or ""), direction, kind=spec.kind)

    def step_setting(self, idx: int, direction: int) -> bool:
        fields = self.settings_fields()
        if not (0 <= idx < len(fields)):
            return False
        self.settings_field = idx
        spec = fields[idx]
        if self.is_setting_disabled(spec):
            self.toast(self.tr("arch_field_disabled_toast"), "warn")
            return True
        if not self.setting_is_numeric(spec):
            return False
        new_value = self.setting_step_value(spec, direction)
        if new_value is None:
            return False
        if spec.key == "__ui_thought_lines__":
            try:
                self.ui_state.thought_lines = max(1, min(12, int(new_value)))
            except ValueError:
                return False
            self.ui_state.save()
            self.toast(self.tr("field_stepped", label=self.field_label(spec), value=new_value), "info")
            return True
        current = self.config.get(spec.key, "")
        if new_value == current:
            return False
        self.apply_config_value(spec.key, new_value, explicit=True)
        self.toast(self.tr("field_stepped", label=self.field_label(spec), value=new_value), "info")
        return True

    def activate_setting(self, idx: int) -> None:
        fields = self.settings_fields()
        if not (0 <= idx < len(fields)):
            return
        self.settings_field = idx
        self._activate_field_spec(fields[idx])

    def _activate_field_spec(self, spec: data.FieldSpec) -> None:
        if self.is_setting_disabled(spec):
            self.toast(self.tr("arch_field_disabled_toast"), "warn")
            return
        if spec.key == "__custom_override__":
            self.open_custom_override_modal()
            return
        if spec.kind == "toggle":
            self.toggle_setting(spec)
            return
        if spec.kind == "draft":
            self.models_mode = "draft"
            self.models_return_page = "settings"
            self._init_browser("draft")
            self.switch_page("models")
            return
        if spec.kind == "choice":
            self.open_choice_for_spec(spec)
            return
        if spec.kind == "dir":
            self.open_dir_browser_for_spec(spec)
            return
        if spec.kind == "file":
            self.open_file_browser_for_spec(spec)
            return
        if spec.kind in {"int", "float"}:
            self.open_input_for_spec(spec)
            return
        self.open_input_for_spec(spec)

    def toggle_setting(self, spec: data.FieldSpec) -> None:
        key = spec.key
        if key == "__ui_auto_match__":
            self.ui_state.auto_match_profile = not self.ui_state.auto_match_profile
            self.ui_state.save()
            self.toast(self.tr("auto_match_on" if self.ui_state.auto_match_profile else "auto_match_off"), "ok")
            return
        if key == "__ui_auto_chat__":
            self.ui_state.auto_open_chat = not self.ui_state.auto_open_chat
            self.ui_state.save()
            return
        if key == "LIVE_METRICS":
            new_on = str(self.config.get("LIVE_METRICS", "1") or "1") == "0"
            self.config.set("LIVE_METRICS", "1" if new_on else "0")
            self.ui_state.live_metrics = new_on
            self.config.save_state()
            self.ui_state.save()
            self.toast(self.tr("toast_metrics_live" if new_on else "toast_metrics_off"), "ok")
            return
        if key == "SAFETY_DIAGNOSTICS":
            new_on = str(self.config.get("SAFETY_DIAGNOSTICS", "0") or "0") != "1"
            self.config.set("SAFETY_DIAGNOSTICS", "1" if new_on else "0")
            self.config.save_state()
            self.toast(data.translate(self.lang, "setting_edited").format(key=key), "ok")
            return
        current = self.config.is_on(key, key == "ENABLE_PREFIX_CACHING")
        self.apply_config_value(key, "0" if current else "1")

    def open_choice_for_spec(self, spec: data.FieldSpec) -> None:
        key = spec.key
        current = ""
        if key == "__ui_language__":
            current = self.lang
        elif key == "__ui_theme__":
            current = self.theme_name
        elif key == "__ui_monitor_interval__":
            current = f"{data.normalize_monitor_interval(self.ui_state.monitor_interval):g}"
        else:
            current = self.config.get(key, "")
        family = self.config.effective_family()
        options = list(data.field_options_for_family(key, family, spec.options))
        arch_mode = self.current_arch_mode()
        if data.field_disabled_for_arch(key, arch_mode):
            self.toast(self.tr("arch_field_disabled_toast"), "warn")
            return
        if arch_mode == "mainline_compat":
            options = [
                option
                for option in options
                if not data.option_disabled_for_arch(key, option, arch_mode)
            ]
            current, _changed = data.effective_value_for_arch(key, current, arch_mode)
        if current and current not in options:
            options.insert(0, current)
        items: list[tuple[Any, str, str]] = []
        for option in options:
            label = option
            if option == "":
                label = self.tr("field_default")
            elif key in {"VLLM_SM75_PREFER_HUMMING", "DEEPSEEK_MARLIN"} and option in {"0", "1"}:
                label = self.tr("field_on" if option == "1" else "field_off")
            elif key == "__ui_language__":
                label = "English" if option == "en" else "简体中文"
            elif key == "__ui_theme__":
                label = option
            elif key == "__ui_monitor_interval__":
                label = data.format_monitor_interval(option)
            items.append((option, label, ""))
        items.append(("__custom__", self.tr("field_custom"), ""))
        try:
            selected = options.index(current)
        except ValueError:
            selected = 0

        def choose(value: Any) -> None:
            if value == "__custom__":
                self.open_input_for_spec(spec, initial=current)
                return
            if key == "__ui_language__":
                self.lang = "zh" if value == "zh" else "en"
                self.ui_state.lang = self.lang
                self.ui_state.save()
                self.toast(self.tr("language_switched"), "ok")
            elif key == "__ui_theme__":
                self.theme_name = value if value in ui.THEMES else ui.DEFAULT_THEME
                self.theme = ui.get_theme(self.theme_name)
                self.ui_state.theme = self.theme_name
                self.ui_state.save()
                self.toast(f"{self.tr('theme_switched')}: {self.theme_name}", "ok")
            elif key == "__ui_monitor_interval__":
                seconds = self.set_monitor_interval(value)
                self.toast(
                    self.tr(
                        "field_stepped",
                        label=self.field_label(spec),
                        value=data.format_monitor_interval(seconds),
                    ),
                    "info",
                )
            else:
                self.apply_config_value(key, str(value))

        self.open_choice_modal(self.tr("field_choose", label=self.field_label(spec)), items, choose, selected=selected)

    def open_input_for_spec(self, spec: data.FieldSpec, initial: str | None = None) -> None:
        key = spec.key
        if self.is_setting_disabled(spec):
            self.toast(self.tr("arch_field_disabled_toast"), "warn")
            return
        if initial is None:
            _, display_kind = self.field_display_value(spec)
            initial = self.config.get(key, "") if spec.category != "advanced" else self.config.get(key, "")
            if key == data.MM_MAX_IMAGE_TOKENS_KEY:
                initial = data.mm_max_image_tokens(self.config.get("MM_PROCESSOR_KWARGS", ""))
            if spec.kind == "float":
                initial = self.config.get(key, "")
            if spec.kind == "int" and key == "__ui_thought_lines__":
                initial = str(self.ui_state.thought_lines)
            if key == "__ui_monitor_interval__":
                initial = f"{data.normalize_monitor_interval(self.ui_state.monitor_interval):g}"
        validator: Callable[[str], tuple[bool, Any]] | None = None
        optional_int_keys = {
            "KV_CACHE_MIB",
            "LONG_PREFILL_TOKEN_THRESHOLD",
            "DECODE_CONTEXT_PARALLEL_SIZE",
            "QWEN4_MOE_TOP_K",
            "NEMO_KV_GPU_MIB",
            "MUSE_INT4_FLASHINFER_STAGING_MIB",
            "NEMO_FLASHINFER_STAGING_MIB",
            "NEMO_INDEXER_PREFILL_MAX_TOKENS",
            "SPECULATIVE_TOKENS",
            "PREFILL_SCHEDULE_INTERVAL",
            "GGUF_QSA_CPU_GIB",
            "GGUF_QSA_GPU_MIB",
            "GGUF_EXPERT_CPU_GIB",
            "GGUF_EXPERT_CACHE_SLOTS",
            "SPECULATIVE_DRAFT_TP_SIZE",
            "MM_IMAGE_LIMIT",
            data.MM_MAX_IMAGE_TOKENS_KEY,
        }
        partition_rules = {
            "QWEN4_PP_LAYER_PARTITION": (2, 40, "field_invalid_qwen4_partition"),
            "MUSE_PP_LAYER_PARTITION": (2, 52, "field_invalid_muse_partition"),
            "NEMO_PP_LAYER_PARTITION": (4, 40, "field_invalid_nemo_partition"),
        }
        if key == "__ui_monitor_interval__":
            def _val_monitor_interval(value: str) -> tuple[bool, Any]:
                text = value.strip()
                try:
                    number = float(text)
                except ValueError:
                    return False, self.tr("field_invalid_float")
                if not math.isfinite(number) or not (
                    data.MONITOR_INTERVAL_MIN
                    <= number
                    <= data.MONITOR_INTERVAL_MAX
                ):
                    return False, self.tr("field_invalid_monitor_interval")
                return True, f"{number:g}"

            validator = _val_monitor_interval
        elif spec.kind == "int":
            def _val_int(value: str) -> tuple[bool, Any]:
                text = value.strip()
                if text == "" and (spec.category == "advanced" or key in optional_int_keys):
                    return True, ""
                if text == "":
                    return False, self.tr("field_required")
                try:
                    number = int(text)
                except ValueError:
                    return False, self.tr("field_invalid_int")
                if key == "__ui_thought_lines__":
                    number = max(1, min(12, number))
                if key in {
                    "KV_DISK_CPU_BYTES",
                    "QWEN4_MOE_TOP_K",
                    "SPECULATIVE_DRAFT_TP_SIZE",
                    "MUSE_INT4_FLASHINFER_STAGING_MIB",
                    "NEMO_FLASHINFER_STAGING_MIB",
                    "NEMO_INDEXER_PREFILL_MAX_TOKENS",
                } and number <= 0:
                    return False, self.tr("field_positive_int")
                if key in {
                    "KV_CACHE_MIB",
                    "NEMO_KV_GPU_MIB",
                    "LONG_PREFILL_TOKEN_THRESHOLD",
                    "DECODE_CONTEXT_PARALLEL_SIZE",
                    "PREFILL_SCHEDULE_INTERVAL",
                    "GGUF_QSA_CPU_GIB",
                    "GGUF_QSA_GPU_MIB",
                    "GGUF_EXPERT_CPU_GIB",
                    "GGUF_EXPERT_CACHE_SLOTS",
                    "MM_IMAGE_LIMIT",
                    data.MM_MAX_IMAGE_TOKENS_KEY,
                } and number < 0:
                    return False, self.tr("field_positive_int")
                return True, str(number)
            validator = _val_int
        elif key in partition_rules:
            count, total, error_key = partition_rules[key]

            def _val_partition(value: str) -> tuple[bool, Any]:
                text = value.strip()
                if text == "":
                    return True, ""
                parts = [part.strip() for part in text.split(",")]
                if len(parts) != count or any(not part.isdigit() or int(part) <= 0 for part in parts):
                    return False, self.tr(error_key)
                if sum(int(part) for part in parts) != total:
                    return False, self.tr(error_key)
                return True, ",".join(str(int(part)) for part in parts)

            validator = _val_partition
        elif key == "REPETITION_PENALTY":
            def _val_penalty(value: str) -> tuple[bool, Any]:
                try:
                    return True, data.normalize_repetition_penalty(value)
                except ValueError:
                    return False, self.tr("field_repetition_penalty")
            validator = _val_penalty
        elif spec.kind == "float":
            def _val_float(value: str) -> tuple[bool, Any]:
                text = value.strip()
                if text == "":
                    return False, self.tr("field_required")
                try:
                    number = float(text)
                except ValueError:
                    return False, self.tr("field_invalid_float")
                return True, f"{number:g}"
            validator = _val_float
        else:
            def _val_text(value: str) -> tuple[bool, Any]:
                return True, value.strip()
            validator = _val_text

        def confirm(value: str) -> None:
            if key == "__ui_monitor_interval__":
                seconds = self.set_monitor_interval(float(value))
                self.toast(
                    self.tr(
                        "field_stepped",
                        label=self.field_label(spec),
                        value=data.format_monitor_interval(seconds),
                    ),
                    "info",
                )
                return
            if key == "__ui_thought_lines__":
                try:
                    self.ui_state.thought_lines = max(1, min(12, int(float(value))))
                except ValueError:
                    return
                self.ui_state.save()
                return
            if spec.category == "advanced":
                self.apply_config_value(key, value, explicit=True)
            else:
                self.apply_config_value(key, value)

        label = self.field_label(spec)
        step_callback = None
        if self.setting_is_numeric(spec):
            step_callback = lambda direction, current: self.setting_step_text(spec, current, direction)
        self.open_input_modal(
            self.tr("field_edit", label=label),
            label,
            initial,
            confirm,
            validator=validator,
            step=step_callback,
        )

    def apply_config_value(self, key: str, value: str, *, explicit: bool = True) -> None:
        if key == "FORCE_SM75_FEATURES":
            self.toast(self.tr("arch_force_key_reserved"), "warn")
            return
        arch_mode = self.current_arch_mode()
        if data.field_disabled_for_arch(key, arch_mode):
            self.toast(self.tr("arch_field_disabled_toast"), "warn")
            return
        if data.option_disabled_for_arch(key, value, arch_mode):
            self.toast(self.tr("arch_option_disabled_toast"), "warn")
            return
        if key == data.MM_MAX_IMAGE_TOKENS_KEY:
            updated = data.set_mm_max_image_tokens(
                self.config.get("MM_PROCESSOR_KWARGS", ""), value
            )
            self.config.set("MM_PROCESSOR_KWARGS", updated, explicit=True)
            self.config.save_state()
            self.ui_state.save()
            self._after_config_changed()
            return
        if key == "ENABLE_PREFIX_CACHING":
            # Keep a single canonical prefix-cache toggle in the UI/state.
            self.config.values.pop("DISABLE_PREFIX_CACHING", None)
            self.config.explicit.discard("DISABLE_PREFIX_CACHING")
            self.config.state_raw.pop("DISABLE_PREFIX_CACHING", None)
        if key == "CUSTOM_ALL_REDUCE_MODE":
            # The legacy boolean and the mode cannot be combined in launcher.sh.
            self.config.values.pop("DISABLE_CUSTOM_ALL_REDUCE", None)
            self.config.explicit.discard("DISABLE_CUSTOM_ALL_REDUCE")
            self.config.state_raw.pop("DISABLE_CUSTOM_ALL_REDUCE", None)
        elif key == "DISABLE_CUSTOM_ALL_REDUCE":
            self.config.values.pop("CUSTOM_ALL_REDUCE_MODE", None)
            self.config.explicit.discard("CUSTOM_ALL_REDUCE_MODE")
            self.config.state_raw.pop("CUSTOM_ALL_REDUCE_MODE", None)
        if key == "PROFILE_DIR":
            resolved = Path(value).expanduser().resolve() if value else None
            self.config.set(key, value)
            if resolved is not None:
                self.config.profile_dir = resolved
                self.profile_dir = resolved
                self.instances.profile_dir = resolved
                self.ui_state.path_overrides["PROFILE_DIR"] = str(resolved)
            self.config.scan_profiles()
            self.config.profile_dir = Path(self.profile_dir)
            self.profile_selected_path = None
            self.profile_tree_selected = None
            self.profile_cwd = ""
        elif key == "TEMPLATE_DIR":
            resolved = Path(value).expanduser().resolve() if value else None
            self.config.set(key, value)
            if resolved is not None:
                self.config.template_dir = resolved
                self.template_dir = resolved
                self.instances.template_dir = resolved
                self.ui_state.path_overrides["TEMPLATE_DIR"] = str(resolved)
        else:
            self.config.set(key, value, explicit=explicit)
        if key == "GPU_DEVICES":
            self._apply_config_gpu_selection()
            self.reconcile_topology(save=False)
        self.config.save_state()
        self.ui_state.save()
        self._after_config_changed()

    def apply_log_directory(self, value: str) -> None:
        target = Path(value).expanduser()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        if not target.is_dir():
            self.toast(self.tr("model_scan_failed"), "warn")
            return
        new_base = target.resolve()
        new_state = new_base / "start-manager.state"
        if new_base == self.base_log_dir and new_state == self.base_state_file:
            return
        self.base_log_dir = new_base
        self.base_state_file = new_state
        for record in self.instances.records:
            if record.is_main:
                new_log = new_base
                new_record_state = new_state
            else:
                new_log = new_base / "instances" / record.id
                new_record_state = new_log / "start-manager.state"
            try:
                new_log.mkdir(parents=True, exist_ok=True)
                old_state = record.state_file
                if old_state.is_file() and old_state != new_record_state and not new_record_state.exists():
                    shutil.copy2(old_state, new_record_state)
            except OSError:
                pass
            record.log_dir = new_log
            record.state_file = new_record_state
        self.instances.base_log_dir = new_base
        self.instances.base_state_file = new_state
        self.instances.save()
        active = self.instances.active()
        self.log_dir = active.log_dir
        self.state_file = active.state_file
        self.config.log_dir = self.log_dir
        self.config.state_file = self.state_file
        self.config.save_state()
        self._replace_controller()
        self.ui_state.path_overrides["LOG_DIR"] = str(new_base)
        self.ui_state.path_overrides["STATE_FILE"] = str(new_state)
        self.ui_state.save()
        self.refresh_views_snapshot()

    def apply_jit_cache_directory(self, value: str) -> None:
        target = Path(value).expanduser()
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        if not target.is_dir():
            self.toast(self.tr("model_scan_failed"), "warn")
            return
        resolved = target.resolve()
        self.jit_cache.set_override_dir(resolved)
        self.ui_state.path_overrides["JIT_CACHE_DIR"] = str(resolved)
        self.ui_state.save()
        self._cache_next_scan = 0.0
        self._refresh_cache_entries(force=True)

    def _after_config_changed(self, *, profile: bool = False) -> None:
        if profile:
            self._sync_profile_selection()
        self.ensure_chat_slots()

    # -- multi-instance actions -----------------------------------------------

    def open_new_instance_modal(self) -> None:
        model = self.config.get("MODEL_DIR", "")
        if not model or not Path(model).is_dir():
            self.open_message_modal(
                self.tr("instances_new"),
                [self.tr("instances_need_model")],
                [(self.tr("nav_models"), lambda: self.open_models_from_home()), (self.tr("close"), None)],
            )
            return
        base = self.config.get("SERVED_NAME", "") or Path(model).name or "instance"
        self.open_input_modal(
            self.tr("instances_new"),
            self.tr("instances_name_label"),
            f"{base}-2",
            self.create_instance_from_current,
        )

    def create_instance_from_current(self, name: str) -> None:
        model = self.config.get("MODEL_DIR", "")
        if not model or not Path(model).is_dir():
            self.toast(self.tr("instances_need_model"), "warn")
            return
        self.config.save_state()
        desired = len(self.selected_gpus)
        if desired <= 0:
            desired = self.config.get_int("TP_SIZE", 1) or 1
            desired = max(1, desired * max(1, self.config.get_int("PP_SIZE", 1)))
        reserved = self.instance_reserved_gpus()
        all_indices = [gpu.index for gpu in self.gpus]
        if not all_indices:
            top = max({0, *reserved, *self.selected_gpus})
            all_indices = list(range(0, max(8, top + 1)))
        free = [index for index in all_indices if index not in reserved]
        if len(free) < desired:
            self.open_message_modal(
                self.tr("instances_new"),
                [self.tr("instances_no_free_gpu"), self.tr("instances_copy_hint")],
                [(self.tr("close"), None)],
            )
            return
        chosen = free[:desired]
        port = self.next_instance_port()
        snapshot = self.config.snapshot()
        try:
            record = self.instances.create_from_snapshot(
                name,
                snapshot,
                port=str(port),
                gpu_devices=data.format_devices(chosen),
            )
        except OSError as exc:
            self.toast(str(exc), "danger")
            return
        self.switch_instance(record.id, open_page=True)
        self.toast(self.tr("instances_created", name=record.name), "ok", ttl=4.5)

    def open_rename_instance_modal(self) -> None:
        record = self.instances.active()
        current = record.name

        def confirm(name: str) -> None:
            name = name.strip()
            if not name:
                return
            if self.instances.rename(record.id, name):
                self._instance_cache_at = 0.0
                self.toast(self.tr("instances_renamed"), "ok")

        self.open_input_modal(self.tr("instances_rename"), self.tr("instances_name_label"), current, confirm)

    def open_delete_instance_confirm(self) -> None:
        record = self.instances.active()
        if record.is_main:
            self.open_message_modal(
                self.tr("instances_delete"),
                [self.tr("instances_cannot_delete_main")],
                [(self.tr("close"), None)],
            )
            return
        if self.instances.is_running(record):
            self.open_message_modal(
                self.tr("instances_delete"),
                [self.tr("instances_delete_confirm_body", name=self.instance_display_name(record))],
                [(self.tr("instances_stop"), lambda: self.open_stop_confirm()), (self.tr("close"), None)],
            )
            return

        def do_delete() -> None:
            ok, message = self.instances.delete(record.id)
            if not ok:
                self.toast(message, "danger")
                return
            self.switch_instance("main", open_page=True)
            self.toast(self.tr("instances_deleted"), "ok")

        self.open_confirm_modal(
            self.tr("instances_delete_confirm_title"),
            self.tr("instances_delete_confirm_body", name=self.instance_display_name(record)),
            do_delete,
            confirm_key="instances_delete",
            danger=True,
        )

    # -- instance preset actions ---------------------------------------------

    def open_save_preset_modal(self) -> None:
        model = self.config.get("MODEL_DIR", "")
        base = self.config.get("SERVED_NAME", "") or (Path(model).name if model else "")
        port = self.config.get("PORT", "") or "8000"
        default = f"{base}-{port}" if base else "instance-preset"

        def confirm(name: str) -> None:
            name = name.strip()
            if not name:
                return
            existing = next(
                (info for info in self.preset_store.list() if info.name.casefold() == name.casefold()),
                None,
            )
            if existing is not None:
                self.open_confirm_modal(
                    self.tr("presets_overwrite_title"),
                    self.tr("presets_overwrite_body", name=name),
                    lambda: self._do_save_preset(name),
                )
            else:
                self._do_save_preset(name)

        self.open_input_modal(
            self.tr("presets_save_title"),
            self.tr("presets_name_label"),
            default,
            confirm,
        )

    def _do_save_preset(self, name: str) -> None:
        try:
            info = self.config.save_instance_preset(self.preset_store, name)
        except data.PresetError as exc:
            self.toast(str(exc), "danger")
            return
        self.toast(self.tr("presets_saved", name=info.name), "ok", ttl=4.5)

    def open_load_preset_modal(self) -> None:
        infos = self.preset_store.list()
        if not infos:
            self.open_message_modal(
                self.tr("presets_load_title"),
                [self.tr("presets_empty", path=str(self.preset_store.root))],
                [
                    (self.tr("presets_import"), self.open_import_preset_modal),
                    (self.tr("close"), None),
                ],
            )
            return
        items: list[tuple[Any, str, str]] = []
        for info in infos:
            model = Path(info.model_dir).name if info.model_dir else "-"
            endpoint = f":{info.port}" if info.port else "-"
            if info.service_scope:
                endpoint += f" ({info.service_scope})"
            profile = info.profile or "manual"
            items.append((info.id, info.name, f"{model} · {endpoint} · {profile}"))
        self.open_choice_modal(
            self.tr("presets_load_title"),
            items,
            self.apply_instance_preset,
            subtitle=self.tr("presets_load_subtitle"),
        )

    def open_import_preset_modal(self) -> None:
        def validator(value: str) -> tuple[bool, Any]:
            text = value.strip()
            if not text:
                return False, self.tr("presets_import_hint")
            path = Path(text).expanduser()
            if not path.is_file():
                return False, self.tr("presets_import_missing", path=path)
            return True, str(path)

        self.open_input_modal(
            self.tr("presets_import_title"),
            self.tr("presets_import_label"),
            "",
            self._do_import_preset,
            validator=validator,
            placeholder=self.tr("presets_import_hint"),
        )

    def _do_import_preset(self, path: str) -> None:
        try:
            info, _existed = self.preset_store.import_file(path, overwrite=True)
        except data.PresetError as exc:
            self.toast(str(exc), "danger")
            return
        self.toast(self.tr("presets_imported", name=info.name), "ok", ttl=4.5)
        self.apply_instance_preset(info.id)

    def apply_instance_preset(self, name_or_path: str) -> None:
        try:
            payload = self.preset_store.load(name_or_path)
        except data.PresetError as exc:
            self.toast(str(exc), "danger")
            return
        display_name = str(payload.get("name") or name_or_path)
        record = self.instances.active()
        running = self.instances.is_running(record) or (
            bool(self.launch_info.get("running"))
            and getattr(self, "_launch_instance_id", "") == record.id
        )
        if running:
            self.open_confirm_modal(
                self.tr("presets_running_confirm_title"),
                self.tr(
                    "presets_running_confirm_body",
                    name=self.instance_display_name(record),
                    preset=display_name,
                ),
                lambda: self._do_apply_instance_preset(name_or_path),
            )
            return
        self._do_apply_instance_preset(name_or_path)

    def _do_apply_instance_preset(self, name_or_path: str) -> None:
        try:
            info = self.config.load_instance_preset(self.preset_store, name_or_path)
        except data.PresetError as exc:
            self.toast(str(exc), "danger")
            return
        self._apply_config_gpu_selection()
        self.profile_selected_path = None
        self._sync_profile_selection()
        self.ensure_chat_slots()
        self._instance_cache_at = 0.0
        self.controller.request_refresh()
        self.refresh_views_snapshot()
        record = self.instances.active()
        if self.instances.is_running(record):
            self.toast(
                self.tr("presets_loaded", name=info.name) + " — " + self.tr("presets_load_restart"),
                "ok",
                ttl=5.0,
            )
        else:
            self.toast(self.tr("presets_loaded", name=info.name), "ok", ttl=4.5)

    # -- JIT cache actions ----------------------------------------------------

    def cache_entries(self) -> list[data.JitCacheEntry]:
        return self._refresh_cache_entries(force=False)

    def move_cache_selection(self, delta: int) -> None:
        entries = self._refresh_cache_entries(force=False)
        if not entries:
            self.cache_selected_sha = None
            return
        current = 0
        for idx, entry in enumerate(entries):
            if entry.sha == self.cache_selected_sha:
                current = idx
                break
        current = max(0, min(len(entries) - 1, current + delta))
        self.cache_selected_sha = entries[current].sha
        self.cache_scroll = current

    def bind_selected_cache(self) -> None:
        entry = self.selected_cache_entry()
        if entry is None:
            self.toast(self.tr("cache_empty"), "info")
            return
        bound = self.jit_cache.bind(entry.path, self.config)
        if bound is None:
            self.toast(self.tr("cache_empty"), "warn")
            return
        self.cache_selected_sha = bound.sha
        self._refresh_cache_entries(force=True)
        self.toast(self.tr("cache_bound", sha=bound.short_sha), "ok")

    def reuse_selected_cache(self) -> None:
        entry = self.selected_cache_entry()
        if entry is None:
            self.toast(self.tr("cache_empty"), "info")
            return
        snapshot = self.jit_cache.reuse_config(entry)
        if snapshot is None:
            self.toast(self.tr("cache_no_config"), "warn")
            return
        self.config.apply_snapshot(snapshot, save=True)
        self.config.scan_profiles()
        self._apply_config_gpu_selection()
        self.profile_selected_path = None
        self._sync_profile_selection()
        self.ensure_chat_slots()
        self._instance_cache_at = 0.0
        self.controller.request_refresh()
        self.toast(self.tr("cache_reused", sha=entry.short_sha), "ok", ttl=4.5)

    def delete_selected_cache(self) -> None:
        entry = self.selected_cache_entry()
        if entry is None:
            self.toast(self.tr("cache_empty"), "info")
            return

        def do_delete() -> None:
            ok, message = self.jit_cache.delete(entry.sha)
            if not ok:
                self.toast(message, "danger")
                return
            self.cache_selected_sha = None
            self._refresh_cache_entries(force=True)
            self.toast(self.tr("cache_deleted"), "ok")

        self.open_confirm_modal(
            self.tr("cache_delete_confirm_title"),
            self.tr("cache_delete_confirm_body", sha=entry.short_sha, path=str(entry.path)),
            do_delete,
            confirm_key="cache_delete",
            danger=True,
        )

    def clear_all_caches(self) -> None:
        entries = self._refresh_cache_entries(force=True)
        if not entries:
            self.toast(self.tr("cache_empty"), "info")
            return
        total = sum(entry.size_bytes for entry in entries)

        def do_clear() -> None:
            deleted, errors = self.jit_cache.clear_all()
            self.cache_selected_sha = None
            self._refresh_cache_entries(force=True)
            if errors:
                self.toast(errors[0], "danger")
            elif deleted:
                self.toast(self.tr("cache_cleared"), "ok")

        self.open_confirm_modal(
            self.tr("cache_clear_confirm_title"),
            self.tr("cache_clear_confirm_body", count=len(entries), size=data.format_bytes(total)),
            do_clear,
            confirm_key="cache_clear",
            danger=True,
        )

    # -- update actions -------------------------------------------------------

    def check_update(self, *, auto: bool = False) -> None:
        self.ui_state.update_channel = data.normalize_update_channel(self.update_manager.channel)
        if self.update_manager.check_async():
            self._update_was_checking = True
            self._update_check_auto = auto
        elif not auto:
            self.toast(self.tr("update_busy"), "info")

    def auto_check_update(self) -> bool:
        if not self.ui_state.update_auto_check:
            return False
        self.check_update(auto=True)
        return self._update_was_checking

    def toggle_update_auto_check(self) -> None:
        self.ui_state.update_auto_check = not self.ui_state.update_auto_check
        self.ui_state.save()
        key = "update_auto_enabled" if self.ui_state.update_auto_check else "update_auto_disabled"
        self.toast(self.tr(key), "ok")

    def update_channel_label(self, snapshot: dict[str, Any] | None = None) -> str:
        snap = snapshot or self.update_manager.snapshot()
        channel = data.normalize_update_channel(
            snap.get("channel") or self.update_manager.channel
        )
        if channel == "dev":
            ref = str(snap.get("dev_ref") or data.UPDATE_DEV_REF_DEFAULT)
            return self.tr("update_channel_dev_with_ref", ref=ref)
        return self.tr("update_channel_stable")

    def set_update_channel(self, channel: str, *, check: bool = True) -> bool:
        normalized = data.normalize_update_channel(channel)
        if self.update_manager.checking or self.update_manager.running:
            self.toast(self.tr("update_channel_busy"), "info")
            return False
        previous = data.normalize_update_channel(self.update_manager.channel)
        if normalized != previous:
            if not self.update_manager.set_channel(normalized):
                self.toast(self.tr("update_channel_busy"), "info")
                return False
            self._update_prompt_pending = None
            label = (
                self.tr(
                    "update_channel_dev_with_ref",
                    ref=str(self.update_manager.snapshot().get("dev_ref") or data.UPDATE_DEV_REF_DEFAULT),
                )
                if normalized == "dev"
                else self.tr("update_channel_stable")
            )
            self.toast(self.tr("update_channel_set", channel=label), "ok")
        self.ui_state.update_channel = normalized
        self.ui_state.save()
        if check:
            self.check_update()
        return True

    def open_update_notes(self, snapshot: dict[str, Any] | None = None) -> None:
        snap = dict(snapshot or self.update_manager.snapshot())
        notes = str(snap.get("release_notes") or "").strip()
        available = bool(snap.get("available"))
        if not notes and not available:
            self.toast(self.tr("update_notes_unavailable"), "info")
            return
        version = str(snap.get("remote_version") or snap.get("local_version") or "-")
        release_name = str(snap.get("release_name") or "").strip()
        release_url = str(snap.get("release_url") or "").strip()
        lines: list[str] = []
        if release_name and release_name not in {version, f"v{version}"}:
            lines.append(release_name)
        if release_url:
            lines.append(release_url)
        if lines:
            lines.append("")
        if notes:
            lines.extend(notes.splitlines())
        else:
            lines.append(self.tr("update_notes_empty"))
        buttons: list[tuple[str, Callable[[], None] | None]] = [(self.tr("update_later"), None)]
        if available and snap.get("script"):
            buttons.append(
                (self.tr("update_install"), lambda: self.open_update_confirm(build=False))
            )
        self.modal = {
            "kind": "notes",
            "title": self.tr("update_notes_title", version=version),
            "lines": lines,
            "buttons": buttons,
            "selected": 1 if len(buttons) > 1 else 0,
            "scroll": 0,
        }

    def open_update_confirm(self, build: bool = False) -> None:
        snapshot = self.update_manager.snapshot()
        if not snapshot.get("script"):
            self.toast(self.tr("update_no_script"), "danger")
            return
        if snapshot.get("running"):
            self.toast(self.tr("update_busy"), "info")
            return
        body_key = "update_confirm_build_body" if build else "update_confirm_body"
        channel_label = self.update_channel_label(snapshot)
        self.open_confirm_modal(
            self.tr("update_confirm_title"),
            self.tr(body_key, channel=channel_label),
            lambda: self.start_update(build=build),
            confirm_key="update_confirm_run",
        )

    def start_update(self, *, build: bool = False) -> None:
        if not self.update_manager.start_update(build=build):
            if not self.update_manager.script.is_file():
                self.toast(self.tr("update_no_script"), "danger")
            else:
                self.toast(self.tr("update_busy"), "info")
            return
        self._update_handled = False
        self.update_scroll = 0
        if self.page != "system" or self.current_system_category() != "update":
            self.switch_page("update")
        self.toast(self.tr("update_started"), "info")

    # -- chat -----------------------------------------------------------------

    def max_concurrent_slots(self) -> int:
        value = self.config.get_int("MAX_NUM_SEQS", 1)
        if value <= 0:
            value = 1
        return max(1, min(data.CHAT_MAX_WINDOWS, value))

    def set_chat_page(self, page: int) -> None:
        self.ensure_chat_slots()
        pages = max(
            1,
            (len(self.chat_slots) + data.CHAT_WINDOWS_PER_PAGE - 1)
            // data.CHAT_WINDOWS_PER_PAGE,
        )
        page = max(0, min(pages - 1, int(page)))
        self.chat_focus = min(
            page * data.CHAT_WINDOWS_PER_PAGE,
            len(self.chat_slots) - 1,
        )
        self.chat_editing = False

    def prepare_chat_prompt_assignments(self, slot_indices: Sequence[int]) -> None:
        if not slot_indices:
            self.chat_prompt_current = {}
            return
        page_key = slot_indices[0] // data.CHAT_WINDOWS_PER_PAGE
        wanted = tuple(slot_indices)
        cached = self.chat_prompt_pages.get(page_key)
        if cached is not None and cached[0] == wanted:
            self.chat_prompt_current = cached[1]
            return
        pool = [entry.id for entry in data.CHAT_PROMPT_SUGGESTIONS]
        random.shuffle(pool)
        per_window = data.CHAT_SUGGESTIONS_PER_WINDOW
        assignments: dict[int, list[str]] = {}
        for position, slot_idx in enumerate(wanted):
            assignments[slot_idx] = pool[
                position * per_window : (position + 1) * per_window
            ]
        self.chat_prompt_pages[page_key] = (wanted, assignments)
        self.chat_prompt_current = assignments

    def chat_prompt_suggestion(self, suggestion_id: str) -> data.ChatPromptSuggestion | None:
        for entry in data.CHAT_PROMPT_SUGGESTIONS:
            if entry.id == suggestion_id:
                return entry
        return None

    def chat_prompt_candidates(self, slot_idx: int) -> list[data.ChatPromptSuggestion]:
        entries: list[data.ChatPromptSuggestion] = []
        for suggestion_id in self.chat_prompt_current.get(slot_idx, []):
            entry = self.chat_prompt_suggestion(suggestion_id)
            if entry is not None:
                entries.append(entry)
        return entries

    def chat_prompt_text(self, suggestion_id: str) -> str:
        entry = self.chat_prompt_suggestion(suggestion_id)
        if entry is None:
            return ""
        return entry.prompt(self.lang)

    def chat_visible_slot_indices(self) -> list[int]:
        self.ensure_chat_slots()
        page_size = data.CHAT_WINDOWS_PER_PAGE
        count = len(self.chat_slots)
        page_count = max(1, (count + page_size - 1) // page_size)
        page = min(self.chat_focus // page_size, page_count - 1)
        start = page * page_size
        end = min(count, start + page_size)
        return list(range(start, end))

    def reshuffle_chat_prompts(self) -> None:
        visible = self.chat_visible_slot_indices()
        if not visible:
            return
        pool = [entry.id for entry in data.CHAT_PROMPT_SUGGESTIONS]
        per_window = data.CHAT_SUGGESTIONS_PER_WINDOW
        old = {
            slot_idx: tuple(self.chat_prompt_current.get(slot_idx, ()))
            for slot_idx in visible
        }

        def assign(pool_items: list[str]) -> dict[int, list[str]]:
            return {
                slot_idx: pool_items[
                    position * per_window : (position + 1) * per_window
                ]
                for position, slot_idx in enumerate(visible)
            }

        assignments: dict[int, list[str]] = {}
        for _ in range(8):
            random.shuffle(pool)
            assignments = assign(pool)
            if {k: tuple(v) for k, v in assignments.items()} != old:
                break
        if (
            old
            and any(old.values())
            and {k: tuple(v) for k, v in assignments.items()} == old
            and len(pool) > 1
        ):
            rotated = pool[1:] + pool[:1]
            assignments = assign(rotated)
        page_key = visible[0] // data.CHAT_WINDOWS_PER_PAGE
        self.chat_prompt_pages.clear()
        self.chat_prompt_pages[page_key] = (tuple(visible), assignments)
        self.chat_prompt_current = assignments

    def ensure_chat_slots(self) -> None:
        wanted = self.max_concurrent_slots()
        active_max = 0
        for idx, slot in enumerate(self.chat_slots):
            if slot.streaming or slot.messages:
                active_max = idx + 1
        wanted = max(wanted, active_max, 1)
        while len(self.chat_slots) < wanted:
            idx = len(self.chat_slots)
            self.chat_slots.append(data.ChatSlot(index=idx))
            self.chat_buffers.append(ui.TextBuffer())
        while len(self.chat_slots) > wanted and len(self.chat_slots) > 1:
            last = self.chat_slots[-1]
            if not last.messages and not last.streaming:
                self.chat_slots.pop()
                self.chat_buffers.pop()
            else:
                break
        if self.chat_focus >= len(self.chat_slots):
            self.chat_focus = len(self.chat_slots) - 1

    def _focus_chat_input(self, index: int) -> None:
        self.ensure_chat_slots()
        if not (0 <= index < len(self.chat_slots)):
            return
        self.chat_focus = index
        self.chat_editing = True
        buffer = self.chat_buffers[index]
        buffer.cursor = len(buffer.text)

    def _chat_text(self, text: str) -> None:
        self.ensure_chat_slots()
        if not self.chat_editing:
            return
        buffer = self.chat_buffers[self.chat_focus]
        buffer.insert(text)
        slot = self.chat_slots[self.chat_focus]
        slot.auto_scroll = True

    def _current_chat_slot(self) -> data.ChatSlot:
        self.ensure_chat_slots()
        return self.chat_slots[self.chat_focus]

    def chat_service_model(self, route: Any) -> str:
        name = self.config.get("SERVED_NAME", "")
        if name:
            return name
        if getattr(route, "display_name", ""):
            return route.display_name
        return "model"

    def chat_model_name(self) -> str:
        return self.config.get("SERVED_NAME", "") or Path(
            self.config.get("MODEL_DIR", "")
        ).name

    def chat_thinking_capability(self) -> dict[str, Any]:
        return data.benchmark_thinking_capability(
            self.config.effective_family(), self.chat_model_name()
        )

    def chat_thinking_value(self) -> str:
        capability = self.chat_thinking_capability()
        options = tuple(capability.get("options") or ())
        value = str(self.ui_state.chat_thinking or "").strip().lower()
        if value in options:
            return value
        return "low" if capability.get("uses_effort") else "on"

    def adjust_chat_temperature(self, delta: int) -> None:
        current = data.normalize_benchmark_temperature(self.ui_state.temperature)
        value = data.normalize_benchmark_temperature(
            round(current + delta * data.BENCHMARK_TEMPERATURE_STEP, 2)
        )
        self.ui_state.temperature = value
        self.ui_state.save()
        self.toast(
            self.tr(
                "benchmark_temperature_toast",
                value=data.format_benchmark_temperature(value),
            ),
            "info",
        )

    def cycle_chat_thinking(self, delta: int) -> None:
        capability = self.chat_thinking_capability()
        options = list(capability.get("options") or ())
        if not options:
            return
        current = self.chat_thinking_value()
        index = options.index(current) if current in options else 0
        value = options[(index + delta) % len(options)]
        self.ui_state.chat_thinking = value
        self.ui_state.save()
        self.toast(
            self.tr(
                "benchmark_thinking_toast",
                label=data.benchmark_thinking_label(self.lang, value),
            ),
            "info",
        )

    def send_chat(self, index: int | None = None) -> None:
        self.ensure_chat_slots()
        index = self.chat_focus if index is None else index
        if not (0 <= index < len(self.chat_slots)):
            return
        slot = self.chat_slots[index]
        buffer = self.chat_buffers[index]
        text = buffer.text.strip()
        if slot.streaming:
            return
        if not text:
            return
        route = self.chat_route()
        if route is None or not getattr(route, "port", None):
            self.toast(self.tr("chat_no_service"), "warn")
            return
        buffer.clear()
        slot.messages.append(data.ChatMessage(role="user", text=text, created_at=time.time()))
        assistant = data.ChatMessage(role="assistant", created_at=time.time())
        slot.messages.append(assistant)
        slot.render_cache.clear()
        slot.scroll_top = 10**9
        slot.auto_scroll = True
        slot.focus_message = len(slot.messages) - 1
        payload = slot.message_payload()
        host = "127.0.0.1"
        port = int(route.port)
        api_root = getattr(route, "api_root", None) or f"http://127.0.0.1:{port}"
        try:
            parsed = urllib.parse.urlsplit(api_root if "://" in api_root else "http://" + api_root)
            host = parsed.hostname or host
            if parsed.port:
                port = parsed.port
        except ValueError:
            pass
        slot.reset_stats()
        slot.status = "connecting"
        slot.cancel_event.clear()
        self.chat_focus = index
        self.config.save_state()
        data.start_chat_stream(
            slot,
            host=host,
            port=port,
            model=self.chat_service_model(route),
            payload_messages=payload,
            temperature=self.ui_state.temperature,
            max_tokens=self.ui_state.max_tokens,
            thinking=self.chat_thinking_value(),
            thinking_capability=self.chat_thinking_capability(),
        )

    def stop_chat(self, index: int | None = None) -> None:
        self.ensure_chat_slots()
        index = self.chat_focus if index is None else index
        if not (0 <= index < len(self.chat_slots)):
            return
        slot = self.chat_slots[index]
        if slot.streaming:
            slot.cancel()
            slot.status = "cancelling"

    def clear_chat(self, index: int | None = None) -> None:
        self.ensure_chat_slots()
        index = self.chat_focus if index is None else index
        if not (0 <= index < len(self.chat_slots)):
            return
        slot = self.chat_slots[index]
        if slot.streaming:
            self.toast(self.tr("chat_stop_generating"), "warn")
            return
        slot.messages.clear()
        slot.render_cache.clear()
        slot.expanded_blocks.clear()
        slot.scroll_top = 0
        slot.auto_scroll = True
        slot.status = "idle"
        slot.focus_message = None
        slot.events = queue.Queue()
        slot.reset_stats()
        self.chat_buffers[index].clear()

    def clear_all_chat(self) -> None:
        self.ensure_chat_slots()
        if any(slot.streaming for slot in self.chat_slots):
            self.toast(self.tr("chat_stop_generating"), "warn")
            return
        for index in range(len(self.chat_slots)):
            self.clear_chat(index)

    def toggle_chat_block(self, index: int, key: str) -> None:
        self.ensure_chat_slots()
        if 0 <= index < len(self.chat_slots):
            self.chat_focus = index
            self.chat_editing = False
            self.chat_slots[index].toggle_block(key)

    def copy_chat_block(self, index: int, key: str) -> bool:
        self.ensure_chat_slots()
        if not (0 <= index < len(self.chat_slots)):
            return False
        block = self.chat_slots[index].find_block(key)
        if (
            block is None
            or block.kind not in {"code", "html"}
            or self.chat_slots[index].block_parent_partial(key)
        ):
            return False
        label = "HTML" if block.kind == "html" else (block.lang or "CODE").upper()
        if not self.copy_text_to_clipboard(block.content):
            self.toast(self.tr("chat_copy_failed"), "warn")
            return False
        self.toast(self.tr("chat_copied", label=label), "ok")
        return True

    def copy_focused_chat_block(self) -> bool:
        idx = self.chat_focus
        keys = self.chat_block_keys(idx)
        if not keys:
            return False
        key = keys[self.chat_block_cursors.get(idx, 0) % len(keys)]
        return self.copy_chat_block(idx, key)

    def chat_save_dir(self) -> Path:
        stored = self.ui_state.path_overrides.get("CHAT_SAVE_DIR", "").strip()
        if stored:
            return Path(stored).expanduser()
        override = os.environ.get("LAUNCHER_CHAT_SAVE_DIR", "").strip()
        if override:
            return Path(override).expanduser()
        return self.log_dir

    def save_chat_block(self, index: int, key: str) -> bool:
        self.ensure_chat_slots()
        if not (0 <= index < len(self.chat_slots)):
            return False
        block = self.chat_slots[index].find_block(key)
        if (
            block is None
            or block.kind not in {"code", "html"}
            or self.chat_slots[index].block_parent_partial(key)
        ):
            return False
        extension = data.chat_block_extension(block.kind, getattr(block, "lang", None))
        try:
            directory = self.chat_save_dir()
            directory.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            prefix = "chat-html" if extension == "html" else f"chat-{extension}"
            base = f"{prefix}-{stamp}"
            path = directory / f"{base}.{extension}"
            counter = 2
            while path.exists():
                path = directory / f"{base}-{counter}.{extension}"
                counter += 1
            path.write_text(block.content, encoding="utf-8")
        except OSError as exc:
            self.toast(self.tr("chat_save_failed", error=str(exc)), "warn", ttl=6.0)
            return False
        self.toast(self.tr("chat_saved", path=str(path)), "ok", ttl=6.0)
        return True

    def save_focused_chat_block(self) -> bool:
        idx = self.chat_focus
        keys = self.chat_block_keys(idx)
        if not keys:
            return False
        key = keys[self.chat_block_cursors.get(idx, 0) % len(keys)]
        return self.save_chat_block(idx, key)

    def copy_text_to_clipboard(self, text: str) -> bool:
        try:
            encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        except Exception:
            return False
        stream = sys.stdout
        if getattr(stream, "isatty", lambda: False)():
            if os.environ.get("TMUX"):
                sequence = f"\x1bPtmux;\x1b\x1b]52;c;{encoded}\x07\x1b\\"
            else:
                sequence = f"\x1b]52;c;{encoded}\x07"
            try:
                stream.write(sequence)
                stream.flush()
                return True
            except OSError:
                pass
        commands = (
            ("wl-copy",),
            ("xclip", "-selection", "clipboard"),
            ("xsel", "--clipboard", "--input"),
            ("pbcopy",),
        )
        for command in commands:
            executable = shutil.which(command[0])
            if not executable:
                continue
            try:
                result = subprocess.run(
                    [executable, *command[1:]],
                    input=text.encode("utf-8"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if result.returncode == 0:
                return True
        return False

    def chat_block_keys(self, index: int | None = None) -> list[str]:
        self.ensure_chat_slots()
        idx = self.chat_focus if index is None else index
        if not (0 <= idx < len(self.chat_slots)):
            return []
        return list(self.chat_slots[idx].all_block_keys())

    def focused_chat_block(self, index: int | None = None) -> str | None:
        idx = self.chat_focus if index is None else index
        keys = self.chat_block_keys(idx)
        if not keys:
            return None
        pos = self.chat_block_cursors.get(idx, 0) % len(keys)
        self.chat_block_cursors[idx] = pos
        return keys[pos]

    def move_chat_block_focus(self, delta: int) -> None:
        idx = self.chat_focus
        keys = self.chat_block_keys(idx)
        if not keys:
            self.toast(self.tr("chat_no_blocks"), "info")
            return
        pos = (self.chat_block_cursors.get(idx, 0) + delta) % len(keys)
        self.chat_block_cursors[idx] = pos
        self.toast(self.tr("chat_block_focus", index=pos + 1, total=len(keys), block=keys[pos]), "info")

    def toggle_focused_chat_block(self) -> None:
        idx = self.chat_focus
        key = self.focused_chat_block(idx)
        if key is None:
            self.toast(self.tr("chat_no_blocks"), "info")
            return
        self.toggle_chat_block(idx, key)

    def expand_all_chat(self) -> None:
        self.ensure_chat_slots()
        for slot in self.chat_slots:
            slot.expand_all()

    def collapse_all_chat(self) -> None:
        self.ensure_chat_slots()
        for slot in self.chat_slots:
            slot.collapse_all()

    def _apply_chat_delta(self, slot: data.ChatSlot, event: dict[str, Any], now: float) -> None:
        if not slot.messages:
            return
        message = slot.messages[-1]
        if message.role != "assistant":
            return
        content = event.get("content") or ""
        reasoning = event.get("reasoning") or ""
        token_count = event.get("token_count")
        if not isinstance(token_count, int) or token_count < 0:
            token_count = None
        if (content or reasoning or (token_count or 0) > 0) and message.first_token_at is None:
            message.first_token_at = now
            slot.first_token_at = now
            if slot.started_at is not None:
                slot.ttft = max(0.0, now - slot.started_at)
            if slot.prompt_tokens:
                slot.prefill_rate = slot.prompt_tokens / max(0.05, slot.ttft or 0.05)
            slot.status = "streaming"
        if content or reasoning:
            message.append_delta(content, reasoning)
        if token_count is not None:
            tokens = token_count
        else:
            tokens = (1 if content else 0) + (1 if reasoning else 0)
        if tokens:
            message.chunks += tokens
            slot.chunks += tokens
            slot.add_tokens(tokens, time.monotonic())
        usage = event.get("usage")
        if isinstance(usage, dict):
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            if isinstance(prompt, int):
                message.prompt_tokens = prompt
                slot.prompt_tokens = prompt
                if slot.ttft:
                    slot.prefill_rate = prompt / max(0.05, slot.ttft)
            if isinstance(completion, int):
                message.completion_tokens = completion
                slot.completion_tokens = completion
            cached = None
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                cached = details.get("cached_tokens")
            if not isinstance(cached, (int, float)):
                cached = usage.get("cached_tokens")
            if isinstance(cached, (int, float)):
                cached_value = max(0, int(cached))
                message.cached_tokens = cached_value
                slot.cached_tokens = cached_value
        finish = event.get("finish")
        if finish:
            message.finish_reason = str(finish)
            if slot.completion_tokens is None:
                slot.completion_tokens = message.chunks
        if not event.get("finish") and content == "" and reasoning == "" and not usage and not tokens:
            return

    def _finish_chat_slot(self, slot: data.ChatSlot, *, cancelled: bool = False, error: str | None = None) -> None:
        now = time.time()
        message = slot.messages[-1] if slot.messages and slot.messages[-1].role == "assistant" else None
        if message is not None:
            if error is not None:
                message.error = error
                message.finished_at = now
            else:
                message.finished_at = message.finished_at or now
                message.cancelled = bool(cancelled) or slot.cancel_event.is_set()
                if message.cancelled and not message.text and not message.reasoning:
                    message.error = None
            message.version += 1
        slot.streaming = False
        slot.finished_at = slot.finished_at or now
        slot.connection = None
        if error is not None:
            slot.status = "error"
            self.toast(self.tr("chat_generation_failed", error=error), "danger", ttl=4.5)
        elif cancelled or slot.cancel_event.is_set():
            slot.status = "cancelled"
        else:
            slot.status = "done"
        slot.decode_rate = 0.0
        if slot.completion_tokens is None:
            slot.completion_tokens = message.chunks if message else slot.chunks
        slot.auto_scroll = True
        slot.fold_rev += 1

    def drain_chat_events(self) -> None:
        self.ensure_chat_slots()
        now = time.time()
        for slot in self.all_chat_slots():
            handled = 0
            while handled < 300:
                try:
                    event = slot.events.get_nowait()
                except queue.Empty:
                    break
                handled += 1
                kind = event.get("type") if isinstance(event, dict) else None
                if kind == "delta":
                    self._apply_chat_delta(slot, event, now)
                elif kind == "error":
                    self._finish_chat_slot(slot, error=str(event.get("message") or self.tr("unknown_error")))
                elif kind == "done":
                    cancelled = bool(event.get("cancelled")) or slot.status == "cancelling"
                    if slot.messages and slot.messages[-1].role == "assistant" and slot.messages[-1].error is None:
                        message = slot.messages[-1]
                        if cancelled:
                            message.cancelled = True
                        if message.first_token_at is None and not cancelled and not message.text:
                            # An empty successful completion still counts as done.
                            pass
                    self._finish_chat_slot(slot, cancelled=cancelled)

    def _chat_key(self, event: ui.KeyEvent) -> bool:
        key = event.key
        self.ensure_chat_slots()
        if self.chat_editing:
            buffer = self.chat_buffers[self.chat_focus]
            slot = self.chat_slots[self.chat_focus]
            if key == "esc":
                self.chat_editing = False
                return True
            if key == "enter":
                self.send_chat(self.chat_focus)
                return True
            if key == "ctrl-j":
                buffer.insert("\n")
                slot.auto_scroll = True
                return True
            if key == "tab":
                self._focus_chat_input((self.chat_focus + 1) % len(self.chat_slots))
                return True
            if key == "backtab":
                self._focus_chat_input((self.chat_focus - 1) % len(self.chat_slots))
                return True
            if key == "backspace":
                buffer.backspace()
                return True
            if key == "delete":
                buffer.delete()
                return True
            if key == "left":
                buffer.move_left()
                return True
            if key == "right":
                buffer.move_right()
                return True
            if key == "home":
                buffer.home()
                return True
            if key == "end":
                buffer.end()
                return True
            if key in {"ctrl-a",}:
                buffer.home()
                return True
            if key in {"ctrl-e",}:
                buffer.end()
                return True
            if key == "ctrl-u":
                buffer.clear()
                return True
            if key in {"ctrl-w", "alt-backspace"}:
                before = buffer.text[: buffer.cursor]
                after = buffer.text[buffer.cursor :]
                trimmed = before.rstrip()
                cut = re.findall(r"\S+", trimmed)
                if cut:
                    trimmed = trimmed[: len(trimmed) - len(cut[-1])]
                buffer.text = trimmed + after
                buffer.cursor = len(trimmed)
                return True
            if key == "up":
                self._chat_scroll_slot(slot, -3)
                return True
            if key == "down":
                self._chat_scroll_slot(slot, 3)
                return True
            if key == "pgup":
                self._chat_scroll_slot(slot, -12)
                return True
            if key == "pgdn":
                self._chat_scroll_slot(slot, 12)
                return True
            return False
        # Not editing: navigation and shortcuts
        if key == "enter":
            self._focus_chat_input(self.chat_focus)
            return True
        if key in {"tab", "backtab"}:
            step = 1 if key == "tab" else -1
            self.chat_focus = (self.chat_focus + step) % len(self.chat_slots)
            self.chat_editing = False
            return True
        if key in {"left", "right"}:
            self.chat_focus = (self.chat_focus + (-1 if key == "left" else 1)) % len(self.chat_slots)
            self.chat_editing = False
            return True
        if key == "up":
            self._chat_scroll_slot(self.chat_slots[self.chat_focus], -3)
            return True
        if key == "down":
            self._chat_scroll_slot(self.chat_slots[self.chat_focus], 3)
            return True
        if key == "pgup":
            self._chat_scroll_slot(self.chat_slots[self.chat_focus], -12)
            return True
        if key == "pgdn":
            self._chat_scroll_slot(self.chat_slots[self.chat_focus], 12)
            return True
        if key == "delete":
            self.clear_chat(self.chat_focus)
            return True
        return False

    def _chat_scroll_slot(self, slot: data.ChatSlot, delta: int) -> None:
        if delta < 0:
            slot.auto_scroll = False
        slot.scroll_top = max(0, slot.scroll_top + delta)
        if delta > 0:
            # If we reach the bottom, re-enable auto-follow.
            total = self._chat_total_lines(slot)
            visible = self._chat_visible_est
            if slot.scroll_top >= max(0, total - visible):
                slot.auto_scroll = True

    def _chat_total_lines(self, slot: data.ChatSlot) -> int:
        total = 0
        for idx, message in enumerate(slot.messages):
            cached = slot.render_cache.get(idx)
            if cached:
                total += len(cached[1])
            else:
                total += 6
        total += max(0, len(slot.messages) - 1)
        return total

    def _handle_chat_text(self, text: str) -> None:
        if self.chat_editing:
            self._chat_text(text)
            return
        for ch in text:
            if ch in {"a", "A"}:
                self.expand_all_chat()
            elif ch in {"z", "Z"}:
                self.collapse_all_chat()
            elif ch == " ":
                continue
            else:
                self._handle_shortcut_char(ch)

    # -- launcher process ----------------------------------------------------

    def validate_launch_config(self) -> tuple[bool, str]:
        model_dir = self.config.get("MODEL_DIR", "")
        if not model_dir or not Path(model_dir).is_dir():
            return False, self.tr("model_missing")
        if not self.topology_valid():
            return False, self.tr("topology_need_gpu") if not self.selected_gpus else self.tr("topology_invalid")
        port = self.config.get_int("PORT", 8000)
        if port <= 0 or port > 65535:
            return False, self.tr("field_invalid_int")
        conflict = self.gpu_conflict()
        if conflict is not None:
            name, gpus = conflict
            return False, self.tr("instances_gpu_conflict", name=name, gpus=gpus)
        return True, ""

    # -- runtime image / build ------------------------------------------------

    def current_runtime_family(self) -> str:
        return self.config.effective_family()

    def current_runtime_image(self) -> str:
        return self.image_manager.image_name(self.current_runtime_family())

    def cached_runtime_image_state(self) -> str:
        image = self.current_runtime_image()
        with self._image_lock:
            if self._image_state_image != image:
                return "unknown"
            return self._image_state

    def _set_runtime_image_state(self, image: str, state: str) -> None:
        with self._image_lock:
            if self.current_runtime_image() != image:
                return
            self._image_state = state
            self._image_state_image = image
            self._image_checked_at = time.monotonic()
            if state == "missing" and not self._image_prompted:
                self._image_prompt_pending = True

    def runtime_image_state(self, *, force: bool = False) -> str:
        family = self.current_runtime_family()
        cached = self.cached_runtime_image_state()
        if not force and cached in {"present", "missing"}:
            return cached
        state = self.image_manager.image_state(family, force=force)
        image = self.image_manager.image_name(family)
        self._set_runtime_image_state(image, state)
        return state

    def check_runtime_image_async(self, *, force: bool = False) -> bool:
        if not self.image_manager.script.is_file():
            return False
        family = self.current_runtime_family()
        image = self.image_manager.image_name(family)
        key = (family, image)
        now = time.monotonic()
        with self._image_lock:
            if self._image_checking and self._image_check_key == key:
                return False
            if not force and self._image_state_image == image and self._image_checked_at > 0:
                ttl = 30.0 if self._image_state == "present" else (5.0 if self._image_state == "missing" else 10.0)
                if now - self._image_checked_at < ttl:
                    return False
            self._image_checking = True
            self._image_check_key = key

        def worker() -> None:
            try:
                state = self.image_manager.image_state(family, force=True)
            except Exception:  # noqa: BLE001
                state = "unknown"
            try:
                self._set_runtime_image_state(self.image_manager.image_name(family), state)
            finally:
                with self._image_lock:
                    self._image_checking = False
                    self._image_check_key = None

        threading.Thread(target=worker, name="launcher-console-image", daemon=True).start()
        return True

    def check_runtime_image_once(self) -> str:
        state = self.runtime_image_state()
        if state == "unknown" and self.image_manager.script.is_file():
            state = self.runtime_image_state(force=True)
        return state

    def open_build_prompt_modal(self) -> None:
        with self._image_lock:
            self._image_prompted = True
            self._image_prompt_pending = False
        family = self.current_runtime_family()
        image = self.image_manager.image_name(family) or "runtime image"
        body = self.tr("build_prompt_body", image=image)
        if family == "nemochonk":
            body += "\n" + self.tr("build_prompt_nemo")
        self.open_confirm_modal(
            self.tr("build_prompt_title"),
            body,
            self.start_runtime_image_build,
            confirm_key="build_now",
            cancel_key="build_later",
        )

    def build_snapshot(self) -> dict[str, Any]:
        return self.image_manager.snapshot()

    def open_build_modal(self) -> None:
        self.build_log_top = None
        self.modal = {"kind": "build"}

    def start_runtime_image_build(self) -> None:
        if not self.image_manager.script.is_file():
            self.toast(self.tr("build_no_script"), "danger")
            return
        family = self.current_runtime_family()
        if self.image_manager.snapshot().get("running"):
            self.open_build_modal()
            return
        if not self.image_manager.start_build(family):
            self.toast(self.tr("build_failed_toast"), "danger")
            return
        self._build_family = family
        self._build_image = self.image_manager.build_target_name(family)
        self._build_handled = False
        with self._image_lock:
            self._image_prompted = True
            self._image_prompt_pending = False
        self.open_build_modal()
        self.toast(self.tr("build_started"), "info")

    def cancel_build(self) -> None:
        self.image_manager.cancel_build()

    def _handle_build_done(self, snapshot: dict[str, Any]) -> None:
        self._build_handled = True
        rc = snapshot.get("rc")
        if snapshot.get("cancelled"):
            self.check_runtime_image_async(force=True)
            self.toast(self.tr("build_cancelled_toast"), "info", ttl=4.0)
        elif rc == 0:
            self.image_manager.mark_present(self._build_family)
            if self.current_runtime_image() == self._build_image:
                self._set_runtime_image_state(self._build_image, "present")
            else:
                self.check_runtime_image_async(force=True)
            self.toast(self.tr("build_done_toast"), "ok", ttl=4.5)
        else:
            self.check_runtime_image_async(force=True)
            self.toast(self.tr("build_failed_toast"), "danger", ttl=5.0)
        if self.modal is None or self.modal.get("kind") == "build":
            self.modal = {"kind": "build"}

    def open_launch_modal(self) -> None:
        if self.launch_info.get("running") or self.launch_info.get("done"):
            self.launch_info["hidden"] = False
            self.modal = {"kind": "launch"}

    def start_launch(self) -> None:
        with self._launch_lock:
            if self.launch_info.get("running"):
                self.launch_info["hidden"] = False
                self.modal = {"kind": "launch"}
                return
        ok, message = self.validate_launch_config()
        if not ok:
            lines = [message]
            if not self.config.get("MODEL_DIR"):
                lines.append(self.tr("model_missing_hint"))
            buttons = [
                (self.tr("nav_models"), lambda: self.open_models_from_home()),
                (self.tr("close"), None),
            ]
            self.open_message_modal(self.tr("model_missing") if not self.config.get("MODEL_DIR") else self.tr("home_not_ready"), lines, buttons)
            return
        if self.check_runtime_image_once() == "missing":
            self.open_build_prompt_modal()
            return
        running = self.active_route()
        if running is not None and getattr(running, "pid", 0):
            self.open_confirm_modal(
                self.tr("replace_running_title"),
                self.tr("replace_running_body"),
                lambda: self._launch_background(replace=True),
                confirm_key="restart",
            )
            return
        self._launch_background(replace=False)

    def open_models_from_home(self) -> None:
        self.models_mode = "target"
        self.models_return_page = "home"
        self.switch_page("models")

    def _launch_background(self, *, replace: bool) -> None:
        with self._launch_lock:
            if self.launch_info.get("running"):
                return
        self.config.save_state()
        self.ui_state.save()
        args, env = self.config.build_launch_command(arch_policy=self.current_arch_policy())
        launch_instance_id = self.active_instance_id
        launch_log_dir = self.log_dir
        launch_state_file = self.state_file
        baseline = self._launch_file_snapshot(launch_log_dir)
        with self._launch_lock:
            self.launch_info = {
                "running": True,
                "done": False,
                "rc": None,
                "lines": deque(maxlen=600),
                "started": time.time(),
                "hidden": False,
                "cancelling": False,
                "cancelled": False,
            }
            self.launch_log_top = None
            self._launch_handled = False
            self._launch_cmd = args
            self._launch_env = env
            self._launch_replace = replace
            self._launch_proc = None
            self._launch_cancel_event = threading.Event()
            self._launch_file_baseline = baseline
        self._launch_instance_id = launch_instance_id
        self._launch_log_dir = launch_log_dir
        self._launch_state_file = launch_state_file
        self._launch_config_snapshot = self.config.snapshot()
        self._instance_cache_at = 0.0
        self.modal = {"kind": "launch"}
        thread = threading.Thread(target=self._launch_worker, name="launcher-console-launch", daemon=True)
        thread.start()

    def _launch_log(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self._launch_lock:
            self.launch_info["lines"].append(line[-1200:])

    @staticmethod
    def _launch_file_snapshot(log_dir: Path) -> dict[Path, int]:
        baseline: dict[Path, int] = {}
        for pattern in ("*.pid", "*.pid.container", "*.pid.token"):
            try:
                paths = list(log_dir.glob(pattern))
            except OSError:
                continue
            for path in paths:
                try:
                    baseline[path] = path.stat().st_mtime_ns
                except OSError:
                    continue
        return baseline

    def _launch_cleanup_candidates(self, log_dir: Path) -> list[Path]:
        baseline = getattr(self, "_launch_file_baseline", {}) or {}
        candidates: dict[Path, int] = {}
        for pattern in ("*.pid", "*.pid.container", "*.pid.token"):
            try:
                paths = list(log_dir.glob(pattern))
            except OSError:
                continue
            for path in paths:
                try:
                    mtime = path.stat().st_mtime_ns
                except OSError:
                    continue
                if baseline.get(path) == mtime:
                    continue
                if path.name.endswith(".container"):
                    pid_path = path.with_name(path.name[: -len(".container")])
                elif path.name.endswith(".token"):
                    pid_path = path.with_name(path.name[: -len(".token")])
                else:
                    pid_path = path
                if not pid_path.name.endswith(".pid"):
                    continue
                candidates[pid_path] = max(candidates.get(pid_path, 0), mtime)
        return [
            path
            for path, _mtime in sorted(
                candidates.items(), key=lambda item: item[1], reverse=True
            )
        ]

    def _cleanup_cancelled_launch(self, log_dir: Path, state_file: Path) -> bool:
        cleanup_ok = True
        for pid_file in self._launch_cleanup_candidates(log_dir):
            container_file = pid_file.with_name(pid_file.name + ".container")
            if not pid_file.exists() and not container_file.exists():
                continue
            self._launch_log(f"$ cleaning up {pid_file.name}")
            try:
                ok, output = data.stop_service_sync(
                    self.root,
                    log_dir,
                    state_file,
                    pid_file,
                    timeout=30.0,
                )
            except Exception as exc:  # noqa: BLE001 - keep cancellation best effort
                ok, output = False, str(exc)
            for line in output.splitlines():
                self._launch_log(line)
            if not ok:
                cleanup_ok = False
                self._launch_log(f"ERROR: failed to clean up {pid_file.name}")
        return cleanup_ok

    @staticmethod
    def _signal_launch_group(proc: subprocess.Popen[str], sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(sig)
            except OSError:
                pass

    def _terminate_launch_proc(self, proc: subprocess.Popen[str]) -> None:
        self._signal_launch_group(proc, signal.SIGTERM)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)
        if proc.poll() is None:
            self._signal_launch_group(proc, signal.SIGKILL)

    def cancel_launch(self) -> None:
        with self._launch_lock:
            if not self.launch_info.get("running") or self.launch_info.get("done"):
                return
            if self.launch_info.get("cancelling"):
                return
            self.launch_info["cancelling"] = True
            event = self._launch_cancel_event
            proc = self._launch_proc
        if event is not None:
            event.set()
        self._launch_log(self.tr("launch_cancel_log"))
        if proc is not None and proc.poll() is None:
            threading.Thread(
                target=self._terminate_launch_proc,
                args=(proc,),
                name="launcher-console-launch-cancel",
                daemon=True,
            ).start()

    def _launch_worker(self) -> None:
        rc = 1
        proc: subprocess.Popen[str] | None = None
        launch_log_dir = getattr(self, "_launch_log_dir", self.log_dir)
        launch_state_file = getattr(self, "_launch_state_file", self.state_file)
        cancel_event = self._launch_cancel_event or threading.Event()
        try:
            replace = bool(getattr(self, "_launch_replace", False))
            if replace:
                route = self.active_route()
                launch_record = self.instances.get(getattr(self, "_launch_instance_id", self.active_instance_id))
                pid_file = data.find_pid_file(
                    launch_log_dir,
                    getattr(route, "name", None) if route is not None else None,
                    self.instances.state_for(launch_record) if launch_record is not None else self.config.state_raw,
                )
                if pid_file is not None:
                    self._launch_log(f"$ stopping previous service ({pid_file.name})")
                    ok, output = data.stop_service_sync(
                        self.root,
                        launch_log_dir,
                        launch_state_file,
                        pid_file,
                        timeout=60.0,
                    )
                    for line in output.splitlines():
                        self._launch_log(line)
                    if not ok:
                        self._launch_log("ERROR: failed to stop the previous service")
                        rc = 1
                        return
            cmd = list(getattr(self, "_launch_cmd", []))
            env = dict(getattr(self, "_launch_env", {}))
            with self._launch_lock:
                if cancel_event.is_set() or bool(self.launch_info.get("cancelling")):
                    rc = 130
                    return
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.root),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
                self._launch_proc = proc
            self._launch_log("$ " + " ".join(cmd))
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._launch_log(line)
                proc.stdout.close()
            rc = proc.wait()
            if cancel_event.is_set() or bool(self.launch_info.get("cancelling")):
                rc = 130
        except Exception as exc:  # noqa: BLE001 - surface on the modal
            self._launch_log(f"ERROR: {exc}")
            rc = 130 if cancel_event.is_set() else 1
        finally:
            with self._launch_lock:
                cancelled = bool(
                    cancel_event.is_set()
                    or self.launch_info.get("cancelling")
                    or self.launch_info.get("cancelled")
                )
            if proc is not None and proc.poll() is None:
                self._signal_launch_group(proc, signal.SIGKILL)
            if cancelled:
                rc = 130
                self._launch_log(self.tr("launch_cancelled_log"))
                if not self._cleanup_cancelled_launch(launch_log_dir, launch_state_file):
                    rc = 131
            with self._launch_lock:
                self.launch_info["running"] = False
                self.launch_info["done"] = True
                self.launch_info["rc"] = rc
                if cancelled:
                    self.launch_info["cancelling"] = False
                    self.launch_info["cancelled"] = True
                self._launch_proc = None

    def launch_snapshot(self) -> dict[str, Any]:
        with self._launch_lock:
            return {
                "running": bool(self.launch_info.get("running")),
                "done": bool(self.launch_info.get("done")),
                "rc": self.launch_info.get("rc"),
                "lines": list(self.launch_info.get("lines", [])),
                "started": float(self.launch_info.get("started", 0.0)),
                "hidden": bool(self.launch_info.get("hidden", False)),
                "cancelling": bool(self.launch_info.get("cancelling", False)),
                "cancelled": bool(self.launch_info.get("cancelled", False)),
            }

    def _handle_launch_done(self) -> None:
        if self._profile_guide_launching:
            if self._profile_guide_launch_matches():
                self._profile_guide_launch_done()
                return
            # Stale/mismatched guide transaction: never consume another
            # instance's launch completion as the guide result.
            self._profile_guide_launching = False
            self._profile_guide_session = None
            self._profile_guide_restore_rollback()
        if self._profile_guide_session is not None:
            # A regular launch finished and may replace the modal/page state
            # (e.g. auto_open_chat); drop any idle guide transaction so it
            # cannot lock instance switching or guide reopening.
            self._profile_guide_launching = False
            self._profile_guide_session = None
            self._profile_guide_rollback = None
        snapshot = self.launch_snapshot()
        rc = snapshot.get("rc")
        self._launch_handled = True
        launch_id = getattr(self, "_launch_instance_id", self.active_instance_id)
        launch_record = self.instances.get(launch_id)
        if launch_id == self.active_instance_id:
            self.config.reload()
            self.controller.request_refresh()
        self._instance_cache_at = 0.0
        if rc == 0:
            try:
                if launch_id == self.active_instance_id:
                    bound = self.jit_cache.bind_current(self.config)
                else:
                    config = (
                        self.instances.config_for(launch_record)
                        if launch_record is not None
                        else self.config
                    )
                    bound = self.jit_cache.bind_current(config)
                if bound is not None:
                    self.cache_selected_sha = bound.sha
            except Exception:  # noqa: BLE001 - cache metadata is best effort
                pass
        if snapshot.get("cancelled"):
            if rc == 131:
                self.toast(self.tr("launch_cancel_failed"), "danger", ttl=5.0)
            else:
                self.toast(self.tr("launch_cancelled"), "info", ttl=4.0)
            self.modal = {"kind": "launch"}
        elif rc == 0:
            self.toast(self.tr("service_started"), "ok", ttl=4.5)
            if self.ui_state.auto_open_chat and launch_id == self.active_instance_id:
                self.modal = None
                self.switch_page("chat")
                self._focus_chat_input(self.chat_focus)
            else:
                self.modal = {"kind": "launch"}
        else:
            self.toast(self.tr("service_start_failed"), "danger", ttl=5.0)
            self.modal = {"kind": "launch"}

    def open_stop_confirm(self) -> None:
        route = self.active_route()
        if route is None:
            self.toast(self.tr("toast_no_running"), "info")
            return
        self.open_confirm_modal(
            self.tr("stop_confirm_title"),
            self.tr("stop_confirm_body"),
            lambda: self.request_stop(route),
            confirm_key="stop",
            danger=True,
        )

    def open_quit_confirm(self) -> None:
        modal = self.modal
        if modal and modal.get("kind") == "confirm" and modal.get("confirm_key") == "quit":
            return
        self.open_confirm_modal(
            self.tr("quit_confirm_title"),
            self.tr("quit_confirm_body"),
            self.request_quit,
            confirm_key="quit",
        )

    def request_quit(self) -> None:
        self.modal = None
        self.should_quit = True

    def request_stop(self, route: Any | None = None, callback: Callable[[], None] | None = None) -> None:
        route = route or self.active_route()
        if route is None:
            self.toast(self.tr("toast_no_running"), "info")
            return
        pid_file = data.find_pid_file(self.log_dir, getattr(route, "name", None), self.config.state_raw)
        if pid_file is None:
            self.toast(self.tr("toast_no_running"), "info")
            return
        with self._stop_lock:
            if self.stop_info.get("running"):
                return
            self.stop_info = {
                "running": True,
                "done": False,
                "ok": False,
                "message": "",
                "callback": callback,
                "log_dir": self.log_dir,
                "state_file": self.state_file,
            }
            self._stop_handled = False
        self.toast(self.tr("service_stopping_toast"), "info")
        thread = threading.Thread(
            target=self._stop_worker,
            args=(pid_file, callback, self.log_dir, self.state_file),
            name="launcher-console-stop",
            daemon=True,
        )
        thread.start()

    def _stop_worker(
        self,
        pid_file: Path,
        callback: Callable[[], None] | None,
        log_dir: Path | None = None,
        state_file: Path | None = None,
    ) -> None:
        try:
            ok, message = data.stop_service_sync(
                self.root,
                log_dir or self.log_dir,
                state_file or self.state_file,
                pid_file,
                timeout=60.0,
            )
        except Exception as exc:  # noqa: BLE001
            ok, message = False, str(exc)
        with self._stop_lock:
            self.stop_info["running"] = False
            self.stop_info["done"] = True
            self.stop_info["ok"] = ok
            self.stop_info["message"] = message
            self.stop_info["callback"] = callback

    def stop_snapshot(self) -> dict[str, Any]:
        with self._stop_lock:
            return dict(self.stop_info)

    def _handle_stop_done(self) -> None:
        snapshot = self.stop_snapshot()
        self._stop_handled = True
        ok = bool(snapshot.get("ok"))
        message = str(snapshot.get("message") or "")
        callback = snapshot.get("callback")
        if ok:
            self.toast(self.tr("service_stopped_toast"), "ok")
            self.config.reload()
            self.controller.request_refresh()
            try:
                self.controller.poll_once()
            except Exception:  # noqa: BLE001
                pass
            self.refresh_views_snapshot()
            self._instance_cache_at = 0.0
            if callback:
                callback()
        else:
            self.toast(message or self.tr("unknown_error"), "danger", ttl=4.5)

    def restart_service(self) -> None:
        route = self.active_route()
        if route is None:
            self.start_launch()
            return
        self.open_confirm_modal(
            self.tr("restart"),
            self.tr("replace_running_body"),
            lambda: self.request_stop(route, callback=lambda: self._launch_background(replace=False)),
            confirm_key="restart",
        )

    # -- modal helpers --------------------------------------------------------

    def open_input_modal(
        self,
        title: str,
        label: str,
        initial: str = "",
        on_confirm: Callable[[str], None] | None = None,
        *,
        validator: Callable[[str], tuple[bool, Any]] | None = None,
        placeholder: str = "",
        step: Callable[[int, str], str | None] | None = None,
    ) -> None:
        self.modal = {
            "kind": "input",
            "title": title,
            "label": label,
            "buffer": ui.TextBuffer(str(initial)),
            "on_confirm": on_confirm,
            "validator": validator,
            "error": "",
            "placeholder": placeholder,
            "step": step,
        }

    def open_choice_modal(
        self,
        title: str,
        items: Sequence[tuple[Any, str, str]],
        on_select: Callable[[Any], None],
        *,
        selected: int = 0,
        subtitle: str = "",
    ) -> None:
        self.modal = {
            "kind": "choice",
            "title": title,
            "items": list(items),
            "selected": max(0, min(len(items) - 1, selected)) if items else 0,
            "scroll": 0,
            "on_select": on_select,
            "subtitle": subtitle,
            "visible": min(12, max(3, len(items))),
        }

    def open_confirm_modal(
        self,
        title: str,
        body: str,
        on_confirm: Callable[[], None],
        *,
        confirm_key: str = "confirm",
        cancel_key: str = "cancel",
        danger: bool = False,
        checkbox_label: str = "",
        checkbox_checked: bool = False,
        on_confirm_checked: Callable[[bool], None] | None = None,
        default_cancel: bool = False,
    ) -> None:
        self.modal = {
            "kind": "confirm",
            "title": title,
            "body": body,
            "on_confirm": on_confirm,
            "confirm_key": confirm_key,
            "confirm_label": self.tr(confirm_key),
            "cancel_label": self.tr(cancel_key),
            "danger": danger,
            "default_cancel": bool(default_cancel),
            "selected": 0 if default_cancel else 1,
        }
        if checkbox_label:
            self.modal.update(
                {
                    "checkbox_label": checkbox_label,
                    "checkbox_checked": bool(checkbox_checked),
                    "on_confirm_checked": on_confirm_checked,
                }
            )

    def open_message_modal(
        self,
        title: str,
        lines: Sequence[str],
        buttons: Sequence[tuple[str, Callable[[], None] | None]] | None = None,
    ) -> None:
        if buttons is None:
            buttons = [(self.tr("close"), None)]
        self.modal = {
            "kind": "message",
            "title": title,
            "lines": list(lines),
            "buttons": list(buttons),
            "selected": 0,
        }

    def close_modal(self) -> None:
        modal = self.modal
        if modal and modal.get("kind") == "launch":
            snapshot = self.launch_snapshot()
            if snapshot.get("running") and not snapshot.get("done"):
                self.launch_info["hidden"] = True
        if self._profile_guide_session is not None and not getattr(
            self, "_profile_guide_launching", False
        ):
            # Closing the guide itself, or a guide-owned follow-up modal
            # (success message, save input/confirm, failure launch window),
            # must not leave the instance-switch guard permanently locked.
            self._profile_guide_session = None
            self._profile_guide_rollback = None
        self.modal = None

    def modal_confirm(self) -> None:
        modal = self.modal
        if not modal:
            return
        kind = modal.get("kind")
        if kind == "input":
            value = modal["buffer"].text
            validator = modal.get("validator")
            if validator is not None:
                ok, result = validator(value)
                if not ok:
                    modal["error"] = str(result)
                    return
                value = str(result)
            callback = modal.get("on_confirm")
            self.modal = None
            if callback:
                callback(value)
            return
        if kind == "choice":
            items = modal.get("items", [])
            index = modal.get("selected", 0)
            callback = modal.get("on_select")
            if not (0 <= index < len(items)):
                self.modal = None
                return
            value = items[index][0]
            self.modal = None
            if callback:
                callback(value)
            return
        if kind == "confirm":
            checked = bool(modal.get("checkbox_checked")) if modal.get("checkbox_label") else False
            checked_callback = modal.get("on_confirm_checked")
            callback = modal.get("on_confirm")
            self.modal = None
            if checked_callback is not None:
                checked_callback(checked)
            elif callback:
                callback()
            return
        if kind == "message":
            if modal.get("buttons"):
                self._modal_button(int(modal.get("selected", 0)))
            else:
                self.modal = None
            return
        if kind == "notes":
            if modal.get("buttons"):
                self._modal_button(int(modal.get("selected", 0)))
            else:
                self.modal = None
            return
        if kind == "benchmark_results":
            if modal.get("buttons"):
                self._modal_button(int(modal.get("selected", 0)))
            else:
                self.modal = None
            return
        if kind == "launch":
            snapshot = self.launch_snapshot()
            if snapshot.get("done"):
                self.close_modal()
            return
        if kind == "build":
            snapshot = self.build_snapshot()
            if snapshot.get("done"):
                self.close_modal()
            return
        if kind == "profile_guide":
            self._profile_guide_confirm()
            return

    def _modal_button(self, index: int) -> None:
        modal = self.modal
        if not modal or modal.get("kind") not in {"message", "notes", "benchmark_results"}:
            return
        buttons = modal.get("buttons", [])
        if not (0 <= index < len(buttons)):
            return
        _, callback = buttons[index]
        self.modal = None
        if callback:
            callback()

    def _modal_text(self, text: str) -> None:
        modal = self.modal
        if not modal:
            return
        kind = modal.get("kind")
        if kind == "input":
            step = modal.get("step")
            if step and len(text) == 1 and text in {"[", "<", "]", ">"}:
                self.modal_step(-1 if text in {"[", "<"} else 1)
                return
            modal["buffer"].insert(text)
            modal["error"] = ""
        elif kind == "confirm":
            if text == " " and modal.get("checkbox_label"):
                modal["checkbox_checked"] = not bool(modal.get("checkbox_checked"))
            elif text.lower() in {"y", "yes"}:
                self.modal_confirm()
            elif text.lower() in {"n", "no"}:
                self.close_modal()
        elif kind == "launch":
            if text == " ":
                self.close_modal()
        elif kind == "build":
            if text == " ":
                self.close_modal()
        elif kind == "message":
            if text.isdigit():
                index = int(text) - 1
                if 0 <= index < len(modal.get("buttons", [])):
                    self._modal_button(index)
        elif kind == "notes":
            if text.isdigit():
                index = int(text) - 1
                if 0 <= index < len(modal.get("buttons", [])):
                    self._modal_button(index)
        elif kind == "profile_guide":
            if modal.get("mode") == "text":
                modal["buffer"].insert(text)
                modal["error"] = ""
            elif modal.get("mode") == "choice" and text.isdigit():
                index = int(text) - 1
                items = modal.get("items", [])
                if 0 <= index < len(items):
                    modal["selected"] = index
                    self._profile_guide_confirm()

    def _modal_key(self, event: ui.KeyEvent) -> None:
        modal = self.modal
        if not modal:
            return
        kind = modal.get("kind")
        key = event.key
        if kind == "input":
            buffer = modal["buffer"]
            if key == "enter":
                self.modal_confirm()
            elif key == "esc":
                self.close_modal()
            elif key == "backspace":
                buffer.backspace()
                modal["error"] = ""
            elif key == "delete":
                buffer.delete()
                modal["error"] = ""
            elif key == "left":
                buffer.move_left()
            elif key == "right":
                buffer.move_right()
            elif key == "home" or key == "ctrl-a":
                buffer.home()
            elif key == "end" or key == "ctrl-e":
                buffer.end()
            elif key == "ctrl-u":
                buffer.clear()
                modal["error"] = ""
            elif key == "ctrl-w":
                before = buffer.text[: buffer.cursor]
                after = buffer.text[buffer.cursor :]
                trimmed = before.rstrip()
                words = re.findall(r"\S+", trimmed)
                if words:
                    trimmed = trimmed[: len(trimmed) - len(words[-1])]
                buffer.text = trimmed + after
                buffer.cursor = len(trimmed)
            return
        if kind == "choice":
            items = modal.get("items", [])
            if not items:
                if key in {"esc", "enter"}:
                    self.close_modal()
                return
            selected = modal.get("selected", 0)
            if key == "up":
                modal["selected"] = max(0, selected - 1)
            elif key == "down":
                modal["selected"] = min(len(items) - 1, selected + 1)
            elif key == "pgup":
                modal["selected"] = max(0, selected - 8)
            elif key == "pgdn":
                modal["selected"] = min(len(items) - 1, selected + 8)
            elif key == "home":
                modal["selected"] = 0
            elif key == "end":
                modal["selected"] = len(items) - 1
            elif key == "enter":
                self.modal_confirm()
            elif key == "esc":
                self.close_modal()
            return
        if kind == "confirm":
            if key == "enter":
                if modal.get("default_cancel") and int(modal.get("selected", 0)) != 1:
                    self.close_modal()
                else:
                    self.modal_confirm()
            elif key == "esc":
                self.close_modal()
            elif modal.get("default_cancel") and key in {"left", "right", "tab", "backtab"}:
                modal["selected"] = 1 if int(modal.get("selected", 0)) == 0 else 0
            elif key in {"space", " "} and modal.get("checkbox_label"):
                modal["checkbox_checked"] = not bool(modal.get("checkbox_checked"))
            return
        if kind == "message":
            buttons = modal.get("buttons", [])
            selected = int(modal.get("selected", 0))
            if key == "esc":
                self.close_modal()
            elif key == "enter":
                self.modal_confirm()
            elif key in {"left", "up", "backtab"} and buttons:
                modal["selected"] = (selected - 1) % len(buttons)
            elif key in {"right", "down", "tab"} and buttons:
                modal["selected"] = (selected + 1) % len(buttons)
            elif key == "home" and buttons:
                modal["selected"] = 0
            elif key == "end" and buttons:
                modal["selected"] = len(buttons) - 1
            return
        if kind == "benchmark_results":
            buttons = modal.get("buttons", [])
            selected = int(modal.get("selected", 0))
            if key in {"esc", "n", "N"}:
                self.close_modal()
            elif key in {"y", "Y"} and buttons:
                modal["selected"] = 0
                self._modal_button(0)
            elif key == "enter":
                self.modal_confirm()
            elif key in {"left", "up", "backtab"} and buttons:
                modal["selected"] = (selected - 1) % len(buttons)
            elif key in {"right", "down", "tab"} and buttons:
                modal["selected"] = (selected + 1) % len(buttons)
            elif key == "home" and buttons:
                modal["selected"] = 0
            elif key == "end" and buttons:
                modal["selected"] = len(buttons) - 1
            return
        if kind == "notes":
            buttons = modal.get("buttons", [])
            selected = int(modal.get("selected", 0))
            if key == "esc":
                self.close_modal()
            elif key == "enter":
                self.modal_confirm()
            elif key == "up":
                modal["scroll"] = max(0, int(modal.get("scroll", 0)) - 1)
            elif key == "down":
                modal["scroll"] = int(modal.get("scroll", 0)) + 1
            elif key == "pgup":
                modal["scroll"] = max(0, int(modal.get("scroll", 0)) - 8)
            elif key == "pgdn":
                modal["scroll"] = int(modal.get("scroll", 0)) + 8
            elif key == "home":
                modal["scroll"] = 0
            elif key == "end":
                modal["scroll"] = 10**6
            elif key in {"left", "backtab"} and buttons:
                modal["selected"] = (selected - 1) % len(buttons)
            elif key in {"right", "tab"} and buttons:
                modal["selected"] = (selected + 1) % len(buttons)
            return
        if kind == "launch":
            if key == "esc":
                self.close_modal()
            elif key in {"x", "X"}:
                self.cancel_launch()
            elif key == "enter":
                snapshot = self.launch_snapshot()
                if snapshot.get("done"):
                    if snapshot.get("rc") == 0:
                        self.modal = None
                        self.switch_page("chat")
                    else:
                        self.close_modal()
            elif key in {"up", "down", "pgup", "pgdn", "home", "end"}:
                total, visible = self._launch_log_metrics()
                page = max(1, visible - 1)
                if key == "up":
                    self._scroll_launch_log(-1)
                elif key == "down":
                    self._scroll_launch_log(1)
                elif key == "pgup":
                    self._scroll_launch_log(-page)
                elif key == "pgdn":
                    self._scroll_launch_log(page)
                elif key == "home":
                    self._scroll_launch_log(0, absolute=0)
                elif key == "end":
                    self._scroll_launch_log(0, absolute=10**9)
            return
        if kind == "build":
            if key == "esc":
                self.close_modal()
            elif key in {"x", "X"}:
                self.cancel_build()
            elif key == "enter":
                snapshot = self.build_snapshot()
                if snapshot.get("done"):
                    self.close_modal()
            elif key in {"up", "down", "pgup", "pgdn", "home", "end"}:
                total, visible = self._build_log_metrics()
                page = max(1, visible - 1)
                if key == "up":
                    self._scroll_build_log(-1)
                elif key == "down":
                    self._scroll_build_log(1)
                elif key == "pgup":
                    self._scroll_build_log(-page)
                elif key == "pgdn":
                    self._scroll_build_log(page)
                elif key == "home":
                    self._scroll_build_log(0, absolute=0)
                elif key == "end":
                    self._scroll_build_log(0, absolute=10**9)
            return
        if kind == "profile_guide":
            if modal.get("mode") == "text":
                buffer = modal["buffer"]
                if key == "enter":
                    self._profile_guide_confirm()
                elif key == "esc":
                    self.close_modal()
                elif key == "backspace":
                    buffer.backspace()
                    modal["error"] = ""
                elif key == "delete":
                    buffer.delete()
                    modal["error"] = ""
                elif key == "left":
                    buffer.move_left()
                elif key == "right":
                    buffer.move_right()
                elif key == "home" or key == "ctrl-a":
                    buffer.home()
                elif key == "end" or key == "ctrl-e":
                    buffer.end()
                elif key == "ctrl-u":
                    buffer.clear()
                    modal["error"] = ""
                elif key == "backtab":
                    self._profile_guide_back()
                return
            items = modal.get("items", [])
            if not items:
                if key in {"esc", "enter"}:
                    self.close_modal()
                return
            selected = int(modal.get("selected", 0))
            if key == "up":
                modal["selected"] = max(0, selected - 1)
            elif key == "down":
                modal["selected"] = min(len(items) - 1, selected + 1)
            elif key == "pgup":
                modal["selected"] = max(0, selected - 8)
            elif key == "pgdn":
                modal["selected"] = min(len(items) - 1, selected + 8)
            elif key == "home":
                modal["selected"] = 0
            elif key == "end":
                modal["selected"] = len(items) - 1
            elif key == "enter":
                self._profile_guide_confirm()
            elif key == "esc":
                self.close_modal()
            elif key == "backtab":
                self._profile_guide_back()
            return

    # -- event handling -------------------------------------------------------

    def modal_step(self, direction: int) -> bool:
        modal = self.modal
        if not modal or modal.get("kind") != "input":
            return False
        step = modal.get("step")
        if step is None:
            return False
        new_text = step(direction, modal["buffer"].text)
        if new_text is None:
            return False
        modal["buffer"].text = new_text
        modal["buffer"].cursor = len(new_text)
        modal["error"] = ""
        return True

    def _handle_shortcut_char(self, ch: str) -> bool:
        if ch.isdigit():
            if ch == "0":
                self.switch_page("update")
                return True
            order = self.page_order()
            index = int(ch) - 1
            if 0 <= index < len(order):
                self.switch_page(order[index])
            return True
        if ch == "?":
            self.help_open = True
            self.help_scroll = 0
            return True
        if ch in {"l", "L"}:
            self.toggle_lang()
            return True
        if ch in {"t", "T"} and self.page != "instances":
            self.cycle_theme()
            return True
        if ch in {"q", "Q"}:
            self.open_quit_confirm()
            return True
        return False

    def handle_text(self, text: str) -> None:
        if self.modal:
            self._modal_text(text)
            return
        if self.help_open:
            if text.strip() in {"?", "q"}:
                self.help_open = False
            return
        if self.page == "chat" and self.chat_editing and self.focus_pane == "content":
            self._chat_text(text)
            return
        if self.page == "models" and self.browser().filter_focus and self.focus_pane == "content":
            self._browser_text(text)
            return
        if self.page == "profiles" and self.profile_filter_focus and self.focus_pane == "content":
            self._profiles_text(text)
            return
        for ch in text:
            if self._handle_shortcut_char(ch):
                continue
            if self.focus_pane != "content":
                continue
            if self.page == "home":
                routed = self._handle_home_char(ch)
            elif self.page == "models":
                routed = self._handle_models_char(ch)
            elif self.page == "profiles":
                routed = self._handle_profiles_char(ch)
            elif self.page == "topology":
                routed = self._handle_topology_char(ch)
            elif self.page == "settings":
                category = self.current_setting_category()
                if self.focus_pane != "content":
                    routed = False
                else:
                    routed = self._handle_settings_char(ch)
            elif self.page == "system":
                category = self.current_system_category()
                if self.focus_pane != "content":
                    routed = False
                elif category == "cache":
                    routed = self._handle_cache_char(ch)
                elif category == "update":
                    routed = self._handle_update_char(ch)
                else:
                    routed = False
            elif self.page == "chat":
                routed = self._handle_chat_shortcut_char(ch)
            elif self.page == "benchmark":
                routed = self._handle_benchmark_char(ch)
            elif self.page == "monitor":
                routed = self._handle_monitor_char(ch)
            elif self.page == "instances":
                routed = self._handle_instances_char(ch)
            else:
                routed = False
            if routed:
                continue

    def _handle_home_char(self, ch: str) -> bool:
        if ch in {"c", "C"}:
            self.switch_page("chat")
            return True
        if ch in {"m", "M"}:
            self.switch_page("monitor")
            return True
        if ch in {"r", "R"}:
            self.refresh_gpus(save=False)
            self.toast(self.tr("loaded"), "info")
            return True
        if ch in {"i", "I"}:
            self.switch_page("instances")
            return True
        if ch in {"j", "J"}:
            self.switch_page("cache")
            return True
        if ch in {"u", "U"}:
            self.switch_page("update")
            return True
        if ch in {"v", "V"}:
            spec = data.FIELD_BY_KEY["LIVE_METRICS"]
            self.toggle_setting(spec)
            return True
        if ch == " ":
            self.run_home_action(self.home_action_ids()[self.home_focus])
            return True
        return False

    def _handle_models_char(self, ch: str) -> bool:
        is_picker = self.models_mode.startswith(("dir:", "file:"))
        if ch in {"u", "U"}:
            self.browser_use()
            return True
        if ch in {"b", "B"}:
            self.browser_parent()
            return True
        if ch in {"h", "H"}:
            self.browser_cd(self.models_mode, Path.home())
            return True
        if ch in {"g", "G"}:
            self.browser_cd_default()
            return True
        if ch in {"/", "f", "F"}:
            state = self.browser()
            state.filter_focus = True
            state.filter.cursor = len(state.filter.text)
            return True
        if ch in {"r", "R"}:
            self.open_recent_dirs_modal(self.models_mode)
            return True
        if ch in {"m", "M"}:
            if self.models_mode.startswith("file:"):
                self.open_manual_file_modal(self.models_mode)
            elif self.models_mode.startswith("dir:"):
                self.open_manual_dir_modal(self.models_mode)
            else:
                self.open_manual_model_modal(self.models_mode)
            return True
        if is_picker and ch in {"d", "D", "c", "C"}:
            return True
        if ch in {"d", "D"}:
            self.models_mode = "draft" if self.models_mode == "target" else "target"
            self._init_browser(self.models_mode)
            return True
        if ch in {"x", "X"}:
            state = self.browser()
            if state.filter.text:
                state.filter.clear()
                self._refresh_browser(state.mode)
            return True
        if ch in {"c", "C"}:
            self.config.set("SPECULATIVE_MODEL", "")
            self.config.save_state()
            self.toast(self.tr("draft_cleared"), "info")
            return True
        return False

    def _handle_profiles_char(self, ch: str) -> bool:
        if ch in {"a", "A"}:
            self.toggle_profile_show_all()
            return True
        if not self.profile_show_all:
            if ch in {"b", "B"}:
                self.profile_parent()
                return True
            if ch in {"g", "G"}:
                self.profile_root()
                return True
        if ch in {"/", "f", "F"}:
            self.profile_filter_focus = True
            self.profile_filter.cursor = len(self.profile_filter.text)
            return True
        if ch in {"m", "M"}:
            self.toggle_profile_match_only()
            return True
        if ch in {"s", "S"}:
            self.open_save_profile_modal()
            return True
        if ch in {"w", "W"}:
            self.open_profile_guide_modal()
            return True
        if ch in {"c", "C"}:
            self.clear_profile()
            return True
        if ch in {"r", "R"}:
            self.config.scan_profiles()
            self.profile_selected_path = None
            self.profile_tree_selected = None
            if not self.profile_show_all:
                self._clamp_profile_cwd()
            self._sync_profile_selection()
            self.toast(self.tr("loaded"), "info")
            return True
        if ch in {"[", ","}:
            self.profile_preview_scroll = max(0, self.profile_preview_scroll - 3)
            return True
        if ch in {"]", "."}:
            self.profile_preview_scroll += 3
            return True
        return False

    def _handle_topology_char(self, ch: str) -> bool:
        if ch in {"d", "D"}:
            self.cycle_dp()
            return True
        if ch in {"p", "P"}:
            self.cycle_tp_pp()
            return True
        if ch in {"o", "O"}:
            self.recommend_topology_order()
            return True
        if ch in {"r", "R"}:
            self.refresh_gpus(save=True)
            return True
        if ch in {"m", "M"}:
            self.open_manual_gpu_modal()
            return True
        if ch in {"g", "G"}:
            self.toggle_focused_gpu()
            return True
        if ch in {"[", ","}:
            self.move_topo_gpu_focus(-1)
            return True
        if ch in {"]", "."}:
            self.move_topo_gpu_focus(1)
            return True
        return False

    def _handle_settings_char(self, ch: str) -> bool:
        if ch in {"-", "_", "[", "<"}:
            return self.step_setting(self.settings_field, -1)
        if ch in {"+", "=", "]", ">"}:
            return self.step_setting(self.settings_field, 1)
        if ch in {"a", "A"}:
            self.open_custom_override_modal()
            return True
        return False

    def _handle_chat_shortcut_char(self, ch: str) -> bool:
        if ch in {"a", "A"}:
            self.expand_all_chat()
            return True
        if ch in {"z", "Z"}:
            self.collapse_all_chat()
            return True
        if ch in {"c", "C"}:
            self.clear_chat(self.chat_focus)
            return True
        if ch in {"x", "X"}:
            self.stop_chat(self.chat_focus)
            return True
        if ch in {"[", ","}:
            self.move_chat_block_focus(-1)
            return True
        if ch in {"]", "."}:
            self.move_chat_block_focus(1)
            return True
        if ch in {" ", "e", "E"}:
            self.toggle_focused_chat_block()
            return True
        if ch in {"y", "Y"}:
            self.copy_focused_chat_block()
            return True
        if ch in {"s", "S"}:
            self.save_focused_chat_block()
            return True
        return False

    def _handle_monitor_char(self, ch: str) -> bool:
        if ch in {" ", "f", "F"}:
            self.toggle_monitor_pause()
            return True
        if ch in {"r", "R"}:
            self.controller.request_refresh()
            self.refresh_views_snapshot()
            self.toast(self.tr("loaded"), "info")
            return True
        if ch in {"c", "C"}:
            self.switch_page("chat")
            return True
        return False

    def _handle_instances_char(self, ch: str) -> bool:
        if ch in {"n", "N"}:
            self.open_new_instance_modal()
            return True
        if ch in {"r", "R"}:
            self.open_rename_instance_modal()
            return True
        if ch in {"d", "D"}:
            self.open_delete_instance_confirm()
            return True
        if ch in {"t", "T", "p", "P"}:
            self.restart_service()
            return True
        if ch in {"c", "C"}:
            self.switch_page("chat")
            return True
        if ch in {"m", "M"}:
            self.switch_page("monitor")
            return True
        if ch in {"u", "U"}:
            self.switch_page("update")
            return True
        if ch in {"f", "F"}:
            self._instance_cache_at = 0.0
            self.refresh_views_snapshot()
            self.controller.request_refresh()
            self.toast(self.tr("loaded"), "info")
            return True
        if ch in {"j", "J"}:
            self.switch_page("cache")
            return True
        return False

    def _handle_cache_char(self, ch: str) -> bool:
        if ch in {"r", "R"}:
            self._refresh_cache_entries(force=True)
            self.toast(self.tr("loaded"), "info")
            return True
        if ch in {"b", "B"}:
            self.bind_selected_cache()
            return True
        if ch in {"u", "U", "e", "E"}:
            self.reuse_selected_cache()
            return True
        if ch in {"d", "D", "x", "X"}:
            self.delete_selected_cache()
            return True
        if ch in {"c", "C"}:
            self.clear_all_caches()
            return True
        return False

    def _handle_update_char(self, ch: str) -> bool:
        if ch in {"c", "C"}:
            self.check_update()
            return True
        if ch in {"u", "U"}:
            self.open_update_confirm(build=False)
            return True
        if ch in {"b", "B", "r", "R"}:
            self.open_update_confirm(build=True)
            return True
        if ch in {"n", "N"}:
            self.open_update_notes()
            return True
        if ch in {"a", "A"}:
            self.toggle_update_auto_check()
            return True
        if ch in {"s", "S"}:
            self.set_update_channel("stable")
            return True
        if ch in {"d", "D"}:
            self.set_update_channel("dev")
            return True
        return False

    def handle_key(self, event: ui.KeyEvent) -> None:
        key = event.key
        if key == "ctrl-c":
            self.open_quit_confirm()
            return
        if self.modal:
            self._modal_key(event)
            return
        if self.help_open:
            if key in {"esc", "f1"}:
                self.help_open = False
            elif key == "up":
                self.help_scroll = max(0, self.help_scroll - 2)
            elif key == "down":
                self.help_scroll += 2
            elif key == "pgup":
                self.help_scroll = max(0, self.help_scroll - 8)
            elif key == "pgdn":
                self.help_scroll += 8
            elif key == "home":
                self.help_scroll = 0
            elif key == "end":
                self.help_scroll = 10**6
            elif key in {"tab", "backtab"}:
                self.help_open = False
            return
        if key == "esc" and self.fullscreen and self.page in {"monitor", "chat"}:
            self.fullscreen = False
            return
        if key == "ctrl-f" and self.page in {"monitor", "chat"}:
            self.toggle_fullscreen()
            return
        if key == "f1":
            self.help_open = True
            self.help_scroll = 0
            return
        if key == "f2":
            self.cycle_theme()
            return
        if key in {"f3", "f4"}:
            self.cycle_instance(-1 if key == "f3" else 1)
            return
        if key == "tab" and self.page != "chat":
            order = self.page_order()
            self.switch_page(order[(order.index(self.page) + 1) % len(order)])
            return
        if key == "backtab" and self.page != "chat":
            order = self.page_order()
            self.switch_page(order[(order.index(self.page) - 1) % len(order)])
            return
        if self.focus_pane == "nav":
            order = self.page_order()
            current = order.index(self.page) if self.page in order else 0
            if key == "up":
                self.switch_page(order[(current - 1) % len(order)], preserve_focus=True)
                return
            if key == "down":
                self.switch_page(order[(current + 1) % len(order)], preserve_focus=True)
                return
            if key == "home":
                self.switch_page(order[0], preserve_focus=True)
                return
            if key == "end":
                self.switch_page(order[-1], preserve_focus=True)
                return
            if key in {"right", "enter"}:
                self.focus_pane = "category" if self.page in {"settings", "system"} else "content"
                if self.page == "chat" and self.focus_pane == "content":
                    self.chat_editing = True
                    self._focus_chat_input(self.chat_focus)
                return
            if key == "left":
                return
            if key == "esc":
                return
            return
        if self.page == "benchmark":
            if key == "enter":
                self.start_benchmark("all")
            elif key in {"left", "esc"}:
                self.focus_pane = "nav"
            return
        if self.page == "chat":
            if self._chat_key(event):
                return
            if key == "esc":
                self.chat_editing = False
                self.focus_pane = "nav"
                return
            if not self.chat_editing:
                return
        if self.page == "models":
            if self._browser_key(event):
                return
        if self.page == "profiles":
            if self._profiles_key(event):
                return
        if self.page == "home":
            if key in {"up", "left"}:
                actions = self.home_action_ids()
                self.home_focus = (self.home_focus - 1) % max(1, len(actions))
                return
            if key in {"down", "right"}:
                actions = self.home_action_ids()
                self.home_focus = (self.home_focus + 1) % max(1, len(actions))
                return
            if key == "enter":
                actions = self.home_action_ids()
                if actions:
                    self.run_home_action(actions[self.home_focus % len(actions)])
                return
        if self.page == "topology":
            if key in {"left", "right"}:
                self.cycle_dp()
                return
            if key in {"up", "down"}:
                self.cycle_tp_pp()
                return
        if self.page == "settings":
            category = self.current_setting_category()
            if self.focus_pane == "category":
                if key in {"up", "down"}:
                    self.select_setting_category(self.settings_cat + (-1 if key == "up" else 1))
                    return
                if key == "home":
                    self.select_setting_category(0)
                    return
                if key == "end":
                    self.select_setting_category(len(self.settings_categories()) - 1)
                    return
                if key in {"right", "enter", " "}:
                    self.focus_pane = "content"
                    return
                if key == "left":
                    self.focus_pane = "nav"
                    return
                if key == "esc":
                    self.focus_pane = "nav"
                    return
                return
            if key == "up":
                self._settings_move(-1)
                return
            if key == "down":
                self._settings_move(1)
                return
            if key == "pgup":
                self._settings_move(-8)
                return
            if key == "pgdn":
                self._settings_move(8)
                return
            if key == "left":
                self.focus_pane = "category"
                return
            if key in {"enter", " "}:
                self.activate_setting(self.settings_field)
                return
            if key == "esc":
                self.focus_pane = "category"
                return
        if self.page == "system":
            category = self.current_system_category()
            if self.focus_pane == "category":
                if key in {"up", "down"}:
                    self.select_system_category(self.system_cat + (-1 if key == "up" else 1))
                    return
                if key == "home":
                    self.select_system_category(0)
                    return
                if key == "end":
                    self.select_system_category(len(self.system_categories()) - 1)
                    return
                if key in {"right", "enter", " "}:
                    self.focus_pane = "content"
                    return
                if key == "left":
                    self.focus_pane = "nav"
                    return
                if key == "esc":
                    self.focus_pane = "nav"
                    return
                return
            if category in {"paths", "appearance"}:
                if key in {"up", "down", "pgup", "pgdn"}:
                    delta = {"pgup": -3, "pgdn": 3, "up": -1, "down": 1}[key]
                    self._system_move(delta)
                    return
                if key in {"enter", " "}:
                    self.activate_system_setting(self.system_field)
                    return
                if key == "left":
                    self.focus_pane = "category"
                    return
                if key == "esc":
                    self.focus_pane = "category"
                    return
                return
            if category == "update":
                if key in {"up", "down", "pgup", "pgdn"}:
                    delta = {"pgup": 8, "pgdn": -8, "up": 1, "down": -1}[key]
                    self.update_scroll = max(0, self.update_scroll + delta)
                    return
                if key == "left":
                    self.focus_pane = "category"
                    return
                if key == "esc":
                    self.focus_pane = "category"
                    return
                return
            if category == "cache":
                if key in {"up", "down", "pgup", "pgdn"}:
                    self.move_cache_selection({"up": -1, "down": 1, "pgup": -6, "pgdn": 6}[key])
                    return
                if key == "enter":
                    self.reuse_selected_cache()
                    return
                if key == "left":
                    self.focus_pane = "category"
                    return
                if key == "esc":
                    self.focus_pane = "category"
                    return
                return
            if category in {"help", "about"}:
                if key in {"up", "down", "pgup", "pgdn", "home", "end"}:
                    if key == "home":
                        self._system_info_scroll_by(-10**9)
                    elif key == "end":
                        self._system_info_scroll_by(10**9)
                    else:
                        visible = max(1, int(getattr(self, "_system_info_visible", 1)))
                        step = {"up": -1, "down": 1, "pgup": -max(1, visible - 1), "pgdn": max(1, visible - 1)}[key]
                        self._system_info_scroll_by(step)
                    return
                if key in {"left", "esc"}:
                    self.focus_pane = "category"
                    return
                return
        if self.page == "monitor":
            views = self.views()
            if key in {"left", "right"} and views:
                names = [v.name for v in views]
                try:
                    index = names.index(self.selected_route_name or names[0])
                except ValueError:
                    index = 0
                index = (index + (-1 if key == "left" else 1)) % len(names)
                self.selected_route_name = names[index]
                self.monitor_scroll = 0
                return
            if key in {"up", "pgup"}:
                route = self.active_route()
                if route is not None:
                    step = 3 if key == "up" else 8
                    self.monitor_scroll = max(0, self.monitor_scroll - step)
                return
            if key in {"down", "pgdn"}:
                route = self.active_route()
                if route is not None:
                    step = 3 if key == "down" else 8
                    self.monitor_scroll = min(max(0, len(route.requests) - 1), self.monitor_scroll + step)
                return
            if key == "esc":
                self.focus_pane = "nav"
                return
        if self.page == "instances":
            if key == "enter":
                self.start_launch()
                return
        if key in {"esc"}:
            if self.page == "chat":
                self.chat_editing = False
            elif self.page == "models":
                state = self.browser()
                if state.filter_focus:
                    state.filter_focus = False
                    return
            elif self.page == "profiles":
                if self.profile_filter_focus:
                    self.profile_filter_focus = False
                    return
            self.focus_pane = "nav"
            return
        if key == "home" and self.page in {"models", "profiles"}:
            return

    def home_action_ids(self) -> list[str]:
        route = self.active_route()
        launch_running = self.launch_snapshot().get("running")
        build_running = self.build_snapshot().get("running")
        image_missing = self.cached_runtime_image_state() == "missing"
        if launch_running:
            return ["start", "chat", "monitor"]
        if route is not None:
            return ["stop", "restart", "chat", "monitor"]
        if build_running or image_missing:
            return ["build", "chat", "monitor"]
        return ["start", "chat", "monitor"]

    def run_home_action(self, action: str) -> None:
        if action == "start":
            if self.launch_snapshot().get("running"):
                self.open_launch_modal()
                return
            self.start_launch()
        elif action == "build":
            snapshot = self.build_snapshot()
            if snapshot.get("running") or snapshot.get("done"):
                self.open_build_modal()
                return
            self.open_build_prompt_modal()
        elif action == "stop":
            self.open_stop_confirm()
        elif action == "restart":
            self.restart_service()
        elif action == "chat":
            self.switch_page("chat")
        elif action == "monitor":
            self.switch_page("monitor")

    def toggle_monitor_pause(self) -> None:
        self.monitor_frozen = not self.monitor_frozen
        self.controller.set_paused(self.monitor_frozen)

    def handle_event(self, event: object) -> None:
        if isinstance(event, ui.MouseEvent):
            self.handle_mouse(event)
        elif isinstance(event, ui.TextEvent):
            self.handle_text(event.text)
        elif isinstance(event, ui.KeyEvent):
            self.handle_key(event)

    def handle_mouse(self, event: ui.MouseEvent) -> None:
        if event.kind in {"drag", "release"}:
            if event.kind == "release":
                self.scroll_drag = None
            elif self.scroll_drag is not None:
                self._update_scrollbar_drag(event.y)
            return
        if event.kind == "wheel_up":
            self.handle_wheel(event.x, event.y, -1)
            return
        if event.kind == "wheel_down":
            self.handle_wheel(event.x, event.y, 1)
            return
        if event.kind != "press" or event.button != 0:
            return
        if self.last_canvas is None:
            return
        hit = self.last_canvas.hit_test(event.x, event.y)
        if hit is not None and isinstance(hit.action, tuple) and hit.action and hit.action[0] == "scrollbar_drag":
            self._start_scrollbar_drag(hit.action, event.y)
            return
        self.scroll_drag = None
        now = time.monotonic()
        double = (
            now - self.last_click_at < 0.42
            and hit is not None
            and hit.action == self.last_click_action
            and abs(event.x - self.last_click_xy[0]) <= 1
            and abs(event.y - self.last_click_xy[1]) <= 1
        )
        self.last_click_at = now
        self.last_click_action = hit.action if hit else None
        self.last_click_xy = (event.x, event.y)
        if hit is None:
            if self.page == "chat":
                self.chat_editing = False
            elif self.page == "models":
                self.browser().filter_focus = False
            elif self.page == "profiles":
                self.profile_filter_focus = False
            return
        action = hit.action
        if isinstance(action, tuple):
            self.handle_action(action[0], action[1:], double=double)
        elif action == "wheel":
            return
        else:
            self.handle_action(action, (hit.data,) if hit.data is not None else (), double=double)

    def handle_wheel(self, x: int, y: int, direction: int) -> None:
        if self.modal:
            modal = self.modal
            if modal.get("kind") == "choice":
                items = modal.get("items", [])
                if items:
                    modal["selected"] = max(0, min(len(items) - 1, modal.get("selected", 0) + direction))
            elif modal.get("kind") == "profile_guide" and modal.get("mode") == "choice":
                items = modal.get("items", [])
                if items:
                    modal["selected"] = max(0, min(len(items) - 1, modal.get("selected", 0) + direction))
            elif modal.get("kind") == "notes":
                modal["scroll"] = max(0, int(modal.get("scroll", 0)) + direction * 3)
            elif modal.get("kind") == "launch":
                self._scroll_launch_log(direction * 3)
            elif modal.get("kind") == "build":
                self._scroll_build_log(direction * 3)
            return
        if self.last_canvas is None:
            return
        hit = self.last_canvas.wheel_test(x, y)
        if hit is None:
            return
        action = hit.action
        data_value = hit.data
        if isinstance(action, tuple):
            name = action[0]
            args = action[1:]
        else:
            name = action
            args = (data_value,)
        if name == "chat_scroll":
            index = int(args[0]) if args else self.chat_focus
            if 0 <= index < len(self.chat_slots):
                self.chat_focus = index
                self._chat_scroll_slot(self.chat_slots[index], direction * 3)
        elif name == "models_scroll":
            self._browser_move(self.browser(), direction * 3)
        elif name == "profiles_scroll":
            self._profile_move(direction * 3)
        elif name == "profiles_preview_scroll":
            self.profile_preview_scroll = max(0, self.profile_preview_scroll + direction * 3)
        elif name == "settings_scroll":
            self._settings_move(direction * 2)
        elif name == "system_paths_scroll":
            self.focus_pane = "content"
            self._system_move(direction * 3)
        elif name == "system_info_scroll":
            self.focus_pane = "content"
            self._system_info_scroll_by(direction * 3)
        elif name == "monitor_scroll":
            route = self.active_route()
            if route is not None:
                max_offset = max(0, len(route.requests) - 3)
                self.monitor_scroll = max(0, min(max_offset, self.monitor_scroll + direction * 3))
        elif name == "help_scroll":
            self.help_scroll = max(0, self.help_scroll + direction * 3)
        elif name == "cache_list_scroll":
            self.focus_pane = "content"
            self.move_cache_selection(direction)
        elif name == "update_log_scroll":
            self.focus_pane = "content"
            self.update_scroll = max(0, self.update_scroll - direction * 3)
        elif name == "instances_scroll":
            self.instances_scroll = max(0, self.instances_scroll + direction)
        elif name == "choice_scroll":
            # handled above via modal; kept for defensive compatibility
            pass

    def _scrollbar_metrics(self, track_h: int, total: int, visible: int) -> tuple[int, int, int]:
        thumb_h = max(1, int(round(track_h * visible / max(1, total))))
        max_top = max(0, int(total) - int(visible))
        usable = max(1, int(track_h) - thumb_h)
        return thumb_h, max_top, usable

    def _apply_scrollbar_target(self, target: str, top: int, total: int, visible: int) -> None:
        total_i = max(0, int(total))
        visible_i = max(1, int(visible))
        max_top = max(0, total_i - visible_i)
        top = max(0, min(max_top, int(top)))
        if target == "launch_log":
            # Staying at the bottom resumes live tail-follow automatically.
            self.launch_log_top = None if top >= max_top else top
        elif target == "build_log":
            self.build_log_top = None if top >= max_top else top
        elif target == "notes":
            if self.modal and self.modal.get("kind") == "notes":
                self.modal["scroll"] = top
        elif target == "help":
            self.help_scroll = top
        elif target == "profile_preview":
            self.profile_preview_scroll = top
        elif target == "settings":
            self.focus_pane = "content"
            fields = self.settings_fields()
            if fields:
                top = max(0, min(max(0, len(fields) - visible_i), top))
                self.settings_scroll = top
                if not (top <= self.settings_field < top + visible_i):
                    self.settings_field = min(len(fields) - 1, top)
        elif target == "system":
            self.focus_pane = "content"
            fields = self.system_fields()
            if fields:
                top = max(0, min(max(0, len(fields) - visible_i), top))
                self.system_scroll = top
                if not (top <= self.system_field < top + visible_i):
                    self.system_field = min(len(fields) - 1, top)
        elif target == "system_info":
            self.focus_pane = "content"
            total_i = max(0, int(getattr(self, "_system_info_total", 0)))
            visible_info = max(1, int(getattr(self, "_system_info_visible", 1)))
            self.system_info_scroll = max(0, min(max(0, total_i - visible_info), top))
        elif target == "update_log":
            self.focus_pane = "content"
            self.update_scroll = max(0, max_top - top)
        elif target == "cache_list":
            self.focus_pane = "content"
            self.cache_list_start = top
            entries = self._refresh_cache_entries(force=False)
            if entries:
                self.cache_selected_sha = entries[min(len(entries) - 1, top)].sha
        elif target.startswith("chat:"):
            try:
                slot_idx = int(target.split(":", 1)[1])
            except (TypeError, ValueError):
                return
            if 0 <= slot_idx < len(self.chat_slots):
                slot = self.chat_slots[slot_idx]
                slot.scroll_top = top
                slot.auto_scroll = top >= max_top
        elif target == "monitor":
            self.monitor_scroll = top

    def _start_scrollbar_drag(self, action: tuple[Any, ...], event_y: int) -> None:
        try:
            _, target, track_y, track_h, total, visible, top = action[:7]
            target = str(target)
            track_y, track_h = int(track_y), int(track_h)
            total, visible, top = int(total), int(visible), int(top)
        except (TypeError, ValueError):
            return
        if total <= visible or track_h <= 0:
            return
        thumb_h, max_top, usable = self._scrollbar_metrics(track_h, total, visible)
        top = max(0, min(max_top, top))
        thumb_y = track_y + (int(round(usable * top / max_top)) if max_top else 0)
        if not (thumb_y <= event_y < thumb_y + thumb_h):
            rel = max(0, min(usable, event_y - track_y - thumb_h // 2))
            top = int(round(max_top * rel / usable)) if max_top else 0
            self._apply_scrollbar_target(target, top, total, visible)
            thumb_y = track_y + (int(round(usable * top / max_top)) if max_top else 0)
        self.scroll_drag = {
            "target": target,
            "track_y": track_y,
            "track_h": track_h,
            "total": total,
            "visible": visible,
            "max_top": max_top,
            "usable": usable,
            "grab": event_y - thumb_y,
        }

    def _update_scrollbar_drag(self, event_y: int) -> None:
        drag = self.scroll_drag
        if not drag:
            return
        thumb_y = event_y - int(drag["grab"])
        rel = max(0, min(int(drag["usable"]), thumb_y - int(drag["track_y"])))
        max_top = int(drag["max_top"])
        top = int(round(max_top * rel / int(drag["usable"]))) if max_top and drag["usable"] else 0
        self._apply_scrollbar_target(str(drag["target"]), top, int(drag["total"]), int(drag["visible"]))

    def _launch_log_metrics(self) -> tuple[int, int]:
        modal = self.modal if self.modal and self.modal.get("kind") == "launch" else {}
        total = int(modal.get("log_total", 0) or 0)
        visible = int(modal.get("log_visible", 0) or 0)
        if total <= 0:
            total = len(self.launch_snapshot().get("lines", []))
        return total, max(1, visible or (total or 1))

    def _scroll_launch_log(self, delta: int, *, absolute: int | None = None) -> None:
        total, visible = self._launch_log_metrics()
        if total <= visible:
            return
        max_top = total - visible
        if absolute is None:
            current = max_top if self.launch_log_top is None else max(0, min(max_top, self.launch_log_top))
            top = current + delta
        else:
            top = absolute
        self._apply_scrollbar_target("launch_log", top, total, visible)

    def _build_log_metrics(self) -> tuple[int, int]:
        modal = self.modal if self.modal and self.modal.get("kind") == "build" else {}
        total = int(modal.get("log_total", 0) or 0)
        visible = int(modal.get("log_visible", 0) or 0)
        if total <= 0:
            total = len(self.build_snapshot().get("lines", []))
        return total, max(1, visible or (total or 1))

    def _scroll_build_log(self, delta: int, *, absolute: int | None = None) -> None:
        total, visible = self._build_log_metrics()
        if total <= visible:
            return
        max_top = total - visible
        if absolute is None:
            current = max_top if self.build_log_top is None else max(0, min(max_top, self.build_log_top))
            top = current + delta
        else:
            top = absolute
        self._apply_scrollbar_target("build_log", top, total, visible)

    # -- actions --------------------------------------------------------------

    def handle_action(self, action: object, args: Sequence[Any] = (), *, double: bool = False) -> None:
        if isinstance(action, tuple):
            full = action
            name = str(full[0])
            arguments = list(full[1:])
        else:
            name = str(action)
            arguments = list(args)
        if name == "modal_block":
            return
        if name.startswith(("cache_", "update_")):
            self.focus_pane = "content"
        if name == "modal_cancel":
            self.close_modal()
            return
        if name == "modal_ok":
            modal = self.modal
            if (
                modal
                and modal.get("kind") == "confirm"
                and modal.get("default_cancel")
                and int(modal.get("selected", 0)) != 1
            ):
                # Mouse users must explicitly arm the dangerous confirm button;
                # the default focused button stays Cancel.
                modal["selected"] = 1
                return
            self.modal_confirm()
            return
        if name == "modal_toggle_check":
            if (
                self.modal
                and self.modal.get("kind") == "confirm"
                and self.modal.get("checkbox_label")
            ):
                self.modal["checkbox_checked"] = not bool(
                    self.modal.get("checkbox_checked")
                )
            return
        if name == "modal_step":
            if arguments:
                self.modal_step(int(arguments[0]))
            return
        if name == "modal_close":
            self.close_modal()
            return
        if name == "modal_choice":
            if self.modal and self.modal.get("kind") == "choice" and arguments:
                idx = int(arguments[0])
                items = self.modal.get("items", [])
                if 0 <= idx < len(items):
                    self.modal["selected"] = idx
                    self.modal_confirm()
            elif self.modal and self.modal.get("kind") == "profile_guide" and arguments:
                idx = int(arguments[0])
                items = self.modal.get("items", [])
                if 0 <= idx < len(items):
                    self.modal["selected"] = idx
                    self._profile_guide_confirm()
            return
        if name == "profile_guide_back":
            self._profile_guide_back()
            return
        if name == "modal_button":
            if arguments:
                self._modal_button(int(arguments[0]))
            return
        if name == "toggle_fullscreen":
            self.toggle_fullscreen()
            return
        if name == "modal_launch_chat":
            snapshot = self.launch_snapshot()
            if snapshot.get("rc") == 0:
                self.modal = None
                self.switch_page("chat")
            return
        if name == "launch_cancel":
            self.cancel_launch()
            return
        if name == "build_cancel":
            self.cancel_build()
            return
        if name == "build_retry":
            self.modal = None
            self.start_runtime_image_build()
            return
        if name == "modal_build_start":
            snapshot = self.build_snapshot()
            if snapshot.get("rc") == 0:
                self.modal = None
                self.start_launch()
            return
        if name == "nav":
            if arguments:
                self.models_return_page = None if arguments[0] != "models" else self.models_return_page
                self.switch_page(str(arguments[0]))
            return
        if name == "toggle_lang":
            self.toggle_lang()
            return
        if name == "cycle_theme":
            self.cycle_theme()
            return
        if name == "home_action":
            if arguments:
                self._home_color_focus(str(arguments[0]))
                self.run_home_action(str(arguments[0]))
            return
        if name == "home_focus":
            if arguments:
                self._home_color_focus(str(arguments[0]))
            return
        if name == "home_goto":
            if arguments:
                target = str(arguments[0])
                if target == "models":
                    self.models_mode = "target"
                    self.models_return_page = "home"
                    self.switch_page("models")
                elif target == "draft":
                    self.models_mode = "draft"
                    self.models_return_page = "home"
                    self._init_browser("draft")
                    self.switch_page("models")
                else:
                    self.switch_page(target)
            return
        if name == "home_service":
            self.switch_page("monitor")
            return
        if name == "toggle_live_metrics":
            self.toggle_setting(data.FIELD_BY_KEY["LIVE_METRICS"])
            return
        if name == "home_resume_launch":
            self.open_launch_modal()
            return
        if name == "models_mode":
            if arguments:
                self.models_mode = "draft" if str(arguments[0]) == "draft" else "target"
                self._init_browser(self.models_mode)
                self.models_return_page = None
            return
        if name == "models_up":
            self.browser_parent()
            return
        if name == "models_home":
            self.browser_cd(self.models_mode, Path.home())
            return
        if name == "models_root":
            self.browser_cd_default()
            return
        if name == "models_recent":
            self.open_recent_dirs_modal(self.models_mode)
            return
        if name == "models_manual":
            if self.models_mode.startswith("file:"):
                self.open_manual_file_modal(self.models_mode)
            elif self.models_mode.startswith("dir:"):
                self.open_manual_dir_modal(self.models_mode)
            else:
                self.open_manual_model_modal(self.models_mode)
            return
        if name == "models_filter":
            state = self.browser()
            state.filter_focus = True
            state.filter.cursor = len(state.filter.text)
            return
        if name == "models_filter_clear":
            state = self.browser()
            state.filter.clear()
            state.filter_focus = True
            state.selected = 0
            self._refresh_browser(state.mode)
            return
        if name == "models_use":
            if arguments and arguments[0]:
                path = str(arguments[0])
                mode = str(arguments[1]) if len(arguments) > 1 else self.models_mode
                if mode.startswith("file:"):
                    self.use_file_path(path, mode.split(":", 1)[1])
                elif mode.startswith("dir:"):
                    self.use_dir_path(path, mode.split(":", 1)[1])
                else:
                    self.use_model_path(path, draft=(mode == "draft"))
                    if self.models_return_page:
                        target_page = self.models_return_page
                        self.models_return_page = None
                        self.switch_page(target_page)
            else:
                self.browser_use()
            return
        if name == "models_clear_draft":
            self.config.set("SPECULATIVE_MODEL", "")
            self.config.save_state()
            self.toast(self.tr("draft_cleared"), "info")
            return
        if name == "models_row":
            if arguments:
                self._model_row_action(str(arguments[0]), double=double)
            return
        if name == "models_filter_click":
            state = self.browser()
            state.filter_focus = True
            state.filter.cursor = len(state.filter.text)
            return
        if name == "profiles_filter":
            self.profile_filter_focus = True
            self.profile_filter.cursor = len(self.profile_filter.text)
            return
        if name == "profiles_toggle_match":
            self.toggle_profile_match_only()
            return
        if name == "profiles_toggle_all":
            self.toggle_profile_show_all()
            return
        if name == "profiles_up":
            self.profile_parent()
            return
        if name == "profiles_open":
            if arguments:
                self.profile_cd(str(arguments[0]))
            return
        if name == "profiles_apply":
            if arguments:
                self._apply_profile_by_path(str(arguments[0]))
            else:
                self.apply_selected_profile()
            return
        if name == "profiles_row":
            if arguments:
                self._profile_row_action(str(arguments[0]), double=double)
            return
        if name == "profiles_dir_row":
            if arguments:
                self._profile_dir_row_action(str(arguments[0]), double=double)
            return
        if name == "profiles_save":
            self.open_save_profile_modal()
            return
        if name == "profiles_guide":
            self.open_profile_guide_modal()
            return
        if name == "profiles_clear":
            self.clear_profile()
            return
        if name == "profiles_refresh":
            self.config.scan_profiles()
            self.profile_selected_path = None
            self.profile_tree_selected = None
            if not self.profile_show_all:
                self._clamp_profile_cwd()
            self._sync_profile_selection()
            return
        if name == "topo_gpu":
            if arguments:
                self.toggle_gpu(int(arguments[0]))
            return
        if name == "topo_dp":
            if arguments:
                self.set_dp(int(arguments[0]))
            return
        if name == "topo_tpp":
            if len(arguments) >= 2:
                self.set_tp_pp(int(arguments[0]), int(arguments[1]))
            return
        if name == "topo_refresh":
            self.refresh_gpus(save=True)
            return
        if name == "topo_recommend":
            self.recommend_topology_order()
            return
        if name == "topo_manual":
            self.open_manual_gpu_modal()
            return
        if name == "settings_cat":
            if arguments:
                self.focus_pane = "category"
                self.select_setting_category(int(arguments[0]))
            return
        if name == "settings_toggle_sm75_override":
            self.toggle_force_sm75_features()
            return
        if name == "system_cat":
            if arguments:
                self.focus_pane = "category"
                self.select_system_category(int(arguments[0]))
            return
        if name == "system_field":
            if arguments:
                self.focus_pane = "content"
                self.activate_system_setting(int(arguments[0]))
            return
        if name == "settings_field":
            if arguments:
                self.focus_pane = "content"
                idx = int(arguments[0])
                fields = self.settings_fields()
                if 0 <= idx < len(fields):
                    self.settings_field = idx
                    self.activate_setting(idx)
            return
        if name == "settings_step":
            if len(arguments) >= 2:
                self.focus_pane = "content"
                self.settings_field = max(0, int(arguments[0]))
                self.step_setting(int(arguments[0]), int(arguments[1]))
            return
        if name == "chat_focus":
            if arguments:
                idx = int(arguments[0])
                self.ensure_chat_slots()
                if 0 <= idx < len(self.chat_slots):
                    self.chat_focus = idx
                    self.chat_editing = False
            return
        if name == "chat_focus_input":
            if arguments:
                self._focus_chat_input(int(arguments[0]))
            return
        if name == "chat_send":
            if arguments:
                self.send_chat(int(arguments[0]))
            return
        if name == "chat_stop":
            if arguments:
                self.stop_chat(int(arguments[0]))
            return
        if name == "chat_clear":
            if arguments:
                self.clear_chat(int(arguments[0]))
            return
        if name == "chat_clear_all":
            self.clear_all_chat()
            return
        if name == "chat_reshuffle_prompts":
            self.reshuffle_chat_prompts()
            return
        if name == "chat_toggle":
            if len(arguments) >= 2:
                self.toggle_chat_block(int(arguments[0]), str(arguments[1]))
            return
        if name == "chat_suggest":
            if len(arguments) >= 2:
                idx = int(arguments[0])
                self.ensure_chat_slots()
                if 0 <= idx < len(self.chat_slots):
                    prompt = self.chat_prompt_text(str(arguments[1]))
                    if not prompt:
                        prompt = str(arguments[1])
                    self.chat_focus = idx
                    self.chat_editing = False
                    self.chat_buffers[idx].set_text(prompt)
                    self.send_chat(idx)
            return
        if name == "chat_expand_all":
            self.expand_all_chat()
            return
        if name == "chat_collapse_all":
            self.collapse_all_chat()
            return
        if name == "chat_copy":
            if len(arguments) >= 2:
                self.copy_chat_block(int(arguments[0]), str(arguments[1]))
            return
        if name == "chat_save":
            if len(arguments) >= 2:
                self.save_chat_block(int(arguments[0]), str(arguments[1]))
            return
        if name == "chat_temperature":
            if arguments:
                self.adjust_chat_temperature(int(arguments[0]))
            return
        if name == "chat_thinking":
            if arguments:
                self.cycle_chat_thinking(int(arguments[0]))
            return
        if name == "chat_page":
            if arguments:
                self.set_chat_page(int(arguments[0]))
            return
        if name == "instance_select":
            if arguments:
                self.switch_instance(str(arguments[0]), open_page=double)
            return
        if name == "instance_open":
            if arguments:
                self.switch_instance(str(arguments[0]), open_page=True)
            return
        if name == "instance_new":
            self.open_new_instance_modal()
            return
        if name == "instance_rename":
            self.open_rename_instance_modal()
            return
        if name == "instance_delete":
            self.open_delete_instance_confirm()
            return
        if name == "preset_save":
            self.open_save_preset_modal()
            return
        if name == "preset_load":
            self.open_load_preset_modal()
            return
        if name == "preset_import":
            self.open_import_preset_modal()
            return
        if name == "instance_start":
            self.start_launch()
            return
        if name == "instance_stop":
            self.open_stop_confirm()
            return
        if name == "instance_restart":
            self.restart_service()
            return
        if name == "instance_refresh":
            self._instance_cache_at = 0.0
            self.refresh_views_snapshot()
            self.controller.request_refresh()
            self.toast(self.tr("loaded"), "info")
            return
        if name == "instance_edit":
            target = str(arguments[0]) if arguments else "settings"
            if target == "chat":
                self.switch_page("chat")
            elif target == "monitor":
                self.switch_page("monitor")
            else:
                self.switch_page(target)
            return
        if name == "cache_refresh":
            self._refresh_cache_entries(force=True)
            self.toast(self.tr("loaded"), "info")
            return
        if name == "cache_select":
            if arguments:
                sha = str(arguments[0])
                if any(entry.sha == sha for entry in self._refresh_cache_entries(force=False)):
                    self.cache_selected_sha = sha
            return
        if name == "cache_row":
            if arguments:
                sha = str(arguments[0])
                self.cache_selected_sha = sha
                if double:
                    self.reuse_selected_cache()
            return
        if name == "cache_reuse":
            self.reuse_selected_cache()
            return
        if name == "cache_bind":
            self.bind_selected_cache()
            return
        if name == "cache_delete":
            self.delete_selected_cache()
            return
        if name == "cache_clear":
            self.clear_all_caches()
            return
        if name == "update_check":
            self.check_update()
            return
        if name == "update_notes":
            self.open_update_notes()
            return
        if name == "update_toggle_auto_check":
            self.toggle_update_auto_check()
            return
        if name == "update_channel_stable":
            self.set_update_channel("stable")
            return
        if name == "update_channel_dev":
            self.set_update_channel("dev")
            return
        if name == "update_run":
            build = bool(arguments and str(arguments[0]) in {"1", "build", "true"})
            self.open_update_confirm(build=build)
            return
        if name == "update_rebuild":
            self.open_update_confirm(build=True)
            return
        if name == "bench_run_all":
            self.start_benchmark("all")
            return
        if name == "bench_run_standard":
            self.start_benchmark("standard")
            return
        if name == "bench_run_concurrent":
            self.start_benchmark("concurrent")
            return
        if name == "bench_run_real":
            self.start_benchmark("real")
            return
        if name == "bench_start":
            self.start_benchmark()
            return
        if name == "bench_toggle":
            if arguments:
                self.toggle_benchmark_group(str(arguments[0]))
            return
        if name == "bench_cancel":
            self.cancel_benchmark()
            return
        if name == "bench_show_results":
            self.open_benchmark_results_modal()
            return
        if name == "bench_thinking":
            if arguments:
                try:
                    self.cycle_benchmark_thinking(int(arguments[0]))
                except (TypeError, ValueError):
                    pass
            return
        if name == "bench_temperature":
            if arguments:
                try:
                    self.adjust_benchmark_temperature(int(arguments[0]))
                except (TypeError, ValueError):
                    pass
            return
        if name == "bench_concurrency":
            if arguments:
                try:
                    self.adjust_benchmark_concurrency(int(arguments[0]))
                except (TypeError, ValueError):
                    pass
            return
        if name == "monitor_route":
            if arguments:
                name_value = str(arguments[0])
                if any(v.name == name_value for v in self.views()):
                    self.selected_route_name = name_value
                    self.monitor_scroll = 0
            return
        if name == "monitor_pause":
            self.toggle_monitor_pause()
            return
        if name == "monitor_refresh":
            self.controller.request_refresh()
            self.refresh_views_snapshot()
            return
        if name == "monitor_help":
            self.help_open = True
            self.help_scroll = 0
            return
        if name == "help_close":
            self.help_open = False
            return
        if name == "open_url":
            return

    def _home_color_focus(self, action: str) -> None:
        try:
            actions = self.home_action_ids()
            if action in actions:
                self.home_focus = actions.index(action)
        except ValueError:
            pass

    def _model_row_action(self, path_str: str, *, double: bool) -> None:
        state = self.browser()
        if state.mode.startswith(("dir:", "file:")):
            for idx, path in enumerate(state.entries):
                if str(path) == path_str:
                    state.selected = idx
                    break
            if double:
                if state.mode.startswith("file:") and Path(path_str).is_file():
                    self.use_file_path(path_str, state.mode.split(":", 1)[1])
                else:
                    self.browser_cd(state.mode, path_str)
            return
        for idx, path in enumerate(state.entries):
            if str(path) == path_str:
                state.selected = idx
                break
        path = Path(path_str)
        if double:
            summary = self.model_summary(path)
            if summary.looks_like_model:
                self.use_model_path(path_str, draft=(state.mode == "draft"))
                if self.models_return_page:
                    target_page = self.models_return_page
                    self.models_return_page = None
                    self.switch_page(target_page)
            else:
                self.browser_cd(state.mode, path)

    def _profile_row_action(self, path_str: str, *, double: bool) -> None:
        if not self.profile_show_all:
            entry = next(
                (item for item in self.profile_tree_entries() if item.profile is not None and str(item.profile.path) == path_str),
                None,
            )
            if entry is not None:
                self.profile_tree_selected = entry.key
                self.profile_selected_path = path_str
                self.profile_preview_scroll = 0
            if double:
                self.apply_selected_profile()
            return
        profiles = self.profiles_list()
        for profile in profiles:
            if str(profile.path) == path_str:
                self.profile_selected_path = path_str
                self.profile_preview_scroll = 0
                break
        if double:
            self.apply_selected_profile()

    def _profile_dir_row_action(self, relative: str, *, double: bool) -> None:
        if self.profile_show_all:
            return
        key = f"dir:{relative}"
        if any(entry.key == key for entry in self.profile_tree_entries()):
            self.profile_tree_selected = key
            self.profile_selected_path = None
            self.profile_preview_scroll = 0
            if double:
                self.profile_cd(relative)

    def _apply_profile_by_path(self, path_str: str) -> None:
        if self.profile_show_all:
            self.profile_selected_path = path_str
            self.apply_selected_profile()
            return
        entry = next(
            (item for item in self.profile_tree_entries() if item.profile is not None and str(item.profile.path) == path_str),
            None,
        )
        if entry is not None:
            self.profile_tree_selected = entry.key
            self.apply_selected_profile()
            return
        profile = next((item for item in self.config.profiles if str(item.path) == path_str), None)
        if profile is None:
            return
        self.config.apply_profile(profile)
        self._after_config_changed(profile=True)
        self.profile_preview_scroll = 0
        self.toast(self.tr("profile_applied", name=profile.relative), "ok")
        self._warn_profile_compat(profile)

    # -- animation/tick -------------------------------------------------------

    # -- benchmark workspace --------------------------------------------------

    def benchmark_snapshot(self) -> dict[str, Any] | None:
        manager = self.benchmark_manager
        if manager is None:
            return None
        try:
            return manager.snapshot(lang=self.lang)
        except Exception:  # noqa: BLE001 - keep UI alive
            return None

    def benchmark_max_num_seqs(self) -> int:
        route = self.benchmark_route()
        value: Any = getattr(route, "max_num_seqs", None) if route is not None else None
        try:
            number = int(value) if value is not None else 0
        except (TypeError, ValueError):
            number = 0
        if number <= 0:
            number = max(1, self.config.get_int("MAX_NUM_SEQS", 1))
        return max(1, number)

    def benchmark_selected_groups(self) -> tuple[str, ...]:
        selected = getattr(self, "benchmark_selected", set())
        return tuple(
            group for group in data.BENCHMARK_TEST_SETS if group in selected
        )

    def benchmark_group_selected(self, group: str) -> bool:
        return group in getattr(self, "benchmark_selected", set())

    def benchmark_context_limit(self) -> int:
        try:
            value = int(float(str(self.config.get("MAX_MODEL_LEN", "") or "").strip()))
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    def toggle_benchmark_group(self, group: str) -> bool:
        if group not in data.BENCHMARK_TEST_SETS:
            return False
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return False
        selected = getattr(self, "benchmark_selected", None)
        if not isinstance(selected, set):
            selected = set(data.BENCHMARK_DEFAULT_SCOPES)
            self.benchmark_selected = selected
        if group in selected:
            selected.remove(group)
            return True
        if group == "long":
            self.open_confirm_modal(
                self.tr("benchmark_long_warning_title"),
                self.tr("benchmark_long_warning_body"),
                self._confirm_benchmark_long,
                confirm_key="benchmark_long_enable",
                cancel_key="cancel",
                danger=True,
            )
            return False
        selected.add(group)
        return True

    def _confirm_benchmark_long(self) -> None:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return
        selected = getattr(self, "benchmark_selected", None)
        if not isinstance(selected, set):
            selected = set(data.BENCHMARK_DEFAULT_SCOPES)
            self.benchmark_selected = selected
        selected.add("long")
        self.toast(self.tr("benchmark_long_enabled"), "info", ttl=3.0)

    def benchmark_concurrent_supported(self) -> bool:
        return self.benchmark_max_num_seqs() >= data.BENCHMARK_CONCURRENCY_MIN

    def benchmark_max_concurrency(self) -> int:
        if not self.benchmark_concurrent_supported():
            return 1
        return min(
            data.BENCHMARK_CONCURRENCY_MAX,
            self.benchmark_max_num_seqs(),
        )

    def benchmark_concurrency_value(self) -> int:
        if not self.benchmark_concurrent_supported():
            return 1
        value = int(getattr(self, "benchmark_concurrency", 2) or 2)
        return max(
            data.BENCHMARK_CONCURRENCY_MIN,
            min(self.benchmark_max_concurrency(), value),
        )

    def adjust_benchmark_concurrency(self, delta: int) -> None:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return
        if not self.benchmark_concurrent_supported():
            self.toast(self.tr("benchmark_concurrent_unavailable"), "warn", ttl=3.0)
            return
        value = self.benchmark_concurrency_value() + int(delta)
        value = max(
            data.BENCHMARK_CONCURRENCY_MIN,
            min(self.benchmark_max_concurrency(), value),
        )
        if value == self.benchmark_concurrency_value():
            return
        self.benchmark_concurrency = value
        self.toast(f"{self.tr('benchmark_concurrency_label')}: {value}", "info", ttl=2.2)

    def _benchmark_model_context(self) -> tuple[str, str]:
        family = str(self.config.effective_family() or "")
        model_text = (
            f"{self.config.get('SERVED_NAME', '')} "
            f"{self.config.get('MODEL_DIR', '')}"
        )
        route = self.benchmark_route()
        if route is not None:
            try:
                model_text = f"{self.chat_service_model(route)} {model_text}"
            except Exception:  # noqa: BLE001 - keep UI alive
                pass
        return family, model_text

    def benchmark_thinking_capability(self) -> dict[str, Any]:
        family, model_text = self._benchmark_model_context()
        return data.benchmark_thinking_capability(family, model_text)

    def benchmark_thinking_value(self) -> str:
        capability = self.benchmark_thinking_capability()
        options = tuple(capability.get("options") or ())
        current = str(getattr(self, "benchmark_thinking", "") or "")
        if current in options:
            return current
        return str(capability.get("default") or "off")

    def cycle_benchmark_thinking(self, delta: int = 1) -> None:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return
        capability = self.benchmark_thinking_capability()
        options = tuple(capability.get("options") or ())
        if not options:
            return
        current = self.benchmark_thinking_value()
        index = options.index(current) if current in options else 0
        value = options[(index + int(delta)) % len(options)]
        self.benchmark_thinking = value
        label = data.benchmark_thinking_label(self.lang, value)
        self.toast(
            self.tr("benchmark_thinking_toast", label=label),
            "info",
            ttl=2.2,
        )

    def benchmark_temperature_value(self) -> float:
        return data.normalize_benchmark_temperature(
            getattr(self, "benchmark_temperature", data.BENCHMARK_TEMPERATURE_MIN)
        )

    def adjust_benchmark_temperature(self, delta: int) -> None:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return
        step = data.BENCHMARK_TEMPERATURE_STEP
        current = self.benchmark_temperature_value()
        steps = round(current / step) + int(delta)
        minimum = round(data.BENCHMARK_TEMPERATURE_MIN / step)
        maximum = round(data.BENCHMARK_TEMPERATURE_MAX / step)
        value = data.normalize_benchmark_temperature(
            max(minimum, min(maximum, steps)) * step
        )
        if abs(value - current) < 1e-9:
            return
        self.benchmark_temperature = value
        self.toast(
            self.tr(
                "benchmark_temperature_toast",
                value=data.format_benchmark_temperature(value),
            ),
            "info",
            ttl=2.2,
        )

    def benchmark_route(self) -> Any | None:
        route = self.chat_route()
        if route is None:
            route = self.active_route()
        if route is None:
            return None
        if not (getattr(route, "port", None) or getattr(route, "api_root", None)):
            return None
        return route

    def start_benchmark(self, scope: str | None = None) -> bool:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.toast(self.tr("benchmark_busy"), "warn")
            return False
        try:
            groups = data.normalize_benchmark_scope(
                scope if scope is not None else self.benchmark_selected_groups()
            )
        except ValueError:
            self.toast(self.tr("benchmark_no_selection"), "warn")
            return False
        if not groups:
            self.toast(self.tr("benchmark_no_selection"), "warn")
            return False
        route = self.benchmark_route()
        if route is None:
            self.toast(self.tr("benchmark_progress_no_service"), "warn", ttl=4.0)
            return False
        if groups == ("concurrent",) and not self.benchmark_concurrent_supported():
            self.toast(self.tr("benchmark_concurrent_unavailable"), "warn", ttl=3.0)
            return False
        config_snapshot = self.config.snapshot()
        port = getattr(route, "port", None)
        api_root = getattr(route, "api_root", None)
        if not api_root:
            api_root = f"http://127.0.0.1:{port or self.config.get('PORT', '8000')}"
        family = str(
            config_snapshot.get("model_family")
            or self.config.effective_family()
            or ""
        )
        runner = data.BenchmarkRunner(
            root=self.root,
            log_dir=self.log_dir,
            api_root=api_root,
            model=self.chat_service_model(route),
            model_family=family,
            config_snapshot=config_snapshot,
            profile=str(config_snapshot.get("profile") or self.config.profile or ""),
            lang=self.lang,
            concurrency=self.benchmark_concurrency_value(),
            thinking=self.benchmark_thinking_value(),
            temperature=self.benchmark_temperature_value(),
            max_seqs=self.benchmark_max_num_seqs(),
        )
        self.benchmark_manager = runner
        self.benchmark_scope = ",".join(groups)
        self._benchmark_handled = False
        self._benchmark_report_path = ""
        self.focus_pane = "content"
        started = runner.start(groups)
        if not started:
            self.toast(self.tr("benchmark_busy"), "warn")
            return False
        return True

    def cancel_benchmark(self) -> None:
        manager = self.benchmark_manager
        if manager is None or not manager.is_running:
            return
        manager.cancel()
        self.toast(self.tr("benchmark_progress_cancelling"), "warn", ttl=2.4)

    def _open_benchmark_report_message(self, path: Path, report: str) -> None:
        self.open_message_modal(
            self.tr("benchmark_report_saved_title"),
            [
                self.tr("benchmark_report_saved_path", path=str(path)),
                self.tr("benchmark_report_saved_lines", count=len(report.splitlines())),
            ],
            [(self.tr("close"), None)],
        )

    def save_benchmark_report(
        self,
        snapshot: dict[str, Any] | None = None,
        *,
        path: Path | None = None,
    ) -> Path | None:
        snap = snapshot or self.benchmark_snapshot()
        if not snap:
            self.toast(self.tr("benchmark_progress_idle"), "warn")
            return None
        report = data.build_benchmark_report(snap, lang=self.lang)
        target = path or (
            self.log_dir
            / f"benchmark-report-{time.strftime('%Y%m%d-%H%M%S', time.localtime())}.md"
        )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(report, encoding="utf-8")
        except OSError as exc:
            self.open_message_modal(
                self.tr("benchmark_report_failed_title"),
                [self.tr("benchmark_report_failed", error=str(exc))],
                [(self.tr("close"), None)],
            )
            return None
        self._benchmark_report_path = str(target)
        self.toast(self.tr("benchmark_report_saved_title"), "ok", ttl=3.6)
        self.open_message_modal(
            self.tr("benchmark_report_saved_title"),
            [
                self.tr("benchmark_report_saved_path", path=str(target)),
                self.tr("benchmark_report_saved_lines", count=len(report.splitlines())),
            ],
            [(self.tr("close"), None)],
        )
        return target

    def open_benchmark_results_modal(self, snapshot: dict[str, Any] | None = None) -> None:
        snap = snapshot or self.benchmark_snapshot()
        if not snap:
            self.toast(self.tr("benchmark_progress_idle"), "warn")
            return
        if snap.get("running"):
            self.toast(self.tr("benchmark_progress_waiting"), "info")
            return
        rows = list(snap.get("rows") or [])
        long_rows = list(snap.get("long") or [])
        if not any(
            row.get("status") in {"ok", "failed", "cancelled"}
            for row in rows + long_rows
        ):
            self.toast(self.tr("benchmark_progress_idle"), "warn")
            return
        def save_callback() -> None:
            current = self.benchmark_snapshot()
            self.save_benchmark_report(current or snap)
        self.modal = {
            "kind": "benchmark_results",
            "snapshot": snap,
            "benchmark_live": self.benchmark_manager is not None,
            "button_i18n": [
                "benchmark_report_save",
                "benchmark_report_close",
            ],
            "selected": 0,
            "buttons": [
                (self.tr("benchmark_report_save"), save_callback),
                (self.tr("benchmark_report_close"), None),
            ],
        }

    def _handle_benchmark_done(self, snapshot: dict[str, Any]) -> None:
        if snapshot.get("cancelled"):
            self.toast(self.tr("benchmark_cancelled_toast"), "warn", ttl=4.0)
            return
        started = float(snapshot.get("started") or 0.0)
        finished = float(snapshot.get("finished") or 0.0)
        duration = max(0.0, finished - started) if started and finished else 0.0
        if snapshot.get("error"):
            self.toast(
                self.tr("benchmark_error_toast", error=str(snapshot.get("error"))[:100]),
                "danger",
                ttl=5.0,
            )
        else:
            self.toast(
                self.tr(
                    "benchmark_done_toast",
                    duration=data.format_benchmark_duration(duration),
                ),
                "ok",
                ttl=4.0,
            )
        self.open_benchmark_results_modal(snapshot)

    def _handle_benchmark_char(self, ch: str) -> bool:
        if ch in {"r", "R"}:
            self.start_benchmark()
            return True
        if ch in {"s", "S"}:
            self.toggle_benchmark_group("standard")
            return True
        if ch in {"c", "C"}:
            self.toggle_benchmark_group("concurrent")
            return True
        if ch in {"w", "W"}:
            self.toggle_benchmark_group("real")
            return True
        if ch in {"g", "G"}:
            self.toggle_benchmark_group("long")
            return True
        if ch in {"x", "X"}:
            self.cancel_benchmark()
            return True
        if ch in {"v", "V"}:
            self.open_benchmark_results_modal()
            return True
        if ch in {"[", "{"}:
            self.cycle_benchmark_thinking(-1)
            return True
        if ch in {"]", "}"}:
            self.cycle_benchmark_thinking(1)
            return True
        if ch in {",", "<"}:
            self.adjust_benchmark_temperature(-1)
            return True
        if ch in {".", ">"}:
            self.adjust_benchmark_temperature(1)
            return True
        if ch in {"+", "="}:
            self.adjust_benchmark_concurrency(1)
            return True
        if ch in {"-", "_"}:
            self.adjust_benchmark_concurrency(-1)
            return True
        return False

    def tick(self, dt: float) -> None:
        self.t += dt
        self.spinner = ui.spinner_frame(self.t, self.glyphs)
        if not self.snapshot:
            self.controller.ease(dt)
        self.drain_chat_events()
        for slot in self.all_chat_slots():
            slot.ease(dt)
        self.ensure_chat_slots()
        self.refresh_views_snapshot()
        if self.selected_route_name is None and self._frame_views:
            self.refresh_views_snapshot()
        now = time.monotonic()
        self.toasts = [item for item in self.toasts if item["expires"] > now]
        # Launch completion
        snapshot = self.launch_snapshot()
        if snapshot.get("running") and not snapshot.get("hidden"):
            if self.modal is None and snapshot.get("started", 0) > 0 and not self.launch_info.get("closed"):
                # Do not force the modal back open after the user closed it.
                pass
        if not snapshot.get("running") and snapshot.get("done") and not self._launch_handled:
            self._handle_launch_done()
        # Runtime image availability and background build
        build_snapshot = self.image_manager.snapshot()
        if not build_snapshot.get("running") and build_snapshot.get("done") and not self._build_handled:
            self._handle_build_done(build_snapshot)
        if not self.snapshot:
            self.check_runtime_image_async()
            with self._image_lock:
                image_prompt = self._image_prompt_pending and not self._image_prompted
            if (
                image_prompt
                and self.modal is None
                and self.page == "home"
                and not snapshot.get("running")
                and not build_snapshot.get("running")
            ):
                self.open_build_prompt_modal()
        # Stop completion
        stop_snapshot = self.stop_snapshot()
        if not stop_snapshot.get("running") and stop_snapshot.get("done") and not self._stop_handled:
            self._handle_stop_done()
        # Update completion
        update_snapshot = self.update_manager.snapshot()
        if (
            not update_snapshot.get("running")
            and update_snapshot.get("done")
            and not self._update_handled
        ):
            self._update_handled = True
            self._version_cache = None
            if update_snapshot.get("rc") == 0:
                self.toast(self.tr("update_done"), "ok", ttl=5.0)
            else:
                self.toast(self.tr("update_failed"), "danger", ttl=5.0)
        if self.page == "system" and self.current_system_category() == "cache" and self.t > getattr(self, "_cache_next_scan", 0.0):
            self._cache_next_scan = self.t + 2.0
            self._refresh_cache_entries(force=True)
        self._poll_gpu_stats()
        if self.page == "instances":
            self._instance_cache_at = 0.0
        update_checking = self.update_manager.checking
        if self._update_was_checking and not update_checking:
            self._update_was_checking = False
            self._update_check_auto = False
            update_snapshot = self.update_manager.snapshot()
            if update_snapshot.get("error"):
                self.toast(
                    self.tr("update_error", error=str(update_snapshot["error"])[:120]),
                    "danger",
                    ttl=5.0,
                )
            else:
                self.toast(self.tr("update_checked"), "ok")
                if update_snapshot.get("available"):
                    self._update_prompt_pending = update_snapshot
        if self._update_prompt_pending is not None and self.modal is None:
            pending = self._update_prompt_pending
            self._update_prompt_pending = None
            self.open_update_notes(pending)
        # Benchmark completion
        if self.benchmark_manager is not None:
            bench_snapshot = self.benchmark_snapshot()
            if (
                bench_snapshot is not None
                and not bench_snapshot.get("running")
                and bench_snapshot.get("done")
                and not self._benchmark_handled
            ):
                self._benchmark_handled = True
                if self.modal is None:
                    self._handle_benchmark_done(bench_snapshot)
                else:
                    self._benchmark_pending_result = bench_snapshot
        if self._benchmark_pending_result is not None and self.modal is None:
            pending_bench = self._benchmark_pending_result
            self._benchmark_pending_result = None
            self._handle_benchmark_done(pending_bench)
        # Clamp selection states
        self.home_focus = max(0, min(len(self.home_action_ids()) - 1, self.home_focus))
        self._clamp_settings()
        self._clamp_system_fields()
        # Keep selected tabs aligned
        if self.page == "models" and self.models_return_page:
            pass
        if self.page == "chat":
            self._chat_visible_est = max(3, getattr(self, "_chat_visible_est", 8))

    # -- main loop -----------------------------------------------------------

    @staticmethod
    def _frame_payload(
        lines: Sequence[str],
        previous: Sequence[str] | None = None,
        *,
        full_repaint: bool = False,
    ) -> str:
        """Build a terminal update containing only rows that changed.

        Full-screen redraws are expensive over SSH and in terminal emulators.
        Static pages produce no traffic at all, and cursor moves redraw just a
        couple of rows instead of the whole frame.
        """
        if (
            full_repaint
            or previous is None
            or len(previous) != len(lines)
        ):
            return ui.screen_payload(lines)
        parts: list[str] = []
        for index, (line, old) in enumerate(zip(lines, previous), start=1):
            if line == old:
                continue
            parts.append(f"\x1b[{index};1H{line}\x1b[0m\x1b[K")
        return "".join(parts)

    def snapshot_lines(self, width: int, height: int, color_mode: str = "none") -> list[str]:
        self.refresh_views_snapshot()
        self.controller.ease(0.016)
        self.controller.snap_displays()
        self.refresh_views_snapshot()
        canvas = self.build_canvas(width, height)
        renderer = ui.StyleRenderer(color_mode, self.theme.bg, ansi=self.theme.ansi)
        lines = canvas.render(renderer, self.theme.bg)
        return lines

    def run(self) -> int:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            print("The interactive console requires a TTY. Use --snapshot for a one-frame render.", file=sys.stderr)
            return 1
        self.ui_state.path = self.ui_state_path
        if self.ui_state.update_auto_check:
            self.auto_check_update()
        self._controller_started = True
        self.controller.start()
        renderer = ui.StyleRenderer(
            ui.resolve_color_mode(self.color_mode, sys.stdout),
            self.theme.bg,
            ansi=self.theme.ansi,
        )
        parser = ui.InputParser()
        try:
            with ui.TerminalSession() as terminal:
                last = time.monotonic()
                previous_lines: list[str] | None = None
                previous_size: tuple[int, int] | None = None
                while not self.should_quit:
                    now = time.monotonic()
                    dt = min(0.25, max(0.0, now - last))
                    last = now
                    self.tick(dt)
                    width, height = terminal.size()
                    canvas = self.build_canvas(width, height)
                    self.last_canvas = canvas
                    lines = canvas.render(renderer, self.theme.bg)
                    size = (width, height)
                    payload = self._frame_payload(
                        lines,
                        previous_lines,
                        full_repaint=previous_size != size,
                    )
                    try:
                        if payload:
                            terminal.write(payload)
                    except OSError:
                        break
                    previous_lines = lines
                    previous_size = size
                    timeout = max(0.02, 1.0 / self.fps)
                    raw = terminal.read(timeout)
                    if raw:
                        events = parser.feed(raw)
                        if parser.pending_escape:
                            extra = terminal.read(0.02)
                            if extra:
                                events.extend(parser.feed(extra))
                            else:
                                events.extend(parser.flush())
                        for event in events:
                            self.handle_event(event)
                            if self.should_quit:
                                break
        finally:
            self._controller_started = False
            self.controller.stop()
        return 0

    def close(self) -> None:
        if self.benchmark_manager is not None and self.benchmark_manager.is_running:
            self.benchmark_manager.cancel()
        self._controller_started = False
        self.controller.stop()


def _safe_entry(state: BrowserState) -> Path | None:
    if state.entries and 0 <= state.selected < len(state.entries):
        return state.entries[state.selected]
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VLLM 2080 Ti Launcher interactive console (mouse-aware, bilingual, chat + monitor)"
    )
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="Launcher repository root")
    parser.add_argument("--log-dir", default=os.environ.get("LOG_DIR", ""), help="Launcher log directory")
    parser.add_argument("--state-file", default=os.environ.get("STATE_FILE", ""), help="Launcher state file")
    parser.add_argument("--profile-dir", default=os.environ.get("PROFILE_DIR", ""), help="Route profile directory")
    parser.add_argument("--template-dir", default=os.environ.get("TEMPLATE_DIR", ""), help="Chat template directory")
    parser.add_argument("--ui-state", default=os.environ.get("LAUNCHER_UI_STATE", ""), help="Console UI state JSON")
    parser.add_argument("--lang", default=os.environ.get("LAUNCHER_UI_LANG", "auto"), choices=("auto", "en", "zh"))
    parser.add_argument("--theme", default="", choices=("", *ui.THEME_ORDER))
    parser.add_argument("--color", default="auto", choices=("auto", "always", "never"))
    parser.add_argument(
        "--page",
        default="home",
        choices=("home", "models", "topology", "profiles", "settings", "monitor", "chat", "benchmark", "system", "instances", "cache", "update"),
    )
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--snapshot", action="store_true", help="Render one frame and exit")
    parser.add_argument("--width", type=int, default=118)
    parser.add_argument("--height", type=int, default=34)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    log_dir = Path(args.log_dir).expanduser() if args.log_dir else root / "run-logs"
    state_file = Path(args.state_file).expanduser() if args.state_file else log_dir / "start-manager.state"
    profile_dir = Path(args.profile_dir).expanduser() if args.profile_dir else root / "profiles"
    template_dir = Path(args.template_dir).expanduser() if args.template_dir else profile_dir / "templates"
    ui_state_path = Path(args.ui_state).expanduser() if args.ui_state else data.default_ui_state_path()
    try:
        app = ConsoleApp(
            root=root,
            log_dir=log_dir,
            state_file=state_file,
            profile_dir=profile_dir,
            template_dir=template_dir,
            ui_state_path=ui_state_path,
            lang=args.lang,
            theme=args.theme,
            color_mode=args.color,
            page=args.page,
            fps=args.fps,
            snapshot=args.snapshot,
        )
    except Exception as exc:  # noqa: BLE001 - startup should fail cleanly
        print(f"ERROR: unable to start Launcher console: {exc}", file=sys.stderr)
        if os.environ.get("LAUNCHER_CONSOLE_DEBUG"):
            raise
        return 1
    if args.snapshot:
        try:
            app.controller.poll_once()
        except Exception:  # noqa: BLE001 - snapshot should still render
            pass
        app.refresh_views_snapshot()
        color_mode = ui.resolve_color_mode("always" if args.color == "always" else "never", sys.stdout)
        for line in app.snapshot_lines(max(40, args.width), max(12, args.height), color_mode):
            print(line)
        app.close()
        return 0
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
