#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Data, configuration and chat protocol helpers for the Launcher console.

This module is deliberately free of terminal/rendering state so it can be
tested headlessly: bilingual strings, Launcher state round-tripping, route
profile and model discovery, topology layout math, launcher command building,
and the OpenAI-compatible streaming chat protocol with thought/HTML/code
folding.
"""

from __future__ import annotations

import copy
import http.client
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import threading
import time
import urllib.parse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

try:  # pragma: no cover - import style depends on how the module is loaded
    from .launcher_ui import Line, Segment, Style, Theme, clip_text, display_width, st, wrap_segments, wrap_text
    from . import launcher_presets as presets
    from . import launcher_model_metadata as model_metadata
    from . import runtime_image as runtime_image_helper
except ImportError:  # pragma: no cover
    from launcher_ui import Line, Segment, Style, Theme, clip_text, display_width, st, wrap_segments, wrap_text
    import launcher_presets as presets
    import launcher_model_metadata as model_metadata
    import runtime_image as runtime_image_helper

PresetStore = presets.PresetStore
PresetError = presets.PresetError


# ---------------------------------------------------------------------------
# Bilingual strings
# ---------------------------------------------------------------------------

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "vLLM 2080Ti Definitive",
        "app_subtitle": "LAUNCHER CONSOLE",
        "nav_home": "Home",
        "nav_models": "Models",
        "label_mode": "mode",
        "label_port": "port",
        "label_scope": "scope",
        "label_seqs": "seqs",
        "label_ctx": "ctx",
        "label_kv": "kv",
        "target_short": "Target",
        "draft_short": "Draft",
        "folders_count": "{count} folders",
        "profile_active": "active",
        "monitor_history": "Throughput",
        "monitor_samples": "Recent requests",
        "nav_profiles": "Profiles",
        "nav_topology": "GPU",
        "nav_system": "System",
        "nav_settings": "Settings",
        "nav_monitor": "Monitor",
        "nav_chat": "Chat",
        "nav_section": "WORKSPACE",
        "service_running": "RUNNING",
        "service_starting": "STARTING",
        "service_stopped": "STOPPED",
        "service_failed": "FAILED",
        "service_stopping": "STOPPING",
        "service_idle": "IDLE",
        "live": "LIVE",
        "paused": "PAUSED",
        "read_only": "read-only",
        "language": "中文",
        "language_name": "English",
        "theme": "Theme",
        "lang_en": "English",
        "lang_zh": "简体中文",
        "prefill": "Prefill",
        "decode": "Decode",
        "total": "Total",
        "running": "Running",
        "waiting": "Waiting",
        "kv_cache": "KV cache",
        "prefix_hit": "Prefix hit",
        "req_s": "Req/s",
        "ttft": "TTFT",
        "itl": "ITL",
        "avg_req": "Avg req",
        "completed": "Completed",
        "log_stream": "LOG STREAM",
        "metrics_off": "METRICS OFF",
        "unreachable": "UNREACHABLE",
        "connecting": "CONNECTING",
        "no_service": "No managed service running",
        "service_ready": "Service ready",
        "service_started": "Service started successfully",
        "service_start_failed": "Service failed to start",
        "service_stopped_toast": "Service stopped",
        "service_stopping_toast": "Stopping service…",
        "language_switched": "Language switched",
        "theme_switched": "Theme switched",
        "profile_applied": "Profile applied: {name}",
        "profile_cleared": "Profile cleared",
        "profile_saved": "Profile saved: {name}",
        "profile_auto_applied": "Auto-applied matching profile: {name}",
        "model_selected": "Target model: {name}",
        "draft_selected": "Draft model: {name}",
        "draft_cleared": "Draft model cleared",
        "topology_applied": "Topology updated: {layout}",
        "field_saved": "{key} updated",
        "copied": "Copied",
        "loaded": "Loaded",
        "saved": "Saved",
        "cancelled": "Cancelled",
        "unknown_error": "Unknown error",
        "confirm": "Confirm",
        "cancel": "Cancel",
        "close": "Close",
        "ok": "OK",
        "save": "Save",
        "apply": "Apply",
        "clear": "Clear",
        "select": "Select",
        "open": "Open",
        "up": "Up",
        "back": "Back",
        "hide": "Hide",
        "retry": "Retry",
        "home": "Home",
        "workspace": "Workspace",
        "root": "Root",
        "recent": "Recent",
        "models_root": "Models",
        "parent_dir": "Parent folder",
        "filter": "Filter",
        "search": "Search",
        "matches_only": "Matching only",
        "all_profiles": "All profiles",
        "no_matches": "No matching items",
        "no_profiles": "No .env profiles found under {dir}",
        "no_models_here": "No model checkpoint detected here",
        "model_folder_hint": "Look for config.json (HF checkpoint) or .gguf files",
        "model_use_target": "Use as target",
        "model_use_draft": "Use as draft",
        "model_use_here": "Use this folder",
        "model_manual": "Type path…",
        "model_details": "Model details",
        "model_path": "Path",
        "model_family": "Family",
        "model_quant": "Quantization",
        "model_arch": "Architecture",
        "model_context": "Native context",
        "model_files": "Checkpoint files",
        "model_gguf": "GGUF file",
        "model_missing": "Missing target model",
        "model_missing_hint": "Choose a target model directory before starting.",
        "home_title": "Launch overview",
        "home_subtitle": "Pick a model, profile and topology — then start with one click",
        "home_target": "Target model",
        "home_draft": "Draft model",
        "home_profile": "Route profile",
        "home_topology": "GPU / DP / TP / PP",
        "home_runtime": "Runtime",
        "home_runtime_image": "Runtime image",
        "home_summary": "Launch configuration",
        "home_actions": "Actions",
        "home_recent": "Service",
        "home_checklist": "Readiness",
        "home_click_to_edit": "click to edit",
        "home_ready": "Ready to launch",
        "home_not_ready": "Needs attention",
        "home_profile_none": "No profile (manual / model defaults)",
        "home_profile_recommended": "{count} matching profile(s)",
        "home_live_metrics": "Live metrics",
        "home_live_metrics_on": "on · monitor & chat speeds available",
        "home_live_metrics_off": "off · start with live metrics to see speeds",
        "home_kv_total": "KV cache: {tokens} tokens",
        "home_kv_short": "KV {tokens} tok",
        "home_kv_concurrency": "max {value}x",
        "home_kv_blocks": "{blocks} blk × {size}",
        "home_kv_prefix": "prefix {state}",
        "start": "Start service",
        "stop": "Stop service",
        "restart": "Restart",
        "open_chat": "Open chat",
        "open_monitor": "Open monitor",
        "build_image": "Build image",
        "build_image_running": "Building image…",
        "runtime_image_ready": "ready",
        "runtime_image_missing": "runtime image missing",
        "runtime_image_missing_short": "missing",
        "runtime_image_checking": "checking…",
        "runtime_image_unknown": "not checked",
        "build_prompt_title": "Build runtime image",
        "build_prompt_body": "The Docker runtime image {image} is not built yet. Build it now with ./build.sh? This can take several minutes.",
        "build_prompt_nemo": "NemoChonk support is included (--with-nemochonk).",
        "build_now": "Build image",
        "build_later": "Later",
        "build_modal_title": "Building runtime image",
        "build_modal_running": "Running ./build.sh …",
        "build_modal_done": "Build finished",
        "build_modal_failed": "Build failed",
        "build_cancelled": "Build cancelled",
        "build_cancelling": "Cancelling build…",
        "build_cancelling_status": "Stopping the build process…",
        "build_cancelled_hint": "The image was not built. Adjust the environment and try again.",
        "build_done_hint": "The runtime image is ready.",
        "build_failed_hint": "Check the build log below, then retry or adjust the environment.",
        "build_started": "Building runtime image in the background",
        "build_done_toast": "Runtime image built successfully",
        "build_failed_toast": "Runtime image build failed",
        "build_cancelled_toast": "Runtime image build cancelled",
        "build_no_script": "build.sh was not found in the repository root",
        "build_cancel": "Cancel build",
        "build_hint_cancel": "X cancels build · Esc hides this dialog",
        "build_retry": "Retry",
        "build_start_service": "Start service",
        "starting_service": "Starting service…",
        "starting_hint": "Esc hides this dialog; launch continues in the background",
        "starting_hint_cancel": "X cancels startup · Esc hides this dialog",
        "launch_cancel": "Cancel launch",
        "launch_cancelling": "Cancelling launch…",
        "launch_cancelled": "Launch cancelled",
        "launch_cancelling_status": "Stopping startup and cleaning up processes…",
        "launch_cancel_log": "$ cancelling launch and cleaning up started processes…",
        "launch_cancelled_log": "$ launch cancelled",
        "launch_cancelled_hint": "No processes from this launch were left running. Adjust the configuration and try again.",
        "launch_cancel_failed_hint": "Some startup processes could not be stopped; check the log below.",
        "launch_cancel_failed": "Launch cancelled, but some processes may still be running",
        "launch_log": "Launch log",
        "launch_failed_hint": "Check the log below, then adjust the configuration.",
        "replace_running_title": "Service already running",
        "replace_running_body": "A running service will be replaced. Continue?",
        "stop_confirm_title": "Stop service",
        "stop_confirm_body": "Stop the running service now?",
        "quit": "Quit",
        "quit_confirm_title": "Quit launcher console",
        "quit_confirm_body": "Quit the launcher console? A running service will not be stopped.",
        "models_title": "Target model browser",
        "models_subtitle": "Browse local checkpoints like a file manager",
        "dir_browser_title": "Select directory — {label}",
        "dir_browser_subtitle": "Directory browser · Enter open · U use folder · M manual",
        "dir_use_here": "Use this folder",
        "dir_choose": "Choose directory",
        "dir_chosen": "Directory set: {path}",
        "dir_details": "Directory",
        "dir_selected": "Highlighted folder",
        "dir_current": "Current folder",
        "footer_dir_browser": "Enter open folder · U choose current folder · ↑↓ select · B parent · H home · G root · R recent · M path · / filter · Esc cancel",
        "dir_empty": "No subfolders here — use this folder or go up.",
        "models_draft_title": "Draft model browser",
        "models_draft_subtitle": "Choose the DFlash draft checkpoint (optional)",
        "profiles_title": "Route profile browser",
        "profiles_subtitle": "Presets matched to your model and GPU",
        "profiles_preview": "Profile preview",
        "profiles_save": "Save current as profile…",
        "profiles_clear": "Clear profile",
        "profiles_name_label": "New profile name",
        "profiles_overwrite_title": "Profile exists",
        "profiles_overwrite_body": "Overwrite {path}?",
        "profiles_dir_label": "Profile directory",
        "profiles_filter_all": "Show all families",
        "profiles_filter_match": "Match selected model",
        "topology_title": "GPU selection",
        "topology_subtitle": "Select GPUs · DP × TP × PP parallel layout",
        "topology_gpus": "Compute GPUs",
        "topology_dp": "Data parallel (DP)",
        "topology_tp_pp": "TP / PP layout",
        "topology_rank": "Rank layout",
        "topology_recommend": "Topology recommendation",
        "topology_auto_order": "Use recommended order",
        "topology_refresh": "Refresh GPUs",
        "topology_manual": "Manual GPU devices…",
        "topology_no_gpu": "No GPU detected by nvidia-smi; using manual selection",
        "topology_need_gpu": "Select at least one GPU",
        "topology_invalid": "DP × TP × PP must equal the selected GPU count",
        "topology_dp_unsupported": "DP selection unavailable here",
        "dp_replica_notice_title": "Multiple DP replicas",
        "dp_replica_notice_body": "DP is a multi-replica option: vLLM's concurrency limit (MAX_NUM_SEQS) and KV cache capacity apply to each replica. The actual total concurrency and KV capacity are multiplied by the replica count. When setting the concurrency limit, divide your target total concurrency by the replica count. Profiles shipped with the repository can be used seamlessly in DP mode without further manual splitting (actual concurrency and available KV space are multiplied by the DP count). For service isolation, use the multi-instance mode at the bottom left.",
        "dp_replica_notice_continue": "Continue",
        "dp_replica_notice_dont_show": "Don't show this again",
        "modal_toggle_check_hint": "Space",
        "gpu_selected": "selected",
        "gpu_free": "free",
        "settings_title": "Service settings",
        "settings_subtitle": "Click any field to edit",
        "settings_cat_runtime": "Runtime",
        "settings_cat_parallel": "KV & speculative",
        "settings_cat_chat": "Chat & tools",
        "settings_cat_multimodal": "Multimodal",
        "settings_cat_service": "Service",
        "settings_cat_appearance": "Appearance & UI",
        "settings_cat_advanced": "All keys",
        "settings_field_hint": "Enter edit · -/+ step · click < > · A overrides",
        "settings_advanced_hint": "All keys · top row adds KEY=VALUE overrides",
        "settings_empty_hint": "Default",
        "setting_edited": "Updated {key}",
        "field_on": "ON",
        "field_off": "OFF",
        "field_live_metrics": "Live metrics (LIVE_METRICS)",
        "field_auto_match": "Auto-apply matching profile",
        "field_auto_chat": "Open chat after launch",
        "field_thought_lines": "Thought preview lines",
        "field_monitor_interval": "Monitor sampling interval",
        "field_theme": "Color theme",
        "field_language": "Language",
        "field_custom": "Custom…",
        "field_default": "Default",
        "field_invalid_qwen4_partition": "Enter two layer counts totaling 40, e.g. 20,20.",
        "field_invalid_muse_partition": "Enter two layer counts totaling 52, e.g. 29,23.",
        "field_invalid_nemo_partition": "Enter four layer counts totaling 40, e.g. 12,10,10,8.",
        "field_choose": "Choose {label}",
        "field_edit": "Edit {label}",
        "field_invalid_int": "Invalid integer value",
        "field_positive_int": "Enter a positive whole number.",
        "field_invalid_float": "Invalid decimal value",
        "field_invalid_monitor_interval": "Enter a value between 0.1 and 10 seconds",
        "field_required": "Value cannot be empty",
        "field_profile_dir": "Profile directory",
        "field_template_dir": "Template directory",
        "field_draft": "Draft model path",
        "field_browse": "Browse…",
        "monitor_title": "Live monitor",
        "monitor_subtitle": "Decode, requests and waveforms",
        "monitor_no_route": "No managed service is running under this log directory",
        "monitor_no_route_hint": "Start a service from Home, or press 1 to open the launch page.",
        "monitor_recent": "Recent speeds",
        "monitor_engine": "Engine",
        "monitor_requests": "Recent requests",
        "monitor_requests_empty": "No requests yet — active requests appear here while generating.",
        "monitor_requests_empty_log": "Per-request stats need the /metrics endpoint.",
        "monitor_requests_totals": "Since {since} · {requests} req · {prompt} prompt @ {prefill} tok/s ({reused} cached) · {output} output @ {decode} tok/s",
        "monitor_requests_subtitle_active": "{count} req · {active} active",
        "monitor_session_requests": "Requests {count}",
        "monitor_session_since": "Since {since}",
        "monitor_session_avg_ttft": "Avg TTFT {value}",
        "monitor_session_avg_took": "Avg took {value}",
        "monitor_req_time": "TIME",
        "monitor_req_status": "STATUS",
        "monitor_req_prompt": "PROMPT",
        "monitor_req_reused": "CACHED",
        "monitor_req_prefill": "PREFILL",
        "monitor_req_output": "OUTPUT",
        "monitor_req_decode": "DECODE",
        "monitor_req_ttft": "TTFT",
        "monitor_req_took": "TOOK",
        "monitor_finish_stop": "Done",
        "monitor_finish_length": "Max tok",
        "monitor_finish_abort": "Stop",
        "monitor_finish_error": "Error",
        "monitor_finish_repetition": "Repeat",
        "monitor_finish_generating": "Running",
        "monitor_finish_prefill": "Prefill",
        "monitor_route": "Route",
        "monitor_help": "Help",
        "monitor_freeze": "Freeze",
        "monitor_resume": "Resume",
        "monitor_recent_empty": "No requests yet — active requests appear here while generating.",
        "monitor_stats_off": "This service was started with --disable-log-stats.",
        "monitor_stats_off_hint": "Restart it with LIVE_METRICS=1 to stream live throughput.",
        "monitor_metrics_error": "Metrics endpoint unavailable: {error}",
        "monitor_log_fallback": "Using vLLM log statistics (metrics endpoint unavailable)",
        "monitor_last_60s": "last 60s",
        "monitor_wave_peak": "peak {rate} tok/s",
        "monitor_wave_empty": "Waiting for throughput samples…",
        "monitor_slots_cache": "Slots & cache",
        "monitor_slots": "Slots {active}/{capacity}",
        "monitor_slot_idle": "idle",
        "monitor_slots_more": "+{count} more",
        "monitor_cache_prefix": "Prefix",
        "monitor_cache_detail": "cached {cached} · hit {hits}/{queries}",
        "monitor_cache_config": "blk {block} · {dtype} · pfx {state}",
        "monitor_cache_on": "on",
        "monitor_cache_off": "off",
        "monitor_slot_kv": "KV {value}",
        "monitor_slot_prefix": "pfx {value}",
        "monitor_slot_prefix_off": "pfx off",
        "monitor_slot_prefix_unknown": "pfx —",
        "monitor_sample_time": "TIME",
        "monitor_sample_pre": "PREFILL",
        "monitor_sample_dec": "DECODE",
        "monitor_sample_tot": "TOTAL",
        "monitor_sample_req": "REQ/S",
        "monitor_sample_rw": "RUN/WAIT",
        "monitor_sample_kv": "KV%",
        "monitor_sample_prefix": "PREFIX%",
        "chat_title": "Concurrent chat",
        "chat_subtitle": "Independent windows up to max concurrency",
        "chat_slot": "Slot {index}",
        "chat_slots": "Slots",
        "chat_concurrency": "Max concurrency {max}",
        "chat_active": "{active}/{max} active",
        "chat_top_speed": "Total throughput",
        "chat_slot_sum": "Slot decode sum",
        "chat_page_info": "Windows {start}-{end} / {total}",
        "chat_live_on": "live metrics on",
        "chat_live_off": "live metrics off",
        "chat_live_off_hint": "Enable Live metrics in Settings → Service to see metrics-backed speeds.",
        "fullscreen_enter": "Fullscreen",
        "fullscreen_exit": "Exit full",
        "fullscreen_entered": "Fullscreen enabled",
        "fullscreen_exited": "Fullscreen exited",
        "chat_no_service": "No running service for chat",
        "chat_no_service_hint": "Start a service from Home first. Chat becomes available as soon as the API is ready.",
        "chat_no_service_btn": "Go to launch page",
        "chat_empty_title": "Start a conversation",
        "chat_empty_hint": "Type below and press Enter. Each slot keeps its own history and live speed.",
        "chat_placeholder": "Message slot {index}… (Enter send · Ctrl+J newline · Esc leave input)",
        "chat_placeholder_unfocused": "Click or press Tab to focus slot {index} input",
        "chat_send": "Send",
        "chat_stop": "Stop",
        "chat_clear": "Clear",
        "chat_clear_all": "Clear all",
        "chat_reshuffle_prompts": "Change prompts",
        "chat_stop_generating": "Stop generating",
        "chat_user": "YOU",
        "chat_assistant": "ASSISTANT",
        "chat_system": "SYSTEM",
        "chat_thinking": "Thinking",
        "chat_thinking_stream": "Thinking…",
        "chat_thought_lines": "{count} lines",
        "chat_thought_collapsed": "expand",
        "chat_thought_earlier": "… {count} earlier · expand",
        "chat_code_lines": "{count} lines",
        "chat_html_lines": "{count} lines",
        "chat_code_more": "… {count} more · expand",
        "chat_code_earlier": "… {count} earlier · expand",
        "chat_expand_all": "Expand all",
        "chat_collapse_all": "Collapse all",
        "chat_waiting_first": "Waiting for first token…",
        "chat_prefilling": "Prefilling…",
        "chat_starting": "Sending request…",
        "chat_streaming": "Streaming",
        "chat_done": "Done",
        "chat_error": "Request failed",
        "chat_cancelled": "Cancelled",
        "chat_idle": "Idle",
        "chat_tokens": "{count} tok",
        "chat_time": "{seconds:.1f}s",
        "chat_ttft": "TTFT {seconds:.2f}s",
        "chat_avg_speed": "avg {rate:.1f} tok/s",
        "chat_speed": "{rate:.1f} tok/s",
        "chat_estimated": "est.",
        "chat_request_cancelled": "Generation cancelled",
        "chat_generation_failed": "Generation failed: {error}",
        "chat_open": "Open chat",
        "chat_expand": "Expand",
        "chat_collapse": "Collapse",
        "chat_copy": "Copy",
        "chat_copied": "Copied {label}",
        "chat_copy_failed": "Copy failed",
        "chat_save": "Save",
        "chat_saved": "Saved {path}",
        "chat_save_failed": "Save failed: {error}",
        "help_title": "Launcher console help",
        "help_keys": "Keyboard & mouse",
        "help_key_nav": "Every mouse action has a keyboard route: pages and tabs use 1-9/Tab, lists use arrows/Enter, buttons use their letter shortcuts or focus + Enter, dialogs use arrows/Enter/Esc, and mouse clicks/wheel remain available. Esc always goes up one menu level (input → content → category → sidebar), so ←/→ stay available for text editing inside inputs. Monitor and Chat have a top-right fullscreen toggle (also Ctrl+F; Esc exits fullscreen). Double-click a model to use it, a folder to open it, or a profile to apply it.",
        "help_key_tabs": "1-9 or click sidebar: switch page · 8: Benchmark · 9: System · 0: System → Update · Tab / Shift-Tab: next / previous page · F2 cycles color themes",
        "help_key_lang": "L: switch Chinese / English · T (or F2): cycle color theme · ?: open / close help",
        "help_key_quit": "Ctrl+C or Q: quit (asks for confirmation) · Esc: go up one menu level (leave input / close dialog) · Q works whenever not typing",
        "help_key_launch": "Home: Q quit, C chat, M monitor, V live metrics (use buttons/Enter for start, stop, restart) · GPU: D DP, P TP/PP, O recommendation, R refresh, M manual GPUs, [ ] focus GPU, G toggle GPU · Models: D target/draft, U/Enter use, B parent, H home, G root, R recent, M manual path, C clear draft, / filter",
        "help_key_lists": "Lists: arrows/PgUp/PgDn move, Enter opens/applies, / focuses filter, M toggles matching profiles, [ ] scrolls profile preview · Chat: X stops generation, C clears",
        "help_key_chat": "Chat: Enter edit/send · ←→ move cursor while editing · Ctrl+J newline · Tab switch slot/page · page buttons switch 8-window pages · Temp/Thinking buttons adjust sampling · PgUp/PgDn/↑↓ scroll · Esc leave input, again to parent menu · X stop · C clear",
        "help_key_fold": "Chat blocks: click a Thinking / Code / HTML header, or use [ ] to focus a block and Space/E to toggle it · once a response finishes generating, Y or the right-side Copy button copies a Code/HTML block (even when collapsed); S or Save saves it as a local file · A / Z expand / collapse all · C clears the focused slot, while the top-bar Clear all clears every window",
        "help_sources": "Data & behaviour",
        "help_source_monitor": "Monitor/chat speed uses vLLM /metrics (and falls back to vLLM log statistics). Launcher keeps live metrics (LIVE_METRICS=1) on by default.",
        "help_source_browser": "The model browser is read-only; it only inspects config.json and .gguf files. Launcher remains the single source of truth for startup validation.",
        "help_source_state": "Configuration is saved in the Launcher state file, so classic menu, non-interactive CLI, monitor and this console share the same state.",
        "help_source_lang": "Language, theme, thought preview lines and chat preferences are stored in the console UI state file.",
        "footer_nav": "1-0 pages · L lang · F2/T theme · F3/F4 instance · Tab page · ? help · Ctrl+C quit",
        "footer_editing": "Esc leave input · Enter confirm · Ctrl+J newline · Ctrl+U clear",
        "footer_modal": "↑↓/←→/Tab choose button · Enter confirm · Esc cancel · digits pick button · mouse supported",
        "footer_chat": "Enter send · Ctrl+J newline · Tab slot · PgUp/PgDn scroll · Esc leave (then X stop) · C clear",
        "footer_chat_idle": "←→/Tab slot · Enter input · PgUp/PgDn scroll · A/Z fold all · [ ] block · Space/E fold · X stop · C clear",
        "footer_models": "U/Enter use · D target/draft · / filter · B parent · H home · G root · R recent · M path · C clear draft",
        "footer_home": "Q quit · C chat · M monitor · V metrics · R GPUs · L lang · ? help",
        "footer_list": "↑↓ move · Enter open/use · / filter · U use folder · B parent · Esc blur",
        "footer_profiles": "↑↓ move · Enter apply · / filter · M matching · S save · C clear · R refresh · [ ] preview",
        "footer_topology": "[ ] GPU · G toggle GPU · D DP · P TP/PP · O recommend · R refresh · M manual · click chips too",
        "footer_settings": "↑↓ move · ←/Esc parent · → child · Enter edit · -/+ step · A override",
        "footer_monitor": "←→ route · ↑↓ scroll · Space freeze · C chat · R refresh · mouse",
        "footer_help": "Esc / ? close help · mouse clicks also work",
        "toast_launch_hidden": "Launch continues in background",
        "toast_gpus": "GPUs: {count}",
        "toast_recommendation": "Topology recommendation applied",
        "toast_recommendation_failed": "Topology probe unavailable; using selected order",
        "toast_no_running": "No running service",
        "toast_metrics_live": "Live metrics enabled for next launch",
        "toast_metrics_off": "Live metrics disabled for next launch",
        "confirm_save_profile": "Save current configuration as a profile?",
        "profile_saved_path": "Saved to {path}",
        "auto_match_on": "Auto-match profiles enabled",
        "auto_match_off": "Auto-match profiles disabled",
        "modal_hint_text": "Enter saves · Esc cancels · Ctrl+U clears the field",
        "modal_hint_confirm": "Enter confirms · Esc cancels",
        "modal_hint_choice": "↑↓ select · Enter confirm · Esc cancel",
        "launch_modal_title": "Launching service",
        "launch_modal_done": "Launch finished",
        "launch_modal_failed": "Launch failed",
        "launch_modal_running": "Running launcher.sh …",
        "model_scan_failed": "Unable to read this directory",
        "empty_dir": "Empty folder",
        "dir_parent": ".. (parent folder)",
        "model_badge_model": "MODEL",
        "model_badge_gguf": "GGUF",
        "model_badge_folder": "DIR",
        "gpu_memory": "{used}/{total} MiB",
        "gpu_label": "GPU {index}",
        "rank_labels": "Rank labels",
        "speed_ticker": "PREFILL ↑ {prefill}   DECODE ↓ {decode}",
        "max_concurrency": "Concurrency",
        "profile_recommend_score": "match",
        "topology_available": "{count} GPU(s) selected",
        "stop_in_progress": "Stopping service…",
        "restart_in_progress": "Restarting service…",
        "draft_none": "none",
        "service_log_tail": "Last log line",
        "service_api": "API",
        "service_pid": "PID",
        "service_port": "Port",
    },
    "zh": {
        "app_title": "vLLM 2080Ti Definitive",
        "app_subtitle": "启动器控制台",
        "nav_home": "首页",
        "nav_models": "模型",
        "label_mode": "模式",
        "label_port": "端口",
        "label_scope": "范围",
        "label_seqs": "并发",
        "label_ctx": "上下文",
        "label_kv": "KV",
        "target_short": "目标",
        "draft_short": "草稿",
        "folders_count": "{count} 个目录",
        "profile_active": "当前",
        "monitor_history": "吞吐",
        "monitor_samples": "最近请求",
        "nav_profiles": "配置",
        "nav_topology": "GPU",
        "nav_system": "系统",
        "nav_settings": "设置",
        "nav_monitor": "监控",
        "nav_chat": "对话",
        "nav_section": "工作区",
        "service_running": "运行中",
        "service_starting": "启动中",
        "service_stopped": "已停止",
        "service_failed": "启动失败",
        "service_stopping": "停止中",
        "service_idle": "空闲",
        "live": "实时",
        "paused": "已暂停",
        "read_only": "只读",
        "language": "EN",
        "language_name": "简体中文",
        "theme": "主题",
        "lang_en": "English",
        "lang_zh": "简体中文",
        "prefill": "预填充",
        "decode": "解码",
        "total": "合计",
        "running": "运行",
        "waiting": "等待",
        "kv_cache": "KV 缓存",
        "prefix_hit": "前缀命中",
        "req_s": "请求/秒",
        "ttft": "首字延迟",
        "itl": "字间延迟",
        "avg_req": "平均请求",
        "completed": "已完成",
        "log_stream": "日志流",
        "metrics_off": "统计关闭",
        "unreachable": "不可达",
        "connecting": "连接中",
        "no_service": "当前没有运行中的托管服务",
        "service_ready": "服务已就绪",
        "service_started": "服务启动成功",
        "service_start_failed": "服务启动失败",
        "service_stopped_toast": "服务已停止",
        "service_stopping_toast": "正在停止服务…",
        "language_switched": "已切换语言",
        "theme_switched": "已切换主题",
        "profile_applied": "已应用配置：{name}",
        "profile_cleared": "已清除配置",
        "profile_saved": "已保存配置：{name}",
        "profile_auto_applied": "已自动匹配并应用配置：{name}",
        "model_selected": "目标模型：{name}",
        "draft_selected": "草稿模型：{name}",
        "draft_cleared": "已清除草稿模型",
        "topology_applied": "拓扑已更新：{layout}",
        "field_saved": "已更新 {key}",
        "copied": "已复制",
        "loaded": "已加载",
        "saved": "已保存",
        "cancelled": "已取消",
        "unknown_error": "未知错误",
        "confirm": "确认",
        "cancel": "取消",
        "close": "关闭",
        "ok": "确定",
        "save": "保存",
        "apply": "应用",
        "clear": "清除",
        "select": "选择",
        "open": "打开",
        "up": "上一级",
        "back": "返回",
        "hide": "隐藏",
        "retry": "重试",
        "home": "主目录",
        "workspace": "工作区",
        "root": "根目录",
        "recent": "最近使用",
        "models_root": "模型目录",
        "parent_dir": "上一级目录",
        "filter": "筛选",
        "search": "搜索",
        "matches_only": "仅看匹配",
        "all_profiles": "全部配置",
        "no_matches": "没有匹配项",
        "no_profiles": "在 {dir} 下没有找到 .env 配置",
        "no_models_here": "这里没有检测到模型检查点",
        "model_folder_hint": "寻找 config.json（HF 检查点）或 .gguf 文件",
        "model_use_target": "设为目标模型",
        "model_use_draft": "设为草稿模型",
        "model_use_here": "使用当前文件夹",
        "model_manual": "手动输入路径…",
        "model_details": "模型详情",
        "model_path": "路径",
        "model_family": "模型家族",
        "model_quant": "量化方式",
        "model_arch": "架构",
        "model_context": "原生上下文",
        "model_files": "检查点文件",
        "model_gguf": "GGUF 文件",
        "model_missing": "尚未选择目标模型",
        "model_missing_hint": "启动前请先选择一个目标模型目录。",
        "home_title": "启动总览",
        "home_subtitle": "选好模型、配置和拓扑，一键启动",
        "home_target": "目标模型",
        "home_draft": "草稿模型",
        "home_profile": "路线配置",
        "home_topology": "GPU / DP / TP / PP",
        "home_runtime": "运行参数",
        "home_runtime_image": "运行时镜像",
        "home_summary": "启动配置摘要",
        "home_actions": "操作",
        "home_recent": "服务状态",
        "home_checklist": "就绪检查",
        "home_click_to_edit": "点击编辑",
        "home_ready": "可以启动",
        "home_not_ready": "还有项目需要处理",
        "home_profile_none": "未使用配置（手动 / 模型默认）",
        "home_profile_recommended": "{count} 个匹配的配置",
        "home_live_metrics": "实时指标",
        "home_live_metrics_on": "已开启 · 监控与对话可显示实时速度",
        "home_live_metrics_off": "已关闭 · 开启后才能看到实时速度",
        "home_kv_total": "KV cache 总量：{tokens} tokens",
        "home_kv_short": "KV {tokens} tokens",
        "home_kv_concurrency": "最大并发 {value}x",
        "home_kv_blocks": "{blocks} 块 × {size}",
        "home_kv_prefix": "前缀 {state}",
        "start": "启动服务",
        "stop": "停止服务",
        "restart": "重启",
        "open_chat": "打开对话",
        "open_monitor": "打开监控",
        "build_image": "构建镜像",
        "build_image_running": "正在构建镜像…",
        "runtime_image_ready": "已就绪",
        "runtime_image_missing": "运行时镜像未构建",
        "runtime_image_missing_short": "未构建",
        "runtime_image_checking": "检查中…",
        "runtime_image_unknown": "未检查",
        "build_prompt_title": "构建运行时镜像",
        "build_prompt_body": "Docker 运行时镜像 {image} 尚未构建。现在运行 ./build.sh 构建吗？这可能需要几分钟。",
        "build_prompt_nemo": "包含 NemoChonk 支持（--with-nemochonk）。",
        "build_now": "构建镜像",
        "build_later": "稍后",
        "build_modal_title": "正在构建运行时镜像",
        "build_modal_running": "正在运行 ./build.sh …",
        "build_modal_done": "构建完成",
        "build_modal_failed": "构建失败",
        "build_cancelled": "已取消构建",
        "build_cancelling": "正在取消构建…",
        "build_cancelling_status": "正在停止构建进程…",
        "build_cancelled_hint": "镜像尚未构建，请检查环境后重试。",
        "build_done_hint": "运行时镜像已就绪。",
        "build_failed_hint": "请查看下方构建日志，然后重试或调整环境。",
        "build_started": "正在后台构建运行时镜像",
        "build_done_toast": "运行时镜像构建成功",
        "build_failed_toast": "运行时镜像构建失败",
        "build_cancelled_toast": "已取消运行时镜像构建",
        "build_no_script": "仓库根目录缺少 build.sh",
        "build_cancel": "取消构建",
        "build_hint_cancel": "按 X 取消构建 · 按 Esc 收起此窗口",
        "build_retry": "重试",
        "build_start_service": "启动服务",
        "starting_service": "正在启动服务…",
        "starting_hint": "按 Esc 收起此窗口，启动会在后台继续",
        "starting_hint_cancel": "按 X 取消启动 · 按 Esc 收起此窗口",
        "launch_cancel": "取消启动",
        "launch_cancelling": "正在取消启动…",
        "launch_cancelled": "已取消启动",
        "launch_cancelling_status": "正在停止启动过程并清理已启动进程…",
        "launch_cancel_log": "$ 正在取消启动并清理已启动进程…",
        "launch_cancelled_log": "$ 已取消启动",
        "launch_cancelled_hint": "本次启动的进程已清理，可调整配置后重新启动。",
        "launch_cancel_failed_hint": "部分启动进程未能停止，请查看下方日志。",
        "launch_cancel_failed": "已取消启动，但部分进程可能仍在运行",
        "launch_log": "启动日志",
        "launch_failed_hint": "请查看下方日志，然后调整配置。",
        "replace_running_title": "服务正在运行",
        "replace_running_body": "继续启动将替换当前运行中的服务，确定吗？",
        "stop_confirm_title": "停止服务",
        "stop_confirm_body": "确定要停止当前运行中的服务吗？",
        "quit": "退出",
        "quit_confirm_title": "退出启动器控制台",
        "quit_confirm_body": "确定要退出启动器控制台吗？正在运行的服务不会被停止。",
        "models_title": "目标模型浏览器",
        "models_subtitle": "像文件管理器一样浏览本地模型",
        "dir_browser_title": "选择目录 — {label}",
        "dir_browser_subtitle": "目录浏览器 · Enter 进入 · U 选择目录 · M 手动输入",
        "dir_use_here": "选择当前目录",
        "dir_choose": "选择目录",
        "dir_chosen": "目录已设置：{path}",
        "dir_details": "目录",
        "dir_selected": "高亮文件夹",
        "dir_current": "当前目录",
        "footer_dir_browser": "Enter 进入目录 · U 选择当前目录 · ↑↓ 选择 · B 上级 · H 主目录 · G 根目录 · R 最近 · M 路径 · / 筛选 · Esc 取消",
        "dir_empty": "没有子目录，可选择当前目录或返回上一级。",
        "models_draft_title": "草稿模型浏览器",
        "models_draft_subtitle": "选择 DFlash 草稿检查点（可选）",
        "profiles_title": "路线配置浏览器",
        "profiles_subtitle": "按模型与显卡筛选预设",
        "profiles_preview": "配置预览",
        "profiles_save": "当前配置另存为…",
        "profiles_clear": "清除配置",
        "profiles_name_label": "新配置名称",
        "profiles_overwrite_title": "配置已存在",
        "profiles_overwrite_body": "是否覆盖 {path}？",
        "profiles_dir_label": "配置目录",
        "profiles_filter_all": "显示全部家族",
        "profiles_filter_match": "匹配当前模型",
        "topology_title": "GPU 选择",
        "topology_subtitle": "选择显卡 · DP × TP × PP 并行布局",
        "topology_gpus": "计算 GPU",
        "topology_dp": "数据并行（DP）",
        "topology_tp_pp": "TP / PP 布局",
        "topology_rank": "Rank 布局",
        "topology_recommend": "拓扑推荐",
        "topology_auto_order": "采用推荐顺序",
        "topology_refresh": "刷新 GPU",
        "topology_manual": "手动设置 GPU…",
        "topology_no_gpu": "nvidia-smi 未检测到 GPU，请手动选择设备",
        "topology_need_gpu": "请至少选择一个 GPU",
        "topology_invalid": "DP × TP × PP 必须等于所选 GPU 数",
        "topology_dp_unsupported": "当前版本不支持 DP",
        "dp_replica_notice_title": "多副本 DP 提示",
        "dp_replica_notice_body": "DP 为多副本选项：vLLM 内的并发数与 KV 容量均为单副本设置，实际支持的并发总数与 KV 大小为副本数量的倍数。在设置并发上限时，请按照目标总体并发数 / 副本数 折算。仓库随附的 Profile 可无缝用于 DP 模式，无需进一步手动拆分（实际并发数与可用 KV 空间会乘以 DP 数）；如需服务隔绝，请利用左下方的多实例模式进行管理。",
        "dp_replica_notice_continue": "继续",
        "dp_replica_notice_dont_show": "不再提示",
        "modal_toggle_check_hint": "空格",
        "gpu_selected": "已选",
        "gpu_free": "空闲",
        "settings_title": "服务设置",
        "settings_subtitle": "点击字段即可编辑",
        "settings_cat_runtime": "运行",
        "settings_cat_parallel": "KV 与投机解码",
        "settings_cat_chat": "对话与工具",
        "settings_cat_multimodal": "多模态",
        "settings_cat_service": "服务",
        "settings_cat_appearance": "外观与界面",
        "settings_cat_advanced": "全部参数",
        "settings_field_hint": "Enter 编辑 · -/+ 调数值 · 点击 < > · A 覆写",
        "settings_advanced_hint": "全部参数 · 顶部一行添加 KEY=VALUE 覆写",
        "settings_empty_hint": "默认",
        "setting_edited": "已更新 {key}",
        "field_on": "开",
        "field_off": "关",
        "field_live_metrics": "实时指标（LIVE_METRICS）",
        "field_auto_match": "自动应用匹配的配置",
        "field_auto_chat": "启动后自动打开对话",
        "field_thought_lines": "思考链默认预览行数",
        "field_monitor_interval": "监控采样间隔",
        "field_theme": "配色主题",
        "field_language": "语言",
        "field_custom": "自定义…",
        "field_default": "默认",
        "field_invalid_qwen4_partition": "请输入合计 40 的两段层数，例如 20,20。",
        "field_invalid_muse_partition": "请输入合计 52 的两段层数，例如 29,23。",
        "field_invalid_nemo_partition": "请输入合计 40 的四段层数，例如 12,10,10,8。",
        "field_choose": "选择 {label}",
        "field_edit": "编辑 {label}",
        "field_invalid_int": "请输入整数",
        "field_positive_int": "请输入正整数。",
        "field_invalid_float": "请输入小数",
        "field_invalid_monitor_interval": "请输入 0.1–10 秒之间的值",
        "field_required": "不能为空",
        "field_profile_dir": "配置目录",
        "field_template_dir": "模板目录",
        "field_draft": "草稿模型路径",
        "field_browse": "浏览…",
        "monitor_title": "实时监控",
        "monitor_subtitle": "解码、请求与波形",
        "monitor_no_route": "该日志目录下没有运行中的托管服务",
        "monitor_no_route_hint": "请从首页启动服务，或按 1 打开启动页。",
        "monitor_recent": "最近速度",
        "monitor_engine": "引擎",
        "monitor_requests": "最近请求",
        "monitor_requests_empty": "还没有请求 —— 生成中的请求会实时显示在这里。",
        "monitor_requests_empty_log": "逐请求统计需要 /metrics 端点。",
        "monitor_requests_totals": "自 {since} 起 · {requests} 个请求 · 输入 {prompt} @ {prefill} tok/s（复用 {reused}）· 输出 {output} @ {decode} tok/s",
        "monitor_requests_subtitle_active": "{count} 请求 · {active} 进行中",
        "monitor_session_requests": "请求 {count}",
        "monitor_session_since": "自 {since} 起",
        "monitor_session_avg_ttft": "平均 TTFT {value}",
        "monitor_session_avg_took": "平均耗时 {value}",
        "monitor_req_time": "时间",
        "monitor_req_status": "状态",
        "monitor_req_prompt": "输入",
        "monitor_req_reused": "复用",
        "monitor_req_prefill": "预填",
        "monitor_req_output": "输出",
        "monitor_req_decode": "解码",
        "monitor_req_ttft": "TTFT",
        "monitor_req_took": "耗时",
        "monitor_finish_stop": "完成",
        "monitor_finish_length": "长度",
        "monitor_finish_abort": "中止",
        "monitor_finish_error": "错误",
        "monitor_finish_repetition": "重复",
        "monitor_finish_generating": "生成中",
        "monitor_finish_prefill": "预填充",
        "monitor_route": "路线",
        "monitor_help": "帮助",
        "monitor_freeze": "冻结",
        "monitor_resume": "继续",
        "monitor_recent_empty": "还没有请求 —— 生成中的请求会实时显示在这里。",
        "monitor_stats_off": "该服务以 --disable-log-stats 启动。",
        "monitor_stats_off_hint": "请用 LIVE_METRICS=1 重新启动以获取实时吞吐。",
        "monitor_metrics_error": "指标端点不可用：{error}",
        "monitor_log_fallback": "当前使用 vLLM 日志统计（指标端点不可用）",
        "monitor_last_60s": "最近 60 秒",
        "monitor_wave_peak": "峰值 {rate} tok/s",
        "monitor_wave_empty": "等待吞吐采样…",
        "monitor_slots_cache": "槽位与缓存",
        "monitor_slots": "槽位 {active}/{capacity}",
        "monitor_slot_idle": "空闲",
        "monitor_slots_more": "另有 {count} 个",
        "monitor_cache_prefix": "前缀",
        "monitor_cache_detail": "复用 {cached} · 命中 {hits}/{queries}",
        "monitor_cache_config": "块 {block} · {dtype} · 前缀 {state}",
        "monitor_cache_on": "开",
        "monitor_cache_off": "关",
        "monitor_slot_kv": "KV {value}",
        "monitor_slot_prefix": "前缀{value}",
        "monitor_slot_prefix_off": "前缀关",
        "monitor_slot_prefix_unknown": "前缀—",
        "monitor_sample_time": "时间",
        "monitor_sample_pre": "预填充",
        "monitor_sample_dec": "解码",
        "monitor_sample_tot": "合计",
        "monitor_sample_req": "请求/秒",
        "monitor_sample_rw": "运行/等待",
        "monitor_sample_kv": "KV%",
        "monitor_sample_prefix": "前缀%",
        "chat_title": "多并发对话",
        "chat_subtitle": "按最大并发拆分独立窗口",
        "chat_slot": "窗口 {index}",
        "chat_slots": "窗口",
        "chat_concurrency": "最大并发 {max}",
        "chat_active": "{active}/{max} 活跃",
        "chat_top_speed": "总体吞吐",
        "chat_slot_sum": "窗口解码合计",
        "chat_page_info": "窗口 {start}-{end} / {total}",
        "chat_live_on": "实时指标已开启",
        "chat_live_off": "实时指标已关闭",
        "chat_live_off_hint": "在 设置 → 服务 中开启实时指标后即可看到指标速度。",
        "fullscreen_enter": "全屏",
        "fullscreen_exit": "退出全屏",
        "fullscreen_entered": "已进入全屏",
        "fullscreen_exited": "已退出全屏",
        "chat_no_service": "当前没有可用的对话服务",
        "chat_no_service_hint": "请先在首页启动服务，API 就绪后对话功能立即可用。",
        "chat_no_service_btn": "前往启动页",
        "chat_empty_title": "开始对话",
        "chat_empty_hint": "在下方输入并按 Enter 发送。每个窗口拥有独立历史和实时速度。",
        "chat_placeholder": "给窗口 {index} 发消息…（Enter 发送 · Ctrl+J 换行 · Esc 退出输入）",
        "chat_placeholder_unfocused": "点击或按 Tab 聚焦窗口 {index} 输入框",
        "chat_send": "发送",
        "chat_stop": "停止",
        "chat_clear": "清空",
        "chat_clear_all": "全部清空",
        "chat_reshuffle_prompts": "更换提示词",
        "chat_stop_generating": "停止生成",
        "chat_user": "你",
        "chat_assistant": "助手",
        "chat_system": "系统",
        "chat_thinking": "思考过程",
        "chat_thinking_stream": "思考中…",
        "chat_thought_lines": "{count} 行",
        "chat_thought_collapsed": "展开",
        "chat_thought_earlier": "… 前面还有 {count} 行 · 展开",
        "chat_code_lines": "{count} 行",
        "chat_html_lines": "{count} 行",
        "chat_code_more": "… 还有 {count} 行 · 展开",
        "chat_code_earlier": "… 前面还有 {count} 行 · 展开",
        "chat_expand_all": "全部展开",
        "chat_collapse_all": "全部收起",
        "chat_waiting_first": "等待首个 token…",
        "chat_prefilling": "预填充中…",
        "chat_starting": "正在发送请求…",
        "chat_streaming": "生成中",
        "chat_done": "完成",
        "chat_error": "请求失败",
        "chat_cancelled": "已取消",
        "chat_idle": "空闲",
        "chat_tokens": "{count} tok",
        "chat_time": "{seconds:.1f}s",
        "chat_ttft": "首字 {seconds:.2f}s",
        "chat_avg_speed": "平均 {rate:.1f} tok/s",
        "chat_speed": "{rate:.1f} tok/s",
        "chat_estimated": "估算",
        "chat_request_cancelled": "已停止生成",
        "chat_generation_failed": "生成失败：{error}",
        "chat_open": "打开对话",
        "chat_expand": "展开",
        "chat_collapse": "收起",
        "chat_copy": "复制",
        "chat_copied": "已复制 {label}",
        "chat_copy_failed": "复制失败",
        "chat_save": "保存",
        "chat_saved": "已保存到 {path}",
        "chat_save_failed": "保存失败：{error}",
        "help_title": "启动器控制台帮助",
        "help_keys": "键盘与鼠标",
        "help_key_nav": "鼠标上的每个操作都有纯键盘路径：页面/标签用 1-9/Tab，列表用方向键/Enter，按钮用字母快捷键或焦点+Enter，弹窗用方向键/Enter/Esc；鼠标点击与滚轮仍然可用。Esc 始终返回上一级菜单（输入 → 内容 → 分类 → 侧栏），输入框内的 ←/→ 始终留给文本编辑。监控页与对话页右上角都有全屏切换（也可按 Ctrl+F，Esc 退出全屏）。双击模型直接使用、双击目录进入、双击配置应用。",
        "help_key_tabs": "1-9 或点击侧边栏：切换页面 · 8：性能测试 · 9：系统 · 0：系统 → 更新 · Tab / Shift-Tab：下一页 / 上一页 · F2 切换配色主题",
        "help_key_lang": "L：中英文切换 · T（或 F2）：切换配色主题 · ?：打开 / 关闭帮助",
        "help_key_quit": "Ctrl+C 或 Q：退出（会弹出确认） · Esc：返回上一级菜单（退出输入框 / 关闭弹窗） · 非输入状态按 Q 即可退出",
        "help_key_launch": "首页：Q 退出、C 对话、M 监控、V 实时指标（启动、停止、重启用按钮或 Enter） · GPU 页：D DP、P TP/PP、O 推荐、R 刷新、M 手动 GPU、[ ] 移动 GPU 焦点、G 切换 GPU · 模型页：D 目标/草稿、U/Enter 使用、B 上级、H 主目录、G 根目录、R 最近、M 手动路径、C 清除草稿、/ 筛选",
        "help_key_lists": "列表：方向键/PgUp/PgDn 移动、Enter 打开/应用、/ 聚焦筛选、M 仅看匹配配置、[ ] 滚动配置预览 · 对话：X 停止生成、C 清空",
        "help_key_chat": "对话：Enter 编辑/发送 · 编辑中 ←→ 移动光标 · Ctrl+J 换行 · Tab 切换窗口/翻页 · 页码按钮切换每页 8 个窗口 · 温度/思考按钮调整采样参数 · PgUp/PgDn/↑↓ 滚动 · Esc 退出输入，再按回上一级菜单 · X 停止 · C 清空",
        "help_key_fold": "对话块：点击“思考过程 / 代码 / HTML”标题，或用 [ ] 移动块焦点后按 Space/E 展开或折叠 · 生成完成后，代码/HTML 块标题右侧可点“复制”或按 Y 复制（折叠时也可用），点“保存”或按 S 保存为本地文件 · A / Z 全部展开/收起 · C 清空当前窗口，顶部条“全部清空”清空所有窗口",
        "help_sources": "数据与行为",
        "help_source_monitor": "监控与对话速度来自 vLLM /metrics，并在不可用时回退到日志统计；Launcher 默认开启实时指标（LIVE_METRICS=1）。",
        "help_source_browser": "模型浏览器只读，仅检查 config.json 与 .gguf 文件；最终启动校验仍由 Launcher 负责。",
        "help_source_state": "配置写入 Launcher 状态文件，因此经典菜单、非交互命令行、监控台和控制台共享同一份状态。",
        "help_source_lang": "语言、主题、思考链预览行数与对话偏好保存在控制台 UI 状态文件中。",
        "footer_nav": "1-0 页面 · L 语言 · F2/T 主题 · F3/F4 实例 · Tab 翻页 · ? 帮助 · Ctrl+C 退出",
        "footer_editing": "Esc 退出输入 · Enter 确认 · Ctrl+J 换行 · Ctrl+U 清空",
        "footer_modal": "↑↓/←→/Tab 选择按钮 · Enter 确认 · Esc 取消 · 数字键直达 · 支持鼠标",
        "footer_chat": "Enter 发送 · Ctrl+J 换行 · Tab 切窗口 · PgUp/PgDn 滚动 · Esc 退出（再按 X 停止） · C 清空",
        "footer_chat_idle": "←→/Tab 切窗口 · Enter 输入 · PgUp/PgDn 滚动 · A/Z 全部折叠 · [ ] 块焦点 · Space/E 折叠 · X 停止 · C 清空",
        "footer_models": "U/Enter 使用 · D 目标/草稿 · / 筛选 · B 上级 · H 主目录 · G 根目录 · R 最近 · M 路径 · C 清除草稿",
        "footer_home": "Q 退出 · C 对话 · M 监控 · V 指标 · R 刷新 GPU · L 语言 · ? 帮助",
        "footer_list": "↑↓ 移动 · Enter 打开/使用 · / 筛选 · U 使用目录 · B 上一级 · Esc 退出筛选",
        "footer_profiles": "↑↓ 移动 · Enter 应用 · / 筛选 · M 仅匹配 · S 保存 · C 清除 · R 刷新 · [ ] 预览滚动",
        "footer_topology": "[ ] 选择 GPU · G 切换 GPU · D DP · P TP/PP · O 推荐 · R 刷新 · M 手动 · 支持点击芯片",
        "footer_settings": "↑↓ 移动 · ←/Esc 上级 · → 下级 · Enter 编辑 · -/+ 调数值 · A 覆写",
        "footer_monitor": "←→ 路线 · ↑↓ 滚动 · Space 冻结 · C 对话 · R 刷新 · 鼠标",
        "footer_help": "Esc / ? 关闭帮助 · 也支持鼠标点击",
        "toast_launch_hidden": "启动在后台继续",
        "toast_gpus": "GPU：{count} 张",
        "toast_recommendation": "已应用拓扑推荐",
        "toast_recommendation_failed": "拓扑探测不可用，保留当前顺序",
        "toast_no_running": "当前没有运行中的服务",
        "toast_metrics_live": "下次启动将开启实时指标",
        "toast_metrics_off": "下次启动将关闭实时指标",
        "confirm_save_profile": "将当前配置保存为路线配置？",
        "profile_saved_path": "已保存到 {path}",
        "auto_match_on": "已开启自动匹配配置",
        "auto_match_off": "已关闭自动匹配配置",
        "modal_hint_text": "Enter 保存 · Esc 取消 · Ctrl+U 清空输入",
        "modal_hint_confirm": "Enter 确认 · Esc 取消",
        "modal_hint_choice": "↑↓ 选择 · Enter 确认 · Esc 取消",
        "launch_modal_title": "正在启动服务",
        "launch_modal_done": "启动完成",
        "launch_modal_failed": "启动失败",
        "launch_modal_running": "正在运行 launcher.sh …",
        "model_scan_failed": "无法读取该目录",
        "empty_dir": "空文件夹",
        "dir_parent": "..（上一级目录）",
        "model_badge_model": "模型",
        "model_badge_gguf": "GGUF",
        "model_badge_folder": "目录",
        "gpu_memory": "{used}/{total} MiB",
        "gpu_label": "GPU {index}",
        "rank_labels": "Rank 标签",
        "speed_ticker": "预填充 ↑ {prefill}   解码 ↓ {decode}",
        "max_concurrency": "并发上限",
        "profile_recommend_score": "匹配",
        "topology_available": "已选 {count} 张 GPU",
        "stop_in_progress": "正在停止服务…",
        "restart_in_progress": "正在重启服务…",
        "draft_none": "无",
        "service_log_tail": "最后日志",
        "service_api": "API",
        "service_pid": "PID",
        "service_port": "端口",
    },
}

EXTRA_I18N: dict[str, dict[str, str]] = {
    "en": {
        "nav_instances": "Instances",
        "nav_cache": "JIT Cache",
        "nav_update": "Update",
        "active_instance": "Active instance",
        "instances_title": "Instance details",
        "instances_subtitle": "API endpoints and resource usage for the active instance",
        "instances_section": "Instances",
        "instances_new": "New instance",
        "instances_rename": "Rename",
        "instances_delete": "Delete",
        "instances_refresh": "Refresh",
        "instances_active": "ACTIVE",
        "instances_gateway": "Gateway / OpenAI API",
        "instances_resources": "Resource usage",
        "instances_model": "Model",
        "instances_profile": "Profile",
        "instances_gpus": "GPUs",
        "instances_port": "Port",
        "instances_scope": "Scope",
        "instances_served_name": "Served name",
        "instances_status": "Status",
        "instances_api_local": "Local API",
        "instances_api_lan": "LAN API",
        "instances_health": "Health",
        "instances_no_api": "Service is not running",
        "instances_openai": "OpenAI endpoint",
        "instances_curl_hint": "curl {url}/chat/completions -H 'Content-Type: application/json' -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'",
        "instances_vram": "GPU memory budget",
        "instances_ram": "Host RAM",
        "instances_rss": "Memory (RSS)",
        "instances_cpu": "CPU",
        "instances_kv": "KV cache",
        "instances_disk_kv": "Disk KV staging",
        "instances_owner": "Owner",
        "instances_free": "free",
        "instances_start": "Start",
        "instances_stop": "Stop",
        "instances_restart": "Restart",
        "instances_edit_model": "Edit model",
        "instances_edit_profile": "Edit profile",
        "instances_edit_settings": "Edit settings",
        "instances_edit_topology": "Edit GPUs",
        "instances_open_chat": "Open chat",
        "instances_open_monitor": "Open monitor",
        "instances_no_free_gpu": "No free GPUs for a new instance. Reduce the current topology or stop another instance first.",
        "instances_gpu_conflict": "GPU conflict with running instance {name}: {gpus}",
        "instances_delete_confirm_title": "Delete instance",
        "instances_delete_confirm_body": "Delete instance “{name}” and its state/log directory? The service must be stopped first.",
        "instances_deleted": "Instance deleted",
        "instances_created": "Instance created: {name}",
        "instances_renamed": "Instance renamed",
        "instances_switched": "Switched to {name}",
        "instances_new_name": "New instance name",
        "instances_name_label": "Instance name",
        "instances_launching": "Launching instance {name}…",
        "instances_host_mem": "{used} / {total} MiB used",
        "instances_gpu_usage": "GPU {index}  {used}/{total} MiB  {util}%",
        "instances_pid": "PID",
        "instances_main": "main",
        "instances_empty": "No instances yet",
        "instances_selector": "Instance",
        "instances_all_endpoints": "All instance endpoints",
        "instances_no_endpoints": "No running instance APIs",
        "instances_port_conflict": "Port {port} is already used by instance {name}",
        "instances_no_running": "Not running",
        "instances_running": "running",
        "instances_stopped": "stopped",
        "instances_starting": "starting",
        "instances_cannot_delete_main": "The main instance cannot be deleted; edit or reset it instead.",
        "instances_copy_hint": "Clones the current model/profile/settings and auto-assigns a free port and GPUs.",
        "instances_switch_hint": "Click an instance to select it; monitor and chat follow the active instance.",
        "instances_resource_breakdown": "Instance resource usage",
        "instances_ram_used": "Host RAM used",
        "instances_ram_rss": "Instance RSS",
        "instances_ram_kv": "Configured KV",
        "instances_ram_disk": "Disk KV CPU staging",
        "instances_start_failed": "Instance could not start",
        "instances_need_model": "Select a model before creating another instance",
        "presets_save": "Save preset",
        "presets_load": "Load preset",
        "presets_import": "Import preset",
        "presets_save_title": "Save instance preset",
        "presets_name_label": "Preset name",
        "presets_overwrite_title": "Preset exists",
        "presets_overwrite_body": "Overwrite preset “{name}”?",
        "presets_saved": "Preset saved: {name}",
        "presets_load_title": "Load instance preset",
        "presets_load_subtitle": "Choose a saved configuration to apply to the active instance",
        "presets_loaded": "Preset loaded: {name}",
        "presets_load_restart": "Restart the service to use the loaded preset.",
        "presets_import_title": "Import instance preset",
        "presets_import_label": "Preset file path",
        "presets_import_hint": "Enter the path to a saved instance preset JSON file",
        "presets_import_missing": "Preset file not found: {path}",
        "presets_imported": "Preset imported and loaded: {name}",
        "presets_empty": "No saved instance presets in {path}. Save the current configuration or import a preset file.",
        "presets_running_confirm_title": "Apply preset to running instance",
        "presets_running_confirm_body": "Instance “{name}” is running. Apply preset “{preset}” to its configuration? Restart the service to use the new settings.",
        "presets_manage_hint": "Saved presets are user-owned files under {path}; they are not part of the repository.",
        "cache_title": "JIT cache manager",
        "cache_subtitle": "SHA-keyed bundles with saved launch configs",
        "cache_empty": "No JIT cache bundles found",
        "cache_refresh": "Refresh",
        "cache_clear": "Clear all",
        "cache_delete": "Delete",
        "cache_bind": "Bind current config",
        "cache_reuse": "Reuse config",
        "cache_reuse_short": "Reuse",
        "cache_bind_short": "Bind",
        "cache_list_title": "Cache bundles",
        "cache_reused": "Configuration restored from cache {sha}",
        "cache_bound": "Current configuration bound to cache {sha}",
        "cache_deleted": "Cache deleted",
        "cache_cleared": "All JIT caches cleared",
        "cache_delete_confirm_title": "Delete cache",
        "cache_delete_confirm_body": "Delete JIT cache bundle {sha} ({path})? This cannot be undone.",
        "cache_clear_confirm_title": "Clear all JIT caches",
        "cache_clear_confirm_body": "Delete all {count} JIT cache bundles ({size})? This cannot be undone.",
        "cache_sha": "SHA",
        "cache_path": "Path",
        "cache_size": "Size",
        "cache_files": "Files",
        "cache_components": "Components",
        "cache_config": "Bound launch configuration",
        "cache_no_config": "No configuration bound yet — press B to bind the current configuration.",
        "cache_total": "{count} bundles · {size}",
        "cache_details": "Cache details",
        "cache_reuse_hint": "Click a cache to inspect it; double-click, Enter or the button restores its saved configuration.",
        "cache_clear_hint": "Use Delete / Clear all to reclaim disk space; restart or reuse settings afterwards.",
        "cache_auto_bound": "Cache bound to last launched configuration",
        "cache_hint": "Hint: cached JIT kernels make the next startup faster; keep bundles per runtime version.",
        "cache_bind_hint": "Bind the active instance configuration to the selected cache.",
        "cache_size_unknown": "n/a",
        "update_title": "Runtime update",
        "update_subtitle": "Check, read release notes and apply ./update.sh",
        "update_check": "Check",
        "update_run": "Update",
        "update_run_build": "Update + build",
        "update_rebuild": "Rebuild",
        "update_checking": "Checking for updates…",
        "update_local": "Local version",
        "update_remote": "Remote version",
        "update_status": "Status",
        "update_up_to_date": "Up to date",
        "update_available": "Update available",
        "update_blocked": "Update blocked",
        "update_git_branch": "Git branch",
        "update_git_commit": "Git commit",
        "update_git_dirty": "Git dirty",
        "update_git_upstream": "Upstream",
        "update_git_behind": "Commits behind",
        "update_mode_git": "Git checkout",
        "update_mode_archive": "Release archive",
        "update_log": "Update log",
        "update_no_log": "No update log yet. Press C to check or U to update.",
        "update_confirm_title": "Run runtime update",
        "update_confirm_body": "Run ./update.sh on the {channel} channel now? Services continue running but may need a restart after the update.",
        "update_confirm_build_body": "Run ./update.sh on the {channel} channel and rebuild the runtime image? This can take a while.",
        "update_confirm_run": "Run update",
        "update_started": "Update started",
        "update_done": "Update finished successfully",
        "update_failed": "Update failed",
        "update_checked": "Update check finished",
        "update_error": "Update check failed: {error}",
        "update_busy": "Another update is already running",
        "update_no_script": "update.sh was not found in the repository root",
        "update_hint": "C check · U update · B update+build · R rebuild · N notes · A auto-check · S stable · D dev · PgUp/PgDn log",
        "update_notes_title": "Update v{version} — release notes",
        "update_notes_empty": "No release notes were provided for this version.",
        "update_notes_unavailable": "No release notes available yet — run a check first.",
        "update_notes_button": "Release notes",
        "update_later": "Later",
        "update_install": "Update…",
        "update_auto_on": "Auto-check: ON",
        "update_auto_off": "Auto-check: OFF",
        "update_auto_toggle": "Auto-check",
        "update_auto_enabled": "Startup update check enabled",
        "update_auto_disabled": "Startup update check disabled",
        "update_channel": "Channel",
        "update_channel_stable": "Stable",
        "update_channel_dev": "Dev",
        "update_channel_dev_with_ref": "Dev ({ref})",
        "update_channel_set": "Update channel: {channel}",
        "update_channel_busy": "Wait for the current update task to finish before switching channels",
        "modal_hint_notes": "↑↓/PgUp/PgDn scroll · ←→/Tab buttons · Enter confirm · Esc close",
        "field_optimization_level": "vLLM optimization level (-O0..-O3)",
        "field_prefill_interval": "Prefill schedule interval (steps)",
        "field_spec_metrics": "Per-request spec decode metrics",
        "field_attention_backend": "Attention backend",
        "field_sm75_prefer_humming": "SM75 prefer Humming",
        "field_deepseek_marlin": "DeepSeek GGUF Marlin",
        "field_spec_attention_backend": "Draft attention backend",
        "field_spec_kv_dtype": "Draft KV cache dtype",
        "field_spec_draft_tp": "Draft tensor parallel size",
        "field_spec_disable_padded": "Disable padded drafter batch",
        "field_spec_local_argmax": "Draft local argmax reduction",
        "field_dflash_prep_seq_lens": "FlashInfer speculative seq_lens prefetch",
        "field_muse_merge_gate": "Muse W4A8 output-gate merge",
        "field_triton_splitk": "Triton non-causal split-K",
        "field_mamba_cache_mode": "Mamba cache mode",
        "field_custom_all_reduce": "Custom all-reduce mode",
        "field_disable_custom_all_reduce": "Disable custom all-reduce",
        "field_disable_hybrid_kv": "Disable hybrid KV manager",
        "field_allow_kv_oversubscription": "Allow KV cache oversubscription",
        "field_disable_prefix_cache": "Disable prefix caching",
        "field_language_only": "Language model only",
        "field_skip_mm_profiling": "Skip multimodal profiling",
        "field_strict_tool": "Strict tool calling",
        "field_compilation_config": "Compilation config JSON",
        "field_additional_config": "Additional config JSON",
        "field_api_origins": "Allowed API origins",
        "field_mm_image_limit": "Max images per request",
        "field_mm_max_image_tokens": "Max image tokens per image",
        "field_mm_limit_json": "Multimodal limits JSON",
        "field_gguf_qsa_cpu": "GGUF QSA CPU GiB",
        "field_gguf_qsa_gpu": "GGUF QSA GPU MiB",
        "field_gguf_expert_cpu": "GGUF expert CPU GiB",
        "field_gguf_expert_slots": "GGUF expert cache slots",
        "field_gguf_file": "GGUF file",
        "field_gguf_mm_proj": "GGUF multimodal projector",
        "field_ple_placement": "PLE placement",
        "field_chat_template_file": "Chat template file",
        "field_tool_parser_plugin": "Tool parser plugin",
        "field_reasoning_budget": "Reasoning budget",
        "field_thinking_history": "Thinking history (adaptive is experimental)",
        "field_default_template_kwargs": "Default chat template kwargs",
        "field_cuda_order": "CUDA device order",
        "settings_cat_model": "Model-specific",
        "settings_cat_kv": "Cache",
        "settings_cat_speculative": "Speculative decoding",
        "settings_cat_parallel": "Parallel & layout",
        "settings_cat_endpoint": "Endpoint",
        "settings_cat_context": "Context & batching",
        "settings_cat_steering": "Activation steering",
        "settings_cat_cache": "JIT Cache",
        "settings_cat_update": "Update",
        "settings_cat_paths": "Runtime & paths",
        "settings_cat_environment": "Startup & runtime",
        "sys_path_runtime_root": "Runtime root",
        "sys_path_tools": "Tools directory",
        "sys_path_log_dir": "Log directory",
        "sys_path_chat_save": "Chat export directory",
        "sys_path_state_file": "State file",
        "sys_path_jit_cache": "JIT cache directory",
        "sys_path_kv_disk_cache": "Disk KV cache directory",
        "sys_path_jit_meta": "JIT metadata file",
        "sys_path_ui_state": "Console UI state",
        "sys_path_instance_file": "Instance registry",
        "system_paths_hint": "Profile, template, log, chat export, JIT cache and disk KV cache dirs are editable · other paths are runtime-managed (read-only)",
        "system_paths_browse_badge": "Editable",
        "system_paths_readonly_badge": "Read-only",
        "system_path_readonly": "This path is managed by the runtime and is read-only here.",
        "system_path_disabled": "Disabled",
        "footer_system_paths": "↑↓ path · Enter edit directory · ←/Esc panel · ? help",
        "system_environment_hint": "Launcher and container startup options · service state",
        "footer_system_environment": "↑↓ field · Enter edit · ←/Esc panel · ? help",
        "system_appearance_hint": "Console UI preferences · UI state file",
        "footer_system_appearance": "↑↓ field · Enter edit · ←/Esc panel · ? help",
        "settings_model_hint": "Select a model to unlock model-specific options. Model-only settings stay in their functional groups (KV, parallel, …) and are highlighted there.",
        "settings_model_badge": "MODEL",
        "settings_model_locked": "Select a model first",
        "settings_model_fields": "{family} options",
        "field_custom_override": "Custom parameter overrides (KEY=VALUE)",
        "custom_overrides_title": "Custom parameter overrides",
        "custom_overrides_label": "KEY=VALUE pairs, separated by ; (empty clears custom keys)",
        "custom_overrides_entry_hint": "KEY=VALUE; KEY2=VALUE2 (Enter)",
        "custom_overrides_summary": "{count} custom override(s)",
        "custom_overrides_saved": "Saved {count} custom override(s)",
        "custom_overrides_invalid": "Invalid override: {entry}",
        "custom_overrides_invalid_key": "Invalid parameter name: {name}",
        "custom_overrides_badge": "OVERRIDE",
        "field_stepped": "{label}: {value}",
        "help_key_numbers": "Settings numbers: -/+ or [ ] or < > on the focused numeric field steps to the next proportional/binary ladder value (e.g. 1M→512K, 4096→3072→2048); Enter still opens exact input",
        "help_key_overrides": "Settings overrides: A (or the first row under Advanced) opens the custom KEY=VALUE override editor; keys are passed with --set, and VLLM_* overrides are forwarded to the runtime container",
        "modal_step_hint": "Click < > or press [ ] / < > to step the value · Enter confirms",
        "footer_instances": "N new · R rename · D delete · T/P restart · F refresh · F3/F4 switch · C chat · M monitor · Q quit",
        "footer_cache": "↑↓ select · Enter reuse · B bind · D delete · C clear all · R refresh",
        "footer_update": "C check · U update · B update+build · R rebuild · N notes · A auto-check · S stable · D dev · PgUp/PgDn log",
        "footer_nav_menu": "↑↓ page · → enter · 1-9 jump · 0 update · ? help",
        "footer_settings_cat": "↑↓ category · → content · ←/Esc nav",
        "footer_system_cat": "↑↓ panel · → content · ←/Esc nav",
        "update_yes": "yes",
        "update_no": "no",
        "chat_no_blocks": "No foldable blocks in this chat slot",
        "chat_block_focus": "Block {index}/{total}: {block}",
        "field_ctx_size_hint": "Qwen4 only supports DCP2 with TP4 × PP1, FP8/FP16 KV, BLNHC and DFlash2/looped AR.",
        "help_key_tools": "Instances: F3/F4 switch globally, or click a row in the sidebar; click the header chip or INSTANCES header to open details. System holds runtime paths (Profile/Template dirs editable via directory browser; runtime root/tools/log/state/JIT/UI paths shown read-only), startup & runtime options (startup timeout, smoke-test skip, CUDA device order), appearance/language preferences, Help (full operations guide), About (project, author and runtime info), JIT cache and Update (JIT Cache: R/B/U/Enter/D/C; Update: C check, U update, B update+build, N notes, A startup auto-check, S stable channel, D dev channel).",
        "help_source_update": "System → Update calls ./update.sh, auto-checks once at startup (A toggles), follows the official stable release by default and can switch to the development branch dev (D), shows release notes before asking to update, and streams the log.",
        "help_source_cache": "System → JIT Cache lists .cache/vllm-docker-* style bundles with SHA keys, deletion and saved-config reuse.",
        "profiles_show_all": "Show all",
        "profiles_folders": "Folders",
        "profiles_folder_preview": "Folder preview",
        "profiles_folder_count": "{count} profiles",
        "profiles_folder_hint": "Folder · Enter opens",
        "profiles_folder_open": "Open folder",
        "profiles_path": "Path",
        "footer_profiles": "↑↓ move · Enter apply · A folders · / filter · M matching · W guide · S save · C clear · R refresh · [ ] preview",
        "footer_profiles_tree": "↑↓ move · Enter open/apply · ←/B up · G root · A show all · / filter · M matching · W guide · S save · C clear · R refresh",
        "profiles_guide": "Profile guide",
        "profile_guide_title": "Profile guide",
        "profile_guide_busy": "Finish or cancel the current profile guide before starting another.",
        "profile_guide_launch_busy": "Another service launch is still running; wait for it to finish or cancel it before launching the profile guide result.",
        "profile_guide_switch_blocked": "Finish or cancel the profile guide before switching instances.",
        "profile_guide_step_title": "Profile guide · {topic}",
        "profile_guide_progress": "Step {step}/{total}",
        "profile_guide_back": "Back",
        "profile_guide_next": "Next",
        "profile_guide_start": "Start service",
        "profile_guide_dspine_requires": "DSpine2 requires a Qwen4 MoE target model (MODEL_FAMILY=qwen4_moe).",
        "profile_guide_dspark_requires": "DSpark requires an Inkling2 or DeepSeek-V4.1 target model.",
        "profile_guide_dspine_locked_note": "The DSpine2 route locks concurrency=1, text-only input, FP8 KV and context <= 131072.",
        "profile_guide_context_dspine_limit": "DSpine2 supports at most 131072 context tokens.",
        "profile_guide_concurrency_title": "Concurrency",
        "profile_guide_concurrency_label": "Max concurrent sessions (MAX_NUM_SEQS)",
        "profile_guide_spec_enable_title": "Speculative decoding",
        "profile_guide_spec_enable_label": "Enable speculative decoding?",
        "profile_guide_spec_ar": "No draft model (AR)",
        "profile_guide_spec_ar_desc": "Autoregressive decoding: SPECULATIVE_METHOD=none, SPECULATIVE_TOKENS=0",
        "profile_guide_spec_enable": "Use a speculative draft model",
        "profile_guide_spec_enable_desc": "Choose draft type and count",
        "profile_guide_spec_type_title": "Speculative type",
        "profile_guide_spec_type_subtitle": "Options are ordered: DFlash2, DSpine2, DSpark, MTP",
        "profile_guide_spec_dflash2": "DFlash2",
        "profile_guide_spec_dflash2_desc": "Default 7 draft tokens; separate DFlash2 draft model",
        "profile_guide_spec_dspine": "DSpine2",
        "profile_guide_spec_dspine_desc": "Default 7 draft tokens; Qwen4 DSpine2 draft",
        "profile_guide_spec_dspark": "DSpark",
        "profile_guide_spec_dspark_desc": "Default 7 draft tokens; Inkling2 / DeepSeek DSpark draft",
        "profile_guide_spec_mtp": "MTP",
        "profile_guide_spec_mtp_desc": "Default 3 draft tokens; model-native MTP head",
        "profile_guide_spec_tokens_title": "Prediction count",
        "profile_guide_spec_tokens_label": "{kind} draft tokens per step (default {default})",
        "profile_guide_spec_dspine_tokens": "DSpine2 requires exactly 7 draft tokens.",
        "profile_guide_draft_title": "Draft model",
        "profile_guide_draft_label": "Draft model directory (leave blank to keep current or auto-detect)",
        "profile_guide_positive_int": "Enter a positive integer.",
        "profile_guide_kv_title": "KV precision",
        "profile_guide_kv_subtitle": "Choose the target model's KV cache precision",
        "profile_guide_mm_title": "Multimodal input",
        "profile_guide_mm_yes": "Enable text + image",
        "profile_guide_mm_yes_desc": "Keep multimodal inputs enabled",
        "profile_guide_mm_no": "Text only",
        "profile_guide_mm_no_desc": "Disable image inputs",
        "profile_guide_mm_tokens_title": "Multimodal reservation",
        "profile_guide_mm_tokens_label": "Reserved tokens per image (default max supported: {max})",
        "profile_guide_mm_tokens_note": "This sets the image token limit (images_kwargs.max_image_tokens or the model's image-size limit).",
        "profile_guide_prefill_title": "Prefill chunk",
        "profile_guide_prefill_label": "Max batched/prefill tokens (MAX_BATCHED_TOKENS)",
        "profile_guide_kv_budget_title": "KV capacity",
        "profile_guide_kv_budget_label": "Use all available GPU memory for KV allocation?",
        "profile_guide_kv_auto": "Automatic KV allocation",
        "profile_guide_kv_auto_desc": "Let vLLM allocate KV cache from the remaining GPU memory within GPU_UTIL",
        "profile_guide_kv_fixed": "Fixed KV budget",
        "profile_guide_kv_fixed_desc": "Set a fixed KV_CACHE_MIB budget per GPU",
        "profile_guide_kv_mib_title": "Fixed KV budget",
        "profile_guide_kv_mib_label": "KV budget per GPU (MiB)",
        "profile_guide_positive_mib": "Enter a positive MiB value.",
        "profile_guide_gpu_util_title": "GPU memory utilization",
        "profile_guide_gpu_util_label": "GPU memory utilization (0 < value < 1, default 0.9)",
        "profile_guide_gpu_util_note": "Leave headroom for temporary workspace allocations. The value must be below 1.0; extreme values such as 0.9999999 are accepted.",
        "profile_guide_gpu_util_invalid": "Enter a number greater than 0 and strictly less than 1.0.",
        "profile_guide_context_title": "Single-session context",
        "profile_guide_context_label": "Target context length in tokens (default 262144 = 262K)",
        "profile_guide_context_note": "Profile names use decimal thousands (1K = 1000 tokens), so 262144 is written as 262K.",
        "profile_guide_retry_title": "Allocation fallback",
        "profile_guide_retry_label": "Automatically adjust if KV allocation or startup memory fails?",
        "profile_guide_retry_yes": "Automatic retry",
        "profile_guide_retry_yes_desc": "Fit KV tokens conservatively, and lower GPU_UTIL on startup GPU OOM",
        "profile_guide_retry_no": "Do not retry",
        "profile_guide_retry_no_desc": "Show the startup failure without changing the configuration",
        "profile_guide_retry_mode_title": "Reallocation priority",
        "profile_guide_retry_concurrency": "Prefer concurrency",
        "profile_guide_retry_concurrency_desc": "Keep MAX_NUM_SEQS and reduce the per-session context",
        "profile_guide_retry_context": "Prefer context length",
        "profile_guide_retry_context_desc": "Keep MAX_MODEL_LEN and reduce MAX_NUM_SEQS",
        "profile_guide_retry_gpu_util_toast": "Startup ran out of GPU memory; lowering GPU_UTIL to {gpu_util} and retrying.",
        "profile_guide_retry_toast": "KV capacity {total} tokens is below target; retrying {concurrency} × {context}.",
        "profile_guide_retry_exhausted": "KV allocation or GPU memory failed and no further conservative configuration could be derived.",
        "profile_guide_success_title": "Service passed",
        "profile_guide_success_body": "Service started with {summary}. Save this configuration as a profile?",
        "profile_guide_save_profile": "Save profile",
        "profile_guide_not_now": "Not now",
        "profile_guide_save_title": "Save profile",
        "profile_guide_save_label": "Profile name (editable default: {name})",
        "profile_guide_summary": "{spec} · {kv} · {concurrency}×{context} · {message}",
        "file_browser_title": "Select file — {label}",
        "file_browser_subtitle": "File browser · Enter open/select · U use file · M manual",
        "file_use": "Use file",
        "file_choose": "Choose file",
        "file_chosen": "File set: {path}",
        "file_not_found": "File not found: {path}",
        "file_path_required": "Enter a file path",
        "file_details": "File",
        "file_selected": "Highlighted file",
        "file_empty": "No selectable files here — open a folder or press M to type a path.",
        "file_size": "Size",
        "footer_file_browser": "Enter open/choose · U select file · ↑↓ select · B parent · H home · G root · R recent · M manual · / filter · Esc cancel",
        "picker_items_count": "{count} items",
        "arch_force_confirm_title": "Use SM75 feature settings?",
        "arch_force_confirm_body": "Forcing SM75 features may cause compatibility and quality issues; use at your own risk. This only lifts the console gate and passes saved values; launcher hard checks still apply, and the repository image is still in use.",
        "arch_force_confirm_ok": "I understand, enable",
        "arch_force_on": "SM75 feature settings forced on (use at your own risk)",
        "arch_force_off": "SM75 feature settings disabled; mainline compatibility mode restored",
        "arch_force_auto_reset": "Pure SM75 GPUs selected: SM75 feature settings reset to native mode",
        "arch_force_not_applicable": "Current GPU selection does not need SM75 feature override",
        "arch_field_disabled_toast": "SM75-only setting is disabled on non-SM75 GPUs. Enable “Use SM75 feature settings” to edit it.",
        "arch_option_disabled_toast": "This value is not supported in mainline compatibility mode",
        "arch_custom_override_blocked": "Blocked SM75-only override keys in compatibility mode: {keys}",
        "arch_force_key_reserved": "FORCE_SM75_FEATURES is controlled only by the settings-page SM75 feature switch (confirmation required).",
        "settings_arch_disabled_empty": "SM75 only (disabled)",
        "arch_value_inactive": "{value} (not active)",
        "arch_value_inactive_fallback": "{value} (not active → {fallback})",
        "profile_compat_warning": "Mainline compatibility mode: profile SM75-only values are saved but not applied: {keys}",
        "profile_saved_compat": "Saved profile {name} in mainline compatibility mode (SM75-only fields omitted)",
        "profile_guide_arch_compat_note": "Mainline compatibility mode: only mainline-safe spec/KV options are offered; SM75-only routes are hidden.",
        "arch_mode_native": "SM75 native",
        "arch_mode_compat": "Mainline compatibility (repository image)",
        "arch_mode_forced": "SM75 features forced (at your own risk)",
        "arch_banner_native": "All selected GPUs are SM75: SM75 feature settings are active.",
        "arch_banner_compat": "Non-SM75 GPU selected: falling back to vLLM mainline compatibility settings. SM75-only fields stay in place but are disabled and not applied; the current repository image is still used.",
        "arch_banner_forced": "SM75 features forcibly enabled on non-SM75 GPU. Compatibility and quality issues are possible; you bear the risk. Launcher hard checks still apply.",
        "arch_banner_mixed": "Mixed SM75 and non-SM75 GPUs: the whole instance uses mainline compatibility mode (warning).",
        "arch_banner_legacy": "Selected GPU is older than SM75 and is not supported by SM75 kernels; use mainline compatibility mode and expect failures.",
        "arch_banner_unknown": "GPU compute capability unknown: treated as mainline compatibility mode for safety.",
        "arch_switch_label": "Use SM75 feature settings",
        "arch_switch_hint": "Console gate only; launcher hard checks still apply",
        "arch_compat_short": "compat",
        "arch_forced_short": "forced SM75",
        "profile_guide_force_notice": "SM75 feature override is on; profile wizard will still keep the selected GPU architecture in mind.",
        "arch_summary_sm75": "SM75 native",
        "arch_summary_compat": "mainline compat",
        "arch_summary_forced": "forced SM75",
        "arch_summary_mixed": "mixed → mainline compat",
        "arch_summary_legacy": "<SM75 warning",
        "arch_summary_unknown": "unknown cap → compat",
    },
    "zh": {
        "nav_instances": "实例管理",
        "nav_cache": "JIT 缓存",
        "nav_update": "更新",
        "active_instance": "当前实例",
        "instances_title": "实例详情",
        "instances_subtitle": "当前实例的 API 与资源占用",
        "instances_section": "实例管理",
        "instances_new": "新建实例",
        "instances_rename": "重命名",
        "instances_delete": "删除",
        "instances_refresh": "刷新",
        "instances_active": "当前",
        "instances_gateway": "网关 / OpenAI API",
        "instances_resources": "资源占用",
        "instances_model": "模型",
        "instances_profile": "配置",
        "instances_gpus": "GPU",
        "instances_port": "端口",
        "instances_scope": "范围",
        "instances_served_name": "对外模型名",
        "instances_status": "状态",
        "instances_api_local": "本地 API",
        "instances_api_lan": "局域网 API",
        "instances_health": "健康检查",
        "instances_no_api": "服务未运行",
        "instances_openai": "OpenAI 端点",
        "instances_curl_hint": "curl {url}/chat/completions -H 'Content-Type: application/json' -d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]}}'",
        "instances_vram": "显存预算",
        "instances_ram": "主机内存",
        "instances_rss": "内存（RSS）",
        "instances_cpu": "CPU",
        "instances_kv": "KV 缓存",
        "instances_disk_kv": "磁盘 KV 暂存",
        "instances_owner": "归属",
        "instances_free": "空闲",
        "instances_start": "启动",
        "instances_stop": "停止",
        "instances_restart": "重启",
        "instances_edit_model": "编辑模型",
        "instances_edit_profile": "编辑配置",
        "instances_edit_settings": "编辑设置",
        "instances_edit_topology": "编辑 GPU",
        "instances_open_chat": "打开对话",
        "instances_open_monitor": "打开监控",
        "instances_no_free_gpu": "没有空闲 GPU 可用于新实例。请先缩小当前拓扑或停止其他实例。",
        "instances_gpu_conflict": "GPU 与运行中的实例 {name} 冲突：{gpus}",
        "instances_delete_confirm_title": "删除实例",
        "instances_delete_confirm_body": "确定删除实例“{name}”及其状态/日志目录吗？删除前必须先停止服务。",
        "instances_deleted": "实例已删除",
        "instances_created": "已创建实例：{name}",
        "instances_renamed": "实例已重命名",
        "instances_switched": "已切换到实例 {name}",
        "instances_new_name": "新实例名称",
        "instances_name_label": "实例名称",
        "instances_launching": "正在启动实例 {name}…",
        "instances_host_mem": "{used} / {total} MiB 已用",
        "instances_gpu_usage": "GPU {index}  {used}/{total} MiB  {util}%",
        "instances_pid": "PID",
        "instances_main": "主实例",
        "instances_empty": "还没有实例",
        "instances_selector": "实例",
        "instances_all_endpoints": "全部实例 API 端点",
        "instances_no_endpoints": "当前没有运行中的实例 API",
        "instances_port_conflict": "端口 {port} 已被实例 {name} 占用",
        "instances_no_running": "未运行",
        "instances_running": "运行中",
        "instances_stopped": "已停止",
        "instances_starting": "启动中",
        "instances_cannot_delete_main": "主实例不能删除；如需更换请直接编辑或重置。",
        "instances_copy_hint": "复制当前模型/配置/设置，并自动分配空闲端口和 GPU。",
        "instances_switch_hint": "点击实例即可选择；监控和对话都会跟随当前实例。",
        "instances_resource_breakdown": "实例资源占用",
        "instances_ram_used": "主机内存已用",
        "instances_ram_rss": "实例 RSS",
        "instances_ram_kv": "配置的 KV",
        "instances_ram_disk": "磁盘 KV CPU 暂存",
        "instances_start_failed": "实例启动失败",
        "instances_need_model": "请先选择模型，再创建新实例",
        "presets_save": "保存预设",
        "presets_load": "载入预设",
        "presets_import": "导入预设",
        "presets_save_title": "保存实例预设",
        "presets_name_label": "预设名称",
        "presets_overwrite_title": "预设已存在",
        "presets_overwrite_body": "确定覆盖预设“{name}”吗？",
        "presets_saved": "预设已保存：{name}",
        "presets_load_title": "载入实例预设",
        "presets_load_subtitle": "选择一份已保存的配置应用到当前实例",
        "presets_loaded": "已载入预设：{name}",
        "presets_load_restart": "请重启服务以使用新载入的预设。",
        "presets_import_title": "导入实例预设",
        "presets_import_label": "预设文件路径",
        "presets_import_hint": "请输入已保存的实例预设 JSON 文件路径",
        "presets_import_missing": "找不到预设文件：{path}",
        "presets_imported": "预设已导入并载入：{name}",
        "presets_empty": "{path} 中还没有实例预设。请保存当前配置或导入预设文件。",
        "presets_running_confirm_title": "将预设应用到运行中的实例",
        "presets_running_confirm_body": "实例“{name}”正在运行。确定将预设“{preset}”应用到它的配置吗？需要重启服务才能使用新设置。",
        "presets_manage_hint": "已保存的预设是用户自有文件，位于 {path}，不随仓库发布。",
        "cache_title": "JIT 缓存管理",
        "cache_subtitle": "按 SHA 管理缓存包，并复用已保存的启动配置",
        "cache_empty": "未找到 JIT 缓存目录",
        "cache_refresh": "刷新",
        "cache_clear": "一键清空",
        "cache_delete": "删除",
        "cache_bind": "绑定当前配置",
        "cache_reuse": "复用配置",
        "cache_reuse_short": "复用",
        "cache_bind_short": "绑定",
        "cache_list_title": "缓存包",
        "cache_reused": "已从缓存 {sha} 复用配置",
        "cache_bound": "当前配置已绑定到缓存 {sha}",
        "cache_deleted": "缓存已删除",
        "cache_cleared": "已清空全部 JIT 缓存",
        "cache_delete_confirm_title": "删除缓存",
        "cache_delete_confirm_body": "确定删除 JIT 缓存包 {sha}（{path}）吗？此操作不可恢复。",
        "cache_clear_confirm_title": "清空全部 JIT 缓存",
        "cache_clear_confirm_body": "确定删除全部 {count} 个 JIT 缓存包（{size}）吗？此操作不可恢复。",
        "cache_sha": "SHA",
        "cache_path": "路径",
        "cache_size": "大小",
        "cache_files": "文件数",
        "cache_components": "组成",
        "cache_config": "绑定的启动配置",
        "cache_no_config": "尚未绑定配置——按 B 可将当前配置绑定到此缓存。",
        "cache_total": "{count} 个缓存包 · {size}",
        "cache_details": "缓存详情",
        "cache_reuse_hint": "单击缓存查看详情；双击、Enter 或按钮可恢复其保存的启动配置。",
        "cache_clear_hint": "使用删除 / 一键清空回收磁盘空间；之后可重新启动或复用配置。",
        "cache_auto_bound": "已将上次启动配置绑定到缓存",
        "cache_hint": "提示：JIT 内核缓存可以加快下次启动；建议按运行时版本保留缓存包。",
        "cache_bind_hint": "把当前实例配置绑定到选中的缓存。",
        "cache_size_unknown": "未知",
        "update_title": "运行时更新",
        "update_subtitle": "检查更新、查看更新说明并执行 ./update.sh",
        "update_check": "检查更新",
        "update_run": "更新",
        "update_run_build": "更新并构建",
        "update_rebuild": "重新构建",
        "update_checking": "正在检查更新…",
        "update_local": "本地版本",
        "update_remote": "远程版本",
        "update_status": "状态",
        "update_up_to_date": "已是最新",
        "update_available": "有新版本",
        "update_blocked": "无法更新",
        "update_git_branch": "Git 分支",
        "update_git_commit": "Git 提交",
        "update_git_dirty": "工作区改动",
        "update_git_upstream": "上游分支",
        "update_git_behind": "落后提交数",
        "update_mode_git": "Git 工作树",
        "update_mode_archive": "发布归档",
        "update_log": "更新日志",
        "update_no_log": "暂无更新日志。按 C 检查更新，按 U 开始更新。",
        "update_confirm_title": "执行运行时更新",
        "update_confirm_body": "现在在“{channel}”更新渠道运行 ./update.sh 吗？运行中的服务会继续运行，但更新后可能需要重启。",
        "update_confirm_build_body": "在“{channel}”更新渠道运行 ./update.sh 并重新构建运行时镜像吗？这可能需要一些时间。",
        "update_confirm_run": "开始更新",
        "update_started": "更新已开始",
        "update_done": "更新成功完成",
        "update_failed": "更新失败",
        "update_checked": "更新检查完成",
        "update_error": "检查更新失败：{error}",
        "update_busy": "已有更新任务在运行",
        "update_no_script": "仓库根目录中未找到 update.sh",
        "update_hint": "C 检查 · U 更新 · B 更新并构建 · R 重建 · N 更新说明 · A 自动检查 · S 正式版 · D 开发版 · PgUp/PgDn 日志",
        "update_notes_title": "v{version} 更新说明",
        "update_notes_empty": "该版本未提供更新说明。",
        "update_notes_unavailable": "暂无更新说明，请先检查更新。",
        "update_notes_button": "更新说明",
        "update_later": "稍后",
        "update_install": "更新…",
        "update_auto_on": "自动检查：开",
        "update_auto_off": "自动检查：关",
        "update_auto_toggle": "自动检查",
        "update_auto_enabled": "已开启启动时自动检查更新",
        "update_auto_disabled": "已关闭启动时自动检查更新",
        "update_channel": "渠道",
        "update_channel_stable": "正式版",
        "update_channel_dev": "开发版",
        "update_channel_dev_with_ref": "开发版（{ref}）",
        "update_channel_set": "更新渠道：{channel}",
        "update_channel_busy": "当前更新任务进行中，完成后再切换渠道",
        "modal_hint_notes": "↑↓/PgUp/PgDn 滚动 · ←→/Tab 选按钮 · Enter 确认 · Esc 关闭",
        "field_optimization_level": "vLLM 优化级别（-O0..-O3）",
        "field_prefill_interval": "Prefill 调度间隔（步）",
        "field_spec_metrics": "逐请求投机解码指标",
        "field_attention_backend": "注意力后端",
        "field_sm75_prefer_humming": "SM75 优先 Humming",
        "field_deepseek_marlin": "DeepSeek GGUF Marlin",
        "field_spec_attention_backend": "草稿注意力后端",
        "field_spec_kv_dtype": "草稿 KV 精度",
        "field_spec_draft_tp": "草稿张量并行度",
        "field_spec_disable_padded": "禁用草稿 padding batch",
        "field_spec_local_argmax": "草稿本地 argmax 归约",
        "field_dflash_prep_seq_lens": "FlashInfer 投机 seq_lens 预取",
        "field_muse_merge_gate": "Muse W4A8 输出门控合并",
        "field_triton_splitk": "Triton 非因果 split-K",
        "field_mamba_cache_mode": "Mamba 缓存模式",
        "field_custom_all_reduce": "自定义 all-reduce 模式",
        "field_disable_custom_all_reduce": "禁用自定义 all-reduce",
        "field_disable_hybrid_kv": "禁用混合 KV 管理器",
        "field_allow_kv_oversubscription": "允许 KV 缓存超售",
        "field_disable_prefix_cache": "禁用前缀缓存",
        "field_language_only": "仅语言模型",
        "field_skip_mm_profiling": "跳过多模态 profiling",
        "field_strict_tool": "严格工具调用",
        "field_compilation_config": "编译配置 JSON",
        "field_additional_config": "附加配置 JSON",
        "field_api_origins": "允许的 API Origin",
        "field_mm_image_limit": "每条请求最多图片数",
        "field_mm_max_image_tokens": "单图最大图像 token 数",
        "field_mm_limit_json": "多模态限制 JSON",
        "field_gguf_qsa_cpu": "GGUF QSA CPU GiB",
        "field_gguf_qsa_gpu": "GGUF QSA GPU MiB",
        "field_gguf_expert_cpu": "GGUF 专家 CPU GiB",
        "field_gguf_expert_slots": "GGUF 专家缓存槽",
        "field_gguf_file": "GGUF 文件",
        "field_gguf_mm_proj": "GGUF 多模态投影器",
        "field_ple_placement": "PLE 放置位置",
        "field_chat_template_file": "对话模板文件",
        "field_tool_parser_plugin": "工具解析插件",
        "field_reasoning_budget": "推理预算",
        "field_thinking_history": "历史思考（adaptive 为实验选项）",
        "field_default_template_kwargs": "默认对话模板参数",
        "field_cuda_order": "CUDA 设备顺序",
        "settings_cat_model": "模型专属",
        "settings_cat_kv": "缓存",
        "settings_cat_speculative": "投机解码",
        "settings_cat_parallel": "并行与布局",
        "settings_cat_endpoint": "服务端点",
        "settings_cat_context": "上下文与并发",
        "settings_cat_steering": "激活引导",
        "settings_cat_cache": "JIT 缓存",
        "settings_cat_update": "更新",
        "settings_cat_paths": "运行时与目录",
        "settings_cat_environment": "启动与运行环境",
        "sys_path_runtime_root": "运行时根目录",
        "sys_path_tools": "工具目录",
        "sys_path_log_dir": "日志目录",
        "sys_path_chat_save": "对话导出目录",
        "sys_path_state_file": "状态文件",
        "sys_path_jit_cache": "JIT 缓存目录",
        "sys_path_kv_disk_cache": "磁盘 KV 缓存目录",
        "sys_path_jit_meta": "JIT 元数据文件",
        "sys_path_ui_state": "控制台 UI 状态",
        "sys_path_instance_file": "实例注册表",
        "system_paths_hint": "配置、模板、日志、对话导出、JIT 缓存与磁盘 KV 缓存目录可设置 · 其余为运行时管理的只读路径",
        "system_paths_browse_badge": "可设置",
        "system_paths_readonly_badge": "只读",
        "system_path_readonly": "该路径由运行时管理，此处只读。",
        "system_path_disabled": "未启用",
        "footer_system_paths": "↑↓ 路径 · Enter 设置目录 · ←/Esc 分类 · ? 帮助",
        "system_environment_hint": "启动器与容器启动选项 · 服务状态",
        "footer_system_environment": "↑↓ 字段 · Enter 编辑 · ←/Esc 分类 · ? 帮助",
        "system_appearance_hint": "控制台界面偏好 · UI 状态文件",
        "footer_system_appearance": "↑↓ 字段 · Enter 编辑 · ←/Esc 分类 · ? 帮助",
        "settings_model_hint": "选择模型后会显示该架构专属选项；属于 KV、并行等功能域的模型专属设置仍留在对应分类中，并用专属颜色高亮。",
        "settings_model_badge": "模型",
        "settings_model_locked": "请先选择模型",
        "settings_model_fields": "{family} 专属选项",
        "field_custom_override": "自定义参数覆写（KEY=VALUE）",
        "custom_overrides_title": "自定义参数覆写",
        "custom_overrides_label": "每项 KEY=VALUE，多个用分号分隔（留空可清除自定义项）",
        "custom_overrides_entry_hint": "KEY=VALUE；多项用 ; 分隔（Enter）",
        "custom_overrides_summary": "{count} 项自定义覆写",
        "custom_overrides_saved": "已保存 {count} 项自定义覆写",
        "custom_overrides_invalid": "覆写格式无效：{entry}",
        "custom_overrides_invalid_key": "参数名无效：{name}",
        "custom_overrides_badge": "覆写",
        "field_stepped": "{label}：{value}",
        "help_key_numbers": "设置数字项：聚焦后按 -/+、[ ] 或 < >，按比例阶梯快速调整（如 1M→512K、4096→3072→2048）；Enter 仍可精确输入",
        "help_key_overrides": "设置覆写：按 A（或进入“高级”分类顶部）打开自定义 KEY=VALUE 覆写编辑器；参数通过 --set 传入，VLLM_* 覆写会转发进运行时容器",
        "modal_step_hint": "点击 < > 或按 [ ] / < > 阶梯调整数值 · Enter 确认",
        "footer_instances": "N 新建 · R 重命名 · D 删除 · T/P 重启 · F 刷新 · F3/F4 切换 · C 对话 · M 监控 · Q 退出",
        "footer_cache": "↑↓ 选择 · Enter 复用 · B 绑定 · D 删除 · C 清空全部 · R 刷新",
        "footer_update": "C 检查 · U 更新 · B 更新并构建 · R 重建 · N 更新说明 · A 自动检查 · S 正式版 · D 开发版 · PgUp/PgDn 日志",
        "footer_nav_menu": "↑↓ 页面 · → 进入 · 1-9 跳转 · 0 更新 · ? 帮助",
        "footer_settings_cat": "↑↓ 分类 · → 内容 · ←/Esc 导航",
        "footer_system_cat": "↑↓ 面板 · → 内容 · ←/Esc 导航",
        "update_yes": "是",
        "update_no": "否",
        "chat_no_blocks": "当前对话窗口没有可折叠的块",
        "chat_block_focus": "块 {index}/{total}：{block}",
        "field_ctx_size_hint": "Qwen4 仅在 TP4 × PP1、FP8/FP16 KV、BLNHC 与 DFlash2/循环 AR 下支持 DCP2。",
        "help_key_tools": "实例：任意页面按 F3/F4，或点击侧栏列表切换；点击顶部实例标签或 INSTANCES 标题打开详情。系统页包含运行时与目录（配置/模板目录可用目录浏览器修改；运行时根目录/工具目录/日志/状态/JIT/UI 路径只读展示）、启动与运行环境（启动超时、跳过 smoke 测试、CUDA 设备顺序）、外观与界面偏好、帮助（完整操作指南）、关于（项目、作者与运行时信息）、JIT 缓存与更新（JIT 缓存：R/B/U/Enter/D/C；更新：C 检查、U 更新、B 更新并构建、N 更新说明、A 启动自动检查、S 正式版渠道、D 开发版渠道）。",
        "help_source_update": "系统 → 更新调用仓库里的 ./update.sh；启动时自动检查一次（A 可关闭），默认跟踪正式版 Release，可切换为开发分支 dev（D），发现新版本先展示更新说明再询问是否更新，日志实时滚动。",
        "help_source_cache": "系统 → JIT 缓存列出 .cache/vllm-docker-* 等缓存目录，可按 SHA 管理、删除并复用绑定的启动配置。",
        "profiles_show_all": "显示全部",
        "profiles_folders": "目录",
        "profiles_folder_preview": "目录预览",
        "profiles_folder_count": "{count} 个配置",
        "profiles_folder_hint": "目录 · Enter 进入",
        "profiles_folder_open": "进入目录",
        "profiles_path": "位置",
        "footer_profiles": "↑↓ 移动 · Enter 应用 · A 目录 · / 筛选 · M 仅匹配 · W 配置向导 · S 保存 · C 清除 · R 刷新 · [ ] 预览",
        "footer_profiles_tree": "↑↓ 移动 · Enter 进入/应用 · ←/B 上级 · G 根目录 · A 显示全部 · / 筛选 · M 仅匹配 · W 配置向导 · S 保存 · C 清除",
        "profiles_guide": "配置向导",
        "profile_guide_title": "配置向导",
        "profile_guide_busy": "请先完成或取消当前配置向导，再启动新的向导。",
        "profile_guide_launch_busy": "另一个服务启动仍在进行中，请等待它完成或取消后再启动配置向导结果。",
        "profile_guide_switch_blocked": "请先完成或取消配置向导，再切换实例。",
        "profile_guide_step_title": "配置向导 · {topic}",
        "profile_guide_progress": "第 {step}/{total} 步",
        "profile_guide_back": "上一步",
        "profile_guide_next": "下一步",
        "profile_guide_start": "启动服务",
        "profile_guide_dspine_requires": "DSpine2 需要 Qwen4 MoE 目标模型（MODEL_FAMILY=qwen4_moe）。",
        "profile_guide_dspark_requires": "DSpark 需要 Inkling2 或 DeepSeek-V4.1 目标模型。",
        "profile_guide_dspine_locked_note": "DSpine2 路线锁定并发=1、仅文本、FP8 KV 且上下文 ≤ 131072。",
        "profile_guide_context_dspine_limit": "DSpine2 最多支持 131072 上下文 tokens。",
        "profile_guide_concurrency_title": "并发数",
        "profile_guide_concurrency_label": "最大并发会话数（MAX_NUM_SEQS）",
        "profile_guide_spec_enable_title": "投机解码",
        "profile_guide_spec_enable_label": "是否启用投机解码草稿模型？",
        "profile_guide_spec_ar": "不使用草稿模型（AR）",
        "profile_guide_spec_ar_desc": "自回归解码：SPECULATIVE_METHOD=none，SPECULATIVE_TOKENS=0",
        "profile_guide_spec_enable": "启用投机解码草稿模型",
        "profile_guide_spec_enable_desc": "选择类型与预测数",
        "profile_guide_spec_type_title": "投机类型",
        "profile_guide_spec_type_subtitle": "选项顺序：DFlash2、DSpine2、DSpark、MTP",
        "profile_guide_spec_dflash2": "DFlash2",
        "profile_guide_spec_dflash2_desc": "预测数默认 7；使用独立 DFlash2 草稿模型",
        "profile_guide_spec_dspine": "DSpine2",
        "profile_guide_spec_dspine_desc": "预测数默认 7；Qwen4 专用 DSpine2 草稿",
        "profile_guide_spec_dspark": "DSpark",
        "profile_guide_spec_dspark_desc": "预测数默认 7；Inkling2 / DeepSeek DSpark 草稿",
        "profile_guide_spec_mtp": "MTP",
        "profile_guide_spec_mtp_desc": "预测数默认 3；模型内置 MTP 头",
        "profile_guide_spec_tokens_title": "预测数",
        "profile_guide_spec_tokens_label": "{kind} 每步预测 token 数（默认 {default}）",
        "profile_guide_spec_dspine_tokens": "DSpine2 要求预测数固定为 7。",
        "profile_guide_draft_title": "草稿模型",
        "profile_guide_draft_label": "草稿模型目录（留空则保留当前值或自动探测）",
        "profile_guide_positive_int": "请输入正整数。",
        "profile_guide_kv_title": "KV 精度",
        "profile_guide_kv_subtitle": "选择目标模型的 KV 缓存精度",
        "profile_guide_mm_title": "多模态",
        "profile_guide_mm_yes": "启用文本 + 图像",
        "profile_guide_mm_yes_desc": "保留多模态输入能力",
        "profile_guide_mm_no": "仅文本",
        "profile_guide_mm_no_desc": "关闭图像输入",
        "profile_guide_mm_tokens_title": "多模态预留",
        "profile_guide_mm_tokens_label": "单图预留 token 数（默认按最大支持值：{max}）",
        "profile_guide_mm_tokens_note": "写入图像 token 上限（images_kwargs.max_image_tokens 或模型的图像尺寸限制）。",
        "profile_guide_prefill_title": "预填充 chunk",
        "profile_guide_prefill_label": "最大批处理/预填充 token 数（MAX_BATCHED_TOKENS）",
        "profile_guide_kv_budget_title": "KV 容量",
        "profile_guide_kv_budget_label": "是否允许将全部显存容量用于 KV 分配？",
        "profile_guide_kv_auto": "自动 KV 分配",
        "profile_guide_kv_auto_desc": "由 vLLM 在 GPU_UTIL 限额内使用剩余显存分配 KV 缓存",
        "profile_guide_kv_fixed": "固定 KV 预算",
        "profile_guide_kv_fixed_desc": "为每张 GPU 指定固定 KV_CACHE_MIB 预算",
        "profile_guide_kv_mib_title": "固定 KV 预算",
        "profile_guide_kv_mib_label": "每张 GPU 的 KV 预算（MiB）",
        "profile_guide_positive_mib": "请输入大于 0 的 MiB 数值。",
        "profile_guide_gpu_util_title": "显存容量利用率",
        "profile_guide_gpu_util_label": "GPU 显存利用率（0 < 数值 < 1，默认 0.9）",
        "profile_guide_gpu_util_note": "需要为临时工作区预留冗余，必须小于 1.0；可填 0.9999999 等极值，越接近 1 越极限。",
        "profile_guide_gpu_util_invalid": "请输入大于 0 且严格小于 1.0 的数值。",
        "profile_guide_context_title": "单会话目标上下文",
        "profile_guide_context_label": "目标上下文长度（tokens，默认 262144 = 262K）",
        "profile_guide_context_note": "配置命名使用十进制千位（1K = 1000 tokens），262144 写作 262K。",
        "profile_guide_retry_title": "分配失败回退",
        "profile_guide_retry_label": "KV 分配失败或启动显存不足时自动调整？",
        "profile_guide_retry_yes": "自动再分配",
        "profile_guide_retry_yes_desc": "根据可用 KV token 保守重算，显存不足时降低 GPU_UTIL 后重试",
        "profile_guide_retry_no": "不自动重试",
        "profile_guide_retry_no_desc": "直接展示启动失败信息，不修改配置",
        "profile_guide_retry_mode_title": "再分配优先模式",
        "profile_guide_retry_concurrency": "并发优先",
        "profile_guide_retry_concurrency_desc": "保住并发数，调小单会话上下文",
        "profile_guide_retry_context": "上下文优先",
        "profile_guide_retry_context_desc": "保住单会话上下文，调小并发数",
        "profile_guide_retry_gpu_util_toast": "启动时显存不足，降低 GPU_UTIL 至 {gpu_util} 后重试。",
        "profile_guide_retry_toast": "实际 KV 容量 {total} tokens 低于目标，改用 {concurrency} × {context} 重试。",
        "profile_guide_retry_exhausted": "KV 分配或显存不足，无法继续推导更保守的配置。",
        "profile_guide_success_title": "服务通过",
        "profile_guide_success_body": "服务已使用 {summary} 启动成功，是否保存该配置？",
        "profile_guide_save_profile": "保存配置",
        "profile_guide_not_now": "暂不保存",
        "profile_guide_save_title": "保存配置",
        "profile_guide_save_label": "配置名称（可修改默认名：{name}）",
        "profile_guide_summary": "{spec} · {kv} · {concurrency}×{context} · {message}",
        "file_browser_title": "选择文件 — {label}",
        "file_browser_subtitle": "文件浏览器 · Enter 进入/选择 · U 选择文件 · M 手动输入",
        "file_use": "选择文件",
        "file_choose": "选择文件",
        "file_chosen": "文件已设置：{path}",
        "file_not_found": "找不到文件：{path}",
        "file_path_required": "请输入文件路径",
        "file_details": "文件",
        "file_selected": "高亮文件",
        "file_empty": "此处没有可选文件，可进入文件夹或按 M 手动输入路径。",
        "file_size": "大小",
        "footer_file_browser": "Enter 进入/选择 · U 选择文件 · ↑↓ 选择 · B 上级 · H 主目录 · G 根目录 · R 最近 · M 手动输入 · / 筛选 · Esc 取消",
        "picker_items_count": "{count} 项",
        "arch_force_confirm_title": "使用 SM75 特性设置？",
        "arch_force_confirm_body": "强行开启 SM75 特性可能导致兼容性与质量问题，请自行承担风险。此开关仅解除控制台门控并透传已保存值，Launcher 底层硬校验仍生效，且当前仍使用仓库镜像。",
        "arch_force_confirm_ok": "我已知晓并启用",
        "arch_force_on": "已强行开启 SM75 特性设置（风险自担）",
        "arch_force_off": "已关闭 SM75 特性设置，恢复主线兼容模式",
        "arch_force_auto_reset": "已切回纯 SM75 显卡，SM75 特性设置自动恢复为原生模式",
        "arch_force_not_applicable": "当前显卡选择无需 SM75 特性覆盖开关",
        "arch_field_disabled_toast": "当前为非 SM75 兼容模式，SM75 专用设置已禁用；如需编辑请打开【使用 SM75 特性设置】",
        "arch_option_disabled_toast": "该选项在当前主线兼容模式下不受支持",
        "arch_custom_override_blocked": "兼容模式下已阻止 SM75 专用覆写项：{keys}",
        "arch_force_key_reserved": "FORCE_SM75_FEATURES 只能通过设置页的【使用 SM75 特性设置】开关修改（需确认风险）。",
        "settings_arch_disabled_empty": "SM75 专用（已禁用）",
        "arch_value_inactive": "{value}（未生效）",
        "arch_value_inactive_fallback": "{value}（未生效 → {fallback}）",
        "profile_compat_warning": "当前为主线兼容模式，Profile 中以下 SM75 专用或专属选项已保留但不生效：{keys}",
        "profile_saved_compat": "已按主线兼容模式保存配置 {name}（已省略 SM75 专用字段）",
        "profile_guide_arch_compat_note": "当前为主线兼容模式：仅提供主线安全的投机/KV 选项，SM75 专用路线已隐藏。",
        "arch_mode_native": "SM75 原生模式",
        "arch_mode_compat": "主线兼容模式（当前仍使用仓库镜像）",
        "arch_mode_forced": "强制 SM75 特性（风险自担）",
        "arch_banner_native": "所选显卡均为 SM75，SM75 特性设置已生效。",
        "arch_banner_compat": "检测到非 SM75 显卡：已回退 vLLM 主线兼容设置。SM75 专用字段保留原位置并深灰禁用、不会生效；当前仍使用仓库镜像。",
        "arch_banner_forced": "已在非 SM75 显卡上强行开启 SM75 特性设置，可能出现兼容性与质量问题，风险自担；Launcher 底层硬校验仍生效。",
        "arch_banner_mixed": "所选显卡混用 SM75 与非 SM75：整机按主线兼容模式处理并给出警示。",
        "arch_banner_legacy": "所选显卡低于 SM75，不支持 SM75 内核；请使用主线兼容模式并预期可能启动失败。",
        "arch_banner_unknown": "无法确定显卡算力：为安全起见按主线兼容模式处理。",
        "arch_switch_label": "使用 SM75 特性设置",
        "arch_switch_hint": "仅解除控制台门控，Launcher 硬校验仍生效",
        "arch_compat_short": "兼容",
        "arch_forced_short": "强制 SM75",
        "profile_guide_force_notice": "已开启 SM75 特性覆盖；Profile 向导仍会参考所选显卡架构。",
        "arch_summary_sm75": "SM75 原生",
        "arch_summary_compat": "主线兼容",
        "arch_summary_forced": "强制 SM75",
        "arch_summary_mixed": "混选→主线兼容",
        "arch_summary_legacy": "<SM75 警告",
        "arch_summary_unknown": "算力未知→兼容",
    },
}
for _lang in ("en", "zh"):
    STRINGS[_lang].update(EXTRA_I18N[_lang])

SYSTEM_INFO_I18N: dict[str, dict[str, str]] = {
    "en": {
        "settings_cat_help": "Help",
        "settings_cat_about": "About",
        "system_help_hint": "Launcher operations guide · ↑↓/PgUp/PgDn scroll",
        "system_about_hint": "Project, author and runtime information",
        "footer_system_help": "↑↓/PgUp/PgDn scroll · ←/Esc panel · ? quick help",
        "footer_system_about": "↑↓/PgUp/PgDn scroll · ←/Esc panel · ? quick help",
        "about_version": "Version",
        "about_author": "Author",
        "about_repository": "Repository",
        "about_license": "License",
        "about_upstream": "Upstream",
        "about_runtime": "Runtime image",
        "about_hardware": "Hardware target",
        "about_hardware_value": "NVIDIA Turing / SM75 · RTX 2080 Ti 22 GB (NVLink) and T10 profiles",
        "about_console": "Console components",
        "about_docs": "Documentation",
        "about_paths": "State & paths",
        "about_identity_note": "Based on upstream vLLM and distributed under Apache-2.0. When publishing or redistributing derivatives, keep the project identity, author credit (github.com/weicj), license notices and benchmark provenance.",
    },
    "zh": {
        "settings_cat_help": "帮助",
        "settings_cat_about": "关于",
        "system_help_hint": "Launcher 操作指南 · ↑↓/PgUp/PgDn 滚动",
        "system_about_hint": "项目、作者与运行时信息",
        "footer_system_help": "↑↓/PgUp/PgDn 滚动 · ←/Esc 分类 · ? 快速帮助",
        "footer_system_about": "↑↓/PgUp/PgDn 滚动 · ←/Esc 分类 · ? 快速帮助",
        "about_version": "版本",
        "about_author": "作者",
        "about_repository": "代码仓库",
        "about_license": "许可证",
        "about_upstream": "上游",
        "about_runtime": "运行时镜像",
        "about_hardware": "硬件目标",
        "about_hardware_value": "NVIDIA Turing / SM75 · RTX 2080 Ti 22 GB（NVLink）与 T10 配置",
        "about_console": "控制台组件",
        "about_docs": "文档",
        "about_paths": "状态与路径",
        "about_identity_note": "基于上游 vLLM，遵循 Apache-2.0 许可。发布或再分发衍生版本时，请保留项目名称、作者署名（github.com/weicj）、许可证声明与基准数据出处。",
    },
}
for _lang in ("en", "zh"):
    STRINGS[_lang].update(SYSTEM_INFO_I18N[_lang])

BENCHMARK_I18N: dict[str, dict[str, str]] = {
    "en": {
        "nav_benchmark": "Benchmark",
        "footer_benchmark": "R start · S/C/W/G toggle sets · +/- concurrency · [/] thinking · ,/. temp · X cancel · V chart",
        "footer_nav_menu": "↑↓ page · → enter · 1-9 jump · 0 update · ? help",
        "help_key_nav": "Every mouse action has a keyboard route: pages and tabs use 1-9/Tab, lists use arrows/Enter, buttons use their letter shortcuts or focus + Enter, dialogs use arrows/Enter/Esc, and mouse clicks/wheel remain available. Esc always goes up one menu level (input → content → category → sidebar), so ←/→ stay available for text editing inside inputs. Monitor and Chat have a top-right fullscreen toggle (also Ctrl+F; Esc exits fullscreen). Double-click a model to use it, a folder to open it, or a profile to apply it.",
        "help_key_tabs": "1-9 or click sidebar: switch page · 8: Benchmark · 9: System · 0: System → Update · Tab / Shift-Tab: next / previous page · F2 cycles color themes",
        "benchmark_title": "Throughput benchmark",
        "benchmark_subtitle": "Standard single-session, concurrent decode, real tasks and long-context stability · thinking and temperature configurable",
        "benchmark_service_ready": "{status} · {model} · {endpoint}",
        "benchmark_service_stopped": "No active service",
        "benchmark_service_label": "Service",
        "benchmark_thinking_off": "thinking off",
        "benchmark_thinking_on": "thinking on",
        "benchmark_thinking_low": "thinking low (minimum)",
        "benchmark_thinking_medium": "thinking medium",
        "benchmark_thinking_high": "thinking high",
        "benchmark_thinking_xhigh": "thinking xhigh",
        "benchmark_thinking_control_off": "off",
        "benchmark_thinking_control_on": "on",
        "benchmark_thinking_control_low": "low (minimum)",
        "benchmark_thinking_control_medium": "medium",
        "benchmark_thinking_control_high": "high",
        "benchmark_thinking_control_xhigh": "xhigh",
        "benchmark_thinking_label": "Thinking",
        "benchmark_temperature_label": "Temp",
        "benchmark_thinking_toast": "Thinking: {label}",
        "benchmark_temperature_toast": "Temperature: {value}",
        "benchmark_profile_line": "Profile {profile}",
        "benchmark_group_standard": "1 · Standard single-session repeat (repo profile protocol)",
        "benchmark_setup_title": "Test setup",
        "benchmark_test_sets_label": "Test sets",
        "benchmark_group_standard_desc": "Completions · repeated 1 2 3 4 · 4K/128 warm-up + 3-run median · 32K/512 one run",
        "benchmark_group_concurrent": "2 · Concurrent common-repeat decode",
        "benchmark_group_concurrent_desc": "Completions · 4Kpp/4Ktg per stream · prefill total, decode average per stream",
        "benchmark_group_concurrent_desc_disabled": "Completions · skipped: MAX_NUM_SEQS={max_seqs} allows only 1 concurrent stream",
        "benchmark_group_real": "3 · Real tasks (≤2K input / 16K output, may end early)",
        "benchmark_group_real_desc": "Chat · code, scientific computing, English Sci-Fi, Chinese Novel",
        "benchmark_group_long": "4 · Long-context stability (256-token continuation)",
        "benchmark_group_long_desc": "Completions · repeated 1 2 3 4 · 16K/256, 32K/256, … up to context ({context}) · prefill & decode bars (left to right)",
        "benchmark_context_limit_unknown": "context limit",
        "benchmark_start": "Start test",
        "benchmark_no_selection": "Select at least one test set",
        "benchmark_long_warning_title": "Long-context test warning",
        "benchmark_long_warning_body": "This test sends 256-token continuations at increasing input lengths up to the full context limit. It may take a long time and put heavy load on the service. Enable it?",
        "benchmark_long_enable": "Enable test",
        "benchmark_long_enabled": "Long-context stability test enabled",
        "benchmark_run_all": "Run all",
        "benchmark_run_standard": "Standard",
        "benchmark_run_concurrent": "Concurrent",
        "benchmark_run_real": "Real tasks",
        "benchmark_cancel": "Cancel",
        "benchmark_results": "Chart",
        "benchmark_concurrency_label": "Concurrency",
        "benchmark_concurrent_unavailable": "This service allows only 1 concurrent sequence; the concurrent test is skipped",
        "benchmark_progress_title": "Progress & results",
        "benchmark_progress_idle": "No benchmark results yet. Select test sets and press Start test.",
        "benchmark_progress_no_service": "Start a service first; benchmarks call the active OpenAI-compatible endpoint.",
        "benchmark_progress_running": "{spinner} {step}/{total} · {current} · {elapsed:.0f}s",
        "benchmark_progress_preparing": "Collecting hardware/environment information and preparing prompts…",
        "benchmark_progress_cancelling": "Cancelling benchmark…",
        "benchmark_progress_done": "Completed {ok}/{total} results in {duration} · V or Chart opens the chart",
        "benchmark_progress_cancelled": "Benchmark cancelled · partial results remain available with V",
        "benchmark_progress_failed": "Benchmark failed: {error}",
        "benchmark_progress_waiting": "Waiting for the benchmark worker…",
        "benchmark_warmup": "Warm-up 4K/128",
        "benchmark_step_4k": "4K/128 sample {run}/{total}",
        "benchmark_step_32k": "32K/512 long-context sample",
        "benchmark_step_concurrent": "4Kpp/4Ktg × {count} concurrent",
        "benchmark_step_real": "Real task: {task}",
        "benchmark_step_long": "Long context: {label}",
        "benchmark_std_4k": "4K/128 repeat",
        "benchmark_std_32k": "32K/512 repeat",
        "benchmark_concurrent_row": "4Kpp/4Ktg × {count} concurrent (avg/stream)",
        "benchmark_real_code": "Code",
        "benchmark_real_sci": "Scientific computing",
        "benchmark_real_scifi": "English Sci-Fi",
        "benchmark_real_wuxia": "Chinese Novel",
        "benchmark_row_pending": "pending",
        "benchmark_row_ok": "ok",
        "benchmark_row_failed": "failed",
        "benchmark_row_not_run": "not run",
        "benchmark_row_cancelled": "cancelled",
        "benchmark_note_tokenizer_fallback": "tokenizer endpoint unavailable; using approximate prompt lengths",
        "benchmark_note_median": "3-run median; warm-up excluded",
        "benchmark_note_warmup_failed": "4K/128 warm-up failed; measured samples still ran",
        "benchmark_note_partial": "{failed}/{total} 4K/128 samples failed",
        "benchmark_note_long": "1 run after warm-up",
        "benchmark_note_long_full_context": "full context input {input} tokens",
        "benchmark_note_long_unavailable": "context length unavailable for long-context test",
        "benchmark_note_concurrent": "shared decode window; prefill total; decode average per stream",
        "benchmark_note_concurrent_disabled": "skipped: service allows only {max_seqs} concurrent sequence",
        "benchmark_note_reasoning_split": "thinking {reasoning} tokens · body {body} tokens",
        "benchmark_note_no_body": "no body tokens before the output cap",
        "benchmark_note_early_tokens": "ended early at {tokens}/{limit} tokens",
        "benchmark_note_real_early": "ended early at {tokens}/{limit} tokens",
        "benchmark_note_real_cap": "reached the {limit}-token output cap",
        "benchmark_note_prefill_engine": "prefill from engine TTFT",
        "benchmark_note_prefill_replay": "prefill from uncached one-token replay",
        "benchmark_note_engine_step": "engine {value} ms/step",
        "benchmark_note_acceptance": "spec accept {rate}% · mean len {length}",
        "benchmark_note_acceptance_rate": "spec accept {rate}%",
        "benchmark_note_verified": "continuation verified",
        "benchmark_note_unverified": "continuation differs from the repeated pattern",
        "benchmark_note_fallback_tokens": "token_ids unavailable; chunk-count fallback",
        "benchmark_done_toast": "Benchmark completed in {duration}",
        "benchmark_cancelled_toast": "Benchmark cancelled",
        "benchmark_error_toast": "Benchmark failed: {error}",
        "benchmark_busy": "A benchmark is already running",
        "benchmark_results_title": "Throughput benchmark results",
        "benchmark_results_subtitle": "Body decode bars top to bottom · prefill, engine step, acceptance and thinking annotated · temp {temperature} · {thinking}",
        "benchmark_results_summary": "{ok}/{total} rows completed · max decode {max_decode} tok/s",
        "benchmark_chart_prefill": "prefill {value} tok/s",
        "benchmark_chart_prefill_missing": "prefill —",
        "benchmark_chart_engine": "engine {value} ms",
        "benchmark_chart_acceptance": "accept {value}%",
        "benchmark_chart_aggregate": "aggregate {value} tok/s",
        "benchmark_chart_thinking": "thinking {value} tok/s",
        "benchmark_chart_thinking_missing": "thinking —",
        "benchmark_chart_thinking_short": "th {value}",
        "benchmark_chart_thinking_short_missing": "th —",
        "benchmark_chart_failed": "FAILED",
        "benchmark_chart_not_run": "not run",
        "benchmark_chart_pending": "pending",
        "benchmark_chart_long_title": "Long-context stability (256-token continuation)",
        "benchmark_chart_long_prefill": "prefill max {value} tok/s",
        "benchmark_chart_long_decode": "decode max {value} tok/s",
        "benchmark_chart_long_no_data": "No successful long-context point to plot",
        "benchmark_report_prompt": "Save an overall text report with hardware, runtime, model parameters, time and results?",
        "benchmark_report_save": "Save text report",
        "benchmark_report_close": "Close",
        "benchmark_report_saved_title": "Text report saved",
        "benchmark_report_saved_path": "Path: {path}",
        "benchmark_report_saved_lines": "{count} lines written. Open the file with your editor or pager.",
        "benchmark_report_failed_title": "Could not save text report",
        "benchmark_report_heading": "Overall benchmark report",
        "benchmark_report_generated": "Generated",
        "benchmark_report_time": "Test time",
        "benchmark_report_start": "Start",
        "benchmark_report_end": "Finish",
        "benchmark_report_duration": "Duration",
        "benchmark_report_hardware": "System hardware environment",
        "benchmark_report_host": "Host / OS",
        "benchmark_report_cpu": "CPU",
        "benchmark_report_memory": "Memory",
        "benchmark_report_gpu": "GPU devices",
        "benchmark_report_pcie": "PCIe link",
        "benchmark_report_pcie_line": "{name} · {gen} · width x{width} · theoretical one-way {bandwidth}",
        "benchmark_report_pcie_unknown": "PCIe link information unavailable",
        "benchmark_report_topology": "GPU interconnect topology (nvidia-smi topo -m)",
        "benchmark_report_nvlink": "NVLink status",
        "benchmark_report_runtime": "Runtime and model parameters",
        "benchmark_report_project": "Project",
        "benchmark_report_version": "Version",
        "benchmark_report_fork": "Fork release",
        "benchmark_report_docker_vllm": "Runtime vLLM version",
        "benchmark_report_upstream_commit": "Upstream commit",
        "benchmark_report_runtime_identity": "Runtime identity",
        "benchmark_report_model": "Model directory",
        "benchmark_report_served_name": "Served name",
        "benchmark_report_model_family": "Model family",
        "benchmark_report_quantization": "Quantization",
        "benchmark_report_profile": "Profile",
        "benchmark_report_mode": "Mode",
        "benchmark_report_context": "Max model length",
        "benchmark_report_max_seqs": "Max concurrent sequences",
        "benchmark_report_kv_dtype": "KV cache dtype",
        "benchmark_report_speculative": "Speculative decoding",
        "benchmark_report_temperature": "Temperature",
        "benchmark_report_thinking": "Thinking mode",
        "benchmark_report_config_values": "Additional non-empty Launcher state values",
        "benchmark_report_results": "Benchmark results",
        "benchmark_report_col_metric": "Metric",
        "benchmark_report_col_tokens": "Input / output",
        "benchmark_report_col_concurrency": "Streams",
        "benchmark_report_col_prefill": "Prefill tok/s",
        "benchmark_report_col_decode": "Decode tok/s",
        "benchmark_report_col_thinking": "Thinking tok/s",
        "benchmark_report_col_status": "Status",
        "benchmark_report_col_notes": "Notes",
        "benchmark_report_overall": "Overall assessment",
        "benchmark_report_method": "Protocol notes",
        "benchmark_report_note_standard": "4K/128 reports the median of three measured runs after a 4K/128 warm-up; 32K/512 reports one run after warm-up. Raw completions use temperature {temperature}, ignore EOS, unique prefixes, and the repeated 1 2 3 4 sequence; the chat thinking selector does not change these raw completion requests. Prefill is timed from response headers to the first token so request upload/setup is excluded; engine per-request TTFT is used when the service exposes it.",
        "benchmark_report_note_concurrent": "Concurrent 4Kpp/4Ktg uses the same raw completion repeat sequence at temperature {temperature}. Prefill is total input throughput from response headers until the last stream receives its first token; decode reports the average per stream and the aggregate over the shared decode window. This group runs only when the service allows at least 2 concurrent sequences (MAX_NUM_SEQS ≥ 2).",
        "benchmark_report_note_real": "Real tasks use chat completions at temperature {temperature} with a 2K input / 16K output cap and may finish early on EOS. Thinking mode: {thinking}. Requests explicitly ask for reasoning output; when thinking is enabled, body decode speed and thinking-chain speed are measured separately. Prefill is measured on the exact rendered chat prompt tokens with a one-token uncached /v1/completions replay (unique cache_salt), excluding chat-template, tokenization and parser setup; engine per-request TTFT is used when the service exposes it, with response-header-to-first-token timing as fallback.",
        "benchmark_report_note_engine": "Engine step time is the mean interval between consecutive streamed decode events, i.e. one engine iteration per step including speculative-decoding steps, measured from the same stream timestamps.",
        "benchmark_report_note_acceptance": "Real-task speculative acceptance is the engine draft-token acceptance rate and mean acceptance length reported in the final stream metrics; it is shown only when the service returns speculative-decoding metrics.",
        "benchmark_report_note_long": "Long-context stability uses raw completions with repeated 1 2 3 4 prompts and 256-token continuations at 16K, 32K, 64K, 128K, 256K, 512K, 1M tokens and the full context limit (MAX_MODEL_LEN minus output tokens), at temperature {temperature}; every level uses a unique prefix. The chart shows paired prefill and decode bars ordered left to right by input length below the body-decode bars, each series scaled to its own peak.",
        "benchmark_report_summary_completed": "Completed {ok}/{total} benchmark rows in {duration} ({failed} failed/not run).",
        "benchmark_report_summary_standard": "Standard single-session decode: 4K/128 = {decode4} tok/s (prefill {prefill4} tok/s, engine {engine4} ms/step), 32K/512 = {decode32} tok/s (prefill {prefill32} tok/s, engine {engine32} ms/step).",
        "benchmark_report_summary_concurrent": "Concurrent {count}-stream 4Kpp/4Ktg: {aggregate} tok/s aggregate decode and {per_stream} tok/s average per stream (prefill {prefill} tok/s total, engine {engine} ms/step).",
        "benchmark_report_summary_concurrent_ratio": "Relative to single-stream 4K/128: {agg_ratio}× aggregate decode and {stream_ratio}× average per-stream decode.",
        "benchmark_report_summary_real": "Real-task body decode ({thinking}): code {code}, scientific computing {sci}, English Sci-Fi {scifi}, Chinese Novel {wuxia} tok/s. Fastest: {fastest}; slowest: {slowest}.",
        "benchmark_report_summary_real_thinking": "Real-task thinking-chain decode ({thinking}): code {code}, scientific computing {sci}, English Sci-Fi {scifi}, Chinese Novel {wuxia} tok/s.",
        "benchmark_report_summary_acceptance": "Real-task speculative draft acceptance: code {code}, scientific computing {sci}, English Sci-Fi {scifi}, Chinese Novel {wuxia}.",
        "benchmark_report_summary_long": "Long-context stability (256-token continuation): {items}.",
        "benchmark_report_summary_failures": "Rows needing attention: {items}.",
        "benchmark_report_summary_unavailable": "Unavailable or failed measurements are listed in the results table and are not included in the highlights above.",
        "benchmark_report_summary_environment": "All numbers depend on the recorded GPU, runtime, model, profile and caching settings; do not compare runs with different environment metadata.",
        "benchmark_max_tokens_limit": "16K output cap",
    },
    "zh": {
        "nav_benchmark": "性能测试",
        "footer_benchmark": "R 开始测试 · S/C/W/G 勾选测试集 · +/- 并发数 · [/] 思考 · ,/. 温度 · X 取消 · V 图表",
        "footer_nav_menu": "↑↓ 页面 · → 进入 · 1-9 跳转 · 0 更新 · ? 帮助",
        "help_key_nav": "鼠标上的每个操作都有纯键盘路径：页面/标签用 1-9/Tab，列表用方向键/Enter，按钮用字母快捷键或焦点+Enter，弹窗用方向键/Enter/Esc；鼠标点击与滚轮仍然可用。Esc 始终返回上一级菜单（输入 → 内容 → 分类 → 侧栏），输入框内的 ←/→ 始终留给文本编辑。监控页与对话页右上角都有全屏切换（也可按 Ctrl+F，Esc 退出全屏）。双击模型直接使用、双击目录进入、双击配置应用。",
        "help_key_tabs": "1-9 或点击侧边栏：切换页面 · 8：性能测试 · 9：系统 · 0：系统 → 更新 · Tab / Shift-Tab：下一页 / 上一页 · F2 切换配色主题",
        "benchmark_title": "吞吐性能测试",
        "benchmark_subtitle": "标准单会话、并发解码、真实任务与长文稳定性测试 · 思考模式与温度可调",
        "benchmark_service_ready": "{status} · {model} · {endpoint}",
        "benchmark_service_stopped": "当前没有可用服务",
        "benchmark_service_label": "服务",
        "benchmark_thinking_off": "关闭思考",
        "benchmark_thinking_on": "开启思考",
        "benchmark_thinking_low": "最低思考（low）",
        "benchmark_thinking_medium": "中等思考（medium）",
        "benchmark_thinking_high": "高思考（high）",
        "benchmark_thinking_xhigh": "最高思考（xhigh）",
        "benchmark_thinking_control_off": "关闭",
        "benchmark_thinking_control_on": "开启",
        "benchmark_thinking_control_low": "最低（low）",
        "benchmark_thinking_control_medium": "中等（medium）",
        "benchmark_thinking_control_high": "高（high）",
        "benchmark_thinking_control_xhigh": "最高（xhigh）",
        "benchmark_thinking_label": "思考",
        "benchmark_temperature_label": "温度",
        "benchmark_thinking_toast": "思考：{label}",
        "benchmark_temperature_toast": "温度：{value}",
        "benchmark_profile_line": "配置 {profile}",
        "benchmark_group_standard": "1 · 标准单会话连续复读（仓库 Profile 口径）",
        "benchmark_setup_title": "测试设置",
        "benchmark_test_sets_label": "测试集",
        "benchmark_group_standard_desc": "Completions · 复读 1 2 3 4 · 4K/128 预热+三轮中位数 · 32K/512 测一轮",
        "benchmark_group_concurrent": "2 · 并发共同复读解码",
        "benchmark_group_concurrent_desc": "Completions · 每路 4Kpp/4Ktg · prefill 合计，decode 取每路平均",
        "benchmark_group_concurrent_desc_disabled": "Completions · 已跳过：MAX_NUM_SEQS={max_seqs} 仅允许 1 路并发",
        "benchmark_group_real": "3 · 真实任务（≤2K 输入 / 16K 输出，可提前结束）",
        "benchmark_group_real_desc": "Chat · 代码、科学计算、英文科幻小说、中文武侠小说",
        "benchmark_group_long": "4 · 长文稳定性测试（256 token 连续续写）",
        "benchmark_group_long_desc": "Completions · 复读 1 2 3 4 · 16K/256、32K/256……直到上下文上限（{context}）· prefill 与 decode 柱状图（从左到右）",
        "benchmark_context_limit_unknown": "上下文上限",
        "benchmark_start": "开始测试",
        "benchmark_no_selection": "请至少勾选一个测试集",
        "benchmark_long_warning_title": "长文稳定性测试提示",
        "benchmark_long_warning_body": "该项测试会从 16K 起逐档发送 256 token 连续续写，直到 512K、1M 及当前上下文上限，可能需要消耗大量时间并给服务带来较大压力。是否确认勾选？",
        "benchmark_long_enable": "确认勾选",
        "benchmark_long_enabled": "已勾选长文稳定性测试",
        "benchmark_run_all": "全部测试",
        "benchmark_run_standard": "标准",
        "benchmark_run_concurrent": "并发",
        "benchmark_run_real": "真实任务",
        "benchmark_cancel": "取消",
        "benchmark_results": "图表",
        "benchmark_concurrency_label": "并发数",
        "benchmark_concurrent_unavailable": "当前服务仅允许 1 路并发，已跳过并发测试",
        "benchmark_progress_title": "进度与结果",
        "benchmark_progress_idle": "尚无测试结果。勾选测试集后按“开始测试”。",
        "benchmark_progress_no_service": "请先启动服务；性能测试会调用当前 OpenAI 兼容端点。",
        "benchmark_progress_running": "{spinner} {step}/{total} · {current} · {elapsed:.0f}s",
        "benchmark_progress_preparing": "正在采集硬件/环境信息并准备提示词…",
        "benchmark_progress_cancelling": "正在取消性能测试…",
        "benchmark_progress_done": "已完成 {ok}/{total} 项，用时 {duration} · 按 V 或“图表”查看图表",
        "benchmark_progress_cancelled": "性能测试已取消 · 部分结果仍可按 V 查看",
        "benchmark_progress_failed": "性能测试失败：{error}",
        "benchmark_progress_waiting": "等待性能测试后台任务…",
        "benchmark_warmup": "4K/128 预热",
        "benchmark_step_4k": "4K/128 第 {run}/{total} 轮",
        "benchmark_step_32k": "32K/512 长上下文样本",
        "benchmark_step_concurrent": "4Kpp/4Ktg × {count} 并发",
        "benchmark_step_real": "真实任务：{task}",
        "benchmark_step_long": "长文测试：{label}",
        "benchmark_std_4k": "4K/128 连续复读",
        "benchmark_std_32k": "32K/512 连续复读",
        "benchmark_concurrent_row": "4Kpp/4Ktg × {count} 并发（每路平均）",
        "benchmark_real_code": "代码",
        "benchmark_real_sci": "科学计算",
        "benchmark_real_scifi": "英文科幻小说",
        "benchmark_real_wuxia": "中文武侠小说",
        "benchmark_row_pending": "等待中",
        "benchmark_row_ok": "完成",
        "benchmark_row_failed": "失败",
        "benchmark_row_not_run": "未运行",
        "benchmark_row_cancelled": "已取消",
        "benchmark_note_tokenizer_fallback": "Tokenizer 端点不可用，改用近似 prompt 长度",
        "benchmark_note_median": "三轮中位数，不含预热",
        "benchmark_note_warmup_failed": "4K/128 预热失败，正式样本仍继续执行",
        "benchmark_note_partial": "{failed}/{total} 个 4K/128 样本失败",
        "benchmark_note_long": "预热后测一轮",
        "benchmark_note_long_full_context": "满上下文输入 {input} tokens",
        "benchmark_note_long_unavailable": "无法获取上下文长度，长文测试已跳过",
        "benchmark_note_concurrent": "共同解码窗口；prefill 合计；decode 为每路平均",
        "benchmark_note_concurrent_disabled": "已跳过：服务仅允许 {max_seqs} 路并发",
        "benchmark_note_reasoning_split": "思考 {reasoning} tokens · 正文 {body} tokens",
        "benchmark_note_no_body": "输出上限前未产生正文 token",
        "benchmark_note_real_early": "提前结束于 {tokens}/{limit} tokens",
        "benchmark_note_real_cap": "达到 {limit} tokens 输出上限",
        "benchmark_note_prefill_engine": "prefill 采用引擎 TTFT",
        "benchmark_note_prefill_replay": "prefill 采用无缓存单 token 复测",
        "benchmark_note_engine_step": "引擎 {value} ms/步",
        "benchmark_note_acceptance": "投机接受率 {rate}% · 平均接受长度 {length}",
        "benchmark_note_acceptance_rate": "投机接受率 {rate}%",
        "benchmark_note_verified": "续写序列校验通过",
        "benchmark_note_unverified": "续写序列与复读模式不一致",
        "benchmark_note_fallback_tokens": "未返回 token_ids，按 chunk 数估算",
        "benchmark_done_toast": "性能测试完成，用时 {duration}",
        "benchmark_cancelled_toast": "性能测试已取消",
        "benchmark_error_toast": "性能测试失败：{error}",
        "benchmark_busy": "已有性能测试正在运行",
        "benchmark_results_title": "吞吐性能测试结果",
        "benchmark_results_subtitle": "正文解码速度柱状图从上到下 · 小字标注 prefill、引擎单步、接受率与思考链 · 温度 {temperature} · {thinking}",
        "benchmark_results_summary": "已完成 {ok}/{total} 项 · 最高解码 {max_decode} tok/s",
        "benchmark_chart_prefill": "prefill {value} tok/s",
        "benchmark_chart_prefill_missing": "prefill —",
        "benchmark_chart_engine": "引擎 {value} ms",
        "benchmark_chart_acceptance": "接受 {value}%",
        "benchmark_chart_aggregate": "合计 {value} tok/s",
        "benchmark_chart_thinking": "思考 {value} tok/s",
        "benchmark_chart_thinking_missing": "思考 —",
        "benchmark_chart_thinking_short": "思 {value}",
        "benchmark_chart_thinking_short_missing": "思 —",
        "benchmark_chart_failed": "失败",
        "benchmark_chart_not_run": "未运行",
        "benchmark_chart_pending": "等待中",
        "benchmark_chart_long_title": "长文稳定性柱状图（256 token 连续续写）",
        "benchmark_chart_long_prefill": "prefill 峰值 {value} tok/s",
        "benchmark_chart_long_decode": "decode 峰值 {value} tok/s",
        "benchmark_chart_long_no_data": "没有可绘制的成功长文数据点",
        "benchmark_report_prompt": "是否生成总体文本报告？将包含硬件环境、运行时与模型参数、测试时间和整体结果。",
        "benchmark_report_save": "生成文本报告",
        "benchmark_report_close": "关闭",
        "benchmark_report_saved_title": "文本报告已生成",
        "benchmark_report_saved_path": "路径：{path}",
        "benchmark_report_saved_lines": "共写入 {count} 行，可用编辑器或分页器打开查看。",
        "benchmark_report_failed_title": "无法保存文本报告",
        "benchmark_report_heading": "总体性能测试报告",
        "benchmark_report_generated": "生成时间",
        "benchmark_report_time": "测试时间",
        "benchmark_report_start": "开始",
        "benchmark_report_end": "结束",
        "benchmark_report_duration": "耗时",
        "benchmark_report_hardware": "系统硬件环境",
        "benchmark_report_host": "主机 / 系统",
        "benchmark_report_cpu": "CPU",
        "benchmark_report_memory": "内存",
        "benchmark_report_gpu": "GPU 设备",
        "benchmark_report_pcie": "PCIe 链路",
        "benchmark_report_pcie_line": "{name} · {gen} · 宽度 x{width} · 理论单向带宽 {bandwidth}",
        "benchmark_report_pcie_unknown": "无法获取 PCIe 链路信息",
        "benchmark_report_topology": "GPU 卡间拓扑（nvidia-smi topo -m）",
        "benchmark_report_nvlink": "NVLink 状态",
        "benchmark_report_runtime": "运行时与模型参数",
        "benchmark_report_project": "项目",
        "benchmark_report_version": "版本",
        "benchmark_report_fork": "Fork 发布号",
        "benchmark_report_docker_vllm": "运行时 vLLM 版本",
        "benchmark_report_upstream_commit": "上游提交",
        "benchmark_report_runtime_identity": "运行身份",
        "benchmark_report_model": "模型目录",
        "benchmark_report_served_name": "服务模型名",
        "benchmark_report_model_family": "模型家族",
        "benchmark_report_quantization": "量化",
        "benchmark_report_profile": "配置",
        "benchmark_report_mode": "模式",
        "benchmark_report_context": "最大上下文",
        "benchmark_report_max_seqs": "最大并发序列数",
        "benchmark_report_kv_dtype": "KV 缓存类型",
        "benchmark_report_speculative": "投机解码",
        "benchmark_report_temperature": "温度",
        "benchmark_report_thinking": "思考模式",
        "benchmark_report_config_values": "Launcher 状态中的其余非空参数",
        "benchmark_report_results": "测试结果",
        "benchmark_report_col_metric": "测试项",
        "benchmark_report_col_tokens": "输入 / 输出",
        "benchmark_report_col_concurrency": "路数",
        "benchmark_report_col_prefill": "Prefill tok/s",
        "benchmark_report_col_decode": "Decode tok/s",
        "benchmark_report_col_thinking": "思考 tok/s",
        "benchmark_report_col_status": "状态",
        "benchmark_report_col_notes": "备注",
        "benchmark_report_overall": "整体结果",
        "benchmark_report_method": "测试口径",
        "benchmark_report_note_standard": "4K/128 在 4K/128 预热后测三轮取中位数；32K/512 预热后测一轮。原始 Completions 接口使用温度 {temperature}、忽略 EOS、使用唯一前缀并复读序列 1 2 3 4；对话思考设置不影响这些原始补全请求。Prefill 从收到响应头计时到首个 token，排除请求上传与建立开销；服务端返回逐请求计时指标时优先采用引擎 TTFT。",
        "benchmark_report_note_concurrent": "并发 4Kpp/4Ktg 使用相同的原始补全复读序列与温度 {temperature}。Prefill 统计从收到响应头到最后一个请求收到首 token 的输入合计吞吐；decode 同时给出每路平均与共同解码窗口内的合计吞吐。仅当服务允许至少 2 路并发（MAX_NUM_SEQS ≥ 2）时才运行该组测试。",
        "benchmark_report_note_real": "真实任务使用 Chat completions、温度 {temperature}、2K 输入 / 16K 输出上限，遇到 EOS 可提前结束。思考模式：{thinking}。请求显式打开思考输出；开启思考时，正文解码速度与思考链速度分开统计。Prefill 用 Chat 实际渲染后的 prompt token IDs 发起一次带唯一 cache_salt 的单 token 无缓存 /v1/completions 复测，排除 Chat 模板、分词与 parser 初始化开销；服务端返回逐请求计时指标时优先采用引擎 TTFT，否则回退到响应头到首个 token 的计时。",
        "benchmark_report_note_engine": "引擎单步时间取同一流式响应中相邻解码事件的平均间隔，即每次引擎迭代一步（含投机解码步），由同一组流时间戳计算。",
        "benchmark_report_note_acceptance": "真实任务的投机接受率取服务端最终流式指标中的草稿 token 接受率与平均接受长度；仅当服务返回投机解码指标时显示。",
        "benchmark_report_note_long": "长文稳定性测试使用原始 Completions 接口，在温度 {temperature} 下以复读序列 1 2 3 4 分别发送 16K、32K、64K、128K、256K、512K、1M 及完整上下文上限（MAX_MODEL_LEN 扣除输出 token）的输入，每档连续续写 256 token，并使用唯一前缀。图表在正文解码柱状图下方按输入长度从左到右成对展示 prefill 与 decode 柱状图，每个序列按各自峰值缩放。",
        "benchmark_report_summary_completed": "共完成 {ok}/{total} 项测试，用时 {duration}（{failed} 项失败或未运行）。",
        "benchmark_report_summary_standard": "标准单会话 decode：4K/128 = {decode4} tok/s（prefill {prefill4} tok/s，引擎 {engine4} ms/步），32K/512 = {decode32} tok/s（prefill {prefill32} tok/s，引擎 {engine32} ms/步）。",
        "benchmark_report_summary_concurrent": "并发 {count} 路 4Kpp/4Ktg：合计 decode {aggregate} tok/s，每路平均 {per_stream} tok/s（prefill 合计 {prefill} tok/s，引擎 {engine} ms/步）。",
        "benchmark_report_summary_concurrent_ratio": "相对单路 4K/128：合计 decode 为 {agg_ratio}×，每路平均 decode 为 {stream_ratio}×。",
        "benchmark_report_summary_real": "真实任务正文 decode（{thinking}）：代码 {code}、科学计算 {sci}、英文科幻小说 {scifi}、中文武侠小说 {wuxia} tok/s。最快：{fastest}；最慢：{slowest}。",
        "benchmark_report_summary_real_thinking": "真实任务思考链 decode（{thinking}）：代码 {code}、科学计算 {sci}、英文科幻小说 {scifi}、中文武侠小说 {wuxia} tok/s。",
        "benchmark_report_summary_acceptance": "真实任务投机草稿接受率：代码 {code}、科学计算 {sci}、英文科幻小说 {scifi}、中文武侠小说 {wuxia}。",
        "benchmark_report_summary_long": "长文稳定性（256 token 连续续写）：{items}。",
        "benchmark_report_summary_failures": "需要关注的测试项：{items}。",
        "benchmark_report_summary_unavailable": "不可用或失败的测量记录在结果表中，不计入以上摘要。",
        "benchmark_report_summary_environment": "所有数据均受上述 GPU、运行时、模型、配置与缓存设置影响；环境元数据不同的测试不可直接对比。",
        "benchmark_max_tokens_limit": "16K 输出上限",
    },
}
for _lang in ("en", "zh"):
    STRINGS[_lang].update(BENCHMARK_I18N[_lang])


def translate(lang: str, key: str, **kwargs: Any) -> str:
    table = STRINGS.get(lang) or STRINGS["en"]
    template = table.get(key)
    if template is None:
        template = STRINGS["en"].get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError):
            return template
    return template


SYSTEM_HELP_SECTIONS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "en": (
        (
            "1. Overview",
            (
                "Launcher is a runtime parameter orchestrator: it selects the runtime route, KV precision, speculative decoding, topology and compatibility parameters from the chosen model and route profile.",
                "The console edits the shared start-manager.state and profile files, launches and stops managed vLLM services through launcher.sh, and provides live metrics, concurrent chat windows and a throughput benchmark workspace.",
                "Startup still runs launcher.sh health and smoke checks, and stopping still goes through stop_pid_file. Use ./launcher.sh --classic for the numbered menu or --monitor for the standalone read-only dashboard.",
            ),
        ),
        (
            "2. Navigation & global keys",
            (
                "1-9 open Home, Models, GPU, Profiles, Settings, Monitor, Chat, Benchmark and System; 0 opens System → Update; Tab / Shift-Tab cycle pages.",
                "In lists and cards use arrows, PgUp/PgDn and Enter/Space; dialogs use arrows/Tab/Enter/Esc or number shortcuts; Esc always backs out one level.",
                "In Settings and System: ←/Esc moves content → category → sidebar, → drills back in. Click cards, chips, rows and buttons; the wheel scrolls; visible scrollbars can be dragged.",
                "L switches English / 中文; T or F2 cycles all 11 themes (dark is the default; tty uses only basic 16-color ANSI codes); F1 or ? opens quick help; Ctrl+C or Q quits after confirmation.",
            ),
        ),
        (
            "3. Home & service lifecycle",
            (
                "C opens Chat, M opens Monitor, V toggles live metrics, R refreshes GPUs and Q asks to quit. Start, stop and restart use the on-screen buttons (or Space/Enter), never a single-key service shortcut.",
                "Starting while a service is already running asks to replace it: the old service is stopped, then launcher.sh --non-interactive runs in the background and streams into the launch log dialog.",
                "While launching, Esc hides the dialog and startup continues in the background. Click Cancel launch or press X in the dialog to cancel startup: the console terminates the launch process group and cleans up PID/container files created by that launch.",
                "On success the new service is discovered through the monitor bridge; enable Open chat after launch in System → Appearance & UI to switch straight to Chat.",
                "Once the service is running, the Home Service card shows the allocated KV cache token total, maximum concurrency at the configured context, block geometry, KV dtype and prefix-cache state parsed from the log or live metrics.",
            ),
        ),
        (
            "4. Models, GPU & Profiles",
            (
                "Models: browse folders containing config.json or .gguf files. D switches target/draft, U or Enter uses a folder, B/← goes up, H home, G models root, R recent, M manual path, C clears draft, / filters and X clears the filter.",
                "Profiles: Enter applies the highlighted profile, A toggles folders/Show all, / filters, M shows matching profiles only, W opens the profile setup guide (wizard with automatic KV allocation retry), S saves the current configuration as a profile, C clears the profile and [ ] scroll the preview. Choosing a target model also updates family/quantization and auto-applies the best profile when Auto-apply matching profile is on.",
                "GPU: click GPUs or press G to toggle; the GPU workspace and Instances page refresh live nvidia-smi memory/utilisation in the background, and R forces an immediate refresh; select DP and a TP × PP layout satisfying DP × TP × PP = selected GPU count; O applies the recommended order and M edits GPU devices manually.",
            ),
        ),
        (
            "5. Settings",
            (
                "Categories: Runtime, Endpoint, Context & batching, Activation steering, KV, Speculative decoding, Parallel & layout, Chat & tools, Service, All keys (Advanced) and Model-specific.",
                "Toggles apply immediately; choices open a picker with a Custom… entry; Enter edits exact values; numeric fields also step with -/+ / [ ] / < > along proportional or power-of-two ladders.",
                "A (or the first row under Advanced) opens the custom KEY=VALUE override editor. Values are saved to the shared state and passed with --set; VLLM_* overrides are forwarded into the runtime container.",
                "Model-only fields are filtered by the selected model family; switching profile or model cleans stale keys from the previous family.",
            ),
        ),
        (
            "6. Monitor",
            (
                "The header shows route chips, decode/prefill filled multi-row waveforms with current tok/s and the whole-service peak (reset only when the service PID changes), latency/request telemetry and session totals.",
                "Slots & cache expands the active slots (S1, S2, …) with context tokens, progress bars, prefixed P/D speeds, each slot's share of the engine KV-cache pool and prefix reuse from chat usage (— when unavailable). A compact footer summarizes engine KV-cache usage, prefix-hit rate/counters, cached tokens and cache block geometry. Active chat windows feed per-slot context, cache and speed for the current route; otherwise active slots follow running requests.",
                "Recent requests are reconstructed from /metrics counter deltas; in-flight requests stay pinned at the top as Running/Prefill rows and update live (console chat streams use exact streamed tokens/timing; other active requests are inferred from the running gauge and accumulated throughput) until completion replaces them with Done/Stop/etc. rows. ←/→ switch routes, Space/F freeze/resume, R refreshes, ↑↓/PgUp/PgDn/wheel/drag scroll, C opens Chat and Ctrl+F or Fullscreen expands the page; Esc exits fullscreen.",
                "If /metrics is unavailable the page reports METRICS OFF/UNREACHABLE and falls back to vLLM log statistics when possible.",
            ),
        ),
        (
            "7. Chat",
            (
                "The number of independent windows follows MAX_NUM_SEQS (clamped to 1-32). Up to 8 windows are expanded per page, with page buttons for larger concurrency; each window keeps its own history, stream, folding state, scroll position and speed statistics.",
                "Enter sends, Ctrl+J inserts a newline, Tab/Shift-Tab or ←/→ switch windows while editing, X or Stop cancels the active stream, C or the pane Clear clears the active window, and the top-bar Clear all clears every window (stop active streams first).",
                "A expands and Z collapses foldable reasoning/code/HTML blocks; click a block header to toggle it. Decode speed counts actual token_ids when vLLM returns them so multi-token chunks are not under-counted.",
                "If live metrics are off for the service, Chat explains how to enable them in Settings → Service.",
            ),
        ),
        (
            "8. Benchmark workspace",
            (
                "Benchmark sits between Chat and System (key 8). Test sets are listed with a checkbox on the left; Standard, Concurrent and Real tasks are checked by default. R or Start test runs the checked sets (an empty selection shows a warning), S/C/W/G toggle Standard/Concurrent/Real/Long-context, +/- changes the concurrent stream count, [ / ] or the Thinking buttons cycle allowed thinking modes, ,/. or the Temp buttons set temperature (0-2, step 0.1), X cancels and V reopens the results chart. Enabling Long-context first opens a warning confirmation because it can take a long time. All tests call the active service's OpenAI-compatible endpoint.",
                "Standard: /v1/completions with the repeated 1 2 3 4 sequence and unique prefixes at the selected temperature, matching the repository profile protocol: 4K/128 does a warm-up plus three measured runs (median), and 32K/512 does one run after warm-up. Raw completions are not changed by the thinking selector.",
                "Concurrent: 4Kpp/4Ktg per stream with the same repeated sequence. This group is disabled and skipped when the service sets MAX_NUM_SEQS=1; otherwise the stream count is clamped to MAX_NUM_SEQS (2-16). Prefill is total input throughput until the last stream gets its first token; decode shows the average per stream in the chart and the aggregate in the small annotation.",
                "Real tasks: chat completions for code, scientific computing, English Sci-Fi and Chinese Novel, capped at 2K input / 16K output and allowed to finish early on EOS. Prompts enforce clean task-native bodies: raw Python source code only, LaTeX math only, English novel prose only, or Chinese prose only; a unique cache_salt isolates runs without injecting a visible tag into the prompt. The thinking selector follows model capabilities: models that can disable thinking offer off/on via chat_template_kwargs.enable_thinking; Muse models cannot disable thinking and expose reasoning_effort levels with low as the minimum. When thinking is enabled, the chart bar shows body decode speed and the small annotation shows the thinking-chain speed separately; speculative services also show draft-token acceptance rate in the chart and report.",
                "Long-context stability: raw completions with repeated 1 2 3 4 prompts and 256-token continuations at 16K/256, 32K/256, 64K/256, 128K/256, 256K/256, 512K/256 and 1M/256, stopping at the service context limit (MAX_MODEL_LEN or tokenizer max_model_len). When the limit falls between ladder steps (for example 370K context), the last level fills the remaining context as 370K/256 using context minus 256 input tokens; every level uses a unique prefix and records actual tokens and timing. An unavailable context limit skips the group with a note.",
                "Prefill in every group is timed from response headers to the first streamed token, so chat-template, tokenization and parser setup before the stream opens are not counted; when the service returns per-request timing metrics, engine TTFT is used instead. Real-task prefill replays the exact rendered chat prompt token IDs through a one-token uncached /v1/completions request (unique cache_salt), falling back to response-header timing if replay is unavailable.",
                "When the run finishes a top-to-bottom body-decode bar chart opens with prefill, engine-step and thinking annotations, plus a separate lower bar panel with paired prefill and decode bars ordered left to right by input length for the selected long-context levels; real-task rows also show speculative draft acceptance rate, and speculative services show the mean acceptance length in the report. Choose Save text report to write a Markdown report with CPU/memory/PCIe/topology, runtime and model parameters, temperature/thinking mode, test time, long-context rows/summary and overall results under the log directory.",
            ),
        ),
        (
            "9. System workspace",
            (
                "Runtime & paths: edit Profile, Template, Log and JIT cache directories through the directory browser; runtime root, tools, state file, JIT metadata, UI state file and instance registry are read-only because the runtime manages them.",
                "Startup & runtime: startup timeout, skip startup smoke test and CUDA device order are launcher/container environment options that do not change the model serving path.",
                "Settings → Service: Live metrics (LIVE_METRICS) is a runtime policy flag (on by default); enable it before restarting the service. Appearance & UI: language, theme, thought preview lines, auto-apply matching profile and open chat after launch live in the console UI state file.",
                "Update: C checks, U updates, B updates and rebuilds, R rebuilds, N reopens release notes, A toggles startup auto-check; release notes appear before confirming. JIT Cache: R rescans, B binds the current config, U/Enter reuses a bound config, D/X deletes one bundle and C clears all; successful launches automatically bind their configuration.",
                "Help (this page) is the full operations guide; About shows project, author, version, runtime, license and state paths.",
            ),
        ),
        (
            "10. Instances & command line",
            (
                "F3/F4 cycle instances from any page, or click a row in the sidebar instance list. Click the header instance chip or INSTANCES header for details (gateway URLs, health, PID, GPU, CPU/RSS and memory budget).",
                "Instance details keys: N new (clones current config and assigns a free port/GPU set), R rename, D delete (main cannot be deleted), T/P restart, F refresh, C Chat and M Monitor; start and stop use the on-screen buttons. Save preset / Load preset / Import preset manage user-owned full-configuration presets saved outside the repository (default ~/.config/vllm-2080ti/instance-presets) and apply them to the active instance. Each instance stores state/logs under <log-dir>/instances/<id>/; launcher-instances.json restores the active instance.",
                "CLI: ./launcher.sh --console (or --tui) opens this console; --classic opens the numbered menu; --monitor or --monitor-once opens the read-only dashboard; --print-config prints the effective configuration; --set KEY=VALUE overrides parameters.",
            ),
        ),
        (
            "11. Files, safety & troubleshooting",
            (
                "The shared Launcher state file (launcher_state_version=2) is the source of truth for service parameters; profiles only carry route parameters. Console UI preferences live in launcher-console.json (or under $XDG_CONFIG_HOME).",
                "If startup fails, read the launch log (↑↓/PgUp/PgDn/Home/End, wheel or scrollbar), check Monitor status/metrics hints, then adjust Settings, Topology, Model or the selected profile.",
                "More details: README.md, docs/launcher-console.md, docs/launcher-monitor.md, docs/interactive-launch.md and profiles/README.md. Press F1 or ? anywhere for the quick help overlay.",
            ),
        ),
    ),
    "zh": (
        (
            "1. 总览",
            (
                "Launcher 是运行时参数编排器：根据所选模型和路线 Profile 选择运行时路线、KV 精度、投机解码、拓扑与兼容参数。",
                "控制台直接编辑共享的 start-manager.state 和 Profile 文件，通过 launcher.sh 启停受管 vLLM 服务，并提供实时指标、并发对话窗口与吞吐性能测试工作区。",
                "启动仍会执行 launcher.sh 的健康检查与 smoke 测试，停止仍调用 stop_pid_file。经典数字菜单使用 ./launcher.sh --classic，只读独立监控台使用 --monitor。",
            ),
        ),
        (
            "2. 导航与全局按键",
            (
                "1-9 打开首页、模型、GPU、配置、设置、监控、对话、性能测试、系统；0 打开“系统 → 更新”；Tab / Shift-Tab 切换页面。",
                "列表和卡片使用方向键、PgUp/PgDn、Enter/Space；弹窗使用方向键/Tab/Enter/Esc 或数字快捷键；Esc 始终返回上一级。",
                "设置与系统页中：←/Esc 按 内容 → 分类 → 侧栏 返回，→ 逐级进入；可点击卡片、标签、行和按钮，滚轮滚动，可见滚动条可拖动。",
                "L 切换 English / 中文；T 或 F2 循环全部 11 套主题（默认 dark；tty 只使用基础 16 色 ANSI 码）；F1 或 ? 打开快速帮助；Ctrl+C 或 Q 会先确认再退出。",
            ),
        ),
        (
            "3. 首页与服务生命周期",
            (
                "C 打开对话，M 打开监控，V 切换实时指标，R 刷新 GPU，Q 弹出退出确认。启动、停止与重启用界面按钮（或 Space/Enter），不设单键服务快捷键。",
                "服务已运行时再次启动会先确认替换：停止旧服务后，在后台执行 launcher.sh --non-interactive，并把输出流到启动日志弹窗。",
                "启动过程中按 Esc 只收起弹窗、后台继续启动；点击弹窗里的“取消启动”或按 X 可中止启动：控制台会终止启动进程组，并清理本次启动新产生的 PID/容器文件。",
                "启动成功后通过监控桥发现新服务；在“系统 → 外观与界面”开启“启动后自动打开对话”后可自动切到对话页。",
                "服务启动后，首页的服务状态卡片会显示已分配的 KV cache token 总量、按配置上下文计算的最大并发、缓存块几何、KV 精度与前缀缓存状态（来自日志或实时指标）。",
            ),
        ),
        (
            "4. 模型、GPU 与配置",
            (
                "模型浏览器列出含 config.json 或 .gguf 的目录：D 切换目标/草稿，U 或 Enter 使用目录，B/← 上一级，H 主目录，G 模型根目录，R 最近目录，M 手动路径，C 清除草稿，/ 筛选，X 清空筛选。",
                "Profile 浏览器：Enter 应用高亮配置，A 切换目录/显示全部，/ 筛选，M 仅匹配当前模型，W 打开配置向导（含 KV 分配失败自动重试），S 把当前配置保存为 Profile，C 清除 Profile，[ ] 滚动预览。选中目标模型会同步家族/量化，并在开启自动匹配时应用最佳 Profile。",
                "GPU：点击显卡或按 G 勾选；GPU 页面与实例页会在后台自动刷新 nvidia-smi 显存/利用率，按 R 可立即刷新；选择 DP 与满足 DP × TP × PP = 所选 GPU 数的 TP × PP 布局；O 采用推荐顺序，M 手动输入设备编号。",
            ),
        ),
        (
            "5. 设置",
            (
                "分类包括：运行、服务端点、上下文与并发、激活引导、KV、投机解码、并行与布局、对话与工具、服务、全部参数（高级）、模型专属。",
                "开关立即生效；选项弹出选择器并提供“自定义…”；Enter 精确输入；数值项还可按 -/+、[ ]、< > 按比例或 2 的幂阶梯调整。",
                "按 A（或进入“全部参数”顶部）打开自定义 KEY=VALUE 覆写编辑器；参数保存到共享状态并通过 --set 传入，VLLM_* 覆写会转发进运行时容器。",
                "模型专属字段按所选模型家族过滤；切换 Profile/模型时会清理此前家族遗留的键。",
            ),
        ),
        (
            "6. 监控",
            (
                "顶部显示路线标签、填充式多行 decode/prefill 波形（含当前 tok/s 与本次服务整体峰值；仅服务 PID 变化时重置峰值）、延迟/请求指标与会话累计。",
                "“槽位与缓存”直接展开各活跃槽位（S1、S2…）：上下文 token 数与进度条、带前缀的 P/D 速度、该槽位占引擎 KV 缓存池的比例，以及对话 usage 上报的前缀复用比例（缺失时显示 —）。底部紧凑汇总引擎 KV 缓存占用、前缀命中率/计数、复用 token 与缓存块几何。当前路线正在对话时槽位来自活动对话窗口；否则活跃槽位跟随 running 请求数。",
                "最近请求由 /metrics 计数器差值重建；正在生成的请求固定显示在顶部并实时更新为“生成中/预填充”行（控制台对话流使用实际流式 token 与计时，其他活动请求根据 running 指标和累计吞吐推断），完成后替换为“完成/中止”等记录。←/→ 切换路线，Space/F 冻结/继续，R 刷新，↑↓/PgUp/PgDn/滚轮/拖动滚动请求，C 打开对话，Ctrl+F 或“全屏”展开页面，Esc 退出全屏。",
                "/metrics 不可用时显示 METRICS OFF/UNREACHABLE，并在可能时回退到 vLLM 日志统计。",
            ),
        ),
        (
            "7. 对话",
            (
                "独立窗口数跟随 MAX_NUM_SEQS（限制 1–32）；每页最多同时展开 8 个窗口，超过时提供页码切换；每个窗口保留独立历史、流式生成、折叠状态、滚动位置与速度统计。",
                "Enter 发送，Ctrl+J 换行，编辑时 Tab/Shift-Tab 或 ←/→ 切换窗口，X 或“停止”取消当前流，C 或窗口内“清空”清空当前窗口，顶部条“全部清空”清空所有窗口（需先停止生成中的窗口）。",
                "A 展开、Z 折叠思考链/代码/HTML 块，点击块标题可切换；vLLM 返回 token_ids 时按实际 token 数计算 decode 速度，避免多 token chunk 少算。",
                "服务未开启实时指标时，对话页会提示到“设置 → 服务”开启实时指标。",
            ),
        ),
        (
            "8. 性能测试工作区",
            (
                "性能测试位于对话与系统之间（数字键 8）。测试集左侧带勾选框，默认勾选标准、并发与真实任务；R 或“开始测试”运行当前勾选的测试集（未勾选会提示），S/C/W/G 分别勾选/取消标准、并发、真实任务与长文稳定性测试，+/- 调整并发路数，[ / ] 或“思考”按钮循环允许的思考模式，,/. 或“温度”按钮调整温度（0–2，步进 0.1），X 取消，V 重新打开结果图表。勾选长文稳定性测试前会弹出警告确认，因为该项可能耗时较长。所有测试都会调用当前服务的 OpenAI 兼容端点。",
                "标准单会话：使用 /v1/completions、复读序列 1 2 3 4 和唯一前缀，按所选温度执行，对齐仓库 Profile 口径；4K/128 预热后测三轮取中位数，32K/512 预热后测一轮。原始补全接口不受对话思考设置影响。",
                "并发共同复读：每路 4Kpp/4Ktg，采用相同复读序列；服务 MAX_NUM_SEQS=1 时该组禁用并跳过，否则并发路数限制在 MAX_NUM_SEQS 以内（2–16）。图表中的 prefill 为所有请求输入总量到最后一个请求收到首 token 的合计吞吐，decode 柱为每路平均，小字同时标注合计吞吐。",
                "真实任务：使用 Chat completions 测试代码、科学计算、英文科幻小说与中文武侠小说，2K 输入 / 16K 输出为上限，遇到 EOS 可提前结束。提示词要求干净的题型正文：只输出纯 Python 源码、纯 LaTeX 公式推导、纯英文小说正文或纯中文小说正文；每次请求通过唯一 cache_salt 隔离缓存，不在提示词中插入可见运行标签。思考模式按模型能力提供：可关闭思考的模型通过 chat_template_kwargs.enable_thinking 切换关闭/开启；Muse 模型无法关闭思考，提供 reasoning_effort 等级并以最低档 low 为默认。开启思考时，柱状图柱为正文解码速度，小字单独标注思考链速度；投机解码服务还会在图表与报告中显示草稿接受率。",
                "长文稳定性测试：使用原始 Completions 接口和复读序列 1 2 3 4，按 16K/256、32K/256、64K/256、128K/256、256K/256、512K/256、1M/256 逐档连续续写 256 token，并受服务上下文上限（MAX_MODEL_LEN 或分词器 max_model_len）约束；若上限落在两档之间（例如 370K），最后追加满上下文档 370K/256，输入为上限减去 256 个输出 token。每档使用唯一前缀并记录实际 token 与计时；无法获取上下文上限时跳过该组并给出说明。",
                "各组 prefill 均从收到响应头计时到首个流式 token，不计入流开始前的 Chat 模板、分词与 parser 初始化开销；服务端返回逐请求计时指标时优先采用引擎 TTFT。真实任务另用 Chat 实际渲染后的 prompt token IDs 发起一次带唯一 cache_salt 的单 token 无缓存 /v1/completions 复测来衡量 prefill，复测不可用时回退到响应头计时。",
                "测试完成后弹出从上到下的正文 decode 柱状图并小字标注 prefill、引擎单步时间与思考链，所选长文档位另在柱状图下方按输入长度从左到右成对展示 prefill 与 decode 柱状图；真实任务行同时标注投机草稿接受率，报告还会记录平均接受长度；可选择“生成文本报告”，把 CPU、内存、PCIe、卡间拓扑、运行时与模型参数、温度与思考模式、测试时间、长文结果与摘要及整体结果写入日志目录下的 Markdown 报告。",
            ),
        ),
        (
            "9. 系统工作区",
            (
                "运行时与目录：配置、模板、日志、JIT 缓存目录通过目录浏览器编辑；运行时根目录、工具目录、状态文件、JIT 元数据、UI 状态文件、实例注册表由运行时管理，只读展示。",
                "启动与运行环境：启动超时、跳过启动 smoke 测试与 CUDA 设备顺序属于启动器/容器环境参数，不改变模型服务本身的运行轨迹。",
                "设置 → 服务：实时指标（LIVE_METRICS）属于运行时策略参数（默认开启），修改后需重启服务生效；外观与界面：语言、主题、思考链预览行数、自动应用匹配配置、启动后自动打开对话保存在控制台 UI 状态文件。",
                "更新：C 检查、U 更新、B 更新并构建、R 重建、N 重看更新说明、A 切换启动自动检查；发现新版本先展示更新说明。JIT 缓存：R 重扫、B 绑定当前配置、U/Enter 复用、D/X 删除、C 清空；成功启动后自动绑定配置。",
                "帮助（本页）是完整操作指南；关于页展示项目、作者、版本、运行时、许可证和状态路径。",
            ),
        ),
        (
            "10. 实例与命令行",
            (
                "任意页面按 F3/F4 循环切换实例，或点击侧栏实例列表；点击顶部实例标签或 INSTANCES 标题进入详情（网关地址、健康状态、PID、GPU、CPU/RSS 与内存预算）。",
                "实例详情按键：N 新建（克隆当前配置并分配空闲端口/GPU）、R 重命名、D 删除（main 不可删）、T/P 重启、F 刷新、C 对话、M 监控；启动与停止使用界面按钮。保存预设 / 载入预设 / 导入预设用于管理存于仓库之外的用户自有完整配置预设（默认 ~/.config/vllm-2080ti/instance-presets），并应用到当前实例。每个实例的状态/日志在 <log-dir>/instances/<id>/；launcher-instances.json 恢复当前实例。",
                "命令行：./launcher.sh --console（或 --tui）打开本控制台；--classic 打开数字菜单；--monitor / --monitor-once 打开只读监控台；--print-config 打印生效配置；--set KEY=VALUE 覆盖参数。",
            ),
        ),
        (
            "11. 文件、安全与排错",
            (
                "共享 Launcher 状态文件（launcher_state_version=2）是服务参数的唯一来源；Profile 只保存路线参数。控制台 UI 偏好保存在 launcher-console.json（或 $XDG_CONFIG_HOME 下）。",
                "启动失败时查看启动日志（↑↓/PgUp/PgDn/Home/End、滚轮或拖动滚动条），检查监控页的状态/指标提示，再调整设置、GPU 拓扑、模型或 Profile。",
                "更多说明：README.md、docs/launcher-console.zh-CN.md、docs/launcher-monitor.zh-CN.md、docs/interactive-launch.zh-CN.md 与 profiles/README.md。任意页面按 F1 或 ? 可打开快速帮助。",
            ),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Model / profile metadata
# ---------------------------------------------------------------------------

DEFAULT_KV_DISK_CPU_BYTES = "4294967296"
DEFAULT_KV_DISK_SCOPE = "full"
DEFAULT_KV_DISK_RATIO = "75"
DEFAULT_KV_DISK_MIN_TOKENS = "512"
DEFAULT_KV_DISK_CACHE_KEYS = (
    "KV_DISK_CPU_BYTES",
    "KV_DISK_CACHE_SCOPE",
    "KV_DISK_CACHE_RATIO",
    "KV_DISK_CACHE_MIN_TOKENS",
)

# Explicit launcher runtime policy axes (replacing the legacy MODE switch).
RUNTIME_POLICY_KEYS: tuple[str, ...] = (
    "SAFETY_DIAGNOSTICS",
    "GRAPH_POLICY",
    "LIVE_METRICS",
    "QWEN4_SM75_TUNING",
    "QWEN4_HC_SP",
    "QWEN4_QSA_INDEXER_DECODE_WMMA",
    "QWEN4_SM75_DEFAULT_KV_SCALES",
)
RUNTIME_POLICY_DEFAULTS: dict[str, str] = {
    "SAFETY_DIAGNOSTICS": "0",
    "GRAPH_POLICY": "auto",
    "LIVE_METRICS": "1",
    "QWEN4_SM75_TUNING": "auto",
    "QWEN4_HC_SP": "auto",
    "QWEN4_QSA_INDEXER_DECODE_WMMA": "0",
    "QWEN4_SM75_DEFAULT_KV_SCALES": "1",
}
GRAPH_POLICY_OPTIONS: tuple[str, ...] = (
    "eager",
    "default",
    "auto",
    "piecewise",
    "full_decode_only",
    "full_and_piecewise",
)
TRISTATE_OPTIONS: tuple[str, ...] = ("auto", "0", "1")
BOOL01_OPTIONS: tuple[str, ...] = ("0", "1")
QWEN4_MODEL_FAMILIES: frozenset[str] = frozenset({"qwen4_moe", "qwen4"})
LEGACY_MODE_ALIASES: dict[str, str] = {"stable": "safe", "speed": "normal", "speedup": "normal"}
# Legacy MODE compatibility presets -> explicit axes. A preset only fills
# explicit fields that were not supplied directly.
LEGACY_MODE_PRESETS: dict[str, dict[str, str]] = {
    "safe": {"SAFETY_DIAGNOSTICS": "1", "GRAPH_POLICY": "eager", "QWEN4_SM75_TUNING": "0", "QWEN4_HC_SP": "0"},
    "normal": {"SAFETY_DIAGNOSTICS": "0", "GRAPH_POLICY": "default", "QWEN4_SM75_TUNING": "0", "QWEN4_HC_SP": "0"},
    "fast": {"SAFETY_DIAGNOSTICS": "0", "GRAPH_POLICY": "auto", "QWEN4_SM75_TUNING": "auto", "QWEN4_HC_SP": "auto"},
    "aggressive": {"SAFETY_DIAGNOSTICS": "0", "GRAPH_POLICY": "auto", "QWEN4_SM75_TUNING": "auto", "QWEN4_HC_SP": "1"},
}


def normalize_legacy_mode(value: str | None) -> str:
    """Return the canonical legacy preset for MODE or "" when unknown."""
    cleaned = (value or "").strip().lower()
    cleaned = LEGACY_MODE_ALIASES.get(cleaned, cleaned)
    return cleaned if cleaned in LEGACY_MODE_PRESETS else ""


def legacy_mode_preset_values(mode: str | None) -> dict[str, str]:
    return dict(LEGACY_MODE_PRESETS.get(normalize_legacy_mode(mode), {}))


def legacy_mode_label(mode: str | None) -> str:
    """Display label for a legacy MODE value ("" for unknown/empty/invalid)."""
    cleaned = (mode or "").strip().lower()
    return cleaned if cleaned in LEGACY_MODE_PRESETS else ""


PROFILE_KEYS: tuple[str, ...] = (
    "SAFETY_DIAGNOSTICS",
    "GRAPH_POLICY",
    "LIVE_METRICS",
    "QWEN4_SM75_TUNING",
    "QWEN4_HC_SP",
    "QWEN4_QSA_INDEXER_DECODE_WMMA",
    "QWEN4_SM75_DEFAULT_KV_SCALES",
    "QWEN4_QSA_PREFILL",
    "EXPERIMENTAL",
    "MODEL_FAMILY",
    "MODEL_VARIANT",
    "QUANTIZATION",
    "KV_CACHE_DTYPE",
    "KV_CACHE_MIB",
    "MUSE_PARALLEL",
    "MUSE_PP_LAYER_PARTITION",
    "QWEN4_PARALLEL",
    "QWEN4_PP_LAYER_PARTITION",
    "NEMO_KV_GPU_MIB",
    "NEMO_FLASHINFER_STAGING_MIB",
    "NEMO_INDEXER_PREFILL_MAX_TOKENS",
    "INKLING_PREFIX_TILE",
    "NEMO_PARALLEL",
    "NEMO_PP_LAYER_PARTITION",
    "VLLM_KV_CACHE_LAYOUT",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS",
    "DECODE_CONTEXT_PARALLEL_SIZE",
    "NCCL_P2P_LEVEL",
    "ENABLE_YARN",
    "MAX_MODEL_LEN",
    "GPU_UTIL",
    "MAX_BATCHED_TOKENS",
    "MAX_NUM_SEQS",
    "LONG_PREFILL_TOKEN_THRESHOLD",
    "NO_ASYNC_SCHEDULING",
    "SPECULATIVE_METHOD",
    "SPECULATIVE_MODEL",
    "QWEN4_LOOP",
    "QWEN4_MOE_TOP_K",
    "QWEN4_MOE_NORM_CALIBRATION",
    "SPECULATIVE_TOKENS",
    "SPECULATIVE_DRAFT_SAMPLE_METHOD",
    "MESSAGE_TYPE",
    "MM_PROCESSOR_KWARGS",
    "SKIP_MM_PROFILING",
    "VLLM_SM75_WINT8_LINEAR",
    "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE",
    "VLLM_DFLASH_PREP_SEQ_LENS",
    "VLLM_TRITON_NONCAUSAL_SPLITK",
)

PROFILE_RESET_KEYS = tuple(k for k in PROFILE_KEYS if k not in {"MODE", *RUNTIME_POLICY_KEYS})

DERIVED_METADATA_KEYS = frozenset({"MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"})

PATH_KEYS = {
    "MODEL_DIR",
    "PROFILE_DIR",
    "TEMPLATE_DIR",
    "LOG_DIR",
    "STATE_FILE",
    "RUNTIME_ROOT",
}

ENGINE_INTERNAL_KEYS = frozenset(
    {
        "GPU_CAPS_CACHE_KEY",
        "GPU_CAPS_CACHE_VALUE",
        "GPU_CAPS_CACHE_OK",
        "SELECTED_GPU_CAPS_VALUE",
        "EFFECTIVE_ARCH_MODE",
        "EFFECTIVE_GPU_ARCH_CLASS",
        "EFFECTIVE_GPU_ARCH_MIXED",
        "EFFECTIVE_GPU_CAPS_DISPLAY",
        "EFFECTIVE_SM75_FEATURES_ENABLED",
        "SM75_GATE_APPLIED",
    }
)

META_KEYS = {
    "PROFILE",
    "PROFILE_FILE",
    "LAST_PID_FILE",
    "LAST_LOG_FILE",
    "LAST_API_LOCAL",
    "LAST_API_LAN",
    "LAST_SMOKE_OUTPUT",
    # The forced-SM75 acknowledgement is managed by the dedicated warning
    # switch only.  It is per-instance state, never a generic advanced field,
    # profile value, instance preset value, or JIT cache value.
    "FORCE_SM75_FEATURES",
} | set(ENGINE_INTERNAL_KEYS)

BASIC_FLAG_KEYS = {
    "MODEL_DIR",
    "PROFILE",
    "SERVED_NAME",
    "MODE",
    "GPU_DEVICES",
    "TP_SIZE",
    "PP_SIZE",
    "DP_SIZE",
    "PORT",
    "SERVICE_SCOPE",
    "START_TIMEOUT",
}

# Extra keys from the Launcher registry beyond route-profile keys.
EXTRA_CONFIG_KEYS = (
    "MODEL_DIR",
    "SERVED_NAME",
    "SPECULATIVE_MODEL",
    "PER_REQUEST_SPEC_DECODE_METRICS",
    "PREFILL_SCHEDULE_INTERVAL",
    "PROFILE_DIR",
    "PROFILE",
    "PROFILE_FILE",
    "PLE_PLACEMENT",
    "QWEN4_LOOP_ADAPTER",
    "GGUF_QSA_CPU_GIB",
    "GGUF_QSA_GPU_MIB",
    "GGUF_EXPERT_CPU_GIB",
    "GGUF_EXPERT_CACHE_SLOTS",
    "GGUF_FILE",
    "GGUF_MM_PROJ",
    "SAFETY_DIAGNOSTICS",
    "GRAPH_POLICY",
    "LIVE_METRICS",
    "QWEN4_SM75_TUNING",
    "QWEN4_HC_SP",
    "QWEN4_QSA_INDEXER_DECODE_WMMA",
    "QWEN4_SM75_DEFAULT_KV_SCALES",
    "FORCE_SM75_FEATURES",
    "MODE",
    "PORT",
    "SERVICE_SCOPE",
    "API_ALLOWED_ORIGINS",
    "GPU_DEVICES",
    "TP_SIZE",
    "PP_SIZE",
    "DP_SIZE",
    "CHAT_TEMPLATE_FILE",
    "CHAT_TEMPLATE_PRESET",
    "TEMPLATE_DIR",
    "REASONING_PARSER",
    "DEFAULT_CHAT_TEMPLATE_KWARGS",
    "THINKING_HISTORY",
    "REASONING_MODE",
    "REASONING_BUDGET",
    "REPETITION_PENALTY",
    "ENABLE_AUTO_TOOL_CHOICE",
    "TOOL_CALL_PARSER",
    "TOOL_PARSER_PLUGIN",
    "ENABLE_PREFIX_CACHING",
    "PREFIX_CACHE_RETENTION_INTERVAL",
    "PREFIX_CACHE_NEXT_TURN_RETENTION",
    "KV_DISK_CACHE_DIR",
    "KV_DISK_CPU_BYTES",
    "KV_DISK_CACHE_SCOPE",
    "KV_DISK_CACHE_RATIO",
    "KV_DISK_CACHE_MIN_TOKENS",
    "ENABLE_YARN",
    "ENABLE_PROMPT_TOKENS_DETAILS",
    "DISABLE_PREFIX_CACHING",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING",
    "MAMBA_CACHE_MODE",
    "VLLM_SM75_PREFER_HUMMING",
    "DEEPSEEK_MARLIN",
    "ENFORCE_EAGER",
    "ACTIVATION_STEERING",
    "ACTIVATION_STEERING_VECTORS",
    "ACTIVATION_STEERING_CAPTURE",
    "CUSTOM_ALL_REDUCE_MODE",
    "ALLOW_KV_OVERSUBSCRIPTION",
    "DISABLE_LOG_STATS",
    "OPTIMIZATION_LEVEL",
    "RUNTIME_ROOT",
    "LOG_DIR",
    "STATE_FILE",
    "START_TIMEOUT",
    "MM_IMAGE_LIMIT",
    "MM_LIMIT_JSON",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "SKIP_STARTUP_SMOKE",
    "MUSE_INT4_FLASHINFER_STAGING_MIB",
)

BOOLEAN_KEYS = {
    "LANGUAGE_MODEL_ONLY",
    "SKIP_MM_PROFILING",
    "ENABLE_AUTO_TOOL_CHOICE",
    "ENABLE_PREFIX_CACHING",
    "PREFIX_CACHE_NEXT_TURN_RETENTION",
    "ENABLE_YARN",
    "ENABLE_PROMPT_TOKENS_DETAILS",
    "DISABLE_PREFIX_CACHING",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING",
    "ENFORCE_EAGER",
    "ACTIVATION_STEERING",
    "NO_ASYNC_SCHEDULING",
    "QWEN4_LOOP",
    "DISABLE_HYBRID_KV_CACHE_MANAGER",
    "DISABLE_CUSTOM_ALL_REDUCE",
    "ALLOW_KV_OVERSUBSCRIPTION",
    "DISABLE_LOG_STATS",
    "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
    "VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE",
    "VLLM_INT8KV_FA_CASCADE_DEQUANT",
    "VLLM_INT8KV_FA_CONTINUATION_DEQUANT",
    "VLLM_INT8KV_FA_PREFILL",
    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
    "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
    "SKIP_STARTUP_SMOKE",
    "VLLM_SM75_PREFER_HUMMING",
    "DEEPSEEK_MARLIN",
    "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE",
    "VLLM_TRITON_NONCAUSAL_SPLITK",
    "SAFETY_DIAGNOSTICS",
    "LIVE_METRICS",
    "QWEN4_SM75_DEFAULT_KV_SCALES",
    "QWEN4_QSA_INDEXER_DECODE_WMMA",
    "FORCE_SM75_FEATURES",
}


def parse_shell_state(text: str) -> dict[str, str]:
    """Parse the shell-quoted KEY=VALUE state written by launcher.sh."""
    values: dict[str, str] = {}
    # Only LF is a physical state-record separator.  str.splitlines() also
    # splits Unicode line separators (U+0085/U+2028/U+2029) that can appear
    # inside a quoted value and would turn one record into injected keys.
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        parsed = raw_value
        if raw_value.startswith("$'") and raw_value.endswith("'") and len(raw_value) >= 3:
            parsed = _decode_ansi_c(raw_value[2:-1])
        else:
            try:
                parts = shlex.split(raw_value, posix=True)
                if not parts:
                    parsed = ""
                elif len(parts) == 1:
                    parsed = parts[0]
                else:
                    parsed = " ".join(parts)
            except ValueError:
                parsed = raw_value.strip("'\"")
        values[key] = parsed
    return values


def _decode_ansi_c(body: str) -> str:
    simple = {
        "a": "\a",
        "b": "\b",
        "e": "\x1b",
        "E": "\x1b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "v": "\v",
        "\\": "\\",
        "'": "'",
        '"': '"',
    }
    out = bytearray()
    i = 0
    while i < len(body):
        ch = body[i]
        if ch != "\\":
            out += ch.encode("utf-8", "surrogateescape")
            i += 1
            continue
        i += 1
        if i >= len(body):
            out += b"\\"
            break
        code = body[i]
        i += 1
        if code in simple:
            out += simple[code].encode("utf-8")
        elif code in "01234567":
            digits = code
            while i < len(body) and len(digits) < 3 and body[i] in "01234567":
                digits += body[i]
                i += 1
            out.append(int(digits, 8) & 0xFF)
        elif code == "x":
            digits = ""
            while i < len(body) and len(digits) < 2 and body[i] in "0123456789abcdefABCDEF":
                digits += body[i]
                i += 1
            if not digits:
                out += b"\\x"
                continue
            out.append(int(digits, 16))
        elif code == "u" and i + 4 <= len(body):
            try:
                out += chr(int(body[i : i + 4], 16)).encode("utf-8", "surrogatepass")
            except ValueError:
                out += b"\\u"
                continue
            i += 4
        elif code == "U" and i + 8 <= len(body):
            try:
                out += chr(int(body[i : i + 8], 16)).encode("utf-8", "surrogatepass")
            except ValueError:
                out += b"\\U"
                continue
            i += 8
        elif code == "c" and i < len(body):
            out.append(ord(body[i]) & 0x1F)
            i += 1
        else:
            out += ("\\" + code).encode("utf-8", "surrogateescape")
    return bytes(out).decode("utf-8", "surrogateescape")


def shell_quote(value: str) -> str:
    text = str(value)
    line_separators = "\x85\u2028\u2029"
    if not any(
        ord(ch) < 0x20 or ord(ch) == 0x7F or ch in line_separators
        for ch in text
    ):
        return shlex.quote(text)
    escaped: list[str] = []
    simple = {
        "\\": "\\\\",
        "'": "\\'",
        "\a": "\\a",
        "\b": "\\b",
        "\x1b": "\\E",
        "\f": "\\f",
        "\n": "\\n",
        "\r": "\\r",
        "\t": "\\t",
        "\v": "\\v",
        "\x85": "\\u0085",
        "\u2028": "\\u2028",
        "\u2029": "\\u2029",
    }
    for ch in text:
        if ch in simple:
            escaped.append(simple[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            escaped.append(f"\\x{ord(ch):02x}")
        elif ch == "\x85":
            escaped.append("\\u0085")
        elif ch == "\u2028":
            escaped.append("\\u2028")
        elif ch == "\u2029":
            escaped.append("\\u2029")
        else:
            escaped.append(ch)
    return "$'" + "".join(escaped) + "'"


def dump_shell_state(values: dict[str, str], order: Sequence[str] | None = None) -> str:
    preferred = list(order or [])
    if "launcher_state_version" not in preferred and "launcher_state_version" in values:
        preferred.insert(0, "launcher_state_version")
    seen: set[str] = set()
    lines: list[str] = []
    keys = [k for k in preferred if k in values]
    keys += sorted(k for k in values if k not in seen and k not in keys)
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{key}={shell_quote(values[key])}")
    return "\n".join(lines) + ("\n" if lines else "")


def read_env_profile(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return values
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            try:
                parts = shlex.split(value, posix=True)
                value = parts[0] if parts else ""
            except ValueError:
                value = value[1:-1]
        values[key] = value
    return values


# Renamed shipped routes whose old relative names can remain in saved console
# state. Keep this in sync with launcher.sh's legacy profile translation.
LEGACY_PROFILE_ALIASES: dict[str, str] = {
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x262K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-1x1M-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x650K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-2x500K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x262K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x250K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x240K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
    "muse15-30b/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x230K-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x16G/tp2/dflash2-int4kv-4x220K-text-image.env",
    "muse15-30b/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env":
        "muse15-30b/normal/int4_w4a8/2x22G/tp2/dflash2-int4kv-3x1M-text-image.env",
    "muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env":
        "muse15-30b/quality/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x400K-text-image.env",
    "muse15-30b/fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env":
        "muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-2x350K-text-image.env",
    "muse15-30b/fastdecode/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env":
        "muse15-30b/aggressive/int4_w4a8/2x16G/tp2/dflash2-fp8kv-3x220K-text-image.env",
}


def _rewrite_legacy_muse_profile(relative: str) -> str:
    """Translate pre-tier-first Muse relative paths to the shipped layout."""
    cleaned = relative.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    for quant in ("nvfp4_w4a16", "fp8_w8a16", "int8_w8a8"):
        old = f"muse15-30b/{quant}/"
        if cleaned.startswith(old):
            return f"muse15-30b/quality/{quant}/" + cleaned[len(old):]
    for tier in ("quality", "normal", "fast", "aggressive"):
        old = f"muse15-30b/int4_w4a8/{tier}/"
        if cleaned.startswith(old):
            return f"muse15-30b/{tier}/int4_w4a8/" + cleaned[len(old):]
    old = "muse15-30b/int4_w4a8/"
    if cleaned.startswith(old):
        return "muse15-30b/normal/int4_w4a8/" + cleaned[len(old):]
    seconds = "muse15-30b/fastdecode/int4_w4a8/"
    if cleaned.startswith(seconds):
        return "muse15-30b/aggressive/int4_w4a8/" + cleaned[len(seconds):]
    return relative


def resolve_legacy_profile(profile: str, profile_dir: Path) -> str:
    """Map a saved legacy profile name to its shipped replacement if present."""
    cleaned = profile.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    mapped = LEGACY_PROFILE_ALIASES.get(cleaned)
    if mapped and (profile_dir / mapped).is_file():
        return mapped
    rewritten = _rewrite_legacy_muse_profile(cleaned)
    if rewritten != cleaned and (profile_dir / rewritten).is_file():
        return rewritten
    return profile


def resolve_legacy_profile_file(profile_file: str) -> str:
    """Map a saved absolute legacy profile path to its replacement if present."""
    cleaned = profile_file.strip()
    for old, new in LEGACY_PROFILE_ALIASES.items():
        for separator in ("/", "\\"):
            suffix = separator + old
            if cleaned.endswith(suffix):
                candidate = cleaned[: -len(old)] + new
                if Path(candidate).is_file():
                    return candidate
                break
    marker = "/muse15-30b/"
    idx = cleaned.find(marker)
    if idx != -1:
        root = cleaned[:idx]
        relative = cleaned[idx + 1 :]
        rewritten = _rewrite_legacy_muse_profile(relative)
        if rewritten != relative:
            candidate = root + "/" + rewritten
            if Path(candidate).is_file():
                return candidate
    return profile_file


@dataclass
class ModelSummary:
    path: Path
    exists: bool = False
    is_dir: bool = False
    has_config: bool = False
    family: str = ""
    quant: str = ""
    architectures: list[str] = field(default_factory=list)
    model_type: str = ""
    native_context: int | None = None
    gguf_files: list[str] = field(default_factory=list)
    config_size_files: int = 0
    error: str | None = None

    @property
    def looks_like_model(self) -> bool:
        return self.has_config or bool(self.gguf_files)


def read_json_file(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def detect_model_family(path: str | Path) -> str:
    """Detect the model family from config.json, GGUF metadata, or directory name."""
    return model_metadata.detect_family(path)


def detect_quantization(path: str | Path, family: str | None = None) -> str:
    """Detect weight quantization metadata; empty means vLLM auto or unknown."""
    value = model_metadata.detect_quantization(path, family)
    return "" if value == "__no_guess__" else value


def detect_variant(path: str | Path, family: str | None = None, quantization: str | None = None) -> str:
    return model_metadata.detect_variant(path, family, quantization)


def read_model_summary(path: str | Path) -> ModelSummary:
    directory = Path(path).expanduser()
    summary = ModelSummary(path=directory, exists=directory.exists(), is_dir=directory.is_dir())
    if not summary.is_dir:
        return summary
    config_path = directory / "config.json"
    summary.has_config = config_path.is_file()
    summary.family = detect_model_family(directory)
    summary.quant = detect_quantization(directory, summary.family)
    config = read_json_file(config_path) if summary.has_config else {}
    arch = config.get("architectures")
    if isinstance(arch, list):
        summary.architectures = [str(item) for item in arch]
    summary.model_type = str(config.get("model_type", ""))
    text_cfg = config.get("text_config")
    candidates = [config.get("max_position_embeddings")]
    if isinstance(text_cfg, dict):
        candidates.append(text_cfg.get("max_position_embeddings"))
    for candidate in candidates:
        if isinstance(candidate, int) and candidate > 0:
            summary.native_context = candidate
            break
    try:
        with os.scandir(directory) as entries:
            count = 0
            for entry in entries:
                if not entry.is_file():
                    continue
                count += 1
                if entry.name.lower().endswith(".gguf"):
                    summary.gguf_files.append(entry.name)
            summary.config_size_files = count
    except OSError as exc:
        summary.error = str(exc)
    summary.gguf_files.sort()
    return summary


@dataclass
class ProfileInfo:
    path: Path
    relative: str
    values: dict[str, str]
    family: str
    variant: str
    quant: str
    kv_dtype: str
    max_model_len: str
    max_num_seqs: str
    speculative: str
    message_type: str
    topology_hint: str
    score: int = 0

    @property
    def name(self) -> str:
        return self.relative


@dataclass
class ProfileEntry:
    """One row in the hierarchical profile browser: a folder or a profile."""

    kind: str
    key: str
    name: str
    relative: str
    path: Path
    profile: ProfileInfo | None = None
    count: int = 0


def profile_model_dir_for_family(family: str, model_dir: str = "", served_name: str = "") -> str:
    """Map a MODEL_FAMILY (and optional model hint) to its profile model directory."""
    family = (family or "").strip()
    hint = f"{model_dir} {served_name}".lower()
    if family == "qwen4_moe":
        return "qwen4-35b-a3b"
    if family == "qwen4":
        return "qwen38-flash-next"
    if family == "qwen35moe":
        return "qwen36-35b" if ("35b" in hint or "36" in hint) else "qwen38-27b"
    if family in {"qwen35", "qwen", "qwen27b"}:
        return "qwen38-27b"
    if family == "qwen35b":
        return "qwen36-35b"
    if family == "inkling2":
        return "inkling-2-mini"
    if family == "nemochonk":
        return "nemochonk-nano"
    if family == "deepseek_v41":
        return "deepseek-v41-flash-1017"
    if family == "muse_glimmer":
        return "muse15-30b"
    if family.startswith("gemma"):
        return "gemma31b"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", family).strip("-") or "qwen35"


def profile_entries(root: Path, profiles: Sequence[ProfileInfo], cwd: str) -> list[ProfileEntry]:
    """List folders and route profiles directly under ``cwd``.

    Folders are included only when they contain at least one profile from
    ``profiles`` (which is already filtered by the Profile workspace). This
    keeps README-only or empty directories out of the hierarchy view.
    """

    prefix = tuple(part for part in cwd.replace("\\", "/").strip("/").split("/") if part and part != ".")
    folders: dict[str, ProfileEntry] = {}
    files: list[ProfileEntry] = []
    for profile in profiles:
        parts = PurePosixPath(profile.relative.replace("\\", "/")).parts
        if tuple(parts[:-1]) == prefix:
            files.append(
                ProfileEntry(
                    "profile",
                    f"file:{profile.path}",
                    profile.path.name,
                    profile.relative,
                    profile.path,
                    profile=profile,
                )
            )
        elif len(parts) > len(prefix) + 1 and tuple(parts[: len(prefix)]) == prefix:
            name = parts[len(prefix)]
            relative = "/".join((*prefix, name))
            entry = folders.get(relative)
            if entry is None:
                entry = ProfileEntry(
                    "dir",
                    f"dir:{relative}",
                    name,
                    relative,
                    root.joinpath(*prefix, name),
                )
                folders[relative] = entry
            entry.count += 1
    ordered_dirs = sorted(folders.values(), key=lambda entry: entry.name.casefold())
    ordered_files = sorted(files, key=lambda entry: entry.name.casefold())
    return [*ordered_dirs, *ordered_files]


def _profile_topology_hint(relative: str) -> str:
    parts = relative.split("/")
    if not parts:
        return ""
    gpu = ""
    flags = []
    for part in parts[:-1]:
        hardware = re.fullmatch(r"(\d+)x(\d+)G", part)
        if hardware:
            gpu = f"{hardware.group(1)}x{hardware.group(2)}G"
        elif re.fullmatch(r"(?:tp|pp)\d+(?:pp\d+)?", part):
            flags.append(part.upper())
    if not gpu:
        # Legacy hardware-first paths: retain count-only hints for old saved state.
        match = re.match(r"^(\d+)x[A-Za-z0-9]+$", parts[0])
        gpu = f"{match.group(1)}G" if match else ""
    return " ".join(x for x in [gpu, *flags] if x)


def scan_profiles(profile_dir: Path) -> list[ProfileInfo]:
    profiles: list[ProfileInfo] = []
    if not profile_dir.is_dir():
        return profiles
    for path in profile_dir.rglob("*.env"):
        if "templates" in path.parts:
            continue
        relative = str(path.relative_to(profile_dir))
        values = read_env_profile(path)
        hints = model_metadata.profile_path_metadata_hints(relative)
        profiles.append(
            ProfileInfo(
                path=path,
                relative=relative,
                values=values,
                family=values.get("MODEL_FAMILY", "") or hints["MODEL_FAMILY"],
                variant=values.get("MODEL_VARIANT", "") or hints["MODEL_VARIANT"],
                quant=values.get("QUANTIZATION", "") or hints["QUANTIZATION"],
                kv_dtype=values.get("KV_CACHE_DTYPE", ""),
                max_model_len=values.get("MAX_MODEL_LEN", ""),
                max_num_seqs=values.get("MAX_NUM_SEQS", ""),
                speculative=values.get("SPECULATIVE_METHOD", ""),
                message_type=values.get("MESSAGE_TYPE", ""),
                topology_hint=_profile_topology_hint(relative),
            )
        )
    profiles.sort(key=lambda item: item.relative)
    return profiles


def score_profile(profile: ProfileInfo, family: str, quant: str, gpu_count: int) -> int:
    score = 0
    if family and profile.family == family:
        score += 100
    elif family and profile.family and profile.family != family:
        score -= 60
    if quant and profile.quant == quant:
        score += 25
    elif quant and profile.quant and profile.quant != quant:
        score -= 10
    match_gpu = re.match(r"^(\d+)(?:x\d+G|G)", profile.topology_hint)
    if match_gpu and gpu_count:
        hinted = int(match_gpu.group(1))
        if hinted == gpu_count:
            score += 20
        else:
            score -= 20
    name = profile.relative.lower()
    if "/user/" in name:
        score += 2
    if "/quality/" in name:
        score += 30
    if "/normal/" in name:
        score += 30
    if "/fast/" in name:
        score -= 5
    if "/aggressive/" in name:
        score -= 15
    if "/fastdecode/" in name:
        score -= 10
    return score


def ranked_profiles(
    profiles: Sequence[ProfileInfo],
    family: str,
    quant: str,
    gpu_count: int,
) -> list[ProfileInfo]:
    scored = [ProfileInfo(**{**p.__dict__, "score": score_profile(p, family, quant, gpu_count)}) for p in profiles]
    scored.sort(key=lambda item: (-item.score, item.relative))
    return scored


# ---------------------------------------------------------------------------
# GPU / topology helpers
# ---------------------------------------------------------------------------


@dataclass
class GpuInfo:
    index: int
    name: str = "GPU"
    memory_total: int = 0
    memory_used: int = 0
    memory_free: int = 0
    utilization: int = 0
    utilization_mem: int = 0
    power_watts: float | None = None
    power_limit: float | None = None
    temperature: float | None = None
    clock_sm: int | None = None
    clock_max: int | None = None
    fan: float | None = None
    pcie_gen: int | None = None
    pcie_width: int | None = None
    # Legacy 2080 Ti / SM75 is the safe default for callers that construct a
    # synthetic GpuInfo without hardware metadata. Production placeholders for
    # unknown devices pass compute_cap="" explicitly.
    compute_cap: str = "7.5"

    def compute_cap_tuple(self) -> tuple[int, int] | None:
        return parse_compute_cap(self.compute_cap)

    def arch_class(self) -> str:
        cap = self.compute_cap_tuple()
        if cap is None:
            return "unknown"
        if cap == (7, 5):
            return "sm75"
        if cap >= (8, 0):
            return "non_sm75"
        return "unsupported_legacy"

    def arch_badge(self, lang: str = "zh") -> str:
        return "SM75" if self.arch_class() == "sm75" else ""


def parse_compute_cap(value: str | None) -> tuple[int, int] | None:
    text = str(value or "").strip().lower()
    if not text or text in {"n/a", "unknown", "na", "none", "-"}:
        return None
    text = text.replace("sm", "").strip(" _-")
    if text.isdigit() and len(text) == 2:
        return int(text[0]), int(text[1])
    match = re.match(r"^(\d+)(?:\.(\d+))?$", text)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or "0")
    return major, minor


@dataclass(frozen=True)
class ArchPolicy:
    arch_mode: str = "sm75_native"
    gpu_arch_class: str = "unselected"
    mixed_arch: bool = False
    force_sm75: bool = False
    non_sm75_gpus: tuple[tuple[int, str], ...] = ()
    selected_caps: tuple[tuple[int, str], ...] = ()

    @property
    def sm75_features_enabled(self) -> bool:
        return self.arch_mode in {"sm75_native", "sm75_forced"}

    @property
    def compatibility_mode(self) -> bool:
        return self.arch_mode == "mainline_compat"


def resolve_arch_policy(
    gpus: Sequence[GpuInfo],
    selected_indices: Sequence[int],
    force_sm75: bool = False,
) -> ArchPolicy:
    by_index = {gpu.index: gpu for gpu in gpus}
    selected: list[GpuInfo] = []
    seen_indices: set[int] = set()
    for idx in selected_indices:
        if idx in seen_indices:
            continue
        seen_indices.add(idx)
        selected.append(by_index.get(idx) or GpuInfo(idx, "GPU", compute_cap=""))
    if not selected:
        return ArchPolicy()
    caps: list[tuple[int, str]] = []
    non_sm75: list[tuple[int, str]] = []
    classes: set[str] = set()
    for gpu in selected:
        cap = gpu.compute_cap_tuple()
        cap_text = f"{cap[0]}.{cap[1]}" if cap else ""
        caps.append((gpu.index, cap_text))
        kind = gpu.arch_class()
        classes.add(kind)
        if kind == "non_sm75":
            non_sm75.append((gpu.index, cap_text))
    if "unsupported_legacy" in classes:
        arch_class = "unsupported_legacy"
    elif "non_sm75" in classes:
        arch_class = "non_sm75"
    elif "sm75" in classes and len(classes) == 1:
        arch_class = "sm75"
    elif "unknown" in classes:
        arch_class = "unknown"
    else:
        arch_class = "sm75"
    mixed = len(classes) > 1
    compat_classes = {"non_sm75", "unsupported_legacy", "unknown"}
    if arch_class in compat_classes:
        mode = "sm75_forced" if force_sm75 else "mainline_compat"
    else:
        mode = "sm75_native"
    return ArchPolicy(
        arch_mode=mode,
        gpu_arch_class=arch_class,
        mixed_arch=mixed,
        force_sm75=bool(force_sm75 and arch_class in compat_classes),
        non_sm75_gpus=tuple(non_sm75),
        selected_caps=tuple(caps),
    )


def query_gpus() -> list[GpuInfo]:
    override = os.environ.get("LAUNCHER_CONSOLE_GPU_SPEC", "").strip()
    if override:
        gpus: list[GpuInfo] = []
        for item in override.split(","):
            raw_parts = item.split(":")
            capability = ""
            parts: list[str] = []
            for piece in raw_parts:
                if piece.startswith("cap="):
                    capability = piece.split("=", 1)[1].strip()
                else:
                    parts.append(piece)
            try:
                index = int(parts[0])
            except ValueError:
                continue
            name = parts[1] if len(parts) > 1 and parts[1] else "RTX 2080 Ti"
            total = 11264
            if len(parts) > 2:
                try:
                    total = int(parts[2])
                except ValueError:
                    pass
            used = 0
            if len(parts) > 3:
                try:
                    used = int(parts[3])
                except ValueError:
                    pass
            utilization = 0
            if len(parts) > 4:
                try:
                    utilization = int(parts[4])
                except ValueError:
                    pass
            extras: list[float | None] = [None] * 8
            for offset in range(8):
                if len(parts) > 5 + offset:
                    try:
                        extras[offset] = float(parts[5 + offset])
                    except ValueError:
                        extras[offset] = None
            gpus.append(
                GpuInfo(
                    index,
                    name,
                    total,
                    used,
                    max(0, total - used),
                    utilization,
                    power_watts=extras[0],
                    power_limit=extras[1],
                    temperature=extras[2],
                    clock_sm=int(extras[3]) if extras[3] is not None else None,
                    clock_max=int(extras[4]) if extras[4] is not None else None,
                    fan=extras[5],
                    pcie_gen=int(extras[6]) if extras[6] is not None else None,
                    pcie_width=int(extras[7]) if extras[7] is not None else None,
                    compute_cap=capability,
                )
            )
        return gpus
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,"
                "utilization.gpu,utilization.memory,power.draw,power.limit,"
                "temperature.gpu,clocks.sm,clocks.max.sm,fan.speed,"
                "pcie.link.gen.current,pcie.link.width.current,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus = []
    for raw in result.stdout.splitlines():
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            total = int(float(parts[2]))
            used = int(float(parts[3]))
        except ValueError:
            continue
        free = total - used
        if len(parts) >= 5:
            try:
                free = int(float(parts[4]))
            except ValueError:
                pass
        utilization = 0
        if len(parts) >= 6:
            try:
                utilization = int(float(parts[5]))
            except ValueError:
                pass
        utilization_mem = 0
        if len(parts) >= 7:
            try:
                utilization_mem = int(float(parts[6]))
            except ValueError:
                pass

        def optional_float(position: int) -> float | None:
            if len(parts) <= position:
                return None
            try:
                return float(parts[position])
            except ValueError:
                return None

        power_watts = optional_float(7)
        power_limit = optional_float(8)
        temperature = optional_float(9)
        clock_sm = optional_float(10)
        clock_max = optional_float(11)
        fan = optional_float(12)
        pcie_gen = optional_float(13)
        pcie_width = optional_float(14)
        compute_cap = parts[15].strip() if len(parts) > 15 else ""
        if parse_compute_cap(compute_cap) is None:
            compute_cap = ""
        gpus.append(
            GpuInfo(
                index,
                parts[1],
                total,
                used,
                free,
                utilization,
                utilization_mem=utilization_mem,
                power_watts=power_watts,
                power_limit=power_limit,
                temperature=temperature,
                clock_sm=int(clock_sm) if clock_sm is not None else None,
                clock_max=int(clock_max) if clock_max is not None else None,
                fan=fan,
                pcie_gen=int(pcie_gen) if pcie_gen is not None else None,
                pcie_width=int(pcie_width) if pcie_width is not None else None,
                compute_cap=compute_cap,
            )
        )
    return gpus


def pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if Path("/proc").is_dir():
        return Path(f"/proc/{pid}").is_dir()
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_pid_file(pid_file: Path | None) -> int:
    if pid_file is None:
        return 0
    try:
        raw = pid_file.read_text(encoding="utf-8").strip().split()[0]
        return int(raw)
    except (OSError, ValueError, IndexError):
        return 0


def process_tree_stats(root_pid: int) -> tuple[float, int]:
    """Return (RSS MiB, cumulative CPU ticks) for a process and descendants."""
    if root_pid <= 0 or not Path("/proc").is_dir():
        return 0.0, 0
    page_size = 4096
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        pass
    children: dict[int, list[int]] = {}
    rss_pages: dict[int, int] = {}
    cpu_ticks: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        close = stat_text.rfind(")")
        if close < 0:
            continue
        fields = stat_text[close + 2 :].split()
        if len(fields) < 22:
            continue
        try:
            ppid = int(fields[1])
            utime = int(fields[11])
            stime = int(fields[12])
            rss = int(fields[21])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        rss_pages[pid] = rss
        cpu_ticks[pid] = utime + stime
    total_pages = 0
    total_ticks = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total_pages += rss_pages.get(pid, 0)
        total_ticks += cpu_ticks.get(pid, 0)
        stack.extend(children.get(pid, ()))
    return total_pages * page_size / (1024 * 1024), total_ticks


def process_tree_rss_mib(root_pid: int) -> float:
    """Sum resident memory of a process and its descendants from /proc."""
    rss_mib, _ticks = process_tree_stats(root_pid)
    return rss_mib


def _service_root_pids(pid_file: Path | None) -> list[int]:
    if pid_file is None:
        return []
    pids: list[int] = []
    host_pid = _read_pid_file(pid_file)
    if pid_is_running(host_pid):
        pids.append(host_pid)
    container_file = Path(f"{pid_file}.container")
    if container_file.is_file():
        try:
            container_id = container_file.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[0-9a-f]{64}", container_id):
                docker = os.environ.get("VLLM_DOCKER_COMMAND", "docker")
                result = subprocess.run(
                    [docker, "inspect", "--format", "{{.State.Pid}}", container_id],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if result.returncode == 0:
                    container_pid = int(result.stdout.strip() or "0")
                    if pid_is_running(container_pid) and container_pid not in pids:
                        pids.append(container_pid)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return pids


def process_memory_mib(pid_file: Path | None) -> float:
    """Best-effort host memory for a managed service (container or host pid)."""
    if pid_file is None:
        return 0.0
    return max((process_tree_rss_mib(pid) for pid in _service_root_pids(pid_file)), default=0.0)


_PROC_USAGE_CACHE: dict[str, tuple[float, int, int]] = {}


def process_usage(pid_file: Path | None) -> tuple[float, float]:
    """Return (CPU percent of host capacity, RSS MiB) for a managed service."""
    if pid_file is None:
        return 0.0, 0.0
    samples: list[tuple[float, int, int]] = []
    for pid in _service_root_pids(pid_file):
        rss_mib, ticks = process_tree_stats(pid)
        samples.append((rss_mib, ticks, pid))
    key = str(pid_file)
    if not samples:
        _PROC_USAGE_CACHE.pop(key, None)
        return 0.0, 0.0
    rss_mib, ticks, root_pid = max(samples, key=lambda item: (item[0], item[1]))
    now = time.monotonic()
    prev = _PROC_USAGE_CACHE.get(key)
    cpu_percent = 0.0
    if prev is not None and prev[2] == root_pid and now > prev[0]:
        elapsed = now - prev[0]
        delta = max(0, ticks - prev[1])
        tick_hz = 100.0
        try:
            tick_hz = float(os.sysconf("SC_CLK_TCK")) or 100.0
        except (ValueError, OSError, AttributeError):
            pass
        cores = max(1, os.cpu_count() or 1)
        cpu_percent = 100.0 * (delta / tick_hz) / elapsed / cores
        cpu_percent = max(0.0, min(100.0, cpu_percent))
    _PROC_USAGE_CACHE[key] = (now, ticks, root_pid)
    return cpu_percent, rss_mib


def host_memory_info() -> tuple[float, float]:
    """Return (used_mib, total_mib) from /proc/meminfo if available."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0, 0.0
    total_kb = available_kb = 0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            try:
                total_kb = int(line.split()[1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("MemAvailable:"):
            try:
                available_kb = int(line.split()[1])
            except (ValueError, IndexError):
                pass
    if total_kb <= 0:
        return 0.0, 0.0
    total_mib = total_kb / 1024.0
    used_mib = max(0.0, (total_kb - available_kb) / 1024.0)
    return used_mib, total_mib


def normalize_device_list(devices: str) -> list[int]:
    out: list[int] = []
    for raw in str(devices).split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            index = int(raw)
        except ValueError:
            continue
        if index >= 0 and index not in out:
            out.append(index)
    return out


def format_devices(indices: Sequence[int]) -> str:
    return ",".join(str(index) for index in indices)


def valid_dp_sizes(gpu_count: int) -> list[int]:
    if gpu_count <= 0:
        return []
    return [dp for dp in range(1, gpu_count + 1) if gpu_count % dp == 0]


def valid_tp_pp_layouts(gpu_count: int, dp: int) -> list[tuple[int, int]]:
    if gpu_count <= 0 or dp <= 0 or gpu_count % dp:
        return []
    per_replica = gpu_count // dp
    layouts = []
    for pp in range(per_replica, 0, -1):
        if per_replica % pp == 0:
            layouts.append((per_replica // pp, pp))
    # TP descending reads naturally as TP4 x PP1, TP2 x PP2, TP1 x PP4.
    layouts.sort(key=lambda pair: (-pair[0], pair[1]))
    return layouts


def layout_label(dp: int, tp: int, pp: int) -> str:
    if dp > 1:
        return f"DP{dp} x TP{tp} x PP{pp}"
    return f"TP{tp} x PP{pp}"


def format_rank_group_lines(devices: Sequence[int], tp: int, pp: int = 1, dp: int = 1) -> list[str]:
    """Return one line per DP/PP group so PP groups stack vertically."""
    if tp <= 0 or pp <= 0 or dp <= 0:
        return []
    groups: list[str] = []
    stride = tp * pp
    if stride <= 0 or len(devices) < dp * stride:
        # Preserve as much of the selection as possible for previews.
        pass
    for dp_index in range(dp):
        for pp_index in range(pp):
            start = dp_index * stride + pp_index * tp
            ranks = devices[start : start + tp]
            if not ranks:
                continue
            if dp > 1:
                prefix = f"DP{dp_index} "
            else:
                prefix = ""
            if pp > 1:
                prefix += f"PP{pp_index} "
            groups.append(f"{prefix}(TP{tp})={ranks}")
    return groups


def format_rank_groups(devices: Sequence[int], tp: int, pp: int = 1, dp: int = 1) -> str:
    return "  ".join(format_rank_group_lines(devices, tp, pp, dp))


def rank_groups_compact(devices: Sequence[int], tp: int, pp: int = 1, dp: int = 1) -> str:
    return format_rank_groups(devices, tp, pp, dp).replace("'", "")


def _chunk_ladder(start_exp: int = 4, end_exp: int = 16) -> tuple[int, ...]:
    """Binary-friendly ladder (4*2^k and 3*2^k) for batch/chunk style sizes."""
    values: set[int] = set()
    for exp in range(start_exp, end_exp + 1):
        values.add(3 * (2**exp))
        values.add(4 * (2**exp))
    return tuple(sorted(values))


_MAX_MODEL_LEN_LADDER: tuple[int, ...] = tuple(2**exp for exp in range(9, 23))
_BATCH_TOKEN_LADDER: tuple[int, ...] = _chunk_ladder(4, 16)
_LONG_PREFILL_LADDER: tuple[int, ...] = _chunk_ladder(3, 14)
_MAX_NUM_SEQS_LADDER: tuple[int, ...] = (1, 2) + _chunk_ladder(0, 10)
_PREFILL_INTERVAL_LADDER: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_MM_IMAGE_LADDER: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
MM_MAX_IMAGE_TOKENS_KEY = "__mm_max_image_tokens__"
_MM_IMAGE_TOKENS_LADDER: tuple[int, ...] = (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192)
_KV_MIB_LADDER: tuple[int, ...] = (512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536)
_PREFILL_STAGING_MIB_LADDER = tuple(2**exp for exp in range(11))
_DISK_KV_BYTES_LADDER: tuple[int, ...] = tuple(
    value * (1024 * 1024)
    for value in (
        256,
        512,
        768,
        1024,
        1536,
        2048,
        3072,
        4096,
        6144,
        8192,
        12288,
        16384,
        24576,
        32768,
        49152,
        65536,
        98304,
        131072,
        196608,
        262144,
        393216,
        524288,
    )
)
_DISK_KV_RATIO_LADDER: tuple[int, ...] = (50, 60, 70, 75, 80, 90, 100)
_DISK_KV_MIN_TOKENS_LADDER: tuple[int, ...] = (
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)
_GGUF_GIB_LADDER: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_GGUF_MIB_LADDER: tuple[int, ...] = (0, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072)
_GGUF_SLOTS_LADDER: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
_SMALL_COUNT_LADDER: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
_TIMEOUT_LADDER: tuple[int, ...] = (30, 60, 90, 120, 180, 300, 600, 900, 1200, 1800, 2400, 3600, 5400, 7200, 10800)

NUMERIC_STEP_LADDERS: dict[str, tuple[int, ...]] = {
    "MAX_MODEL_LEN": _MAX_MODEL_LEN_LADDER,
    "MAX_BATCHED_TOKENS": _BATCH_TOKEN_LADDER,
    "LONG_PREFILL_TOKEN_THRESHOLD": _LONG_PREFILL_LADDER,
    "MAX_NUM_SEQS": _MAX_NUM_SEQS_LADDER,
    "PREFILL_SCHEDULE_INTERVAL": _PREFILL_INTERVAL_LADDER,
    "MM_IMAGE_LIMIT": _MM_IMAGE_LADDER,
    MM_MAX_IMAGE_TOKENS_KEY: _MM_IMAGE_TOKENS_LADDER,
    "KV_CACHE_MIB": _KV_MIB_LADDER,
    "NEMO_KV_GPU_MIB": _KV_MIB_LADDER,
    "NEMO_FLASHINFER_STAGING_MIB": _PREFILL_STAGING_MIB_LADDER,
    "MUSE_INT4_FLASHINFER_STAGING_MIB": _PREFILL_STAGING_MIB_LADDER,
    "NEMO_INDEXER_PREFILL_MAX_TOKENS": tuple(2**exp for exp in range(10, 21)),
    "INKLING_PREFIX_TILE": tuple(2**exp for exp in range(10, 19)),
    "KV_DISK_CPU_BYTES": _DISK_KV_BYTES_LADDER,
    "KV_DISK_CACHE_RATIO": _DISK_KV_RATIO_LADDER,
    "KV_DISK_CACHE_MIN_TOKENS": _DISK_KV_MIN_TOKENS_LADDER,
    "GGUF_QSA_CPU_GIB": _GGUF_GIB_LADDER,
    "GGUF_QSA_GPU_MIB": _GGUF_MIB_LADDER,
    "GGUF_EXPERT_CPU_GIB": _GGUF_GIB_LADDER,
    "GGUF_EXPERT_CACHE_SLOTS": _GGUF_SLOTS_LADDER,
    "QWEN4_MOE_TOP_K": _SMALL_COUNT_LADDER,
    "SPECULATIVE_TOKENS": _SMALL_COUNT_LADDER[:11],
    "SPECULATIVE_DRAFT_TP_SIZE": (1, 2, 4, 8),
    "START_TIMEOUT": _TIMEOUT_LADDER,
}

NUMERIC_EMPTY_DEFAULTS: dict[str, str] = {
    "MAX_MODEL_LEN": "4096",
    "MAX_BATCHED_TOKENS": "4096",
    "LONG_PREFILL_TOKEN_THRESHOLD": "128",
    "MAX_NUM_SEQS": "32",
    "PREFILL_SCHEDULE_INTERVAL": "4",
    "MM_IMAGE_LIMIT": "4",
    MM_MAX_IMAGE_TOKENS_KEY: "512",
    "KV_CACHE_MIB": "1024",
    "NEMO_KV_GPU_MIB": "1024",
    "NEMO_FLASHINFER_STAGING_MIB": "32",
    "MUSE_INT4_FLASHINFER_STAGING_MIB": "32",
    "NEMO_INDEXER_PREFILL_MAX_TOKENS": "32768",
    "INKLING_PREFIX_TILE": "16384",
    "KV_DISK_CPU_BYTES": str(4096 * 1024 * 1024),
    "KV_DISK_CACHE_RATIO": "75",
    "KV_DISK_CACHE_MIN_TOKENS": "512",
    "QWEN4_MOE_TOP_K": "1",
    "SPECULATIVE_TOKENS": "1",
    "SPECULATIVE_DRAFT_TP_SIZE": "1",
    "START_TIMEOUT": "900",
}

NUMERIC_ZERO_DEFAULT_KEYS = {
    "GGUF_QSA_CPU_GIB",
    "GGUF_QSA_GPU_MIB",
    "GGUF_EXPERT_CPU_GIB",
    "GGUF_EXPERT_CACHE_SLOTS",
}


def mm_max_image_tokens(processor_kwargs: str) -> str:
    """Return images_kwargs.max_image_tokens from processor kwargs JSON."""
    text = str(processor_kwargs or "").strip()
    if not text:
        return ""
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return ""
    if not isinstance(payload, dict):
        return ""
    images_kwargs = payload.get("images_kwargs")
    if not isinstance(images_kwargs, dict):
        return ""
    value = images_kwargs.get("max_image_tokens")
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)) and int(value) > 0:
        return str(int(value))
    return ""


def set_mm_max_image_tokens(processor_kwargs: str, value: str) -> str:
    """Update images_kwargs.max_image_tokens while preserving other kwargs."""
    text = str(processor_kwargs or "").strip()
    try:
        payload = json.loads(text) if text else {}
    except (TypeError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    images_kwargs = payload.get("images_kwargs")
    if not isinstance(images_kwargs, dict):
        images_kwargs = {}
    if value:
        images_kwargs["max_image_tokens"] = int(value)
    else:
        images_kwargs.pop("max_image_tokens", None)
    if images_kwargs:
        payload["images_kwargs"] = images_kwargs
    else:
        payload.pop("images_kwargs", None)
    return json.dumps(payload, separators=(",", ":")) if payload else ""


def step_numeric_value(
    key: str,
    current: str,
    direction: int,
    *,
    kind: str = "int",
    allow_generic: bool = False,
) -> str | None:
    """Step a numeric setting to the next proportional/nice value.

    Returns None when the value is already at a boundary or cannot be stepped.
    """
    if direction not in (-1, 1):
        return None
    text = str(current or "").strip()
    if key == "PORT":
        if not text:
            return "8000" if direction > 0 else None
        try:
            value = int(text)
        except ValueError:
            return "8000" if direction > 0 else None
        new_value = max(1024, min(65535, value + direction * 100))
        return None if new_value == value else str(new_value)
    if key == "GPU_UTIL":
        if not text:
            return "0.90" if direction > 0 else None
        try:
            value = float(text)
        except ValueError:
            return "0.90" if direction > 0 else None
        new_value = max(0.10, min(0.99, round(value + direction * 0.05, 2)))
        return None if abs(new_value - value) < 1e-9 else f"{new_value:.2f}"
    ladder = NUMERIC_STEP_LADDERS.get(key)
    if ladder is not None:
        if not text:
            if key in NUMERIC_ZERO_DEFAULT_KEYS:
                number = 0
            elif direction > 0:
                return NUMERIC_EMPTY_DEFAULTS.get(key, str(ladder[0]))
            else:
                return None
        else:
            try:
                number = int(text)
            except ValueError:
                try:
                    number = int(float(text))
                except ValueError:
                    if direction > 0:
                        return NUMERIC_EMPTY_DEFAULTS.get(key, str(ladder[0]))
                    return None
        if number in ladder:
            index = ladder.index(number) + direction
            if index < 0 or index >= len(ladder):
                return None
            target = ladder[index]
        elif direction > 0:
            candidates = [item for item in ladder if item > number]
            if not candidates:
                return None
            target = candidates[0]
        else:
            candidates = [item for item in ladder if item < number]
            if not candidates:
                return None
            target = candidates[-1]
        return str(target)
    if allow_generic:
        if not text:
            return "1" if direction > 0 else None
        is_float = kind == "float" or "." in text or "e" in text.lower()
        try:
            if is_float:
                value_f = float(text)
                delta = max(abs(value_f) / 8.0, 0.1)
                new_f = value_f + direction * delta
                if new_f < 0:
                    new_f = 0.0
                if abs(new_f - value_f) < 1e-9:
                    return None
                return f"{new_f:g}"
            value_i = int(round(float(text)))
            delta_i = max(1, int(round(abs(value_i) / 8.0)))
            new_i = value_i + direction * delta_i
            if new_i < 0:
                new_i = 0
            return None if new_i == value_i else str(new_i)
        except ValueError:
            return None
    return None


def recommend_topology(
    root: Path,
    devices: Sequence[int],
    tp: int,
    pp: int,
    dp: int = 1,
    supports_dp: bool = False,
) -> tuple[str | None, str]:
    """Return (ordered_devices_csv, summary) or (None, error text)."""
    helper = root / "tools" / "recommend_gpu_topology.py"
    if not helper.is_file():
        return None, "recommend_gpu_topology.py not found"
    if not devices:
        return None, "no devices selected"
    command = [
        "python3",
        str(helper),
        "--devices",
        format_devices(devices),
        "--tp-size",
        str(tp),
        "--pp-size",
        str(pp),
    ]
    if supports_dp and dp > 1:
        command.extend(["--dp-size", str(dp)])
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if result.returncode != 0:
        return None, (result.stderr or result.stdout or "topology helper failed").strip()
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None, "invalid topology helper output"
    ordered = data.get("ordered_devices")
    summary = str(data.get("summary") or "")
    return (str(ordered) if ordered else None), summary


# ---------------------------------------------------------------------------
# Field specs for Settings
# ---------------------------------------------------------------------------


def normalize_repetition_penalty(value: str) -> str:
    """Keep the launcher's bare 1 shortcut distinct from numeric 1.0."""
    text = value.strip().lower()
    if text in {"", "0", "off", "false", "no"}:
        return "0"
    if text in {"1", "on", "true", "yes"}:
        return "1"
    number = float(text)
    if not 1.0 <= number <= 2.0:
        raise ValueError(value)
    return "0" if number == 1.0 else repr(number)


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label_key: str
    category: str
    kind: str = "text"
    options: tuple[str, ...] = ()
    hint_key: str = ""
    arch_scope: str = "generic"


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("SAFETY_DIAGNOSTICS", "field_safety_diagnostics", "runtime", "toggle"),
    FieldSpec("GRAPH_POLICY", "field_graph_policy", "runtime", "choice", GRAPH_POLICY_OPTIONS),
    FieldSpec("LIVE_METRICS", "field_live_metrics", "service", "toggle"),
    FieldSpec("QWEN4_SM75_TUNING", "field_qwen4_sm75_tuning", "runtime", "choice", TRISTATE_OPTIONS, arch_scope="sm75"),
    FieldSpec("QWEN4_HC_SP", "field_qwen4_hc_sp", "runtime", "choice", TRISTATE_OPTIONS, arch_scope="sm75"),
    FieldSpec("QWEN4_QSA_INDEXER_DECODE_WMMA", "field_qwen4_wmma_decode_indexer", "runtime", "toggle", arch_scope="sm75"),
    FieldSpec("QWEN4_SM75_DEFAULT_KV_SCALES", "field_qwen4_default_kv_scales", "runtime", "toggle", arch_scope="sm75"),
    FieldSpec("OPTIMIZATION_LEVEL", "field_optimization_level", "runtime", "choice", ("", "0", "1", "2", "3")),
    FieldSpec("ATTENTION_BACKEND", "field_attention_backend", "runtime", "choice", ("", "FLASH_ATTN", "TRITON_ATTN", "FLASHINFER", "XFORMERS")),
    FieldSpec("VLLM_SM75_PREFER_HUMMING", "field_sm75_prefer_humming", "runtime", "choice", ("", "1", "0"), arch_scope="sm75"),
    FieldSpec("DEEPSEEK_MARLIN", "field_deepseek_marlin", "runtime", "choice", ("", "1", "0"), arch_scope="sm75"),
    FieldSpec("QUANTIZATION", "field_quantization", "runtime", "text"),
    FieldSpec("MODEL_VARIANT", "field_model_variant", "runtime", "text"),
    FieldSpec("PLE_PLACEMENT", "field_ple_placement", "runtime", "choice", ("", "auto", "ram", "ssd"), arch_scope="sm75"),
    FieldSpec("PORT", "field_port", "endpoint", "int"),
    FieldSpec("SERVED_NAME", "field_served_name", "endpoint", "text"),
    FieldSpec("SERVICE_SCOPE", "field_scope", "endpoint", "choice", ("local", "lan")),
    FieldSpec("API_ALLOWED_ORIGINS", "field_api_origins", "endpoint", "text"),
    FieldSpec("MAX_MODEL_LEN", "field_max_model_len", "context", "int"),
    FieldSpec("ENABLE_YARN", "field_yarn", "context", "toggle"),
    FieldSpec("GPU_UTIL", "field_gpu_util", "context", "float"),
    FieldSpec("MAX_NUM_SEQS", "field_max_num_seqs", "context", "int"),
    FieldSpec("MAX_BATCHED_TOKENS", "field_max_batched_tokens", "context", "int"),
    FieldSpec("LONG_PREFILL_TOKEN_THRESHOLD", "field_long_prefill", "context", "int"),
    FieldSpec("PREFILL_SCHEDULE_INTERVAL", "field_prefill_interval", "context", "int"),
    FieldSpec("NEMO_INDEXER_PREFILL_MAX_TOKENS", "field_nemo_indexer_prefill_limit", "context", "int", arch_scope="sm75"),
    FieldSpec("INKLING_PREFIX_TILE", "field_inkling_prefix_tile", "context", "int", arch_scope="sm75"),
    FieldSpec("KV_CACHE_DTYPE", "field_kv_dtype", "kv", "choice", (
        "auto", "fp16", "float16", "fp8", "nvfp4", "int4", "int8", "int8_per_token_head",
        "quark", "turboquant_4bit_nc", "turboquant_k8v4", "int4_group32_swa_fp16",
        "fp8_ds_mla", "nvfp4_ds_mla",
    )),
    FieldSpec("KV_CACHE_MIB", "field_kv_mib", "kv", "int"),
    FieldSpec("VLLM_KV_CACHE_LAYOUT", "field_kv_layout", "kv", "text", arch_scope="sm75"),
    FieldSpec("ENABLE_PREFIX_CACHING", "field_prefix_cache", "kv", "toggle"),
    FieldSpec("PREFIX_CACHE_RETENTION_INTERVAL", "field_prefix_retention_interval", "kv", "int", arch_scope="sm75"),
    FieldSpec("PREFIX_CACHE_NEXT_TURN_RETENTION", "field_prefix_next_turn", "kv", "toggle", arch_scope="sm75"),
    FieldSpec("DISABLE_HYBRID_KV_CACHE_MANAGER", "field_disable_hybrid_kv", "kv", "toggle"),
    FieldSpec("MAMBA_CACHE_MODE", "field_mamba_cache_mode", "kv", "choice", ("", "align")),
    FieldSpec("KV_DISK_CACHE_DIR", "field_disk_kv_dir", "kv", "dir"),
    FieldSpec("KV_DISK_CPU_BYTES", "field_disk_kv_cpu_bytes", "kv", "int"),
    FieldSpec("KV_DISK_CACHE_SCOPE", "field_disk_kv_scope", "kv", "text"),
    FieldSpec("KV_DISK_CACHE_RATIO", "field_disk_kv_ratio", "kv", "int"),
    FieldSpec("KV_DISK_CACHE_MIN_TOKENS", "field_disk_kv_min_tokens", "kv", "int"),
    FieldSpec("NEMO_KV_GPU_MIB", "field_nemo_kv_gpu_mib", "kv", "int", arch_scope="sm75"),
    FieldSpec("NEMO_FLASHINFER_STAGING_MIB", "field_nemo_flashinfer_staging", "kv", "int", arch_scope="sm75"),
    FieldSpec("MUSE_INT4_FLASHINFER_STAGING_MIB", "field_muse_int4_flashinfer_staging", "kv", "int", arch_scope="sm75"),
    FieldSpec("SPECULATIVE_METHOD", "field_spec_method", "speculative", "choice", ("none", "mtp", "dflash", "dflash2", "dspark")),
    FieldSpec("SPECULATIVE_TOKENS", "field_spec_tokens", "speculative", "int"),
    FieldSpec("SPECULATIVE_MODEL", "field_draft", "speculative", "draft"),
    FieldSpec("SPECULATIVE_DRAFT_SAMPLE_METHOD", "field_spec_sample_method", "speculative", "choice", ("greedy", "probabilistic"), arch_scope="sm75"),
    FieldSpec("SPECULATIVE_ATTENTION_BACKEND", "field_spec_attention_backend", "speculative", "choice", ("", "TRITON_ATTN", "FLASH_ATTN", "FLASHINFER")),
    FieldSpec("SPECULATIVE_KV_CACHE_DTYPE", "field_spec_kv_dtype", "speculative", "choice", ("", "auto", "float16", "fp8", "nvfp4")),
    FieldSpec("SPECULATIVE_DRAFT_TP_SIZE", "field_spec_draft_tp", "speculative", "int"),
    FieldSpec("SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION", "field_spec_local_argmax", "speculative", "toggle", arch_scope="sm75"),
    FieldSpec("VLLM_DFLASH_PREP_SEQ_LENS", "field_dflash_prep_seq_lens", "speculative", "choice", ("", "0", "1", "2"), arch_scope="sm75"),
    FieldSpec("VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE", "field_muse_merge_gate", "runtime", "toggle", arch_scope="sm75"),
    FieldSpec("VLLM_TRITON_NONCAUSAL_SPLITK", "field_triton_splitk", "speculative", "toggle", arch_scope="sm75"),
    FieldSpec("PER_REQUEST_SPEC_DECODE_METRICS", "field_spec_metrics", "speculative", "choice", ("none", "summary", "detailed")),
    FieldSpec("DECODE_CONTEXT_PARALLEL_SIZE", "field_decode_ctx_parallel", "parallel", "choice", ("", "2"), arch_scope="sm75"),
    FieldSpec("NCCL_P2P_LEVEL", "field_nccl_p2p_level", "parallel", "choice", (
        "", "LOC", "NVL", "PIX", "PXB", "PHB", "NODE", "SYS",
    )),
    FieldSpec("QWEN4_PARALLEL", "field_qwen4_parallel", "parallel", "choice", ("", "tp2pp2"), arch_scope="sm75"),
    FieldSpec("QWEN4_PP_LAYER_PARTITION", "field_qwen4_pp_layers", "parallel", "text", arch_scope="sm75"),
    FieldSpec("MUSE_PARALLEL", "field_muse_parallel", "parallel", "choice", ("", "tp2pp2"), arch_scope="sm75"),
    FieldSpec("MUSE_PP_LAYER_PARTITION", "field_muse_pp_layers", "parallel", "text", arch_scope="sm75"),
    FieldSpec("NEMO_PARALLEL", "field_nemo_parallel", "parallel", "choice", ("", "pp4"), arch_scope="sm75"),
    FieldSpec("NEMO_PP_LAYER_PARTITION", "field_nemo_pp_layers", "parallel", "text", arch_scope="sm75"),
    FieldSpec("CUSTOM_ALL_REDUCE_MODE", "field_custom_all_reduce", "parallel", "choice", ("", "auto", "off")),
    FieldSpec("CHAT_TEMPLATE_PRESET", "field_chat_template", "chat", "text"),
    FieldSpec("CHAT_TEMPLATE_FILE", "field_chat_template_file", "chat", "file"),
    FieldSpec("THINKING_HISTORY", "field_thinking_history", "chat", "choice", ("native", "off", "last", "adaptive")),
    FieldSpec("DEFAULT_CHAT_TEMPLATE_KWARGS", "field_default_template_kwargs", "chat", "text"),
    FieldSpec("REASONING_MODE", "field_reasoning_mode", "chat", "choice", ("template default", "on", "off", "custom")),
    FieldSpec("REPETITION_PENALTY", "field_repetition_penalty", "chat", "text"),
    FieldSpec("REASONING_PARSER", "field_reasoning_parser", "chat", "text"),
    FieldSpec("ENABLE_AUTO_TOOL_CHOICE", "field_auto_tool", "chat", "toggle"),
    FieldSpec("TOOL_CALL_PARSER", "field_tool_parser", "chat", "text"),
    FieldSpec("TOOL_PARSER_PLUGIN", "field_tool_parser_plugin", "chat", "file"),
    FieldSpec("VLLM_ENFORCE_STRICT_TOOL_CALLING", "field_strict_tool", "chat", "toggle"),
    FieldSpec("ENABLE_PROMPT_TOKENS_DETAILS", "field_prompt_details", "chat", "toggle"),
    FieldSpec("MESSAGE_TYPE", "field_message_type", "multimodal", "choice", ("text-only", "text+image")),
    FieldSpec("MM_IMAGE_LIMIT", "field_mm_image_limit", "multimodal", "int"),
    FieldSpec("__mm_max_image_tokens__", "field_mm_max_image_tokens", "multimodal", "int"),
    FieldSpec("MM_PROCESSOR_KWARGS", "field_mm_processor_kwargs", "multimodal", "text"),
    FieldSpec("MM_LIMIT_JSON", "field_mm_limit_json", "multimodal", "text"),
    FieldSpec("ENFORCE_EAGER", "field_eager", "service", "toggle"),
    FieldSpec("NO_ASYNC_SCHEDULING", "field_no_async", "service", "toggle"),
    FieldSpec("ALLOW_KV_OVERSUBSCRIPTION", "field_allow_kv_oversubscription", "service", "toggle"),
    FieldSpec("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "field_allow_long", "service", "toggle"),
    FieldSpec("COMPILATION_CONFIG_JSON", "field_compilation_config", "service", "text"),
    FieldSpec("ADDITIONAL_CONFIG_JSON", "field_additional_config", "service", "text"),
    FieldSpec("ACTIVATION_STEERING", "field_activation_steering", "steering", "toggle", arch_scope="sm75"),
    FieldSpec("ACTIVATION_STEERING_VECTORS", "field_activation_vectors", "steering", "text", arch_scope="sm75"),
    FieldSpec("ACTIVATION_STEERING_CAPTURE", "field_activation_capture", "steering", "text", arch_scope="sm75"),
    FieldSpec("GGUF_QSA_CPU_GIB", "field_gguf_qsa_cpu", "model", "int", arch_scope="sm75"),
    FieldSpec("GGUF_QSA_GPU_MIB", "field_gguf_qsa_gpu", "model", "int", arch_scope="sm75"),
    FieldSpec("GGUF_EXPERT_CPU_GIB", "field_gguf_expert_cpu", "model", "int", arch_scope="sm75"),
    FieldSpec("GGUF_EXPERT_CACHE_SLOTS", "field_gguf_expert_slots", "model", "int", arch_scope="sm75"),
    FieldSpec("GGUF_FILE", "field_gguf_file", "model", "file", arch_scope="sm75"),
    FieldSpec("GGUF_MM_PROJ", "field_gguf_mm_proj", "model", "file", arch_scope="sm75"),
    FieldSpec("QWEN4_LOOP", "field_qwen4_loop", "model", "toggle", arch_scope="sm75"),
    FieldSpec("QWEN4_LOOP_ADAPTER", "field_qwen4_loop_adapter", "model", "file", arch_scope="sm75"),
    FieldSpec("QWEN4_MOE_TOP_K", "field_qwen4_moe_top_k", "model", "int", arch_scope="sm75"),
    FieldSpec("QWEN4_MOE_NORM_CALIBRATION", "field_qwen4_moe_calibration", "model", "choice", ("none", "token_alpha"), arch_scope="sm75"),
    FieldSpec("START_TIMEOUT", "field_start_timeout", "environment", "int"),
    FieldSpec("SKIP_STARTUP_SMOKE", "field_skip_smoke", "environment", "toggle"),
    FieldSpec("CUDA_DEVICE_ORDER", "field_cuda_order", "environment", "text"),
    FieldSpec("PROFILE_DIR", "field_profile_dir", "system", "dir"),
    FieldSpec("TEMPLATE_DIR", "field_template_dir", "system", "dir"),
)
FIELD_BY_KEY = {spec.key: spec for spec in FIELD_SPECS}


SM75_ONLY_PREFIXES: tuple[str, ...] = (
    "QWEN4_",
    "MUSE_",
    "NEMO_",
    "INKLING_",
    "GGUF_",
    "PREFIX_CACHE_",
    "VLLM_SM75_",
    "VLLM_QWEN4_",
    "VLLM_MUSE_",
    "VLLM_NEMO_",
    "VLLM_INKLING_",
    "VLLM_TURBOQUANT_",
    "VLLM_DFLASH_",
    "VLLM_SWA_",
    "VLLM_ACTIVATION_",
    "VLLM_QWEN_AUDIT_",
    "VLLM_INT8KV_",
)

# Generic fields whose selected values may still be SM75/fork-only.
MAINLINE_ALLOWED_OPTION_VALUES: dict[str, frozenset[str]] = {
    "KV_CACHE_DTYPE": frozenset(
        {"", "auto", "fp16", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"}
    ),
    "SPECULATIVE_METHOD": frozenset({"", "none", "mtp"}),
    "SPECULATIVE_KV_CACHE_DTYPE": frozenset({"", "auto", "float16", "fp8"}),
}
SM75_ONLY_QUANTIZATIONS: frozenset[str] = frozenset(
    {"humming", "fractional_q4", "sm75_wint8", "inkling2"}
)
MAINLINE_OPTION_FALLBACKS: dict[str, str] = {
    "KV_CACHE_DTYPE": "auto",
    "SPECULATIVE_METHOD": "none",
    "SPECULATIVE_KV_CACHE_DTYPE": "auto",
    "QUANTIZATION": "",
}


def is_sm75_only_key(key: str) -> bool:
    spec = FIELD_BY_KEY.get(key)
    if spec is not None:
        return spec.arch_scope == "sm75"
    if key in {
        "VLLM_DFLASH_PREP_SEQ_LENS",
        "DEEPSEEK_MARLIN",
        "PLE_PLACEMENT",
        "DECODE_CONTEXT_PARALLEL_SIZE",
        "VLLM_KV_CACHE_LAYOUT",
        "PREFIX_CACHE_RETENTION_INTERVAL",
        "PREFIX_CACHE_NEXT_TURN_RETENTION",
        "ACTIVATION_STEERING",
        "ACTIVATION_STEERING_VECTORS",
        "ACTIVATION_STEERING_CAPTURE",
        "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
        "VLLM_USE_BREAKABLE_CUDAGRAPH",
        "SPECULATIVE_DRAFT_SAMPLE_METHOD",
        "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
        "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
    }:
        return True
    return key.startswith(SM75_ONLY_PREFIXES)


def field_disabled_for_arch(key: str, arch_mode: str) -> bool:
    return arch_mode == "mainline_compat" and is_sm75_only_key(key)


def option_disabled_for_arch(key: str, value: str, arch_mode: str) -> bool:
    if arch_mode != "mainline_compat":
        return False
    value = str(value or "")
    if not value:
        return False
    if key in SM75_CONFIG_JSON_KEYS:
        if sanitize_compat_additional_config(value) != value:
            return True
        lowered = value.lower()
        if any(token in lowered for token in SM75_CONFIG_JSON_TOKENS):
            return True
    if key == "ATTENTION_BACKEND":
        lowered = value.strip().lower()
        if "flashqla" in lowered or "sm75" in lowered:
            return True
    allowed = MAINLINE_ALLOWED_OPTION_VALUES.get(key)
    if allowed is not None:
        return value not in allowed
    if key == "QUANTIZATION":
        return value.strip().lower() in SM75_ONLY_QUANTIZATIONS
    return False


SM75_CONFIG_JSON_KEYS: frozenset[str] = frozenset(
    {
        "ADDITIONAL_CONFIG_JSON",
        "SPECULATIVE_CONFIG",
        "COMPILATION_CONFIG_JSON",
        "HF_OVERRIDES_JSON",
    }
)
SM75_CONFIG_JSON_TOKENS: tuple[str, ...] = (
    "flashqla_legacy",
    "qwen4_loop_adapter",
    "qwen4_moe",
    "vllm_sm75",
    "sm75_",
    "use_breakable_cudagraph",
)


def sanitize_compat_additional_config(value: str) -> str:
    """Strip SM75/fork-only keys from a launcher JSON config payload."""
    raw = str(value or "")
    if not raw.strip():
        return raw
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    if not isinstance(parsed, (dict, list)):
        return raw

    drop = object()

    def clean(item: Any) -> Any:
        if isinstance(item, dict):
            result: dict[str, Any] = {}
            for key, child in item.items():
                lowered_key = str(key).lower()
                if (
                    lowered_key
                    in {
                        "qwen4_loop_adapter",
                        "qwen4_moe",
                        "use_breakable_cudagraph",
                    }
                    or "sm75" in lowered_key
                ):
                    continue
                if (
                    lowered_key == "gdn_prefill_backend"
                    and str(child).lower() == "flashqla_legacy"
                ):
                    continue
                cleaned_child = clean(child)
                if cleaned_child is not drop:
                    result[key] = cleaned_child
            return result
        if isinstance(item, list):
            return [child for child in (clean(child) for child in item) if child is not drop]
        if isinstance(item, str):
            lowered = item.lower()
            if lowered == "flashqla_legacy" or lowered.startswith("vllm_sm75"):
                return drop
        return item

    cleaned = clean(parsed)
    if cleaned == parsed:
        return raw
    return json.dumps(cleaned, separators=(",", ":")) if cleaned else ""


def effective_value_for_arch(key: str, value: str, arch_mode: str) -> tuple[str, bool]:
    value = str(value or "")
    if field_disabled_for_arch(key, arch_mode):
        return "", True
    if arch_mode == "mainline_compat":
        if key == "SPECULATIVE_CONFIG" and value.strip():
            return "", True
        if key in SM75_CONFIG_JSON_KEYS and value.strip():
            sanitized = sanitize_compat_additional_config(value)
            if sanitized != value:
                return sanitized, True
    if option_disabled_for_arch(key, value, arch_mode):
        return MAINLINE_OPTION_FALLBACKS.get(key, ""), True
    return value, False


MODEL_GATED_PREFIXES: tuple[tuple[str, frozenset[str]], ...] = (
    ("QWEN4_", frozenset({"qwen4_moe", "qwen4"})),
    ("MUSE_", frozenset({"muse_glimmer"})),
    ("NEMO_", frozenset({"nemochonk"})),
    ("INKLING_", frozenset({"inkling2"})),
    ("GGUF_", frozenset({"qwen4", "qwen4_moe", "deepseek_v41"})),
)
MODEL_GATED_KEYS: dict[str, frozenset[str]] = {
    "THINKING_HISTORY": frozenset({
        "qwen4_moe", "muse_glimmer", "qwen35", "qwen35moe", "qwen4", "inkling2", "deepseek_v41",
    }),
    "DECODE_CONTEXT_PARALLEL_SIZE": frozenset({"qwen4_moe"}),
    "QWEN4_QSA_INDEXER_DECODE_WMMA": frozenset({"qwen4_moe"}),
    "VLLM_SM75_PREFER_HUMMING": frozenset({"qwen4_moe", "qwen35", "qwen35moe"}),
    "VLLM_MUSE_W4A8_MERGE_OUTPUT_GATE": frozenset({"muse_glimmer"}),
    "DEEPSEEK_MARLIN": frozenset({"deepseek_v41"}),
}
REASONING_PARSER_FAMILY_DEFAULTS: dict[str, str] = {
    "qwen4_moe": "qwen4",
    "qwen4": "qwen3",
    "qwen35": "qwen3",
    "qwen35moe": "qwen3",
    "muse_glimmer": "muse_glimmer",
    "nemochonk": "mistral",
    "deepseek_v41": "deepseek_v41",
    "inkling2": "inkling",
}
KNOWN_REASONING_PARSERS = frozenset(REASONING_PARSER_FAMILY_DEFAULTS.values())
MODEL_FAMILY_LABELS: dict[str, str] = {
    "qwen4_moe": "Qwen4",
    "qwen4": "Qwen4 / Flash Next",
    "qwen35": "Qwen3.5 / 3.8",
    "qwen35moe": "Qwen3.5 MoE",
    "muse_glimmer": "Muse",
    "nemochonk": "NemoChonk",
    "deepseek_v41": "DeepSeek V4.1",
    "gemma4": "Gemma4",
    "inkling2": "Inkling2",
}


def family_label(family: str) -> str:
    family = (family or "").strip().lower()
    return MODEL_FAMILY_LABELS.get(family, family)


def is_model_specific_key(key: str) -> bool:
    if key in MODEL_GATED_KEYS:
        return True
    return any(key.startswith(prefix) for prefix, _families in MODEL_GATED_PREFIXES)


# Saved generic route values in this scope belong to the active profile. If
# the active profile does not define one of them it is stale state from an
# earlier profile and must be dropped instead of being treated as an explicit
# user override. Model-specific keys are governed by family filtering and
# explicit user tuning; SPECULATIVE_MODEL is intentionally left out because
# many profiles rely on the launcher resolving the draft model from the target
# checkpoint.
PROFILE_STALE_KEYS = tuple(
    k
    for k in PROFILE_RESET_KEYS
    if k not in DERIVED_METADATA_KEYS
    and k != "SPECULATIVE_MODEL"
    and not is_model_specific_key(k)
)


def field_supported_for_family(key: str, family: str) -> bool:
    """Return whether a settings field applies to the selected model family."""
    family = (family or "").strip().lower()
    if key == MM_MAX_IMAGE_TOKENS_KEY:
        return family == "muse_glimmer"
    model_specific = is_model_specific_key(key)
    if not family:
        return not model_specific
    allowed = MODEL_GATED_KEYS.get(key)
    if allowed is not None:
        return family in allowed
    for prefix, families in MODEL_GATED_PREFIXES:
        if key.startswith(prefix):
            return family in families
    return True


def reasoning_parser_is_stale_for_family(value: str, family: str) -> bool:
    """Return whether a saved reasoning parser belongs to another model family.

    The Launcher saves the resolved default parser (for example ``qwen3``)
    into start-manager.state. Without this check, switching a profile to a
    different family would keep forwarding that old parser explicitly and
    override the new family's default (``muse_glimmer`` for Muse), leaving
    reasoning text mixed into chat content.
    """
    value = (value or "").strip()
    family = (family or "").strip().lower()
    if not value or not family:
        return False
    expected = REASONING_PARSER_FAMILY_DEFAULTS.get(family)
    if not expected:
        return False
    return value != expected and value in KNOWN_REASONING_PARSERS


def unsupported_model_keys(keys: Iterable[str], family: str) -> list[str]:
    """Return model-gated keys that do not apply to ``family``."""
    family = (family or "").strip().lower()
    if not family:
        return []
    return [
        key
        for key in keys
        if is_model_specific_key(key) and not field_supported_for_family(key, family)
    ]


def field_options_for_family(key: str, family: str, options: Sequence[str]) -> tuple[str, ...]:
    if key == "DECODE_CONTEXT_PARALLEL_SIZE":
        family = (family or "").strip().lower()
        if family in MODEL_GATED_KEYS["DECODE_CONTEXT_PARALLEL_SIZE"]:
            return ("", "2")
        return ()
    if key == "MAMBA_CACHE_MODE":
        family = (family or "").strip().lower()
        if family and family not in {"qwen4_moe", "muse_glimmer", "inkling2"}:
            return ("", "align")
    return tuple(options)

EXTRA_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "field_mode": "Legacy launch mode preset (MODE, deprecated)",
        "field_safety_diagnostics": "Safety diagnostics (SAFETY_DIAGNOSTICS)",
        "field_graph_policy": "Graph policy (GRAPH_POLICY)",
        "field_live_metrics": "Live metrics (LIVE_METRICS)",
        "field_disable_log_stats": "Disable log stats (DISABLE_LOG_STATS, legacy)",
        "field_qwen4_sm75_tuning": "Qwen4 SM75 tuned kernels (QWEN4_SM75_TUNING)",
        "field_qwen4_hc_sp": "Qwen4 HC-SP (QWEN4_HC_SP)",
        "field_qwen4_wmma_decode_indexer": "Qwen4 WMMA QSA decode indexer (QWEN4_QSA_INDEXER_DECODE_WMMA)",
        "field_qwen4_default_kv_scales": "Qwen4 default calibrated FP8 KV scales (QWEN4_SM75_DEFAULT_KV_SCALES)",
        "field_port": "API port",
        "field_served_name": "Served model name",
        "field_scope": "Service scope",
        "field_model_variant": "Model variant",
        "field_quantization": "Quantization",
        "field_max_model_len": "Max model length",
        "field_gpu_util": "GPU memory utilization",
        "field_max_num_seqs": "Max concurrent sequences",
        "field_max_batched_tokens": "Max batched tokens",
        "field_long_prefill": "Long prefill token threshold",
        "field_activation_steering": "Activation steering",
        "field_activation_vectors": "Steering vectors file / JSON",
        "field_activation_capture": "Steering capture prefix",
        "field_kv_dtype": "KV cache precision",
        "field_kv_mib": "KV cache MiB",
        "field_kv_layout": "KV cache layout",
        "field_decode_ctx_parallel": "Decode context parallel",
        "field_nccl_p2p_level": "NCCL P2P level",
        "field_prefix_cache": "Prefix caching",
        "field_prefix_retention_interval": "Prefix retention interval (tokens)",
        "field_prefix_next_turn": "SWA next-turn prefix retention",
        "field_message_type": "Message type",
        "field_yarn": "YaRN context scaling",
        "field_qwen4_parallel": "Qwen4 parallel layout",
        "field_qwen4_pp_layers": "Qwen4 PP layers (x,y=40)",
        "field_qwen4_loop": "Looped Qwen4",
        "field_qwen4_loop_adapter": "Looped Qwen4 adapter",
        "field_qwen4_moe_top_k": "Qwen4 MoE top-k",
        "field_qwen4_moe_calibration": "Qwen4 MoE calibration",
        "field_muse_parallel": "Muse parallel layout",
        "field_muse_pp_layers": "Muse PP layers (x,y=52)",
        "field_nemo_parallel": "NemoChonk parallel layout",
        "field_nemo_pp_layers": "NemoChonk PP layers (4 counts=40)",
        "field_nemo_kv_gpu_mib": "NemoChonk KV GPU MiB",
        "field_nemo_flashinfer_staging": "FlashInfer KV staging (MiB)",
        "field_muse_int4_flashinfer_staging": "INT4 FlashInfer KV staging (MiB)",
        "field_nemo_indexer_prefill_limit": "SM75 indexer fast prefill (tokens)",
        "field_inkling_prefix_tile": "Inkling prefix prefill tile (tokens)",
        "field_spec_method": "Speculative method",
        "field_spec_tokens": "Speculative tokens",
        "field_spec_sample_method": "Draft sampling method",
        "field_mm_processor_kwargs": "Multimodal processor kwargs",
        "field_chat_template": "Chat template preset",
        "field_reasoning_mode": "Reasoning mode",
        "field_repetition_penalty": "Repetition penalty (0 = off, 1 = 1.05, or >1 to 2)",
        "field_reasoning_parser": "Reasoning parser",
        "field_auto_tool": "Auto tool choice",
        "field_tool_parser": "Tool call parser",
        "field_prompt_details": "Prompt token details",
        "field_start_timeout": "Startup timeout (s)",
        "field_skip_smoke": "Skip startup smoke test",
        "field_eager": "Enforce eager mode",
        "field_no_async": "Disable async scheduling",
        "field_allow_kv_oversubscription": "Allow KV cache oversubscription",
        "field_allow_long": "Allow long max model len",
        "field_disk_kv_dir": "Disk KV cache directory",
        "field_disk_kv_cpu_bytes": "Disk KV CPU staging bytes",
        "field_disk_kv_scope": "Disk KV prefix scope",
        "field_disk_kv_ratio": "Disk KV auto cache ratio (%)",
        "field_disk_kv_min_tokens": "Disk KV auto minimum shared tokens",
    },
    "zh": {
        "field_mode": "旧启动模式预设（MODE，已弃用）",
        "field_safety_diagnostics": "安全诊断（SAFETY_DIAGNOSTICS）",
        "field_graph_policy": "图策略（GRAPH_POLICY）",
        "field_live_metrics": "实时指标（LIVE_METRICS）",
        "field_disable_log_stats": "关闭日志统计（DISABLE_LOG_STATS，旧参数）",
        "field_qwen4_sm75_tuning": "Qwen4 SM75 调优内核（QWEN4_SM75_TUNING）",
        "field_qwen4_hc_sp": "Qwen4 HC-SP（QWEN4_HC_SP）",
        "field_qwen4_wmma_decode_indexer": "Qwen4 WMMA QSA 解码索引器（QWEN4_QSA_INDEXER_DECODE_WMMA）",
        "field_qwen4_default_kv_scales": "Qwen4 默认校准 FP8 KV scale（QWEN4_SM75_DEFAULT_KV_SCALES）",
        "field_port": "API 端口",
        "field_served_name": "对外模型名",
        "field_scope": "服务范围",
        "field_model_variant": "模型变体",
        "field_quantization": "量化方式",
        "field_max_model_len": "最大上下文长度",
        "field_gpu_util": "GPU 显存占用比例",
        "field_max_num_seqs": "最大并发序列数",
        "field_max_batched_tokens": "最大批处理 token 数",
        "field_long_prefill": "长 prefill token 阈值",
        "field_activation_steering": "激活引导（控制向量）",
        "field_activation_vectors": "激活引导向量文件 / JSON",
        "field_activation_capture": "激活引导采集前缀",
        "field_kv_dtype": "KV 缓存精度",
        "field_kv_mib": "KV 缓存 MiB",
        "field_kv_layout": "KV 缓存布局",
        "field_decode_ctx_parallel": "解码上下文并行度",
        "field_nccl_p2p_level": "NCCL P2P 级别",
        "field_prefix_cache": "前缀缓存",
        "field_prefix_retention_interval": "前缀保留检查间隔 (token)",
        "field_prefix_next_turn": "SWA 下一轮前缀保留",
        "field_message_type": "消息类型",
        "field_yarn": "YaRN 上下文扩展",
        "field_qwen4_parallel": "Qwen4 并行布局",
        "field_qwen4_pp_layers": "Qwen4 PP 层切分（合计 40）",
        "field_qwen4_loop": "循环式 Qwen4",
        "field_qwen4_loop_adapter": "循环式 Qwen4 适配器",
        "field_qwen4_moe_top_k": "Qwen4 MoE Top-K",
        "field_qwen4_moe_calibration": "Qwen4 MoE 校准",
        "field_muse_parallel": "Muse 并行布局",
        "field_muse_pp_layers": "Muse PP 层切分（合计 52）",
        "field_nemo_parallel": "NemoChonk 并行布局",
        "field_nemo_pp_layers": "NemoChonk PP 层切分（4 段合计 40）",
        "field_nemo_kv_gpu_mib": "NemoChonk KV 显存 MiB",
        "field_nemo_flashinfer_staging": "FlashInfer KV 暂存 (MiB)",
        "field_muse_int4_flashinfer_staging": "INT4 FlashInfer KV 暂存 (MiB)",
        "field_nemo_indexer_prefill_limit": "SM75 indexer 快速预填充 (token)",
        "field_inkling_prefix_tile": "Inkling 前缀预填充分块 (token)",
        "field_spec_method": "投机解码方式",
        "field_spec_tokens": "投机 token 数",
        "field_spec_sample_method": "草稿采样方式",
        "field_mm_processor_kwargs": "多模态处理器参数",
        "field_chat_template": "对话模板预设",
        "field_reasoning_mode": "推理模式",
        "field_repetition_penalty": "重复惩罚（0 关闭，1 启用 1.05，或输入大于 1 且不超过 2 的值）",
        "field_reasoning_parser": "推理内容解析器",
        "field_auto_tool": "自动工具选择",
        "field_tool_parser": "工具调用解析器",
        "field_prompt_details": "提示词 token 明细",
        "field_start_timeout": "启动超时（秒）",
        "field_skip_smoke": "跳过启动冒烟测试",
        "field_eager": "强制 eager 模式",
        "field_no_async": "禁用异步调度",
        "field_allow_kv_oversubscription": "允许 KV 缓存超售",
        "field_allow_long": "允许超长上下文",
        "field_disk_kv_dir": "磁盘 KV 缓存目录",
        "field_disk_kv_cpu_bytes": "磁盘 KV CPU 暂存字节数",
        "field_disk_kv_scope": "磁盘 KV 前缀范围策略",
        "field_disk_kv_ratio": "磁盘 KV 自动缓存比例 (%)",
        "field_disk_kv_min_tokens": "磁盘 KV 自动共享前缀最小 token",
    },
}

def field_label(lang: str, spec: FieldSpec) -> str:
    if spec.label_key in STRINGS.get(lang, {}):
        return translate(lang, spec.label_key)
    return EXTRA_LABELS.get(lang, EXTRA_LABELS["en"]).get(spec.label_key, spec.key)


# ---------------------------------------------------------------------------
# UI state and Launcher configuration
# ---------------------------------------------------------------------------


MONITOR_INTERVAL_DEFAULT = 0.5
MONITOR_INTERVAL_MIN = 0.1
MONITOR_INTERVAL_MAX = 10.0
MONITOR_INTERVAL_OPTIONS = ("0.25", "0.5", "1", "2", "5")


def normalize_monitor_interval(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = MONITOR_INTERVAL_DEFAULT
    if not math.isfinite(number) or number <= 0:
        number = MONITOR_INTERVAL_DEFAULT
    number = max(MONITOR_INTERVAL_MIN, min(MONITOR_INTERVAL_MAX, number))
    return round(number, 2)


def format_monitor_interval(value: Any) -> str:
    seconds = normalize_monitor_interval(value)
    hz = 1.0 / seconds
    hz_text = f"{hz:.1f}".rstrip("0").rstrip(".") if hz >= 10 else f"{hz:.2f}".rstrip("0").rstrip(".")
    return f"{seconds:g} s ({hz_text} Hz)"


@dataclass
class UiState:
    lang: str = "en"
    theme: str = "dark"
    thought_lines: int = 4
    auto_match_profile: bool = True
    auto_open_chat: bool = True
    update_auto_check: bool = True
    update_channel: str = "stable"
    live_metrics: bool = True
    temperature: float = 0.7
    max_tokens: int = 0
    chat_thinking: str = ""
    monitor_interval: float = MONITOR_INTERVAL_DEFAULT
    recent_target_dirs: list[str] = field(default_factory=list)
    recent_draft_dirs: list[str] = field(default_factory=list)
    path_overrides: dict[str, str] = field(default_factory=dict)
    active_instance: str = "main"
    dp_replica_notice_dismissed: bool = False
    path: Path | None = None
    layout_debug: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "UiState":
        state = cls(path=path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return state
        if not isinstance(data, dict):
            return state
        state.lang = "zh" if str(data.get("lang", "en")).startswith("zh") else "en"
        state.theme = str(data.get("theme", "dark"))
        try:
            state.thought_lines = max(1, min(12, int(data.get("thought_lines", 4))))
        except (TypeError, ValueError):
            state.thought_lines = 4
        state.auto_match_profile = bool(data.get("auto_match_profile", True))
        state.auto_open_chat = bool(data.get("auto_open_chat", True))
        state.update_auto_check = bool(data.get("update_auto_check", True))
        state.update_channel = "dev" if str(data.get("update_channel", "")).strip().lower() == "dev" else "stable"
        state.live_metrics = bool(data.get("live_metrics", True))
        try:
            state.temperature = float(data.get("temperature", 0.7))
        except (TypeError, ValueError):
            state.temperature = 0.7
        try:
            state.max_tokens = max(0, int(data.get("max_tokens", 0)))
        except (TypeError, ValueError):
            state.max_tokens = 0
        state.chat_thinking = str(data.get("chat_thinking", "") or "").strip().lower()
        state.monitor_interval = normalize_monitor_interval(
            data.get("monitor_interval", MONITOR_INTERVAL_DEFAULT)
        )
        if isinstance(data.get("recent_target_dirs"), list):
            state.recent_target_dirs = [str(item) for item in data["recent_target_dirs"]][:12]
        if isinstance(data.get("recent_draft_dirs"), list):
            state.recent_draft_dirs = [str(item) for item in data["recent_draft_dirs"]][:12]
        if isinstance(data.get("paths"), dict):
            state.path_overrides = {
                str(key): str(value)
                for key, value in data["paths"].items()
                if isinstance(key, str) and isinstance(value, str) and value.strip()
            }
        state.active_instance = str(data.get("active_instance", "main")) or "main"
        state.dp_replica_notice_dismissed = bool(data.get("dp_replica_notice_dismissed", False))
        state.layout_debug = data.get("layout_debug") if isinstance(data.get("layout_debug"), dict) else {}
        return state

    def save(self) -> None:
        target = self.path or default_ui_state_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "lang": self.lang,
            "theme": self.theme,
            "thought_lines": self.thought_lines,
            "auto_match_profile": self.auto_match_profile,
            "auto_open_chat": self.auto_open_chat,
            "update_auto_check": self.update_auto_check,
            "update_channel": self.update_channel,
            "live_metrics": self.live_metrics,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_thinking": self.chat_thinking,
            "monitor_interval": self.monitor_interval,
            "recent_target_dirs": self.recent_target_dirs[:12],
            "recent_draft_dirs": self.recent_draft_dirs[:12],
            "paths": {key: value for key, value in sorted(self.path_overrides.items()) if value},
            "active_instance": self.active_instance,
            "dp_replica_notice_dismissed": self.dp_replica_notice_dismissed,
        }
        tmp = target.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            pass


def default_ui_state_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        return Path(base) / "vllm-2080ti" / "launcher-console.json"
    return Path.home() / ".config" / "vllm-2080ti" / "launcher-console.json"


def detect_default_lang() -> str:
    for var in ("LAUNCHER_UI_LANG", "LAUNCHER_LANG", "LC_ALL", "LC_MESSAGES", "LANG"):
        value = os.environ.get(var, "")
        if value:
            lower = value.lower()
            if lower.startswith("zh") or ".utf-8" in lower and "zh" in lower:
                return "zh"
            if lower.startswith(("en", "c", "posix")):
                return "en"
    return "en"


# ---------------------------------------------------------------------------
# Profile guide helpers
# ---------------------------------------------------------------------------

PROFILE_GUIDE_SPEC_ORDER: tuple[str, ...] = ("dflash2", "dspine", "dspark", "mtp")
PROFILE_GUIDE_MAINLINE_SPEC_ORDER: tuple[str, ...] = ("mtp",)
PROFILE_GUIDE_SPEC_DEFAULTS: dict[str, int] = {
    "dflash2": 7,
    "dspine": 7,
    "dspark": 7,
    "mtp": 3,
}
PROFILE_GUIDE_SPEC_METHODS: dict[str, str] = {
    "none": "none",
    "dflash2": "dflash",
    "dspine": "dflash",
    "dspark": "dspark",
    "mtp": "mtp",
}
PROFILE_GUIDE_GPU_UTIL_STEP = 0.02
PROFILE_GUIDE_GPU_UTIL_FLOOR = 0.50
PROFILE_GUIDE_GPU_UTIL_MAX_RETRIES = 5
PROFILE_GUIDE_KV_OPTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "muse_glimmer": (
        ("fp8", "FP8"),
        ("float16", "FP16"),
        ("nvfp4", "NVFP4"),
        ("int4_group32_swa_fp16", "INT4"),
    ),
    "qwen4_moe": (("fp8", "FP8"), ("nvfp4", "NVFP4"), ("float16", "FP16")),
    "qwen4": (("fp8", "FP8"), ("float16", "FP16")),
    "qwen35": (
        ("fp8", "FP8"),
        ("float16", "FP16"),
        ("turboquant_4bit_nc", "TurboQuant 4-bit"),
        ("turboquant_k8v4", "TurboQuant K8V4"),
    ),
    "qwen35moe": (("fp8", "FP8"), ("float16", "FP16")),
    "inkling2": (("fp8", "FP8"), ("float16", "FP16")),
    "nemochonk": (("fp8_ds_mla", "FP8 MLA"), ("nvfp4", "NVFP4"), ("float16", "FP16")),
    "deepseek_v41": (("nvfp4_ds_mla", "NVFP4 MLA"),),
}
_PROFILE_GUIDE_DEFAULT_KV_OPTIONS: tuple[tuple[str, str], ...] = (
    ("fp8", "FP8"),
    ("float16", "FP16"),
    ("nvfp4", "NVFP4"),
)
_PROFILE_GUIDE_KV_TOKENS: dict[str, str] = {
    "float16": "fp16kv",
    "fp16": "fp16kv",
    "fp8": "fp8kv",
    "fp8_ds_mla": "fp8kv",
    "nvfp4": "nvfp4kv",
    "nvfp4_ds_mla": "nvfp4kv",
    "int4_group32_swa_fp16": "int4kv",
    "turboquant_4bit_nc": "tq4nc",
    "turboquant_k8v4": "tqk8v4",
}
_PROFILE_GUIDE_FAMILY_MM_DEFAULTS: dict[str, tuple[str, int]] = {
    "muse_glimmer": ("images_kwargs", 4096),
    "qwen4_moe": ("images_kwargs", 4096),
    "qwen4": ("images_kwargs", 4096),
    "qwen35": ("images_kwargs", 4096),
    "qwen35moe": ("images_kwargs", 4096),
    "nemochonk": ("images_kwargs", 4096),
    "gemma4": ("images_kwargs", 4096),
    "inkling2": ("images_kwargs", 4096),
}
_PROFILE_GUIDE_MULTIMODAL_FAMILIES = frozenset(
    {
        "muse_glimmer",
        "qwen4_moe",
        "qwen4",
        "qwen35",
        "qwen35moe",
        "nemochonk",
        "gemma4",
        "inkling2",
    }
)


def profile_guide_kv_options(
    family: str,
    current: str = "",
    *,
    arch_mode: str = "sm75_native",
) -> list[tuple[str, str]]:
    family = (family or "").strip().lower()
    options = list(
        PROFILE_GUIDE_KV_OPTIONS.get(family, _PROFILE_GUIDE_DEFAULT_KV_OPTIONS)
    )
    if arch_mode == "mainline_compat":
        options = [
            (value, label)
            for value, label in options
            if not option_disabled_for_arch("KV_CACHE_DTYPE", value, arch_mode)
        ]
        if not options:
            options = [("fp8", "FP8"), ("float16", "FP16")]
    current = (current or "").strip()
    if current and all(value != current for value, _label in options):
        if not option_disabled_for_arch("KV_CACHE_DTYPE", current, arch_mode):
            options.insert(0, (current, current))
    return options


def profile_guide_spec_order(arch_mode: str) -> tuple[str, ...]:
    if arch_mode == "mainline_compat":
        return PROFILE_GUIDE_MAINLINE_SPEC_ORDER
    return PROFILE_GUIDE_SPEC_ORDER


def profile_compat_ignored_keys(values: Mapping[str, str]) -> list[str]:
    """Keys a profile still carries that must not take effect in compat mode."""
    ignored: list[str] = []
    for key, raw_value in (values or {}).items():
        value = str(raw_value or "")
        if not value:
            continue
        if field_disabled_for_arch(key, "mainline_compat") or option_disabled_for_arch(
            key, value, "mainline_compat"
        ):
            ignored.append(key)
    return sorted(set(ignored))


def profile_guide_spec_kind_from_values(
    values: dict[str, str] | Mapping[str, str],
    profile: str = "",
) -> str:
    method = str(values.get("SPECULATIVE_METHOD", "") or "").strip().lower()
    tokens = str(values.get("SPECULATIVE_TOKENS", "") or "").strip()
    draft = str(values.get("SPECULATIVE_MODEL", "") or "")
    if method in {"", "none"} or tokens == "0":
        return "none"
    if method == "dflash":
        hint = f"{draft} {profile}".lower()
        if "dspine2" in hint or "dspine" in hint:
            return "dspine"
        return "dflash2"
    if method in {"dspark", "mtp"}:
        return method
    return "none"


def model_supports_multimodal(path: str | Path) -> bool:
    directory = Path(path).expanduser() if path else Path()
    config = read_json_file(directory / "config.json") if directory.is_dir() else {}
    text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    if isinstance(config.get("vision_config"), dict) and config["vision_config"]:
        return True
    if isinstance(text_cfg.get("vision_config"), dict) and text_cfg["vision_config"]:
        return True
    if config.get("image_token_id") is not None or config.get("vision_start_token_id") is not None:
        return True
    arch = config.get("architectures")
    if isinstance(arch, list):
        for item in arch:
            name = str(item)
            if "VL" in name or "ConditionalGeneration" in name or "Vision" in name:
                return True
    processor = read_json_file(directory / "processor_config.json") if directory.is_dir() else {}
    if isinstance(processor.get("image_processor"), dict) and processor["image_processor"]:
        return True
    return False


def profile_guide_mm_defaults(path: str | Path, family: str = "") -> dict[str, Any]:
    directory = Path(path).expanduser() if path else Path()
    family = (family or "").strip().lower()
    config_present = directory.is_dir() and (directory / "config.json").is_file()
    config = read_json_file(directory / "config.json") if directory.is_dir() else {}
    processor = read_json_file(directory / "processor_config.json") if directory.is_dir() else {}
    preprocessor = read_json_file(directory / "preprocessor_config.json") if directory.is_dir() else {}
    supported = model_supports_multimodal(directory) or (
        not config_present and family in _PROFILE_GUIDE_MULTIMODAL_FAMILIES
    )
    image_processor = processor.get("image_processor") if isinstance(processor.get("image_processor"), dict) else {}
    max_tokens = image_processor.get("max_image_tokens")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, float)) or int(max_tokens) <= 0:
        max_tokens = None
    else:
        max_tokens = int(max_tokens)
    mode = ""
    pixels_per_token = 0
    default_shortest = 0
    if max_tokens is not None:
        mode = "images_kwargs"
    else:
        size = preprocessor.get("size") if isinstance(preprocessor.get("size"), dict) else {}
        try:
            longest = int(size.get("longest_edge") or 0)
            shortest = int(size.get("shortest_edge") or 0)
            patch = int(preprocessor.get("patch_size") or 0)
            merge = int(preprocessor.get("merge_size") or 0)
        except (TypeError, ValueError):
            longest = shortest = patch = merge = 0
        if longest > 0 and patch > 0 and merge > 0:
            pixels_per_token = (patch * merge) * (patch * merge)
            max_tokens = max(1, longest // pixels_per_token)
            default_shortest = shortest
            mode = "size"
    if mode == "" and family in _PROFILE_GUIDE_FAMILY_MM_DEFAULTS:
        mode, fallback_tokens = _PROFILE_GUIDE_FAMILY_MM_DEFAULTS[family]
        if max_tokens is None:
            max_tokens = fallback_tokens
    if not supported:
        return {"supported": False, "mode": "", "max_tokens": None, "pixels_per_token": 0, "default_shortest_edge": 0}
    if mode == "":
        mode = "images_kwargs"
    if max_tokens is None:
        max_tokens = 4096
    return {
        "supported": True,
        "mode": mode,
        "max_tokens": int(max_tokens),
        "pixels_per_token": int(pixels_per_token),
        "default_shortest_edge": int(default_shortest),
    }


def apply_profile_guide_mm_tokens(
    processor_kwargs: str,
    defaults: Mapping[str, Any],
    tokens: str,
) -> str:
    try:
        token_count = int(str(tokens).strip())
    except (TypeError, ValueError):
        return processor_kwargs
    if token_count <= 0:
        return processor_kwargs
    mode = str(defaults.get("mode") or "")
    if mode == "images_kwargs":
        return set_mm_max_image_tokens(processor_kwargs, str(token_count))
    if mode != "size":
        return processor_kwargs
    pixels_per_token = int(defaults.get("pixels_per_token") or 0)
    if pixels_per_token <= 0:
        return processor_kwargs
    text = str(processor_kwargs or "").strip()
    try:
        payload = json.loads(text) if text else {}
    except (TypeError, ValueError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    size = payload.get("size") if isinstance(payload.get("size"), dict) else {}
    longest = token_count * pixels_per_token
    shortest = size.get("shortest_edge")
    try:
        shortest_int = int(shortest) if shortest is not None else 0
    except (TypeError, ValueError):
        shortest_int = 0
    if shortest_int <= 0:
        shortest_int = int(defaults.get("default_shortest_edge") or 0)
    if shortest_int <= 0 or shortest_int > longest:
        shortest_int = longest
    payload["size"] = {"shortest_edge": shortest_int, "longest_edge": longest}
    return json.dumps(payload, separators=(",", ":"))


def find_profile_guide_draft_model(target_dir: str | Path, spec_kind: str, current: str = "") -> str:
    current_text = str(current or "").strip()
    if current_text:
        candidate = Path(current_text).expanduser()
        if candidate.is_dir():
            return str(candidate)
        if "/" in current_text or current_text.startswith((".", "~")):
            return current_text
    target = Path(str(target_dir or "")).expanduser()
    if not target.is_dir():
        return ""
    kind = (spec_kind or "").lower()
    tokens_by_kind = {
        "dflash2": ("dflash2",),
        "dspine": ("dspine2", "dspine"),
        "dspark": ("dspark",),
    }
    tokens = tokens_by_kind.get(kind, ())
    if not tokens:
        return ""
    parent = target.parent
    candidates: list[tuple[int, str, Path]] = []
    target_tokens = _profile_guide_name_tokens(target.name)
    try:
        children = list(parent.iterdir())
    except OSError:
        return ""
    for child in children:
        if child == target or not child.is_dir():
            continue
        lower = child.name.lower()
        kind_score = 0
        for index, token in enumerate(tokens):
            if token in lower:
                kind_score = max(kind_score, 30 - index * 5)
        if not kind_score:
            continue
        child_tokens = _profile_guide_name_tokens(child.name)
        overlap = len(set(target_tokens) & set(child_tokens))
        same_family = bool(target_tokens and child_tokens and target_tokens[0] == child_tokens[0])
        score = kind_score + overlap * 20 + (10 if same_family else 0)
        candidates.append((-score, child.name.casefold(), child))
    if candidates:
        candidates.sort()
        return str(candidates[0][2])
    return ""


def _profile_guide_name_tokens(name: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", str(name or "").casefold()) if token]


def profile_guide_infer_variant(path: str | Path, quantization: str = "") -> str:
    quant = str(quantization or "").strip().lower()
    if quant in {"fp8", "nvfp4"}:
        return quant
    tokens = set(_profile_guide_name_tokens(Path(str(path or "")).name))
    if tokens & {"nvfp4", "mxfp4"}:
        return "nvfp4"
    if tokens & {"fp8"}:
        return "fp8"
    if tokens & {"int4", "w4a16", "w4a8", "awq", "gptq"}:
        return "int4"
    if tokens & {"int8", "w8a8"}:
        return "int8"
    if tokens & {"gguf"}:
        return "gguf"
    return ""


def conservative_kv_tokens(total_tokens: int) -> int:
    try:
        total = int(total_tokens)
    except (TypeError, ValueError):
        return 0
    if total <= 0:
        return 0
    if total >= 10000:
        return (total // 10000) * 10000
    if total >= 1000:
        return (total // 1000) * 1000
    return total


def profile_guide_retry_config(
    concurrency: int,
    context: int,
    total_kv_tokens: int,
    mode: str,
) -> dict[str, int] | None:
    try:
        concurrency = int(concurrency)
        context = int(context)
        total_kv_tokens = int(total_kv_tokens)
    except (TypeError, ValueError):
        return None
    if concurrency < 1 or context < 1 or total_kv_tokens < 1:
        return None
    available = conservative_kv_tokens(total_kv_tokens)
    if available < 1:
        return None
    mode = (mode or "").strip().lower()
    if mode == "concurrency":
        new_concurrency = concurrency
        new_context = available // new_concurrency
        if new_context >= 1000:
            new_context = (new_context // 1000) * 1000
        if new_context < 1 or new_context >= context:
            return None
        return {"MAX_NUM_SEQS": new_concurrency, "MAX_MODEL_LEN": int(new_context)}
    if mode == "context":
        new_context = context
        new_concurrency = available // new_context
        if new_concurrency >= concurrency:
            return None
        if new_concurrency < 1:
            new_concurrency = 1
            new_context = available
            if new_context >= 1000:
                new_context = (new_context // 1000) * 1000
        if new_context < 1:
            return None
        if new_concurrency == concurrency and new_context == context:
            return None
        return {"MAX_NUM_SEQS": int(new_concurrency), "MAX_MODEL_LEN": int(new_context)}
    return None


def profile_guide_lower_gpu_util(
    current: str | float,
    *,
    step: float = PROFILE_GUIDE_GPU_UTIL_STEP,
    floor: float = PROFILE_GUIDE_GPU_UTIL_FLOOR,
) -> str | None:
    try:
        value = float(current)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        return None
    if value <= floor + 1e-9:
        return None
    lowered = max(floor, round(value - step, 6))
    if lowered >= value - 1e-9:
        return None
    text = f"{lowered:.6f}".rstrip("0").rstrip(".")
    return text or None


def profile_guide_failure_kind(lines: Sequence[str] | str) -> str:
    text = lines if isinstance(lines, str) else "\n".join(str(line) for line in lines)
    lower = text.casefold()
    if "gpu kv tokens:" in lower or "configured concurrency cannot be admitted" in lower:
        return "kv"
    oom_markers = (
        "cuda out of memory",
        "outofmemoryerror",
        "tried to allocate",
        "memory allocation failed with oom",
    )
    if any(marker in lower for marker in oom_markers):
        return "oom"
    if parse_kv_capacity_tokens(lines) is not None:
        return "kv"
    return ""


def parse_kv_capacity_tokens(lines: Sequence[str] | str) -> int | None:
    text = lines if isinstance(lines, str) else "\n".join(str(line) for line in lines)
    patterns = (
        r"GPU KV tokens:\s*([0-9][0-9,]*)",
        r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens",
        r"estimated maximum model length is\s*([0-9][0-9,]*)",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            try:
                return int(matches[-1].replace(",", ""))
            except ValueError:
                continue
    return None


def profile_guide_default_name(
    values: Mapping[str, str] | dict[str, str],
    spec_kind: str,
) -> str:
    kind = (spec_kind or "none").strip().lower()
    if kind == "none":
        decoder = "nomtp"
    elif kind == "dflash2":
        decoder = "dflash2"
    elif kind == "dspine":
        decoder = "dspine2"
    elif kind in {"dspark", "mtp"}:
        tokens = str(values.get("SPECULATIVE_TOKENS", "") or "")
        if not tokens.isdigit() or int(tokens) <= 0:
            tokens = str(PROFILE_GUIDE_SPEC_DEFAULTS.get(kind, 1))
        decoder = f"{kind}{tokens}"
    else:
        decoder = re.sub(r"[^A-Za-z0-9_.-]+", "-", kind).strip("-") or "nomtp"
    kv = str(values.get("KV_CACHE_DTYPE", "") or "").strip().lower()
    kv_token = _PROFILE_GUIDE_KV_TOKENS.get(kv, re.sub(r"[^a-z0-9]+", "", kv) or "kv")
    try:
        concurrency = max(1, int(str(values.get("MAX_NUM_SEQS", "1") or "1")))
    except (TypeError, ValueError):
        concurrency = 1
    try:
        context = max(1, int(str(values.get("MAX_MODEL_LEN", "1") or "1")) // 1000)
    except (TypeError, ValueError):
        context = 1
    message = "text-image" if str(values.get("MESSAGE_TYPE", "") or "") == "text+image" else "text-only"
    raw = f"{decoder}-{kv_token}-{concurrency}x{context}K-{message}.env"
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-")


class LauncherConfig:
    """Editable view of Launcher state + profile values."""

    def __init__(
        self,
        root: Path,
        log_dir: Path,
        state_file: Path,
        profile_dir: Path,
        template_dir: Path,
        ui_state: UiState,
    ):
        self.root = root
        self.log_dir = log_dir
        self.state_file = state_file
        self.profile_dir = profile_dir
        self.template_dir = template_dir
        self.ui_state = ui_state
        self.values: dict[str, str] = {}
        self.base: dict[str, str] = {}
        self.explicit: set[str] = set()
        self.profile: str = ""
        self.profile_file: str = ""
        self.legacy_mode: str = ""
        self.state_raw: dict[str, str] = {}
        self.state_order: list[str] = []
        self.profiles: list[ProfileInfo] = []
        self._launcher_text: str | None = None
        self._known_keys: set[str] | None = None
        self.reload()

    def reload(self) -> None:
        self.state_raw = {}
        if self.state_file.is_file():
            try:
                text = self.state_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            self.state_raw = parse_shell_state(text)
            # Migrate the first Qwen4-only history key to the shared setting.
            if "THINKING_HISTORY" not in self.state_raw and "QWEN4_THINKING_HISTORY" in self.state_raw:
                self.state_raw["THINKING_HISTORY"] = self.state_raw["QWEN4_THINKING_HISTORY"]
            self.state_raw.pop("QWEN4_THINKING_HISTORY", None)
            self.state_order = [
                line.split("=", 1)[0].strip()
                for line in text.split("\n")
                if "=" in line
                and not line.lstrip().startswith("#")
                and line.split("=", 1)[0].strip() not in ENGINE_INTERNAL_KEYS
            ]
            for key in ENGINE_INTERNAL_KEYS:
                self.state_raw.pop(key, None)
        self.values = dict(self.state_raw)
        # Profile pointers and launcher-owned paths live on dedicated attributes;
        # keeping stale copies in values made save_state overwrite the active
        # profile with the previous state's PROFILE value.
        for key in ("PROFILE", "PROFILE_FILE", "launcher_state_version"):
            self.values.pop(key, None)
        # Legacy MODE is a compatibility preset. Load it as the preset source
        # (kept on the config for display/launch) and fill only axes that were
        # not supplied explicitly in the state/profile.
        self.legacy_mode = normalize_legacy_mode(self.values.get("MODE"))
        if self.legacy_mode:
            for key, preset_value in LEGACY_MODE_PRESETS[self.legacy_mode].items():
                if not str(self.values.get(key, "")).strip():
                    self.values[key] = preset_value
        self.values.pop("MODE", None)
        for key, default_value in RUNTIME_POLICY_DEFAULTS.items():
            if not str(self.values.get(key, "")).strip():
                self.values[key] = default_value
        self.values.setdefault("PORT", "8000")
        self.values.setdefault("SERVICE_SCOPE", "local")
        self.values["FORCE_SM75_FEATURES"] = (
            "1" if str(self.values.get("FORCE_SM75_FEATURES", "")).strip() == "1" else "0"
        )
        # LIVE_METRICS is the canonical live-metrics axis (default 1 == on).
        # The legacy DISABLE_LOG_STATS=0|1 is read only when LIVE_METRICS is
        # not present, and is migrated out of the state.
        legacy_log_stats = str(self.values.pop("DISABLE_LOG_STATS", "")).strip()
        if legacy_log_stats in {"0", "1"} and not self.state_raw.get("LIVE_METRICS"):
            self.values["LIVE_METRICS"] = "0" if legacy_log_stats == "1" else "1"
        self.values["LIVE_METRICS"] = "1" if str(self.values.get("LIVE_METRICS", "1")).strip() not in {"0", "1"} else str(self.values["LIVE_METRICS"]).strip()
        self.values.setdefault("START_TIMEOUT", "900")
        self.values["PROFILE_DIR"] = str(self.profile_dir)
        self.values["TEMPLATE_DIR"] = str(self.template_dir)
        self.profile = self.state_raw.get("PROFILE", "")
        self.profile_file = self.state_raw.get("PROFILE_FILE", "")
        self.base = {}
        if self.profile:
            resolved_profile = resolve_legacy_profile(self.profile, self.profile_dir)
            candidate = self.profile_dir / resolved_profile
            if candidate.is_file():
                self.profile = resolved_profile
                self.base = read_env_profile(candidate)
            elif self.profile_file:
                resolved_file = resolve_legacy_profile_file(self.profile_file)
                if Path(resolved_file).is_file():
                    self.profile_file = resolved_file
                    self.base = read_env_profile(Path(resolved_file))
        detected_metadata = self._checkpoint_metadata()
        if detected_metadata:
            for key in DERIVED_METADATA_KEYS:
                detected = detected_metadata.get(key, "")
                current = str(self.values.get(key, ""))
                base_value = str(self.base.get(key, ""))
                if not current or current == base_value:
                    self.values[key] = detected
        family = self.effective_family()
        if not family:
            family = str(self.base.get("MODEL_FAMILY", "")).strip().lower()
        if family:
            self._drop_unsupported_model_keys(family)
        self._normalize_qwen4_wmma_dependency(family=family)
        self._purge_stale_profile_state()
        self.explicit = set()
        for key, value in self.values.items():
            if key in PROFILE_KEYS:
                if self.base.get(key) != value:
                    if (
                        key in DERIVED_METADATA_KEYS
                        and value == detected_metadata.get(key, "")
                    ):
                        # Saved state carries derived checkpoint metadata.
                        # Do not treat it as a user override when rebuilding
                        # the explicit set after a restart.
                        continue
                    self.explicit.add(key)
            elif (
                key not in PATH_KEYS
                and key not in META_KEYS
                and key not in {"launcher_state_version", "MODEL_FAMILY"}
                and re.match(r"^[A-Z][A-Z0-9_]*$", key)
            ):
                # Non-profile settings (including keys added by newer Launcher
                # revisions) are console-managed and forwarded to launch.
                self.explicit.add(key)
        # Live metrics (LIVE_METRICS=1 by default) is the canonical axis; the
        # console toggle mirrors it.
        self.ui_state.live_metrics = self.values.get("LIVE_METRICS", "1") != "0"
        # Migrate the legacy DISABLE_CUSTOM_ALL_REDUCE boolean to the single
        # CUSTOM_ALL_REDUCE_MODE setting; launcher.sh rejects specifying both.
        legacy_reduce = self.values.get("DISABLE_CUSTOM_ALL_REDUCE", "").strip()
        if legacy_reduce:
            mode = self.values.get("CUSTOM_ALL_REDUCE_MODE", "").strip()
            if not mode and legacy_reduce.lower() not in {"0", "false", "no", "off"}:
                self.values["CUSTOM_ALL_REDUCE_MODE"] = "off"
                self.explicit.add("CUSTOM_ALL_REDUCE_MODE")
            self.values.pop("DISABLE_CUSTOM_ALL_REDUCE", None)
            self.explicit.discard("DISABLE_CUSTOM_ALL_REDUCE")
            self.state_raw.pop("DISABLE_CUSTOM_ALL_REDUCE", None)
        # Migrate the legacy inverse prefix-cache flag to the single canonical
        # ENABLE_PREFIX_CACHING toggle so the UI never exposes two conflicting
        # controls.
        legacy_prefix = self.values.get("DISABLE_PREFIX_CACHING", "").strip()
        if legacy_prefix:
            prefix_disabled = legacy_prefix.lower() not in {"0", "false", "no", "off"}
            if prefix_disabled or not self.values.get("ENABLE_PREFIX_CACHING", "").strip():
                self.values["ENABLE_PREFIX_CACHING"] = "0" if prefix_disabled else "1"
            self.explicit.add("ENABLE_PREFIX_CACHING")
            self.values.pop("DISABLE_PREFIX_CACHING", None)
            self.explicit.discard("DISABLE_PREFIX_CACHING")
            self.state_raw.pop("DISABLE_PREFIX_CACHING", None)
        base_prefix = self.base.get("DISABLE_PREFIX_CACHING", "").strip()
        if base_prefix and not self.values.get("ENABLE_PREFIX_CACHING", "").strip():
            if base_prefix.lower() not in {"0", "false", "no", "off"}:
                self.values["ENABLE_PREFIX_CACHING"] = "0"
                self.explicit.add("ENABLE_PREFIX_CACHING")
        self.scan_profiles()

    def scan_profiles(self) -> None:
        self.profiles = scan_profiles(self.profile_dir)

    def _checkpoint_metadata(self) -> dict[str, str]:
        model_dir = self.values.get("MODEL_DIR", "")
        if not model_dir or not Path(model_dir).is_dir():
            return {}
        if not model_metadata.has_checkpoint_metadata(model_dir):
            return {}
        family = detect_model_family(model_dir)
        quant = detect_quantization(model_dir, family)
        variant = detect_variant(model_dir, family, quant)
        return {
            "MODEL_FAMILY": family,
            "MODEL_VARIANT": variant,
            "QUANTIZATION": quant,
        }

    def get(self, key: str, default: str = "") -> str:
        value = self.values.get(key)
        if key == "THINKING_HISTORY" and not value:
            # Display the family default without persisting an explicit override.
            return "off" if self.effective_family() in {"qwen4_moe", "muse_glimmer"} else "native"
        if value is None:
            return default
        return str(value)

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(float(self.get(key, str(default)) or default))
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.get(key, str(default)) or default)
        except (TypeError, ValueError):
            return default

    def is_on(self, key: str, default: bool = False) -> bool:
        value = self.get(key, "")
        if value == "":
            return default
        return value.lower() not in {"0", "false", "no", "off"}

    def _drop_unsupported_model_keys(self, family: str) -> None:
        """Remove settings belonging to a previously selected model family."""
        keys = set(self.values) | set(self.explicit) | set(self.base) | set(self.state_raw)
        for key in unsupported_model_keys(keys, family):
            self.values.pop(key, None)
            self.explicit.discard(key)
            self.base.pop(key, None)
            self.state_raw.pop(key, None)
        self._drop_stale_reasoning_parser(family)

    def _drop_stale_reasoning_parser(self, family: str) -> None:
        # Profiles are the source of truth when they define a parser. Otherwise
        # discard parsers resolved for another family so launcher.sh can pick
        # the correct family default.
        if "REASONING_PARSER" in self.base:
            return
        if not reasoning_parser_is_stale_for_family(
            self.values.get("REASONING_PARSER", ""), family
        ):
            return
        self.values.pop("REASONING_PARSER", None)
        self.explicit.discard("REASONING_PARSER")
        self.state_raw.pop("REASONING_PARSER", None)

    def _purge_stale_profile_state(self) -> None:
        """Drop saved route values that the active profile does not define."""
        if not self.base:
            return
        for key in PROFILE_STALE_KEYS:
            if key in self.base:
                continue
            self.values.pop(key, None)
            self.explicit.discard(key)
            self.state_raw.pop(key, None)

    def _normalize_qwen4_wmma_dependency(
        self, changed_key: str = "", *, mark_explicit: bool = False, family: str = ""
    ) -> None:
        """Keep the Qwen4 WMMA decode indexer coupled to Qwen4 SM75 tuning."""
        family = (family or self.effective_family()).strip().lower()
        if not family:
            family = str(self.base.get("MODEL_FAMILY", "")).strip().lower()
        if family != "qwen4_moe":
            return
        tuning = str(self.values.get("QWEN4_SM75_TUNING", "auto")).strip() or "auto"
        wmma = str(self.values.get("QWEN4_QSA_INDEXER_DECODE_WMMA", "0")).strip() or "0"

        def set_value(key: str, value: str) -> None:
            self.values[key] = value
            if mark_explicit:
                self.explicit.add(key)

        if changed_key == "QWEN4_QSA_INDEXER_DECODE_WMMA" and wmma == "1":
            if tuning != "1":
                set_value("QWEN4_SM75_TUNING", "1")
            return
        if changed_key == "QWEN4_SM75_TUNING":
            if tuning == "0":
                if wmma == "1":
                    set_value("QWEN4_QSA_INDEXER_DECODE_WMMA", "0")
            elif wmma == "1" and tuning != "1":
                set_value("QWEN4_SM75_TUNING", "1")
            return
        if wmma == "1":
            if tuning == "0":
                set_value("QWEN4_QSA_INDEXER_DECODE_WMMA", "0")
            elif tuning == "auto":
                set_value("QWEN4_SM75_TUNING", "1")

    def set(self, key: str, value: str, *, explicit: bool = True) -> None:
        self.values[key] = value
        if explicit:
            self.explicit.add(key)
        if key == "MODEL_FAMILY" and value:
            self._drop_unsupported_model_keys(value)
        if key == "KV_DISK_CACHE_DIR":
            if value:
                defaults = {
                    "KV_DISK_CPU_BYTES": DEFAULT_KV_DISK_CPU_BYTES,
                    "KV_DISK_CACHE_SCOPE": DEFAULT_KV_DISK_SCOPE,
                    "KV_DISK_CACHE_RATIO": DEFAULT_KV_DISK_RATIO,
                    "KV_DISK_CACHE_MIN_TOKENS": DEFAULT_KV_DISK_MIN_TOKENS,
                }
                for default_key, default_value in defaults.items():
                    if not self.get(default_key, "").strip():
                        self.values[default_key] = default_value
            else:
                for default_key in DEFAULT_KV_DISK_CACHE_KEYS:
                    self.values.pop(default_key, None)
                    self.explicit.discard(default_key)
        if key == "LIVE_METRICS":
            if str(value).strip() not in {"0", "1"}:
                self.values[key] = "1"
            self.ui_state.live_metrics = str(self.values.get(key, "1")) != "0"
        if key == "MODE":
            # MODE is a deprecated compatibility preset; never keep it as an
            # explicit axis or forward --mode. Fill only axes still unset.
            preset = LEGACY_MODE_PRESETS.get(normalize_legacy_mode(value))
            self.values.pop("MODE", None)
            self.explicit.discard("MODE")
            if preset:
                self.legacy_mode = normalize_legacy_mode(value)
                for axis, axis_value in preset.items():
                    if not str(self.values.get(axis, "")).strip():
                        self.values[axis] = axis_value
            else:
                self.values.pop(key, None)
                self.explicit.discard(key)
        if key == "PROFILE_DIR":
            self.profile_dir = Path(value).expanduser() if value else self.profile_dir
            self.scan_profiles()
        if key == "TEMPLATE_DIR":
            self.template_dir = Path(value).expanduser() if value else self.template_dir
        if key in {
            "MODEL_FAMILY",
            "MODE",
            "QWEN4_SM75_TUNING",
            "QWEN4_QSA_INDEXER_DECODE_WMMA",
        }:
            changed = (
                key
                if key in {"QWEN4_SM75_TUNING", "QWEN4_QSA_INDEXER_DECODE_WMMA"}
                else ""
            )
            self._normalize_qwen4_wmma_dependency(changed, mark_explicit=True)

    def launcher_text(self) -> str:
        if self._launcher_text is None:
            launcher = self.root / "launcher.sh"
            try:
                self._launcher_text = launcher.read_text(encoding="utf-8", errors="replace")
            except OSError:
                self._launcher_text = ""
        return self._launcher_text

    def supports_dp(self) -> bool:
        text = self.launcher_text()
        return "DP_SIZE" in text and "select_dp_layout" in text

    def known_keys(self) -> set[str]:
        if self._known_keys is None:
            keys = set(PROFILE_KEYS) | set(EXTRA_CONFIG_KEYS) | set(FIELD_BY_KEY) | set(self.values)
            keys.update(self.state_raw.keys())
            self._known_keys = {key for key in keys if re.match(r"^[A-Z][A-Z0-9_]*$", key)}
        return self._known_keys

    def current_profile_info(self) -> ProfileInfo | None:
        if not self.profile:
            return None
        for item in self.profiles:
            if item.relative == self.profile:
                return item
        if self.profile_file:
            path = Path(self.profile_file)
            if path.is_file():
                values = read_env_profile(path)
                hints = model_metadata.profile_path_metadata_hints(self.profile)
                return ProfileInfo(
                    path=path,
                    relative=self.profile,
                    values=values,
                    family=values.get("MODEL_FAMILY", "") or hints["MODEL_FAMILY"],
                    variant=values.get("MODEL_VARIANT", "") or hints["MODEL_VARIANT"],
                    quant=values.get("QUANTIZATION", "") or hints["QUANTIZATION"],
                    kv_dtype=values.get("KV_CACHE_DTYPE", ""),
                    max_model_len=values.get("MAX_MODEL_LEN", ""),
                    max_num_seqs=values.get("MAX_NUM_SEQS", ""),
                    speculative=values.get("SPECULATIVE_METHOD", ""),
                    message_type=values.get("MESSAGE_TYPE", ""),
                    topology_hint=_profile_topology_hint(self.profile),
                )
        return None

    def recommended_profiles(self, gpu_count: int = 0) -> list[ProfileInfo]:
        family = self.get("MODEL_FAMILY", "")
        quant = self.get("QUANTIZATION", "")
        if not family:
            model_dir = self.get("MODEL_DIR", "")
            if model_dir and Path(model_dir).is_dir():
                family = detect_model_family(model_dir)
                quant = quant or detect_quantization(model_dir, family)
        ranked = ranked_profiles(self.profiles, family, quant, gpu_count)
        matching = [item for item in ranked if item.score > 0]
        return matching or ranked

    def apply_profile(self, info: ProfileInfo) -> None:
        # Remove keys contributed by the previous profile unless explicitly edited.
        for key, value in self.base.items():
            if key in self.explicit:
                continue
            if self.values.get(key) == value:
                self.values.pop(key, None)
        model_dir = self.get("MODEL_DIR", "")
        actual_family = ""
        actual_quant = ""
        actual_variant = ""
        checkpoint_metadata = False
        if model_dir and Path(model_dir).is_dir():
            checkpoint_metadata = model_metadata.has_checkpoint_metadata(model_dir)
            if checkpoint_metadata:
                actual_family = detect_model_family(model_dir)
                actual_quant = detect_quantization(model_dir, actual_family)
                actual_variant = detect_variant(model_dir, actual_family, actual_quant)
        applied_keys: set[str] = set()
        for key, value in info.values.items():
            if key in META_KEYS or key.startswith("LAST_"):
                continue
            if key in {"MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"} and checkpoint_metadata:
                # The selected checkpoint owns its derived metadata; legacy
                # profile labels must not replace it.
                continue
            if key == "MODEL_FAMILY" and actual_family:
                continue
            if key == "MODEL_VARIANT" and (actual_variant or actual_quant):
                continue
            if key == "QUANTIZATION" and actual_quant:
                continue
            self.values[key] = value
            applied_keys.add(key)
            self.explicit.discard(key)
        # Legacy profile MODE is loaded as a compatibility preset: fill axes
        # the profile did not set itself.
        profile_mode = normalize_legacy_mode(info.values.get("MODE", ""))
        if profile_mode:
            for key, preset_value in LEGACY_MODE_PRESETS[profile_mode].items():
                if not str(info.values.get(key, "")).strip() and key not in self.explicit:
                    self.values[key] = preset_value
        # Profiles without metadata fall back to their path-derived reference
        # metadata only when the selected checkpoint cannot provide it.
        for key, fallback in (
            ("MODEL_FAMILY", info.family),
            ("MODEL_VARIANT", info.variant),
            ("QUANTIZATION", info.quant),
        ):
            if not fallback:
                continue
            if key in applied_keys or key in META_KEYS:
                continue
            if checkpoint_metadata:
                continue
            if key == "MODEL_FAMILY" and actual_family:
                continue
            if key == "MODEL_VARIANT" and (actual_variant or actual_quant):
                continue
            if key == "QUANTIZATION" and actual_quant:
                continue
            if key in self.explicit:
                continue
            self.values[key] = fallback
            applied_keys.add(key)
        self.base = {
            key: value
            for key, value in info.values.items()
            if key not in META_KEYS and not key.startswith("LAST_") and key in applied_keys
        }
        self._purge_stale_profile_state()
        for key in ("MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"):
            if key in applied_keys and key not in self.base:
                self.base[key] = self.values.get(key, "")
        for key in RUNTIME_POLICY_KEYS:
            if key in self.values and key not in self.base:
                self.base[key] = self.values[key]
        self.profile = info.relative
        self.profile_file = ""
        family = (self.values.get("MODEL_FAMILY", "") or "").strip().lower()
        if not family:
            model_dir = self.get("MODEL_DIR", "")
            if model_dir and Path(model_dir).is_dir():
                family = detect_model_family(model_dir)
        if family:
            self._drop_unsupported_model_keys(family)
        self._normalize_qwen4_wmma_dependency()
        for key in ("QWEN4_SM75_TUNING", "QWEN4_QSA_INDEXER_DECODE_WMMA"):
            if key in self.values:
                self.base[key] = self.values[key]
        self.save_state()

    def clear_profile(self) -> None:
        family = self.effective_family()
        for key, value in self.base.items():
            if key in self.explicit:
                continue
            if self.values.get(key) == value:
                self.values.pop(key, None)
        self.base = {}
        self.profile = ""
        self.profile_file = ""
        if family:
            self._drop_unsupported_model_keys(family)
        self.save_state()

    def set_model(self, path: str, *, draft: bool = False) -> None:
        directory = Path(path).expanduser()
        if draft:
            self.set("SPECULATIVE_MODEL", str(directory))
            self.note_recent("draft", str(directory))
            self.save_state()
            return
        text = str(directory)
        self.set("MODEL_DIR", text)
        self.set("SERVED_NAME", directory.name or "vllm")
        family = detect_model_family(directory)
        quant = detect_quantization(directory, family)
        self.explicit.discard("MODEL_FAMILY")
        self.set("MODEL_FAMILY", family, explicit=False)
        preserve_explicit_humming = (
            self.get("QUANTIZATION") == "humming"
            and "QUANTIZATION" in self.explicit
        )
        if preserve_explicit_humming:
            pass
        else:
            self.explicit.discard("QUANTIZATION")
            if quant:
                self.set("QUANTIZATION", quant, explicit=False)
            elif "QUANTIZATION" in self.values or "QUANTIZATION" in self.base:
                # The new model has no safely mapped quantization (for example
                # modelopt MXFP8). Keep an empty non-explicit value so a stale
                # previous model/profile value cannot force the wrong quantizer.
                self.set("QUANTIZATION", "", explicit=False)
        self.explicit.discard("MODEL_VARIANT")
        self.set(
            "MODEL_VARIANT",
            detect_variant(directory, family, quant),
            explicit=False,
        )
        self.note_recent("target", text)
        # A profile is a context/route reference, not a model allowlist. Keep a
        # selected profile as the context preset even if its old path belongs
        # to another model family; auto-match may replace it when enabled.
        self.save_state()
        if self.ui_state.auto_match_profile:
            gpu_count = len(normalize_device_list(self.get("GPU_DEVICES", "")))
            matches = ranked_profiles(self.profiles, family, quant, gpu_count)
            best = matches[0] if matches else None
            if best and best.family == family and best.score >= 80:
                self.apply_profile(best)
                return
        self.save_state()

    def note_recent(self, kind: str, path: str) -> None:
        target = self.ui_state.recent_draft_dirs if kind == "draft" else self.ui_state.recent_target_dirs
        if path in target:
            target.remove(path)
        target.insert(0, path)
        del target[12:]

    def save_as_profile(
        self,
        name: str,
        *,
        include_runtime_policy: bool = True,
        arch_mode: str = "sm75_native",
    ) -> Path:
        raw_name = name.strip()
        if raw_name.lower().endswith(".env"):
            raw_name = raw_name[:-4]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_name).strip(".-") or "user-profile"
        family = self.get("MODEL_FAMILY", "")
        if not family:
            model_dir = self.get("MODEL_DIR", "")
            if model_dir and Path(model_dir).is_dir():
                family = detect_model_family(model_dir)
        family = family or "qwen35"
        target_dir = self.profile_dir / profile_model_dir_for_family(
            family,
            self.get("MODEL_DIR", ""),
            self.get("SERVED_NAME", ""),
        ) / "user"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{safe}.env"
        model_summary = read_model_summary(self.get("MODEL_DIR", "")) if self.get("MODEL_DIR") else None
        allowed_kv = {
            "float16",
            "fp8",
            "int8_per_token_head",
            "int4_group32_swa_fp16",
            "fp8_ds_mla",
            "nvfp4",
            "nvfp4_ds_mla",
            "turboquant_4bit_nc",
            "turboquant_k8v4",
        }
        defaults = {
            "KV_CACHE_DTYPE": "auto" if arch_mode == "mainline_compat" else "fp16",
            "MAX_MODEL_LEN": str((model_summary.native_context if model_summary and model_summary.native_context else 0) or 131072),
            "GPU_UTIL": "0.92",
            "MAX_NUM_SEQS": "1",
            "MESSAGE_TYPE": "text-only",
            "SPECULATIVE_METHOD": "none",
            "SPECULATIVE_TOKENS": "0",
        }
        values: dict[str, str] = {}
        for key in PROFILE_KEYS:
            value = self.get(key, "")
            if key == "MODE":
                continue
            if key in {"MODEL_FAMILY", "MODEL_VARIANT", "QUANTIZATION"} and not (
                key in self.explicit and value
            ):
                continue
            if arch_mode == "mainline_compat":
                if is_sm75_only_key(key):
                    continue
                value, _changed = effective_value_for_arch(key, value, arch_mode)
            if key in RUNTIME_POLICY_KEYS and not include_runtime_policy:
                continue
            if key == "GRAPH_POLICY" and value not in GRAPH_POLICY_OPTIONS:
                continue
            if key in {"QWEN4_SM75_TUNING", "QWEN4_HC_SP"} and value not in TRISTATE_OPTIONS:
                continue
            if key in {
                "SAFETY_DIAGNOSTICS",
                "LIVE_METRICS",
                "QWEN4_QSA_INDEXER_DECODE_WMMA",
                "QWEN4_SM75_DEFAULT_KV_SCALES",
            } and value not in BOOL01_OPTIONS:
                continue
            if key == "KV_CACHE_DTYPE" and value not in allowed_kv and not (
                arch_mode == "mainline_compat" and value == "auto"
            ):
                continue
            if key == "INKLING_PREFIX_TILE" and family != "inkling2":
                continue
            if value != "":
                values[key] = value
        for key, value in defaults.items():
            if not values.get(key):
                values[key] = value
        method = values.get("SPECULATIVE_METHOD", "")
        if method in {"none", ""}:
            for key in (
                "SPECULATIVE_MODEL",
                "SPECULATIVE_DRAFT_SAMPLE_METHOD",
                "SPECULATIVE_ATTENTION_BACKEND",
                "SPECULATIVE_KV_CACHE_DTYPE",
                "SPECULATIVE_DRAFT_TP_SIZE",
                "SPECULATIVE_MAX_MODEL_LEN",
                "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
                "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
                "SPECULATIVE_CONFIG",
            ):
                values.pop(key, None)
        elif method == "mtp":
            # MTP launcher shortcuts reject DFlash-only fields as a unit.
            for key in (
                "SPECULATIVE_DRAFT_SAMPLE_METHOD",
                "SPECULATIVE_ATTENTION_BACKEND",
                "SPECULATIVE_KV_CACHE_DTYPE",
                "SPECULATIVE_DRAFT_TP_SIZE",
                "SPECULATIVE_MAX_MODEL_LEN",
                "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
                "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
                "SPECULATIVE_CONFIG",
            ):
                values.pop(key, None)
        if values.get("SPECULATIVE_METHOD") in {"none", ""}:
            if arch_mode == "mainline_compat":
                values["SPECULATIVE_TOKENS"] = "0"
            else:
                values["SPECULATIVE_TOKENS"] = values.get("SPECULATIVE_TOKENS") or "0"
        lines = ["# Saved by VLLM 2080 Ti Launcher Console"]
        for key in PROFILE_KEYS:
            if key in values:
                lines.append(f"{key}={values[key]}")
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.profile = str(target.relative_to(self.profile_dir))
        self.profile_file = ""
        self.base = read_env_profile(target)
        for key, value in self.base.items():
            if arch_mode == "mainline_compat" and (
                is_sm75_only_key(key)
                or option_disabled_for_arch(key, self.get(key, ""), arch_mode)
                or (
                    key
                    in {
                        "SPECULATIVE_TOKENS",
                        "SPECULATIVE_MODEL",
                        "SPECULATIVE_KV_CACHE_DTYPE",
                    }
                    and option_disabled_for_arch(
                        "SPECULATIVE_METHOD",
                        self.get("SPECULATIVE_METHOD", ""),
                        arch_mode,
                    )
                )
            ):
                # Keep the saved old value in the instance state; it remains
                # inactive until SM75 features are re-enabled or SM75 GPUs are
                # selected again.
                self.explicit.discard(key)
                continue
            self.values[key] = value
            self.explicit.discard(key)
        self.scan_profiles()
        self.save_state()
        return target

    def instance_preset_snapshot(self) -> dict[str, Any]:
        """Return a complete, portable view of the current instance config."""

        snapshot = self.snapshot()
        values = {
            str(key): str(value)
            for key, value in (snapshot.get("values") or {}).items()
            if isinstance(value, (str, int, float, bool))
        }
        # The risk acknowledgement is per instance; presets must not carry it.
        values.pop("FORCE_SM75_FEATURES", None)
        if self.profile:
            values["PROFILE"] = self.profile
        if self.profile_file:
            values["PROFILE_FILE"] = self.profile_file
        model_dir = values.get("MODEL_DIR", "")
        if model_dir and not values.get("SERVED_NAME"):
            values["SERVED_NAME"] = Path(model_dir).name
        for key, default in (
            ("MODE", "fast"),
            ("PORT", "8000"),
            ("SERVICE_SCOPE", "local"),
            ("START_TIMEOUT", "900"),
        ):
            if not values.get(key):
                values[key] = default
        snapshot["values"] = values
        return snapshot

    def save_instance_preset(self, store: "PresetStore", name: str) -> presets.PresetInfo:
        self.save_state()
        snapshot = self.instance_preset_snapshot()
        return store.save(
            name,
            snapshot["values"],
            explicit=[
                key
                for key in (snapshot.get("explicit") or [])
                if key != "FORCE_SM75_FEATURES"
            ],
        )

    def load_instance_preset(self, store: "PresetStore", name_or_path: str) -> presets.PresetInfo:
        payload = store.load(name_or_path)
        values = dict(payload.get("values") or {})
        values["FORCE_SM75_FEATURES"] = "0"
        profile = str(values.pop("PROFILE", "") or "")
        profile_file = str(values.pop("PROFILE_FILE", "") or "")
        snapshot = {
            "values": values,
            "profile": profile,
            "profile_file": profile_file,
            "explicit": [
                key
                for key in (payload.get("explicit") or [])
                if key != "FORCE_SM75_FEATURES"
            ],
        }
        self.apply_snapshot(snapshot, save=True)
        # A preset is self-contained: if its route profile is unavailable on
        # this checkout, keep the saved field values instead of failing on
        # launch with "Profile not found".
        if (self.profile or self.profile_file) and not self._profile_resolves():
            self.profile = ""
            self.profile_file = ""
            self.base = {}
            self.save_state()
        info = store.info(str(payload.get("path") or name_or_path))
        self.scan_profiles()
        return info

    def _profile_resolves(self) -> bool:
        if self.profile:
            candidate = self.profile_dir / self.profile
            if candidate.is_file():
                return True
        if self.profile_file and Path(self.profile_file).expanduser().is_file():
            return True
        return not self.profile and not self.profile_file

    def save_state(self) -> None:
        state = dict(self.state_raw)
        # Legacy MODE / DISABLE_LOG_STATS are migrated to explicit axes and
        # must not be written back (state save uses explicit fields only).
        state.pop("MODE", None)
        state.pop("DISABLE_LOG_STATS", None)
        state["launcher_state_version"] = state.get("launcher_state_version", "2")
        state["MODEL_DIR"] = self.get("MODEL_DIR", "")
        state["PROFILE_DIR"] = str(self.profile_dir)
        state["TEMPLATE_DIR"] = str(self.template_dir)
        state["PROFILE"] = self.profile
        state["PROFILE_FILE"] = self.profile_file
        for key, value in self.values.items():
            if key.startswith("LAST_") or key in {
                "launcher_state_version",
                "PROFILE",
                "PROFILE_FILE",
                "PROFILE_DIR",
                "TEMPLATE_DIR",
            }:
                continue
            state[key] = value
        state["FORCE_SM75_FEATURES"] = (
            "1" if str(self.values.get("FORCE_SM75_FEATURES", "0")).strip() == "1" else "0"
        )
        # Remove managed profile keys that were cleared.
        managed = set(PROFILE_KEYS) | {"SERVED_NAME", "MODEL_DIR"}
        for key in list(state.keys()):
            if key in managed and key not in self.values and key not in {"PROFILE", "PROFILE_FILE"}:
                state.pop(key, None)
        order = list(self.state_order)
        for key in ("launcher_state_version", "MODEL_DIR", "PROFILE_DIR", "TEMPLATE_DIR", "PROFILE", "PROFILE_FILE"):
            if key not in order:
                order.append(key)
        for key in sorted(state):
            if key not in order:
                order.append(key)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_name(self.state_file.name + ".tmp")
        try:
            tmp.write_text(dump_shell_state(state, order), encoding="utf-8")
            os.replace(tmp, self.state_file)
            self.state_raw = state
            self.state_order = order
        except OSError:
            pass

    def ui_effective(self, key: str) -> str:
        if key == "DISABLE_LOG_STATS":
            return "0" if self.values.get("LIVE_METRICS", "1") != "0" else "1"
        if key == "LIVE_METRICS":
            return "0" if self.values.get("LIVE_METRICS", "1") == "0" else "1"
        return self.get(key, "")

    def build_launch_command(
        self,
        *,
        arch_policy: ArchPolicy | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        args = [str(self.root / "launcher.sh"), "--non-interactive"]
        values = dict(self.values)
        compat = arch_policy is not None and arch_policy.arch_mode == "mainline_compat"

        def add_flag(flag: str, key: str) -> None:
            value = values.get(key, "")
            if value != "":
                args.extend([flag, str(value)])

        add_flag("--model-dir", "MODEL_DIR")
        if self.profile:
            args.extend(["--profile", self.profile])
        add_flag("--served-name", "SERVED_NAME")
        if values.get("MODE", "").strip():
            add_flag("--mode", "MODE")
        add_flag("--gpu-devices", "GPU_DEVICES")
        add_flag("--tp-size", "TP_SIZE")
        add_flag("--pp-size", "PP_SIZE")
        if self.supports_dp():
            add_flag("--dp-size", "DP_SIZE")
        add_flag("--port", "PORT")
        add_flag("--service-scope", "SERVICE_SCOPE")
        add_flag("--start-timeout", "START_TIMEOUT")

        pass_keys: set[str] = set()
        for key in self.explicit:
            if key in BASIC_FLAG_KEYS or key in PATH_KEYS or key in META_KEYS:
                continue
            pass_keys.add(key)
        for key in PROFILE_KEYS:
            if key in values and self.base.get(key) != values.get(key) and key not in BASIC_FLAG_KEYS:
                pass_keys.add(key)
        for key, value in values.items():
            if key in PROFILE_KEYS or key in BASIC_FLAG_KEYS or key in PATH_KEYS or key in META_KEYS:
                continue
            if key.startswith("LAST_") or key in {
                "launcher_state_version",
                "PROFILE_FILE",
                "MODE",
                "DISABLE_LOG_STATS",
                "FORCE_SM75_FEATURES",
            }:
                continue
            if not re.match(r"^[A-Z][A-Z0-9_]*$", key):
                continue
            pass_keys.add(key)
        if values.get("KV_DISK_CACHE_DIR", "").strip():
            try:
                valid_bytes = int(values.get("KV_DISK_CPU_BYTES", "") or "0") > 0
            except ValueError:
                valid_bytes = False
            if not valid_bytes:
                values["KV_DISK_CPU_BYTES"] = DEFAULT_KV_DISK_CPU_BYTES
            if not values.get("KV_DISK_CACHE_SCOPE", "").strip():
                values["KV_DISK_CACHE_SCOPE"] = DEFAULT_KV_DISK_SCOPE
            if not values.get("KV_DISK_CACHE_RATIO", "").strip():
                values["KV_DISK_CACHE_RATIO"] = DEFAULT_KV_DISK_RATIO
            if not values.get("KV_DISK_CACHE_MIN_TOKENS", "").strip():
                values["KV_DISK_CACHE_MIN_TOKENS"] = DEFAULT_KV_DISK_MIN_TOKENS
            for key in DEFAULT_KV_DISK_CACHE_KEYS:
                pass_keys.add(key)
        # Always pass the explicit runtime policy axes (legacy preset wins
        # only for axes still unset in the state; values are already filled).
        for key in RUNTIME_POLICY_KEYS:
            pass_keys.add(key)
            if not str(values.get(key, "")).strip():
                values[key] = RUNTIME_POLICY_DEFAULTS.get(key, "")
        values["LIVE_METRICS"] = self.ui_effective("LIVE_METRICS")
        if compat:
            # Generic fields can still hold route values that are SM75/fork-only.
            # Keep the original state untouched but launch with the safe fallback.
            raw_spec_method = str(
                values.get("SPECULATIVE_METHOD", "")
                or self.base.get("SPECULATIVE_METHOD", "")
            )
            spec_method = raw_spec_method
            if option_disabled_for_arch("SPECULATIVE_METHOD", raw_spec_method, "mainline_compat"):
                spec_method = MAINLINE_OPTION_FALLBACKS["SPECULATIVE_METHOD"]
            for key in ("KV_CACHE_DTYPE", "SPECULATIVE_METHOD", "SPECULATIVE_KV_CACHE_DTYPE", "QUANTIZATION"):
                raw_value = values.get(key, "") or self.base.get(key, "")
                if raw_value and option_disabled_for_arch(key, raw_value, "mainline_compat"):
                    values[key] = MAINLINE_OPTION_FALLBACKS.get(key, "")
                    pass_keys.add(key)
            if spec_method in {"", "none"}:
                values["SPECULATIVE_METHOD"] = "none"
                values["SPECULATIVE_TOKENS"] = "0"
                values["SPECULATIVE_MODEL"] = ""
                pass_keys.update({"SPECULATIVE_METHOD", "SPECULATIVE_TOKENS"})
                pass_keys.discard("SPECULATIVE_MODEL")
                for key in (
                    "SPECULATIVE_DRAFT_SAMPLE_METHOD",
                    "SPECULATIVE_ATTENTION_BACKEND",
                    "SPECULATIVE_KV_CACHE_DTYPE",
                    "SPECULATIVE_DRAFT_TP_SIZE",
                    "SPECULATIVE_MAX_MODEL_LEN",
                    "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
                    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
                    "SPECULATIVE_CONFIG",
                ):
                    pass_keys.discard(key)
            elif spec_method == "mtp":
                for key in (
                    "SPECULATIVE_DRAFT_SAMPLE_METHOD",
                    "SPECULATIVE_ATTENTION_BACKEND",
                    "SPECULATIVE_KV_CACHE_DTYPE",
                    "SPECULATIVE_DRAFT_TP_SIZE",
                    "SPECULATIVE_MAX_MODEL_LEN",
                    "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
                    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
                    "SPECULATIVE_CONFIG",
                ):
                    pass_keys.discard(key)
            # Raw advanced speculative JSON is fork-specific and must not
            # conflict with the normalized shortcut fields above.
            pass_keys.discard("SPECULATIVE_CONFIG")
        # Always pass the model family/quant detected by the browser when no profile
        # is selected, so manual launches stay consistent with the UI summary.
        if not self.profile or self.profile not in {p.relative for p in self.profiles}:
            for key in ("MODEL_FAMILY", "QUANTIZATION"):
                if values.get(key):
                    pass_keys.add(key)
        family = self.effective_family()
        for key in sorted(pass_keys):
            if key == "FORCE_SM75_FEATURES":
                continue
            if compat and is_sm75_only_key(key):
                continue
            if family and is_model_specific_key(key) and not field_supported_for_family(key, family):
                continue
            value = values.get(key, "")
            if compat:
                value, _changed = effective_value_for_arch(key, value, "mainline_compat")
            if (
                key == "REASONING_PARSER"
                and "REASONING_PARSER" not in self.base
                and reasoning_parser_is_stale_for_family(value, family)
            ):
                continue
            if key == "LIVE_METRICS":
                value = self.ui_effective(key)
            if value == "":
                if key in self.base:
                    args.extend(["--set", f"{key}="])
                continue
            args.extend(["--set", f"{key}={value}"])
        if arch_policy is not None and arch_policy.gpu_arch_class in {
            "non_sm75",
            "unsupported_legacy",
            "unknown",
        }:
            args.extend(["--set", f"FORCE_SM75_FEATURES={'1' if arch_policy.force_sm75 else '0'}"])

        env = dict(os.environ)
        # Strip launcher config keys inherited from the shell so only our explicit
        # choices override the selected profile inside launcher.sh.
        for key in self.known_keys():
            env.pop(key, None)
        for key in ENGINE_INTERNAL_KEYS:
            env.pop(key, None)
        env.update(
            {
                "LOG_DIR": str(self.log_dir),
                "STATE_FILE": str(self.state_file),
                "PROFILE_DIR": str(self.profile_dir),
                "TEMPLATE_DIR": str(self.template_dir),
                "RUNTIME_ROOT": str(self.root),
                "LAUNCHER_UI_LANG": self.ui_state.lang,
            }
        )
        jit_override = self.ui_state.path_overrides.get("JIT_CACHE_DIR", "").strip()
        if jit_override:
            env["LAUNCHER_JIT_CACHE_DIR"] = jit_override
        return args, env

    def effective_family(self) -> str:
        family = self.get("MODEL_FAMILY", "").strip().lower()
        if family:
            return family
        model_dir = self.get("MODEL_DIR", "")
        if model_dir and Path(model_dir).is_dir():
            return detect_model_family(model_dir)
        return ""

    def snapshot(self) -> dict[str, Any]:
        values = {
            key: value
            for key, value in self.values.items()
            if key not in META_KEYS and not key.startswith("LAST_")
        }
        return {
            "values": dict(values),
            "profile": self.profile,
            "profile_file": self.profile_file,
            "explicit": sorted(self.explicit),
            "model_dir": self.get("MODEL_DIR", ""),
            "served_name": self.get("SERVED_NAME", ""),
            "port": self.get("PORT", ""),
            "gpu_devices": self.get("GPU_DEVICES", ""),
            "model_family": self.effective_family(),
        }

    def apply_snapshot(self, snapshot: dict[str, Any], *, save: bool = True) -> None:
        if not isinstance(snapshot, dict):
            return
        values = snapshot.get("values")
        if not isinstance(values, dict):
            values = snapshot.get("config") if isinstance(snapshot.get("config"), dict) else snapshot
        clean = {
            str(key): str(value)
            for key, value in values.items()
            if isinstance(key, str)
            and key not in META_KEYS
            and not key.startswith("LAST_")
            and key not in {"LOG_DIR", "STATE_FILE", "RUNTIME_ROOT"}
        }
        self.values = clean
        # Re-apply legacy MODE snapshots as compatibility presets (explicit axes
        # win) and migrate the deprecated DISABLE_LOG_STATS alias.
        legacy_mode = normalize_legacy_mode(self.values.get("MODE"))
        if legacy_mode:
            for key, preset_value in LEGACY_MODE_PRESETS[legacy_mode].items():
                if not str(self.values.get(key, "")).strip():
                    self.values[key] = preset_value
        self.values.pop("MODE", None)
        for key, default_value in RUNTIME_POLICY_DEFAULTS.items():
            if not str(self.values.get(key, "")).strip():
                self.values[key] = default_value
        legacy_log_stats = str(self.values.pop("DISABLE_LOG_STATS", "")).strip()
        if legacy_log_stats in {"0", "1"} and not str(self.values.get("LIVE_METRICS", "")).strip():
            self.values["LIVE_METRICS"] = "0" if legacy_log_stats == "1" else "1"
        if str(self.values.get("LIVE_METRICS", "1")).strip() not in {"0", "1"}:
            self.values["LIVE_METRICS"] = "1"
        self.ui_state.live_metrics = self.values.get("LIVE_METRICS", "1") != "0"
        self.values.setdefault("PORT", "8000")
        self.values.setdefault("SERVICE_SCOPE", "local")
        self.values.setdefault("START_TIMEOUT", "900")
        # The risk acknowledgement is per instance and is never imported from
        # presets, JIT cache snapshots, or profile files.
        self.values["FORCE_SM75_FEATURES"] = "0"
        self.values["PROFILE_DIR"] = str(self.profile_dir)
        self.values["TEMPLATE_DIR"] = str(self.template_dir)
        self.profile = str(snapshot.get("profile") or "")
        self.profile_file = str(snapshot.get("profile_file") or "")
        self.base = {}
        if self.profile:
            resolved_profile = resolve_legacy_profile(self.profile, self.profile_dir)
            candidate = self.profile_dir / resolved_profile
            if candidate.is_file():
                self.profile = resolved_profile
                self.base = read_env_profile(candidate)
            elif self.profile_file:
                resolved_file = resolve_legacy_profile_file(self.profile_file)
                if Path(resolved_file).is_file():
                    self.profile_file = resolved_file
                    self.base = read_env_profile(Path(resolved_file))
        explicit = snapshot.get("explicit")
        if isinstance(explicit, (list, tuple, set)):
            self.explicit = {str(key) for key in explicit}
        else:
            self.explicit = {
                key
                for key in self.values
                if key not in PATH_KEYS and key not in META_KEYS and key not in PROFILE_KEYS
            }
        self.explicit.discard("FORCE_SM75_FEATURES")
        if not self.state_raw:
            self.state_raw = {}
        family = self.effective_family()
        if not family:
            family = str(snapshot.get("model_family") or self.base.get("MODEL_FAMILY", "")).strip().lower()
        if family:
            self._drop_unsupported_model_keys(family)
        self._normalize_qwen4_wmma_dependency(family=family)
        if save:
            self.save_state()


# ---------------------------------------------------------------------------
# JIT cache manager
# ---------------------------------------------------------------------------


def format_bytes(value: float) -> str:
    size = float(max(0.0, value))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return "0 B"


@dataclass
class JitCacheEntry:
    sha: str
    path: Path
    label: str = ""
    size_bytes: int = 0
    file_count: int = 0
    components: dict[str, int] = field(default_factory=dict)
    mtime: float = 0.0
    config: dict[str, Any] | None = None
    model_dir: str = ""
    profile: str = ""
    updated_at: float = 0.0
    signature: str = ""

    @property
    def short_sha(self) -> str:
        return self.sha[:12]


class JitCacheManager:
    """Manage runtime JIT cache bundles and their bound launch configs."""

    def __init__(
        self,
        root: Path,
        ui_state_path: Path | None = None,
        *,
        cache_dir: Path | None = None,
        meta_file: Path | None = None,
    ):
        self.root = Path(root).resolve()
        override = os.environ.get("LAUNCHER_JIT_CACHE_DIR", "").strip()
        if cache_dir is not None:
            self.override_dir = Path(cache_dir).expanduser().resolve()
        elif override:
            self.override_dir = Path(override).expanduser().resolve()
        else:
            self.override_dir = None
        meta_override = os.environ.get("LAUNCHER_JIT_META_FILE", "").strip()
        if meta_override:
            self.meta_file = Path(meta_override).expanduser()
        elif meta_file is not None:
            self.meta_file = Path(meta_file).expanduser()
        elif ui_state_path is not None:
            self.meta_file = Path(ui_state_path).expanduser().with_name("jit-caches.json")
        else:
            self.meta_file = self.root / ".cache" / "jit-caches.json"
        self.meta_file.parent.mkdir(parents=True, exist_ok=True)
        self.entries: list[JitCacheEntry] = []
        self.last_scan = 0.0
        self.last_error = ""

    def set_override_dir(self, path: Path | None) -> None:
        self.override_dir = Path(path).expanduser().resolve() if path is not None else None
        self.entries = []
        self.last_scan = 0.0

    def _load_meta(self) -> dict[str, Any]:
        try:
            data = json.loads(self.meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        entries = data.get("entries")
        return entries if isinstance(entries, dict) else {}

    def _save_meta(self, entries: dict[str, Any]) -> None:
        tmp = self.meta_file.with_name(self.meta_file.name + ".tmp")
        try:
            tmp.write_text(
                json.dumps({"version": 1, "entries": entries}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.meta_file)
        except OSError:
            pass

    def _bundle_paths(self) -> list[Path]:
        if self.override_dir is not None:
            if not self.override_dir.is_dir():
                return []
            children = sorted(
                (item for item in self.override_dir.iterdir() if item.is_dir() and not item.name.startswith(".")),
                key=lambda item: item.name.lower(),
            )
            special = {"torchinductor", "triton", "vllm", "flashinfer"}
            if not children or any(child.name in special for child in children):
                return [self.override_dir]
            return children
        paths: list[Path] = []
        cache_root = self.root / ".cache"
        if cache_root.is_dir():
            paths.extend(
                sorted(
                    (item for item in cache_root.iterdir() if item.is_dir() and item.name.startswith("vllm-docker-")),
                    key=lambda item: item.name.lower(),
                )
            )
        for name in ("torchinductor-cache", "triton-cache"):
            candidate = self.root / name
            if candidate.is_dir():
                paths.append(candidate)
        return paths

    def _scan_dir(self, path: Path) -> tuple[int, int, dict[str, int], float, str]:
        total = 0
        files = 0
        components: dict[str, int] = {}
        latest = 0.0
        digest = hashlib.sha256()
        try:
            for current, dirs, names in os.walk(path):
                dirs.sort()
                names.sort()
                current_path = Path(current)
                rel_dir = current_path.relative_to(path).as_posix()
                for name in names:
                    file_path = current_path / name
                    try:
                        info = file_path.stat()
                    except OSError:
                        continue
                    if not file_path.is_file():
                        continue
                    total += info.st_size
                    files += 1
                    latest = max(latest, info.st_mtime)
                    parts = file_path.relative_to(path).parts
                    component = parts[0] if len(parts) > 1 else "(root)"
                    components[component] = components.get(component, 0) + info.st_size
                    digest.update(
                        f"{rel_dir}/{name}\0{info.st_size}\0{info.st_mtime_ns}\n".encode("utf-8", "replace")
                    )
        except OSError:
            pass
        return total, files, components, latest, digest.hexdigest()

    def refresh(self, *, force: bool = False) -> list[JitCacheEntry]:
        now = time.monotonic()
        if not force and self.entries and now - self.last_scan < 1.5:
            return list(self.entries)
        meta = self._load_meta()
        entries: list[JitCacheEntry] = []
        for path in self._bundle_paths():
            size, files, components, mtime, signature = self._scan_dir(path)
            if files == 0:
                # Empty directories (for example an emptied override root)
                # are not cache bundles.
                continue
            record = meta.get(str(path))
            if not isinstance(record, dict):
                record = {}
            config = record.get("config") if isinstance(record.get("config"), dict) else None
            if config is not None:
                sha = str(record.get("sha") or "")
                if not re.fullmatch(r"[0-9a-f]{64}", sha):
                    sha = hashlib.sha256(
                        (json.dumps(config, sort_keys=True) + "|" + signature).encode("utf-8")
                    ).hexdigest()
            else:
                sha = signature
            label = str(record.get("label") or "")
            model_dir = str(record.get("model_dir") or "")
            if config is not None and not model_dir:
                model_dir = str(config.get("model_dir") or "")
            if not label:
                label = Path(model_dir).name if model_dir else path.name
            entries.append(
                JitCacheEntry(
                    sha=sha,
                    path=path,
                    label=label,
                    size_bytes=size,
                    file_count=files,
                    components=components,
                    mtime=mtime or path.stat().st_mtime,
                    config=config,
                    model_dir=model_dir,
                    profile=str(record.get("profile") or (config.get("profile") if config else "")),
                    updated_at=float(record.get("updated_at") or (mtime or path.stat().st_mtime)),
                    signature=signature,
                )
            )
        entries.sort(key=lambda item: (-item.updated_at, item.path.name.lower()))
        self.entries = entries
        self.last_scan = now
        self.last_error = ""
        return list(entries)

    def get(self, sha: str) -> JitCacheEntry | None:
        entries = self.refresh()
        for entry in entries:
            if entry.sha == sha or entry.short_sha == sha or str(entry.path) == sha:
                return entry
        return None

    def bind(self, path: Path, config: LauncherConfig, *, label: str = "") -> JitCacheEntry | None:
        entries = self.refresh(force=True)
        target = None
        for entry in entries:
            if entry.path.resolve() == Path(path).resolve():
                target = entry
                break
        if target is None:
            return None
        snapshot = config.snapshot()
        meta = self._load_meta()
        size, files, components, mtime, signature = self._scan_dir(target.path)
        sha = hashlib.sha256(
            (json.dumps(snapshot, sort_keys=True) + "|" + signature).encode("utf-8")
        ).hexdigest()
        meta[str(target.path)] = {
            "sha": sha,
            "label": label or Path(snapshot.get("model_dir") or "").name or target.path.name,
            "updated_at": time.time(),
            "config": snapshot,
            "model_dir": snapshot.get("model_dir", ""),
            "profile": snapshot.get("profile", ""),
        }
        self._save_meta(meta)
        self.refresh(force=True)
        return self.get(sha)

    def bind_current(self, config: LauncherConfig) -> JitCacheEntry | None:
        entries = self.refresh(force=True)
        if not entries:
            return None
        runtime = [entry for entry in entries if entry.path.name.startswith("vllm-docker-")]
        target = max(runtime or entries, key=lambda item: item.mtime)
        return self.bind(target.path, config)

    def reuse_config(self, entry: JitCacheEntry) -> dict[str, Any] | None:
        return entry.config if isinstance(entry.config, dict) else None

    def _allowed_delete(self, path: Path) -> bool:
        target = Path(path).resolve()
        if self.override_dir is not None:
            return target == self.override_dir or self.override_dir in target.parents
        allowed_roots = [
            (self.root / ".cache").resolve(),
            (self.root / "torchinductor-cache").resolve(),
            (self.root / "triton-cache").resolve(),
        ]
        return any(target == root or root in target.parents for root in allowed_roots)

    def delete(self, sha: str) -> tuple[bool, str]:
        entry = self.get(sha)
        if entry is None:
            return False, "not found"
        if not self._allowed_delete(entry.path):
            return False, "cache path is outside the managed cache roots"
        try:
            shutil.rmtree(entry.path)
        except OSError as exc:
            return False, str(exc)
        meta = self._load_meta()
        meta.pop(str(entry.path), None)
        self._save_meta(meta)
        self.refresh(force=True)
        return True, str(entry.path)

    def clear_all(self) -> tuple[int, list[str]]:
        entries = self.refresh(force=True)
        meta = self._load_meta()
        deleted = 0
        errors: list[str] = []
        for entry in entries:
            if not self._allowed_delete(entry.path):
                errors.append(str(entry.path))
                continue
            try:
                shutil.rmtree(entry.path)
                deleted += 1
                meta.pop(str(entry.path), None)
            except OSError as exc:
                errors.append(f"{entry.path}: {exc}")
        self._save_meta(meta)
        self.refresh(force=True)
        return deleted, errors


# ---------------------------------------------------------------------------
# Runtime update manager
# ---------------------------------------------------------------------------


UPDATE_CHANNELS: tuple[str, ...] = ("stable", "dev")
UPDATE_DEV_REF_DEFAULT = "dev"


def normalize_update_channel(value: str) -> str:
    text = str(value or "").strip().lower()
    return "dev" if text in {"dev", "development", "mainline"} else "stable"


class UpdateManager:
    """Run ./update.sh checks and updates without blocking the UI."""

    def __init__(self, root: Path, *, timeout: float = 25.0, channel: str = "stable"):
        self.root = Path(root).resolve()
        self.script = self.root / "update.sh"
        self.timeout = timeout
        self.channel = normalize_update_channel(channel)
        self._lock = threading.Lock()
        self._checking = False
        self.status: dict[str, Any] = self._local_status()
        self.lines: deque[str] = deque(maxlen=800)
        self.running = False
        self.done = False
        self.rc: int | None = None
        self.started = 0.0
        self._thread: threading.Thread | None = None

    def _local_status(self) -> dict[str, Any]:
        version = ""
        try:
            version = (self.root / "VERSION").read_text(encoding="utf-8").strip().splitlines()[0]
        except (OSError, IndexError):
            pass
        status: dict[str, Any] = {
            "mode": "archive",
            "channel": self.channel,
            "dev_ref": UPDATE_DEV_REF_DEFAULT if self.channel == "dev" else "",
            "local_version": version,
            "remote_version": "",
            "available": False,
            "can_update": self.script.is_file(),
            "branch": "",
            "commit": "",
            "dirty": False,
            "remote": "",
            "upstream": "",
            "git_behind": 0,
            "error": "",
            "checked_at": 0.0,
            "script": self.script.is_file(),
            "release_name": "",
            "release_notes": "",
            "release_url": "",
        }
        if (self.root / ".git").exists():
            status["mode"] = "git"
            for key, args in (
                ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
                ("commit", ["rev-parse", "--short", "HEAD"]),
                ("upstream", ["rev-parse", "--abbrev-ref", "@{upstream}"]),
            ):
                try:
                    result = subprocess.run(
                        ["git", "-C", str(self.root), *args],
                        capture_output=True,
                        text=True,
                        timeout=1.5,
                        check=False,
                    )
                    if result.returncode == 0:
                        status[key] = result.stdout.strip()
                except (OSError, subprocess.SubprocessError):
                    pass
            try:
                result = subprocess.run(
                    ["git", "-C", str(self.root), "status", "--porcelain", "--untracked-files=no"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                status["dirty"] = result.returncode == 0 and bool(result.stdout.strip())
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                result = subprocess.run(
                    ["git", "-C", str(self.root), "remote"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                remotes = result.stdout.split() if result.returncode == 0 else []
                status["remote"] = remotes[0] if remotes else ""
            except (OSError, subprocess.SubprocessError):
                pass
            status["can_update"] = bool(
                status["script"] and status["remote"] and not status["dirty"]
            )
        else:
            status["can_update"] = bool(status["script"])
        return status

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **dict(self.status),
                "lines": list(self.lines),
                "running": self.running,
                "done": self.done,
                "rc": self.rc,
                "checking": self._checking,
                "started": self.started,
            }

    @property
    def checking(self) -> bool:
        with self._lock:
            return self._checking

    def _log(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self._lock:
            self.lines.append(line[-1600:])

    def set_channel(self, channel: str) -> bool:
        normalized = normalize_update_channel(channel)
        with self._lock:
            if self._checking or self.running:
                return False
            changed = normalized != self.channel
            self.channel = normalized
        if changed:
            local = self._local_status()
            with self._lock:
                self.status = {**local, "checked_at": 0.0}
        return True

    def check_sync(self, channel: str | None = None) -> dict[str, Any]:
        if channel is not None:
            with self._lock:
                self.channel = normalize_update_channel(channel)
        with self._lock:
            active_channel = self.channel
        if not self.script.is_file():
            with self._lock:
                self.status = {
                    **self._local_status(),
                    "channel": active_channel,
                    "error": "update.sh was not found in the repository root",
                    "checked_at": time.time(),
                }
            return self.snapshot()
        env = dict(os.environ)
        try:
            result = subprocess.run(
                ["bash", str(self.script), "--check", "--json", "--channel", active_channel],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
                check=False,
            )
            payload: dict[str, Any] = {}
            for line in reversed((result.stdout or "").splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidate = json.loads(line)
                except ValueError:
                    continue
                if isinstance(candidate, dict):
                    payload = candidate
                    break
            if not payload:
                error = (result.stderr or result.stdout or f"update.sh exited {result.returncode}").strip()
                payload = {**self._local_status(), "channel": active_channel, "error": error[:800]}
            elif result.returncode != 0 and not payload.get("error"):
                payload["error"] = (result.stderr or "").strip()[:800] or f"update.sh exited {result.returncode}"
            merged = {
                **self._local_status(),
                **payload,
                "channel": active_channel,
                "checked_at": time.time(),
                "script": True,
            }
            merged["available"] = bool(merged.get("available"))
            merged["can_update"] = bool(merged.get("can_update"))
            merged["dirty"] = bool(merged.get("dirty"))
            for key in ("release_name", "release_notes", "release_url"):
                merged[key] = str(merged.get(key) or "")
            with self._lock:
                self.status = merged
        except (OSError, subprocess.SubprocessError) as exc:
            with self._lock:
                self.status = {
                    **self._local_status(),
                    "channel": active_channel,
                    "error": str(exc),
                    "checked_at": time.time(),
                }
        return self.snapshot()

    def check_async(self, channel: str | None = None) -> bool:
        with self._lock:
            if self._checking or self.running:
                return False
            if channel is not None:
                self.channel = normalize_update_channel(channel)
            self._checking = True
        thread = threading.Thread(target=self._check_worker, name="launcher-update-check", daemon=True)
        thread.start()
        return True

    def _check_worker(self) -> None:
        try:
            self.check_sync()
        finally:
            with self._lock:
                self._checking = False

    def start_update(self, *, build: bool = False, channel: str | None = None) -> bool:
        if not self.script.is_file():
            return False
        active_channel = normalize_update_channel(channel if channel is not None else self.channel)
        with self._lock:
            if self.running:
                return False
            self.channel = active_channel
            self.running = True
            self.done = False
            self.rc = None
            self.started = time.time()
            self.lines.clear()
        self._log(
            "$ bash update.sh --yes "
            + ("--build" if build else "--no-build")
            + f" --channel {active_channel}"
        )
        thread = threading.Thread(
            target=self._update_worker,
            args=(build, active_channel),
            name="launcher-update-run",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return True

    def _update_worker(self, build: bool, channel: str) -> None:
        rc = 1
        try:
            args = [
                "bash",
                str(self.script),
                "--yes",
                "--build" if build else "--no-build",
                "--channel",
                channel,
            ]
            env = dict(os.environ)
            env["ASSUME_YES"] = "1"
            env["UPDATE_BUILD"] = "1" if build else "0"
            env["UPDATE_CHANNEL"] = channel
            proc = subprocess.Popen(
                args,
                cwd=str(self.root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._log(line)
                proc.stdout.close()
            rc = proc.wait()
        except Exception as exc:  # noqa: BLE001 - surface in the log
            self._log(f"ERROR: {exc}")
            rc = 1
        finally:
            with self._lock:
                self.running = False
                self.done = True
                self.rc = rc
                self.channel = channel
                if rc == 0:
                    local = self._local_status()
                    self.status = {
                        **self.status,
                        **local,
                        "channel": channel,
                        "available": False,
                        "checked_at": time.time(),
                    }
                else:
                    self.status["error"] = f"update.sh exited {rc}"


# ---------------------------------------------------------------------------
# Runtime image inspection and build manager
# ---------------------------------------------------------------------------


class RuntimeImageManager:
    """Inspect and build the Docker runtime image without blocking the UI."""

    def __init__(
        self,
        root: Path,
        *,
        env: dict[str, str] | None = None,
        docker_command: str | None = None,
    ):
        self.root = Path(root).resolve()
        self.script = self.root / "build.sh"
        self.metadata = read_project_metadata(self.root)
        self._env_override = env
        self._docker_override = docker_command
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cached_states: dict[tuple[str, str], tuple[str, float]] = {}
        self._cached_checking: set[tuple[str, str]] = set()
        self._resolved_images: dict[str, str] = {}
        self.lines: deque[str] = deque(maxlen=900)
        self.running = False
        self.done = False
        self.rc: int | None = None
        self.cancelled = False
        self.cancelling = False
        self.started = 0.0
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._cancel_event = threading.Event()

    def _env(self) -> dict[str, str]:
        return dict(os.environ if self._env_override is None else self._env_override)

    def _docker_command(self, env: dict[str, str]) -> str:
        return self._docker_override or env.get("VLLM_DOCKER_COMMAND", "") or "docker"

    def _expand(self, value: str, env: dict[str, str]) -> str:
        def replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in self.metadata:
                return self.metadata[key]
            return env.get(key, match.group(0))

        expanded = value
        for _ in range(4):
            updated = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", replace, expanded)
            if updated == expanded:
                break
            expanded = updated
        return expanded

    @staticmethod
    def _image_family_key(family: str) -> str:
        return "nemochonk" if family.strip().lower() == "nemochonk" else "default"

    def _base_image_name(self, family: str = "", env: dict[str, str] | None = None) -> str:
        env = self._env() if env is None else env
        fork_release = self._expand(self.metadata.get("FORK_RELEASE", ""), env).strip()
        vllm_version = self._expand(self.metadata.get("DOCKER_VLLM_VERSION", ""), env).strip()
        fallback = ""
        if fork_release and vllm_version:
            fallback = f"vllm-2080ti:{fork_release}-vllm{vllm_version}"
        requested = env.get("VLLM_DOCKER_IMAGE", "").strip()
        default_image = requested or fallback
        if family.strip().lower() == "nemochonk":
            nemo = self._expand(self.metadata.get("NEMO_DOCKER_IMAGE", ""), env).strip()
            if nemo:
                return (
                    env.get("VLLM_NEMO_DOCKER_IMAGE", "").strip()
                    or requested
                    or nemo
                )
        return default_image

    def build_target_name(self, family: str = "") -> str:
        """Return the tag a fresh build should produce (never a reused image)."""
        return self._base_image_name(family)

    def image_name(self, family: str = "") -> str:
        base = self._base_image_name(family)
        with self._state_lock:
            resolved = self._resolved_images.get(self._image_family_key(family))
        return resolved or base

    def _image_explicitly_requested(self, family: str, env: dict[str, str]) -> bool:
        if family.strip().lower() == "nemochonk" and env.get("VLLM_NEMO_DOCKER_IMAGE", "").strip():
            return True
        return bool(env.get("VLLM_DOCKER_IMAGE", "").strip())

    def _probe_image(
        self,
        docker: str,
        env: dict[str, str],
        image: str,
        *,
        force: bool = False,
        timeout: float = 5.0,
    ) -> str:
        key = (docker, image)
        now = time.monotonic()
        with self._state_lock:
            cached = self._cached_states.get(key)
            if not force and cached is not None:
                ttl = 30.0 if cached[0] == "present" else 3.0
                if now - cached[1] < ttl:
                    return cached[0]
        state = "unknown"
        try:
            result = subprocess.run(
                [docker, "image", "inspect", image],
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if result.returncode == 0:
                state = "present"
            else:
                detail = f"{result.stderr or ''}\n{result.stdout or ''}".lower()
                if any(
                    marker in detail
                    for marker in (
                        "no such image",
                        "no such object",
                        "image not known",
                        "not found",
                        "does not exist",
                    )
                ):
                    state = "missing"
        except (OSError, subprocess.SubprocessError):
            state = "unknown"
        with self._state_lock:
            self._cached_states[key] = (state, time.monotonic())
        return state

    def image_key(self, family: str = "") -> tuple[str, str]:
        env = self._env()
        return self._docker_command(env), self.image_name(family)

    def image_state(self, family: str = "", *, force: bool = False, timeout: float = 5.0) -> str:
        """Return present, missing, or unknown for the active runtime image."""
        if not self.script.is_file():
            return "unknown"
        env = self._env()
        if env.get("VLLM_RUNTIME_BACKEND", "docker") != "docker":
            return "unknown"
        docker = self._docker_command(env)
        family_key = self._image_family_key(family)
        base = self._base_image_name(family, env)
        if not base:
            return "unknown"
        with self._state_lock:
            resolved = self._resolved_images.get(family_key)
        if resolved and not force:
            if self._probe_image(docker, env, resolved, timeout=timeout) == "present":
                return "present"
            with self._state_lock:
                self._resolved_images.pop(family_key, None)
        base_state = self._probe_image(docker, env, base, force=force, timeout=timeout)
        if base_state == "present":
            with self._state_lock:
                self._resolved_images.pop(family_key, None)
            return "present"
        if base_state == "missing" and not self._image_explicitly_requested(family, env):
            candidate = runtime_image_helper.find_compatible_image(
                self.root,
                family=family_key,
                docker=docker,
                env=env,
                expected_tag=base,
            )
            if candidate:
                with self._state_lock:
                    self._resolved_images[family_key] = candidate
                    self._cached_states[(docker, candidate)] = (
                        "present",
                        time.monotonic(),
                    )
                return "present"
        with self._state_lock:
            self._resolved_images.pop(family_key, None)
        return base_state

    def cached_state(self, family: str = "", *, max_age: float | None = None) -> str:
        key = self.image_key(family)
        with self._state_lock:
            cached = self._cached_states.get(key)
            if cached is None:
                return "unknown"
            if max_age is not None and time.monotonic() - cached[1] > max_age:
                return "unknown"
            return cached[0]

    def mark_present(self, family: str = "") -> None:
        env = self._env()
        docker = self._docker_command(env)
        base = self._base_image_name(family, env)
        key = (docker, base)
        with self._state_lock:
            self._resolved_images.pop(self._image_family_key(family), None)
            self._cached_states[key] = ("present", time.monotonic())

    def invalidate(self, family: str = "") -> None:
        env = self._env()
        docker = self._docker_command(env)
        base = self._base_image_name(family, env)
        key = (docker, base)
        with self._state_lock:
            self._resolved_images.pop(self._image_family_key(family), None)
            self._cached_states.pop(key, None)

    def check_async(self, family: str = "") -> bool:
        if not self.script.is_file():
            return False
        key = self.image_key(family)
        with self._state_lock:
            if key in self._cached_checking:
                return False
            self._cached_checking.add(key)

        def worker() -> None:
            try:
                self.image_state(family, force=True)
            finally:
                with self._state_lock:
                    self._cached_checking.discard(key)

        threading.Thread(target=worker, name="launcher-image-check", daemon=True).start()
        return True

    def checking(self, family: str = "") -> bool:
        key = self.image_key(family)
        with self._state_lock:
            return key in self._cached_checking

    def build_command(self, family: str = "") -> list[str]:
        args = ["bash", str(self.script)]
        if family.strip().lower() == "nemochonk":
            args.append("--with-nemochonk")
        return args

    def build_env(self, family: str = "") -> dict[str, str]:
        env = self._env()
        env.setdefault("VLLM_DOCKER_COMMAND", self._docker_command(env))
        image = self.build_target_name(family)
        if image:
            if family.strip().lower() == "nemochonk":
                env["VLLM_NEMO_DOCKER_IMAGE"] = image
            else:
                env["VLLM_DOCKER_IMAGE"] = image
        return env

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "done": self.done,
                "rc": self.rc,
                "lines": list(self.lines),
                "started": self.started,
                "cancelling": self.cancelling,
                "cancelled": self.cancelled,
            }

    def _log(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        with self._lock:
            self.lines.append(line[-1600:])

    def start_build(self, family: str = "") -> bool:
        if not self.script.is_file():
            return False
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.done = False
            self.rc = None
            self.cancelled = False
            self.cancelling = False
            self.started = time.time()
            self.lines.clear()
        self._cancel_event.clear()
        command = self.build_command(family)
        self._log("$ " + " ".join(shlex.quote(part) for part in command))
        thread = threading.Thread(
            target=self._build_worker,
            args=(family,),
            name="launcher-image-build",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return True

    @staticmethod
    def _signal_group(proc: subprocess.Popen[str], sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.send_signal(sig)
            except OSError:
                pass

    def cancel_build(self) -> None:
        with self._lock:
            if not self.running or self.cancelling:
                return
            self.cancelling = True
            proc = self._proc
        self._cancel_event.set()
        self._log("$ cancelling build...")

        def terminate() -> None:
            if proc is not None and proc.poll() is None:
                self._signal_group(proc, signal.SIGTERM)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        return
                    time.sleep(0.05)
                if proc.poll() is None:
                    self._signal_group(proc, signal.SIGKILL)

        if proc is not None:
            threading.Thread(target=terminate, name="launcher-image-build-cancel", daemon=True).start()

    def _build_worker(self, family: str) -> None:
        rc = 1
        proc: subprocess.Popen[str] | None = None
        command = self.build_command(family)
        env = self.build_env(family)
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(self.root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._proc = proc
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._log(line)
                proc.stdout.close()
            rc = proc.wait()
        except Exception as exc:  # noqa: BLE001 - surface in the log
            self._log(f"ERROR: {exc}")
            rc = 1
        finally:
            cancelled = self._cancel_event.is_set()
            if cancelled:
                rc = 130
                self._log("$ build cancelled")
            if proc is not None and proc.poll() is None:
                self._signal_group(proc, signal.SIGKILL)
            if not cancelled and rc == 0:
                self.mark_present(family)
            else:
                self.invalidate(family)
            with self._lock:
                self.running = False
                self.done = True
                self.rc = rc
                self.cancelling = False
                self.cancelled = cancelled
                self._proc = None


# ---------------------------------------------------------------------------
# Multi-instance registry
# ---------------------------------------------------------------------------


@dataclass
class InstanceRecord:
    id: str
    name: str
    log_dir: Path
    state_file: Path
    is_main: bool = False
    created_at: float = field(default_factory=time.time)


class InstanceManager:
    """Persistent registry of console-managed vLLM instances."""

    def __init__(
        self,
        root: Path,
        base_log_dir: Path,
        base_state_file: Path,
        meta_file: Path,
        profile_dir: Path,
        template_dir: Path,
        ui_state: UiState,
    ):
        self.root = Path(root).resolve()
        self.base_log_dir = Path(base_log_dir).expanduser()
        self.base_state_file = Path(base_state_file).expanduser()
        self.meta_file = Path(meta_file).expanduser()
        self.profile_dir = Path(profile_dir).expanduser()
        self.template_dir = Path(template_dir).expanduser()
        self.ui_state = ui_state
        self.records: list[InstanceRecord] = []
        self.load()

    def load(self) -> None:
        stored: list[dict[str, Any]] = []
        try:
            data = json.loads(self.meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("instances"), list):
                stored = [item for item in data["instances"] if isinstance(item, dict)]
            elif isinstance(data, list):
                stored = [item for item in data if isinstance(item, dict)]
        except (OSError, ValueError):
            stored = []
        main_name = "main"
        created = 0.0
        records: list[InstanceRecord] = []
        seen: set[str] = set()
        for item in stored:
            ident = str(item.get("id") or "")
            if ident == "main" or not ident or ident in seen:
                if ident == "main":
                    main_name = str(item.get("name") or "main")
                    created = float(item.get("created_at") or 0.0)
                continue
            seen.add(ident)
            log_dir = Path(str(item.get("log_dir") or (self.base_log_dir / "instances" / ident))).expanduser()
            state_file = Path(str(item.get("state_file") or (log_dir / "start-manager.state"))).expanduser()
            records.append(
                InstanceRecord(
                    id=ident,
                    name=str(item.get("name") or ident),
                    log_dir=log_dir,
                    state_file=state_file,
                    is_main=False,
                    created_at=float(item.get("created_at") or time.time()),
                )
            )
        main = InstanceRecord(
            id="main",
            name=main_name,
            log_dir=self.base_log_dir,
            state_file=self.base_state_file,
            is_main=True,
            created_at=created,
        )
        self.records = [main, *records]
        if not any(record.id == self.ui_state.active_instance for record in self.records):
            self.ui_state.active_instance = "main"

    def save(self) -> None:
        payload = {
            "version": 1,
            "instances": [
                {
                    "id": record.id,
                    "name": record.name,
                    "log_dir": str(record.log_dir),
                    "state_file": str(record.state_file),
                    "is_main": record.is_main,
                    "created_at": record.created_at,
                }
                for record in self.records
            ],
        }
        self.meta_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_file.with_name(self.meta_file.name + ".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.meta_file)
        except OSError:
            pass

    def list(self) -> list[InstanceRecord]:
        return list(self.records)

    def get(self, ident: str) -> InstanceRecord | None:
        for record in self.records:
            if record.id == ident:
                return record
        return None

    def main(self) -> InstanceRecord:
        return self.records[0]

    def active(self) -> InstanceRecord:
        record = self.get(self.ui_state.active_instance)
        return record if record is not None else self.main()

    def set_active(self, ident: str) -> InstanceRecord:
        record = self.get(ident) or self.main()
        self.ui_state.active_instance = record.id
        return record

    def _unique_id(self, name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32] or "instance"
        ident = slug
        index = 2
        used = {record.id for record in self.records}
        while ident in used or ident == "main":
            ident = f"{slug}-{index}"
            index += 1
        return ident

    def create_from_snapshot(
        self,
        name: str,
        snapshot: dict[str, Any],
        *,
        port: str,
        gpu_devices: str,
        values_override: dict[str, str] | None = None,
    ) -> InstanceRecord:
        name = name.strip() or "instance"
        ident = self._unique_id(name)
        log_dir = self.base_log_dir / "instances" / ident
        state_file = log_dir / "start-manager.state"
        log_dir.mkdir(parents=True, exist_ok=True)
        record = InstanceRecord(id=ident, name=name, log_dir=log_dir, state_file=state_file, is_main=False)
        values = dict(snapshot.get("values") or {})
        values["FORCE_SM75_FEATURES"] = "0"
        values["PORT"] = str(port)
        values["GPU_DEVICES"] = str(gpu_devices)
        values["PROFILE_DIR"] = str(self.profile_dir)
        values["TEMPLATE_DIR"] = str(self.template_dir)
        for key in list(values):
            if key.startswith("LAST_") or key in META_KEYS:
                values.pop(key, None)
        if values_override:
            values.update({str(k): str(v) for k, v in values_override.items()})
        new_snapshot = dict(snapshot)
        new_snapshot["values"] = values
        new_snapshot["port"] = str(port)
        new_snapshot["gpu_devices"] = str(gpu_devices)
        config = self.config_for(record)
        config.apply_snapshot(new_snapshot, save=False)
        config.state_file = state_file
        config.log_dir = log_dir
        config.save_state()
        self.records.append(record)
        self.save()
        return record

    def rename(self, ident: str, name: str) -> bool:
        record = self.get(ident)
        if record is None:
            return False
        record.name = name.strip() or record.name
        self.save()
        return True

    def delete(self, ident: str) -> tuple[bool, str]:
        record = self.get(ident)
        if record is None:
            return False, "not found"
        if record.is_main:
            return False, "main instance cannot be deleted"
        allowed = (self.base_log_dir / "instances").resolve()
        target = record.log_dir.resolve()
        if target != allowed and allowed not in target.parents:
            return False, "instance path is outside the managed instance directory"
        try:
            if record.log_dir.exists():
                shutil.rmtree(record.log_dir)
        except OSError as exc:
            return False, str(exc)
        self.records = [item for item in self.records if item.id != ident]
        if self.ui_state.active_instance == ident:
            self.ui_state.active_instance = "main"
        self.save()
        return True, str(record.log_dir)

    def config_for(self, record: InstanceRecord) -> LauncherConfig:
        return LauncherConfig(
            root=self.root,
            log_dir=record.log_dir,
            state_file=record.state_file,
            profile_dir=self.profile_dir,
            template_dir=self.template_dir,
            ui_state=self.ui_state,
        )

    def state_for(self, record: InstanceRecord) -> dict[str, str]:
        try:
            return parse_shell_state(record.state_file.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return {}

    def pid_file_for(self, record: InstanceRecord) -> Path | None:
        state = self.state_for(record)
        last = state.get("LAST_PID_FILE", "")
        if last:
            candidate = Path(last)
            if candidate.is_file():
                return candidate
        try:
            candidates = sorted(
                record.log_dir.glob("*.pid"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            candidates = []
        for candidate in candidates:
            pid = _read_pid_file(candidate)
            if pid_is_running(pid):
                return candidate
        return candidates[0] if candidates else None

    def is_running(self, record: InstanceRecord) -> bool:
        pid_file = self.pid_file_for(record)
        if pid_file is None:
            return False
        return pid_is_running(_read_pid_file(pid_file))

    def pid_for(self, record: InstanceRecord) -> int:
        pid_file = self.pid_file_for(record)
        return _read_pid_file(pid_file)


# ---------------------------------------------------------------------------
# Service discovery / stop helper
# ---------------------------------------------------------------------------


def find_pid_file(log_dir: Path, name: str | None = None, state: dict[str, str] | None = None) -> Path | None:
    if state:
        last = state.get("LAST_PID_FILE", "")
        if last and Path(last).is_file():
            if not name:
                return Path(last)
    if name:
        candidate = log_dir / f"vllm-{name}.pid"
        if candidate.is_file():
            return candidate
    if log_dir.is_dir():
        pid_files = sorted(log_dir.glob("*.pid"), key=lambda p: p.stat().st_mtime, reverse=True)
        if pid_files:
            return pid_files[0]
    return None


def stop_service_sync(
    root: Path,
    log_dir: Path,
    state_file: Path,
    pid_file: Path | None,
    *,
    timeout: float = 40.0,
) -> tuple[bool, str]:
    if pid_file is None:
        return False, "no running service"
    container_file = pid_file.with_name(pid_file.name + ".container")
    if not pid_file.is_file() and not container_file.is_file():
        return False, "no running service"
    launcher = root / "launcher.sh"
    script = (
        'source "$1" >/dev/null 2>&1 || exit 1\n'
        'apply_launcher_path_defaults >/dev/null 2>&1 || true\n'
        'stop_pid_file "$2"\n'
    )
    env = dict(os.environ)
    env["LOG_DIR"] = str(log_dir)
    env["STATE_FILE"] = str(state_file)
    env["PROFILE_DIR"] = str(root / "profiles")
    env["RUNTIME_ROOT"] = str(root)
    try:
        result = subprocess.run(
            ["bash", "-c", script, "launcher-stop", str(launcher), str(pid_file)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            start_new_session=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        return False, output or f"stop failed (rc={result.returncode})"
    # Clear LAST_* fields from state after a successful stop.
    try:
        state = parse_shell_state(state_file.read_text(encoding="utf-8", errors="replace"))
        state_file_text = state_file.read_text(encoding="utf-8", errors="replace")
        order = [
            line.split("=", 1)[0].strip()
            for line in state_file_text.split("\n")
            if "=" in line and not line.lstrip().startswith("#")
        ]
        for key in ("LAST_PID_FILE", "LAST_LOG_FILE", "LAST_API_LOCAL", "LAST_API_LAN", "LAST_SMOKE_OUTPUT"):
            state[key] = ""
        state_file.write_text(dump_shell_state(state, order), encoding="utf-8")
    except OSError:
        pass
    return True, output


# ---------------------------------------------------------------------------
# Chat protocol + message parsing
# ---------------------------------------------------------------------------

THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.IGNORECASE | re.DOTALL)
MUSE_REASONING_RE = re.compile(
    r"to=self<\|message\|>(.*?)(?:<\|eom\|>|(?=to=[^\s<]+\<\|message\|>)|$)",
    re.DOTALL,
)
MUSE_CONTENT_RE = re.compile(
    r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|eom\|>|(?=to=[^\s<]+\<\|message\|>)|$)",
    re.DOTALL,
)
MUSE_FRAMING_RE = re.compile(r"<\|(?:start|end|message|eom|eot)\|>")
MUSE_RAW_SELF_RE = re.compile(r"^(?:\s*)(?:assistant\s+)?to=self")
MUSE_RAW_USER_RE = re.compile(r"(?:assistant\s+)?to=user")
HTML_DOC_RE = re.compile(r"^\s*<(?P<tag>!doctype|html|head|body)\b", re.IGNORECASE)
HTML_LINE_RE = re.compile(
    r"^\s*</?(?P<tag>!doctype|html|head|body|div|span|p|a|img|br|hr|script|style|"
    r"section|article|header|footer|main|nav|table|thead|tbody|tr|td|th|ul|ol|li|"
    r"form|input|button|label|select|option|textarea|h[1-6]|svg|canvas|template|"
    r"meta|link|video|audio|source|pre|code|blockquote|iframe|details|summary)"
    r"(?=[\s/>]|$)",
    re.IGNORECASE,
)
HTML_SPECIAL_RE = re.compile(r"^\s*<(script|style)\b", re.IGNORECASE)
INLINE_MD_RE = re.compile(
    r"(\*\*.+?\*\*|__.+?__|`[^`]+`|\[[^\]]+\]\([^)]+\)|\*[^*\s][^*]*\*)"
)


@dataclass
class ChatMessage:
    role: str
    text: str = ""
    reasoning: str = ""
    created_at: float = field(default_factory=time.time)
    first_token_at: float | None = None
    finished_at: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    error: str | None = None
    cancelled: bool = False
    chunks: int = 0
    version: int = 0

    def append_delta(self, content: str = "", reasoning: str = "") -> None:
        if content:
            self.text += content
        if reasoning:
            self.reasoning += reasoning
        self.version += 1

    @property
    def partial(self) -> bool:
        return self.finished_at is None and self.error is None and not self.cancelled


@dataclass
class ContentBlock:
    kind: str  # text / thought / code / html
    content: str
    lang: str = ""
    key: str = ""


def _add_block(blocks: list[ContentBlock], msg_index: int, kind: str, content: str, lang: str = "") -> None:
    if kind != "text" and not content.strip():
        return
    if kind == "text" and not content.strip():
        return
    key = f"m{msg_index}:{kind}:{len(blocks)}"
    blocks.append(ContentBlock(kind=kind, content=content, lang=lang, key=key))


def _looks_html_block(lines: list[str], index: int) -> int:
    """Return number of lines starting at index that form an HTML block, or 0."""
    line = lines[index]
    stripped = line.strip()
    if not stripped:
        return 0
    doc = HTML_DOC_RE.match(stripped)
    if doc:
        tag = doc.group("tag").lower()
        end_tag = "</html>" if tag in {"html", "!doctype"} else {
            "head": "</head>",
            "body": "</body>",
        }.get(tag, "</html>")
        count = 0
        for offset in range(index, len(lines)):
            count += 1
            if end_tag in lines[offset].lower():
                return count
        return len(lines) - index
    special = HTML_SPECIAL_RE.match(stripped)
    if special:
        tag = special.group(1).lower()
        end_tag = f"</{tag}>"
        count = 0
        for offset in range(index, len(lines)):
            count += 1
            if end_tag in lines[offset].lower():
                return count
        return len(lines) - index
    if not HTML_LINE_RE.match(stripped):
        return 0
    count = 0
    offset = index
    saw_close_or_pair = False
    while offset < len(lines):
        current = lines[offset]
        stripped_current = current.strip()
        if not stripped_current:
            # Include a blank line only if an HTML line follows.
            look = offset + 1
            while look < len(lines) and not lines[look].strip():
                look += 1
            if look < len(lines) and HTML_LINE_RE.match(lines[look].strip()):
                count += 1
                offset += 1
                continue
            break
        if HTML_LINE_RE.match(stripped_current) or current.startswith((" ", "\t")) or (count and re.search(r"</[A-Za-z0-9]+\s*>", current)):
            if "</" in stripped_current or count:
                saw_close_or_pair = True
            count += 1
            offset += 1
            continue
        break
    if count >= 2 or saw_close_or_pair:
        return count
    return 0


def _parse_body_pieces(body: str, msg_index: int, blocks: list[ContentBlock]) -> None:
    lines = body.splitlines()
    text_buf: list[str] = []

    def flush_text() -> None:
        if text_buf:
            _add_block(blocks, msg_index, "text", "\n".join(text_buf).strip("\n"))
            text_buf.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_text()
            lang = stripped[3:].strip()
            index += 1
            code_lines: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            _add_block(blocks, msg_index, "code", "\n".join(code_lines), lang)
            continue
        html_len = _looks_html_block(lines, index)
        stripped_lower = stripped.lower()
        fold_single_html = (
            stripped_lower.startswith(("<!doctype", "<html", "<script", "<style"))
            or len(line) >= 160
        )
        if html_len >= 2 or (html_len == 1 and fold_single_html):
            flush_text()
            html_lines = lines[index : index + html_len]
            _add_block(blocks, msg_index, "html", "\n".join(html_lines))
            index += html_len
            continue
        text_buf.append(line)
        index += 1
    flush_text()


def muse_channels_present(text: str) -> bool:
    """Return whether text carries MuseGlimmer ATEM reasoning/answer markers."""
    if not text:
        return False
    if "to=self<|message|>" in text or "to=user<|message|>" in text:
        return True
    return bool(MUSE_RAW_SELF_RE.match(text) or MUSE_RAW_USER_RE.search(text))


def split_muse_channels(text: str) -> tuple[str, str]:
    """Split raw MuseGlimmer ATEM channels into (reasoning, content).

    Handles both complete framing tokens and the stripped framing produced by
    servers using another reasoning parser (for example the old ``qwen3``
    parser), where the stream looks like `` to=self...assistant to=user...``.
    """
    if "to=self<|message|>" not in text and "to=user<|message|>" not in text:
        if not text:
            return "", ""
        self_match = MUSE_RAW_SELF_RE.match(text)
        if self_match:
            rest = text[self_match.end() :]
            user_match = MUSE_RAW_USER_RE.search(rest)
            if user_match:
                reasoning = MUSE_FRAMING_RE.sub("", rest[: user_match.start()]).strip()
                content = MUSE_FRAMING_RE.sub("", rest[user_match.end() :]).strip()
                return reasoning, content
            return MUSE_FRAMING_RE.sub("", rest).strip(), ""
        user_match = MUSE_RAW_USER_RE.search(text)
        if user_match:
            return "", MUSE_FRAMING_RE.sub("", text[user_match.end() :]).strip()
        return "", text
    reasoning_parts = [
        match.group(1).strip()
        for match in MUSE_REASONING_RE.finditer(text)
        if match.group(1).strip()
    ]
    content_parts = [
        match.group(1).strip()
        for match in MUSE_CONTENT_RE.finditer(text)
        if match.group(1).strip()
    ]
    reasoning = "\n".join(reasoning_parts)
    if content_parts:
        return reasoning, "\n".join(content_parts)
    cleaned = MUSE_REASONING_RE.sub("", text)
    cleaned = MUSE_CONTENT_RE.sub("", cleaned)
    cleaned = MUSE_FRAMING_RE.sub("", cleaned).strip()
    return reasoning, cleaned


def parse_message_blocks(message: ChatMessage, msg_index: int) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    body = message.text
    if message.reasoning.strip():
        if muse_channels_present(message.reasoning):
            muse_reasoning, muse_body = split_muse_channels(message.reasoning)
            if muse_reasoning.strip():
                _add_block(blocks, msg_index, "thought", muse_reasoning)
            if muse_body.strip():
                body = f"{muse_body}\n{body}" if body.strip() else muse_body
        else:
            _add_block(blocks, msg_index, "thought", message.reasoning)
    muse_reasoning, body = split_muse_channels(body)
    if muse_reasoning.strip():
        _add_block(blocks, msg_index, "thought", muse_reasoning)
    pos = 0
    for match in THINK_RE.finditer(body):
        before = body[pos : match.start()]
        if before.strip():
            _parse_body_pieces(before, msg_index, blocks)
        thought = match.group(1)
        if thought.strip():
            _add_block(blocks, msg_index, "thought", thought)
        pos = match.end()
    rest = body[pos:]
    if rest.strip():
        _parse_body_pieces(rest, msg_index, blocks)
    if not blocks and (message.text or message.reasoning):
        _add_block(blocks, msg_index, "text", message.text)
    return blocks


# ---------------------------------------------------------------------------
# Markdown-lite / block rendering to styled lines
# ---------------------------------------------------------------------------


def parse_inline_markdown(text: str, base: Style, theme: Theme, code_style: Style) -> list[Segment]:
    segments: list[Segment] = []
    position = 0
    for match in INLINE_MD_RE.finditer(text):
        if match.start() > position:
            segments.append((text[position : match.start()], base))
        token = match.group(0)
        if token.startswith("**") and token.endswith("**") and len(token) >= 4:
            segments.append((token[2:-2], base.replace(bold=True)))
        elif token.startswith("__") and token.endswith("__") and len(token) >= 4:
            segments.append((token[2:-2], base.replace(bold=True)))
        elif token.startswith("`") and token.endswith("`") and len(token) >= 2:
            segments.append((token[1:-1], code_style))
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            label, url = token[1:-1].split("](", 1)
            segments.append((label, base.replace(fg=theme.accent_text, underline=True)))
            if url and url != label:
                segments.append((f" ({url})", base.replace(fg=theme.muted)))
        elif token.startswith("*") and token.endswith("*") and len(token) >= 2:
            segments.append((token[1:-1], base.replace(italic=True)))
        else:
            segments.append((token, base))
        position = match.end()
    if position < len(text):
        segments.append((text[position:], base))
    return segments


def render_markdown_text(
    text: str,
    width: int,
    theme: Theme,
    *,
    base_bg: str,
    glyphs_unicode: bool = True,
) -> list[Line]:
    """Render simple Markdown (headings, lists, quotes, bold/code/links)."""
    if width <= 0:
        return []
    out: list[Line] = []
    base = Style(fg=theme.ink, bg=base_bg)
    code_style = Style(fg=theme.code, bg=theme.panel_alt, italic=False)
    muted = Style(fg=theme.muted, bg=base_bg)
    bullet = "•" if glyphs_unicode else "*"
    for line in text.splitlines() or [""]:
        stripped = line.strip()
        if not stripped:
            out.append([])
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            color = theme.accent_text if level <= 2 else theme.ink_soft
            segments = parse_inline_markdown(heading.group(2), base.replace(fg=color, bold=True), theme, code_style)
            out.extend(wrap_segments(segments, width))
            continue
        if re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line):
            out.append([("─" * width if glyphs_unicode else "-" * width, Style(fg=theme.edge, bg=base_bg))])
            continue
        quote = re.match(r"^\s*>\s?(.*)$", line)
        if quote:
            quote_segments = [("│ " if glyphs_unicode else "| ", Style(fg=theme.accent, bg=base_bg))]
            quote_segments.extend(parse_inline_markdown(quote.group(1), muted.replace(italic=True), theme, code_style))
            out.extend(wrap_segments(quote_segments, width, prefix=[("│ " if glyphs_unicode else "| ", Style(fg=theme.accent, bg=base_bg))]))
            continue
        list_item = re.match(r"^(\s*)([-*+])\s+(.*)$", line)
        if list_item:
            indent = list_item.group(1).replace("\t", "  ")
            prefix = f"{indent}{bullet} "
            segments = parse_inline_markdown(list_item.group(3), base, theme, code_style)
            cont = " " * display_width(prefix)
            out.extend(wrap_segments(segments, width, first_prefix=[(prefix, Style(fg=theme.accent2, bg=base_bg))], prefix=[(cont, base)]))
            continue
        numbered = re.match(r"^(\s*)(\d+)[.)]\s+(.*)$", line)
        if numbered:
            indent = numbered.group(1).replace("\t", "  ")
            prefix = f"{indent}{numbered.group(2)}. "
            segments = parse_inline_markdown(numbered.group(3), base, theme, code_style)
            cont = " " * display_width(prefix)
            out.extend(wrap_segments(segments, width, first_prefix=[(prefix, Style(fg=theme.accent2, bg=base_bg))], prefix=[(cont, base)]))
            continue
        segments = parse_inline_markdown(line, base, theme, code_style)
        out.extend(wrap_segments(segments, width))
    return out


@dataclass
class RenderLine:
    line: Line
    bg: str
    action: str | None = None
    meta: str = ""
    copy_text: str | None = None


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / 1024 / 1024:.1f} MB"


def _tail_clip_text(text: str, width: int, *, ellipsis: str = "…") -> str:
    """Clip text from the left so the newest tail stays visible."""
    if width <= 0:
        return ""
    if display_width(text) <= width:
        return text
    ell_w = display_width(ellipsis)
    if ell_w >= width:
        ellipsis = ellipsis[-1:] if width >= 1 else ""
        ell_w = display_width(ellipsis)
    limit = width - ell_w
    kept: list[str] = []
    used = 0
    for ch in reversed(text):
        w = display_width(ch)
        if used + w > limit:
            break
        kept.append(ch)
        used += w
    return ellipsis + "".join(reversed(kept))


def render_message(
    message: ChatMessage,
    msg_index: int,
    width: int,
    theme: Theme,
    *,
    lang: str,
    expanded: set[str],
    thought_preview_lines: int = 4,
    now: float = 0.0,
    spinner: str = "⠋",
    glyphs_unicode: bool = True,
    is_last: bool = False,
) -> list[RenderLine]:
    """Render one chat message into styled scrollable lines."""
    if width <= 2:
        return []
    t = lambda key, **kw: translate(lang, key, **kw)
    blocks = parse_message_blocks(message, msg_index)
    lines: list[RenderLine] = []
    is_user = message.role == "user"
    bg = theme.user_bubble if is_user else theme.assistant_bubble
    base = Style(fg=theme.ink, bg=bg)
    role_color = theme.accent2 if is_user else theme.accent_text
    role_label = t("chat_user") if is_user else t("chat_assistant")
    timestamp = time.strftime("%H:%M:%S", time.localtime(message.created_at))

    # Role header
    header: Line = [
        ("▌ " if glyphs_unicode else "| ", Style(fg=role_color, bg=bg, bold=True)),
        (role_label, Style(fg=role_color, bg=bg, bold=True)),
    ]
    if is_user or width >= 46:
        header.append((f"  {timestamp}", Style(fg=theme.faint, bg=bg)))
    stats: list[str] = []
    if not is_user:
        if message.prompt_tokens or message.completion_tokens or message.chunks:
            tokens = message.completion_tokens if message.completion_tokens is not None else message.chunks
            stats.append(t("chat_tokens", count=tokens))
        if message.first_token_at is not None and message.created_at:
            elapsed = (message.finished_at or now or time.time()) - message.created_at
            stats.append(t("chat_time", seconds=max(0.0, elapsed)))
        if message.partial:
            phase = t("chat_streaming") if message.first_token_at else t("chat_prefilling")
            stats.append(f"{spinner} {phase}")
        elif message.cancelled:
            stats.append(t("chat_cancelled"))
        elif message.finish_reason:
            stats.append(t("chat_done"))
    if stats:
        header.append((f"  {' · '.join(stats)}", Style(fg=theme.muted, bg=bg)))
    lines.append(RenderLine(header, bg))

    content_width = max(8, width - 4)
    indent = "  "

    if is_user:
        if message.text:
            for raw_line in render_markdown_text(message.text, content_width, theme, base_bg=bg, glyphs_unicode=glyphs_unicode):
                l = [(indent, base)] + raw_line
                l[0] = (indent, base)
                lines.append(RenderLine(l, bg))
        return lines

    if message.error:
        err_line: Line = [
            (indent + "✖ " if glyphs_unicode else indent + "x ", Style(fg=theme.danger, bg=bg, bold=True)),
            (message.error, Style(fg=theme.danger, bg=bg)),
        ]
        lines.append(RenderLine(err_line, bg))

    if not blocks and message.partial:
        phase = t("chat_waiting_first") if message.first_token_at is None else t("chat_streaming")
        lines.append(RenderLine([(indent + f"{spinner} {phase}", Style(fg=theme.muted, bg=bg, italic=True))], bg))
        return lines

    for block in blocks:
        expanded_now = block.key in expanded
        if block.kind == "thought":
            count = len(block.content.splitlines()) or 1
            title_text = t("chat_thinking_stream") if (message.partial and block is blocks[-1]) else t("chat_thinking")
            marker = "▾" if expanded_now else "▸"
            if not glyphs_unicode:
                marker = "v" if expanded_now else ">"
            header_line: Line = [
                (indent, base),
                (f"{marker} ", Style(fg=theme.thought, bg=bg, bold=True)),
                (title_text, Style(fg=theme.thought, bg=bg, bold=True)),
                (f" · {t('chat_thought_lines', count=count)}", Style(fg=theme.muted, bg=bg)),
                (f" · {t('chat_thought_collapsed') if not expanded_now else t('chat_collapse')}", Style(fg=theme.faint, bg=bg)),
            ]
            lines.append(RenderLine(header_line, bg, action=block.key))
            thought_style = Style(fg=theme.muted, bg=bg, italic=True)
            raw_lines = block.content.splitlines()
            if expanded_now:
                visible = raw_lines
                for raw in visible:
                    wrapped = wrap_segments([(raw, thought_style)], content_width - 2) or [[]]
                    for wline in wrapped:
                        lines.append(RenderLine([(indent + "│ ", Style(fg=theme.thought, bg=bg)), *wline], bg, action=block.key))
            else:
                preview_count = max(1, thought_preview_lines)
                preview = raw_lines[-preview_count:] if raw_lines else []
                remaining = len(raw_lines) - len(preview)
                if remaining > 0:
                    earlier = t("chat_thought_earlier", count=remaining)
                    lines.append(RenderLine([(indent + "  ", base), (earlier, Style(fg=theme.faint, bg=bg))], bg, action=block.key))
                for raw in preview:
                    clipped = _tail_clip_text(raw, content_width - 4, ellipsis="…" if glyphs_unicode else "...")
                    lines.append(RenderLine([(indent + "│ ", Style(fg=theme.thought, bg=bg)), (clipped, thought_style)], bg, action=block.key))
            continue
        if block.kind in {"code", "html"}:
            content_lines = block.content.splitlines()
            count = len(content_lines)
            size = _format_bytes(len(block.content.encode("utf-8")))
            label = "HTML" if block.kind == "html" else (block.lang or "CODE").upper()
            marker = "▾" if expanded_now else "▸"
            if not glyphs_unicode:
                marker = "v" if expanded_now else ">"
            color = theme.code if block.kind == "code" else theme.warn
            header_line: Line = [
                (indent, base),
                (f"{marker} ", Style(fg=color, bg=bg, bold=True)),
                (label, Style(fg=color, bg=bg, bold=True)),
                (f" · {t('chat_code_lines', count=count)} · {size}", Style(fg=theme.muted, bg=bg)),
                (f" · {t('chat_thought_collapsed') if not expanded_now else t('chat_collapse')}", Style(fg=theme.faint, bg=bg)),
            ]
            lines.append(
                RenderLine(
                    header_line,
                    bg,
                    action=block.key,
                    copy_text=None if message.partial else block.content,
                )
            )
            code_style = Style(fg=theme.ink_soft, bg=theme.panel_alt)
            if expanded_now:
                for raw in content_lines:
                    wrapped = wrap_segments([(raw, code_style)], content_width - 4) or [[]]
                    for wline in wrapped:
                        lines.append(RenderLine([(indent + "│ ", Style(fg=color, bg=bg)), *wline], bg, action=block.key))
                if not content_lines:
                    lines.append(RenderLine([(indent + "│ ", Style(fg=color, bg=bg)), ("(empty)", Style(fg=theme.faint, bg=theme.panel_alt))], bg))
            else:
                streaming_block = message.partial and block is blocks[-1]
                if streaming_block:
                    preview = content_lines[-2:] if content_lines else []
                    remaining = count - len(preview)
                    if remaining > 0:
                        earlier = t("chat_code_earlier", count=remaining)
                        lines.append(RenderLine([(indent + "  ", base), (earlier, Style(fg=theme.faint, bg=bg))], bg, action=block.key))
                    for raw in preview:
                        clipped = _tail_clip_text(raw.strip(), content_width - 8, ellipsis="…" if glyphs_unicode else "...")
                        lines.append(RenderLine([(indent + "│ ", Style(fg=color, bg=bg)), (" " + clipped, code_style)], bg, action=block.key))
                else:
                    preview = content_lines[:2]
                    for raw in preview:
                        clipped = clip_text(raw.strip(), content_width - 8, ellipsis="…" if glyphs_unicode else "...")
                        lines.append(RenderLine([(indent + "│ ", Style(fg=color, bg=bg)), (" " + clipped, code_style)], bg, action=block.key))
                    remaining = count - len(preview)
                    more = t("chat_code_more", count=remaining) if remaining > 0 else t("chat_thought_collapsed")
                    lines.append(RenderLine([(indent + "  ", base), (more, Style(fg=theme.faint, bg=bg))], bg, action=block.key))
            continue
        # regular markdown text
        for md_line in render_markdown_text(block.content, content_width, theme, base_bg=bg, glyphs_unicode=glyphs_unicode):
            l = [(indent, base)] + md_line
            lines.append(RenderLine(l, bg))
    if message.partial and not message.text and not message.reasoning:
        lines.append(RenderLine([(indent + f"{spinner} {t('chat_waiting_first')}", Style(fg=theme.muted, bg=bg, italic=True))], bg))
    return lines


@dataclass(frozen=True)
class ChatPromptSuggestion:
    id: str
    label_en: str
    label_zh: str
    prompt_en: str
    prompt_zh: str

    def label(self, lang: str) -> str:
        return self.label_zh if str(lang).lower().startswith("zh") else self.label_en

    def prompt(self, lang: str) -> str:
        return self.prompt_zh if str(lang).lower().startswith("zh") else self.prompt_en


_CHAT_HTML_SUFFIX_ZH = (
    "只输出一个完整、可直接在浏览器打开的单文件 HTML（CSS/JS 内联，"
    "可按需通过 CDN 引入 Three.js），不要解释或输出额外文字。"
)
_CHAT_HTML_SUFFIX_EN = (
    "Output only one complete, self-contained single-file HTML that opens "
    "directly in a browser (inline CSS/JS; CDN Three.js allowed where needed), "
    "with no explanation or extra text."
)


def _chat_prompt(
    id: str,
    label_zh: str,
    label_en: str,
    prompt_zh: str,
    prompt_en: str,
) -> ChatPromptSuggestion:
    return ChatPromptSuggestion(
        id=id,
        label_en=label_en,
        label_zh=label_zh,
        prompt_en=f"{prompt_en} {_CHAT_HTML_SUFFIX_EN}",
        prompt_zh=f"{prompt_zh}{_CHAT_HTML_SUFFIX_ZH}",
    )


CHAT_PROMPT_SUGGESTIONS: tuple[ChatPromptSuggestion, ...] = (
    _chat_prompt(
        "rain_711",
        "711 雨夜便利店",
        "Rainy 711 store",
        "制作一个雨夜日式便利店街角微缩三维场景：第三视角，可拖拽、旋转、缩放，"
        "三渲二动画氛围，暖光玻璃橱窗、自动贩卖机、湿路面与积水反射、雨丝和丰富的街角细节，"
        "不要任何 UI。",
        "Create a miniature 3D diorama of a Japanese convenience-store corner on "
        "a rainy night: third-person view with drag/rotate/zoom, anime-style cel "
        "shading, warm glowing windows, vending machine, wet pavement reflections, "
        "rain and rich street details, with no UI.",
    ),
    _chat_prompt(
        "sakura_station",
        "樱花站",
        "Sakura station",
        "制作一个春日樱花电车街角的微缩三维场景：盛开的樱花树、复古电车与道口、"
        "日式坡道街角、飘落花瓣和柔和日光，可拖拽、旋转、缩放，不要任何 UI。",
        "Create a miniature 3D scene of a Japanese cherry-blossom tram corner: "
        "blooming sakura trees, a retro tram and crossing, a sloped street, falling "
        "petals and soft spring light, with drag/rotate/zoom and no UI.",
    ),
    _chat_prompt(
        "voxel_pagoda",
        "体素宝塔",
        "Voxel pagoda",
        "设计并制作一个精致丰富的体素艺术场景：带樱花树的花园中矗立一座彩色宝塔，"
        "几何层次和细节要丰富，可拖拽、旋转、缩放。",
        "Design and create an intricate voxel-art scene of a colorful pagoda in a "
        "garden with cherry blossoms, with rich geometry and details and "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "pelican_bike",
        "鹈鹕骑车",
        "Pelican on a bike",
        "在网页中用内联 SVG 绘制一只骑自行车的鹈鹕，构图完整、造型清晰可辨、线条干净。",
        "Draw an SVG of a pelican riding a bicycle inline in the page, with a "
        "complete composition, recognizable shapes and clean lines.",
    ),
    _chat_prompt(
        "bottle_sea",
        "瓶中沧海",
        "Bottle sea",
        "制作一个用 Three.js 实现的「瓶中沧海」：镜头像无人机航拍一样飞越海面，"
        "最后揭示整片海洋其实装在一个窗台玻璃瓶里，包含帆船、灯塔、鲸鱼和真实感海面。",
        "Build \"bottle sea\" with Three.js: fly through the ocean like drone "
        "footage, then reveal that the whole sea is inside a glass bottle on a "
        "windowsill, with a sailboat, lighthouse and whale.",
    ),
    _chat_prompt(
        "fishing_harbor",
        "渔港",
        "Fishing harbour",
        "制作一个像素风等距微缩渔港（类似 Polgrain Pier）：漂浮小岛、码头小屋、灯塔、"
        "栈桥、渔船、动态水面和可交互的钓鱼/昼夜天气效果。",
        "Create a pixel-art isometric fishing-harbour diorama (Polgrain Pier): "
        "floating island, dock huts, lighthouse, pier, boats, animated water and "
        "interactive fishing/day-night weather.",
    ),
    _chat_prompt(
        "resin_harbor",
        "树脂港湾",
        "Resin harbour",
        "制作一块透明树脂中封存的地中海海湾小村：暖色石屋、瓦顶、礁石海岸、木码头与渔船，"
        "透明侧壁能看见水色和厚度，可拖拽、旋转、缩放。",
        "Create a Mediterranean harbour village sealed in a block of transparent "
        "resin: warm stone houses, tiled roofs, rocky coast, wooden pier and boats, "
        "with visible resin thickness and water colour, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "hakurei_shrine",
        "博丽神社",
        "Hakurei shrine",
        "制作一个博丽神社微缩庭院：红白本殿立在石砌台地，穿过鸟居和石板参道进入前院，"
        "配石灯笼、树木和像素风扫地巫女，可拖拽、旋转、缩放。",
        "Create a miniature Hakurei shrine courtyard: red-and-white hall on a stone "
        "terrace, torii gate and stone path, lanterns, trees and a pixel-art "
        "sweeping shrine maiden, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "fuji_lake",
        "富士山小湖",
        "Fuji lake",
        "制作一个富士山前小湖的微缩沙盒：雪顶富士山、沿岸樱花、栈桥和清晰湖面倒影，"
        "可拖拽、旋转、缩放。",
        "Create a miniature sandbox with a snow-capped Mount Fuji behind a small "
        "lake, cherry blossoms along the shore, a wooden pier and clear reflections, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "guangzhou_arcade",
        "广州骑楼",
        "Guangzhou arcade",
        "制作黄昏雨后广州骑楼老街微缩场景：三层骑楼、拱廊、暖黄灯箱、湿石板路和积水反光、"
        "复古路灯与自行车，带轻微音乐律动，不要多余 UI。",
        "Create a dusk-after-rain miniature Guangzhou arcade street: three-storey "
        "arcade buildings, warm lightboxes, wet stone pavement reflections, a retro "
        "streetlamp and bicycle with subtle music reactivity, no extra UI.",
    ),
    _chat_prompt(
        "night_market",
        "拾光夜市",
        "Night market",
        "制作一个「拾光夜市」微缩街景：十台餐车在灯笼串下排成夜市街，有霓虹招牌、蒸汽、"
        "摊点小游戏和可拖拽旋转的视角。",
        "Create a \"Night Market\" miniature street: ten food trucks under strings of "
        "lanterns, neon signs, steam, a small ordering game and drag/rotate view.",
    ),
    _chat_prompt(
        "shenzhen_voxel",
        "体素夜市",
        "Voxel night market",
        "制作一个深圳雨后体素夜市沙盘：体素楼房与霓虹招牌、湿路水洼倒影、烟火摊档、"
        "外卖电动车和行人，带 30 秒循环电影运镜。",
        "Create a Shenzhen post-rain voxel night-market diorama: voxel buildings and "
        "neon signs, wet puddle reflections, food stalls, delivery scooters and "
        "pedestrians with a looping 30-second camera move.",
    ),
    _chat_prompt(
        "container_port",
        "集装箱港口",
        "Container port",
        "制作一个透明树脂断面的集装箱港口：岸桥吊机、彩色集装箱、货船、码头灯和水下航道光斑，"
        "可拖拽、旋转、缩放。",
        "Create a cross-section of a resin container port: gantry cranes, colorful "
        "containers, cargo ship, dock lights and underwater channel light patterns, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "torii_tide",
        "潮汐鸟居",
        "Tidal torii",
        "制作一个透明水块中的潮汐神社岛：海水随潮位升降，鸟居柱脚逐渐没入水中又露出，"
        "配礁石和柔和光影，可拖拽、旋转、缩放。",
        "Create a tidal shrine island inside a transparent block of water: the tide "
        "rises and falls, torii pillars submerge and resurface, with rocks and soft "
        "lighting, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "snowy_onsen",
        "雪夜温泉",
        "Snowy onsen",
        "制作一个雪夜日式温泉旅馆微缩场景：木屋、露天风吕、蒸汽、飘雪和暖色灯笼，"
        "营造安静温暖的冬夜氛围，可拖拽、旋转、缩放。",
        "Create a snowy Japanese onsen inn miniature: wooden buildings, open-air "
        "bath, steam, falling snow and warm lanterns in a quiet winter night, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "cloud_airship",
        "云端温室",
        "Cloud greenhouse",
        "制作一个漂浮云海中的蒸汽朋克飞艇温室：穹顶玻璃温室、飞艇、悬空平台、植被与云雾光影，"
        "可拖拽、旋转、缩放。",
        "Create a steampunk airship greenhouse floating above a sea of clouds: glass "
        "dome, airship, suspended platforms, plants and misty light, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "deep_sea_dome",
        "深海穹顶",
        "Deep-sea dome",
        "制作一个透明深海水块中的圆形玻璃穹顶科研基地：海底地形、珊瑚、鱼群、舱室灯光和"
        "水下光束，可拖拽、旋转、缩放。",
        "Create a circular glass research dome in a deep-sea water block: seabed "
        "terrain, coral, fish, cabin lights and underwater light beams, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "moon_lake",
        "月球湖泊",
        "Moon lake",
        "制作一个封在岩层剖面中的月球湖泊微缩场景：环形山、月面湖泊、岩层切面和微弱星空，"
        "可拖拽、旋转、缩放。",
        "Create a lunar lake sealed in a geological cross-section: craters, moon "
        "lake, rock strata and faint stars, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "volcano_island",
        "火山岛",
        "Volcano island",
        "制作一个火山岛造陆模拟微缩场景：熔岩流入海中冷却结壳、新陆地逐渐生长、蒸汽和火光"
        "动态变化，可拖拽、旋转、缩放。",
        "Create a volcanic-island land-growth simulation diorama: lava flows into "
        "the sea and crusts over, new land grows, with steam and firelight, "
        "drag/rotate/zoom.",
    ),
    _chat_prompt(
        "autumn_bookstore",
        "树顶书店",
        "Treetop bookstore",
        "制作一个秋日树顶书店微缩场景：巨大金黄秋树穿过两层街角书店，暖光窗户、书架、楼梯"
        "和飘落树叶，可拖拽、旋转、缩放。",
        "Create an autumn treetop bookstore miniature: a giant golden autumn tree "
        "grows through a two-storey corner bookstore, warm windows, shelves, stairs "
        "and falling leaves, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "changqing_apartment",
        "常青公寓",
        "Evergreen apartment",
        "制作一个「常青公寓」微缩街角：老榕树穿过三层公寓废墟，气根沿断墙垂下，"
        "街面裂缝中的积水像鱼群游动，可拖拽、旋转、缩放。",
        "Create an \"Evergreen Apartment\" corner diorama: an old banyan tree grows "
        "through a ruined three-storey apartment, aerial roots hang down broken "
        "walls and puddles in street cracks ripple like fish, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "mist_clocktower",
        "雾港钟楼",
        "Mist clocktower",
        "制作一个蒸汽朋克雾港钟楼微缩场景：钟楼机械结构、雾中港口、齿轮与灯光，"
        "钟面显示当前本地时间，可拖拽、旋转、缩放。",
        "Create a steampunk misty-harbour clocktower miniature: visible gears and "
        "mechanical structure, foggy port, warm lights, and a clock face showing "
        "local time, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "movement_svg",
        "机芯爆炸图",
        "Watch movement SVG",
        "用内联 SVG 绘制一张精密的手动上链机芯爆炸图：零件沿装配轴线展开，带清晰引线和"
        "中文标注，布局整洁。",
        "Draw a precise inline SVG exploded diagram of a hand-wound watch movement: "
        "components spread along an assembly axis with clean leader lines and labels, "
        "tidy layout.",
    ),
    _chat_prompt(
        "railway_world",
        "铁道万象",
        "Railway world",
        "制作一个木桌上的 HO 比例铁路沙盘：主线环路、调车场、机车库、工业区、港口和小镇"
        "彼此连通，有运行列车和可拖拽旋转视角。",
        "Create an HO-scale model railway diorama on a wooden table: main loop, yard, "
        "engine shed, industrial zone, harbour and town all connected, with running "
        "trains and drag/rotate view.",
    ),
    _chat_prompt(
        "harukaze_station",
        "春風駅",
        "Harukaze station",
        "制作一个低多边形乡村车站微缩场景：漂浮地块上的「春風駅」小站、双节复古列车约每 32 秒"
        "穿过一次，带昼夜切换、樱花与田野、信号灯和可拖拽旋转视角。",
        "Create a low-poly floating-island rural train station diorama called Harukaze "
        "Station, with a two-car retro train passing about every 32 seconds, day/night "
        "switching, cherry blossoms and fields, signals and drag/rotate view.",
    ),
    _chat_prompt(
        "endless_street",
        "无尽街景",
        "Endless street",
        "制作一条无尽延伸的像素风微缩街道：配送自行车穿过小店和路口，压过水坑时溅起涟漪与"
        "水花，镜头随街道缓慢推进并带循环动画。",
        "Create an endlessly extending pixel-art miniature street: a delivery bicycle "
        "rides past shops and crossings, splashing ripples when crossing puddles, with "
        "the camera slowly advancing and looping.",
    ),
    _chat_prompt(
        "island_lighthouse",
        "海岛灯塔",
        "Island lighthouse",
        "制作一个封在透明海水块中的红白灯塔礁石岛：浪花拍打礁石、光束旋转扫过海面，"
        "透过水块能看见水下礁石层次，可拖拽旋转缩放。",
        "Create a red-and-white lighthouse on a rocky island sealed in a block of "
        "transparent seawater: waves splash the rocks and a rotating beam sweeps the "
        "sea, with underwater rock layers visible through the water, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "amalfi_suitcase",
        "行李箱小镇",
        "Suitcase Amalfi",
        "制作一个打开的复古棕色皮革旅行箱，箱内是一座地中海阿马尔菲海岸小镇：奶油色石屋、"
        "橙红陶瓦、彩色遮阳伞、沙滩、蓝色海湾和小船，带午后暖阳。",
        "Create an open vintage brown leather suitcase holding a miniature Amalfi Coast "
        "town: cream stone houses, terracotta roofs, colorful umbrellas, beach, blue bay "
        "and a small boat in warm afternoon light.",
    ),
    _chat_prompt(
        "cloud_rail_bridge",
        "云端铁路桥",
        "Cloud railway bridge",
        "制作一座云雾与瀑布间的三拱石砖蒸汽铁路桥：蒸汽火车拖出白烟驶过桥面，云海翻涌、"
        "瀑布落入深渊，可拖拽旋转缩放。",
        "Create a three-arch stone steam railway bridge among clouds and waterfalls: a "
        "steam train crosses trailing white smoke, a sea of clouds rolls and waterfalls "
        "plunge into the abyss, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "giant_treehouse",
        "巨树树屋",
        "Giant treehouse",
        "制作一棵巨树的剖面树屋：树干内分布多层木屋、螺旋楼梯、书房、厨房和吊桥，"
        "暖光从窗户透出，树冠枝叶与藤蔓细节丰富，可拖拽旋转缩放。",
        "Create a cutaway giant-tree treehouse: multi-level wooden rooms, spiral stairs, "
        "study, kitchen and rope bridges inside the trunk, warm light through windows, "
        "rich canopy and vines, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "magic_book",
        "打开的魔法书",
        "Open magic book",
        "制作一本打开的古老魔法书，立起的书页上弹出立体纸艺世界：树屋、灯塔、瀑布、"
        "河流与小船，纸页纹理和柔和魔法光点细节丰富，可拖拽旋转。",
        "Create an open ancient magic book with a pop-up paper world rising from its "
        "pages: treehouse, lighthouse, waterfall, river and boat, rich paper textures "
        "and soft magical lights, drag/rotate.",
    ),
    _chat_prompt(
        "polar_station",
        "极地科研站",
        "Polar station",
        "制作一个极地冰山科研站剖面微缩场景：海面上是红白科考小屋、雷达和停机坪，"
        "海面下是冰山剖面、潜航器与海底研究舱，夜空有流动极光，可拖拽旋转缩放。",
        "Create a cutaway polar iceberg research station diorama: red-and-white huts, "
        "radar and helipad above the sea, iceberg cross-section, submersible and under-ice "
        "lab below, with flowing aurora above, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "mountain_city",
        "山城街区",
        "Hillside city",
        "制作一个立体山城街区：陡坡上层层叠叠的住宅、茶馆、石梯和商铺，轻轨从剖面站台"
        "穿过，雾气与暖色灯火点亮立体街巷，可拖拽旋转缩放。",
        "Create a 3D hillside city block: stacked homes, teahouses, stone steps and shops "
        "on a steep slope, a light-rail train passing a cutaway platform, mist and warm "
        "lights across the stacked streets, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "clocktower_tram",
        "钟楼电车站",
        "Clocktower tram",
        "制作一个复古钟楼电车站街角：绿色尖塔钟楼显示当前本地时间，弯轨上有复古电车驶过，"
        "石砖广场、路灯与花坛细节精致，可拖拽旋转缩放。",
        "Create a retro clocktower tram-stop corner: a green-spired clocktower showing "
        "local time, a vintage tram on curved tracks, detailed cobblestone plaza, lamps "
        "and flower beds, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "attic_studio",
        "阁楼音乐室",
        "Attic studio",
        "制作一个斜顶阁楼的剖面音乐工作室：暖橙色夕阳光线、录音台、合成器、吉他、书架、"
        "地毯和窗外雨景，带轻微音量律动和可拖拽旋转视角。",
        "Create a cutaway attic music studio: warm orange sunset light, mixing desk, "
        "synths, guitars, bookshelves, rug and rainy window, with subtle audio-level "
        "motion and drag/rotate view.",
    ),
    _chat_prompt(
        "canal_restaurant",
        "运河餐馆",
        "Canal restaurant",
        "制作一个运河边的日式餐馆微缩场景：垂柳、石拱桥、透明运河与木造餐馆，屋檐灯笼"
        "亮起，鱼群在水中游动，可拖拽旋转缩放。",
        "Create a Japanese restaurant beside a canal: willow trees, stone arch bridge, "
        "clear canal and wooden restaurant, lanterns glowing under the eaves and fish "
        "swimming in the water, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "north_atlantic",
        "风暴灯塔",
        "Storm lighthouse",
        "制作北大西洋黄昏风暴中的灯塔场景：30 米拖网船在巨浪中随浪升沉、俯仰和横摇，"
        "灯塔光束定时扫过海面，雨雾、浪花与船灯细节丰富，可拖拽旋转。",
        "Create a North Atlantic storm lighthouse scene at dusk: a 30-metre trawler "
        "heaves, pitches and rolls on huge waves, the lighthouse beam sweeps at "
        "intervals, with rain, spray and ship lights, drag/rotate.",
    ),
    _chat_prompt(
        "last_carriage",
        "最后一节车厢",
        "Last carriage",
        "制作午夜的万圣节主题微缩铁路：一列发光列车载着南瓜灯与幽灵车厢，约每 12 秒绕"
        "环形轨道一圈，穿过枯树、墓园和小站，可拖拽旋转缩放。",
        "Create a midnight Halloween miniature railway: a glowing train with pumpkins and "
        "ghost carriages circles an oval track about every 12 seconds past dead trees, a "
        "graveyard and a tiny station, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "paper_city",
        "纸上都市",
        "Paper city",
        "制作一座立体纸艺小城：拖动珊瑚色纸环时，纸墙、屋顶、遮阳篷、树冠和带猫咪的窗扇"
        "随拉环展开或合上，使用柔和纸纹与折页阴影。",
        "Create a pop-up paper city: dragging a coral paper pull-ring unfolds or folds "
        "paper walls, roofs, awnings, tree crowns and cat windows, with soft paper "
        "textures and fold shadows.",
    ),
    _chat_prompt(
        "glass_peacock",
        "琉璃孔雀",
        "Glass peacock",
        "制作一只琉璃机械孔雀：开场时 55 根彩色玻璃尾羽依次展开并形成炫彩羽屏，"
        "羽片内可见机械骨架、齿轮和精细反光，可拖拽旋转缩放。",
        "Create a glass mechanical peacock: all 55 colorful glass tail feathers unfold "
        "in sequence into a glowing fan, with a mechanical frame and gears visible inside "
        "the feathers and fine reflections, drag/rotate/zoom.",
    ),
    _chat_prompt(
        "penguin_island",
        "企鹅岛沙盘",
        "Penguin island",
        "制作一个 3D 企鹅岛数字沙盘：可切换空中俯瞰/岛屿漫游视角，企鹅化身在岛上行走，"
        "能观察人车流动、水面和降雨天气变化，细节丰富可交互。",
        "Create a 3D digital penguin-island sandbox: switch between aerial and island-walk "
        "views, guide a penguin avatar, and watch people, cars, water and rain weather "
        "systems interact in a detailed scene.",
    ),
    _chat_prompt(
        "crescent_lagoon",
        "月栖海湾",
        "Crescent lagoon",
        "制作一个热带石灰岩海湾「月栖」：镜头推进时海水逐渐注入海湾，颜色由浅绿渐变为"
        "深蓝，海湾、悬崖、白沙和棕榈细节逼真，可自由观察。",
        "Create a tropical limestone cove called Crescent Lagoon: as the camera pushes in, "
        "seawater gradually fills the bay, shifting from turquoise to deep blue, with "
        "detailed cliffs, white sand and palms to explore.",
    ),
    _chat_prompt(
        "snow_globe",
        "雪景球",
        "Snow globe",
        "制作一个可以摇晃的 3D 雪景球玩具：玻璃球里是温暖的小木屋、松树、雪人和飘雪，"
        "点击或拖动让雪花纷纷落下并慢慢沉定，黄铜底座上可留下祝福语。",
        "Create a shakeable 3D snow-globe toy: a warm cabin, pines, snowman and snow "
        "inside glass; click or drag to let the snow swirl and settle, with a greeting "
        "on the brass base.",
    ),
    _chat_prompt(
        "flower_meadow",
        "3D花庭",
        "3D flower garden",
        "制作一个可玩的 3D 活体花庭：低多边形草地、摇曳花丛、蝴蝶和风向影响，滑杆可调"
        "风力和时间，点击花朵有粒子反馈，还能把当前花园保存为截图。",
        "Create a playable living 3D flower meadow: low-poly grass, swaying flowers, "
        "butterflies and wind; sliders adjust wind and time, clicking flowers triggers "
        "particles, and the current garden can be saved as a snapshot.",
    ),
    _chat_prompt(
        "deep_city",
        "海底城市",
        "Undersea city",
        "制作一个可玩的深海立体微缩城市：在海底建造玻璃穹顶、驾驶黄色小潜艇、使用声纳"
        "扫描并修复泄漏，管理资源达成建成 12 座穹顶的目标，带水流和光斑。",
        "Create a playable deep-sea miniature city: build glass domes, drive a yellow "
        "submarine, use sonar and repair leaks, manage resources to reach the goal of 12 "
        "domes, with currents and light caustics.",
    ),
    _chat_prompt(
        "island_flight",
        "低多边形飞行",
        "Island flight",
        "制作一个即开即玩的三维低多边形岛屿飞行小游戏：驾驶小飞机穿过环形航点、收集星星"
        "并躲避山峰，带柔和光照、云层、计分和重新开始按钮。",
        "Create an instant-play low-poly 3D island flight game: pilot a small plane "
        "through ring checkpoints, collect stars and avoid peaks, with soft lighting, "
        "clouds, scoring and a restart button.",
    ),
    _chat_prompt(
        "solar_system",
        "太阳系仪",
        "Solar system",
        "制作一个可交互的 3D 太阳系仪：行星按真实相对周期绕太阳公转，带轨道线、土星环、"
        "地球月球和星空背景，可调时间流速、点击行星查看小知识。",
        "Create an interactive 3D orrery: planets orbit the Sun at relative periods with "
        "orbit paths, Saturn's rings, Earth's Moon and a starfield; adjust time speed and "
        "click planets for facts.",
    ),
    _chat_prompt(
        "music_visualizer",
        "音乐可视化",
        "Music visualizer",
        "制作一个音乐可视化玩具：内置一段可播放的合成器旋律与鼓点，随 Web Audio 频谱"
        "驱动粒子/波形律动，可切换风格、调节速度和音量，无需外部音频文件。",
        "Create a music visualizer toy: a built-in synthesized melody and beat drive "
        "particles/waveforms from Web Audio spectrum data, with style switching, speed and "
        "volume controls and no external audio files.",
    ),
)

CHAT_WINDOWS_PER_PAGE = 8
CHAT_MAX_WINDOWS = 32
CHAT_SUGGESTION_COUNT = len(CHAT_PROMPT_SUGGESTIONS)
CHAT_SUGGESTIONS_PER_WINDOW = 3


def chat_block_extension(kind: str, lang: str | None = None) -> str:
    """Pick a convenient local file extension for a chat code/HTML block."""
    if kind == "html":
        return "html"
    language = (lang or "").strip().lower()
    return {
        "html": "html",
        "htm": "html",
        "svg": "svg",
        "xml": "xml",
        "json": "json",
        "javascript": "js",
        "js": "js",
        "typescript": "ts",
        "ts": "ts",
        "css": "css",
        "python": "py",
        "py": "py",
        "bash": "sh",
        "shell": "sh",
        "sh": "sh",
        "c": "c",
        "cpp": "cpp",
        "c++": "cpp",
        "csharp": "cs",
        "java": "java",
        "go": "go",
        "rust": "rs",
        "sql": "sql",
        "yaml": "yaml",
        "yml": "yaml",
        "markdown": "md",
        "md": "md",
    }.get(language, "txt")


@dataclass
class ChatSlot:
    index: int
    input_text: str = ""
    messages: list[ChatMessage] = field(default_factory=list)
    status: str = "idle"
    streaming: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    connection: Any = None
    thread: threading.Thread | None = None
    events: Any = field(default_factory=lambda: __import__("queue").Queue())
    started_at: float | None = None
    first_token_at: float | None = None
    finished_at: float | None = None
    chunks: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    decode_rate: float = 0.0
    display_decode: float = 0.0
    last_token_at: float = 0.0
    token_times: deque[float] = field(default_factory=deque)
    ttft: float | None = None
    prefill_rate: float | None = None
    scroll_top: int = 0
    auto_scroll: bool = True
    expanded_blocks: set[str] = field(default_factory=set)
    fold_rev: int = 0
    render_cache: dict[int, tuple[Any, list[RenderLine]]] = field(default_factory=dict)
    focus_message: int | None = None

    def message_payload(self) -> list[dict[str, str]]:
        payload: list[dict[str, str]] = []
        for message in self.messages:
            if message.role == "user":
                payload.append({"role": "user", "content": message.text})
            elif message.role == "assistant" and not message.error and not message.cancelled:
                body = message.text
                if not body.strip() and message.reasoning.strip() and muse_channels_present(message.reasoning):
                    _, extracted = split_muse_channels(message.reasoning)
                    if extracted.strip():
                        body = extracted
                if body.strip():
                    payload.append({"role": "assistant", "content": body})
        return payload

    def find_block(self, key: str) -> ContentBlock | None:
        for msg_index, message in enumerate(self.messages):
            for block in parse_message_blocks(message, msg_index):
                if block.key == key:
                    return block
        return None

    def block_parent_partial(self, key: str) -> bool:
        for msg_index, message in enumerate(self.messages):
            for block in parse_message_blocks(message, msg_index):
                if block.key == key:
                    return message.partial
        return False

    def reset_stats(self) -> None:
        self.started_at = None
        self.first_token_at = None
        self.finished_at = None
        self.chunks = 0
        self.prompt_tokens = None
        self.completion_tokens = None
        self.cached_tokens = None
        self.decode_rate = 0.0
        self.last_token_at = 0.0
        self.token_times.clear()
        self.ttft = None
        self.prefill_rate = None

    def cancel(self) -> None:
        self.cancel_event.set()
        conn = self.connection
        if conn is not None:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass
        self.status = "cancelling"

    @property
    def active(self) -> bool:
        return bool(self.streaming)

    def active_speed(self) -> float:
        if self.streaming:
            return self.decode_rate
        if self.finished_at and self.first_token_at and self.completion_tokens:
            span = self.finished_at - self.first_token_at
            if span > 0.05:
                return self.completion_tokens / span
        return self.display_decode

    def add_tokens(self, count: int, now: float) -> None:
        if count <= 0:
            return
        self.last_token_at = now
        for _ in range(count):
            self.token_times.append(now)
        while self.token_times and now - self.token_times[0] > 2.0:
            self.token_times.popleft()
        if len(self.token_times) >= 2:
            span = max(0.25, min(2.0, now - self.token_times[0]))
            self.decode_rate = min(9999.0, len(self.token_times) / span)
        else:
            self.decode_rate = 0.0

    def ease(self, dt: float) -> None:
        now = time.monotonic()
        if self.streaming and now - self.last_token_at > 1.2:
            self.decode_rate = 0.0
        factor = 1.0 - __import__("math").exp(-7.0 * max(0.0, dt))
        self.display_decode += (self.decode_rate - self.display_decode) * factor

    def toggle_block(self, key: str) -> None:
        if key in self.expanded_blocks:
            self.expanded_blocks.remove(key)
        else:
            self.expanded_blocks.add(key)
        self.fold_rev += 1
        self.render_cache.clear()

    def all_block_keys(self) -> list[str]:
        keys: list[str] = []
        for msg_index, message in enumerate(self.messages):
            for block in parse_message_blocks(message, msg_index):
                if block.kind in {"thought", "code", "html"}:
                    keys.append(block.key)
        return keys

    def expand_all(self) -> None:
        self.expanded_blocks.update(self.all_block_keys())
        self.fold_rev += 1
        self.render_cache.clear()

    def collapse_all(self) -> None:
        self.expanded_blocks.clear()
        self.fold_rev += 1
        self.render_cache.clear()


def start_chat_stream(
    slot: ChatSlot,
    *,
    host: str,
    port: int,
    model: str,
    payload_messages: list[dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 0,
    thinking: str = "",
    thinking_capability: dict[str, Any] | None = None,
) -> threading.Thread:
    """Start an OpenAI-compatible streaming request for ``slot``.

    Network I/O runs in a daemon thread and delivers simple events onto
    ``slot.events``; the UI thread owns all slot/message mutation.
    """
    slot.cancel_event.clear()
    slot.events = __import__("queue").Queue()
    slot.connection = None

    body: dict[str, Any] = {
        "model": model,
        "messages": payload_messages,
        "stream": True,
        "temperature": temperature,
        "stream_options": {"include_usage": True},
        "include_reasoning": True,
        # vLLM extension: each streamed choice carries token_ids for the
        # tokens in that delta, so speculative multi-token chunks are counted
        # accurately in the per-window decode speed instead of as one token.
        "return_token_ids": True,
    }
    if max_tokens > 0:
        body["max_tokens"] = max_tokens
    capability = thinking_capability or {}
    mode = str(thinking or "").strip().lower()
    if capability:
        options = tuple(capability.get("options") or ())
        if capability.get("uses_effort"):
            if mode not in options:
                mode = str(capability.get("default") or "low")
            body["reasoning_effort"] = mode
        else:
            if mode not in options:
                mode = str(capability.get("default") or "off")
            body["chat_template_kwargs"] = {"enable_thinking": mode == "on"}
    elif mode in {"on", "off"}:
        body["chat_template_kwargs"] = {"enable_thinking": mode == "on"}
    raw_body = json.dumps(body).encode("utf-8")

    def worker() -> None:
        events = slot.events
        connection = None
        try:
            connection = http.client.HTTPConnection(host, port, timeout=600)
            slot.connection = connection
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=raw_body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            response = connection.getresponse()
            if response.status >= 400:
                text = response.read().decode("utf-8", "replace")
                try:
                    parsed = json.loads(text)
                    detail = parsed.get("error", {}).get("message") or parsed.get("message") or text
                except (ValueError, AttributeError):
                    detail = text
                events.put({"type": "error", "message": str(detail)[:800]})
                return
            while not slot.cancel_event.is_set():
                try:
                    raw = response.readline()
                except (OSError, socket.timeout) as exc:
                    if slot.cancel_event.is_set():
                        break
                    events.put({"type": "error", "message": str(exc)})
                    return
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                usage = obj.get("usage")
                choices = obj.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    reasoning = (
                        delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or ""
                    )
                    finish = choice.get("finish_reason")
                    token_ids = choice.get("token_ids")
                    if isinstance(token_ids, list):
                        token_count: int | None = len(token_ids)
                    else:
                        token_count = None
                    if content or reasoning or finish or usage or token_count:
                        events.put(
                            {
                                "type": "delta",
                                "content": content,
                                "reasoning": reasoning,
                                "finish": finish,
                                "usage": usage,
                                "token_count": token_count,
                            }
                        )
                elif usage:
                    events.put({"type": "delta", "content": "", "reasoning": "", "finish": None, "usage": usage, "token_count": None})
            events.put({"type": "done", "cancelled": slot.cancel_event.is_set()})
        except Exception as exc:  # noqa: BLE001 - network errors must be shown in the UI
            if slot.cancel_event.is_set():
                events.put({"type": "done", "cancelled": True})
            else:
                events.put({"type": "error", "message": str(exc)[:800]})
        finally:
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass
            if slot.connection is connection:
                slot.connection = None

    thread = threading.Thread(target=worker, name=f"launcher-chat-{slot.index}", daemon=True)
    slot.thread = thread
    slot.streaming = True
    slot.status = "connecting"
    slot.started_at = time.time()
    slot.finished_at = None
    slot.first_token_at = None
    slot.reset_stats()
    slot.started_at = time.time()
    thread.start()
    return thread


# ---------------------------------------------------------------------------
# Benchmark runner (standard single-session, concurrent and real tasks)
# ---------------------------------------------------------------------------

BENCHMARK_ROW_KEYS = (
    "std_4k",
    "std_32k",
    "concurrent_4k",
    "real_code",
    "real_sci",
    "real_scifi",
    "real_wuxia",
)
BENCHMARK_REAL_TASKS = ("real_code", "real_sci", "real_scifi", "real_wuxia")
BENCHMARK_TEST_SETS = ("standard", "concurrent", "real", "long")
BENCHMARK_DEFAULT_SCOPES = ("standard", "concurrent", "real")
BENCHMARK_DEFAULT_SCOPE = ",".join(BENCHMARK_DEFAULT_SCOPES)
BENCHMARK_LONG_OUTPUT_TOKENS = 256
BENCHMARK_LONG_POWER_LEVELS = (
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
)
BENCHMARK_SCOPE_ROWS = {
    "all": BENCHMARK_ROW_KEYS,
    "standard": ("std_4k", "std_32k"),
    "concurrent": ("concurrent_4k",),
    "real": BENCHMARK_REAL_TASKS,
    "long": (),
}
BENCHMARK_REAL_LABEL_KEYS = {
    "real_code": "benchmark_real_code",
    "real_sci": "benchmark_real_sci",
    "real_scifi": "benchmark_real_scifi",
    "real_wuxia": "benchmark_real_wuxia",
}
BENCHMARK_PATTERN_TEXT = " 1 2 3 4"
BENCHMARK_REAL_PROMPT_TARGET = 1900
BENCHMARK_REAL_OUTPUT_CAP = 16384


def _parse_positive_int(value: Any) -> int:
    try:
        number = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def format_benchmark_token_count(tokens: Any) -> str:
    """Format a token count compactly for long-context rows and axes."""
    number = _parse_positive_int(tokens)
    if number <= 0:
        return "—"
    if number >= 1048576 and number % 1048576 == 0:
        return f"{number // 1048576}M"
    if number >= 1024 and number % 1024 == 0:
        return f"{number // 1024}K"
    if number >= 1000000:
        return f"{number / 1000000:g}M"
    if number >= 1000:
        return f"{number / 1000:g}K"
    return str(number)


def normalize_benchmark_scope(scope: Any) -> tuple[str, ...]:
    """Normalize a legacy scope or comma-separated set of benchmark groups."""
    aliases = {
        "standard": "standard",
        "std": "standard",
        "concurrent": "concurrent",
        "conc": "concurrent",
        "con": "concurrent",
        "real": "real",
        "realtasks": "real",
        "real_tasks": "real",
        "long": "long",
        "longcontext": "long",
        "long_context": "long",
    }
    if isinstance(scope, (list, tuple, set, frozenset)):
        raw = [str(item) for item in scope]
    else:
        text = str(scope or "").strip().lower()
        if not text or text == "default":
            raw = list(BENCHMARK_DEFAULT_SCOPES)
        elif text == "all":
            raw = list(BENCHMARK_TEST_SETS)
        else:
            raw = [part for part in re.split(r"[,+\s]+", text) if part]
    if not raw:
        raise ValueError(f"unknown benchmark scope: {scope}")
    chosen: set[str] = set()
    for item in raw:
        canonical = aliases.get(item.lower())
        if canonical is None:
            raise ValueError(f"unknown benchmark scope: {scope}")
        chosen.add(canonical)
    return tuple(group for group in BENCHMARK_TEST_SETS if group in chosen)


def benchmark_long_levels(max_model_len: Any) -> list[dict[str, Any]]:
    """Build the long-context ladder fitting inside the model context."""
    context = _parse_positive_int(max_model_len)
    output = BENCHMARK_LONG_OUTPUT_TOKENS
    if context <= output:
        return []
    max_input = context - output
    if max_input < 1024:
        return []
    levels: list[dict[str, Any]] = []

    def add_level(input_tokens: int, label: str, full_context: bool) -> None:
        levels.append(
            {
                "index": len(levels),
                "input_tokens": int(input_tokens),
                "output_tokens": output,
                "context_tokens": int(context),
                "input_label": label,
                "label": f"{label}/{output}",
                "full_context": bool(full_context),
            }
        )

    for size in BENCHMARK_LONG_POWER_LEVELS:
        if size <= max_input:
            add_level(size, format_benchmark_token_count(size), False)
    if not levels or max_input > levels[-1]["input_tokens"]:
        add_level(max_input, format_benchmark_token_count(context), True)
    return levels
BENCHMARK_CONCURRENCY_MIN = 2
BENCHMARK_CONCURRENCY_MAX = 16
BENCHMARK_TEMPERATURE_MIN = 0.0
BENCHMARK_TEMPERATURE_MAX = 2.0
BENCHMARK_TEMPERATURE_STEP = 0.1
BENCHMARK_THINKING_MUSE_OPTIONS = ("low", "medium", "high", "xhigh")
BENCHMARK_THINKING_TOGGLE_OPTIONS = ("off", "on")
BENCHMARK_THINKING_LABEL_KEYS = {
    "off": "benchmark_thinking_off",
    "on": "benchmark_thinking_on",
    "low": "benchmark_thinking_low",
    "medium": "benchmark_thinking_medium",
    "high": "benchmark_thinking_high",
    "xhigh": "benchmark_thinking_xhigh",
}
BENCHMARK_THINKING_CONTROL_LABEL_KEYS = {
    "off": "benchmark_thinking_control_off",
    "on": "benchmark_thinking_control_on",
    "low": "benchmark_thinking_control_low",
    "medium": "benchmark_thinking_control_medium",
    "high": "benchmark_thinking_control_high",
    "xhigh": "benchmark_thinking_control_xhigh",
}


class BenchmarkError(RuntimeError):
    """Raised when one benchmark measurement cannot be completed."""


class BenchmarkHTTPError(BenchmarkError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = int(status)


class BenchmarkCancelled(RuntimeError):
    """Raised internally when the user cancels a benchmark run."""


@dataclass(frozen=True)
class _BenchmarkText:
    """Deferred localized benchmark string rendered with the current UI language."""

    key: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _BenchmarkJoin:
    """A list of deferred/plain text fragments joined at snapshot time."""

    parts: tuple[Any, ...]
    sep: str = " · "


def _bench_text(key: str, **kwargs: Any) -> _BenchmarkText:
    return _BenchmarkText(key, kwargs)


def _bench_join(parts: Iterable[Any], sep: str = " · ") -> _BenchmarkJoin:
    return _BenchmarkJoin(tuple(parts), sep)


def _render_benchmark_lang(lang: str, value: Any) -> Any:
    """Materialize deferred benchmark messages for ``lang``."""
    if isinstance(value, _BenchmarkText):
        kwargs = {
            key: _render_benchmark_lang(lang, item)
            for key, item in value.kwargs.items()
        }
        return translate(lang, value.key, **kwargs)
    if isinstance(value, _BenchmarkJoin):
        rendered = [_render_benchmark_lang(lang, part) for part in value.parts]
        return value.sep.join(
            str(part) for part in rendered if part not in ("", None)
        )
    if isinstance(value, list):
        return [_render_benchmark_lang(lang, item) for item in value]
    if isinstance(value, dict):
        return {
            key: _render_benchmark_lang(lang, item)
            for key, item in value.items()
        }
    return value


def benchmark_row_label(lang: str, key: str, concurrency: int = 2) -> str:
    if key == "std_4k":
        return translate(lang, "benchmark_std_4k")
    if key == "std_32k":
        return translate(lang, "benchmark_std_32k")
    if key == "concurrent_4k":
        return translate(lang, "benchmark_concurrent_row", count=int(concurrency))
    label_key = BENCHMARK_REAL_LABEL_KEYS.get(key, "")
    return translate(lang, label_key) if label_key else key


def normalize_benchmark_temperature(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = BENCHMARK_TEMPERATURE_MIN
    if not math.isfinite(number):
        number = BENCHMARK_TEMPERATURE_MIN
    number = max(BENCHMARK_TEMPERATURE_MIN, min(BENCHMARK_TEMPERATURE_MAX, number))
    return round(number, 2)


def format_benchmark_temperature(value: Any) -> str:
    number = normalize_benchmark_temperature(value)
    text = f"{number:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def benchmark_thinking_capability(model_family: str, model_name: str = "") -> dict[str, Any]:
    """Return the thinking modes allowed for this model family.

    Muse/Glimmer models cannot disable thinking; they expose reasoning-effort
    levels with ``low`` as the minimum. Other families can toggle thinking
    through ``chat_template_kwargs.enable_thinking``.
    """
    family = (model_family or "").strip().lower()
    text = f"{family} {model_name or ''}".lower()
    if family == "muse_glimmer" or "muse" in text or "glimmer" in text:
        return {
            "options": BENCHMARK_THINKING_MUSE_OPTIONS,
            "default": "low",
            "can_disable": False,
            "uses_effort": True,
        }
    return {
        "options": BENCHMARK_THINKING_TOGGLE_OPTIONS,
        "default": "off",
        "can_disable": True,
        "uses_effort": False,
    }


def benchmark_thinking_mode(model_family: str, model_name: str = "") -> str:
    """Return the default thinking mode for the model family."""
    return str(benchmark_thinking_capability(model_family, model_name).get("default") or "off")


def benchmark_thinking_label(lang: str, mode: str) -> str:
    key = BENCHMARK_THINKING_LABEL_KEYS.get(str(mode or "off"), "benchmark_thinking_off")
    return translate(lang, key)


def benchmark_thinking_control_label(lang: str, mode: str) -> str:
    key = BENCHMARK_THINKING_CONTROL_LABEL_KEYS.get(
        str(mode or "off"), "benchmark_thinking_control_off"
    )
    return translate(lang, key)


def format_benchmark_duration(seconds: float | int | None) -> str:
    if not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or seconds < 0:
        return "—"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    remainder = int(round(seconds - minutes * 60))
    if remainder >= 60:
        minutes += 1
        remainder = 0
    return f"{minutes}m {remainder:02d}s"


def _approx_text_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if "\u3400" <= ch <= "\u9fff")
    other = max(0, len(text) - cjk)
    return max(1, cjk + int(round(other / 3.6)))


def _benchmark_task_prompt_paragraphs(task: str) -> dict[str, Any]:
    """Build a substantial, realistic prompt context for one real task.

    The runner trims the context paragraphs to the token budget measured by the
    server tokenizer, keeping the final instruction intact.
    """
    if task == "real_sci":
        context: list[str] = [
            "Reference note 01: The integral family is I_n = ∫_0^1 x^n e^x dx for nonnegative integers n.",
            "Reference note 02: For integration by parts choose u = x^n and dv = e^x dx, so du = n x^(n-1) dx and v = e^x.",
            "Reference note 03: The integration-by-parts identity is ∫ x^n e^x dx = x^n e^x - n ∫ x^(n-1) e^x dx for n >= 1.",
            "Reference note 04: Applying the boundaries gives I_n = [x^n e^x]_0^1 - n I_(n-1); for n >= 1 the lower boundary term vanishes because 0^n = 0.",
            "Reference note 05: The upper boundary term is 1^n * e^1 = e, so the recurrence simplifies to I_n = e - n I_(n-1).",
            "Reference note 06: The base case is I_0 = ∫_0^1 e^x dx = [e^x]_0^1 = e - 1.",
            "Reference note 07: Every step reduces the exponent by exactly one, so I_5 is reached in five applications of the recurrence.",
            "Reference note 08: Keep the sign in front of the lower boundary term explicit even when it vanishes.",
            "Reference note 09: Write e as the mathematical constant, not as a decimal, in the exact closed form.",
            "Reference note 10: Intermediate exact values may contain integer coefficients multiplied by e and plain integers.",
            "Reference note 11: Check the first reduction I_1 = e - 1*(e - 1) = 1 as a consistency check on the recurrence.",
            "Reference note 12: Check the next reduction I_2 = e - 2*I_1 = e - 2.",
            "Reference note 13: A valid derivation lists I_0, I_1, I_2, I_3, I_4, and I_5 in order.",
            "Reference note 14: Expand each bracket carefully; do not drop a factor of n when multiplying I_(n-1).",
            "Reference note 15: The exact final form should be written as an integer plus an integer multiple of e.",
            "Reference note 16: For a numerical check use e = 2.718281828459045 and keep at least seven decimal digits during evaluation.",
            "Reference note 17: Round the numerical approximation only at the final step; round to six digits after the decimal point.",
            "Reference note 18: A useful sanity bound is 0 < I_5 < 1 because 0 <= x^5 e^x <= e on the interval [0, 1].",
            "Reference note 19: Differentiate the claimed antiderivative to verify that it returns x^5 e^x exactly.",
            "Reference note 20: At x = 0 the polynomial antiderivative equals -120; use the boundary difference F(1) - F(0) to check the sign of the exact result.",
            "Reference note 21: Use display LaTeX equations for every reduction step; keep inline text inside equations short and functional.",
            "Reference note 22: Present the recurrence, each substitution, and the boundary evaluation as separate aligned equations or consecutive display lines.",
            "Reference note 23: Avoid introducing decimal approximations before the exact closed form is stated.",
            "Reference note 24: The final line should state I_5 = exact expression ≈ decimal value.",
            "Reference note 25: Do not change the integration limits during the recurrence; they remain 0 and 1 at every step.",
            "Reference note 26: Do not confuse the Euler number e with a variable; use \\mathrm{e} or a clearly typeset e.",
            "Reference note 27: The product rule check is d/dx (x^5 e^x) = (x^5 + 5 x^4) e^x, which is consistent with the recurrence.",
            "Reference note 28: For a second independent check, integrate by parts in the opposite order only if you keep the boundary terms consistent.",
            "Reference note 29: Show the algebra for the subtraction e - 5 I_4 explicitly rather than stating the answer without intermediate terms.",
            "Reference note 30: Report the result in the order: governing integral, integration-by-parts setup, recurrence applications I_1 through I_5, exact closed form, numerical approximation.",
            "Reference note 31: The recurrence I_n = e - n I_(n-1) is linear in I_(n-1), so each step only requires multiplying the previous exact value by n and subtracting from e.",
            "Reference note 32: Keep parentheses around negative coefficients when multiplying by n; for example, n*(a - b e) expands to n a - n b e.",
            "Reference note 33: The exact coefficient of e alternates in sign as the recurrence is applied, while the constant term accumulates.",
            "Reference note 34: A valid final answer contains no integral signs, no limits, and no unevaluated recurrence.",
            "Reference note 35: When writing the final approximation, include the leading zero before the decimal point and exactly six digits after it.",
            "Reference note 36: Use display math delimiters consistently throughout the derivation and avoid mixing inline and display forms unpredictably.",
            "Reference note 37: Check the arithmetic of I_4 before substituting it into I_5; recompute e - 4 I_3 independently on a second line if useful.",
            "Reference note 38: Do not factor out e prematurely if doing so makes the constant terms harder to track; simplify only after substituting I_4.",
            "Reference note 39: The boundary evaluation is F(1) - F(0) where F(x) is the antiderivative; state both boundary values explicitly.",
            "Reference note 40: If you write a verification line, keep it inside the same LaTeX math output and make it brief; do not add a prose paragraph.",
            "Reference note 41: The numerical check should satisfy 0.39 < I_5 < 0.40, which is a quick guard against sign errors.",
            "Reference note 42: Use the multiplication dot or adjacency consistently in products such as 120 - 44e; do not change symbols midway.",
            "Reference note 43: The label for the setup can be \\text{Integration by parts}, and the label for the recurrence can be \\text{Recurrence}.",
            "Reference note 44: The label for the final result can be \\text{Final result}; keep labels short and inside display math.",
            "Reference note 45: End immediately after the numerical approximation; do not append an explanation of the method or a code block.",
            "Problem statement: Evaluate the definite integral I_5 = ∫_0^1 x^5 e^x dx exactly using integration by parts. Derive the antiderivative recurrence, apply it through all five reductions, substitute the boundaries, simplify the exact closed form, and give a numerical approximation rounded to six decimal places.",
        ]
        instruction = (
            "Using the reference notes and problem statement above, derive the exact "
            "value of I_5 in mathematical form. Output only LaTeX math equations and "
            "brief equation labels: the integration-by-parts setup, each recurrence "
            "step I_1 through I_5, the boundary substitution, the exact closed form, "
            "and the numerical approximation. Do not output Python or NumPy code, "
            "implementation outlines, verification plans, prose commentary, Markdown "
            "headings, or tables."
        )
        return {"context": context, "instruction": instruction}

    if task == "real_code":
        features = (
            "accept a positive integer capacity and raise ValueError for zero, negative, or non-integer values",
            "implement get(key, default=None) in O(1) average time",
            "mark a key as most recently used on every successful get",
            "return default without raising when get is called for a missing key",
            "implement put(key, value) in O(1) average time",
            "update the value and recency order when put receives an existing key",
            "evict the least recently used key when put inserts into a full cache",
            "return the evicted (key, value) pair from put, or None when nothing is evicted",
            "implement delete(key) returning True when an entry was removed and False otherwise",
            "implement clear() to remove all entries and reset the size to zero",
            "implement __len__ and __contains__ in O(1) average time",
            "provide a capacity attribute that cannot be changed to an invalid value",
            "preserve exact recency order when entries are read, updated, or inserted",
            "provide keys() and items() iterators from most recently used to least recently used",
            "provide peek(key, default=None) without changing recency order",
            "support string and integer keys without relying on key ordering",
            "use only the Python standard library and avoid rebuilding the whole cache on every operation",
            "include clear type hints compatible with Python 3.10 and later",
            "keep the implementation deterministic and directly runnable",
        )
        context: list[str] = []
        for index in range(1, 25):
            feature = features[(index - 1) % len(features)]
            context.append(
                f"Requirement {index:02d}: The module must {feature}. Acceptance check "
                f"{index:02d} creates a cache with capacity 3, inserts and reads a small "
                "set of string keys, verifies the resulting most-recent ordering, and "
                "asserts that every public operation completes in constant time on the "
                "average. Edge case check tests a missing key, a duplicate update, and "
                "eviction from a full cache without raising unexpected exceptions. "
                "Keep the behavior deterministic."
            )
        context.append(
            "Project brief: Implement a small production-quality Python package named "
            "lru_cache with a clean public API and concise, readable code. Keep the "
            "module easy to embed in an existing service and use no external libraries. "
            "Do not include a command-line interface, test suite, or design review document."
        )
        instruction = (
            "Based on the requirements and project brief above, write the complete "
            "implementation in one Python module. Output only raw Python source code: "
            "no Markdown code fences, no headings, no prose explanation, no separate "
            "test suite, and no design review. Make the code directly runnable and "
            "keep the algorithm deterministic for tests. Keep the module concise: "
            "the implementation itself is the deliverable."
        )
        return {"context": context, "instruction": instruction}

    if task == "real_scifi":
        context = [
            "The lunar station Selene-4 had been quiet for nine days, and Unit M-7 had "
            "polished the same corridor handrail forty times. The maintenance robot did "
            "not mind the repetition. Its task list was simple: check the oxygen lines, "
            "inspect the solar panels, and keep the floors clean. On the tenth morning, "
            "a soft blue light appeared under the hatch marked STORAGE B. M-7 had no "
            "instruction for that light. It rolled closer, and the light blinked once, "
            "like a signal.",
            "M-7 had served the station for six years. It knew every pipe, every cable, "
            "and every quiet corner of the base. The crew were still asleep in the "
            "habitat ring. Only the robot and the slow hum of the air scrubbers were "
            "awake. Then a small panel beside the hatch slid open. A thin strip of paper "
            "fell onto the floor. M-7 picked it up and read the single line: CHECK THE "
            "NORTH OXYGEN LINE FIRST.",
            "That line made no sense. M-7 had checked the north oxygen line at midnight "
            "and found no fault. Still, the robot followed its programming. It would "
            "check the line again, record the result, and then return to the hatch. The "
            "blue light blinked twice as it rolled away. Behind the wall, something "
            "tapped back from inside STORAGE B, slow and steady, like a hand asking to "
            "be let out.",
        ]
        checks = (
            ("north oxygen line", "pressure", "101.2 kPa", "The result was normal."),
            ("solar panel array A", "surface", "clean and dry", "Power output rose slightly."),
            ("solar panel array B", "cable", "securely connected", "The reading stayed steady."),
            ("water recovery unit", "filter", "clear and clean", "The flow rate matched the log."),
            ("air scrubber one", "fan", "turning smoothly", "The air speed was normal."),
            ("air scrubber two", "seal", "tight and undamaged", "No leak was found."),
            ("corridor lights", "lamp", "bright and steady", "All lights worked."),
            ("storage door", "lock", "closed and locked", "The door did not move."),
            ("floor cleaner", "brush", "free of dust", "The floor was clean."),
            ("oxygen tank one", "valve", "closed and safe", "The tank was full."),
            ("oxygen tank two", "valve", "closed and safe", "The tank was full."),
            ("solar battery one", "charge", "74 percent", "The battery was charging."),
            ("solar battery two", "charge", "71 percent", "The battery was charging."),
            ("water tank one", "level", "82 percent", "The level was stable."),
            ("water tank two", "level", "80 percent", "The level was stable."),
            ("kitchen vent", "screen", "clean and clear", "The vent worked normally."),
            ("sleep pod two", "panel", "closed and quiet", "The pod was unused."),
            ("sleep pod five", "panel", "closed and quiet", "The pod was unused."),
            ("storage shelf A", "box", "marked and sealed", "Nothing was missing."),
            ("storage shelf B", "box", "marked and sealed", "Nothing was missing."),
            ("corridor handrail", "surface", "clean and smooth", "The rail was dry."),
            ("east airlock", "gasket", "soft and sealed", "No leak was found."),
            ("west airlock", "gasket", "soft and sealed", "No leak was found."),
            ("roof antenna", "base", "firm and clear", "The signal was steady."),
            ("solar panel array A", "frame", "tight and straight", "No damage was found."),
            ("oxygen line junction", "joint", "dry and tight", "The pressure held."),
            ("scrubber filter", "mesh", "clean and open", "The airflow was normal."),
            ("tool rack", "clamp", "locked in place", "All tools were present."),
            ("corridor floor", "tile", "flat and clean", "No crack was found."),
            ("storage hatch", "edge", "cool and dry", "The hatch stayed closed."),
        )
        for index in range(1, 31):
            location, part, state, result = checks[index - 1]
            context.append(
                f"Maintenance log {index:02d}: At {6 + index // 4:02d}:"
                f"{(index % 4) * 15:02d}, M-7 checked the {location}. The robot "
                f"inspected the {part} and found it {state}. {result} The robot "
                "recorded the reading and moved on. The station remained quiet."
            )
        instruction = (
            "Continue the science-fiction story directly after the opening's final "
            "sentence (\"...like a hand asking to be let out.\"). Use the maintenance "
            "logs only as background detail; do not repeat, copy, summarize, or write "
            "additional numbered maintenance-log entries. Maintain the same simple, "
            "clear voice, keep the robot, station, and crew details consistent, and write "
            "in English. Use short, clear sentences and a straightforward scene "
            "progression: M-7 checks the north oxygen line, returns to the hatch, and "
            "learns what is behind it. Output only the English prose of the story "
            "continuation, with no heading, preface, notes, translation, Markdown, code, "
            "or non-English text. Bring the scene to a natural stopping point."
        )
        return {"context": context, "instruction": instruction}

    if task == "real_wuxia":
        context = [
            "周六清晨，林晓沿着河边的小路走进城南公园。风里还有一点凉意，但阳光已经"
            "暖了。柳树垂下新绿的枝条，湖面浮着几片刚落的樱花瓣。她把外套搭在长椅上，"
            "慢慢坐了下来。",
            "公园里已经有不少人。一位老人提着鸟笼走过石桥，两个孩子在草地上追一只红"
            "风筝，卖早点的摊子飘来豆浆和油条的香气。林晓从包里拿出一本书，却没有翻开。"
            "她只是看着湖对岸的桃花，想起去年春天母亲也在这里坐过。",
            "这时，一位穿灰色外套的年轻人在长椅另一头坐下。他手里拿着一杯热茶，杯口"
            "冒着白气。两人之间隔着半张长椅，谁也没有说话。过了一会儿，他忽然低头看了"
            "一眼湖面，轻声说：“今年的春天，好像比往年来得早一些。”林晓转过头，看见他"
            "脚边放着一只旧帆布包，包口露出半截画笔。",
        ]
        notes = (
            "湖边的柳树已经发了新芽，颜色很浅",
            "石桥上有位老人提着两只鸟笼慢慢走过",
            "草地上的两个孩子正在放一只红风筝",
            "早点摊的豆浆冒着热气，香味飘得很远",
            "湖面很平，只有几片樱花瓣轻轻打转",
            "长椅旁的迎春花开了，黄色的小花很密",
            "有人在湖边散步，手里牵着一条小狗",
            "远处的亭子里传来几句轻轻的戏曲声",
            "阳光落在书页上，书名却看不太清楚",
            "林晓想起母亲去年春天也喜欢坐在这里",
            "年轻人在包里翻找东西，动作很轻",
            "那杯热茶的白气慢慢散在风里",
            "湖边有一艘小木船，船桨靠在船边",
            "一只麻雀落在长椅背上，停了片刻又飞走",
            "公园门口有人在卖刚摘下的草莓",
            "桃树下的草地被花瓣染成了浅粉色",
            "年轻人抬头看了看天，又低下头",
            "林晓合上手里的书，把它放回包中",
            "风从湖面吹来，带着一点湿润的凉意",
            "远处的钟敲了八下，声音很清楚",
            "老人的鸟笼挂在树枝上，鸟叫了两声",
            "两个孩子跑累了，坐在草地上喝水",
            "卖早点的摊子前排着三四个人",
            "长椅另一头的年轻人轻轻笑了笑",
            "林晓听见画笔碰到帆布包的声音",
            "湖水倒映着柳枝，轻轻晃动",
            "有人把一只纸船放进湖里，慢慢漂远",
            "亭子里的戏曲声停了，公园安静下来",
            "年轻人把茶杯放在长椅上，站起身",
            "他弯腰拿起帆布包，朝林晓点了点头",
            "林晓把书放回包里，抬头看了看河面",
            "远处有孩子在放风筝，笑声断断续续传来",
            "阳光透过柳枝，在小路上落下细碎的光影",
            "年轻人把画板从帆布包里拿出来，又放回去",
            "湖边的长椅上又坐下了一对年轻夫妇",
            "卖早点的摊子开始收摊，豆浆的香味淡了一些",
            "一只白鹭从湖面掠过，落在对岸的浅滩上",
            "林晓站起身，拍了拍外套上的花瓣",
            "年轻人和她并肩沿着湖边慢慢走了一段",
            "风吹过树梢，几片花瓣落在林晓的肩上",
        )
        for index in range(1, 41):
            context.append(
                f"观察札记之{index:02d}：清晨的城南公园里，{notes[index - 1]}。"
                "公园里的声音不大，来往的人都很从容。林晓坐在湖边的长椅上，"
                "偶尔看看湖面，偶尔看看身边的人。春日的阳光慢慢升高，"
                "风吹过树梢，落下一两片花瓣。"
            )
        instruction = (
            "请根据以上开头与观察札记续写一段中文散文。只输出中文散文正文，"
            "不要重复或照抄给出的开头与观察札记，不要写标题、前言、说明、大纲或英文内容，"
            "不要使用 Markdown 或代码块。接着开头最后一句“包口露出半截画笔。”继续写，"
            "情节按这个顺序自然推进：两人先谈湖对岸的桃花，年轻人说自己常来这里画春天，"
            "林晓提到母亲去年也喜欢坐在这里，随后年轻人把画具收进帆布包，起身道别，"
            "林晓重新翻开书。保持平实自然的现代汉语笔调，尽量使用简短、清晰、朴素的句子，"
            "多写具体的动作、声音和景物，少用比喻和复杂长句。合理使用观察札记中的细节，"
            "但不要逐条复述。写到两人自然道别即可停止，不要写成大纲，不要用网络用语。"
        )
        return {"context": context, "instruction": instruction}

    raise BenchmarkError(f"unknown benchmark task: {task}")


def read_project_metadata(root: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    try:
        text = (Path(root) / "PROJECT_RELEASE.env").read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            meta[key] = value
    version = ""
    try:
        lines = (Path(root) / "VERSION").read_text(encoding="utf-8").strip().splitlines()
        if lines:
            version = lines[0].strip()
    except (OSError, IndexError):
        pass
    if version:
        meta["VERSION"] = version
        meta["FORK_RELEASE"] = version
    elif "VERSION" not in meta and "FORK_RELEASE" in meta:
        meta["VERSION"] = meta["FORK_RELEASE"]
    return meta


def _benchmark_parse_root(api_root: str, fallback_port: int | None = None) -> tuple[str, str, int, str]:
    root = str(api_root or "").strip()
    if not root:
        root = f"http://127.0.0.1:{int(fallback_port or 8000)}"
    if "://" not in root:
        root = "http://" + root
    parsed = urllib.parse.urlsplit(root)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    try:
        port = int(parsed.port or (443 if scheme == "https" else 80))
    except ValueError:
        port = 443 if scheme == "https" else 80
    path = parsed.path.rstrip("/")
    return scheme, host, port, path


def _benchmark_cpu_model() -> str:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.processor() or "unknown"
    for raw in text.splitlines():
        if raw.lower().startswith("model name"):
            _, _, value = raw.partition(":")
            if value.strip():
                return value.strip()
    return platform.processor() or "unknown"


def _benchmark_pcie_bandwidth(gen: int | None, width: int | None) -> float | None:
    if not gen or not width:
        return None
    per_lane = {
        1: 0.25,
        2: 0.5,
        3: 0.9846,
        4: 1.969,
        5: 3.938,
        6: 7.877,
    }.get(int(gen))
    if per_lane is None:
        return None
    return round(per_lane * int(width), 2)


def _benchmark_capture_command(args: Sequence[str], timeout: float = 4.0) -> str:
    try:
        result = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if result.returncode != 0:
        return ""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", result.stdout or "")
    return text.strip()


class BenchmarkRunner:
    """Run throughput measurements in a daemon thread and expose snapshots."""

    def __init__(
        self,
        *,
        root: Path,
        log_dir: Path,
        api_root: str,
        model: str,
        model_family: str = "",
        config_snapshot: dict[str, Any] | None = None,
        profile: str = "",
        lang: str = "en",
        concurrency: int = 2,
        thinking: str | None = None,
        temperature: float = 0.0,
        max_seqs: int | None = None,
        timeout: float = 1800.0,
    ):
        self.root = Path(root).resolve()
        self.log_dir = Path(log_dir)
        self.api_root = str(api_root)
        self.model = str(model or "model")
        self.model_family = str(model_family or "")
        self.config_snapshot = copy.deepcopy(config_snapshot or {})
        self.profile = str(profile or self.config_snapshot.get("profile", "") or "")
        self.lang = "zh" if str(lang).startswith("zh") else "en"
        values = (
            self.config_snapshot.get("values")
            if isinstance(self.config_snapshot.get("values"), dict)
            else {}
        )
        model_text = f"{self.model} {values.get('MODEL_DIR', '')}"
        self.thinking_capability = benchmark_thinking_capability(self.model_family, model_text)
        allowed_thinking = tuple(self.thinking_capability.get("options") or ())
        selected_thinking = str(thinking if thinking is not None else self.thinking_capability.get("default") or "off")
        if selected_thinking not in allowed_thinking:
            selected_thinking = str(self.thinking_capability.get("default") or "off")
        self.thinking = selected_thinking
        self.temperature = normalize_benchmark_temperature(temperature)
        if max_seqs is None:
            raw_max_seqs = values.get("MAX_NUM_SEQS", 1)
            try:
                max_seqs = int(raw_max_seqs)
            except (TypeError, ValueError):
                max_seqs = 1
        self.max_num_seqs = max(1, int(max_seqs))
        self.context_length = _parse_positive_int(values.get("MAX_MODEL_LEN"))
        self.long_levels = benchmark_long_levels(self.context_length)
        self._selected_groups: tuple[str, ...] = tuple(BENCHMARK_DEFAULT_SCOPES)
        self._long_rows: list[dict[str, Any]] = []
        self.concurrent_supported = self.max_num_seqs >= BENCHMARK_CONCURRENCY_MIN
        self.max_concurrency = (
            min(BENCHMARK_CONCURRENCY_MAX, self.max_num_seqs)
            if self.concurrent_supported
            else 1
        )
        if self.concurrent_supported:
            try:
                requested_concurrency = int(concurrency or BENCHMARK_CONCURRENCY_MIN)
            except (TypeError, ValueError):
                requested_concurrency = BENCHMARK_CONCURRENCY_MIN
            self.concurrency = max(
                BENCHMARK_CONCURRENCY_MIN,
                min(self.max_concurrency, requested_concurrency),
            )
        else:
            self.concurrency = 1
        self.timeout = float(timeout)
        self.scheme, self.host, self.port, self.root_prefix = _benchmark_parse_root(self.api_root)
        self.api_prefix = self.root_prefix.rstrip("/")
        if not self.api_prefix.endswith("/v1"):
            self.api_prefix += "/v1"
        self.nonce = time.strftime("%Y%m%d-%H%M%S", time.localtime())
        self._lock = threading.Lock()
        self._conn_lock = threading.Lock()
        self._connections: set[Any] = set()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._logs: list[Any] = []
        self._rows: dict[str, dict[str, Any]] = {}
        self._environment: dict[str, Any] = {}
        self._tokenize_cache: dict[tuple[str, bool], dict[str, Any]] = {}
        self._tokenize_unavailable = False
        self._tokenize_checked = False
        self._tokenizer_noted = False
        self._state: dict[str, Any] = {
            "running": False,
            "done": False,
            "cancelled": False,
            "error": "",
            "started": 0.0,
            "finished": 0.0,
            "scope": "",
            "current": "",
            "step": 0,
            "step_total": 0,
            "completed": 0,
            "concurrency": self.concurrency,
            "max_num_seqs": self.max_num_seqs,
            "max_concurrency": self.max_concurrency,
            "concurrent_supported": self.concurrent_supported,
            "context_length": self.context_length,
            "long_selected": False,
            "thinking": self.thinking,
            "temperature": self.temperature,
            "lang": self.lang,
            "model": self.model,
            "api_root": self.api_root,
                    "profile": self.profile,
                }

    def _resolve_context_length(self) -> int:
        if self.context_length > 0:
            return self.context_length
        info = self._try_tokenize(BENCHMARK_PATTERN_TEXT, False)
        if isinstance(info, dict):
            value = _parse_positive_int(info.get("max_model_len"))
            if value > 0:
                self.context_length = value
        return self.context_length

    # -- lifecycle -----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(self._state.get("running"))

    def start(self, scope: Any = "default") -> bool:
        groups = normalize_benchmark_scope(scope)
        with self._lock:
            if self._state.get("running"):
                return False
            self._cancel_event.clear()
            self._logs = []
            self._rows = {
                key: self._new_row(key, key in BENCHMARK_SCOPE_ROWS["all"] and any(
                    key in BENCHMARK_SCOPE_ROWS.get(group, ()) for group in groups
                ))
                for key in BENCHMARK_ROW_KEYS
            }
            self._selected_groups = groups
            self._long_rows = self._build_long_rows("long" in groups)
            self._environment = {}
            self._state.update(
                running=True,
                done=False,
                cancelled=False,
                error="",
                started=time.time(),
                finished=0.0,
                scope=",".join(groups),
                current="",
                step=0,
                step_total=self._plan_steps(groups, self.long_levels),
                completed=0,
                lang=self.lang,
                concurrency=self.concurrency,
                max_num_seqs=self.max_num_seqs,
                max_concurrency=self.max_concurrency,
                concurrent_supported=self.concurrent_supported,
                context_length=self.context_length,
                long_selected="long" in groups,
                thinking=self.thinking,
                temperature=self.temperature,
            )
        self._thread = threading.Thread(
            target=self._run,
            args=(groups,),
            name="launcher-console-benchmark",
            daemon=True,
        )
        self._thread.start()
        return True

    def cancel(self) -> None:
        if not self.is_running:
            return
        self._cancel_event.set()
        self._log(_bench_text("benchmark_progress_cancelling"))
        with self._conn_lock:
            connections = list(self._connections)
        for connection in connections:
            try:
                sock = getattr(connection, "sock", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                connection.close()
            except OSError:
                pass

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            return bool(self._state.get("done"))

    def snapshot(self, lang: str | None = None) -> dict[str, Any]:
        resolved_lang = (
            "zh"
            if str(lang if lang is not None else self.lang).startswith("zh")
            else "en"
        )
        with self._lock:
            rows: list[dict[str, Any]] = []
            for key in BENCHMARK_ROW_KEYS:
                row = self._rows.get(key)
                if row is None:
                    row = self._new_row(key, False)
                item = _render_benchmark_lang(resolved_lang, copy.deepcopy(row))
                item["label"] = benchmark_row_label(
                    resolved_lang, key, self.concurrency
                )
                rows.append(item)
            long_rows = []
            for row in self._long_rows:
                long_rows.append(
                    _render_benchmark_lang(resolved_lang, copy.deepcopy(row))
                )
            state = _render_benchmark_lang(resolved_lang, copy.deepcopy(self._state))
            state.update(
                rows=rows,
                long=long_rows,
                logs=[
                    _render_benchmark_lang(resolved_lang, entry)
                    for entry in list(self._logs)
                ],
                environment=copy.deepcopy(self._environment),
                root=str(self.root),
                log_dir=str(self.log_dir),
                model=self.model,
                api_root=self.api_root,
                profile=self.profile,
                lang=resolved_lang,
                concurrency=self.concurrency,
                thinking=self.thinking,
                context_length=self.context_length,
            )
            return state

    # -- state helpers -------------------------------------------------------

    def _plan_steps(
        self,
        groups: Sequence[str] | set[str] | tuple[str, ...],
        long_levels: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        selected = set(groups)
        steps = 0
        if "standard" in selected:
            steps += 5  # warm-up + 3x 4K/128 + 32K/512
        if "concurrent" in selected and self.concurrent_supported:
            steps += 1
        if "real" in selected:
            steps += len(BENCHMARK_REAL_TASKS)
        if "long" in selected:
            levels = list(long_levels if long_levels is not None else self.long_levels)
            steps += max(1, len(levels))
        return steps

    def _new_row(self, key: str, selected: bool = False) -> dict[str, Any]:
        is_concurrent = key == "concurrent_4k"
        status = "pending" if selected else "skipped"
        note = ""
        if (
            key == "concurrent_4k"
            and selected
            and not self.concurrent_supported
        ):
            status = "skipped"
            note = _bench_text(
                "benchmark_note_concurrent_disabled",
                max_seqs=self.max_num_seqs,
            )
        return {
            "key": key,
            "group": (
                "concurrent"
                if is_concurrent
                else "real"
                if key in BENCHMARK_REAL_TASKS
                else "standard"
            ),
            "selected": selected,
            "status": status,
            "prefill_tok_s": None,
            "decode_tok_s": None,
            "decode_aggregate_tok_s": None,
            "thinking_tok_s": None,
            "reasoning_tokens": 0,
            "content_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "requested_prompt_tokens": 0,
            "requested_completion_tokens": 0,
            "total_prompt_tokens": 0,
            "concurrency": self.concurrency if is_concurrent else 1,
            "runs": [],
            "note": note,
            "error": "",
            "verified": None,
            "thinking": self.thinking if key in BENCHMARK_REAL_TASKS else "",
            "finish_reason": "",
            "shared_decode_s": None,
            "token_fallback": False,
        }

    def _log(self, text: Any) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime())
        line = _bench_join((f"[{stamp}] ", text), sep="")
        with self._lock:
            self._logs.append(line)
            if len(self._logs) > 200:
                del self._logs[:-200]

    def _begin_step(self, label: Any) -> None:
        with self._lock:
            completed = int(self._state.get("completed", 0))
            self._state["current"] = label
            self._state["step"] = min(int(self._state.get("step_total", 0)) or completed + 1, completed + 1)

    def _end_step(self) -> None:
        with self._lock:
            completed = int(self._state.get("completed", 0)) + 1
            self._state["completed"] = completed
            self._state["step"] = completed

    def _update_row(self, key: str, fields: dict[str, Any]) -> None:
        with self._lock:
            row = self._rows.setdefault(key, self._new_row(key, False))
            row.update(fields)

    def _build_long_rows(self, selected: bool) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for level in self.long_levels:
            rows.append(
                {
                    "key": f"long_{level['index']}",
                    "group": "long",
                    "label": level["label"],
                    "input_label": level["input_label"],
                    "selected": bool(selected),
                    "status": "pending" if selected else "skipped",
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "engine_step_ms": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "requested_prompt_tokens": int(level["input_tokens"]),
                    "requested_completion_tokens": int(level["output_tokens"]),
                    "context_tokens": int(level["context_tokens"]),
                    "full_context": bool(level.get("full_context")),
                    "runs": [],
                    "note": "",
                    "error": "",
                    "verified": None,
                    "finish_reason": "",
                    "token_fallback": False,
                }
            )
        if not rows and selected:
            rows.append(
                {
                    "key": "long_0",
                    "group": "long",
                    "label": "—",
                    "input_label": "—",
                    "selected": True,
                    "status": "skipped",
                    "prefill_tok_s": None,
                    "decode_tok_s": None,
                    "engine_step_ms": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "requested_prompt_tokens": 0,
                    "requested_completion_tokens": BENCHMARK_LONG_OUTPUT_TOKENS,
                    "context_tokens": self.context_length,
                    "full_context": False,
                    "runs": [],
                    "note": _bench_text("benchmark_note_long_unavailable"),
                    "error": "",
                    "verified": None,
                    "finish_reason": "",
                    "token_fallback": False,
                }
            )
        return rows

    def _update_long_row(self, index: int, fields: dict[str, Any]) -> None:
        with self._lock:
            if 0 <= index < len(self._long_rows):
                self._long_rows[index].update(fields)

    def _failed_row(self, key: str, error: str) -> dict[str, Any]:
        return {
            "status": "failed",
            "error": str(error)[:500],
            "note": "",
        }

    # -- low level HTTP / SSE ------------------------------------------------

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def _http_json(self, path: str, payload: dict[str, Any], timeout: float = 20.0) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        connection = self._new_connection(timeout)
        response = None
        try:
            connection.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
            response = connection.getresponse()
            raw = response.read()
            if response.status >= 400:
                detail = raw.decode("utf-8", "replace")[:600]
                try:
                    parsed = json.loads(raw.decode("utf-8", "replace"))
                    detail = (
                        parsed.get("error", {}).get("message")
                        or parsed.get("message")
                        or detail
                    )
                except (ValueError, AttributeError):
                    pass
                raise BenchmarkHTTPError(response.status, str(detail)[:600])
            try:
                return json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError as exc:
                raise BenchmarkError(f"invalid JSON response from {path}: {exc}") from exc
        except BenchmarkError:
            raise
        except (OSError, http.client.HTTPException, socket.timeout) as exc:
            raise BenchmarkError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            try:
                connection.close()
            except OSError:
                pass

    def _tokenize(self, prompt: str, add_special_tokens: bool = False) -> dict[str, Any]:
        key = (str(prompt), bool(add_special_tokens))
        cached = self._tokenize_cache.get(key)
        if cached is not None:
            return cached
        if self._tokenize_unavailable:
            raise BenchmarkError("tokenizer endpoint unavailable")
        payload = {
            "model": self.model,
            "prompt": str(prompt),
            "add_special_tokens": bool(add_special_tokens),
        }
        candidates: list[str] = []
        for candidate in (
            f"{self.api_prefix}/tokenize",
            f"{self.root_prefix.rstrip('/')}/tokenize" if self.root_prefix.rstrip("/") else "/tokenize",
        ):
            if candidate not in candidates:
                candidates.append(candidate)
        last_error: Exception | None = None
        for path in candidates:
            try:
                result = self._http_json(path, payload, timeout=30.0)
            except BenchmarkHTTPError as exc:
                if exc.status in {404, 405, 501}:
                    last_error = exc
                    continue
                self._tokenize_unavailable = True
                raise BenchmarkError(f"tokenizer request failed: {exc}") from exc
            except BenchmarkError as exc:
                last_error = exc
                self._tokenize_unavailable = True
                raise BenchmarkError(f"tokenizer request failed: {exc}") from exc
            tokens_value = result.get("tokens")
            tokens: list[int] = []
            if isinstance(tokens_value, list) and all(isinstance(item, int) for item in tokens_value):
                tokens = list(tokens_value)
            count_value = result.get("count")
            try:
                count = int(count_value) if count_value is not None else len(tokens)
            except (TypeError, ValueError):
                count = len(tokens)
            if count < 0:
                count = len(tokens)
            info = {
                "count": count,
                "tokens": tokens,
                "max_model_len": result.get("max_model_len"),
            }
            self._tokenize_cache[key] = info
            self._tokenize_checked = True
            return info
        self._tokenize_unavailable = True
        self._tokenize_checked = True
        raise BenchmarkError(f"tokenizer endpoint unavailable: {last_error or 'not found'}")

    def _try_tokenize(self, prompt: str, add_special_tokens: bool = False) -> dict[str, Any] | None:
        try:
            return self._tokenize(prompt, add_special_tokens)
        except BenchmarkError:
            return None

    def _note_tokenizer_fallback(self) -> None:
        if self._tokenizer_noted:
            return
        self._tokenizer_noted = True
        self._log(_bench_text("benchmark_note_tokenizer_fallback"))

    def _stream_once(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
        collect_ids: bool = True,
    ) -> dict[str, Any]:
        cancel = cancel_event or self._cancel_event
        if cancel.is_set():
            raise BenchmarkCancelled()
        body = json.dumps(payload).encode("utf-8")
        connection = self._new_connection(self.timeout)
        response = None
        with self._conn_lock:
            self._connections.add(connection)
        request_start = time.perf_counter()
        headers_at: float | None = None
        first_token_at: float | None = None
        last_token_at: float | None = None
        events: list[tuple[float, int]] = []
        reasoning_events: list[tuple[float, int]] = []
        content_events: list[tuple[float, int]] = []
        reasoning_token_count = 0
        content_token_count = 0
        token_ids_all: list[int] = []
        prompt_token_ids: list[int] | None = None
        usage: dict[str, Any] | None = None
        server_metrics: dict[str, Any] | None = None
        finish_reason = ""
        stream_done = False
        token_fallback = False
        total_tokens = 0
        first_batch_tokens = 0
        try:
            connection.request(
                "POST",
                path,
                body=body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            response = connection.getresponse()
            headers_at = time.perf_counter()
            if response.status >= 400:
                raw = response.read().decode("utf-8", "replace")
                detail = raw[:600]
                try:
                    parsed = json.loads(raw)
                    detail = (
                        parsed.get("error", {}).get("message")
                        or parsed.get("message")
                        or detail
                    )
                except (ValueError, AttributeError):
                    pass
                raise BenchmarkError(f"HTTP {response.status}: {str(detail)[:600]}")
            is_chat = path.endswith("/chat/completions")
            muse_chat_raw = is_chat and (
                str(self.model_family or "").strip().lower() == "muse_glimmer"
                or "muse" in self.model.lower()
                or "muse"
                in str(
                    (self.config_snapshot.get("values") or {}).get("MODEL_DIR", "")
                ).lower()
            )
            muse_raw_active = False
            muse_raw_channel = "reasoning"
            muse_raw_head = ""
            muse_raw_tail = ""
            while True:
                if cancel.is_set():
                    raise BenchmarkCancelled()
                try:
                    raw = response.readline()
                except (OSError, socket.timeout, http.client.HTTPException) as exc:
                    if cancel.is_set():
                        raise BenchmarkCancelled() from exc
                    raise BenchmarkError(f"stream read failed: {exc}") from exc
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    stream_done = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                usage_value = obj.get("usage")
                if isinstance(usage_value, dict):
                    usage = usage_value
                metrics_value = obj.get("metrics")
                if isinstance(metrics_value, dict):
                    server_metrics = metrics_value
                prompt_ids_value = obj.get("prompt_token_ids")
                if (
                    isinstance(prompt_ids_value, list)
                    and prompt_ids_value
                    and all(isinstance(item, int) for item in prompt_ids_value)
                ):
                    prompt_token_ids = list(prompt_ids_value)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    continue
                finish = choice.get("finish_reason")
                if finish:
                    finish_reason = str(finish)
                if is_chat:
                    delta = choice.get("delta") or {}
                    if not isinstance(delta, dict):
                        delta = {}
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if muse_chat_raw and reasoning and not content:
                        if not muse_raw_active:
                            if len(muse_raw_head) < 64:
                                muse_raw_head += str(reasoning)
                            if MUSE_RAW_SELF_RE.match(muse_raw_head):
                                muse_raw_active = True
                                muse_raw_channel = "reasoning"
                                muse_raw_tail = muse_raw_head[-48:]
                        if muse_raw_active:
                            window = muse_raw_tail + str(reasoning)
                            if (
                                muse_raw_channel != "content"
                                and MUSE_RAW_USER_RE.search(window)
                            ):
                                muse_raw_channel = "content"
                            muse_raw_tail = window[-48:]
                            if muse_raw_channel == "content":
                                content = reasoning
                                reasoning = ""
                    text = ""
                    token_ids = choice.get("token_ids")
                    if not isinstance(token_ids, list):
                        token_ids = delta.get("token_ids")
                else:
                    delta = {}
                    text = choice.get("text") or ""
                    content = ""
                    reasoning = ""
                    token_ids = choice.get("token_ids")
                tokens: int | None = None
                if isinstance(token_ids, list):
                    if token_ids:
                        tokens = len(token_ids)
                        if collect_ids and all(isinstance(item, int) for item in token_ids):
                            token_ids_all.extend(token_ids)
                    elif text or content or reasoning:
                        tokens = 1
                        token_fallback = True
                    else:
                        tokens = 0
                elif text or content or reasoning:
                    tokens = 1
                    token_fallback = True
                if tokens and tokens > 0:
                    now = time.perf_counter()
                    if first_token_at is None:
                        first_token_at = now
                        first_batch_tokens = int(tokens)
                    last_token_at = now
                    events.append((now, int(tokens)))
                    total_tokens += int(tokens)
                    reasoning_tokens_chunk = 0
                    content_tokens_chunk = 0
                    if is_chat:
                        if reasoning and content and tokens >= 2:
                            r_weight = max(1, len(str(reasoning)))
                            c_weight = max(1, len(str(content)))
                            reasoning_tokens_chunk = int(
                                round(tokens * r_weight / (r_weight + c_weight))
                            )
                            reasoning_tokens_chunk = max(
                                1, min(tokens - 1, reasoning_tokens_chunk)
                            )
                            content_tokens_chunk = tokens - reasoning_tokens_chunk
                        elif reasoning and not content:
                            reasoning_tokens_chunk = tokens
                        elif content:
                            content_tokens_chunk = tokens
                    else:
                        content_tokens_chunk = tokens
                    if reasoning_tokens_chunk > 0:
                        reasoning_events.append((now, int(reasoning_tokens_chunk)))
                        reasoning_token_count += int(reasoning_tokens_chunk)
                    if content_tokens_chunk > 0:
                        content_events.append((now, int(content_tokens_chunk)))
                        content_token_count += int(content_tokens_chunk)
        except BenchmarkCancelled:
            raise
        except BenchmarkError:
            if cancel.is_set():
                raise BenchmarkCancelled()
            raise
        except (OSError, socket.timeout, http.client.HTTPException) as exc:
            if cancel.is_set():
                raise BenchmarkCancelled() from exc
            raise BenchmarkError(f"request failed: {exc}") from exc
        finally:
            if response is not None:
                try:
                    response.close()
                except OSError:
                    pass
            with self._conn_lock:
                self._connections.discard(connection)
            try:
                connection.close()
            except OSError:
                pass
        if cancel.is_set():
            raise BenchmarkCancelled()
        if not stream_done and not finish_reason:
            raise BenchmarkError("stream ended without completion marker")
        usage_dict = usage or {}
        usage_reasoning: int | None = None
        details = usage_dict.get("completion_tokens_details")
        if isinstance(details, dict):
            value = details.get("reasoning_tokens")
            if isinstance(value, (int, float)):
                usage_reasoning = int(value)
        return {
            "request_start": request_start,
            "headers_at": headers_at,
            "first_token_at": first_token_at,
            "last_token_at": last_token_at,
            "events": events,
            "reasoning_events": reasoning_events,
            "content_events": content_events,
            "reasoning_token_count": reasoning_token_count,
            "content_token_count": content_token_count,
            "token_count": total_tokens,
            "first_batch_tokens": first_batch_tokens,
            "token_ids_all": token_ids_all,
            "prompt_token_ids": prompt_token_ids,
            "usage": usage_dict,
            "server_metrics": server_metrics or {},
            "usage_reasoning_tokens": usage_reasoning,
            "finish_reason": finish_reason,
            "stream_done": stream_done,
            "token_fallback": token_fallback,
        }

    # -- prompt / metric helpers ---------------------------------------------

    def _build_repeat_prompt(
        self,
        variant: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> dict[str, Any]:
        pattern_info = self._try_tokenize(BENCHMARK_PATTERN_TEXT, False)
        prefix_info = self._try_tokenize(f"{variant}\n", False)
        pattern = list(pattern_info.get("tokens") or []) if pattern_info else []
        prefix = list(prefix_info.get("tokens") or []) if prefix_info else []
        if (
            pattern
            and prompt_tokens - len(prefix) >= len(pattern)
            and completion_tokens > 0
        ):
            filler = prompt_tokens - len(prefix)
            count = filler + completion_tokens
            repeated = (pattern * ((count + len(pattern) - 1) // len(pattern)))[:count]
            return {
                "prompt": prefix + repeated[:filler],
                "expected": repeated[filler:],
                "prompt_tokens": prompt_tokens,
                "exact": True,
            }
        self._note_tokenizer_fallback()
        per_pattern = len(pattern)
        if not per_pattern and pattern_info is not None:
            per_pattern = int(pattern_info.get("count") or 0)
        per_pattern = per_pattern or 4
        target = max(1, int(prompt_tokens))
        repeats = max(1, (target - max(0, len(prefix))) // max(1, per_pattern))
        text = f"{variant}\n" + BENCHMARK_PATTERN_TEXT * repeats
        return {
            "prompt": text,
            "expected": None,
            "prompt_tokens": target,
            "exact": False,
        }

    def _fit_real_prompt(self, task: str) -> tuple[str, int | None]:
        data_for_task = _benchmark_task_prompt_paragraphs(task)
        context: list[str] = list(data_for_task.get("context") or [])
        instruction = str(data_for_task.get("instruction") or "")
        target = BENCHMARK_REAL_PROMPT_TARGET

        def build(selected: int) -> str:
            parts: list[str] = []
            if selected > 0:
                parts.extend(context[:selected])
            parts.append(instruction)
            return "\n\n".join(parts)

        full_prompt = build(len(context))
        full_info = self._try_tokenize(full_prompt, False)
        if full_info is not None:
            full_count = int(full_info.get("count") or 0)
            if full_count <= target:
                return full_prompt, full_count
            low, high = 0, len(context)
            best_count = 0
            # Find the largest context prefix that fits the token budget.
            while low <= high:
                middle = (low + high) // 2
                info = self._try_tokenize(build(middle), False)
                count = int(info.get("count") or 0) if info is not None else 0
                if count <= target:
                    best_count = count
                    low = middle + 1
                else:
                    high = middle - 1
            return build(max(0, high)), best_count
        self._note_tokenizer_fallback()
        char_limit = 2600 if task == "real_wuxia" else 6800
        selected: list[str] = []
        used = len(instruction) + 4
        for paragraph in context:
            extra = len(paragraph) + 2
            if selected and used + extra > char_limit:
                break
            selected.append(paragraph)
            used += extra
        prompt = build(len(selected))
        return prompt, None

    @staticmethod
    def _rate_from_events(
        events: Sequence[tuple[float, int]],
    ) -> tuple[int, float | None, float | None]:
        if len(events) >= 2:
            tokens = sum(int(count) for _, count in events[1:])
            seconds = max(float(events[-1][0]) - float(events[0][0]), 1e-9)
            if tokens > 0:
                return tokens, seconds, tokens / seconds
        return 0, None, None

    @staticmethod
    def _prefill_timing(stream: dict[str, Any]) -> tuple[float | None, str]:
        """Return prefill TTFT seconds and its timing source."""
        metrics = stream.get("server_metrics")
        if isinstance(metrics, dict):
            raw_ttft = metrics.get("time_to_first_token_ms")
            if (
                isinstance(raw_ttft, (int, float))
                and math.isfinite(float(raw_ttft))
                and float(raw_ttft) > 0
            ):
                return float(raw_ttft) / 1000.0, "engine"
        first_at = stream.get("first_token_at")
        headers_at = stream.get("headers_at")
        start = (
            headers_at
            if isinstance(headers_at, (int, float))
            else stream.get("request_start")
        )
        if isinstance(first_at, (int, float)) and isinstance(start, (int, float)):
            return float(first_at) - float(start), "headers"
        return None, ""

    @staticmethod
    def _engine_step_ms(stream: dict[str, Any]) -> float | None:
        """Estimate one engine iteration from stream event spacing."""
        events = stream.get("events") or []
        if len(events) < 2:
            return None
        span_ms = (float(events[-1][0]) - float(events[0][0])) * 1000.0
        if not math.isfinite(span_ms) or span_ms <= 0:
            return None
        steps: int | None = None
        metrics = stream.get("server_metrics")
        spec = (
            metrics.get("speculative_decoding")
            if isinstance(metrics, dict)
            else None
        )
        if isinstance(spec, dict):
            raw_steps = spec.get("num_spec_steps")
            if (
                isinstance(raw_steps, (int, float))
                and math.isfinite(float(raw_steps))
                and int(raw_steps) > 0
            ):
                steps = int(raw_steps)
        if steps is None:
            steps = len(events) - 1
        if steps <= 0:
            return None
        return span_ms / steps

    @staticmethod
    def _spec_acceptance(stream: dict[str, Any]) -> tuple[float | None, float | None]:
        """Read speculative draft acceptance rate and mean length from stream metrics."""
        metrics = stream.get("server_metrics")
        spec = (
            metrics.get("speculative_decoding")
            if isinstance(metrics, dict)
            else None
        )
        if not isinstance(spec, dict):
            return None, None
        raw_rate = spec.get("draft_acceptance_rate")
        rate = (
            float(raw_rate)
            if isinstance(raw_rate, (int, float))
            and math.isfinite(float(raw_rate))
            and 0.0 <= float(raw_rate) <= 1.0
            else None
        )
        raw_length = spec.get("mean_acceptance_length")
        length = (
            float(raw_length)
            if isinstance(raw_length, (int, float))
            and math.isfinite(float(raw_length))
            and float(raw_length) > 0
            else None
        )
        return rate, length

    def _chat_split_metrics(
        self,
        stream: dict[str, Any],
        completion_tokens: int,
    ) -> dict[str, Any]:
        """Measure body/content and reasoning-chain decode separately when present."""
        events = stream.get("events") or []
        reasoning_events = stream.get("reasoning_events") or []
        content_events = stream.get("content_events") or []
        usage_reasoning = stream.get("usage_reasoning_tokens")
        if isinstance(usage_reasoning, (int, float)) and (
            int(usage_reasoning) > 0 or not reasoning_events
        ):
            reasoning_tokens = max(0, int(usage_reasoning))
        else:
            reasoning_tokens = int(stream.get("reasoning_token_count") or 0)
        reasoning_active = bool(reasoning_tokens > 0 or reasoning_events)
        if reasoning_active:
            if isinstance(usage_reasoning, (int, float)) and int(usage_reasoning) == reasoning_tokens:
                content_tokens = max(0, int(completion_tokens) - reasoning_tokens)
            else:
                content_tokens = int(
                    stream.get("content_token_count")
                    or max(0, int(completion_tokens) - reasoning_tokens)
                )
            decode_tokens, decode_s, decode_tok_s = self._rate_from_events(content_events)
            thinking_rate_tokens, thinking_s, thinking_tok_s = self._rate_from_events(reasoning_events)
        else:
            content_tokens = max(0, int(completion_tokens))
            decode_tokens, decode_s, decode_tok_s = self._rate_from_events(events)
            thinking_rate_tokens, thinking_s, thinking_tok_s = 0, None, None
        return {
            "decode_tok_s": decode_tok_s,
            "decode_tokens": decode_tokens,
            "decode_s": decode_s,
            "thinking_tok_s": thinking_tok_s,
            "reasoning_tokens": reasoning_tokens,
            "content_tokens": content_tokens,
            "thinking_rate_tokens": thinking_rate_tokens,
            "thinking_s": thinking_s,
        }

    def _single_metrics(
        self,
        stream: dict[str, Any],
        *,
        expected_ids: list[int] | None,
        target_prompt_tokens: int,
        target_completion_tokens: int,
    ) -> dict[str, Any]:
        usage = stream.get("usage") or {}
        raw_prompt = usage.get("prompt_tokens")
        raw_completion = usage.get("completion_tokens")
        try:
            prompt_tokens = int(raw_prompt) if raw_prompt is not None else int(target_prompt_tokens)
        except (TypeError, ValueError):
            prompt_tokens = int(target_prompt_tokens)
        try:
            completion_tokens = int(raw_completion) if raw_completion is not None else int(stream.get("token_count") or target_completion_tokens)
        except (TypeError, ValueError):
            completion_tokens = int(stream.get("token_count") or target_completion_tokens)
        events = stream.get("events") or []
        ttft, prefill_source = self._prefill_timing(stream)
        prefill_tok_s = (
            prompt_tokens / ttft
            if isinstance(ttft, (int, float)) and ttft > 0 and prompt_tokens > 0
            else None
        )
        decode_tokens, decode_s, decode_tok_s = self._rate_from_events(events)
        verified: bool | None = None
        if expected_ids is not None:
            ids = stream.get("token_ids_all") or []
            verified = (
                ids == expected_ids
                and prompt_tokens == int(target_prompt_tokens)
                and completion_tokens == int(target_completion_tokens)
            )
        return {
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_tok_s,
            "decode_tokens": decode_tokens,
            "decode_s": decode_s,
            "engine_step_ms": self._engine_step_ms(stream),
            "thinking_tok_s": None,
            "reasoning_tokens": 0,
            "content_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "ttft_s": ttft,
            "prefill_source": prefill_source,
            "verified": verified,
            "token_fallback": bool(stream.get("token_fallback")),
            "finish_reason": str(stream.get("finish_reason") or ""),
        }

    def _synthetic_sample(
        self,
        tag: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> dict[str, Any]:
        variant = f"bench-{self.nonce}-{tag}"
        built = self._build_repeat_prompt(variant, prompt_tokens, completion_tokens)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": built["prompt"],
            "max_tokens": int(completion_tokens),
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        verify_expected = built["expected"] if self.temperature == 0.0 else None
        stream = self._stream_once(
            f"{self.api_prefix}/completions",
            payload,
            cancel_event=self._cancel_event,
            collect_ids=bool(verify_expected is not None),
        )
        metrics = self._single_metrics(
            stream,
            expected_ids=verify_expected,
            target_prompt_tokens=prompt_tokens,
            target_completion_tokens=completion_tokens,
        )
        metrics["exact_prompt"] = bool(built.get("exact"))
        metrics["requested_prompt_tokens"] = int(prompt_tokens)
        metrics["requested_completion_tokens"] = int(completion_tokens)
        return metrics

    def _row_note(
        self, metrics: dict[str, Any], extras: Sequence[Any] = ()
    ) -> _BenchmarkJoin:
        parts: list[Any] = [part for part in extras if part]
        engine_step = metrics.get("engine_step_ms")
        if isinstance(engine_step, (int, float)) and math.isfinite(float(engine_step)):
            parts.append(
                _bench_text(
                    "benchmark_note_engine_step", value=f"{float(engine_step):.1f}"
                )
            )
        if metrics.get("prefill_source") == "engine":
            parts.append(_bench_text("benchmark_note_prefill_engine"))
        elif metrics.get("prefill_source") == "replay":
            parts.append(_bench_text("benchmark_note_prefill_replay"))
        if metrics.get("verified") is False:
            parts.append(_bench_text("benchmark_note_unverified"))
        if metrics.get("token_fallback"):
            parts.append(_bench_text("benchmark_note_fallback_tokens"))
        return _bench_join(parts)

    # -- environment ---------------------------------------------------------

    def _collect_environment(self) -> dict[str, Any]:
        used_mib, total_mib = host_memory_info()
        gpus = []
        try:
            gpu_values = query_gpus()
        except Exception:  # noqa: BLE001
            gpu_values = []
        for gpu in gpu_values:
            gpus.append(
                {
                    "index": gpu.index,
                    "name": gpu.name,
                    "memory_total_mib": gpu.memory_total,
                    "memory_used_mib": gpu.memory_used,
                    "pcie_gen": gpu.pcie_gen,
                    "pcie_width": gpu.pcie_width,
                    "pcie_bandwidth_gbps": _benchmark_pcie_bandwidth(gpu.pcie_gen, gpu.pcie_width),
                }
            )
        topo = _benchmark_capture_command(["nvidia-smi", "topo", "-m"])
        nvlink = _benchmark_capture_command(["nvidia-smi", "nvlink", "-s"])
        driver = _benchmark_capture_command(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        )
        driver = driver.splitlines()[0].strip() if driver else ""
        project = read_project_metadata(self.root)
        version_value = ""
        try:
            version_value = (self.root / "VERSION").read_text(encoding="utf-8").strip().splitlines()[0]
        except (OSError, IndexError):
            pass
        if version_value:
            project.setdefault("VERSION", version_value)
        return {
            "collected_at": time.time(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_model": _benchmark_cpu_model(),
            "cpu_count": os.cpu_count() or 0,
            "memory_used_mib": round(float(used_mib), 1),
            "memory_total_mib": round(float(total_mib), 1),
            "gpus": gpus,
            "topology": topo,
            "nvlink": nvlink,
            "driver_version": driver,
            "project": project,
            "config_snapshot": copy.deepcopy(self.config_snapshot),
            "model_family": self.model_family,
            "thinking": self.thinking,
            "temperature": self.temperature,
            "concurrency": self.concurrency,
            "max_num_seqs": self.max_num_seqs,
            "max_concurrency": self.max_concurrency,
            "concurrent_supported": self.concurrent_supported,
        }

    # -- groups --------------------------------------------------------------

    def _run_standard(self) -> None:
        warmup_ok = False
        self._begin_step(_bench_text("benchmark_warmup"))
        try:
            sample = self._synthetic_sample("warmup", 4096, 128)
            warmup_ok = True
            self._log(
                _bench_join(
                    [
                        _bench_text("benchmark_warmup"),
                        f": prefill {self._fmt(sample.get('prefill_tok_s'))} tok/s · "
                        f"decode {self._fmt(sample.get('decode_tok_s'))} tok/s",
                    ],
                    sep="",
                )
            )
        except BenchmarkCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            self._log(
                _bench_join(
                    [_bench_text("benchmark_warmup"), f": {exc}"], sep=""
                )
            )
        finally:
            self._end_step()

        samples: list[dict[str, Any]] = []
        errors: list[str] = []
        for run in range(1, 4):
            self._begin_step(
                _bench_text("benchmark_step_4k", run=run, total=3)
            )
            try:
                sample = self._synthetic_sample(f"4k-{run}", 4096, 128)
                if sample.get("prefill_tok_s") is None or sample.get("decode_tok_s") is None:
                    raise BenchmarkError("missing throughput timing")
                samples.append(sample)
                self._log(
                    _bench_join(
                        [
                            _bench_text("benchmark_std_4k"),
                            f" #{run}: prefill {self._fmt(sample.get('prefill_tok_s'))} tok/s · "
                            f"decode {self._fmt(sample.get('decode_tok_s'))} tok/s",
                        ],
                        sep="",
                    )
                )
            except BenchmarkCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                errors.append(str(exc))
                self._log(
                    _bench_join(
                        [
                            _bench_text("benchmark_std_4k"),
                            f" #{run}: {exc}",
                        ],
                        sep="",
                    )
                )
            finally:
                self._end_step()
        if samples:
            prefill = statistics.median([float(item["prefill_tok_s"]) for item in samples])
            decode = statistics.median([float(item["decode_tok_s"]) for item in samples])
            engine_values = [
                float(item["engine_step_ms"])
                for item in samples
                if isinstance(item.get("engine_step_ms"), (int, float))
            ]
            engine_step = statistics.median(engine_values) if engine_values else None
            extras: list[Any] = [_bench_text("benchmark_note_median")]
            if not warmup_ok:
                extras.append(_bench_text("benchmark_note_warmup_failed"))
            if errors:
                extras.append(
                    _bench_text(
                        "benchmark_note_partial", failed=len(errors), total=3
                    )
                )
            latest_metrics = dict(samples[-1])
            latest_metrics["engine_step_ms"] = engine_step
            note = self._row_note(latest_metrics, extras)
            self._update_row(
                "std_4k",
                {
                    "status": "ok",
                    "prefill_tok_s": prefill,
                    "decode_tok_s": decode,
                    "engine_step_ms": engine_step,
                    "prompt_tokens": int(samples[-1].get("prompt_tokens") or 4096),
                    "completion_tokens": int(samples[-1].get("completion_tokens") or 128),
                    "requested_prompt_tokens": 4096,
                    "requested_completion_tokens": 128,
                    "runs": [
                        {
                            "prefill_tok_s": item.get("prefill_tok_s"),
                            "decode_tok_s": item.get("decode_tok_s"),
                            "engine_step_ms": item.get("engine_step_ms"),
                            "prompt_tokens": item.get("prompt_tokens"),
                            "completion_tokens": item.get("completion_tokens"),
                            "verified": item.get("verified"),
                        }
                        for item in samples
                    ],
                    "note": note,
                    "verified": all(item.get("verified") is True for item in samples) if all(item.get("verified") is not None for item in samples) else None,
                    "error": "",
                    "token_fallback": any(bool(item.get("token_fallback")) for item in samples),
                },
            )
        else:
            self._update_row(
                "std_4k",
                {
                    **self._failed_row("std_4k", errors[-1] if errors else "4K/128 failed"),
                    "note": (
                        _bench_text("benchmark_note_warmup_failed")
                        if not warmup_ok
                        else ""
                    ),
                },
            )

        self._begin_step(_bench_text("benchmark_step_32k"))
        try:
            sample = self._synthetic_sample("32k", 32768, 512)
            if sample.get("prefill_tok_s") is None or sample.get("decode_tok_s") is None:
                raise BenchmarkError("missing throughput timing")
            self._log(
                _bench_join(
                    [
                        _bench_text("benchmark_std_32k"),
                        f": prefill {self._fmt(sample.get('prefill_tok_s'))} tok/s · "
                        f"decode {self._fmt(sample.get('decode_tok_s'))} tok/s",
                    ],
                    sep="",
                )
            )
            self._update_row(
                "std_32k",
                {
                    "status": "ok",
                    "prefill_tok_s": sample.get("prefill_tok_s"),
                    "decode_tok_s": sample.get("decode_tok_s"),
                    "engine_step_ms": sample.get("engine_step_ms"),
                    "prompt_tokens": int(sample.get("prompt_tokens") or 32768),
                    "completion_tokens": int(sample.get("completion_tokens") or 512),
                    "requested_prompt_tokens": 32768,
                    "requested_completion_tokens": 512,
                    "note": self._row_note(
                        sample, [_bench_text("benchmark_note_long")]
                    ),
                    "error": "",
                    "verified": sample.get("verified"),
                    "token_fallback": bool(sample.get("token_fallback")),
                },
            )
        except BenchmarkCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            self._log(
                _bench_join(
                    [_bench_text("benchmark_std_32k"), f": {exc}"], sep=""
                )
            )
            self._update_row("std_32k", self._failed_row("std_32k", str(exc)))
        finally:
            self._end_step()

    def _run_long(self) -> None:
        if "long" not in self._selected_groups:
            return
        if not self.long_levels:
            self._begin_step(_bench_text("benchmark_step_long", label="—"))
            try:
                self._log(_bench_text("benchmark_note_long_unavailable"))
            finally:
                self._end_step()
            return
        for index, level in enumerate(self.long_levels):
            label = str(level.get("label") or "")
            self._begin_step(_bench_text("benchmark_step_long", label=label))
            try:
                sample = self._synthetic_sample(
                    f"long-{index}",
                    int(level["input_tokens"]),
                    int(level["output_tokens"]),
                )
                if sample.get("prefill_tok_s") is None or sample.get("decode_tok_s") is None:
                    raise BenchmarkError("missing throughput timing")
                extras: list[Any] = []
                if level.get("full_context"):
                    extras.append(
                        _bench_text(
                            "benchmark_note_long_full_context",
                            input=int(sample.get("prompt_tokens") or level["input_tokens"]),
                        )
                    )
                note = self._row_note(sample, extras)
                self._log(
                    f"{label}: prefill {self._fmt(sample.get('prefill_tok_s'))} tok/s · "
                    f"decode {self._fmt(sample.get('decode_tok_s'))} tok/s · "
                    f"{sample.get('completion_tokens', 0)} tokens"
                )
                self._update_long_row(
                    index,
                    {
                        "status": "ok",
                        "prefill_tok_s": sample.get("prefill_tok_s"),
                        "decode_tok_s": sample.get("decode_tok_s"),
                        "engine_step_ms": sample.get("engine_step_ms"),
                        "prompt_tokens": int(sample.get("prompt_tokens") or level["input_tokens"]),
                        "completion_tokens": int(
                            sample.get("completion_tokens") or level["output_tokens"]
                        ),
                        "note": note,
                        "error": "",
                        "verified": sample.get("verified"),
                        "finish_reason": sample.get("finish_reason") or "",
                        "token_fallback": bool(sample.get("token_fallback")),
                    },
                )
            except BenchmarkCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log(f"{label}: {exc}")
                self._update_long_row(
                    index,
                    {
                        "status": "failed",
                        "error": str(exc)[:500],
                        "note": "",
                    },
                )
            finally:
                self._end_step()

    def _run_concurrent(self) -> None:
        self._begin_step(
            _bench_text("benchmark_step_concurrent", count=self.concurrency)
        )
        try:
            row = self._concurrent_measurement()
            self._update_row("concurrent_4k", row)
            self._log(
                _bench_join(
                    [
                        _bench_text(
                            "benchmark_concurrent_row", count=self.concurrency
                        ),
                        f": prefill {self._fmt(row.get('prefill_tok_s'))} tok/s · "
                        f"decode {self._fmt(row.get('decode_tok_s'))} tok/s per stream · "
                        f"aggregate {self._fmt(row.get('decode_aggregate_tok_s'))} tok/s",
                    ],
                    sep="",
                )
            )
        except BenchmarkCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            self._log(
                _bench_join(
                    [
                        _bench_text(
                            "benchmark_concurrent_row", count=self.concurrency
                        ),
                        f": {exc}",
                    ],
                    sep="",
                )
            )
            self._update_row("concurrent_4k", self._failed_row("concurrent_4k", str(exc)))
        finally:
            self._end_step()

    def _concurrent_measurement(self) -> dict[str, Any]:
        count = self.concurrency
        jobs = [
            self._build_repeat_prompt(
                f"bench-{self.nonce}-conc-{index + 1}",
                4096,
                4096,
            )
            for index in range(count)
        ]
        start_gate = threading.Event()
        ready_lock = threading.Lock()
        ready = {"count": 0}
        results: list[dict[str, Any] | None] = [None] * count
        errors: list[tuple[int, BaseException]] = []

        def worker(index: int, built: dict[str, Any]) -> None:
            nonlocal errors
            try:
                with ready_lock:
                    ready["count"] += 1
                    if ready["count"] >= count:
                        start_gate.set()
                while not start_gate.wait(0.05):
                    if self._cancel_event.is_set():
                        raise BenchmarkCancelled()
                payload: dict[str, Any] = {
                    "model": self.model,
                    "prompt": built["prompt"],
                    "max_tokens": 4096,
                    "temperature": self.temperature,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "ignore_eos": True,
                    "return_token_ids": True,
                    "add_special_tokens": False,
                }
                verify_expected = (
                    built["expected"] if self.temperature == 0.0 else None
                )
                stream = self._stream_once(
                    f"{self.api_prefix}/completions",
                    payload,
                    cancel_event=self._cancel_event,
                    collect_ids=bool(verify_expected is not None),
                )
                results[index] = {"stream": stream, "built": built}
            except BaseException as exc:  # noqa: BLE001
                with ready_lock:
                    errors.append((index, exc))
                start_gate.set()

        threads = [
            threading.Thread(
                target=worker,
                args=(index, job),
                name=f"launcher-benchmark-stream-{index + 1}",
                daemon=True,
            )
            for index, job in enumerate(jobs)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if self._cancel_event.is_set():
            raise BenchmarkCancelled()
        if errors:
            index, exc = errors[0]
            if isinstance(exc, BenchmarkCancelled):
                raise BenchmarkCancelled()
            raise BenchmarkError(f"stream {index + 1}: {exc}")
        if any(item is None for item in results):
            raise BenchmarkError("concurrent streams did not all complete")
        records = [item for item in results if item is not None]

        allow_verify = self.temperature == 0.0
        expected_any = False
        verified = True
        for record in records:
            built = record["built"]
            expected = built.get("expected")
            stream = record["stream"]
            if expected is not None and allow_verify:
                expected_any = True
                usage = stream.get("usage") or {}
                prompt_value = usage.get("prompt_tokens")
                prompt_tokens = int(prompt_value) if isinstance(prompt_value, (int, float)) else int(built["prompt_tokens"])
                ids = stream.get("token_ids_all") or []
                if ids != expected or prompt_tokens != int(built["prompt_tokens"]):
                    verified = False

        total_prompt_tokens = 0
        for record in records:
            usage = record["stream"].get("usage") or {}
            value = usage.get("prompt_tokens")
            if isinstance(value, (int, float)):
                total_prompt_tokens += int(value)
            else:
                total_prompt_tokens += int(record["built"]["prompt_tokens"])
        first_times: list[float] = []
        last_times: list[float] = []
        starts: list[float] = []
        events_list: list[list[tuple[float, int]]] = []
        for record in records:
            stream = record["stream"]
            events = list(stream.get("events") or [])
            if not events:
                raise BenchmarkError("one stream emitted no token events")
            events_list.append(events)
            first_times.append(float(events[0][0]))
            last_times.append(float(events[-1][0]))
            headers_at = stream.get("headers_at")
            starts.append(
                float(
                    headers_at
                    if isinstance(headers_at, (int, float))
                    else (stream.get("request_start") or 0.0)
                )
            )
        shared_start = max(first_times)
        shared_end = min(last_times)
        if shared_end <= shared_start:
            raise BenchmarkError("streams had no shared decode window")
        shared_tokens = sum(
            int(token_count)
            for events in events_list
            for timestamp, token_count in events
            if shared_start < timestamp <= shared_end
        )
        if shared_tokens <= 0:
            raise BenchmarkError("shared decode window had no tokens")
        prefill_s = max(shared_start - min(starts), 1e-9)
        window_s = max(shared_end - shared_start, 1e-9)
        decode_aggregate = shared_tokens / window_s
        decode_per_stream = decode_aggregate / count
        prefill_tok_s = total_prompt_tokens / prefill_s
        engine_values = [
            value
            for record in records
            for value in [self._engine_step_ms(record["stream"])]
            if isinstance(value, (int, float))
        ]
        engine_step = statistics.median(engine_values) if engine_values else None
        extras: list[Any] = [_bench_text("benchmark_note_concurrent")]
        if engine_step is not None:
            extras.append(
                _bench_text(
                    "benchmark_note_engine_step", value=f"{float(engine_step):.1f}"
                )
            )
        if expected_any and not verified:
            extras.append(_bench_text("benchmark_note_unverified"))
        if any(bool(record["stream"].get("token_fallback")) for record in records):
            extras.append(_bench_text("benchmark_note_fallback_tokens"))
        return {
            "status": "ok",
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_per_stream,
            "decode_aggregate_tok_s": decode_aggregate,
            "engine_step_ms": engine_step,
            "thinking_tok_s": None,
            "reasoning_tokens": 0,
            "content_tokens": 4096,
            "prompt_tokens": int(round(total_prompt_tokens / count)),
            "total_prompt_tokens": total_prompt_tokens,
            "completion_tokens": 4096,
            "requested_prompt_tokens": 4096,
            "requested_completion_tokens": 4096,
            "concurrency": count,
            "shared_decode_s": window_s,
            "prefill_source": "headers",
            "note": _bench_join(extras),
            "error": "",
            "verified": verified if expected_any else None,
            "token_fallback": any(bool(record["stream"].get("token_fallback")) for record in records),
        }

    def _run_real(self) -> None:
        for key in BENCHMARK_REAL_TASKS:
            label = _bench_text(BENCHMARK_REAL_LABEL_KEYS[key])
            self._begin_step(_bench_text("benchmark_step_real", task=label))
            try:
                row = self._real_measurement(key, BENCHMARK_REAL_LABEL_KEYS[key])
                self._update_row(key, row)
                thinking_part = ""
                if isinstance(row.get("thinking_tok_s"), (int, float)):
                    thinking_part = f" · thinking {self._fmt(row.get('thinking_tok_s'))} tok/s"
                self._log(
                    _bench_join(
                        [
                            label,
                            f": prefill {self._fmt(row.get('prefill_tok_s'))} tok/s · "
                            f"body decode {self._fmt(row.get('decode_tok_s'))} tok/s"
                            f"{thinking_part} · "
                            f"{row.get('completion_tokens', 0)} tokens"
                            + (
                                f" · accept {float(row['acceptance_rate']) * 100.0:.1f}%"
                                if isinstance(row.get("acceptance_rate"), (int, float))
                                else ""
                            ),
                        ],
                        sep="",
                    )
                )
            except BenchmarkCancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                self._log(_bench_join([label, f": {exc}"], sep=""))
                self._update_row(key, self._failed_row(key, str(exc)))
            finally:
                self._end_step()

    def _real_measurement(self, task: str, label: str) -> dict[str, Any]:
        prompt, tokenized = self._fit_real_prompt(task)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": BENCHMARK_REAL_OUTPUT_CAP,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
            "include_reasoning": True,
            "cache_salt": f"bench-{self.nonce}-{task}",
        }
        if self.thinking_capability.get("uses_effort"):
            payload["reasoning_effort"] = self.thinking
        elif self.thinking == "on":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        stream = self._stream_once(
            f"{self.api_prefix}/chat/completions",
            payload,
            cancel_event=self._cancel_event,
            collect_ids=True,
        )
        usage = stream.get("usage") or {}
        prompt_value = usage.get("prompt_tokens")
        prompt_tokens = (
            int(prompt_value)
            if isinstance(prompt_value, (int, float))
            else int(tokenized if tokenized is not None else _approx_text_tokens(prompt))
        )
        completion_value = usage.get("completion_tokens")
        if isinstance(completion_value, (int, float)):
            completion_tokens = int(completion_value)
        else:
            completion_tokens = int(stream.get("token_count") or 0)
        ttft, prefill_source = self._prefill_timing(stream)
        if prefill_source != "engine":
            replay_ttft = self._real_prefill_probe(
                task,
                stream.get("prompt_token_ids"),
                prompt_tokens,
            )
            if replay_ttft is not None:
                ttft, prefill_source = replay_ttft, "replay"
        prefill_tok_s = (
            prompt_tokens / ttft
            if isinstance(ttft, (int, float)) and ttft > 0 and prompt_tokens > 0
            else None
        )
        split = self._chat_split_metrics(stream, completion_tokens)
        decode_tokens = int(split.get("decode_tokens") or 0)
        decode_s = split.get("decode_s")
        decode_tok_s = split.get("decode_tok_s")
        thinking_tok_s = split.get("thinking_tok_s")
        reasoning_tokens = int(split.get("reasoning_tokens") or 0)
        content_tokens = int(split.get("content_tokens") or 0)
        acceptance_rate, acceptance_length = self._spec_acceptance(stream)
        if prefill_tok_s is None or (decode_tok_s is None and thinking_tok_s is None):
            raise BenchmarkError("missing throughput timing for real task")
        finish_reason = str(stream.get("finish_reason") or "")
        extras: list[Any] = []
        if prefill_source == "engine":
            extras.append(_bench_text("benchmark_note_prefill_engine"))
        elif prefill_source == "replay":
            extras.append(_bench_text("benchmark_note_prefill_replay"))
        if completion_tokens >= BENCHMARK_REAL_OUTPUT_CAP:
            extras.append(
                _bench_text(
                    "benchmark_note_real_cap",
                    limit=BENCHMARK_REAL_OUTPUT_CAP,
                )
            )
        else:
            extras.append(
                _bench_text(
                    "benchmark_note_real_early",
                    tokens=completion_tokens,
                    limit=BENCHMARK_REAL_OUTPUT_CAP,
                )
            )
        if stream.get("token_fallback"):
            extras.append(_bench_text("benchmark_note_fallback_tokens"))
        if acceptance_rate is not None:
            if acceptance_length is not None:
                extras.append(
                    _bench_text(
                        "benchmark_note_acceptance",
                        rate=f"{acceptance_rate * 100.0:.1f}",
                        length=f"{acceptance_length:.2f}",
                    )
                )
            else:
                extras.append(
                    _bench_text(
                        "benchmark_note_acceptance_rate",
                        rate=f"{acceptance_rate * 100.0:.1f}",
                    )
                )
        thinking_active = bool(
            reasoning_tokens > 0
            or self.thinking not in {"off", ""}
            or thinking_tok_s is not None
        )
        if thinking_active:
            extras.append(
                _bench_text(
                    "benchmark_note_reasoning_split",
                    reasoning=reasoning_tokens,
                    body=content_tokens,
                )
            )
            if content_tokens <= 0:
                extras.append(_bench_text("benchmark_note_no_body"))
        return {
            "status": "ok",
            "prefill_tok_s": prefill_tok_s,
            "decode_tok_s": decode_tok_s,
            "thinking_tok_s": thinking_tok_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "requested_prompt_tokens": 2048,
            "requested_completion_tokens": BENCHMARK_REAL_OUTPUT_CAP,
            "decode_tokens": decode_tokens,
            "decode_s": decode_s,
            "engine_step_ms": self._engine_step_ms(stream),
            "acceptance_rate": acceptance_rate,
            "acceptance_length": acceptance_length,
            "reasoning_tokens": reasoning_tokens,
            "content_tokens": content_tokens,
            "reasoning_s": split.get("thinking_s"),
            "ttft_s": ttft,
            "prefill_source": prefill_source,
            "thinking": self.thinking,
            "finish_reason": finish_reason,
            "note": _bench_join(extras),
            "error": "",
            "verified": None,
            "token_fallback": bool(stream.get("token_fallback")),
        }

    def _real_prefill_probe(
        self,
        task: str,
        prompt_ids: Any,
        expected_prompt_tokens: int,
    ) -> float | None:
        """Measure uncached prefill on the rendered chat prompt via completions."""
        if (
            not isinstance(prompt_ids, list)
            or not prompt_ids
            or any(not isinstance(item, int) for item in prompt_ids)
            or int(expected_prompt_tokens) <= 0
            or len(prompt_ids) != int(expected_prompt_tokens)
        ):
            return None
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": list(prompt_ids),
            "max_tokens": 1,
            "temperature": self.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            "return_token_ids": True,
            "add_special_tokens": False,
            "cache_salt": f"bench-{self.nonce}-{task}-prefill",
        }
        try:
            probe = self._stream_once(
                f"{self.api_prefix}/completions",
                payload,
                cancel_event=self._cancel_event,
                collect_ids=False,
            )
        except BenchmarkCancelled:
            raise
        except Exception:  # noqa: BLE001
            return None
        usage = probe.get("usage") or {}
        replay_prompt = usage.get("prompt_tokens")
        if (
            isinstance(replay_prompt, (int, float))
            and int(replay_prompt) != int(expected_prompt_tokens)
        ):
            return None
        replay_ttft, _source = self._prefill_timing(probe)
        if isinstance(replay_ttft, (int, float)) and replay_ttft > 0:
            return float(replay_ttft)
        return None

    @staticmethod
    def _fmt(value: Any) -> str:
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return f"{float(value):.2f}"
        return "—"

    # -- top level worker ----------------------------------------------------

    def _run(self, groups: tuple[str, ...]) -> None:
        selected = set(groups)
        cancelled = False
        error = ""
        try:
            self._begin_prepare()
            self._environment = self._collect_environment()
            with self._lock:
                self._state["current"] = ""
            if "standard" in selected:
                self._run_standard()
            if "concurrent" in selected:
                if self.concurrent_supported:
                    self._run_concurrent()
                else:
                    self._log(
                        _bench_text(
                            "benchmark_note_concurrent_disabled",
                            max_seqs=self.max_num_seqs,
                        )
                    )
            if "real" in selected:
                self._run_real()
            if "long" in selected:
                self._run_long()
        except BenchmarkCancelled:
            cancelled = True
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            self._log(error)
        finally:
            with self._lock:
                if cancelled:
                    for key, row in self._rows.items():
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "cancelled"
                            row["note"] = _bench_text("benchmark_row_cancelled")
                    for row in self._long_rows:
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "cancelled"
                            row["note"] = _bench_text("benchmark_row_cancelled")
                elif error:
                    for key, row in self._rows.items():
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "failed"
                            row["error"] = error[:500]
                    for row in self._long_rows:
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "failed"
                            row["error"] = error[:500]
                else:
                    for key, row in self._rows.items():
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "skipped"
                            row["note"] = _bench_text("benchmark_row_not_run")
                    for row in self._long_rows:
                        if row.get("status") in {"pending", "running"}:
                            row["status"] = "skipped"
                            row["note"] = _bench_text("benchmark_row_not_run")
                finished = time.time()
                self._state["running"] = False
                self._state["done"] = True
                self._state["cancelled"] = cancelled
                self._state["error"] = error
                self._state["finished"] = finished
                self._state["step"] = int(self._state.get("completed", 0))
                elapsed = finished - float(self._state.get("started") or finished)
                stamp = f"[{time.strftime('%H:%M:%S', time.localtime())}] "
                if cancelled:
                    self._logs.append(
                        _bench_join(
                            [
                                stamp,
                                _bench_text("benchmark_progress_cancelled"),
                            ],
                            sep="",
                        )
                    )
                elif error:
                    self._logs.append(
                        _bench_join(
                            [
                                stamp,
                                _bench_text(
                                    "benchmark_progress_failed", error=error
                                ),
                            ],
                            sep="",
                        )
                    )
                else:
                    self._logs.append(
                        _bench_join(
                            [
                                stamp,
                                _bench_text(
                                    "benchmark_done_toast",
                                    duration=format_benchmark_duration(elapsed),
                                ),
                            ],
                            sep="",
                        )
                    )

    def _begin_prepare(self) -> None:
        if "long" in self._selected_groups and self.context_length <= 0:
            resolved = self._resolve_context_length()
            if resolved > 0:
                self.long_levels = benchmark_long_levels(resolved)
                self._long_rows = self._build_long_rows(True)
                with self._lock:
                    self._state["context_length"] = resolved
                    self._state["step_total"] = self._plan_steps(
                        self._selected_groups,
                        self.long_levels,
                    )
        with self._lock:
            self._state["current"] = _bench_text("benchmark_progress_preparing")
            self._state["step"] = 1


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

def _fmt_rate(value: Any, digits: int = 2) -> str:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.{digits}f}"
    return "—"


def _fmt_mib(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number >= 1024:
        return f"{number / 1024:.1f} GiB ({number:.0f} MiB)"
    return f"{number:.0f} MiB"


def _md_escape(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def benchmark_policy_summary(values: dict[str, Any]) -> str:
    """Compact explicit-axis runtime policy label for historical snapshots."""
    safety = str(values.get("SAFETY_DIAGNOSTICS", "") or "").strip()
    graph = str(values.get("GRAPH_POLICY", "") or "").strip()
    live = str(values.get("LIVE_METRICS", "") or "").strip()
    if safety == "1":
        return "safety-diagnostics"
    if graph or live:
        bits = []
        if graph:
            bits.append(f"graph={graph}")
        if live:
            bits.append(f"live={'on' if live != '0' else 'off'}")
        return " ".join(bits)
    mode = legacy_mode_label(values.get("MODE", ""))
    return mode or "—"


def build_benchmark_report(
    snapshot: dict[str, Any], lang: str | None = None
) -> str:
    """Build a human-readable Markdown summary of one benchmark run."""
    lang = (
        "zh"
        if str(
            lang if lang is not None else snapshot.get("lang", "en")
        ).startswith("zh")
        else "en"
    )
    t = lambda key, **kwargs: translate(lang, key, **kwargs)
    environment = snapshot.get("environment") or {}
    project = environment.get("project") or {}
    config_snapshot = environment.get("config_snapshot") or {}
    values = config_snapshot.get("values") if isinstance(config_snapshot.get("values"), dict) else {}
    rows = dict((row.get("key"), row) for row in snapshot.get("rows", []) if row.get("key"))
    long_rows = [
        row for row in (snapshot.get("long") or []) if isinstance(row, dict)
    ]
    selected_long_rows = [row for row in long_rows if row.get("selected")]
    started = float(snapshot.get("started") or 0.0)
    finished = float(snapshot.get("finished") or 0.0)
    elapsed = max(0.0, finished - started) if started and finished else 0.0
    try:
        now_text = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime())
    except (OverflowError, ValueError):
        now_text = "—"

    def time_text(value: float) -> str:
        if not value:
            return "—"
        try:
            return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(value))
        except (OverflowError, ValueError):
            return "—"
    thinking_label = benchmark_thinking_label(lang, str(snapshot.get("thinking") or "off"))
    temperature_text = format_benchmark_temperature(snapshot.get("temperature", 0.0))
    lines: list[str] = [
        f"# {t('benchmark_report_heading')}",
        "",
        f"- {t('benchmark_report_generated')}: {now_text}",
        f"- {t('benchmark_report_temperature')}: {temperature_text}",
        f"- {t('benchmark_report_thinking')}: {thinking_label}",
        f"- {t('benchmark_concurrency_label')}: {snapshot.get('concurrency', 2)}",
        "",
        f"## {t('benchmark_report_time')}",
        "",
        f"- {t('benchmark_report_start')}: {time_text(started)}",
        f"- {t('benchmark_report_end')}: {time_text(finished)}",
        f"- {t('benchmark_report_duration')}: {format_benchmark_duration(elapsed)}",
        "",
        f"## {t('benchmark_report_hardware')}",
        "",
    ]
    host_bits = [str(environment.get("hostname") or "unknown"), str(environment.get("platform") or "unknown")]
    lines.append(f"- {t('benchmark_report_host')}: {' · '.join(host_bits)}")
    cpu_bits = [str(environment.get("cpu_model") or "unknown")]
    if environment.get("cpu_count"):
        cpu_bits.append(f"{environment.get('cpu_count')} threads")
    if environment.get("python"):
        cpu_bits.append(f"Python {environment.get('python')}")
    lines.append(f"- {t('benchmark_report_cpu')}: {' · '.join(cpu_bits)}")
    mem_total = environment.get("memory_total_mib")
    mem_used = environment.get("memory_used_mib")
    lines.append(
        f"- {t('benchmark_report_memory')}: {_fmt_mib(mem_used)} / {_fmt_mib(mem_total)}"
        + (f" · driver {environment.get('driver_version')}" if environment.get("driver_version") else "")
    )
    gpus = environment.get("gpus") or []
    if gpus:
        lines.extend(["", f"### {t('benchmark_report_gpu')}", "", "| GPU | Name | Memory |", "| --- | --- | ---: |"])
        for gpu in gpus:
            lines.append(
                f"| {gpu.get('index', '?')} | {_md_escape(gpu.get('name', 'GPU'))} | "
                f"{_fmt_mib(gpu.get('memory_total_mib'))} |"
            )
        lines.append("")
        pcie_lines: list[str] = []
        for gpu in gpus:
            gen = gpu.get("pcie_gen")
            width = gpu.get("pcie_width")
            bandwidth = gpu.get("pcie_bandwidth_gbps")
            name = f"GPU {gpu.get('index', '?')} {gpu.get('name', '')}".strip()
            if gen and width:
                bw_text = f"{float(bandwidth):.2f} GB/s" if isinstance(bandwidth, (int, float)) else "—"
                pcie_lines.append(
                    t(
                        "benchmark_report_pcie_line",
                        name=name,
                        gen=f"Gen{int(gen)}" if float(gen).is_integer() else f"Gen{gen}",
                        width=int(width),
                        bandwidth=bw_text,
                    )
                )
            else:
                pcie_lines.append(f"{name}: {t('benchmark_report_pcie_unknown')}")
        lines.append(f"- {t('benchmark_report_pcie')}:")
        for item in pcie_lines:
            lines.append(f"  - {item}")
    else:
        lines.append(f"- {t('benchmark_report_gpu')}: —")
    topo = str(environment.get("topology") or "").strip()
    lines.extend(["", f"### {t('benchmark_report_topology')}", ""])
    if topo:
        lines.extend(["```text", topo, "```"])
    else:
        lines.append("—")
    nvlink = str(environment.get("nvlink") or "").strip()
    if nvlink:
        lines.extend(["", f"### {t('benchmark_report_nvlink')}", "", "```text", nvlink, "```"])
    lines.extend(["", f"## {t('benchmark_report_runtime')}", ""])
    runtime_rows = [
        (t("benchmark_report_project"), project.get("PROJECT_NAME") or project.get("PROJECT_AUTHOR") or "vLLM 2080 Ti Definitive Edition"),
        (t("benchmark_report_version"), project.get("VERSION") or "—"),
        (t("benchmark_report_fork"), project.get("FORK_RELEASE") or "—"),
        (t("benchmark_report_runtime_identity"), project.get("DOCKER_RUNTIME_IDENTITY") or "—"),
        (t("benchmark_report_docker_vllm"), project.get("DOCKER_VLLM_VERSION") or "—"),
        (t("benchmark_report_upstream_commit"), project.get("DOCKER_UPSTREAM_COMMIT") or "—"),
        (t("benchmark_report_model"), values.get("MODEL_DIR", snapshot.get("model", "—"))),
        (t("benchmark_report_served_name"), snapshot.get("model", "—")),
        (t("benchmark_report_model_family"), config_snapshot.get("model_family") or environment.get("model_family") or "—"),
        (t("benchmark_report_quantization"), values.get("QUANTIZATION", "—")),
        (t("benchmark_report_profile"), snapshot.get("profile") or config_snapshot.get("profile") or "—"),
        (t("benchmark_report_mode"), benchmark_policy_summary(values)),
        (t("benchmark_report_context"), values.get("MAX_MODEL_LEN", "—")),
        (t("benchmark_report_max_seqs"), values.get("MAX_NUM_SEQS", "—")),
        (t("benchmark_report_kv_dtype"), values.get("KV_CACHE_DTYPE", "—")),
        (t("benchmark_report_speculative"), " ".join(
            bit for bit in (
                values.get("SPECULATIVE_METHOD", ""),
                values.get("SPECULATIVE_TOKENS", ""),
                values.get("SPECULATIVE_MODEL", ""),
            ) if bit
        ) or "—"),
        (t("benchmark_report_temperature"), temperature_text),
        (t("benchmark_report_thinking"), thinking_label),
    ]
    for label, value in runtime_rows:
        lines.append(f"- {label}: {_md_escape(value)}")
    shown_keys = {
        "MODEL_DIR", "SERVED_NAME", "MODEL_FAMILY", "QUANTIZATION", "PROFILE", "PROFILE_FILE",
        "MODE", "MAX_MODEL_LEN", "MAX_NUM_SEQS", "KV_CACHE_DTYPE", "SPECULATIVE_METHOD",
        "SPECULATIVE_TOKENS", "SPECULATIVE_MODEL",
    }
    extra_values = [
        (key, str(value))
        for key, value in sorted(values.items())
        if key not in shown_keys and not key.startswith("LAST_") and str(value).strip()
    ]
    if extra_values:
        lines.extend(["", f"### {t('benchmark_report_config_values')}", "", "```text"])
        for key, value in extra_values:
            lines.append(f"{key}={value}")
        lines.append("```")
    lines.extend(["", f"## {t('benchmark_report_results')}", ""])
    lines.append(
        "| "
        + " | ".join(
            [
                t("benchmark_report_col_metric"),
                t("benchmark_report_col_tokens"),
                t("benchmark_report_col_concurrency"),
                t("benchmark_report_col_prefill"),
                t("benchmark_report_col_decode"),
                t("benchmark_report_col_thinking"),
                t("benchmark_report_col_status"),
                t("benchmark_report_col_notes"),
            ]
        )
        + " |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    for key in BENCHMARK_ROW_KEYS:
        row = rows.get(key) or {}
        label = benchmark_row_label(
            lang, key, int(snapshot.get("concurrency") or 2)
        )
        prompt_t = row.get("prompt_tokens") or row.get("requested_prompt_tokens") or 0
        completion_t = row.get("completion_tokens") or row.get("requested_completion_tokens") or 0
        tokens_text = f"{prompt_t} / {completion_t}"
        concurrency_text = str(row.get("concurrency") or (int(snapshot.get("concurrency") or 2) if key == "concurrent_4k" else 1))
        decode_text = _fmt_rate(row.get("decode_tok_s"))
        if key == "concurrent_4k" and row.get("decode_tok_s") is not None:
            decode_text += f" (avg/stream; aggregate {_fmt_rate(row.get('decode_aggregate_tok_s'))})"
        thinking_text = _fmt_rate(row.get("thinking_tok_s"))
        status_key = {
            "ok": "benchmark_row_ok",
            "failed": "benchmark_row_failed",
            "cancelled": "benchmark_row_cancelled",
            "pending": "benchmark_row_pending",
            "skipped": "benchmark_row_not_run",
        }.get(str(row.get("status") or ""), str(row.get("status") or "—"))
        status_text = t(status_key)
        notes = []
        if row.get("error"):
            notes.append(str(row.get("error")))
        if row.get("note"):
            notes.append(str(row.get("note")))
        if key == "concurrent_4k" and row.get("total_prompt_tokens"):
            notes.append(f"total prompt tokens {row.get('total_prompt_tokens')}")
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_escape(label),
                    tokens_text,
                    concurrency_text,
                    _fmt_rate(row.get("prefill_tok_s")),
                    decode_text,
                    thinking_text,
                    _md_escape(status_text),
                    _md_escape(" · ".join(notes)),
                ]
            )
            + " |"
        )
    for row in selected_long_rows:
        label = row.get("label") or row.get("key") or "—"
        prompt_t = row.get("prompt_tokens") or row.get("requested_prompt_tokens") or 0
        completion_t = row.get("completion_tokens") or row.get("requested_completion_tokens") or 0
        tokens_text = f"{prompt_t} / {completion_t}"
        status_key = {
            "ok": "benchmark_row_ok",
            "failed": "benchmark_row_failed",
            "cancelled": "benchmark_row_cancelled",
            "pending": "benchmark_row_pending",
            "skipped": "benchmark_row_not_run",
        }.get(str(row.get("status") or ""), str(row.get("status") or "—"))
        notes = []
        if row.get("error"):
            notes.append(str(row.get("error")))
        if row.get("note"):
            notes.append(str(row.get("note")))
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_escape(label),
                    tokens_text,
                    "1",
                    _fmt_rate(row.get("prefill_tok_s")),
                    _fmt_rate(row.get("decode_tok_s")),
                    "—",
                    _md_escape(t(status_key)),
                    _md_escape(" · ".join(notes)),
                ]
            )
            + " |"
        )
    std4 = rows.get("std_4k") or {}
    if std4.get("runs"):
        lines.extend(["", f"### {t('benchmark_std_4k')}", ""])
        for index, run in enumerate(std4.get("runs") or [], 1):
            run_line = (
                f"- #{index}: prefill {_fmt_rate(run.get('prefill_tok_s'))} tok/s · "
                f"decode {_fmt_rate(run.get('decode_tok_s'))} tok/s"
            )
            run_engine = run.get("engine_step_ms")
            if isinstance(run_engine, (int, float)) and math.isfinite(float(run_engine)):
                run_line += f" · engine {float(run_engine):.1f} ms/step"
            lines.append(run_line)
    lines.extend(["", f"## {t('benchmark_report_overall')}", ""])
    ok_rows = [row for row in rows.values() if row.get("status") == "ok"] + [
        row for row in selected_long_rows if row.get("status") == "ok"
    ]
    selected_rows = [row for row in rows.values() if row.get("selected")]
    if not selected_rows:
        selected_rows = [
            row for row in rows.values() if row.get("status") not in {"skipped", None}
        ] + [row for row in rows.values() if row.get("status") == "ok"]
    failed_rows = [
        row for row in selected_rows if row.get("status") != "ok"
    ] + [
        row for row in selected_long_rows if row.get("status") != "ok"
    ]
    report_total = (
        len(selected_rows) + len(selected_long_rows)
        or len(BENCHMARK_ROW_KEYS)
    )
    lines.append(
        t(
            "benchmark_report_summary_completed",
            ok=len(ok_rows),
            total=report_total,
            duration=format_benchmark_duration(elapsed),
            failed=len(failed_rows),
        )
    )
    if rows.get("std_4k", {}).get("status") == "ok" or rows.get("std_32k", {}).get("status") == "ok":
        def step_ms(key: str) -> str:
            value = (rows.get(key) or {}).get("engine_step_ms")
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return f"{float(value):.1f}"
            return "—"

        lines.append(
            t(
                "benchmark_report_summary_standard",
                decode4=_fmt_rate(rows.get("std_4k", {}).get("decode_tok_s")),
                prefill4=_fmt_rate(rows.get("std_4k", {}).get("prefill_tok_s")),
                engine4=step_ms("std_4k"),
                decode32=_fmt_rate(rows.get("std_32k", {}).get("decode_tok_s")),
                prefill32=_fmt_rate(rows.get("std_32k", {}).get("prefill_tok_s")),
                engine32=step_ms("std_32k"),
            )
        )
    concurrent = rows.get("concurrent_4k") or {}
    if concurrent.get("status") == "ok":
        lines.append(
            t(
                "benchmark_report_summary_concurrent",
                count=concurrent.get("concurrency") or snapshot.get("concurrency") or 2,
                aggregate=_fmt_rate(concurrent.get("decode_aggregate_tok_s")),
                per_stream=_fmt_rate(concurrent.get("decode_tok_s")),
                prefill=_fmt_rate(concurrent.get("prefill_tok_s")),
                engine=(
                    f"{float(concurrent['engine_step_ms']):.1f}"
                    if isinstance(concurrent.get("engine_step_ms"), (int, float))
                    else "—"
                ),
            )
        )
        base_decode = rows.get("std_4k", {}).get("decode_tok_s")
        if (
            rows.get("std_4k", {}).get("status") == "ok"
            and isinstance(base_decode, (int, float))
            and base_decode > 0
            and isinstance(concurrent.get("decode_aggregate_tok_s"), (int, float))
            and isinstance(concurrent.get("decode_tok_s"), (int, float))
        ):
            lines.append(
                t(
                    "benchmark_report_summary_concurrent_ratio",
                    agg_ratio=f"{concurrent.get('decode_aggregate_tok_s') / base_decode:.2f}",
                    stream_ratio=f"{concurrent.get('decode_tok_s') / base_decode:.2f}",
                )
            )
    real_ok = [(key, rows.get(key) or {}) for key in BENCHMARK_REAL_TASKS if (rows.get(key) or {}).get("status") == "ok"]
    if real_ok:
        def real_rate(key: str) -> str:
            return _fmt_rate((rows.get(key) or {}).get("decode_tok_s"))
        sorted_real = sorted(real_ok, key=lambda item: float(item[1].get("decode_tok_s") or 0.0))
        fastest = benchmark_row_label(lang, sorted_real[-1][0], int(snapshot.get("concurrency") or 2)) if sorted_real else "—"
        slowest = benchmark_row_label(lang, sorted_real[0][0], int(snapshot.get("concurrency") or 2)) if sorted_real else "—"
        lines.append(
            t(
                "benchmark_report_summary_real",
                thinking=thinking_label,
                sci=real_rate("real_sci"),
                code=real_rate("real_code"),
                scifi=real_rate("real_scifi"),
                wuxia=real_rate("real_wuxia"),
                fastest=fastest,
                slowest=slowest,
            )
        )
        if any(isinstance(row.get("thinking_tok_s"), (int, float)) for _, row in real_ok):
            def real_thinking_rate(key: str) -> str:
                return _fmt_rate((rows.get(key) or {}).get("thinking_tok_s"))
            lines.append(
                t(
                    "benchmark_report_summary_real_thinking",
                    thinking=thinking_label,
                    sci=real_thinking_rate("real_sci"),
                    code=real_thinking_rate("real_code"),
                    scifi=real_thinking_rate("real_scifi"),
                    wuxia=real_thinking_rate("real_wuxia"),
                )
            )
        if any(isinstance(row.get("acceptance_rate"), (int, float)) for _, row in real_ok):
            def real_acceptance(key: str) -> str:
                value = (rows.get(key) or {}).get("acceptance_rate")
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    return f"{float(value) * 100.0:.1f}%"
                return "—"
            lines.append(
                t(
                    "benchmark_report_summary_acceptance",
                    code=real_acceptance("real_code"),
                    sci=real_acceptance("real_sci"),
                    scifi=real_acceptance("real_scifi"),
                    wuxia=real_acceptance("real_wuxia"),
                )
            )
    long_ok = [row for row in selected_long_rows if row.get("status") == "ok"]
    if long_ok:
        items = "; ".join(
            f"{row.get('label') or row.get('key')} "
            f"prefill {_fmt_rate(row.get('prefill_tok_s'))} / "
            f"decode {_fmt_rate(row.get('decode_tok_s'))} tok/s"
            for row in long_ok
        )
        lines.append(t("benchmark_report_summary_long", items=items))
    if failed_rows:
        items = ", ".join(
            f"{row.get('label') or row.get('key')} ({t({'failed': 'benchmark_row_failed', 'skipped': 'benchmark_row_not_run', 'cancelled': 'benchmark_row_cancelled', 'pending': 'benchmark_row_pending'}.get(str(row.get('status')), 'benchmark_row_not_run'))})"
            for row in failed_rows
        )
        lines.append(t("benchmark_report_summary_failures", items=items))
    lines.append(t("benchmark_report_summary_unavailable"))
    lines.append(t("benchmark_report_summary_environment"))
    lines.extend(["", f"## {t('benchmark_report_method')}", ""])
    lines.append(f"- {t('benchmark_report_note_standard', temperature=temperature_text)}")
    lines.append(f"- {t('benchmark_report_note_concurrent', temperature=temperature_text)}")
    lines.append(
        f"- {t('benchmark_report_note_real', temperature=temperature_text, thinking=thinking_label)}"
    )
    lines.append(f"- {t('benchmark_report_note_long', temperature=temperature_text)}")
    lines.append(f"- {t('benchmark_report_note_engine')}")
    lines.append(f"- {t('benchmark_report_note_acceptance')}")
    return "\n".join(lines) + "\n"
