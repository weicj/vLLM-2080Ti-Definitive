#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rendering mixin for the Launcher console (Canvas-based pages and modals)."""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import launcher_ui as ui
import launcher_console_data as data
from launcher_monitor import SlotView, big_digits as monitor_big_digits, fmt_big_rate


def _monitor_fit(text: str, width: int, align: str = "left") -> str:
    if width <= 0:
        return ""
    clipped = ui.clip_text(text, width, ellipsis="")
    pad = max(0, width - ui.display_width(clipped))
    if align == "right":
        return " " * pad + clipped
    if align == "center":
        left = pad // 2
        return " " * left + clipped + " " * (pad - left)
    return clipped + " " * pad


def _monitor_rate(value: float | None) -> str:
    if value is None:
        return "-"
    value = max(0.0, float(value))
    if value >= 10000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _monitor_tokens(value: float | None) -> str:
    if value is None:
        return "-"
    value = max(0.0, float(value))
    if value >= 100000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def _monitor_count(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{max(0, int(round(float(value)))):,}"
    return "-"


def _monitor_ttft(ms: float | None) -> str:
    if ms is None:
        return "-"
    if ms >= 1000:
        return f"{ms / 1000:.2f}s"
    if ms >= 100:
        return f"{ms:.0f}ms"
    return f"{ms:.1f}ms"


def _monitor_took(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 10:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"


class RenderMixin:
    # ------------------------------------------------------------------
    # Shared drawing helpers
    # ------------------------------------------------------------------

    def _card(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        title: str = "",
        subtitle: str = "",
        bg: str | None = None,
        border: str | None = None,
        accent_top: bool = False,
        shadow: bool = False,
    ) -> None:
        if w < 4 or h < 3:
            return
        theme = self.theme
        bg = bg or theme.panel
        border = border or theme.edge
        cv.card(
            x,
            y,
            max(2, w),
            max(2, h),
            title=title,
            subtitle=subtitle,
            bg=bg,
            border=border,
            glyphs=self.glyphs,
            shadow=shadow,
            accent_top=accent_top,
            title_style=ui.Style(fg=theme.accent_text, bg=bg, bold=True),
            subtitle_style=ui.Style(fg=theme.muted, bg=bg),
        )

    def _scrollbar(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        height: int,
        *,
        total: int,
        visible: int,
        top: int,
        bg: str,
        target: str,
    ) -> None:
        """Draw a scrollbar and expose a draggable hit region."""
        cv.scrollbar(
            x,
            y,
            height,
            total=total,
            visible=visible,
            top=top,
            bg=bg,
            glyphs=self.glyphs,
        )
        if height > 0 and total > visible:
            cv.add_hit(
                x,
                y,
                1,
                height,
                ("scrollbar_drag", str(target), int(y), int(height), int(total), int(visible), int(top)),
            )

    def _button(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        label: str,
        action: object | None = None,
        *,
        primary: bool = False,
        danger: bool = False,
        selected: bool = False,
        disabled: bool = False,
        max_width: int | None = None,
        bg_override: str | None = None,
    ) -> int:
        theme = self.theme
        max_label = None
        if max_width is not None:
            max_label = max(1, max_width - 4)
        clipped = ui.clip_text(label, max_label, ellipsis=self.glyphs.ellipsis) if max_label else label
        text = f"[ {clipped} ]"
        width = ui.display_width(text)
        if max_width is not None and width > max_width:
            text = ui.clip_text(text, max_width, ellipsis=self.glyphs.ellipsis)
            width = ui.display_width(text)
        if disabled:
            fg = theme.faint
            bg = theme.panel_alt
            bold = False
        elif primary:
            fg = theme.bg
            bg = theme.danger if danger else theme.accent
            bold = True
        elif danger:
            fg = theme.danger
            bg = bg_override or theme.panel_alt
            bold = selected
        else:
            fg = theme.ink if not selected else theme.accent_text
            bg = bg_override or (theme.accent_tint if selected else theme.panel_alt)
            bold = selected
        cv.fill(x, y, width, 1, bg=bg)
        cv.put_text(x, y, text, fg=fg, bg=bg, bold=bold, max_width=width)
        if action is not None and not disabled:
            cv.add_hit(x, y, width, 1, action)
        return width

    def _chip(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        label: str,
        action: object | None,
        *,
        selected: bool = False,
        color: str | None = None,
        width: int | None = None,
        bg: str | None = None,
    ) -> int:
        theme = self.theme
        text = label
        if width is not None:
            text = ui.clip_text(label, width, ellipsis=self.glyphs.ellipsis)
        w = width if width is not None else ui.display_width(text)
        if selected:
            fill_bg = bg or theme.accent_tint
            fg = color or theme.accent_text
            bold = True
        else:
            fill_bg = bg or theme.panel_alt
            fg = color or theme.ink_soft
            bold = False
        cv.fill(x, y, w, 1, bg=fill_bg)
        cv.put_text(x, y, text, fg=fg, bg=fill_bg, bold=bold, max_width=w)
        if action is not None:
            cv.add_hit(x, y, w, 1, action)
        return w

    def _button_flow(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        max_w: int,
        items: list[tuple[str, object | None, dict[str, Any]]],
    ) -> int:
        cx = x
        limit = x + max_w
        for label, action, opts in items:
            avail = limit - cx
            if avail < 6:
                break
            est = ui.display_width(f"[ {label} ]")
            if est <= avail:
                width = self._button(cv, cx, y, label, action, **opts)
            else:
                width = self._button(cv, cx, y, label, action, max_width=avail, **opts)
                cx += width + 1
                break
            cx += width + 1
        return cx

    def _meter(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        width: int,
        fraction: float,
        *,
        bg: str,
        start: str | None = None,
        end: str | None = None,
    ) -> None:
        theme = self.theme
        cv.bar(
            x,
            y,
            max(1, width),
            max(0.0, min(1.0, fraction)),
            bg=bg,
            glyphs=self.glyphs,
            start=start or theme.accent2,
            end=end or theme.accent,
            empty=theme.faint,
            t=self.t,
            shimmer=False,
        )

    def _route_status(self, route: Any | None) -> tuple[str, str]:
        return self.route_status_label(route)

    def _version_string(self) -> str:
        cached = getattr(self, "_version_cache", None)
        if cached is not None:
            return cached
        version = ""
        for candidate in (self.root / "VERSION", self.root / "VERSION.txt"):
            try:
                version = candidate.read_text(encoding="utf-8").strip().splitlines()[0]
                break
            except (OSError, IndexError):
                continue
        self._version_cache = version
        return version

    # ------------------------------------------------------------------
    # Top-level canvas layout
    # ------------------------------------------------------------------

    def build_canvas(self, width: int, height: int) -> ui.Canvas:
        width = max(40, width)
        height = max(12, height)
        theme = self.theme
        cv = ui.Canvas(width, height, theme)
        cv.glyphs = self.glyphs
        cv.clear(theme.bg)
        fullscreen = bool(self.fullscreen and self.page in {"monitor", "chat"})
        if fullscreen:
            self.main_rect = (0, 0, width, height)
            if self.help_open:
                self.draw_help(cv, 0, 0, width, height)
            else:
                self.draw_page(cv, 0, 0, width, height)
            self.draw_toasts(cv, 0, 0, width, height)
            if self.modal:
                self.draw_modal(cv)
            self.last_canvas = cv
            return cv
        self.draw_header(cv)
        if width < 72 or height < 18:
            msg = "Terminal too small — please resize to at least 72 x 18"
            x = max(1, (width - ui.display_width(msg)) // 2)
            cv.put_text(x, height // 2, msg, fg=theme.warn, bg=theme.bg, bold=True, max_width=width - 2)
            self.draw_footer(cv)
            self.last_canvas = cv
            return cv
        if width >= 90:
            sidebar_w = 22
            self.draw_sidebar(cv, 1, 2, sidebar_w, height - 3)
            main_x = 1 + sidebar_w + 1
            main_w = width - main_x - 1
            main_y = 2
            main_h = height - 3
        else:
            main_x = 1
            main_w = width - 2
            main_y = 2
            main_h = height - 3
            self.draw_compact_tabs(cv, main_x, main_y, main_w)
            main_y += 1
            main_h -= 1
        self.main_rect = (main_x, main_y, main_w, main_h)
        self.draw_footer(cv)
        if self.help_open:
            self.draw_help(cv, main_x, main_y, main_w, main_h)
        else:
            self.draw_page(cv, main_x, main_y, main_w, main_h)
        self.draw_toasts(cv, main_x, main_y, main_w, main_h)
        if self.modal:
            self.draw_modal(cv)
        self.last_canvas = cv
        return cv

    def draw_header(self, cv: ui.Canvas) -> None:
        theme = self.theme
        width = cv.width
        x = 2
        brand = self.tr("app_title")
        used = cv.gradient_text(
            x,
            0,
            brand,
            start=theme.accent,
            end=theme.accent2,
            bg=theme.bg,
            bold=True,
            t=self.t,
        )
        x += used
        subtitle = f"  {self.glyphs.dot}  {self.tr('app_subtitle')}"
        cv.put_text(x, 0, subtitle, fg=theme.muted, bg=theme.bg)
        version = self._version_string()
        if version:
            vx = x + ui.display_width(subtitle) + 2
            if vx + 14 < width - 28:
                cv.put_text(vx, 0, f"v{version}", fg=theme.faint, bg=theme.bg, max_width=max(4, width - vx - 26))
        controls: list[tuple[str, ui.Style, object | None]] = []
        active_record = self.instances.active()
        inst_text = f"[ ◆ {ui.clip_text(self.instance_display_name(active_record), 12, ellipsis=self.glyphs.ellipsis)} ]" if self.glyphs.unicode else f"[ <> {ui.clip_text(self.instance_display_name(active_record), 12, ellipsis=self.glyphs.ellipsis)} ]"
        controls.append((inst_text, ui.Style(fg=theme.info, bg=theme.panel_alt, bold=True), ("nav", "instances")))
        route = self.active_route()
        if route is not None:
            label, color = self._route_status(route)
            prefill, decode = self.overall_speeds()
            glyph = self.glyphs.bullet
            text = f"[ {glyph} {label} · ↓ {decode:.1f} ↑ {prefill:.1f} ]"
            controls.append((text, ui.Style(fg=color, bg=theme.panel_alt, bold=True), ("nav", "monitor")))
        else:
            text = f"[ {self.glyphs.hollow} {self.tr('service_stopped')} ]"
            controls.append((text, ui.Style(fg=theme.muted, bg=theme.panel_alt), ("nav", "home")))
        lang_text = f"[ {self.tr('language')} ]"
        controls.append((lang_text, ui.Style(fg=theme.accent_text, bg=theme.accent_tint, bold=True), ("toggle_lang",)))
        clock = time.strftime("%H:%M:%S")
        controls.append((clock, ui.Style(fg=theme.faint, bg=theme.bg), None))
        right_edge = width - 2
        brand_end = 2 + ui.display_width(brand) + 2 + ui.display_width(self.tr("app_subtitle")) + 3
        if version:
            brand_end += ui.display_width(version) + 3
        for text, style, action in reversed(controls):
            tw = ui.display_width(text)
            if right_edge - tw < brand_end:
                break
            right_edge -= tw
            cv.put_text(
                right_edge,
                0,
                text,
                fg=style.fg,
                bg=style.bg or theme.bg,
                bold=style.bold,
            )
            if action is not None:
                cv.add_hit(right_edge, 0, tw, 1, action)
            right_edge -= 1
        cv.rule(1, 1, width - 2, bg=theme.bg, t=self.t, paused=self.monitor_frozen or bool(self.launch_snapshot().get("running")))

    def draw_footer(self, cv: ui.Canvas) -> None:
        theme = self.theme
        width, height = cv.width, cv.height
        y = height - 1
        if self.modal:
            hint = self.tr("footer_modal")
        elif self.help_open:
            hint = self.tr("footer_help")
        elif self.page == "chat" and self.chat_editing:
            hint = self.tr("footer_chat")
        elif self.page == "models" and self.browser().filter_focus:
            hint = self.tr("footer_editing")
        elif self.page == "models" and self.browser().mode.startswith("dir:"):
            hint = self.tr("footer_dir_browser")
        elif self.page == "models" and self.browser().mode.startswith("file:"):
            hint = self.tr("footer_file_browser")
        elif self.page == "profiles":
            if self.profile_filter_focus:
                hint = self.tr("footer_editing")
            elif self.profile_show_all:
                hint = self.tr("footer_profiles")
            else:
                hint = self.tr("footer_profiles_tree")
        elif self.page == "chat":
            hint = self.tr("footer_chat_idle")
        elif self.focus_pane == "nav":
            hint = self.tr("footer_nav_menu")
        elif self.page == "benchmark":
            hint = self.tr("footer_benchmark")
        elif self.page == "settings":
            category = self.current_setting_category()
            if self.focus_pane == "category":
                hint = self.tr("footer_settings_cat")
            else:
                hint = self.tr("footer_settings")
        elif self.page == "system":
            category = self.current_system_category()
            if self.focus_pane == "category":
                hint = self.tr("footer_system_cat")
            elif category == "cache":
                hint = self.tr("footer_cache")
            elif category == "paths":
                hint = self.tr("footer_system_paths")
            elif category == "environment":
                hint = self.tr("footer_system_environment")
            elif category == "appearance":
                hint = self.tr("footer_system_appearance")
            elif category == "help":
                hint = self.tr("footer_system_help")
            elif category == "about":
                hint = self.tr("footer_system_about")
            else:
                hint = self.tr("footer_update")
        else:
            hint = self.tr(
                {
                    "home": "footer_home",
                    "models": "footer_models",
                    "profiles": "footer_profiles",
                    "topology": "footer_topology",
                    "settings": "footer_settings",
                    "monitor": "footer_monitor",
                    "chat": "footer_chat_idle",
                    "benchmark": "footer_benchmark",
                    "instances": "footer_instances",
                }.get(self.page, "footer_nav")
            )
        right = "vLLM 2080Ti Definitive"
        if self.monitor_frozen:
            right = self.tr("paused") + " · " + right
        if width < 90:
            right = self.tr("paused") if self.monitor_frozen else ""
        right_w = ui.display_width(right)
        left_w = max(10, width - right_w - (6 if right else 4))
        cv.put_text(2, y, ui.clip_text(hint, left_w, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.bg, max_width=left_w)
        cv.put_text(width - 2 - right_w, y, right, fg=theme.faint, bg=theme.bg, max_width=right_w)

    def draw_sidebar(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        if h < 5:
            return
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=self.tr("nav_section"),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 4 or ih < 2:
            return
        pages = [
            ("home", "nav_home"),
            ("models", "nav_models"),
            ("topology", "nav_topology"),
            ("profiles", "nav_profiles"),
            ("settings", "nav_settings"),
            ("monitor", "nav_monitor"),
            ("chat", "nav_chat"),
            ("benchmark", "nav_benchmark"),
            ("system", "nav_system"),
        ]
        compact = ih < 20
        row_h = 1 if compact else 2
        y_cursor = iy
        for idx, (page_id, label_key) in enumerate(pages):
            current_row_h = row_h
            selected = self.page == page_id and not self.help_open
            focused = selected and self.focus_pane == "nav"
            row_y = y_cursor
            if focused:
                cv.fill(ix - 1, row_y, iw + 1, 1, bg=theme.accent_tint)
                cv.put_text(ix - 1, row_y, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=theme.accent_tint)
            label = f"{idx + 1:02d}  {self.tr(label_key)}"
            fg = theme.accent_text if selected else theme.ink_soft
            cv.put_text(
                ix,
                row_y,
                ui.clip_text(label, iw - 2, ellipsis=self.glyphs.ellipsis),
                fg=fg,
                bg=theme.accent_tint if focused else theme.panel,
                bold=focused,
                max_width=iw - 2,
            )
            cv.add_hit(x + 1, row_y, w - 2, current_row_h, ("nav", page_id))
            y_cursor += current_row_h
        # Leave one blank row above the management header and another one
        # between the header and the concrete instance rows below it.
        info_y = y_cursor + 2
        bottom = y + h - 2
        if info_y >= bottom:
            return
        cv.put_text(ix, info_y, self.glyphs.h * (iw - 1), fg=theme.line, bg=theme.panel, max_width=iw - 1)
        info_y += 1
        # Instances panel (click opens the selected instance's detail page)
        if info_y > bottom:
            return
        infos_by_id = {item["record"].id: item for item in self.instance_infos()}
        header = self.tr("instances_section").upper()
        self._button(
            cv,
            ix,
            info_y,
            header,
            ("nav", "instances"),
            selected=self.page == "instances",
            bg_override=theme.panel_alt,
            max_width=max(6, iw - 4),
        )
        plus_x = ix + max(0, iw - 3)
        self._chip(
            cv,
            plus_x,
            info_y,
            "[+]",
            ("instance_new",),
            color=theme.accent_text,
            width=3,
            bg=theme.panel_alt,
        )
        info_y += 2
        list_rows = max(0, bottom - info_y + 1)
        records = self.instances.list()
        if list_rows > 0 and records:
            two_line = list_rows >= len(records) * 2 and h >= 30
            row_h_inst = 2 if two_line else 1
            max_entries = max(1, list_rows // row_h_inst)
            for record in records[:max_entries]:
                if info_y + row_h_inst - 1 > bottom:
                    break
                info = infos_by_id.get(record.id, {})
                active = record.id == self.active_instance_id
                running = bool(info.get("running") or info.get("launching"))
                bg = theme.accent_tint if active else theme.panel
                cv.fill(ix - 1, info_y, iw + 1, row_h_inst, bg=bg)
                if active:
                    cv.put_text(ix - 1, info_y, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                dot = (self.glyphs.bullet if running else self.glyphs.hollow) if self.glyphs.unicode else ("*" if running else "o")
                dot_color = theme.ok if running else theme.muted
                name = self.instance_display_name(record)
                port = info.get("port", "")
                port_text = f":{port}" if port else ""
                avail = max(4, iw - 3)
                line = f"{dot} {name}"
                cv.put_text(ix, info_y, ui.clip_text(line, avail, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text if active else (dot_color if running else theme.ink_soft), bg=bg, bold=active, max_width=max(4, avail - ui.display_width(port_text) - 1))
                if port_text:
                    cv.put_text(ix + iw - len(port_text), info_y, port_text, fg=theme.muted, bg=bg, max_width=len(port_text))
                if two_line:
                    gpus = info.get("gpus") or []
                    gpu_text = "GPU " + (data.format_devices(gpus) if gpus else "-")
                    model_text = info.get("model_name", "")
                    sub = f"{gpu_text} · {model_text}"
                    cv.put_text(ix + 1, info_y + 1, ui.clip_text(sub, max(4, iw - 2), ellipsis=self.glyphs.ellipsis), fg=theme.faint if not active else theme.muted, bg=bg, max_width=max(4, iw - 2))
                cv.add_hit(x + 1, info_y, w - 2, row_h_inst, ("instance_select", record.id))
                info_y += row_h_inst

    def draw_compact_tabs(self, cv: ui.Canvas, x: int, y: int, w: int) -> None:
        theme = self.theme
        css = [
            ("home", "nav_home"),
            ("models", "nav_models"),
            ("topology", "nav_topology"),
            ("profiles", "nav_profiles"),
            ("settings", "nav_settings"),
            ("monitor", "nav_monitor"),
            ("chat", "nav_chat"),
            ("benchmark", "nav_benchmark"),
            ("system", "nav_system"),
        ]
        cx = x
        for idx, (page_id, label_key) in enumerate(css):
            label = f"{idx + 1} {self.tr(label_key)}"
            tw = ui.display_width(label)
            if cx + tw > x + w:
                break
            selected = self.page == page_id and not self.help_open
            focused = selected and self.focus_pane == "nav"
            if focused:
                cv.fill(cx - 1, y, tw + 2, 1, bg=theme.accent_tint)
            cv.put_text(
                cx,
                y,
                label,
                fg=theme.accent_text if selected else theme.ink_soft,
                bg=theme.accent_tint if focused else theme.bg,
                bold=focused,
                max_width=tw,
            )
            cv.add_hit(cx - 1, y, tw + 2, 1, ("nav", page_id))
            cx += tw + 2

    def draw_toasts(self, cv: ui.Canvas, main_x: int, main_y: int, main_w: int, main_h: int) -> None:
        if not self.toasts or main_w < 20 or main_h < 4:
            return
        theme = self.theme
        offset = 0
        for item in reversed(self.toasts[-2:]):
            text = str(item["text"])
            kind = item.get("kind", "info")
            color = {
                "ok": theme.ok,
                "danger": theme.danger,
                "warn": theme.warn,
                "info": theme.accent2,
            }.get(kind, theme.accent2)
            max_w = min(58, main_w - 4)
            wrapped = ui.wrap_text(text, max(8, max_w - 4))[:2]
            w = max(ui.display_width(line) for line in wrapped) + 4
            w = min(main_w - 2, max(18, w))
            h = len(wrapped) + 2
            x = main_x + main_w - w - 1
            y = main_y + main_h - h - 1 - offset
            if y < main_y:
                break
            cv.card(x, y, w, h, bg=theme.panel_alt, border=color, glyphs=self.glyphs, shadow=True)
            for idx, line in enumerate(wrapped):
                cv.put_text(x + 2, y + 1 + idx, ui.clip_text(line, w - 3), fg=theme.ink, bg=theme.panel_alt, max_width=w - 3)
            offset += h + 1

    # ------------------------------------------------------------------
    # Page dispatch + Help
    # ------------------------------------------------------------------

    def draw_page(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        if self.page == "home":
            self.draw_home(cv, x, y, w, h)
        elif self.page == "models":
            self.draw_models(cv, x, y, w, h)
        elif self.page == "profiles":
            self.draw_profiles(cv, x, y, w, h)
        elif self.page == "topology":
            self.draw_topology(cv, x, y, w, h)
        elif self.page == "settings":
            self.draw_settings(cv, x, y, w, h)
        elif self.page == "system":
            self.draw_system(cv, x, y, w, h)
        elif self.page == "monitor":
            self.draw_monitor(cv, x, y, w, h)
        elif self.page == "chat":
            self.draw_chat(cv, x, y, w, h)
        elif self.page == "benchmark":
            self.draw_benchmark(cv, x, y, w, h)
        elif self.page == "instances":
            self.draw_instances(cv, x, y, w, h)

    def draw_help(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=self.tr("help_title"),
            bg=theme.panel,
            border=theme.accent2,
            accent_top=True,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 8 or ih < 4:
            return
        lines: list[tuple[str, ui.Style]] = []

        def add_heading(key: str) -> None:
            lines.append((self.tr(key), ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)))
            lines.append(("", ui.Style(fg=theme.ink, bg=theme.panel)))

        def add_bullet(key: str) -> None:
            bullet = "• " if self.glyphs.unicode else "* "
            wrapped = ui.wrap_text(self.tr(key), max(8, iw - 5))
            for idx, line in enumerate(wrapped):
                prefix = bullet if idx == 0 else "  "
                lines.append((prefix + line, ui.Style(fg=theme.ink_soft, bg=theme.panel)))
            lines.append(("", ui.Style(fg=theme.ink, bg=theme.panel)))

        add_heading("help_keys")
        for key in (
            "help_key_nav",
            "help_key_tabs",
            "help_key_lang",
            "help_key_quit",
            "help_key_launch",
            "help_key_lists",
            "help_key_chat",
            "help_key_fold",
            "help_key_tools",
            "help_key_numbers",
            "help_key_overrides",
        ):
            add_bullet(key)
        add_heading("help_sources")
        for key in (
            "help_key_tools",
            "help_source_monitor",
            "help_source_browser",
            "help_source_state",
            "help_source_update",
            "help_source_cache",
            "help_source_lang",
        ):
            add_bullet(key)
        visible_rows = max(1, ih - 1)
        max_scroll = max(0, len(lines) - visible_rows)
        self.help_scroll = max(0, min(max_scroll, getattr(self, "help_scroll", 0)))
        # Reserve the last content row for the Close button.
        draw_rows = max(1, ih - 1)
        for row in range(draw_rows):
            idx = self.help_scroll + row
            if idx >= len(lines):
                break
            text, style = lines[idx]
            bg = theme.accent_tint if False else theme.panel
            cv.put_text(ix, iy + row, ui.clip_text(text, iw - 1), fg=style.fg, bg=bg, bold=style.bold, max_width=iw - 1)
        if len(lines) > draw_rows:
            self._scrollbar(
                cv,
                ix + iw - 1,
                iy,
                draw_rows,
                total=len(lines),
                visible=draw_rows,
                top=self.help_scroll,
                bg=theme.panel,
                target="help",
            )
        cv.add_hit(ix, iy, iw, draw_rows, ("help_scroll",), wheel=True)
        self._button(
            cv,
            ix + iw - 9,
            iy + ih - 1,
            self.tr("close"),
            ("help_close",),
            max_width=10,
            bg_override=theme.panel,
        )

    # ------------------------------------------------------------------
    # Home
    # ------------------------------------------------------------------

    def draw_home(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        if h < 8:
            self._card(cv, x, y, w, h, title=t("home_title"))
            return
        hero_h = 7 if h >= 22 else 6
        ok, message = self.validate_launch_config()
        if ok and self.cached_runtime_image_state() == "missing":
            ok = False
            message = t("runtime_image_missing")
        route = self.active_route()
        launch = self.launch_snapshot()
        self._card(
            cv,
            x,
            y,
            w,
            hero_h,
            title=t("home_title"),
            subtitle=t("home_subtitle"),
            bg=theme.panel,
            border=theme.edge,
            accent_top=True,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, hero_h)
        if iw < 10 or ih < 3:
            return
        # Readiness line
        status_color = theme.ok if ok else theme.warn
        status_text = t("home_ready") if ok else t("home_not_ready")
        dot = self.glyphs.bullet if self.glyphs.unicode else "*"
        cv.put_text(ix, iy, f"{dot} ", fg=status_color, bg=theme.panel)
        cv.put_text(ix + 2, iy, status_text, fg=status_color, bg=theme.panel, bold=True)
        model_path = self.config.get("MODEL_DIR", "")
        model_name = Path(model_path).name if model_path else t("model_missing")
        summary = f"{model_name}  ·  {self.topology_summary()}"
        sx = ix + 3 + ui.display_width(status_text)
        if iw > sx - ix + 4:
            cv.put_text(sx, iy, summary, fg=theme.muted, bg=theme.panel, max_width=iw - (sx - ix))
        # Service line
        row_y = iy + 1
        if launch.get("running"):
            elapsed = max(0.0, time.time() - float(launch.get("started") or time.time()))
            text = f"{self.spinner} {t('starting_service')}  {elapsed:.0f}s"
            cv.put_text(ix, row_y, ui.clip_text(text, iw), fg=theme.warn, bg=theme.panel, max_width=iw)
            cv.add_hit(ix, row_y, iw, 1, ("home_resume_launch",))
        elif route is not None:
            label, color = self._route_status(route)
            glyph = self.glyphs.bullet if self.glyphs.unicode else "*"
            speed = f"↓ {route.decode:.1f} tok/s  ↑ {route.prefill:.1f} tok/s"
            base = f"{glyph} {label}  ·  {route.display_name}  :{route.port or '?'}"
            cv.put_text(ix, row_y, base, fg=color, bg=theme.panel, bold=True, max_width=max(4, iw - 1))
            base_w = ui.display_width(base)
            if base_w + 4 < iw:
                avail = max(4, iw - base_w - 3)
                speed_text = speed
                kv_total = self._home_kv_total(route)
                if kv_total > 0:
                    candidate = f"{speed}  ·  {t('home_kv_short', tokens=_monitor_count(kv_total))}"
                    if ui.display_width(candidate) <= avail:
                        speed_text = candidate
                cv.put_text(
                    ix + base_w + 3,
                    row_y,
                    ui.clip_text(speed_text, avail, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text,
                    bg=theme.panel,
                    max_width=avail,
                )
            cv.add_hit(ix, row_y, iw, 1, ("home_service",))
        else:
            glyph = self.glyphs.hollow if self.glyphs.unicode else "o"
            cv.put_text(ix, row_y, f"{glyph} {t('no_service')}", fg=theme.muted, bg=theme.panel, max_width=iw)
        # Action buttons
        row_y = iy + 2
        actions = self.home_action_ids()
        self.home_focus = max(0, min(len(actions) - 1, self.home_focus))
        bx = ix
        labels = {
            "start": t("start"),
            "stop": t("stop"),
            "restart": t("restart"),
            "build": t("build_image_running") if self.build_snapshot().get("running") else t("build_image"),
            "chat": t("open_chat"),
            "monitor": t("open_monitor"),
        }
        if launch.get("running"):
            labels["start"] = t("launch_modal_title")
        for idx, action in enumerate(actions):
            label = labels.get(action, action)
            primary = action in {"start", "stop", "build"} and not (launch.get("running") and action == "start")
            if launch.get("running") and action == "start":
                primary = False
            danger = action == "stop"
            selected = idx == self.home_focus
            max_w = max(6, ix + iw - bx)
            bw = self._button(
                cv,
                bx,
                row_y,
                label,
                ("home_action", action),
                primary=primary,
                danger=danger,
                selected=selected,
                bg_override=theme.panel,
                max_width=max_w,
            )
            bx += bw + 1
            if bx >= ix + iw:
                break
        # Runtime summary
        if ih >= 4:
            row_y = iy + 3
            summary_bits = [
                f"{t('label_port')} {self.config.get('PORT', '8000')}",
                f"{t('label_mode')} {self.policy_summary_text()}",
                f"{t('label_scope')} {self.config.get('SERVICE_SCOPE', 'local')}",
                f"{t('label_seqs')} {self.max_concurrent_slots()}",
            ]
            if self.config.get("MAX_MODEL_LEN"):
                summary_bits.append(f"{t('label_ctx')} {self.config.get('MAX_MODEL_LEN')}")
            summary_bits.append(t("chat_live_on" if self.ui_state.live_metrics else "chat_live_off"))
            text = "  ·  ".join(summary_bits)
            cv.put_text(ix, row_y, ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw)
        if ih >= 5:
            row_y = iy + 4
            if route is not None:
                profile = route.profile or self.config.profile or "-"
                mode = route.mode or self.config.get("MODE", "-")
                layout = route.layout or self.topology_summary()
                detail = f"{t('home_profile')}: {profile}  ·  {t('label_mode')} {mode}  ·  {layout}"
                if route.log_tail:
                    detail += f"  ·  {t('service_log_tail')}: {route.log_tail}"
            else:
                detail = self.config.profile or t("home_profile_none")
            cv.put_text(ix, row_y, ui.clip_text(detail, iw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, max_width=iw)

        rest_y = y + hero_h + 1
        rest_h = h - hero_h - 1
        if rest_h < 4:
            return
        if w >= 70:
            left_w = int((w - 1) * 0.57)
            right_w = w - left_w - 1
            left_x, right_x = x, x + left_w + 1
        else:
            left_w = w
            right_w = 0
            left_x, right_x = x, x
        self._draw_home_summary(cv, left_x, rest_y, left_w, rest_h)
        if right_w >= 18:
            check_h = min(rest_h, 12) if rest_h >= 16 else max(5, rest_h // 2)
            self._draw_home_checklist(cv, right_x, rest_y, right_w, check_h)
            remaining = rest_h - check_h - 1
            if remaining >= 5:
                self._draw_home_service_card(cv, right_x, rest_y + check_h + 1, right_w, remaining)

    def _draw_home_summary(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("home_summary"),
            subtitle=t("home_click_to_edit"),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 8 or ih < 2:
            return
        model_path = self.config.get("MODEL_DIR", "")
        draft_path = self.config.get("SPECULATIVE_MODEL", "")
        family = self.config.get("MODEL_FAMILY", "")
        quant = self.config.get("QUANTIZATION", "")
        model_detail = " · ".join(x for x in (family, quant) if x)
        profile = self.config.profile
        matches = self._matching_profile_count()
        if profile:
            profile_value = profile
            profile_sub = ""
        else:
            profile_value = t("home_profile_none")
            profile_sub = t("home_profile_recommended", count=matches) if matches else ""
        live_sub = t("home_live_metrics_on" if self.ui_state.live_metrics else "home_live_metrics_off")
        runtime_bits = [
            f"{t('label_mode')} {self.policy_summary_text()}",
            f"{t('label_port')} {self.config.get('PORT', '8000')}",
            f"{t('label_scope')} {self.config.get('SERVICE_SCOPE', 'local')}",
            f"{t('label_seqs')} {self.max_concurrent_slots()}",
        ]
        if self.config.get("MAX_MODEL_LEN"):
            runtime_bits.append(f"{t('label_ctx')} {self.config.get('MAX_MODEL_LEN')}")
        if self.config.get("KV_CACHE_DTYPE"):
            runtime_bits.append(f"{t('label_kv')} {self.config.get('KV_CACHE_DTYPE')}")
        sections = [
            (
                "models",
                t("home_target"),
                model_path or t("model_missing"),
                model_detail,
                theme.accent_text,
            ),
            (
                "draft",
                t("home_draft"),
                draft_path or t("draft_none"),
                "",
                theme.info,
            ),
            (
                "profiles",
                t("home_profile"),
                profile_value,
                profile_sub or ("  ·  ".join(x for x in (t("home_live_metrics"), live_sub) if x) if profile else live_sub),
                theme.ok if profile else theme.muted,
            ),
            (
                "topology",
                t("home_topology"),
                self.topology_summary(),
                "",
                theme.info,
            ),
            (
                "settings",
                t("home_runtime"),
                "  ·  ".join(runtime_bits),
                "",
                theme.ink_soft,
            ),
        ]
        cursor = iy
        bottom = iy + ih
        for index, (target, label, value, sub, value_color) in enumerate(sections):
            if cursor >= bottom:
                break
            start = cursor
            cv.put_text(ix, cursor, "▌" if self.glyphs.unicode else "|", fg=self.theme.accent if target in {"models", "profiles", "topology", "settings"} else theme.line, bg=theme.panel)
            cv.put_text(ix + 2, cursor, label, fg=theme.ink, bg=theme.panel, bold=True, max_width=max(4, iw - 12))
            edit_hint = t("home_click_to_edit")
            if iw > ui.display_width(label) + ui.display_width(edit_hint) + 8:
                cv.put_text(ix + iw - ui.display_width(edit_hint), cursor, edit_hint, fg=theme.faint, bg=theme.panel)
            cursor += 1
            value_lines = ui.wrap_text(value, max(6, iw - 4))[:2]
            for line in value_lines:
                if cursor >= bottom:
                    break
                cv.put_text(ix + 2, cursor, line, fg=value_color if target != "profiles" else (theme.ok if profile else theme.muted), bg=theme.panel, max_width=iw - 3)
                cursor += 1
            if sub and cursor < bottom:
                cv.put_text(ix + 2, cursor, ui.clip_text(sub, iw - 3, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw - 3)
                cursor += 1
            if index < len(sections) - 1 and cursor < bottom:
                cv.put_text(ix, cursor, self.glyphs.h * max(2, iw - 1), fg=theme.line, bg=theme.panel, max_width=iw - 1)
                cursor += 1
            cv.add_hit(x + 1, start, w - 2, max(1, cursor - start), ("home_goto", target))

    def _matching_profile_count(self) -> int:
        family = self.config.get("MODEL_FAMILY", "")
        quant = self.config.get("QUANTIZATION", "")
        count = 0
        for profile in self.config.profiles:
            if family and profile.family and profile.family != family:
                continue
            if quant and profile.quant and profile.quant != quant:
                continue
            count += 1
        return count

    def _draw_home_checklist(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._card(cv, x, y, w, h, title=t("home_checklist"), bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 1:
            return
        model_ok = bool(self.config.get("MODEL_DIR")) and Path(self.config.get("MODEL_DIR", "")).is_dir()
        topo_ok = self.topology_valid()
        gpu_count = len(self.selected_gpus)
        route = self.active_route()
        profile = self.config.profile or t("home_profile_none")
        matches = self._matching_profile_count()
        check = self.glyphs.check if self.glyphs.unicode else "+"
        cross = self.glyphs.cross if self.glyphs.unicode else "x"
        dot = self.glyphs.bullet if self.glyphs.unicode else "*"
        items: list[tuple[bool | None, str, str]] = [
            (model_ok, t("home_target"), Path(self.config.get("MODEL_DIR", "")).name if model_ok else t("model_missing")),
            (topo_ok, t("home_topology"), self.topology_summary()),
            (True, t("home_profile"), profile if self.config.profile else (f"{t('home_profile_recommended', count=matches)}" if matches else t("home_profile_none"))),
            (self.ui_state.live_metrics, t("home_live_metrics"), t("chat_live_on" if self.ui_state.live_metrics else "chat_live_off")),
            (route is not None, t("home_recent"), (route.display_name if route is not None else t("no_service"))),
            (gpu_count > 0, t("topology_gpus"), str(gpu_count)),
            (self.max_concurrent_slots() > 0, t("max_concurrency"), str(self.max_concurrent_slots())),
        ]
        if self.image_manager.script.is_file():
            image_state = self.cached_runtime_image_state()
            if image_state == "present":
                items.insert(1, (True, t("home_runtime_image"), self.current_runtime_image().split(":", 1)[-1]))
            elif image_state == "missing":
                items.insert(1, (False, t("home_runtime_image"), t("runtime_image_missing_short")))
            else:
                items.insert(1, (None, t("home_runtime_image"), t("runtime_image_checking") if self._image_checking else t("runtime_image_unknown")))
        for idx, (state, label, value) in enumerate(items):
            if idx >= ih:
                break
            if state is True:
                glyph, color = check, theme.ok
            elif state is False:
                glyph, color = cross, theme.warn
            else:
                glyph, color = dot, theme.muted
            cv.put_text(ix, iy + idx, glyph, fg=color, bg=theme.panel, bold=True)
            label_w = min(17, max(8, iw // 2 - 1))
            cv.put_text(ix + 2, iy + idx, ui.clip_text(label, label_w, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=label_w)
            value_x = ix + 2 + label_w + 1
            if value_x < ix + iw:
                cv.put_text(ix + 2 + label_w + 1, iy + idx, ui.clip_text(value, iw - (2 + label_w + 1), ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw - (2 + label_w + 1))

    def _draw_home_service_card(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._card(cv, x, y, w, h, title=t("home_recent"), bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 1:
            return
        route = self.active_route()
        row = iy
        if route is not None:
            label, color = self._route_status(route)
            cv.put_text(ix, row, f"{self.glyphs.bullet if self.glyphs.unicode else '*'} {label}  :{route.port or '?'}", fg=color, bg=theme.panel, bold=True, max_width=iw)
            row += 1
            if row < iy + ih:
                cv.put_text(ix, row, ui.clip_text(f"PID {route.pid}  ·  {route.display_name}", iw, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=iw)
                row += 1
            if row < iy + ih:
                cv.put_text(ix, row, ui.clip_text(f"↓ {route.decode:.1f}  ↑ {route.prefill:.1f} tok/s", iw, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text, bg=theme.panel, max_width=iw)
                row += 1
            kv_total = self._home_kv_total(route)
            if row < iy + ih and kv_total > 0:
                cv.put_text(
                    ix,
                    row,
                    ui.clip_text(
                        t("home_kv_total", tokens=_monitor_count(kv_total)),
                        iw,
                        ellipsis=self.glyphs.ellipsis,
                    ),
                    fg=theme.info,
                    bg=theme.panel,
                    bold=True,
                    max_width=iw,
                )
                row += 1
            for detail in self._home_kv_detail_lines(route, iw - 1):
                if row >= iy + ih:
                    break
                cv.put_text(
                    ix,
                    row,
                    ui.clip_text(detail, iw, ellipsis=self.glyphs.ellipsis),
                    fg=theme.ink_soft,
                    bg=theme.panel,
                    max_width=iw,
                )
                row += 1
            if row < iy + ih and route.model:
                cv.put_text(ix, row, ui.clip_text(route.model, iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw)
                row += 1
            if row < iy + ih and route.log_tail:
                wrapped = ui.wrap_text(route.log_tail, max(6, iw - 1))
                for line in wrapped[: max(0, iy + ih - row - 1)]:
                    cv.put_text(ix, row, line, fg=theme.faint, bg=theme.panel, max_width=iw)
                    row += 1
            cv.add_hit(x + 1, iy, w - 2, max(1, row - iy), ("nav", "monitor"))
        else:
            cv.put_text(ix, row, f"{self.glyphs.hollow if self.glyphs.unicode else 'o'} {t('no_service')}", fg=theme.muted, bg=theme.panel, max_width=iw)
            row += 1
        # Live metrics toggle at the bottom line if space
        toggle_y = iy + ih - 1
        if toggle_y >= row:
            on = self.ui_state.live_metrics
            glyph = self.glyphs.check if on and self.glyphs.unicode else (self.glyphs.cross if not on and self.glyphs.unicode else ("+" if on else "x"))
            color = theme.ok if on else theme.warn
            cv.put_text(ix, toggle_y, f"{glyph} {t('home_live_metrics')}", fg=color, bg=theme.panel, max_width=iw)
            cv.add_hit(x + 1, toggle_y, w - 2, 1, ("toggle_live_metrics",))

    def _home_kv_total(self, route: Any) -> int:
        total = int(getattr(route, "kv_total", 0) or 0)
        if total <= 0:
            blocks = int(getattr(route, "cache_blocks", 0) or 0)
            block_size = int(getattr(route, "cache_block_size", 0) or 0)
            if blocks > 0 and block_size > 0:
                total = blocks * block_size
        return max(0, total)

    def _home_kv_detail_lines(self, route: Any, width: int) -> list[str]:
        t = self.tr
        parts: list[str] = []
        try:
            concurrency = float(
                getattr(route, "kv_cache_max_concurrency", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            concurrency = 0.0
        if concurrency > 0:
            text = t("home_kv_concurrency", value=f"{concurrency:g}")
            context = int(getattr(route, "max_model_len", 0) or 0)
            if context > 0:
                text += f" @ {data.format_benchmark_token_count(context)}"
            parts.append(text)
        blocks = int(getattr(route, "cache_blocks", 0) or 0)
        block_size = int(getattr(route, "cache_block_size", 0) or 0)
        if blocks > 0 and block_size > 0:
            parts.append(t("home_kv_blocks", blocks=blocks, size=block_size))
        dtype = str(getattr(route, "cache_dtype", "") or "").strip()
        if dtype:
            parts.append(dtype)
        if blocks > 0 or block_size > 0 or dtype:
            state = t(
                "monitor_cache_on"
                if getattr(route, "prefix_caching", True)
                else "monitor_cache_off"
            )
            parts.append(t("home_kv_prefix", state=state))
        if not parts:
            return []
        lines: list[str] = []
        current = ""
        limit = max(8, width)
        for part in parts:
            candidate = part if not current else f"{current} · {part}"
            if current and ui.display_width(candidate) > limit:
                lines.append(current)
                current = part
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines[:2]

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def draw_models(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        state = self.browser()
        mode = state.mode
        is_dir_mode = mode.startswith("dir:")
        is_file_mode = mode.startswith("file:")
        is_picker_mode = is_dir_mode or is_file_mode
        if is_dir_mode:
            key = mode.split(":", 1)[1]
            spec = self.field_spec_for_key(key)
            field_label = self.field_label(spec) if spec is not None else key
            title = t("dir_browser_title", label=field_label)
            subtitle = t("dir_browser_subtitle")
        elif is_file_mode:
            key = mode.split(":", 1)[1]
            spec = self.field_spec_for_key(key)
            field_label = self.field_label(spec) if spec is not None else key
            title = t("file_browser_title", label=field_label)
            subtitle = t("file_browser_subtitle")
        elif mode == "draft":
            title = t("models_draft_title")
            subtitle = t("models_draft_subtitle")
        else:
            title = t("models_title")
            subtitle = t("models_subtitle")
        top_h = 4
        self._card(cv, x, y, w, top_h, title=title, subtitle=subtitle, bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        # Row 0: breadcrumb + target/draft switch
        mode_buttons = [] if is_picker_mode else [
            ("target", t("target_short")),
            ("draft", t("draft_short")),
        ]
        bx = ix + iw
        for value, label in reversed(mode_buttons):
            bw = ui.display_width(f"[ {label} ]") if len(label) <= 8 else 10
            label_clipped = ui.clip_text(label, 8, ellipsis=self.glyphs.ellipsis)
            bw = ui.display_width(f"[ {label_clipped} ]")
            bx -= bw
            self._button(
                cv,
                bx,
                iy,
                label_clipped,
                ("models_mode", value),
                primary=mode == value,
                bg_override=theme.panel,
            )
            bx -= 1
        crumb = f"{'▸' if self.glyphs.unicode else '>'} {state.cwd}"
        avail = max(4, bx - 1 - ix)
        cv.put_text(ix, iy, ui.clip_text(crumb, avail, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text, bg=theme.panel, max_width=avail)
        # Row 1: toolbar
        row_y = iy + 1 if ih >= 2 else iy
        selected_entry = (
            state.entries[state.selected]
            if state.entries and 0 <= state.selected < len(state.entries)
            else None
        )
        selected_file = selected_entry if is_file_mode and selected_entry is not None and selected_entry.is_file() else None
        use_label = t("file_use") if is_file_mode else (t("dir_use_here") if is_dir_mode else t("model_use_here"))
        use_w = ui.display_width(f"[ {use_label} ]")
        if use_w > max(10, iw // 3):
            short = t("file_use") if is_file_mode else t("model_use_here")
            use_w = min(use_w, max(10, iw // 3))
        use_x = ix + iw - use_w
        cwd_is_model = False if is_picker_mode else self.model_summary(state.cwd).looks_like_model
        use_path = str(selected_file) if is_file_mode and selected_file is not None else ("" if is_file_mode else str(state.cwd))
        self._button(
            cv,
            use_x,
            row_y,
            use_label,
            ("models_use", use_path, mode),
            primary=(selected_file is not None) if is_file_mode else (cwd_is_model or is_dir_mode),
            disabled=bool(is_file_mode and selected_file is None),
            max_width=use_w,
            bg_override=theme.panel,
        )
        toolbar_buttons = [
            ("models_up", t("up")),
            ("models_home", t("home")),
            ("models_root", t("models_root")),
            ("models_recent", t("recent")),
            ("models_manual", t("model_manual")),
        ]
        tx = ix
        limit_x = use_x - 1
        for action_name, label in toolbar_buttons:
            if tx >= limit_x:
                break
            max_w = max(6, limit_x - tx)
            # estimate width without drawing to avoid overflow
            clipped = ui.clip_text(label, max(1, max_w - 4), ellipsis=self.glyphs.ellipsis)
            bw = ui.display_width(f"[ {clipped} ]")
            if bw > max_w:
                break
            self._button(
                cv,
                tx,
                row_y,
                clipped,
                (action_name,),
                disabled=False,
                bg_override=theme.panel,
                max_width=max_w,
            )
            tx += bw + 1
        # Body
        body_y = y + top_h + 1
        body_h = h - top_h - 1
        if body_h < 4:
            return
        split = w >= 66 and body_h >= 8
        list_w = int((w * 60) // 100) if split else w
        detail_w = w - list_w - 1 if split else 0
        list_title = state.cwd.name or str(state.cwd)
        if is_file_mode:
            list_sub = t("picker_items_count", count=len(state.entries))
        else:
            list_sub = t("folders_count", count=len(state.entries))
            if self.lang == "en" and len(state.entries) == 1:
                list_sub = "1 folder"
        self._card(cv, x, body_y, list_w, body_h, title=list_title, subtitle=list_sub, bg=theme.panel, border=theme.edge)
        lx, ly, lw, lh = cv.content_rect(x, body_y, list_w, body_h)
        if lw < 8 or lh < 2:
            return
        # Filter row
        filter_bg = theme.panel_high
        cv.fill(lx, ly, lw, 1, bg=filter_bg)
        prefix = "⌕ " if self.glyphs.unicode else "/ "
        cv.put_text(lx, ly, prefix, fg=theme.accent if state.filter_focus else theme.muted, bg=filter_bg)
        ui.draw_input_text(
            cv,
            lx + 2,
            ly,
            max(4, lw - 3),
            state.filter,
            placeholder=t("filter"),
            bg=filter_bg,
            focused=state.filter_focus,
            max_lines=1,
            placeholder_fg=theme.faint,
        )
        cv.add_hit(lx, ly, lw, 1, ("models_filter_click",))
        entries_y = ly + 1
        visible_rows = max(1, lh - 1)
        entries = state.entries
        if state.selected < state.scroll:
            state.scroll = state.selected
        elif state.selected >= state.scroll + visible_rows:
            state.scroll = state.selected - visible_rows + 1
        state.scroll = max(0, min(state.scroll, max(0, len(entries) - visible_rows)))
        if not entries:
            empty_key = "file_empty" if is_file_mode else "empty_dir"
            msg = state.error or (t("no_matches") if state.filter.text.strip() else t(empty_key))
            cv.put_text(lx + 1, entries_y + 1 if visible_rows > 1 else entries_y, ui.clip_text(msg, lw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, italic=True, max_width=lw - 2)
        else:
            for row in range(visible_rows):
                idx = state.scroll + row
                if idx >= len(entries):
                    break
                path = entries[idx]
                yrow = entries_y + row
                selected = idx == state.selected
                bg = theme.accent_tint if selected else theme.panel
                cv.fill(lx, yrow, lw, 1, bg=bg)
                if selected:
                    cv.put_text(lx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                if is_dir_mode or (is_file_mode and path.is_dir()):
                    looks_model = False
                    icon = "▸" if self.glyphs.unicode else ">"
                    icon_color = theme.muted
                    meta = ""
                elif is_file_mode:
                    looks_model = False
                    icon = "◆" if self.glyphs.unicode else "*"
                    icon_color = theme.info
                    try:
                        meta = data.format_bytes(path.stat().st_size)
                    except OSError:
                        meta = ""
                else:
                    has_config, family, quant, gguf = self.model_brief(path)
                    looks_model = has_config or gguf > 0
                    if has_config:
                        icon = "◆" if self.glyphs.unicode else "*"
                        icon_color = theme.accent_text
                    elif gguf > 0:
                        icon = "◇" if self.glyphs.unicode else "o"
                        icon_color = theme.info
                    else:
                        icon = "▸" if self.glyphs.unicode else ">"
                        icon_color = theme.muted
                    meta_parts: list[str] = []
                    if has_config:
                        meta_parts.append(family or "model")
                        if quant:
                            meta_parts.append(quant)
                    elif gguf:
                        meta_parts.append(f"GGUF×{gguf}")
                    meta = " · ".join(meta_parts)
                    if not meta:
                        meta = t("model_badge_folder")
                meta_w = ui.display_width(meta)
                show_meta = lw >= 28 and meta_w + 8 < lw
                avail_name = lw - 4 - (meta_w + 1 if show_meta else 0)
                if show_meta:
                    cv.put_text(lx + lw - meta_w, yrow, meta, fg=theme.muted, bg=bg, max_width=meta_w)
                cv.put_text(lx + 2, yrow, icon, fg=icon_color, bg=bg, bold=selected)
                cv.put_text(
                    lx + 4,
                    yrow,
                    ui.clip_text(path.name, max(4, avail_name), ellipsis=self.glyphs.ellipsis),
                    fg=theme.ink if looks_model else theme.ink_soft,
                    bg=bg,
                    bold=selected or looks_model,
                    max_width=max(4, avail_name),
                )
                cv.add_hit(lx, yrow, lw, 1, ("models_row", str(path)))
        cv.add_hit(lx, entries_y, lw, visible_rows, ("models_scroll",), wheel=True)
        if split:
            self._draw_model_details(cv, x + list_w + 1, body_y, detail_w, body_h, mode)

    def _draw_model_details(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, mode: str) -> None:
        if mode.startswith("dir:"):
            self._draw_dir_details(cv, x, y, w, h, mode)
            return
        if mode.startswith("file:"):
            self._draw_file_details(cv, x, y, w, h, mode)
            return
        theme = self.theme
        t = self.tr
        state = self.browser(mode)
        selected = state.entries[state.selected] if state.entries and 0 <= state.selected < len(state.entries) else None
        target = selected or state.cwd
        summary = self.model_summary(target)
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("model_details"),
            subtitle=t("model_badge_model") if summary.looks_like_model else t("model_badge_folder"),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 2:
            return
        buttons: list[tuple[str, object, bool, bool]] = []
        if summary.looks_like_model:
            buttons.append(
                (
                    t("model_use_target") if mode == "target" else t("model_use_draft"),
                    ("models_use", str(target), mode),
                    True,
                    False,
                )
            )
        elif self.model_summary(state.cwd).looks_like_model:
            buttons.append((t("model_use_here"), ("models_use", str(state.cwd), mode), True, False))
        if mode == "draft" and self.config.get("SPECULATIVE_MODEL", ""):
            buttons.append((t("clear"), ("models_clear_draft",), False, True))
        button_row_used = 0
        if buttons and ih >= 3:
            button_row_used = 1
        lines: list[tuple[str, ui.Style]] = []
        normal = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        muted = ui.Style(fg=theme.muted, bg=theme.panel)
        accent = ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)
        if summary.looks_like_model:
            badge = f"{'✓' if self.glyphs.unicode else '+'} {t('model_badge_model') if summary.has_config else t('model_badge_gguf')}"
            lines.append((badge, ui.Style(fg=theme.ok, bg=theme.panel, bold=True)))
            lines.append((t("model_path"), muted))
            for wl in ui.wrap_text(str(summary.path), max(4, iw - 1))[:2]:
                lines.append((wl, normal))
            fields = []
            if summary.family:
                fields.append((t("model_family"), summary.family))
            if summary.quant:
                fields.append((t("model_quant"), summary.quant))
            if summary.model_type or summary.architectures:
                arch = summary.model_type or ", ".join(summary.architectures[:2])
                fields.append((t("model_arch"), arch))
            if summary.native_context:
                fields.append((t("model_context"), f"{summary.native_context:,}"))
            if summary.config_size_files:
                fields.append((t("model_files"), str(summary.config_size_files)))
            if summary.gguf_files:
                fields.append((t("model_gguf"), ", ".join(summary.gguf_files[:2])))
            for key, value in fields:
                if len(f"{key}: {value}") > iw:
                    lines.append((f"{key}:", muted))
                    for wl in ui.wrap_text(value, max(4, iw - 2))[:2]:
                        lines.append(("  " + wl, accent))
                else:
                    lines.append((f"{key}: ", muted))
                    lines[-1] = (f"{key}: {value}", normal)
        else:
            lines.append((f"{'!' if self.glyphs.unicode else 'i'} {t('no_models_here')}", ui.Style(fg=theme.warn, bg=theme.panel, bold=True)))
            for wl in ui.wrap_text(t("model_folder_hint"), max(4, iw - 1))[:3]:
                lines.append((wl, muted))
            lines.append((t("model_path"), muted))
            for wl in ui.wrap_text(str(target), max(4, iw - 1))[:2]:
                lines.append((wl, normal))
        max_lines = max(1, ih - button_row_used)
        for idx, (text, style) in enumerate(lines[:max_lines]):
            cv.put_text(ix, iy + idx, ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis), fg=style.fg, bg=style.bg, bold=style.bold, max_width=iw)
        if buttons and button_row_used:
            bx = ix + iw
            row_y = iy + ih - 1
            for label, action, primary, danger in reversed(buttons):
                bw = ui.display_width(f"[ {label} ]")
                max_bw = max(8, ix + iw - ix)
                if bw > bx - ix:
                    bw = max(8, bx - ix)
                draw_w = min(bw, max(8, bx - ix))
                bx -= draw_w
                self._button(
                    cv,
                    bx,
                    row_y,
                    label,
                    action,
                    primary=primary,
                    danger=danger,
                    max_width=draw_w,
                    bg_override=theme.panel,
                )
                bx -= 1

    def _draw_dir_details(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, mode: str) -> None:
        theme = self.theme
        t = self.tr
        state = self.browser(mode)
        selected = state.entries[state.selected] if state.entries and 0 <= state.selected < len(state.entries) else None
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("dir_details"),
            subtitle=state.cwd.name or str(state.cwd),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 2:
            return
        button_row = 1 if ih >= 3 else 0
        lines: list[tuple[str, str, bool]] = [
            (t("dir_current"), theme.muted, False),
        ]
        for line in ui.wrap_text(str(state.cwd), max(4, iw - 1))[:3]:
            lines.append((line, theme.ink_soft, False))
        if selected is not None:
            lines.append((t("dir_selected"), theme.muted, False))
            for line in ui.wrap_text(str(selected), max(4, iw - 1))[:2]:
                lines.append((line, theme.accent_text, True))
        else:
            for line in ui.wrap_text(t("dir_empty"), max(4, iw - 1))[:3]:
                lines.append((line, theme.faint, False))
        max_lines = max(1, ih - button_row)
        for idx, (text, color, bold) in enumerate(lines[:max_lines]):
            cv.put_text(
                ix,
                iy + idx,
                ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                bold=bold,
                max_width=iw,
            )
        if button_row:
            label = t("dir_use_here")
            bw = ui.display_width(f"[ {label} ]")
            bx = ix + iw - bw
            self._button(
                cv,
                bx,
                iy + ih - 1,
                label,
                ("models_use", str(state.cwd), mode),
                primary=True,
                max_width=bw,
                bg_override=theme.panel,
            )

    def _draw_file_details(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, mode: str) -> None:
        theme = self.theme
        t = self.tr
        state = self.browser(mode)
        selected = state.entries[state.selected] if state.entries and 0 <= state.selected < len(state.entries) else None
        selected_file = selected if selected is not None and selected.is_file() else None
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("file_details"),
            subtitle=selected_file.name if selected_file is not None else (state.cwd.name or str(state.cwd)),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 2:
            return
        button_row = 1 if ih >= 3 and selected_file is not None else 0
        lines: list[tuple[str, str, bool]] = [
            (t("dir_current"), theme.muted, False),
        ]
        for line in ui.wrap_text(str(state.cwd), max(4, iw - 1))[:2]:
            lines.append((line, theme.ink_soft, False))
        if selected_file is not None:
            lines.append((t("file_selected"), theme.muted, False))
            for line in ui.wrap_text(str(selected_file), max(4, iw - 1))[:3]:
                lines.append((line, theme.accent_text, True))
            try:
                lines.append((f"{t('file_size')}: {data.format_bytes(selected_file.stat().st_size)}", theme.muted, False))
            except OSError:
                pass
        elif selected is not None:
            lines.append((t("dir_selected"), theme.muted, False))
            for line in ui.wrap_text(str(selected), max(4, iw - 1))[:2]:
                lines.append((line, theme.ink_soft, False))
        else:
            for line in ui.wrap_text(t("file_empty"), max(4, iw - 1))[:3]:
                lines.append((line, theme.faint, False))
        max_lines = max(1, ih - button_row)
        for idx, (text, color, bold) in enumerate(lines[:max_lines]):
            cv.put_text(
                ix,
                iy + idx,
                ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                bold=bold,
                max_width=iw,
            )
        if button_row:
            label = t("file_use")
            bw = ui.display_width(f"[ {label} ]")
            bx = ix + iw - bw
            self._button(
                cv,
                bx,
                iy + ih - 1,
                label,
                ("models_use", str(selected_file), mode),
                primary=True,
                max_width=bw,
                bg_override=theme.panel,
            )

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------

    def draw_profiles(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._sync_profile_selection()
        show_all = self.profile_show_all
        profiles = self.profiles_list()
        entries = [] if show_all else self.profile_tree_entries()
        selected = self.selected_profile()
        selected_entry = None if show_all else self.selected_profile_entry()
        # Row 0 filter, row 1 regular actions, row 2 gap, row 3 highlighted guide.
        top_h = 6
        self._card(cv, x, y, w, top_h, title=t("profiles_title"), subtitle=t("profiles_subtitle"), bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        # Row 0: filter + model summary
        filter_w = min(34, max(14, iw // 2))
        filter_bg = theme.panel_high
        cv.fill(ix, iy, filter_w, 1, bg=filter_bg)
        cv.put_text(ix, iy, "⌕ " if self.glyphs.unicode else "/ ", fg=theme.accent if self.profile_filter_focus else theme.muted, bg=filter_bg)
        ui.draw_input_text(
            cv,
            ix + 2,
            iy,
            max(4, filter_w - 3),
            self.profile_filter,
            placeholder=t("filter"),
            bg=filter_bg,
            focused=self.profile_filter_focus,
            max_lines=1,
            placeholder_fg=theme.faint,
        )
        cv.add_hit(ix, iy, filter_w, 1, ("profiles_filter",))
        family = self.config.get("MODEL_FAMILY", "") or data.detect_model_family(self.config.get("MODEL_DIR", ""))
        quant = self.config.get("QUANTIZATION", "")
        summary = f"{family or '?'}"
        if quant:
            summary += f" / {quant}"
        summary += f"  ·  {len(self.selected_gpus)} GPU"
        sx = ix + filter_w + 2
        if sx < ix + iw - 4:
            cv.put_text(sx, iy, ui.clip_text(summary, ix + iw - sx, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=ix + iw - sx)
        # Row 1: buttons
        row_y = iy + 1 if ih >= 2 else iy
        bx = ix
        buttons: list[tuple[str, str, bool]] = []
        if show_all:
            buttons.append(("profiles_toggle_all", t("profiles_folders"), False))
        else:
            buttons.append(("profiles_toggle_all", t("profiles_show_all"), False))
            if self.profile_cwd:
                buttons.append(("profiles_up", t("up"), False))
        buttons.extend(
            [
                ("profiles_toggle_match", t("matches_only"), self.profile_match_only),
                ("profiles_save", t("profiles_save"), False),
                ("profiles_clear", t("profiles_clear"), False),
            ]
        )
        for action_name, label, is_selected in buttons:
            if bx >= ix + iw:
                break
            max_w = ix + iw - bx
            est = ui.display_width(f"[ {label} ]")
            if est > max_w:
                break
            bw = self._button(
                cv,
                bx,
                row_y,
                label,
                (action_name,),
                selected=is_selected,
                bg_override=theme.panel,
                max_width=max_w,
            )
            bx += bw + 1
        guide_y = row_y + 2
        if guide_y < iy + ih:
            guide_prefix = "✦ " if self.glyphs.unicode else "* "
            guide_label = f"{guide_prefix}{t('profiles_guide')}"
            self._button(
                cv,
                ix,
                guide_y,
                guide_label,
                ("profiles_guide",),
                primary=True,
                bg_override=theme.panel,
                max_width=iw,
            )
        active_text = f"{t('profile_active')}: {self.config.profile}" if self.config.profile else t("home_profile_none")
        active_w = ui.display_width(active_text)
        if bx + active_w + 2 < ix + iw:
            cv.put_text(ix + iw - active_w, row_y, active_text, fg=theme.ok if self.config.profile else theme.muted, bg=theme.panel, max_width=active_w)

        body_y = y + top_h + 1
        body_h = h - top_h - 1
        if body_h < 4:
            return
        split = w >= 66 and body_h >= 8
        list_w = int((w * 55) // 100) if split else w
        preview_w = w - list_w - 1 if split else 0
        if show_all:
            list_title = t("nav_profiles")
            list_sub = str(len(profiles))
        else:
            list_title = self.profile_cwd.rsplit("/", 1)[-1] if self.profile_cwd else t("nav_profiles")
            crumb = self.profile_cwd or "/"
            marker = "▸" if self.glyphs.unicode else ">"
            list_sub = f"{marker} {crumb} · {len(entries)}"
        self._card(cv, x, body_y, list_w, body_h, title=list_title, subtitle=list_sub, bg=theme.panel, border=theme.edge)
        lx, ly, lw, lh = cv.content_rect(x, body_y, list_w, body_h)
        if lw < 8 or lh < 2:
            return
        item_count = len(entries) if not show_all else len(profiles)
        if not item_count:
            text = t("no_matches") if self.config.profiles else t("no_profiles", dir=self._profile_root())
            wrapped = ui.wrap_text(text, max(6, lw - 2))[: max(1, lh - 1)]
            for idx, line in enumerate(wrapped):
                cv.put_text(lx + 1, ly + idx, line, fg=theme.muted, bg=theme.panel, italic=True, max_width=lw - 2)
            if split:
                self._draw_profile_preview(cv, x + list_w + 1, body_y, preview_w, body_h, None)
            return
        if show_all:
            selected_index = max(0, next((i for i, p in enumerate(profiles) if str(p.path) == self.profile_selected_path), 0))
        else:
            selected_index = max(0, next((i for i, entry in enumerate(entries) if entry.key == self.profile_tree_selected), 0))
        item_rows = 2 if lh >= 8 else 1
        visible_items = max(1, lh // item_rows)
        if selected_index < self.profile_scroll:
            self.profile_scroll = selected_index
        elif selected_index >= self.profile_scroll + visible_items:
            self.profile_scroll = selected_index - visible_items + 1
        max_scroll = max(0, item_count - visible_items)
        self.profile_scroll = max(0, min(max_scroll, self.profile_scroll))
        for row in range(visible_items):
            idx = self.profile_scroll + row
            if idx >= item_count:
                break
            yrow = ly + row * item_rows
            is_selected = idx == selected_index
            bg = theme.accent_tint if is_selected else theme.panel
            cv.fill(lx, yrow, lw, item_rows, bg=bg)
            if is_selected:
                cv.put_text(lx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            if not show_all:
                entry = entries[idx]
                if entry.kind == "dir":
                    count_text = t("profiles_folder_count", count=entry.count)
                    if lw >= 26 and ui.display_width(count_text) + 8 < lw:
                        meta = count_text
                    elif lw >= 16:
                        meta = str(entry.count)
                    else:
                        meta = ""
                    meta_w = ui.display_width(meta)
                    avail = max(4, lw - 5 - (meta_w + 1 if meta else 0))
                    cv.put_text(lx + 2, yrow, "▸" if self.glyphs.unicode else ">", fg=theme.info, bg=bg, bold=is_selected)
                    cv.put_text(
                        lx + 4,
                        yrow,
                        ui.clip_text(entry.name, avail, ellipsis=self.glyphs.ellipsis),
                        fg=theme.accent_text if is_selected else theme.ink,
                        bg=bg,
                        bold=True,
                        max_width=avail,
                    )
                    if meta:
                        cv.put_text(lx + lw - meta_w, yrow, meta, fg=theme.muted, bg=bg, max_width=meta_w)
                    if item_rows == 2:
                        hint = t("profiles_folder_hint")
                        cv.put_text(
                            lx + 4,
                            yrow + 1,
                            ui.clip_text(hint, max(4, lw - 5), ellipsis=self.glyphs.ellipsis),
                            fg=theme.faint,
                            bg=bg,
                            max_width=max(4, lw - 5),
                        )
                    cv.add_hit(lx, yrow, lw, item_rows, ("profiles_dir_row", entry.relative))
                    continue
                profile = entry.profile
            else:
                profile = profiles[idx]
            if profile is None:
                continue
            is_active = profile.relative == self.config.profile
            name = profile.path.name
            score = f"★{profile.score}" if self.glyphs.unicode else f"*{profile.score}"
            score_color = theme.ok if profile.score >= 100 else (theme.info if profile.score > 0 else theme.faint)
            score_w = ui.display_width(score)
            cv.put_text(lx + 2, yrow, ui.clip_text(name, max(6, lw - 5 - score_w)), fg=theme.accent_text if is_selected else theme.ink, bg=bg, bold=is_selected or is_active, max_width=max(6, lw - 5 - score_w))
            if lw > 16:
                cv.put_text(lx + lw - score_w, yrow, score, fg=score_color, bg=bg, max_width=score_w)
            if item_rows == 2:
                bits = [profile.family or "?", profile.quant or "-", profile.kv_dtype or "kv?"]
                if profile.max_model_len:
                    bits.append(f"{t('label_ctx')} {profile.max_model_len}")
                if profile.speculative and profile.speculative not in {"none", "None"}:
                    bits.append(profile.speculative)
                meta_line = " · ".join(bits) + (f" {t('profile_active')}" if is_active else "")
                cv.put_text(lx + 2, yrow + 1, ui.clip_text(meta_line, max(4, lw - 3), ellipsis=self.glyphs.ellipsis), fg=theme.ok if is_active else theme.muted, bg=bg, max_width=max(4, lw - 3))
            cv.add_hit(lx, yrow, lw, item_rows, ("profiles_row", str(profile.path)))
        cv.add_hit(lx, ly, lw, visible_items * item_rows, ("profiles_scroll",), wheel=True)
        if split:
            if not show_all and selected is None and selected_entry is not None and selected_entry.kind == "dir":
                self._draw_profile_folder_preview(cv, x + list_w + 1, body_y, preview_w, body_h, selected_entry)
            else:
                self._draw_profile_preview(cv, x + list_w + 1, body_y, preview_w, body_h, selected)

    def _draw_profile_folder_preview(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, entry: data.ProfileEntry) -> None:
        theme = self.theme
        t = self.tr
        self._card(cv, x, y, w, h, title=t("profiles_folder_preview"), subtitle=entry.name, bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 2:
            return
        accent = ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)
        normal = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        muted = ui.Style(fg=theme.muted, bg=theme.panel)
        lines: list[tuple[str, ui.Style]] = []
        for line in ui.wrap_text(entry.relative, max(6, iw - 1)):
            lines.append((line, accent))
        lines.append(("", normal))
        lines.append((t("profiles_folder_count", count=entry.count), normal))
        lines.append((t("profiles_folder_hint"), muted))
        lines.append(("", normal))
        for line in ui.wrap_text(f"{t('profiles_path')}: {entry.path}", max(6, iw - 1)):
            lines.append((line, muted))
        buttons_h = 1 if ih >= 3 else 0
        visible_rows = max(1, ih - buttons_h)
        max_scroll = max(0, len(lines) - visible_rows)
        self.profile_preview_scroll = max(0, min(max_scroll, self.profile_preview_scroll))
        for row in range(visible_rows):
            idx = self.profile_preview_scroll + row
            if idx >= len(lines):
                break
            text, style = lines[idx]
            cv.put_text(ix, iy + row, ui.clip_text(text, iw - 1, ellipsis=self.glyphs.ellipsis), fg=style.fg, bg=theme.panel, bold=style.bold, max_width=iw - 1)
        if len(lines) > visible_rows:
            self._scrollbar(cv, ix + iw - 1, iy, visible_rows, total=len(lines), visible=visible_rows, top=self.profile_preview_scroll, bg=theme.panel, target="profile_preview")
        cv.add_hit(ix, iy, iw, visible_rows, ("profiles_preview_scroll",), wheel=True)
        if ih >= 3:
            self._button(
                cv,
                ix,
                iy + ih - 1,
                t("profiles_folder_open"),
                ("profiles_open", entry.relative),
                primary=True,
                bg_override=theme.panel,
            )

    def _draw_profile_preview(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, profile: data.ProfileInfo | None) -> None:
        theme = self.theme
        t = self.tr
        self._card(cv, x, y, w, h, title=t("profiles_preview"), subtitle=profile.path.name if profile else "", bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 2:
            return
        if profile is None:
            cv.put_text(ix, iy, t("no_matches"), fg=theme.muted, bg=theme.panel)
            return
        lines: list[tuple[str, ui.Style]] = []
        accent = ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)
        normal = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        muted = ui.Style(fg=theme.muted, bg=theme.panel)
        for wl in ui.wrap_text(profile.relative, max(6, iw - 1)):
            lines.append((wl, accent))
        lines.append(("", normal))
        bits = [profile.family or "-", profile.quant or "-", profile.kv_dtype or "kv -"]
        lines.append(("  ·  ".join(bits), muted))
        if profile.topology_hint:
            lines.append((profile.topology_hint, ui.Style(fg=theme.info, bg=theme.panel)))
        lines.append(("", normal))
        lines.append((f"{t('profile_recommend_score')}  {'★' if self.glyphs.unicode else '*'}{profile.score}", ui.Style(fg=theme.ok if profile.score >= 100 else theme.muted, bg=theme.panel)))
        lines.append(("", normal))
        ordered_keys = [k for k in data.PROFILE_KEYS if k in profile.values]
        extras = sorted(k for k in profile.values if k not in ordered_keys)
        for key in ordered_keys + extras:
            value = profile.values[key]
            text = f"{key} = {value}"
            wrapped = ui.wrap_text(text, max(6, iw - 1))
            for wl in wrapped[:2]:
                lines.append((wl, normal))
        buttons_h = 1 if ih >= 3 else 0
        visible_rows = max(1, ih - buttons_h)
        max_scroll = max(0, len(lines) - visible_rows)
        self.profile_preview_scroll = max(0, min(max_scroll, self.profile_preview_scroll))
        for row in range(visible_rows):
            idx = self.profile_preview_scroll + row
            if idx >= len(lines):
                break
            text, style = lines[idx]
            cv.put_text(ix, iy + row, ui.clip_text(text, iw - 1, ellipsis=self.glyphs.ellipsis), fg=style.fg, bg=theme.panel, bold=style.bold, max_width=iw - 1)
        if len(lines) > visible_rows:
            self._scrollbar(cv, ix + iw - 1, iy, visible_rows, total=len(lines), visible=visible_rows, top=self.profile_preview_scroll, bg=theme.panel, target="profile_preview")
        cv.add_hit(ix, iy, iw, visible_rows, ("profiles_preview_scroll",), wheel=True)
        if ih >= 3:
            row_y = iy + ih - 1
            is_active = profile.relative == self.config.profile
            label = t("profile_active") if is_active else t("apply")
            self._button(
                cv,
                ix,
                row_y,
                label,
                ("profiles_apply", str(profile.path)),
                primary=not is_active,
                selected=is_active,
                bg_override=theme.panel,
            )
            if not is_active and iw >= 26:
                hint = t("home_click_to_edit")
                cv.put_text(ix + iw - ui.display_width(hint), row_y, hint, fg=theme.faint, bg=theme.panel, max_width=ui.display_width(hint))

    # ------------------------------------------------------------------
    # Topology
    # ------------------------------------------------------------------

    def draw_topology(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        top_h = 4
        self._card(cv, x, y, w, top_h, title=t("topology_title"), subtitle=t("topology_subtitle"), bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        valid = self.topology_valid()
        summary_color = theme.ok if valid else theme.warn
        cv.put_text(ix, iy, ui.clip_text(self.topology_summary(), iw - 1, ellipsis=self.glyphs.ellipsis), fg=summary_color, bg=theme.panel, bold=True, max_width=iw)
        row_y = iy + 1 if ih >= 2 else iy
        bx = ix
        for action_name, label, primary in (
            ("topo_recommend", t("topology_recommend"), False),
            ("topo_refresh", t("topology_refresh"), False),
            ("topo_manual", t("topology_manual"), False),
        ):
            if bx >= ix + iw:
                break
            max_w = ix + iw - bx
            est = ui.display_width(f"[ {label} ]")
            if est > max_w:
                continue
            bw = self._button(cv, bx, row_y, label, (action_name,), primary=primary, bg_override=theme.panel, max_width=max_w)
            bx += bw + 1
        body_y = y + top_h + 1
        body_h = h - top_h - 1
        if body_h < 4:
            return
        if w >= 60:
            left_w = max(26, min(40, int((w * 40) // 100)))
            right_x = x + left_w + 1
            right_w = w - left_w - 1
        else:
            left_w = w
            right_x = x
            right_w = 0
            right_top = body_y + body_h
        # GPU list card
        self._card(cv, x, body_y, left_w, body_h, title=t("topology_gpus"), subtitle=f"{len(self.selected_gpus)}/{len(self.gpus)}", bg=theme.panel, border=theme.edge)
        gx, gy, gw, gh = cv.content_rect(x, body_y, left_w, body_h)
        if gw >= 6 and gh >= 1:
            if not self.gpus:
                wrapped = ui.wrap_text(t("topology_no_gpu"), max(6, gw - 1))[: max(1, gh - 1)]
                for idx, line in enumerate(wrapped):
                    cv.put_text(gx, gy + idx, line, fg=theme.warn, bg=theme.panel, max_width=gw - 1)
                cv.add_hit(gx, gy, gw, max(1, len(wrapped)), ("topo_manual",))
            else:
                check = self.glyphs.check if self.glyphs.unicode else "x"
                empty = " "
                focus_idx = max(0, min(len(self.gpus) - 1, int(getattr(self, "topo_gpu_focus", 0) or 0)))
                visible_gpu_rows = max(1, gh)
                gpu_start = 0
                if len(self.gpus) > visible_gpu_rows:
                    gpu_start = max(0, min(len(self.gpus) - visible_gpu_rows, focus_idx - visible_gpu_rows // 2))
                for pos, idx in enumerate(range(gpu_start, min(len(self.gpus), gpu_start + visible_gpu_rows))):
                    gpu = self.gpus[idx]
                    yrow = gy + pos
                    selected = gpu.index in self.selected_gpus
                    focused = idx == focus_idx
                    bg = theme.accent_tint if selected else (theme.panel_high if focused else theme.panel)
                    cv.fill(gx, yrow, gw, 1, bg=bg)
                    if selected:
                        cv.put_text(gx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                    elif focused:
                        cv.put_text(gx, yrow, "▸" if self.glyphs.unicode else ">", fg=theme.info, bg=bg, bold=True)
                    mark = check if selected else empty
                    cv.put_text(gx + 2, yrow, f"[{mark}]", fg=theme.ok if selected else theme.muted, bg=bg, bold=selected)
                    arch_class = gpu.arch_class()
                    is_sm75_gpu = arch_class == "sm75"
                    mem = ""
                    if gpu.memory_total:
                        mem = t("gpu_memory", used=gpu.memory_used, total=gpu.memory_total)
                    mem_w = ui.display_width(mem)
                    show_mem = gw >= 38 and mem_w + 8 < gw
                    mem_reserve = mem_w + 1 if show_mem else 0
                    index_text = f"GPU {gpu.index}"
                    arch_badge = gpu.arch_badge(self.lang)
                    badge_text = f"[{arch_badge}]" if arch_badge else ""
                    index_x = gx + 7
                    index_w = ui.display_width(index_text)
                    index_fg = (
                        theme.accent_text
                        if selected and is_sm75_gpu
                        else theme.muted
                    )
                    cv.put_text(
                        index_x,
                        yrow,
                        ui.clip_text(index_text, max(3, gw - 7 - mem_reserve), ellipsis=self.glyphs.ellipsis),
                        fg=index_fg,
                        bg=bg,
                        bold=selected or focused,
                        max_width=max(3, gw - 7 - mem_reserve),
                    )
                    badge_x = index_x + index_w + 1
                    badge_avail = max(0, gw - (badge_x - gx) - mem_reserve - 1)
                    badge_w = min(ui.display_width(badge_text), badge_avail) if badge_text else 0
                    if badge_w > 0:
                        badge_fg = (
                            theme.ok
                            if arch_class == "sm75"
                            else (theme.danger if arch_class == "unsupported_legacy" else theme.warn)
                        )
                        cv.put_text(
                            badge_x,
                            yrow,
                            ui.clip_text(badge_text, badge_w, ellipsis=self.glyphs.ellipsis),
                            fg=badge_fg,
                            bg=bg,
                            max_width=badge_w,
                        )
                    name_x = badge_x + badge_w + (1 if badge_w > 0 else 0)
                    avail = max(0, gw - (name_x - gx) - mem_reserve - 1)
                    if show_mem:
                        cv.put_text(gx + gw - mem_w, yrow, mem, fg=theme.muted, bg=bg, max_width=mem_w)
                    if avail >= 4:
                        label_fg = (
                            theme.accent_text
                            if selected and is_sm75_gpu
                            else (
                                theme.ink_soft
                                if selected or focused
                                else (theme.ink_soft if is_sm75_gpu else theme.muted)
                            )
                        )
                        cv.put_text(
                            name_x,
                            yrow,
                            ui.clip_text(gpu.name, avail, ellipsis=self.glyphs.ellipsis),
                            fg=label_fg,
                            bg=bg,
                            bold=selected or focused,
                            max_width=avail,
                        )
                    cv.add_hit(gx, yrow, gw, 1, ("topo_gpu", gpu.index))
        if right_w < 24:
            return
        remaining = body_h
        dp_h = 5 if self.config.supports_dp() else 4
        if remaining < dp_h + 10:
            dp_h = max(4, remaining - 8)
        self._card(cv, right_x, body_y, right_w, dp_h, title=t("topology_dp"), bg=theme.panel, border=theme.edge)
        dx, dy, dw, dh = cv.content_rect(right_x, body_y, right_w, dp_h)
        if dw >= 6 and dh >= 1:
            if not self.config.supports_dp():
                cv.put_text(dx, dy, t("topology_dp_unsupported"), fg=theme.warn, bg=theme.panel, max_width=dw)
            elif not self.selected_gpus:
                cv.put_text(dx, dy, t("topology_need_gpu"), fg=theme.muted, bg=theme.panel, max_width=dw)
            else:
                dp_options = data.valid_dp_sizes(len(self.selected_gpus))
                current_dp = self.config.get_int("DP_SIZE", 1)
                cx = dx
                for dp_value in dp_options:
                    chip_label = f"DP{dp_value}"
                    chip_w = ui.display_width(chip_label) + 2
                    if cx + chip_w > dx + dw:
                        break
                    self._chip(
                        cv,
                        cx,
                        dy,
                        f" {chip_label} ",
                        ("topo_dp", dp_value),
                        selected=dp_value == current_dp,
                        color=theme.accent_text if dp_value == current_dp else theme.ink_soft,
                        width=chip_w,
                        bg=theme.accent_tint if dp_value == current_dp else theme.panel_alt,
                    )
                    cx += chip_w + 1
                if dh >= 2:
                    info = data.format_devices(self.selected_gpus)
                    cv.put_text(dx, dy + 1, ui.clip_text(info, dw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=dw)
        tpp_y = body_y + dp_h + 1
        rank_dp = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
        rank_pp = max(1, self.config.get_int("PP_SIZE", 1))
        rank_groups = max(1, min(12, rank_dp * rank_pp))
        rank_needed = max(4, min(11, rank_groups + 2 + (1 if self.topo_recommend_summary else 0)))
        max_rank_h = max(4, remaining - dp_h - 2 - 5)
        rank_reserve = min(rank_needed, max_rank_h)
        tpp_h = min(7, max(5, remaining - dp_h - 2 - rank_reserve))
        self._card(cv, right_x, tpp_y, right_w, tpp_h, title=t("topology_tp_pp"), bg=theme.panel, border=theme.edge)
        tx, ty, tw, th = cv.content_rect(right_x, tpp_y, right_w, tpp_h)
        if tw >= 6 and th >= 2:
            dp_current = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
            layouts = data.valid_tp_pp_layouts(len(self.selected_gpus), dp_current)
            if not layouts:
                cv.put_text(tx, ty, t("topology_need_gpu"), fg=theme.muted, bg=theme.panel, max_width=tw)
            else:
                current_tp = self.config.get_int("TP_SIZE", 0)
                current_pp = self.config.get_int("PP_SIZE", 0)
                cx, cy = tx, ty
                for tp_value, pp_value in layouts:
                    chip_label = f"TP{tp_value}×PP{pp_value}" if self.glyphs.unicode else f"TP{tp_value}xPP{pp_value}"
                    chip_w = ui.display_width(chip_label) + 2
                    if chip_w > tw:
                        chip_w = tw
                    if cx + chip_w > tx + tw:
                        cx = tx
                        cy += 1
                    if cy >= ty + th:
                        break
                    is_current = (tp_value, pp_value) == (current_tp, current_pp)
                    self._chip(
                        cv,
                        cx,
                        cy,
                        f" {chip_label} ",
                        ("topo_tpp", tp_value, pp_value),
                        selected=is_current,
                        color=theme.accent_text if is_current else theme.ink_soft,
                        width=chip_w,
                        bg=theme.accent_tint if is_current else theme.panel_alt,
                    )
                    cx += chip_w + 1
                if cy + 1 < ty + th:
                    hint = self.tr("footer_topology")
                    cv.put_text(tx, ty + th - 1, ui.clip_text(hint, tw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, max_width=tw)
        rank_y = tpp_y + tpp_h + 1
        rank_h = body_y + body_h - rank_y
        if rank_h >= 4:
            self._card(cv, right_x, rank_y, right_w, rank_h, title=t("topology_rank"), bg=theme.panel, border=theme.edge)
            rx, ry, rw, rh = cv.content_rect(right_x, rank_y, right_w, rank_h)
            if rw >= 6 and rh >= 1:
                dp_current = self.config.get_int("DP_SIZE", 1) if self.config.supports_dp() else 1
                tp_current = self.config.get_int("TP_SIZE", 0)
                pp_current = self.config.get_int("PP_SIZE", 0)
                group_lines = data.format_rank_group_lines(self.selected_gpus, tp_current, pp_current, dp_current)
                lines: list[tuple[str, ui.Style]] = []
                if group_lines:
                    # One row per DP/PP group so PP groups read vertically.
                    for line in group_lines:
                        if len(lines) >= rh:
                            break
                        lines.append((line, ui.Style(fg=theme.info, bg=theme.panel)))
                else:
                    lines.append((t("rank_labels") + ": —", ui.Style(fg=theme.muted, bg=theme.panel)))
                if self.topo_recommend_summary and len(lines) < rh:
                    for line in ui.wrap_text(self.topo_recommend_summary, max(6, rw - 1))[: max(1, rh - len(lines))]:
                        lines.append((line, ui.Style(fg=theme.muted, bg=theme.panel)))
                for idx, (text, style) in enumerate(lines[:rh]):
                    cv.put_text(rx, ry + idx, ui.clip_text(text, rw, ellipsis=self.glyphs.ellipsis), fg=style.fg, bg=style.bg, max_width=rw)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    def draw_settings(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._clamp_settings()
        cats = self.settings_categories()
        fields = self.settings_fields()
        family = self.config.effective_family()
        model_color = theme.info
        model_tint = ui.mix_hex(theme.panel, model_color, 0.10)
        model_selected_tint = ui.mix_hex(theme.accent_tint, model_color, 0.30)
        override_color = theme.warn
        override_tint = ui.mix_hex(theme.panel, override_color, 0.10)
        override_selected_tint = ui.mix_hex(theme.accent_tint, override_color, 0.30)
        if w < 60:
            cat_w = 0
        else:
            cat_w = 26 if w >= 80 else 21
        field_x = x + cat_w + (1 if cat_w else 0)
        field_w = w - cat_w - (1 if cat_w else 0)
        if cat_w:
            self._card(
                cv,
                x,
                y,
                cat_w,
                h,
                title=t("nav_settings"),
                bg=theme.panel,
                border=theme.accent if self.focus_pane == "category" else theme.edge,
            )
            cx, cy, cw, ch = cv.content_rect(x, y, cat_w, h)
            if cw >= 6 and ch >= 1:
                row_h = 2 if ch >= len(cats) * 2 else 1
                visible_cats = max(1, ch // row_h)
                start = getattr(self, "settings_cat_scroll", 0)
                if self.settings_cat < start:
                    start = self.settings_cat
                elif self.settings_cat >= start + visible_cats:
                    start = self.settings_cat - visible_cats + 1
                start = max(0, min(max(0, len(cats) - visible_cats), start))
                self.settings_cat_scroll = start
                for pos, idx in enumerate(range(start, min(len(cats), start + visible_cats))):
                    category = cats[idx]
                    yrow = cy + pos * row_h
                    selected = idx == self.settings_cat
                    focused = selected and self.focus_pane == "category"
                    bg = theme.accent_tint if focused else theme.panel
                    cv.fill(cx - 1, yrow, cw + 1, 1, bg=bg)
                    if focused:
                        cv.put_text(cx - 1, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                    label = t(f"settings_cat_{category}")
                    fg = theme.accent_text if focused else theme.ink_soft
                    cv.put_text(cx, yrow, ui.clip_text(label, max(2, cw - 1), ellipsis=self.glyphs.ellipsis), fg=fg, bg=bg, bold=focused, max_width=max(2, cw - 1))
                    cv.add_hit(x + 1, yrow, cat_w - 2, row_h, ("settings_cat", idx))
        cat_name = cats[self.settings_cat] if 0 <= self.settings_cat < len(cats) else "runtime"
        model_locked = cat_name == "model" and not family
        if cat_name == "model":
            subtitle = t("settings_model_locked") if model_locked else t("settings_model_fields", family=data.family_label(family))
        elif cat_name == "advanced":
            subtitle = t("settings_advanced_hint")
        else:
            subtitle = t("settings_subtitle")
        self._card(
            cv,
            field_x,
            y,
            field_w,
            h,
            title=t("settings_title"),
            subtitle=subtitle,
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        fx, fy, fw, fh = cv.content_rect(field_x, y, field_w, h)
        if fw < 8 or fh < 2:
            return
        arch_policy = self.current_arch_policy()
        show_arch_banner = (
            arch_policy.gpu_arch_class in {"non_sm75", "unsupported_legacy", "unknown"}
            or arch_policy.mixed_arch
            or arch_policy.force_sm75
        )
        banner_h = 0
        if show_arch_banner:
            if arch_policy.force_sm75:
                banner_key = "arch_banner_forced"
                mode_key = "arch_mode_forced"
            elif arch_policy.mixed_arch:
                banner_key = "arch_banner_mixed"
                mode_key = "arch_mode_compat"
            elif arch_policy.gpu_arch_class == "unsupported_legacy":
                banner_key = "arch_banner_legacy"
                mode_key = "arch_mode_compat"
            elif arch_policy.gpu_arch_class == "non_sm75":
                banner_key = "arch_banner_compat"
                mode_key = "arch_mode_compat"
            else:
                banner_key = "arch_banner_unknown"
                mode_key = "arch_mode_compat"
            box_bg = ui.mix_hex(
                theme.panel,
                theme.danger if arch_policy.force_sm75 else theme.warn,
                0.10,
            )
            desc_lines = ui.wrap_text(t(banner_key), max(8, fw - 4))
            # Reserve the last banner row for the switch even on short terminals;
            # keep the mode title plus up to three description rows when space allows.
            max_desc_lines = max(0, min(3, fh - 3))
            desc_lines = desc_lines[:max_desc_lines]
            banner_h = min(fh, 1 + len(desc_lines) + 1)
            cv.fill(fx, fy, fw, banner_h, bg=box_bg)
            mode_fg = theme.danger if arch_policy.force_sm75 else theme.warn
            if banner_h >= 2:
                cv.put_text(
                    fx + 1,
                    fy,
                    ui.clip_text(t(mode_key), fw - 2, ellipsis=self.glyphs.ellipsis),
                    fg=mode_fg,
                    bg=box_bg,
                    bold=True,
                    max_width=fw - 2,
                )
                for idx, line in enumerate(desc_lines):
                    if idx + 1 >= banner_h - 1:
                        break
                    cv.put_text(
                        fx + 2,
                        fy + 1 + idx,
                        ui.clip_text(line, fw - 3, ellipsis=self.glyphs.ellipsis),
                        fg=theme.ink_soft,
                        bg=box_bg,
                        max_width=fw - 3,
                    )
            if banner_h >= 2:
                switch_y = fy + banner_h - 1
            else:
                # Only one row is available: render the switch itself so it
                # remains reachable even in a minimal-height settings pane.
                switch_y = fy
            if self.glyphs.unicode:
                glyph = "●" if arch_policy.force_sm75 else "○"
            else:
                glyph = "*" if arch_policy.force_sm75 else "o"
            switch_label = f"{glyph} {t('arch_switch_label')}"
            self._button(
                cv,
                fx + 1,
                switch_y,
                switch_label,
                ("settings_toggle_sm75_override",),
                primary=arch_policy.force_sm75,
                danger=arch_policy.force_sm75,
                bg_override=box_bg,
                max_width=max(8, fw - 2),
            )
        if cat_name == "model":
            hint = t("settings_model_hint") if model_locked else t("settings_model_fields", family=data.family_label(family))
        elif cat_name == "advanced":
            hint = t("settings_advanced_hint")
        else:
            hint = t("settings_field_hint")
        hint_y = fy + banner_h
        show_hint = fh - banner_h >= 1
        if show_hint:
            cv.put_text(fx, hint_y, ui.clip_text(hint, fw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=fw)
        fields_y = hint_y + (1 if show_hint else 0)
        fields_h = max(0, fh - banner_h - (1 if show_hint else 0))
        if model_locked:
            box_bg = model_tint
            box_h = min(fields_h, 5)
            cv.fill(fx, fields_y, fw, box_h, bg=box_bg)
            lock_glyph = "◆" if self.glyphs.unicode else "*"
            cv.put_text(fx + 1, fields_y + 1, f"{lock_glyph} {t('settings_model_locked')}", fg=model_color, bg=box_bg, bold=True, max_width=fw - 2)
            for i, line in enumerate(ui.wrap_text(t("settings_model_hint"), max(8, fw - 4))[: max(0, box_h - 2)]):
                cv.put_text(fx + 2, fields_y + 2 + i, ui.clip_text(line, fw - 3, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=box_bg, max_width=fw - 3)
            return
        row_h = 2
        visible_fields = max(1, fields_h // row_h)
        if not fields:
            if cat_name == "model" and family:
                box_bg = model_tint
                box_h = min(fields_h, 4)
                cv.fill(fx, fields_y, fw, box_h, bg=box_bg)
                lock_glyph = "◆" if self.glyphs.unicode else "*"
                cv.put_text(fx + 1, fields_y, f"{lock_glyph} {t('settings_model_fields', family=data.family_label(family))}", fg=model_color, bg=box_bg, bold=True, max_width=fw - 2)
                for i, line in enumerate(ui.wrap_text(t("settings_model_hint"), max(8, fw - 4))[: max(0, box_h - 1)]):
                    cv.put_text(fx + 2, fields_y + 1 + i, ui.clip_text(line, fw - 3, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=box_bg, max_width=fw - 3)
                return
            cv.put_text(fx + 1, fields_y, t("no_matches"), fg=theme.muted, bg=theme.panel)
            return
        if self.settings_field < self.settings_scroll:
            self.settings_scroll = self.settings_field
        elif self.settings_field >= self.settings_scroll + visible_fields:
            self.settings_scroll = self.settings_field - visible_fields + 1
        max_scroll = max(0, len(fields) - visible_fields)
        self.settings_scroll = max(0, min(max_scroll, self.settings_scroll))
        scrollbar_w = 1 if len(fields) > visible_fields else 0
        content_w = max(4, fw - scrollbar_w)
        for row in range(visible_fields):
            idx = self.settings_scroll + row
            if idx >= len(fields):
                break
            spec = fields[idx]
            yrow = fields_y + row * row_h
            selected = idx == self.settings_field and self.focus_pane == "content"
            model_specific = data.is_model_specific_key(spec.key)
            custom_override = spec.key == "__custom_override__"
            numeric = self.setting_is_numeric(spec)
            disabled_field = self.is_setting_disabled(spec)
            if disabled_field:
                bg = theme.panel_alt if selected else ui.mix_hex(theme.panel, theme.bg, 0.25)
            elif custom_override:
                bg = override_selected_tint if selected else override_tint
            elif model_specific:
                bg = model_selected_tint if selected else model_tint
            else:
                bg = theme.accent_tint if selected else theme.panel
            cv.fill(fx, yrow, content_w, row_h, bg=bg)
            if selected:
                marker_color = (
                    theme.muted
                    if disabled_field
                    else (override_color if custom_override else (model_color if model_specific else theme.accent))
                )
                cv.put_text(fx, yrow, "▌" if self.glyphs.unicode else "|", fg=marker_color, bg=bg)
            label = self.field_label(spec)
            badge_w = 0
            badge_text = t("settings_model_badge")
            if model_specific and content_w >= 24:
                badge = f"{'◆' if self.glyphs.unicode else '*'} {badge_text}"
                badge_w = min(ui.display_width(badge), content_w // 2)
                cv.put_text(fx + content_w - badge_w, yrow, ui.clip_text(badge, badge_w, ellipsis=self.glyphs.ellipsis), fg=model_color, bg=bg, bold=True, max_width=badge_w)
                badge_w += 1
            if disabled_field:
                prefix = "⊘ " if self.glyphs.unicode else "x "
                label_fg = theme.muted
            elif custom_override:
                prefix = "＋ " if self.glyphs.unicode else "+ "
                label_fg = override_color
            elif model_specific:
                prefix = "◆ " if self.glyphs.unicode else "* "
                label_fg = model_color
            else:
                prefix = ""
                label_fg = theme.accent_text if selected else theme.ink
            label_max = max(3, content_w - 3 - badge_w)
            cv.put_text(fx + 2, yrow, ui.clip_text(prefix + label, label_max, ellipsis=self.glyphs.ellipsis), fg=label_fg, bg=bg, bold=selected or model_specific or custom_override, max_width=label_max)
            value_text, kind = self.field_display_value(spec)
            if kind == "on":
                vfg = theme.ok
            elif kind == "off":
                vfg = theme.muted
            elif kind == "empty":
                vfg = theme.faint
            elif kind == "disabled":
                vfg = theme.muted
            elif custom_override:
                vfg = theme.warn
            elif model_specific:
                vfg = model_color
            else:
                vfg = theme.ink_soft
            display = value_text
            if spec.kind == "choice" and not disabled_field:
                display = f"{value_text} ▾" if self.glyphs.unicode else f"{value_text} v"
            elif kind in {"on", "off"}:
                glyph = self.glyphs.bullet if kind == "on" and self.glyphs.unicode else ("○" if self.glyphs.unicode else "o")
                display = f"{glyph} {value_text}"
            elif spec.kind == "toggle":
                display = value_text
            if kind == "empty":
                display = f"({value_text})"
            cv.add_hit(fx, yrow, content_w, row_h, ("settings_field", idx))
            value_x = fx + 3 + (2 if model_specific else 0)
            arrow_w = 3
            arrow_gap = 1
            show_arrows = numeric and content_w >= 30 and not disabled_field
            arrows_w = arrow_w * 2 + arrow_gap + 1 if show_arrows else 0
            value_max = max(4, content_w - (value_x - fx) - 1 - arrows_w)
            cv.put_text(
                value_x,
                yrow + 1,
                ui.clip_text(display, value_max, ellipsis=self.glyphs.ellipsis),
                fg=vfg,
                bg=bg,
                max_width=value_max,
            )
            if show_arrows:
                right_x = fx + content_w - arrow_w
                left_x = right_x - arrow_gap - arrow_w
                arrow_bg = theme.panel_alt if not selected else ui.mix_hex(bg, theme.panel_alt, 0.35)
                can_down = self.setting_step_value(spec, -1) is not None
                can_up = self.setting_step_value(spec, 1) is not None
                down_fg = (theme.accent_text if selected else theme.ink_soft) if can_down else theme.faint
                up_fg = (theme.accent_text if selected else theme.ink_soft) if can_up else theme.faint
                cv.fill(left_x, yrow + 1, arrow_w, 1, bg=arrow_bg)
                cv.put_text(left_x, yrow + 1, " < ", fg=down_fg, bg=arrow_bg, bold=can_down, max_width=arrow_w)
                cv.fill(right_x, yrow + 1, arrow_w, 1, bg=arrow_bg)
                cv.put_text(right_x, yrow + 1, " > ", fg=up_fg, bg=arrow_bg, bold=can_up, max_width=arrow_w)
                if can_down:
                    cv.add_hit(left_x, yrow + 1, arrow_w, 1, ("settings_step", idx, -1))
                if can_up:
                    cv.add_hit(right_x, yrow + 1, arrow_w, 1, ("settings_step", idx, 1))
        if scrollbar_w:
            self._scrollbar(
                cv,
                fx + fw - 1,
                fields_y,
                fields_h,
                total=len(fields),
                visible=visible_fields,
                top=self.settings_scroll,
                bg=theme.panel,
                target="settings",
            )
        cv.add_hit(fx, fields_y, fw, fields_h, ("settings_scroll",), wheel=True)

    # ------------------------------------------------------------------
    # System workspace (Update + JIT cache)
    # ------------------------------------------------------------------

    def draw_system(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._clamp_system()
        cats = self.system_categories()
        if w < 60:
            cat_w = 0
        else:
            cat_w = 20 if w >= 80 else 17
        field_x = x + cat_w + (1 if cat_w else 0)
        field_w = w - cat_w - (1 if cat_w else 0)
        if cat_w:
            self._card(
                cv,
                x,
                y,
                cat_w,
                h,
                title=t("nav_system"),
                bg=theme.panel,
                border=theme.accent if self.focus_pane == "category" else theme.edge,
            )
            cx, cy, cw, ch = cv.content_rect(x, y, cat_w, h)
            if cw >= 6 and ch >= 1:
                row_h = 2 if ch >= len(cats) * 2 else 1
                for idx, category in enumerate(cats):
                    yrow = cy + idx * row_h
                    if yrow >= cy + ch:
                        break
                    selected = idx == self.system_cat
                    focused = selected and self.focus_pane == "category"
                    bg = theme.accent_tint if focused else theme.panel
                    cv.fill(cx - 1, yrow, cw + 1, 1, bg=bg)
                    if focused:
                        cv.put_text(cx - 1, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                    label = t(f"settings_cat_{category}")
                    cv.put_text(
                        cx,
                        yrow,
                        ui.clip_text(label, max(2, cw - 1), ellipsis=self.glyphs.ellipsis),
                        fg=theme.accent_text if focused else theme.ink_soft,
                        bg=bg,
                        bold=focused,
                        max_width=max(2, cw - 1),
                    )
                    cv.add_hit(x + 1, yrow, cat_w - 2, row_h, ("system_cat", idx))
        category = self.current_system_category()
        if category == "cache":
            self.draw_cache(cv, field_x, y, field_w, h)
        elif category == "environment":
            self.draw_system_environment(cv, field_x, y, field_w, h)
        elif category == "appearance":
            self.draw_system_appearance(cv, field_x, y, field_w, h)
        elif category == "help":
            self.draw_system_help(cv, field_x, y, field_w, h)
        elif category == "about":
            self.draw_system_about(cv, field_x, y, field_w, h)
        elif category == "paths":
            self.draw_system_paths(cv, field_x, y, field_w, h)
        else:
            self.draw_update(cv, field_x, y, field_w, h)

    def draw_system_appearance(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        self._draw_system_editable_fields(
            cv, x, y, w, h, "settings_cat_appearance", "system_appearance_hint"
        )

    def draw_system_environment(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        self._draw_system_editable_fields(
            cv, x, y, w, h, "settings_cat_environment", "system_environment_hint"
        )

    def _draw_system_editable_fields(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        h: int,
        title_key: str,
        subtitle_key: str,
    ) -> None:
        theme = self.theme
        t = self.tr
        self._clamp_system_fields()
        fields = self.system_fields()
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t(title_key),
            subtitle=t(subtitle_key),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        fx, fy, fw, fh = cv.content_rect(x, y, w, h)
        if fw < 8 or fh < 2 or not fields:
            return
        row_h = 2
        visible = max(1, fh // row_h)
        if self.system_field < self.system_scroll:
            self.system_scroll = self.system_field
        elif self.system_field >= self.system_scroll + visible:
            self.system_scroll = self.system_field - visible + 1
        max_scroll = max(0, len(fields) - visible)
        self.system_scroll = max(0, min(max_scroll, self.system_scroll))
        scrollbar_w = 1 if len(fields) > visible else 0
        content_w = max(4, fw - scrollbar_w)
        for row in range(visible):
            idx = self.system_scroll + row
            if idx >= len(fields):
                break
            spec = fields[idx]
            yrow = fy + row * row_h
            selected = idx == self.system_field and self.focus_pane == "content"
            bg = theme.accent_tint if selected else theme.panel
            cv.fill(fx, yrow, content_w, row_h, bg=bg)
            if selected:
                cv.put_text(fx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            label = self.field_label(spec)
            cv.put_text(
                fx + 2,
                yrow,
                ui.clip_text(label, max(3, content_w - 3), ellipsis=self.glyphs.ellipsis),
                fg=theme.accent_text if selected else theme.ink,
                bg=bg,
                bold=selected,
                max_width=max(3, content_w - 3),
            )
            value_text, kind = self.field_display_value(spec)
            if kind == "on":
                value_fg = theme.ok
            elif kind == "off":
                value_fg = theme.muted
            elif kind == "empty":
                value_fg = theme.faint
            else:
                value_fg = theme.ink_soft
            display = value_text
            if spec.kind == "choice":
                display = f"{value_text} ▾" if self.glyphs.unicode else f"{value_text} v"
            elif kind in {"on", "off"}:
                glyph = self.glyphs.bullet if kind == "on" and self.glyphs.unicode else ("○" if self.glyphs.unicode else "o")
                display = f"{glyph} {value_text}"
            elif kind == "empty":
                display = f"({value_text})"
            cv.put_text(
                fx + 2,
                yrow + 1,
                ui.clip_text(display, max(4, content_w - 3), ellipsis=self.glyphs.ellipsis),
                fg=value_fg,
                bg=bg,
                max_width=max(4, content_w - 3),
            )
            cv.add_hit(fx, yrow, content_w, row_h, ("system_field", idx))
        cv.add_hit(fx, fy, fw, fh, ("system_paths_scroll",), wheel=True)
        if scrollbar_w:
            self._scrollbar(
                cv,
                fx + fw - 1,
                fy,
                fh,
                total=len(fields),
                visible=visible,
                top=self.system_scroll,
                bg=theme.panel,
                target="system",
            )

    def _project_metadata(self) -> dict[str, str]:
        cached = getattr(self, "_project_metadata_cache", None)
        if cached is not None:
            return cached
        meta = data.read_project_metadata(self.root)
        self._project_metadata_cache = meta
        return meta

    def _system_help_lines(self, width: int) -> list[tuple[str, ui.Style]]:
        theme = self.theme
        heading = ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)
        body = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        lines: list[tuple[str, ui.Style]] = []
        sections = data.SYSTEM_HELP_SECTIONS.get(
            self.lang, data.SYSTEM_HELP_SECTIONS["en"]
        )
        bullet = "• " if self.glyphs.unicode else "* "
        for title, items in sections:
            lines.append((title, heading))
            for item in items:
                wrapped = ui.wrap_text(item, max(8, width - 3))
                for idx, part in enumerate(wrapped):
                    prefix = bullet if idx == 0 else "  "
                    lines.append((prefix + part, body))
            lines.append(("", body))
        return lines

    def _system_about_lines(self, width: int) -> list[tuple[str, ui.Style]]:
        theme = self.theme
        t = self.tr
        meta = self._project_metadata()
        heading = ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)
        label_style = ui.Style(fg=theme.muted, bg=theme.panel, bold=True)
        body = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        note_style = ui.Style(fg=theme.muted, bg=theme.panel, italic=True)
        name = meta.get("PROJECT_NAME") or "vLLM 2080 Ti Definitive Edition"
        author = meta.get("PROJECT_AUTHOR") or "github.com/weicj"
        version = self._version_string() or meta.get("FORK_RELEASE") or "-"
        fork_release = meta.get("FORK_RELEASE") or version
        vllm_version = meta.get("DOCKER_VLLM_VERSION") or ""
        upstream_commit = meta.get("DOCKER_UPSTREAM_COMMIT") or ""
        upstream = f"vLLM {vllm_version}" if vllm_version else "upstream vLLM"
        if upstream_commit:
            upstream += f" · {upstream_commit[:12]}"
        runtime = f"vllm-2080ti:{fork_release}"
        runtime_identity = meta.get("DOCKER_RUNTIME_IDENTITY") or ""
        if runtime_identity:
            runtime += f" ({runtime_identity})"
        version_value = (
            version if version == fork_release else f"{version} · fork {fork_release}"
        )
        path_lines = "\n".join(
            [
                f"{t('sys_path_runtime_root')}: {self.root}",
                f"{t('sys_path_state_file')}: {self.state_file}",
                f"{t('sys_path_ui_state')}: {self.ui_state_path}",
                f"{t('sys_path_log_dir')}: {self.log_dir}",
            ]
        )
        rows = [
            (t("about_version"), version_value),
            (t("about_author"), author),
            (
                t("about_repository"),
                "https://github.com/weicj/vLLM-2080Ti-Definitive",
            ),
            (t("about_license"), "Apache License 2.0"),
            (t("about_upstream"), upstream),
            (t("about_runtime"), runtime),
            (t("about_hardware"), t("about_hardware_value")),
            (
                t("about_console"),
                "launcher.sh · tools/launcher_console.py · "
                "tools/launcher_console_pages.py · tools/launcher_console_data.py · "
                "tools/launcher_ui.py · tools/launcher_monitor.py · tools/docker_runtime.sh",
            ),
            (
                t("about_docs"),
                "README.md · docs/launcher-console.md · docs/launcher-monitor.md · "
                "docs/interactive-launch.md · profiles/README.md",
            ),
            (t("about_paths"), path_lines),
        ]
        lines: list[tuple[str, ui.Style]] = [(name, heading), ("", body)]
        for label, value in rows:
            lines.append((label, label_style))
            for part in ui.wrap_text(value, max(8, width - 3)):
                lines.append(("  " + part, body))
            lines.append(("", body))
        for part in ui.wrap_text(t("about_identity_note"), max(8, width - 3)):
            lines.append((part, note_style))
        return lines

    def _draw_system_info(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        category: str,
        title_key: str,
        subtitle_key: str,
    ) -> None:
        theme = self.theme
        t = self.tr
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t(title_key),
            subtitle=t(subtitle_key),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        fx, fy, fw, fh = cv.content_rect(x, y, w, h)
        if fw < 8 or fh < 2:
            return
        lines = (
            self._system_help_lines(max(8, fw - 1))
            if category == "help"
            else self._system_about_lines(max(8, fw - 1))
        )
        total = len(lines)
        visible = max(1, fh)
        max_scroll = max(0, total - visible)
        self.system_info_scroll = max(
            0, min(max_scroll, getattr(self, "system_info_scroll", 0))
        )
        self._system_info_total = total
        self._system_info_visible = visible
        self._system_info_category = category
        scrollable = total > visible
        text_w = max(4, fw - (1 if scrollable else 0))
        for row in range(visible):
            idx = self.system_info_scroll + row
            if idx >= total:
                break
            text, style = lines[idx]
            cv.put_text(
                fx,
                fy + row,
                ui.clip_text(text, text_w, ellipsis=self.glyphs.ellipsis),
                fg=style.fg,
                bg=theme.panel,
                bold=style.bold,
                italic=style.italic,
                max_width=text_w,
            )
        if scrollable:
            self._scrollbar(
                cv,
                fx + fw - 1,
                fy,
                visible,
                total=total,
                visible=visible,
                top=self.system_info_scroll,
                bg=theme.panel,
                target="system_info",
            )
        cv.add_hit(fx, fy, fw, fh, ("system_info_scroll",), wheel=True)

    def draw_system_help(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        self._draw_system_info(
            cv,
            x,
            y,
            w,
            h,
            category="help",
            title_key="settings_cat_help",
            subtitle_key="system_help_hint",
        )

    def draw_system_about(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        self._draw_system_info(
            cv,
            x,
            y,
            w,
            h,
            category="about",
            title_key="settings_cat_about",
            subtitle_key="system_about_hint",
        )

    def draw_system_paths(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self._clamp_system_fields()
        fields = self.system_fields()
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("settings_cat_paths"),
            subtitle=t("system_paths_hint"),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        fx, fy, fw, fh = cv.content_rect(x, y, w, h)
        if fw < 8 or fh < 2:
            return
        if not fields:
            return
        row_h = 2
        visible = max(1, fh // row_h)
        if self.system_field < self.system_scroll:
            self.system_scroll = self.system_field
        elif self.system_field >= self.system_scroll + visible:
            self.system_scroll = self.system_field - visible + 1
        max_scroll = max(0, len(fields) - visible)
        self.system_scroll = max(0, min(max_scroll, self.system_scroll))
        scrollbar_w = 1 if len(fields) > visible else 0
        content_w = max(4, fw - scrollbar_w)
        for row in range(visible):
            idx = self.system_scroll + row
            if idx >= len(fields):
                break
            spec = fields[idx]
            yrow = fy + row * row_h
            selected = idx == self.system_field and self.focus_pane == "content"
            editable = spec.kind == "dir"
            bg = theme.accent_tint if selected else theme.panel
            cv.fill(fx, yrow, content_w, row_h, bg=bg)
            if selected:
                cv.put_text(fx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            label = data.field_label(self.lang, spec)
            badge = t("system_paths_browse_badge" if editable else "system_paths_readonly_badge")
            badge_w = min(ui.display_width(badge), max(0, content_w // 3))
            if badge_w:
                cv.put_text(
                    fx + content_w - badge_w,
                    yrow,
                    ui.clip_text(badge, badge_w, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if editable else theme.faint,
                    bg=bg,
                    bold=editable,
                    max_width=badge_w,
                )
            label_max = max(3, content_w - 3 - badge_w)
            cv.put_text(
                fx + 2,
                yrow,
                ui.clip_text(label, label_max, ellipsis=self.glyphs.ellipsis),
                fg=theme.accent_text if editable else theme.ink,
                bg=bg,
                bold=editable or selected,
                max_width=label_max,
            )
            value = self.system_field_value(spec)
            cv.put_text(
                fx + 2,
                yrow + 1,
                ui.clip_text(value, max(4, content_w - 3), ellipsis=self.glyphs.ellipsis),
                fg=theme.ink_soft if editable else theme.muted,
                bg=bg,
                max_width=max(4, content_w - 3),
            )
            cv.add_hit(fx, yrow, content_w, row_h, ("system_field", idx))
        cv.add_hit(fx, fy, fw, fh, ("system_paths_scroll",), wheel=True)
        if scrollbar_w:
            self._scrollbar(
                cv,
                fx + fw - 1,
                fy,
                fh,
                total=len(fields),
                visible=visible,
                top=self.system_scroll,
                bg=theme.panel,
                target="system",
            )

    # ------------------------------------------------------------------
    # Monitor
    # ------------------------------------------------------------------

    def draw_monitor(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        views = self.views()
        route = self.active_route()
        # Big-digit summary needs the extra rows and a wide card; at narrower
        # widths keep the compact header so the charts and panels get space.
        use_big_summary = bool(self.glyphs.unicode and w >= 90 and h >= 22)
        top_h = 9 if use_big_summary else 7
        self._card(cv, x, y, w, top_h, title=t("monitor_title"), subtitle=t("monitor_subtitle"), bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        # Top row: route chips + pause/help buttons
        buttons = [
            ("toggle_fullscreen", t("fullscreen_exit" if self.fullscreen else "fullscreen_enter")),
            ("monitor_help", t("monitor_help")),
            ("monitor_pause", t("monitor_resume") if self.monitor_frozen else t("monitor_freeze")),
        ]
        bx = ix + iw
        for action_name, label in buttons:
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            self._button(
                cv,
                bx,
                iy,
                label,
                (action_name,),
                primary=action_name == "toggle_fullscreen" and self.fullscreen,
                disabled=action_name == "monitor_pause" and not views,
                bg_override=theme.panel,
                max_width=bw,
            )
            bx -= 1
        if views:
            cx = ix
            limit = max(ix + 4, bx - 1)
            for view in views:
                if cx >= limit:
                    break
                label_color = theme.accent_text if view.name == self.selected_route_name else theme.ink_soft
                label, status_color = self._route_status(view)
                chip = f" {self.glyphs.bullet if self.glyphs.unicode else '*'} {view.display_name} :{view.port or '?'} "
                chip_w = min(ui.display_width(chip), max(4, limit - cx))
                self._chip(
                    cv,
                    cx,
                    iy,
                    chip,
                    ("monitor_route", view.name),
                    selected=view.name == self.selected_route_name,
                    color=label_color,
                    width=chip_w,
                )
                cx += chip_w + 1
        else:
            cv.put_text(ix, iy, t("monitor_no_route"), fg=theme.muted, bg=theme.panel, max_width=max(4, bx - ix - 1))
        if route is not None:
            self._draw_monitor_summary(cv, ix, iy + 1, iw, max(0, ih - 1), route)
        else:
            cv.put_text(ix, iy + 1, f"{self.glyphs.hollow if self.glyphs.unicode else 'o'} {t('monitor_no_route')}", fg=theme.muted, bg=theme.panel, max_width=iw)
            if ih >= 3:
                cv.put_text(ix, iy + 2, ui.clip_text(t("monitor_no_route_hint"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, max_width=iw)
        body_y = y + top_h + 1
        body_h = h - top_h - 1
        if body_h < 4:
            return
        if route is None:
            self._card(cv, x, body_y, w, body_h, title=t("monitor_title"), bg=theme.panel, border=theme.edge)
            cx, cy, cw, ch = cv.content_rect(x, body_y, w, body_h)
            if cw >= 8 and ch >= 2:
                msg = t("monitor_no_route")
                cv.put_text(cx + max(0, (cw - ui.display_width(msg)) // 2), cy + max(0, (ch - 2) // 2), msg, fg=theme.ink_soft, bg=theme.panel, bold=True, max_width=cw)
                hint = t("monitor_no_route_hint")
                cv.put_text(cx + 1, cy + max(1, (ch - 2) // 2) + 1, ui.clip_text(hint, cw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=cw - 2)
                self._button(cv, cx + max(0, (cw - 14) // 2), cy + ch - 1, t("home"), ("nav", "home"), primary=True, max_width=14, bg_override=theme.panel)
            return
        if body_h >= 15 and w >= 74:
            wave_h = max(8, int(round(body_h * 0.42)))
            wave_h = min(11, min(wave_h, max(7, body_h - 10)))
            lower_h = body_h - wave_h - 1
            if wave_h >= 7 and lower_h >= 6:
                left_w = max(31, min(44, int(round(w * 0.38))))
                if w - left_w - 1 < 36:
                    left_w = max(29, w - 37)
                right_w = w - left_w - 1
                if right_w >= 34:
                    lower_y = body_y + wave_h + 1
                    self._draw_monitor_waveforms(cv, x, body_y, w, wave_h, route)
                    self._draw_monitor_context(cv, x, lower_y, left_w, lower_h, route)
                    self._draw_monitor_requests(cv, x + left_w + 1, lower_y, right_w, lower_h, route)
                    return
        if body_h >= 11:
            wave_h = max(8, int(round(body_h * 0.42)))
            wave_h = min(12, min(wave_h, max(6, body_h - 8)))
            req_h = body_h - wave_h - 1
            if wave_h >= 6 and req_h >= 4:
                self._draw_monitor_waveforms(cv, x, body_y, w, wave_h, route)
                self._draw_monitor_requests(cv, x, body_y + wave_h + 1, w, req_h, route)
                return
        self._draw_monitor_requests(cv, x, body_y, w, body_h, route)

    def _monitor_slot_views(self, route: Any) -> list[SlotView]:
        base = list(getattr(route, "slots", []) or [])
        try:
            chat_route = self.chat_route()
            streams = [
                slot
                for slot in getattr(self, "chat_slots", [])
                if getattr(slot, "streaming", False)
            ]
        except Exception:  # noqa: BLE001 - monitor rendering must stay resilient
            return base
        if (
            not streams
            or chat_route is None
            or getattr(chat_route, "name", None) != getattr(route, "name", None)
        ):
            return base
        max_context = int(getattr(route, "max_model_len", 0) or 0)
        avg_prompt = int(getattr(route, "avg_prompt", 0) or 0)
        total_context = float(getattr(route, "context_total_tokens", 0) or 0)
        fallback_ctx = total_context / max(1, len(streams))
        total_prefill = float(getattr(route, "prefill", 0) or 0)
        total_decode = float(getattr(route, "decode", 0) or 0)
        slots: list[SlotView] = []
        for index, stream in enumerate(streams[:8]):
            prompt = int(stream.prompt_tokens) if stream.prompt_tokens else avg_prompt
            generated = (
                int(stream.completion_tokens)
                if stream.completion_tokens is not None
                else int(stream.chunks or 0)
            )
            context = float(max(0, prompt) + max(0, generated))
            if context <= 0:
                context = fallback_ctx
            prefilling = stream.first_token_at is None
            prefill = total_prefill if prefilling else float(stream.prefill_rate or 0.0)
            decode = float(stream.display_decode or stream.decode_rate or 0.0)
            if decode <= 0 and not prefilling:
                decode = total_decode / max(1, len(streams))
            view = SlotView(
                index=index + 1,
                active=True,
                context_tokens=context,
                max_context_tokens=max_context,
                prefill_tok_s=prefill,
                decode_tok_s=decode,
            )
            view.prompt_tokens = float(max(0, prompt))
            cached = getattr(stream, "cached_tokens", None)
            view.cached_tokens = float(cached) if cached is not None else None
            slots.append(view)
        active = max(0, int(round(float(getattr(route, "running", 0) or 0))))
        if active > len(slots):
            extra = active - len(slots)
            extra_context = total_context / active if active else 0.0
            extra_prefill = total_prefill / active if active else 0.0
            extra_decode = total_decode / active if active else 0.0
            for _ in range(extra):
                slots.append(
                    SlotView(
                        index=len(slots) + 1,
                        active=True,
                        context_tokens=extra_context,
                        max_context_tokens=max_context,
                        prefill_tok_s=extra_prefill,
                        decode_tok_s=extra_decode,
                    )
                )
        return slots

    def _draw_monitor_context(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        slots = self._monitor_slot_views(route)
        active_count = sum(1 for slot in slots if slot.active)
        if active_count == 0:
            active_count = max(0, int(round(float(getattr(route, "running", 0) or 0))))
        capacity = int(getattr(route, "max_num_seqs", 0) or 0) or max(active_count, 1)
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("monitor_slots_cache"),
            subtitle=t("monitor_slots", active=active_count, capacity=capacity),
            bg=theme.panel,
            border=theme.edge,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 8 or ih < 1:
            return
        hits = float(getattr(route, "prefix_hits", 0) or 0)
        queries = float(getattr(route, "prefix_queries", 0) or 0)
        kv_total = int(getattr(route, "kv_total", 0) or 0)
        kv_used = float(getattr(route, "kv_used_tokens", 0) or 0)
        footer_y = iy + ih - 1
        available = ih - 1
        ordered = [slot for slot in slots if slot.active] + [slot for slot in slots if not slot.active]
        if not ordered:
            ordered = [
                SlotView(
                    index=1,
                    active=False,
                    max_context_tokens=int(getattr(route, "max_model_len", 0) or 0),
                )
            ]
        rich_slots = sum(2 if slot.active else 1 for slot in ordered) <= available
        show = ordered
        more = 0
        if not rich_slots and len(ordered) > available:
            keep = max(0, available - 1)
            show = ordered[:keep]
            more = len(ordered) - len(show)
        total_context = sum(max(0.0, float(slot.context_tokens or 0.0)) for slot in slots)
        row_y = iy
        for slot in show:
            if row_y >= footer_y:
                break
            if rich_slots and slot.active and footer_y - row_y >= 2:
                self._draw_monitor_slot_rich(
                    cv,
                    ix,
                    row_y,
                    iw,
                    slot,
                    route,
                    total_context=total_context,
                )
                row_y += 2
            else:
                self._draw_monitor_slot_row(cv, ix, row_y, iw, slot, route)
                row_y += 1
        if more and row_y < footer_y:
            cv.put_text(
                ix,
                row_y,
                ui.clip_text(
                    t("monitor_slots_more", count=more),
                    iw,
                    ellipsis=self.glyphs.ellipsis,
                ),
                fg=theme.faint,
                bg=theme.panel,
                italic=True,
                max_width=iw,
            )
            row_y += 1
        cache_lines: list[tuple[str, str]] = []
        if hits > 0 or queries > 0 or float(getattr(route, "cached_tokens", 0) or 0) > 0:
            cached_text = t(
                "monitor_cache_detail",
                cached=_monitor_tokens(route.cached_tokens),
                hits=_monitor_tokens(hits),
                queries=_monitor_tokens(queries),
            )
            if ui.display_width(cached_text) > iw:
                cached_text = cached_text.replace(" · ", "·")
            cache_lines.append(
                (
                    cached_text,
                    theme.muted,
                )
            )
        config_text = t(
            "monitor_cache_config",
            block=str(route.cache_block_size) if getattr(route, "cache_block_size", None) else "-",
            dtype=getattr(route, "cache_dtype", None) or "-",
            state=t(
                "monitor_cache_on"
                if getattr(route, "prefix_caching", True)
                else "monitor_cache_off"
            ),
        )
        if ui.display_width(config_text) > iw:
            config_text = config_text.replace(" · ", "·")
        cache_lines.append(
            (
                config_text,
                theme.faint,
            )
        )
        cache_start = max(row_y, footer_y - len(cache_lines))
        for index, (text, color) in enumerate(cache_lines):
            target_y = cache_start + index
            if target_y >= footer_y:
                break
            cv.put_text(
                ix,
                target_y,
                ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                max_width=iw,
            )
        kv_bits = f"{route.kv:.0f}%"
        kv_tokens = (
            f" {_monitor_tokens(kv_used)}/{_monitor_tokens(kv_total)}"
            if kv_total > 0
            else ""
        )
        prefix_core = f"{t('monitor_cache_prefix')} {route.prefix:.0f}%"
        prefix_tokens = (
            f" {_monitor_tokens(hits)}/{_monitor_tokens(queries)}"
            if queries > 0
            else ""
        )
        footer_candidates = [
            f"KV {kv_bits}{kv_tokens} · {prefix_core}{prefix_tokens}",
            f"KV {kv_bits}{kv_tokens} · {prefix_core}",
            f"KV {kv_bits} · {prefix_core}",
        ]
        footer_text = footer_candidates[-1]
        for candidate in footer_candidates:
            if ui.display_width(candidate) <= iw:
                footer_text = candidate
                break
        cv.put_text(
            ix,
            footer_y,
            ui.clip_text(footer_text, iw, ellipsis=self.glyphs.ellipsis),
            fg=theme.ink_soft,
            bg=theme.panel,
            bold=True,
            max_width=iw,
        )

    def _draw_monitor_slot_rich(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        slot: SlotView,
        route: Any,
        *,
        total_context: float,
    ) -> None:
        theme = self.theme
        t = self.tr
        max_context = int(slot.max_context_tokens or getattr(route, "max_model_len", 0) or 0)
        context = max(0.0, float(slot.context_tokens or 0.0))
        fraction = max(0.0, min(1.0, context / max_context)) if max_context > 0 else 0.0
        label = f"S{slot.index}"
        label_w = max(2, ui.display_width(label))
        pct_text = f"{fraction * 100:3.0f}%"
        tokens_text = (
            f"{_monitor_tokens(context)}/{_monitor_tokens(max_context)}"
            if max_context > 0
            else _monitor_tokens(context)
        )
        tokens_w = ui.display_width(tokens_text)
        pct_w = ui.display_width(pct_text)
        if label_w + tokens_w + pct_w + 7 > w:
            self._draw_monitor_slot_row(cv, x, y, w, slot, route)
            return
        bar_w = max(2, w - (label_w + tokens_w + pct_w + 3))
        xcur = x
        cv.put_text(
            xcur,
            y,
            label,
            fg=theme.accent_text,
            bg=theme.panel,
            bold=True,
            max_width=label_w,
        )
        xcur += label_w + 1
        cv.put_text(
            xcur,
            y,
            tokens_text,
            fg=theme.ink_soft,
            bg=theme.panel,
            max_width=tokens_w,
        )
        xcur += tokens_w + 1
        start, end = (
            (theme.warn, theme.danger)
            if fraction >= 0.85
            else (theme.info, theme.accent2)
        )
        cv.bar(
            xcur,
            y,
            bar_w,
            fraction,
            bg=theme.panel,
            glyphs=self.glyphs,
            start=start,
            end=end,
            t=self.t,
        )
        xcur += bar_w + 1
        cv.put_text(
            xcur,
            y,
            pct_text,
            fg=theme.ink_soft,
            bg=theme.panel,
            max_width=pct_w,
        )
        p_text = f"P{_monitor_rate(slot.prefill_tok_s)}"
        d_text = f"D{_monitor_rate(slot.decode_tok_s)}"
        kv_total = int(getattr(route, "kv_total", 0) or 0)
        if kv_total > 0:
            kv_share = context / kv_total * 100.0
        elif total_context > 0:
            kv_share = context / total_context * 100.0
        else:
            kv_share = 0.0
        parts = [t("monitor_slot_kv", value=f"{min(999.0, kv_share):.0f}%")]
        prompt_tokens = float(getattr(slot, "prompt_tokens", 0.0) or 0.0)
        cached_tokens = getattr(slot, "cached_tokens", None)
        if not bool(getattr(route, "prefix_caching", True)):
            parts.append(t("monitor_slot_prefix_off"))
        elif cached_tokens is not None and prompt_tokens > 0:
            reuse = max(0.0, min(100.0, float(cached_tokens) / prompt_tokens * 100.0))
            parts.append(t("monitor_slot_prefix", value=f"{reuse:.0f}%"))
        else:
            parts.append(t("monitor_slot_prefix_unknown"))
        suffix_sep = " · "
        suffix = suffix_sep + suffix_sep.join(parts)
        line_y = y + 1
        p_width = ui.display_width(p_text)
        d_width = ui.display_width(d_text)
        needed = 1 + p_width + 1 + d_width + ui.display_width(suffix)
        if needed > w:
            suffix_sep = "·"
            compact_suffix = suffix_sep + suffix_sep.join(parts)
            if (
                1 + p_width + 1 + d_width + ui.display_width(compact_suffix)
                <= w
            ):
                suffix = compact_suffix
                needed = 1 + p_width + 1 + d_width + ui.display_width(suffix)
        xcur = x + (1 if needed <= w else 0)
        cv.put_text(
            xcur,
            line_y,
            p_text,
            fg=theme.info,
            bg=theme.panel,
            bold=True,
            max_width=max(1, x + w - xcur),
        )
        xcur += p_width
        if xcur < x + w:
            xcur += 1
        cv.put_text(
            xcur,
            line_y,
            ui.clip_text(d_text, max(1, x + w - xcur), ellipsis=""),
            fg=theme.accent_text,
            bg=theme.panel,
            bold=True,
            max_width=max(1, x + w - xcur),
        )
        xcur += d_width
        if suffix and xcur + 4 < x + w:
            cv.put_text(
                xcur,
                line_y,
                ui.clip_text(suffix, max(1, x + w - xcur), ellipsis=self.glyphs.ellipsis),
                fg=theme.muted,
                bg=theme.panel,
                max_width=max(1, x + w - xcur),
            )

    def _draw_monitor_slot_row(self, cv: ui.Canvas, x: int, y: int, w: int, slot: SlotView, route: Any) -> None:
        theme = self.theme
        t = self.tr
        max_context = int(slot.max_context_tokens or getattr(route, "max_model_len", 0) or 0)
        context = max(0.0, float(slot.context_tokens or 0.0))
        fraction = max(0.0, min(1.0, context / max_context)) if max_context > 0 else 0.0
        label = f"S{slot.index}"
        label_w = max(3, ui.display_width(label))
        pct_text = f"{fraction * 100:3.0f}%"
        tokens_text = (
            f"{_monitor_tokens(context)}/{_monitor_tokens(max_context)}"
            if max_context > 0
            else _monitor_tokens(context)
        )
        active = bool(slot.active)
        p_text = f"P{_monitor_rate(slot.prefill_tok_s)}" if active else ""
        d_text = f"D{_monitor_rate(slot.decode_tok_s)}" if active else ""
        right_text = f"{p_text} {d_text}".strip() if active else t("monitor_slot_idle")
        pct_w = ui.display_width(pct_text)

        def required(include_tokens: bool, bar_min: int) -> int:
            tokens_w = ui.display_width(tokens_text) if include_tokens else 0
            total = label_w + 1 + bar_min + 1 + pct_w + 1 + ui.display_width(right_text)
            if include_tokens:
                total += tokens_w + 1
            return total

        include_tokens = required(True, 3) <= w
        if not include_tokens and required(False, 1) > w:
            right_text = ui.clip_text(right_text, max(1, w - label_w - pct_w - 4), ellipsis=self.glyphs.ellipsis)
        tokens_w = ui.display_width(tokens_text) if include_tokens else 0
        bar_w = max(1, w - required(include_tokens, 0))
        xcur = x
        cv.put_text(xcur, y, label, fg=theme.accent_text if active else theme.faint, bg=theme.panel, bold=active, max_width=label_w)
        xcur += label_w + 1
        if include_tokens:
            cv.put_text(xcur, y, tokens_text, fg=theme.ink_soft, bg=theme.panel, max_width=tokens_w)
            xcur += tokens_w + 1
        if active:
            start, end = (theme.warn, theme.danger) if fraction >= 0.85 else (theme.info, theme.accent2)
        else:
            start, end = theme.faint, theme.faint
        cv.bar(xcur, y, bar_w, fraction if active else 0.0, bg=theme.panel, glyphs=self.glyphs, start=start, end=end, t=self.t)
        xcur += bar_w + 1
        cv.put_text(xcur, y, pct_text, fg=theme.ink_soft, bg=theme.panel, max_width=pct_w)
        xcur += pct_w + 1
        if active:
            p_w = ui.display_width(p_text)
            cv.put_text(xcur, y, p_text, fg=theme.info, bg=theme.panel, bold=True, max_width=p_w)
            xcur += p_w + 1
            if xcur < x + w:
                remaining_w = max(1, x + w - xcur)
                cv.put_text(xcur, y, ui.clip_text(d_text, remaining_w, ellipsis=""), fg=theme.accent_text, bg=theme.panel, bold=True, max_width=remaining_w)
        else:
            remaining_w = max(1, x + w - xcur)
            cv.put_text(xcur, y, ui.clip_text(right_text, remaining_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, italic=True, max_width=remaining_w)

    def _draw_monitor_waveforms(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        history = list(getattr(route, "history", []) or [])
        if history:
            cutoff = time.time() - 61.0
            windowed = [
                point
                for point in history
                if float(getattr(point, "when", 0.0) or 0.0) >= cutoff
            ]
            history = windowed if windowed else history[-60:]
        decode_vals = self._monitor_wave_values(
            [float(point.decode or 0.0) for point in history],
            max(1, w - 4),
        )
        prefill_vals = self._monitor_wave_values(
            [float(point.prefill or 0.0) for point in history],
            max(1, w - 4),
        )
        self._card(cv, x, y, w, h, title=t("monitor_history"), subtitle=t("monitor_last_60s"), bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 12 or ih < 4:
            return
        wave_rows = ih - 2
        decode_rows = max(1, int(round(wave_rows * 0.62)))
        prefill_rows = max(1, wave_rows - decode_rows)
        if decode_rows + prefill_rows > wave_rows:
            decode_rows = max(1, wave_rows - 1)
            prefill_rows = max(1, wave_rows - decode_rows)
        decode_peak = max(
            float(getattr(route, "peak_decode", 0.0) or 0.0),
            max(decode_vals[-60:], default=0.0),
        )
        prefill_peak = max(
            float(getattr(route, "peak_prefill", 0.0) or 0.0),
            max(prefill_vals[-60:], default=0.0),
        )
        decode_scale = max(10.0, decode_peak)
        prefill_scale = max(100.0, prefill_peak)
        row_y = iy
        self._draw_monitor_wave_header(
            cv,
            ix,
            row_y,
            iw,
            f"{t('decode').upper()} ↓",
            float(route.decode or 0.0),
            decode_peak,
            theme.accent_text,
        )
        row_y += 1
        cv.waveform(
            ix,
            row_y,
            decode_vals,
            iw,
            decode_rows,
            bg=theme.panel,
            glyphs=self.glyphs,
            start=theme.accent,
            end=theme.accent2,
            peak=decode_scale,
            max_samples=max(60, iw),
        )
        if not history:
            cv.put_text(
                ix + 2,
                row_y + decode_rows - 1,
                ui.clip_text(t("monitor_wave_empty"), max(4, iw - 4), ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel,
                italic=True,
                max_width=max(4, iw - 4),
            )
        row_y += decode_rows
        self._draw_monitor_wave_header(
            cv,
            ix,
            row_y,
            iw,
            f"{t('prefill').upper()} ↑",
            float(route.prefill or 0.0),
            prefill_peak,
            theme.info,
        )
        row_y += 1
        cv.waveform(
            ix,
            row_y,
            prefill_vals,
            iw,
            prefill_rows,
            bg=theme.panel,
            glyphs=self.glyphs,
            start=theme.info,
            end=theme.accent2,
            peak=prefill_scale,
            max_samples=max(60, iw),
        )

    @staticmethod
    def _monitor_wave_values(values: Sequence[float], width: int) -> list[float]:
        """Resize the supplied samples so the chart always fills its width."""
        trimmed = [max(0.0, float(value)) for value in list(values)]
        if not trimmed or width <= 0:
            return trimmed
        if len(trimmed) > width:
            step = len(trimmed) / width
            resampled: list[float] = []
            for index in range(width):
                lo = int(index * step)
                hi = max(lo + 1, int((index + 1) * step))
                resampled.append(max(trimmed[lo:hi]))
            return resampled
        if len(trimmed) < width:
            count = len(trimmed)
            return [
                trimmed[min(count - 1, (col * count) // width)]
                for col in range(width)
            ]
        return trimmed

    def _draw_monitor_wave_header(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        label: str,
        current: float,
        peak: float,
        color: str,
    ) -> None:
        theme = self.theme
        peak_text = self.tr("monitor_wave_peak", rate=_monitor_rate(peak))
        peak_w = ui.display_width(peak_text)
        show_peak = w >= 34
        text_w = w - (peak_w + 2 if show_peak else 0)
        text = f"{label} {_monitor_rate(current)} tok/s"
        cv.put_text(
            x,
            y,
            ui.clip_text(text, max(4, text_w), ellipsis=self.glyphs.ellipsis),
            fg=color,
            bg=theme.panel,
            bold=True,
            max_width=max(4, text_w),
        )
        if show_peak:
            cv.put_text(
                x + w - peak_w,
                y,
                peak_text,
                fg=theme.faint,
                bg=theme.panel,
                max_width=peak_w,
            )

    def _draw_monitor_summary(self, cv: ui.Canvas, ix: int, iy: int, iw: int, ih: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        if iw < 8 or ih < 1:
            return
        decode = max(0.0, float(route.decode or 0.0))
        prefill = max(0.0, float(route.prefill or 0.0))
        big_text = fmt_big_rate(decode) if self.glyphs.unicode else None
        big_rows = monitor_big_digits(big_text) if big_text else []
        use_big = bool(big_rows) and ih >= 6 and iw >= 86
        if use_big:
            digit_w = max(ui.display_width(row) for row in big_rows)
            for index, row in enumerate(big_rows[:4]):
                cv.gradient_text(ix, iy + index, row, start=theme.accent, end=theme.accent2, bg=theme.panel, bold=True, t=self.t, max_width=digit_w)
            label_x = ix + digit_w + 2
            label_w = max(4, ix + iw - label_x)
            cv.put_text(label_x, iy, t("decode").upper(), fg=theme.muted, bg=theme.panel, bold=True, max_width=label_w)
            cv.put_text(label_x, iy + 1, "tok/s", fg=theme.ink_soft, bg=theme.panel, max_width=label_w)
            peak_label = t("monitor_wave_peak", rate=_monitor_rate(route.peak_decode))
            cv.put_text(label_x, iy + 2, ui.clip_text(peak_label, label_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, max_width=label_w)
            stats_x = ix + max(
                digit_w + 10,
                min(int(iw * 0.44), iw - 51),
            )
            stats_w = ix + iw - stats_x
            if stats_w >= 22:
                self._draw_monitor_summary_stats(cv, stats_x, iy, stats_w, 4, route)
            summary_bottom = iy + 4
        else:
            line = f"{t('decode').upper()} ↓ "
            xcur = ix
            cv.put_text(xcur, iy, line, fg=theme.muted, bg=theme.panel, bold=True)
            xcur += ui.display_width(line)
            xcur += cv.gradient_text(xcur, iy, f"{decode:.1f}", start=theme.accent, end=theme.accent2, bg=theme.panel, bold=True, t=self.t)
            cv.put_text(xcur, iy, " tok/s", fg=theme.muted, bg=theme.panel)
            xcur += ui.display_width(" tok/s  ")
            if xcur + 20 < ix + iw:
                pref_label = f"{t('prefill').upper()} ↑ "
                cv.put_text(xcur, iy, pref_label, fg=theme.muted, bg=theme.panel, bold=True)
                xcur += ui.display_width(pref_label)
                xcur += cv.gradient_text(xcur, iy, f"{prefill:.1f}", start=theme.accent2, end=theme.info, bg=theme.panel, bold=True, t=self.t)
                cv.put_text(xcur, iy, " tok/s", fg=theme.muted, bg=theme.panel)
            if ih >= 2:
                self._draw_monitor_summary_stats(cv, ix, iy + 1, iw, 1, route, compact=True)
            summary_bottom = iy + min(2, ih)
        if summary_bottom < iy + ih:
            session_text = self._monitor_session_text(route)
            cv.put_text(ix, summary_bottom, ui.clip_text(session_text, iw, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=iw)
            summary_bottom += 1
        if summary_bottom < iy + ih:
            meta_text, meta_color = self._monitor_meta_text(route)
            cv.put_text(ix, summary_bottom, ui.clip_text(meta_text, iw, ellipsis=self.glyphs.ellipsis), fg=meta_color, bg=theme.panel, max_width=iw)

    def _draw_monitor_summary_stats(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any, *, compact: bool = False) -> None:
        if w < 8 or h < 1:
            return
        theme = self.theme
        t = self.tr
        status_text = t("paused") if self.monitor_frozen else t("live")
        status_color = theme.warn if self.monitor_frozen else theme.ok
        pulse = "●" if not self.glyphs.unicode or int(self.t * 2.5) % 2 == 0 or self.monitor_frozen else "○"
        ttft = _monitor_ttft(route.ttft_ms)
        itl = _monitor_ttft(route.itl_ms)
        if compact:
            status = f"{pulse} {status_text}"
            ttft_seg = f"{t('ttft')} {ttft}"
            itl_seg = f"{t('itl')} {itl}"
            req_seg = f"{t('req_s')} {route.req_rate:.2f}"
            running_seg = f"{t('running')} {route.running:.0f}"
            waiting_seg = f"{t('waiting')} {route.waiting:.0f}"
            variants = [
                "  ·  ".join(
                    [status, ttft_seg, itl_seg, req_seg, running_seg, waiting_seg]
                ),
                "  ·  ".join([status, ttft_seg, itl_seg, running_seg, waiting_seg]),
                "  ·  ".join([status, ttft_seg, running_seg, waiting_seg]),
                "  ·  ".join([status, running_seg, waiting_seg]),
                "  ·  ".join([status, running_seg]),
                status,
            ]
            text = next(
                (variant for variant in variants if ui.display_width(variant) <= w),
                status,
            )
            cv.put_text(x, y, ui.clip_text(text, w, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=w)
            return
        peak_text = t("monitor_wave_peak", rate=_monitor_rate(route.peak_prefill))
        ttft_seg = f"{t('ttft')} {ttft}"
        itl_seg = f"{t('itl')} {itl}"
        req_seg = f"{t('req_s')} {route.req_rate:.2f}"
        running_seg = f"{t('running')} {route.running:.0f}"
        waiting_seg = f"{t('waiting')} {route.waiting:.0f}"
        line2_full = "  ·  ".join([ttft_seg, itl_seg, req_seg])
        line2_short = "  ·  ".join([ttft_seg, itl_seg])
        if ui.display_width(line2_full) <= w:
            line2 = line2_full
            line3 = "  ·  ".join([running_seg, waiting_seg, peak_text])
        elif ui.display_width(line2_short) <= w:
            line2 = line2_short
            line3 = next(
                (
                    candidate
                    for candidate in (
                        "  ·  ".join([running_seg, waiting_seg, req_seg, peak_text]),
                        "  ·  ".join([running_seg, waiting_seg, req_seg]),
                        "  ·  ".join([running_seg, waiting_seg, peak_text]),
                        "  ·  ".join([running_seg, waiting_seg]),
                    )
                    if ui.display_width(candidate) <= w
                ),
                "  ·  ".join([running_seg, waiting_seg]),
            )
        else:
            line2 = ttft_seg
            line3 = "  ·  ".join([running_seg, waiting_seg])
        lines = [
            (
                f"{pulse} {status_text}  ·  {t('prefill').upper()} ↑ {route.prefill:.1f} tok/s",
                status_color if self.monitor_frozen else theme.ink_soft,
            ),
            (line2, theme.ink_soft),
            (line3, theme.muted),
        ]
        for index, (text, color) in enumerate(lines[:h]):
            cv.put_text(x, y + index, ui.clip_text(text, w, ellipsis=self.glyphs.ellipsis), fg=color, bg=theme.panel, max_width=w)

    def _monitor_session_text(self, route: Any) -> str:
        t = self.tr
        totals = getattr(route, "request_totals", None)
        if totals is None:
            return t("monitor_session_requests", count=f"{int(round(route.completed or 0)):,}")
        parts = [
            t("monitor_session_requests", count=f"{totals.requests:,}"),
        ]
        if totals.since is not None:
            parts.append(t("monitor_session_since", since=time.strftime("%H:%M", time.localtime(totals.since))))
        if totals.ttft_ms is not None:
            parts.append(t("monitor_session_avg_ttft", value=_monitor_ttft(totals.ttft_ms)))
        if totals.took_s is not None:
            parts.append(t("monitor_session_avg_took", value=_monitor_took(totals.took_s)))
        return "  ·  ".join(parts)

    def _monitor_meta_text(self, route: Any) -> tuple[str, str]:
        theme = self.theme
        t = self.tr
        if route.error:
            return t("monitor_metrics_error", error=route.error), theme.warn
        if route.stats_disabled:
            return t("monitor_stats_off"), theme.warn
        if route.log_only:
            return t("monitor_log_fallback"), theme.info
        bits: list[str] = []
        if route.model:
            bits.append(Path(route.model).name)
        if route.layout:
            bits.append(route.layout)
        if route.mode:
            bits.append(str(route.mode))
        if route.profile:
            bits.append(route.profile)
        if route.api_root:
            bits.append(route.api_root)
        if route.pid:
            bits.append(f"PID {route.pid}")
        return "  ·  ".join(bits) or t("service_ready"), theme.muted

    def _monitor_finish(self, reason: str) -> tuple[str, str]:
        theme = self.theme
        t = self.tr
        normalized = (reason or "").strip().lower()
        key = {
            "stop": "stop",
            "length": "length",
            "abort": "abort",
            "error": "error",
            "repetition": "repetition",
            "repeat": "repetition",
            "generating": "generating",
            "prefill": "prefill",
        }.get(normalized)
        if key:
            label = t(f"monitor_finish_{key}")
        else:
            label = reason.title() if reason else t("monitor_finish_stop")
        color = {
            "stop": theme.ok,
            "length": theme.ok,
            "abort": theme.warn,
            "error": theme.danger,
            "repetition": theme.warn,
            "repeat": theme.warn,
            "generating": theme.info,
            "prefill": theme.warn,
        }.get(normalized, theme.ink_soft)
        return label, color

    def _draw_monitor_requests(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        requests = list(getattr(route, "requests", []) or [])
        live_requests = [
            row
            for row in (getattr(route, "live_requests", None) or [])
            if isinstance(row, dict)
        ]
        totals = getattr(route, "request_totals", None)
        count = totals.requests if totals is not None else len(requests)
        subtitle = (
            t(
                "monitor_requests_subtitle_active",
                count=count,
                active=len(live_requests),
            )
            if live_requests
            else f"{count} req"
        )
        self._card(cv, x, y, w, h, title=t("monitor_requests"), subtitle=subtitle, bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 8 or ih < 1:
            return
        totals_row = totals is not None and ih >= 3
        totals_text = ""
        if totals is not None:
            since = time.strftime("%H:%M", time.localtime(totals.since)) if totals.since is not None else "--:--"
            totals_text = t(
                "monitor_requests_totals",
                since=since,
                requests=f"{totals.requests:,}",
                prompt=f"{totals.prompt_tokens:,}",
                prefill=_monitor_rate(totals.prefill_tok_s),
                reused=f"{totals.reused_tokens:,}",
                output=f"{totals.output_tokens:,}",
                decode=_monitor_rate(totals.decode_tok_s),
            )

        def wrap_totals(text: str, width: int) -> list[str]:
            segments = [
                segment.strip()
                for segment in re.split(r"\s*·\s*", text)
                if segment.strip()
            ]
            wrapped: list[str] = []
            current = ""
            for segment in segments:
                candidate = segment if not current else f"{current} · {segment}"
                if not current or ui.display_width(candidate) <= width:
                    current = candidate
                else:
                    wrapped.append(current)
                    current = segment
            if current:
                wrapped.append(current)
            return wrapped

        totals_rows = 0
        if totals is not None and ih >= 3:
            provisional = wrap_totals(totals_text, max(8, iw - 2))
            if ih >= 5 and len(provisional) > 1:
                totals_rows = min(3, len(provisional))
            else:
                totals_rows = 1
            totals_rows = min(totals_rows, max(0, ih - 2))
            totals_row = totals_rows > 0
        visible_rows = max(1, ih - 1 - totals_rows)
        entries: list[tuple[bool, Any]] = [
            (True, row) for row in live_requests
        ] + [
            (False, record) for record in requests
        ]
        needs_scroll = len(entries) > visible_rows
        max_w = max(4, iw - (2 if needs_scroll else 0))
        all_columns = [
            ("time", t("monitor_req_time"), 8, "left", False),
            ("status", t("monitor_req_status"), 8, "left", False),
            ("prompt", t("monitor_req_prompt"), 6, "right", False),
            ("reused", t("monitor_req_reused"), 6, "right", True),
            ("prefill", t("monitor_req_prefill"), 7, "right", True),
            ("output", t("monitor_req_output"), 6, "right", False),
            ("decode", t("monitor_req_decode"), 6, "right", False),
            ("ttft", t("monitor_req_ttft"), 6, "right", True),
            ("took", t("monitor_req_took"), 5, "right", False),
        ]
        defs = {key: (key, label, width, align, optional) for key, label, width, align, optional in all_columns}
        order = {key: index for index, (key, *_rest) in enumerate(all_columns)}
        selected = [key for key, *_rest in all_columns if not _rest[-1]]
        def width_of(keys: list[str]) -> int:
            return sum(defs[key][2] for key in keys) + max(0, len(keys) - 1)
        while len(selected) > 1 and width_of(selected) > max_w:
            dropped = False
            for candidate in ("status", "prompt", "took", "output", "decode", "time"):
                if candidate in selected and len(selected) > 1:
                    selected.remove(candidate)
                    dropped = True
                    break
            if not dropped:
                break
        for key, *_rest in all_columns:
            if _rest[-1] and width_of(selected + [key]) <= max_w:
                selected.append(key)
        selected.sort(key=lambda key: order[key])
        extra = max_w - width_of(selected)
        if extra > 0 and selected:
            share, remainder = divmod(extra, len(selected))
            for index, key in enumerate(selected):
                col_key, label, width, align, optional = defs[key]
                defs[key] = (
                    col_key,
                    label,
                    width + share + (1 if index < remainder else 0),
                    align,
                    optional,
                )
        columns = [defs[key] for key in selected]
        header_parts = []
        for _key, label, width, align, _optional in columns:
            header_parts.append(_monitor_fit(ui.clip_text(label, width, ellipsis=""), width, align))
        cv.put_text(ix, iy, ui.clip_text(" ".join(header_parts), max_w, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, bold=True, max_width=max_w)
        max_offset = max(0, len(entries) - visible_rows)
        scroll = max(0, min(max_offset, self.monitor_scroll))
        self.monitor_scroll = scroll
        rows = entries[scroll : scroll + visible_rows]
        if not rows:
            empty_key = "monitor_requests_empty_log" if (route.log_only or route.stats_disabled) else "monitor_requests_empty"
            hint = t(empty_key)
            cv.put_text(ix, iy + 1, ui.clip_text(hint, max_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, italic=True, max_width=max_w)
        for row_index, (is_live, record) in enumerate(rows):
            yrow = iy + 1 + row_index
            if yrow >= iy + ih:
                break
            is_newest = row_index == 0 and scroll == 0
            row_bg = theme.panel_alt if is_newest and not self.monitor_frozen else theme.panel
            if row_bg != theme.panel:
                cv.fill(ix, yrow, max_w, 1, bg=row_bg)
            if is_live:
                def field(name: str, default: Any = None) -> Any:
                    return record.get(name, default)
            else:
                def field(name: str, default: Any = None) -> Any:
                    return getattr(record, name, default)
            finish_label, finish_color = self._monitor_finish(str(field("finish") or ""))
            row_count = field("count", 1)
            if isinstance(row_count, (int, float)) and row_count > 1:
                finish_label = f"{finish_label}x{int(row_count)}"
            when_value = field("when", 0.0)
            time_label = str(field("label") or "")
            if not time_label:
                try:
                    time_label = time.strftime(
                        "%H:%M:%S", time.localtime(float(when_value or 0.0))
                    )
                except (TypeError, ValueError, OverflowError):
                    time_label = "--:--:--"
            prompt_tokens = field("prompt_tokens")
            reused_tokens = field("reused_tokens")
            values = {
                "time": (time_label, theme.accent_text if is_newest else theme.muted, is_newest),
                "status": (finish_label, finish_color, True),
                "prompt": (_monitor_count(prompt_tokens), theme.ink_soft, False),
                "reused": (
                    _monitor_count(reused_tokens),
                    theme.ok_text
                    if isinstance(reused_tokens, (int, float)) and reused_tokens > 0
                    else theme.faint,
                    isinstance(reused_tokens, (int, float)) and reused_tokens > 0,
                ),
                "prefill": (
                    _monitor_rate(field("prefill_tok_s")),
                    theme.info,
                    is_newest,
                ),
                "output": (_monitor_count(field("output_tokens")), theme.ink_soft, False),
                "decode": (
                    _monitor_rate(field("decode_tok_s")),
                    theme.accent_text,
                    is_newest,
                ),
                "ttft": (_monitor_ttft(field("ttft_ms")), theme.ink_soft, False),
                "took": (_monitor_took(field("took_s")), theme.ink_soft, False),
            }
            xcur = ix
            for key, _label, width, align, _optional in columns:
                text, color, bold = values.get(key, ("-", theme.muted, False))
                cell = _monitor_fit(ui.clip_text(text, width, ellipsis=""), width, align)
                cv.put_text(xcur, yrow, cell, fg=color, bg=row_bg, bold=bold, max_width=width)
                xcur += width + 1
        if totals_row and totals is not None:
            totals_lines = wrap_totals(totals_text, max(8, max_w))
            if len(totals_lines) > totals_rows:
                truncated = totals_lines[:totals_rows]
                truncated[-1] = ui.clip_text(
                    truncated[-1] + " …",
                    max(8, max_w),
                    ellipsis=self.glyphs.ellipsis,
                )
                totals_lines = truncated
            totals_start = iy + ih - len(totals_lines)
            for line_index, line in enumerate(totals_lines):
                line_y = totals_start + line_index
                cv.fill(ix, line_y, max_w, 1, bg=theme.panel_alt)
                cv.put_text(ix, line_y, ui.clip_text(line, max_w, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel_alt, max_width=max_w)
        cv.add_hit(ix, iy, iw, ih, ("monitor_scroll",), wheel=True)
        if needs_scroll:
            self._scrollbar(cv, ix + iw - 1, iy + 1, visible_rows, total=len(entries), visible=visible_rows, top=self.monitor_scroll, bg=theme.panel, target="monitor")

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    @staticmethod
    def _chat_grid_shape(
        count: int, width: int, height: int
    ) -> tuple[int, int] | None:
        if count <= 0:
            return None
        if count == 1:
            options = [(1, 1)]
        elif count == 2:
            options = [(2, 1), (1, 2)]
        elif count <= 4:
            options = [(2, 2), (1, count)]
        elif count <= 6:
            options = [(3, 2), (2, 3), (1, count)]
        else:
            options = [(4, 2), (2, 4), (3, 3), (1, count)]
        for cols, rows in options:
            pane_w = (width - (cols - 1)) // cols if cols > 1 else width
            pane_h = (height - (rows - 1)) // rows if rows > 1 else height
            if pane_w >= 12 and pane_h >= 5:
                return cols, rows
        return None

    def draw_chat(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self.ensure_chat_slots()
        slots = self.chat_slots
        n = len(slots)
        self.chat_focus = max(0, min(self.chat_focus, n - 1))
        route = self.chat_route()
        top_h = 6 if h >= 26 else (5 if h >= 24 else 4)
        self._card(cv, x, y, w, top_h, title=t("chat_title"), subtitle=t("chat_subtitle"), bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        prefill, decode = self.overall_speeds()
        active_slots = sum(1 for slot in slots if slot.streaming)
        max_slots = self.max_concurrent_slots()
        slot_decode_sum = sum(max(0.0, slot.display_decode) for slot in slots if slot.streaming)
        slot_prefill_sum = sum(max(0.0, slot.prefill_rate or 0.0) for slot in slots if slot.streaming)
        if (decode <= 0.0 and prefill <= 0.0 and (slot_decode_sum > 0.0 or slot_prefill_sum > 0.0)) or (
            route is not None and route.status not in {"live", "log"} and (slot_decode_sum > 0.0 or slot_prefill_sum > 0.0)
        ):
            decode = slot_decode_sum
            prefill = slot_prefill_sum
        # Row 0: total throughput (top of chatbot)
        row_y = iy
        xcur = ix
        label_dec = t("decode").upper()
        cv.put_text(xcur, row_y, f"{label_dec} ↓ ", fg=theme.muted, bg=theme.panel, bold=True)
        xcur += ui.display_width(f"{label_dec} ↓ ")
        xcur += cv.gradient_text(xcur, row_y, f"{decode:5.1f}", start=theme.accent, end=theme.accent2, bg=theme.panel, bold=True, t=self.t)
        cv.put_text(xcur, row_y, " tok/s", fg=theme.muted, bg=theme.panel)
        xcur += ui.display_width(" tok/s   ")
        label_pre = t("prefill").upper()
        if xcur + 16 < ix + iw:
            cv.put_text(xcur, row_y, f"{label_pre} ↑ ", fg=theme.muted, bg=theme.panel, bold=True)
            xcur += ui.display_width(f"{label_pre} ↑ ")
            xcur += cv.gradient_text(xcur, row_y, f"{prefill:5.1f}", start=theme.accent2, end=theme.info, bg=theme.panel, bold=True, t=self.t)
            cv.put_text(xcur, row_y, " tok/s", fg=theme.muted, bg=theme.panel)
            xcur += ui.display_width(" tok/s")
        # right service pill / active count
        svc_text = ""
        svc_color = theme.muted
        if route is not None:
            status_label, svc_color = self._route_status(route)
            svc_text = f"{self.glyphs.bullet if self.glyphs.unicode else '*'} :{route.port or '?'}  {t('chat_active', active=active_slots, max=max_slots)}"
        else:
            svc_text = t("no_service")
        sw = ui.display_width(svc_text)
        slot_sum_label = f"{t('chat_slot_sum')} ↓ {slot_decode_sum:.1f} tok/s"
        slot_sum_w = ui.display_width(slot_sum_label)
        fs_label = t("fullscreen_exit" if self.fullscreen else "fullscreen_enter")
        fs_bw = ui.display_width(f"[ {fs_label} ]")
        show_fs = iw >= fs_bw + 8
        right_edge = ix + iw - (fs_bw + 1 if show_fs else 0)
        show_svc = bool(sw and xcur + sw + 7 < right_edge)
        right_limit = right_edge - sw - 2 if show_svc else right_edge
        if xcur + slot_sum_w + 3 < right_limit:
            cv.put_text(xcur + 3, row_y, slot_sum_label, fg=theme.info, bg=theme.panel, max_width=slot_sum_w)
            xcur += slot_sum_w + 3
        if show_svc:
            svc_x = right_edge - sw
            cv.put_text(svc_x, row_y, svc_text, fg=svc_color, bg=theme.panel, max_width=sw)
            if route is not None:
                cv.add_hit(svc_x, row_y, sw, 1, ("nav", "monitor"))
        if show_fs:
            self._button(
                cv,
                ix + iw - fs_bw,
                iy,
                fs_label,
                ("toggle_fullscreen",),
                primary=self.fullscreen,
                bg_override=theme.panel,
                max_width=fs_bw,
            )
        # Row 1: service metrics
        row_y = iy + 1
        if route is not None:
            bits = [
                f"{t('running')} {route.running:.0f}",
                f"{t('waiting')} {route.waiting:.0f}",
                f"{t('kv_cache')} {route.kv:.0f}%",
                f"{t('prefix_hit')} {route.prefix:.0f}%",
                f"{t('req_s')} {route.req_rate:.1f}",
            ]
            if route.ttft_ms is not None:
                bits.append(f"{t('ttft')} {route.ttft_ms:.0f}ms")
            stats = "  ·  ".join(bits)
        else:
            stats = t("chat_no_service_hint")
        cv.put_text(ix, row_y, ui.clip_text(stats, iw, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=iw)
        # Row 2: live metrics state + expand/collapse buttons
        if ih >= 3:
            row_y = iy + 2
            buttons_w = 0
            btns = [
                ("chat_expand_all", t("chat_expand_all")),
                ("chat_collapse_all", t("chat_collapse_all")),
            ]
            bx = ix + iw
            for action_name, label in reversed(btns):
                bw = ui.display_width(f"[ {label} ]")
                if iw < 44:
                    break
                if bx - bw < ix + 10:
                    break
                bx -= bw
                self._button(cv, bx, row_y, label, (action_name,), bg_override=theme.panel, max_width=bw)
                bx -= 1
                buttons_w += bw + 1
            if slots and iw >= 52:
                clear_label = t("chat_clear")
                bw = ui.display_width(f"[ {clear_label} ]")
                if bx - bw >= ix + 12:
                    bx -= bw
                    self._button(cv, bx, row_y, clear_label, ("chat_clear", self.chat_focus), bg_override=theme.panel, max_width=bw)
                    bx -= 1
                    buttons_w += bw + 1
            if self.ui_state.live_metrics:
                live_text = f"{'✓' if self.glyphs.unicode else '+'} {t('chat_live_on')}  ·  {t('chat_concurrency', max=max_slots)}"
                live_color = theme.ok
            else:
                live_text = f"{'!' if self.glyphs.unicode else 'i'} {t('chat_live_off_hint')}"
                live_color = theme.warn
            avail = max(4, iw - buttons_w)
            cv.put_text(ix, row_y, ui.clip_text(live_text, avail, ellipsis=self.glyphs.ellipsis), fg=live_color, bg=theme.panel, max_width=avail)
        if ih >= 4:
            row_y = iy + 3
            xcur = ix
            temp_label = (
                f"{t('benchmark_temperature_label')}: "
                f"{data.format_benchmark_temperature(self.ui_state.temperature)}"
            )
            temp_w = ui.display_width(temp_label)
            cv.put_text(
                xcur,
                row_y,
                temp_label,
                fg=theme.ink_soft,
                bg=theme.panel,
                bold=True,
                max_width=max(4, iw),
            )
            xcur += temp_w + 1
            for delta, label in ((-1, "-"), (1, "+")):
                bw = ui.display_width(f"[ {label} ]")
                if xcur + bw >= ix + iw:
                    break
                self._button(
                    cv,
                    xcur,
                    row_y,
                    label,
                    ("chat_temperature", delta),
                    bg_override=theme.panel,
                    max_width=bw,
                )
                xcur += bw + 1
            thinking = self.chat_thinking_value()
            capability = self.chat_thinking_capability()
            think_label = (
                f"{t('benchmark_thinking_label')}: "
                f"{data.benchmark_thinking_control_label(self.lang, thinking)}"
            )
            think_w = ui.display_width(think_label)
            if xcur + 3 + think_w + 10 <= ix + iw:
                xcur += 3
                cv.put_text(
                    xcur,
                    row_y,
                    think_label,
                    fg=theme.ink_soft,
                    bg=theme.panel,
                    bold=True,
                    max_width=max(4, iw - (xcur - ix)),
                )
                xcur += think_w + 1
                multi = len(capability.get("options") or ()) > 1
                for delta, label in ((-1, "-"), (1, "+")):
                    bw = ui.display_width(f"[ {label} ]")
                    if xcur + bw >= ix + iw:
                        break
                    self._button(
                        cv,
                        xcur,
                        row_y,
                        label,
                        ("chat_thinking", delta),
                        disabled=not multi,
                        bg_override=theme.panel,
                        max_width=bw,
                    )
                    xcur += bw + 1
        if route is None:
            # No-service state
            body_y = y + top_h + 1
            body_h = h - top_h - 1
            if body_h < 4:
                return
            self._card(cv, x, body_y, w, body_h, title=t("chat_title"), bg=theme.panel, border=theme.edge)
            cx, cy, cw, ch = cv.content_rect(x, body_y, w, body_h)
            if cw < 10 or ch < 3:
                return
            title = t("chat_no_service")
            hint = t("chat_no_service_hint")
            wrapped = ui.wrap_text(hint, max(8, min(cw - 6, 56)))
            total_lines = 3 + len(wrapped)
            start_y = cy + max(0, (ch - total_lines) // 2)
            cv.put_text(cx + max(0, (cw - ui.display_width(title)) // 2), start_y, title, fg=theme.warn, bg=theme.panel, bold=True, max_width=cw)
            for idx, line in enumerate(wrapped):
                cv.put_text(cx + max(0, (cw - ui.display_width(line)) // 2), start_y + 2 + idx, line, fg=theme.muted, bg=theme.panel, max_width=cw)
            btn_label = t("chat_no_service_btn")
            bw = ui.display_width(f"[ {btn_label} ]")
            self._button(cv, cx + max(0, (cw - bw) // 2), cy + ch - 1, btn_label, ("nav", "home"), primary=True, bg_override=theme.panel, max_width=bw)
            return
        page_size = data.CHAT_WINDOWS_PER_PAGE
        page_count = max(1, (n + page_size - 1) // page_size)
        page = min(self.chat_focus // page_size, page_count - 1)
        start_slot = page * page_size
        end_slot = min(n, start_slot + page_size)
        pane_y = y + top_h + 1
        if page_count > 1:
            nav_y = pane_y
            specs: list[tuple[str, int, bool, bool]] = [
                ("<", max(0, page - 1), page == 0, False)
            ]
            for page_idx in range(page_count):
                specs.append(
                    (str(page_idx + 1), page_idx, False, page_idx == page)
                )
            specs.append(
                (
                    ">",
                    min(page_count - 1, page + 1),
                    page == page_count - 1,
                    False,
                )
            )
            total_btn_w = sum(
                ui.display_width(f"[ {label} ]") + 1
                for label, _target, _disabled, _selected in specs
            )
            if total_btn_w > iw - 4:
                specs = [
                    ("<", max(0, page - 1), page == 0, False),
                    (f"{page + 1}/{page_count}", page, False, True),
                    (
                        ">",
                        min(page_count - 1, page + 1),
                        page == page_count - 1,
                        False,
                    ),
                ]
            bx = ix + iw
            drawn = 0
            for label, target, disabled, selected in reversed(specs):
                bw = ui.display_width(f"[ {label} ]")
                if bx - bw < ix + 4:
                    break
                bx -= bw
                self._button(
                    cv,
                    bx,
                    nav_y,
                    label,
                    ("chat_page", target),
                    selected=selected,
                    disabled=disabled,
                    bg_override=theme.panel,
                    max_width=bw,
                )
                bx -= 1
                drawn += 1
            info = t(
                "chat_page_info",
                start=start_slot + 1,
                end=end_slot,
                total=n,
            )
            info_w = max(4, bx - ix - 1) if drawn else iw
            cv.put_text(
                ix,
                nav_y,
                ui.clip_text(info, info_w, ellipsis=self.glyphs.ellipsis),
                fg=theme.muted,
                bg=theme.panel,
                max_width=info_w,
            )
            pane_y = nav_y + 2
        pane_h = y + h - pane_y
        if pane_h < 5:
            pane_h = max(3, y + h - pane_y)
        visible_slots = list(range(start_slot, end_slot))
        self.prepare_chat_prompt_assignments(visible_slots)
        layout = self._chat_grid_shape(len(visible_slots), w, pane_h)
        if layout is not None:
            cols, rows = layout
            pane_w = (w - (cols - 1)) // cols if cols > 1 else w
            pane_row_h = (
                pane_h if rows == 1 else (pane_h - (rows - 1)) // rows
            )
            for pos, slot_idx in enumerate(visible_slots):
                row = pos // cols
                col = pos % cols
                px = x + col * (pane_w + 1)
                py = pane_y + row * (pane_row_h + 1)
                if py >= y + h:
                    break
                ph = min(pane_row_h, y + h - py)
                self._draw_chat_pane(cv, px, py, pane_w, ph, slot_idx, focused=slot_idx == self.chat_focus)
        else:
            self._chat_visible_est = max(3, pane_h - 3)
            self._draw_chat_pane(cv, x, pane_y, w, pane_h, self.chat_focus, focused=True)

    def _conversation_lines(self, slot: data.ChatSlot, width: int, spinner_token: str) -> list[data.RenderLine]:
        theme = self.theme
        lines: list[data.RenderLine] = []
        now = time.time()
        base_key = (
            width,
            slot.fold_rev,
            self.lang,
            self.theme_name,
            self.ui_state.thought_lines,
            spinner_token,
            self.glyphs.unicode,
        )
        for idx, message in enumerate(slot.messages):
            key = base_key + (
                message.version,
                message.partial,
                message.finished_at,
                message.first_token_at,
                message.error,
                message.cancelled,
            )
            cached = slot.render_cache.get(idx)
            if cached is not None and cached[0] == key:
                message_lines = cached[1]
            else:
                message_lines = data.render_message(
                    message,
                    idx,
                    width,
                    theme,
                    lang=self.lang,
                    expanded=slot.expanded_blocks,
                    thought_preview_lines=self.ui_state.thought_lines,
                    now=now,
                    spinner=self.spinner,
                    glyphs_unicode=self.glyphs.unicode,
                    is_last=idx == len(slot.messages) - 1,
                )
                slot.render_cache[idx] = (key, message_lines)
            lines.extend(message_lines)
            if idx < len(slot.messages) - 1:
                lines.append(data.RenderLine([], theme.panel))
        for key in list(slot.render_cache.keys()):
            if key >= len(slot.messages):
                slot.render_cache.pop(key, None)
        return lines

    def _draw_chat_pane(self, cv: ui.Canvas, sx: int, sy: int, sw: int, sh: int, slot_idx: int, *, focused: bool) -> None:
        if sw < 12 or sh < 5:
            return
        theme = self.theme
        t = self.tr
        self.ensure_chat_slots()
        slot = self.chat_slots[slot_idx]
        buffer = self.chat_buffers[slot_idx]
        border = theme.accent if focused else theme.edge
        if focused and self.chat_editing:
            border = theme.accent2
        status_color = {
            "connecting": theme.warn,
            "cancelling": theme.warn,
            "streaming": theme.ok,
            "done": theme.ok,
            "error": theme.danger,
            "cancelled": theme.warn,
            "idle": theme.faint,
        }.get(slot.status, theme.muted)
        title_segments = [
            ("● " if self.glyphs.unicode else "* ", ui.Style(fg=status_color, bg=theme.panel, bold=True)),
            (
                t("chat_slot", index=slot_idx + 1),
                ui.Style(fg=theme.accent_text if focused else theme.ink, bg=theme.panel, bold=True),
            ),
        ]
        cv.card(
            sx,
            sy,
            sw,
            sh,
            title_segments=title_segments,
            bg=theme.panel,
            border=border,
            glyphs=self.glyphs,
            accent_top=focused,
            title_style=ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True),
        )
        cv.add_hit(sx + 1, sy, sw - 2, 1, ("chat_focus", slot_idx))
        ix, iy, iw, ih = cv.content_rect(sx, sy, sw, sh)
        if iw < 6 or ih < 3:
            return
        # Toolbar row: Clear stays at the top-right; Send/Stop moves beside the input.
        toolbar_y = iy
        toolbar_buttons_w = 0
        if slot.messages and not slot.streaming:
            clear_label = t("chat_clear")
            bw = ui.display_width(f"[ {clear_label} ]")
            if iw >= bw + 6:
                bx = ix + iw - bw
                self._button(
                    cv,
                    bx,
                    toolbar_y,
                    clear_label,
                    ("chat_clear", slot_idx),
                    bg_override=theme.panel,
                    max_width=bw,
                )
                toolbar_buttons_w = bw + 1
        left_w = max(4, iw - toolbar_buttons_w - 1)
        # status + speed segments
        phase_key = {
            "connecting": "chat_starting",
            "cancelling": "chat_cancelled",
            "streaming": "chat_streaming",
            "done": "chat_done",
            "error": "chat_error",
            "cancelled": "chat_cancelled",
            "idle": "chat_idle",
        }.get(slot.status, "chat_idle")
        if slot.status in {"connecting", "cancelling"} or (slot.streaming and slot.first_token_at is None):
            phase_text = f"{self.spinner} {t('chat_prefilling') if slot.status == 'streaming' else t(phase_key)}"
        else:
            phase_text = t(phase_key)
        glyph = self.glyphs.bullet if self.glyphs.unicode else "*"
        segments: list[tuple[str, ui.Style]] = [
            (glyph + " ", ui.Style(fg=status_color, bg=theme.panel, bold=True)),
            (phase_text, ui.Style(fg=status_color, bg=theme.panel, bold=True)),
        ]
        if slot.streaming or slot.messages:
            speed = slot.display_decode if slot.streaming else slot.active_speed()
            segments.append((f"  ↓ {speed:.1f} tok/s", ui.Style(fg=theme.accent_text, bg=theme.panel, bold=True)))
            if slot.prefill_rate:
                segments.append((f"  ↑ {slot.prefill_rate:.0f}", ui.Style(fg=theme.info, bg=theme.panel)))
            if slot.ttft:
                segments.append((f"  {t('chat_ttft', seconds=slot.ttft)}", ui.Style(fg=theme.muted, bg=theme.panel)))
            tokens = slot.completion_tokens if slot.completion_tokens is not None else (slot.messages[-1].chunks if slot.messages else 0)
            if tokens:
                segments.append((f"  {t('chat_tokens', count=tokens)}", ui.Style(fg=theme.muted, bg=theme.panel)))
        cv.put_segments(ix, toolbar_y, ui.clip_segments(segments, left_w), max_width=left_w, default_bg=theme.panel)
        # Input area sizing
        max_input_lines = 2 if ih >= 8 else 1
        send_label = t("chat_stop") if slot.streaming else t("chat_send")
        send_bw = ui.display_width(f"[ {send_label} ]")
        show_send = iw >= send_bw + 6
        input_w = max(4, iw - 2 - (send_bw + 1 if show_send else 0))
        text_lines, _cr, _cc = ui.wrap_input(buffer.text, buffer.cursor, input_w, max_lines=max_input_lines)
        input_h = max(1, min(max_input_lines, len(text_lines), max(1, ih - 3)))
        input_y = iy + ih - input_h
        vp_y = iy + 1
        vp_h = max(1, input_y - vp_y)
        if focused:
            self._chat_visible_est = vp_h
        # Viewport focus + wheel
        cv.add_hit(ix, vp_y, iw, vp_h, ("chat_focus", slot_idx))
        cv.add_hit(ix, vp_y, iw, vp_h, ("chat_scroll", slot_idx), wheel=True)
        content_w = max(4, iw - 1)
        if not slot.messages:
            # Empty state
            empty_title = t("chat_empty_title")
            compact = vp_h < 10
            show_title = vp_h >= 3
            hint_lines = (
                []
                if compact
                else ui.wrap_text(t("chat_empty_hint"), max(6, min(iw - 4, 54)))[:2]
            )
            header_rows = 1 if show_title else 0
            if hint_lines:
                header_rows += 1 + len(hint_lines) + 1
            suggestions = self.chat_prompt_candidates(slot_idx)[
                : min(
                    data.CHAT_SUGGESTIONS_PER_WINDOW,
                    max(0, vp_h - header_rows),
                )
            ]
            total = header_rows + len(suggestions)
            cur_y = vp_y + max(0, (vp_h - total) // 2)
            if show_title:
                cv.put_text(
                    ix + max(0, (iw - ui.display_width(empty_title)) // 2),
                    cur_y,
                    empty_title,
                    fg=theme.accent_text,
                    bg=theme.panel,
                    bold=True,
                    max_width=iw,
                )
                cur_y += 1
            if hint_lines:
                cur_y += 1
                for line in hint_lines:
                    if cur_y >= vp_y + vp_h:
                        break
                    cv.put_text(
                        ix + max(0, (iw - ui.display_width(line)) // 2),
                        cur_y,
                        line,
                        fg=theme.muted,
                        bg=theme.panel,
                        italic=True,
                        max_width=iw,
                    )
                    cur_y += 1
                cur_y += 1
            for suggestion in suggestions:
                if cur_y >= vp_y + vp_h:
                    break
                marker = "▸ " if self.glyphs.unicode else "> "
                text = ui.clip_text(
                    marker + suggestion.label(self.lang),
                    iw - 1,
                    ellipsis=self.glyphs.ellipsis,
                )
                cv.put_text(ix + 1, cur_y, text, fg=theme.info, bg=theme.panel, max_width=iw - 2)
                cv.add_hit(ix + 1, cur_y, iw - 2, 1, ("chat_suggest", slot_idx, suggestion.id))
                cur_y += 1
        else:
            spinner_token = self.spinner if any(m.partial for m in slot.messages) else ""
            lines = self._conversation_lines(slot, content_w, spinner_token)
            total = len(lines)
            max_top = max(0, total - vp_h)
            if slot.auto_scroll:
                slot.scroll_top = max_top
            slot.scroll_top = max(0, min(max_top, slot.scroll_top))
            visible = lines[slot.scroll_top : slot.scroll_top + vp_h]
            focus_key: str | None = None
            if focused:
                focus_keys = slot.all_block_keys()
                if focus_keys:
                    focus_key = focus_keys[self.chat_block_cursors.get(slot_idx, 0) % len(focus_keys)]
            for row in range(vp_h):
                yrow = vp_y + row
                if row < len(visible):
                    rline = visible[row]
                    bg = rline.bg or theme.panel
                    line_w = content_w
                    block_buttons: list[tuple[str, str]] = []
                    if rline.copy_text is not None and rline.action:
                        labels = [
                            ("chat_copy", t("chat_copy")),
                            ("chat_save", t("chat_save")),
                        ]
                        full_buttons = [
                            (action_name, f"[ {label} ]")
                            for action_name, label in labels
                        ]
                        compact_buttons = list(labels)
                        full_w = sum(
                            ui.display_width(label) for _, label in full_buttons
                        ) + len(full_buttons) - 1
                        compact_w = sum(
                            ui.display_width(label) for _, label in compact_buttons
                        ) + len(compact_buttons) - 1
                        if content_w >= full_w + 4:
                            block_buttons = full_buttons
                        elif content_w >= compact_w + 4:
                            block_buttons = compact_buttons
                        elif content_w >= ui.display_width(f"[ {t('chat_save')} ]") + 4:
                            block_buttons = [("chat_save", f"[ {t('chat_save')} ]")]
                        elif content_w >= ui.display_width(t("chat_save")) + 4:
                            block_buttons = [("chat_save", t("chat_save"))]
                    buttons_w = (
                        sum(ui.display_width(label) for _, label in block_buttons)
                        + len(block_buttons) - 1
                        if block_buttons
                        else 0
                    )
                    if block_buttons:
                        line_w = max(1, content_w - buttons_w - 1)
                    block_focused = bool(rline.action and focus_key and rline.action == focus_key)
                    if block_focused:
                        bg = ui.mix_hex(bg, theme.info, 0.22)
                    cv.fill(ix, yrow, content_w, 1, bg=bg)
                    text_w = (
                        line_w - 1
                        if block_focused and line_w >= 8
                        else line_w
                    )
                    if rline.line:
                        cv.put_segments(ix, yrow, rline.line, max_width=text_w, default_bg=bg)
                    if block_focused and line_w >= 8:
                        cv.put_text(ix + line_w - 1, yrow, "▸" if self.glyphs.unicode else ">", fg=theme.info, bg=bg, bold=True, max_width=1)
                    if rline.action:
                        cv.add_hit(ix, yrow, line_w, 1, ("chat_toggle", slot_idx, rline.action))
                    button_x = ix + content_w
                    for action_name, button_label in reversed(block_buttons):
                        button_w = ui.display_width(button_label)
                        button_x -= button_w
                        cv.put_text(
                            button_x,
                            yrow,
                            button_label,
                            fg=theme.info,
                            bg=bg,
                            bold=True,
                            max_width=button_w,
                        )
                        cv.add_hit(
                            button_x,
                            yrow,
                            button_w,
                            1,
                            (action_name, slot_idx, rline.action or ""),
                        )
                        button_x -= 1
                else:
                    cv.fill(ix, yrow, content_w, 1, bg=theme.panel)
            self._scrollbar(
                cv,
                ix + iw - 1,
                vp_y,
                vp_h,
                total=total,
                visible=vp_h,
                top=slot.scroll_top,
                bg=theme.panel,
                target=f"chat:{slot_idx}",
            )
        # Input area
        input_bg = theme.panel_high if (focused and self.chat_editing) else theme.panel_alt
        cv.fill(ix, input_y, iw, input_h, bg=input_bg)
        cv.put_text(ix, input_y, "› " if self.glyphs.unicode else "> ", fg=theme.accent if (focused and self.chat_editing) else theme.muted, bg=input_bg, bold=True)
        if focused and self.chat_editing:
            placeholder = t("chat_placeholder", index=slot_idx + 1)
        else:
            placeholder = t("chat_placeholder_unfocused", index=slot_idx + 1)
        ui.draw_input_text(
            cv,
            ix + 2,
            input_y,
            input_w,
            buffer,
            placeholder=placeholder,
            bg=input_bg,
            focused=focused and self.chat_editing,
            max_lines=input_h,
        )
        cv.add_hit(ix, input_y, input_w + 2, input_h, ("chat_focus_input", slot_idx))
        if show_send:
            send_x = ix + iw - send_bw
            send_y = input_y + input_h - 1
            self._button(
                cv,
                send_x,
                send_y,
                send_label,
                ("chat_stop" if slot.streaming else "chat_send", slot_idx),
                primary=not slot.streaming,
                danger=slot.streaming,
                bg_override=input_bg,
                max_width=send_bw,
            )

    # ------------------------------------------------------------------
    # Modals
    # ------------------------------------------------------------------

    def draw_modal(self, cv: ui.Canvas) -> None:
        modal = self.modal
        if not modal:
            return
        theme = self.theme
        t = self.tr
        width, height = cv.width, cv.height
        # Dim the page behind the dialog without losing its layout context.
        for row in cv.grid:
            for cell in row:
                if cell.style.fg or cell.style.bg:
                    cell.style = cell.style.replace(
                        fg=ui.mix_hex(cell.style.fg, theme.bg, 0.62) if cell.style.fg else None,
                        bg=ui.mix_hex(cell.style.bg, theme.bg, 0.55) if cell.style.bg else None,
                    )
        cv.add_hit(0, 0, width, height, ("modal_block",))
        kind = modal.get("kind")
        if kind == "input":
            self._draw_modal_input(cv, modal)
        elif kind == "choice":
            self._draw_modal_choice(cv, modal)
        elif kind == "confirm":
            self._draw_modal_confirm(cv, modal)
        elif kind == "message":
            self._draw_modal_message(cv, modal)
        elif kind == "notes":
            self._draw_modal_notes(cv, modal)
        elif kind == "launch":
            self._draw_modal_launch(cv, modal)
        elif kind == "build":
            self._draw_modal_build(cv, modal)
        elif kind == "benchmark_results":
            self._draw_modal_benchmark_results(cv, modal)
        elif kind == "profile_guide":
            self._draw_modal_profile_guide(cv, modal)

    def _modal_frame(self, cv: ui.Canvas, w: int, h: int, title: str, *, border: str | None = None) -> tuple[int, int, int, int, int, int, int, int]:
        theme = self.theme
        width, height = cv.width, cv.height
        w = min(max(24, w), width - 4)
        h = min(max(5, h), height - 3)
        x = max(1, (width - w) // 2)
        y = max(1, (height - h) // 2)
        cv.card(
            x,
            y,
            w,
            h,
            title=title,
            bg=theme.panel_alt,
            border=border or theme.accent,
            glyphs=self.glyphs,
            shadow=True,
            title_style=ui.Style(fg=theme.accent_text, bg=theme.panel_alt, bold=True),
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        return x, y, w, h, ix, iy, iw, ih

    def _draw_modal_input(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, 68, 8, str(modal.get("title", "")))
        if iw < 8 or ih < 4:
            return
        cv.put_text(ix, iy, ui.clip_text(str(modal.get("label", "")), iw), fg=theme.accent_text, bg=theme.panel_alt, bold=True, max_width=iw)
        field_y = iy + 1
        step_cb = modal.get("step")
        arrow_w = 3
        arrow_gap = 1
        arrows_w = arrow_w * 2 + arrow_gap if step_cb else 0
        field_w = max(8, iw - (arrows_w + 1 if arrows_w else 0))
        cv.fill(ix, field_y, field_w, 1, bg=theme.panel_high)
        ui.draw_input_text(
            cv,
            ix + 1,
            field_y,
            max(4, field_w - 2),
            modal["buffer"],
            placeholder=str(modal.get("placeholder", "")),
            bg=theme.panel_high,
            focused=True,
            max_lines=1,
            placeholder_fg=theme.faint,
        )
        cv.add_hit(ix, field_y, iw, 1, ("modal_block",))
        if step_cb:
            right_x = ix + iw - arrow_w
            left_x = right_x - arrow_gap - arrow_w
            current_text = modal["buffer"].text
            can_down = step_cb(-1, current_text) is not None
            can_up = step_cb(1, current_text) is not None
            arrow_bg = theme.panel_alt
            down_fg = theme.accent_text if can_down else theme.faint
            up_fg = theme.accent_text if can_up else theme.faint
            cv.fill(left_x, field_y, arrow_w, 1, bg=arrow_bg)
            cv.put_text(left_x, field_y, " < ", fg=down_fg, bg=arrow_bg, bold=can_down, max_width=arrow_w)
            cv.fill(right_x, field_y, arrow_w, 1, bg=arrow_bg)
            cv.put_text(right_x, field_y, " > ", fg=up_fg, bg=arrow_bg, bold=can_up, max_width=arrow_w)
            if can_down:
                cv.add_hit(left_x, field_y, arrow_w, 1, ("modal_step", -1))
            if can_up:
                cv.add_hit(right_x, field_y, arrow_w, 1, ("modal_step", 1))
        error = modal.get("error") or ""
        if error:
            cv.put_text(ix, iy + 3, ui.clip_text(error, iw, ellipsis=self.glyphs.ellipsis), fg=theme.danger, bg=theme.panel_alt, bold=True, max_width=iw)
        else:
            hint = self.tr("modal_step_hint") if step_cb else self.tr("modal_hint_text")
            cv.put_text(ix, iy + 3, ui.clip_text(hint, iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel_alt, max_width=iw)
        row_y = iy + ih - 1
        cancel_label = self.tr("cancel")
        ok_label = self.tr("ok")
        ok_w = ui.display_width(f"[ {ok_label} ]")
        cancel_w = ui.display_width(f"[ {cancel_label} ]")
        ok_x = ix + iw - ok_w
        cancel_x = ok_x - cancel_w - 1
        self._button(cv, cancel_x, row_y, cancel_label, ("modal_cancel",), bg_override=theme.panel_alt, max_width=cancel_w)
        self._button(cv, ok_x, row_y, ok_label, ("modal_ok",), primary=True, max_width=ok_w, bg_override=theme.panel_alt)

    def _draw_modal_profile_guide(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        t = self.tr
        mode = modal.get("mode")
        items = list(modal.get("items", [])) if mode == "choice" else []
        if mode == "choice":
            frame_h = min(cv.height - 3, max(9, len(items) + 8))
        else:
            frame_h = min(cv.height - 3, 12)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, 78, frame_h, str(modal.get("title", "")))
        if iw < 8 or ih < 4:
            return
        row = iy
        progress = str(modal.get("progress", ""))
        if progress:
            cv.put_text(ix, row, ui.clip_text(progress, iw), fg=theme.muted, bg=theme.panel_alt, max_width=iw)
            row += 1
        if mode == "choice":
            subtitle = str(modal.get("subtitle", ""))
            if subtitle:
                cv.put_text(
                    ix,
                    row,
                    ui.clip_text(subtitle, iw, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text,
                    bg=theme.panel_alt,
                    bold=True,
                    max_width=iw,
                )
                row += 1
            note = str(modal.get("note", ""))
            if note:
                wrapped = ui.wrap_text(note, max(8, iw - 2))
                if wrapped:
                    cv.put_text(
                        ix,
                        row,
                        ui.clip_text(wrapped[0], iw, ellipsis=self.glyphs.ellipsis),
                        fg=theme.muted,
                        bg=theme.panel_alt,
                        max_width=iw,
                    )
                    row += 1
            buttons_y = iy + ih - 1
            hint_y = max(row, buttons_y - 1)
            items_y = row
            available = max(1, hint_y - items_y)
            visible = min(len(items), available) if items else 1
            if not items:
                cv.put_text(ix + 1, items_y, t("no_matches"), fg=theme.muted, bg=theme.panel_alt)
            selected = max(0, min(len(items) - 1, int(modal.get("selected", 0)))) if items else 0
            modal["selected"] = selected
            scroll = int(modal.get("scroll", 0))
            if selected < scroll:
                scroll = selected
            elif selected >= scroll + visible:
                scroll = selected - visible + 1
            scroll = max(0, min(max(0, len(items) - visible), scroll))
            modal["scroll"] = scroll
            for offset in range(visible):
                idx = scroll + offset
                if idx >= len(items):
                    break
                value, label, desc = items[idx]
                yrow = items_y + offset
                is_selected = idx == selected
                bg = theme.accent_tint if is_selected else theme.panel_alt
                cv.fill(ix, yrow, iw, 1, bg=bg)
                if is_selected:
                    cv.put_text(ix, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                number = f"{idx + 1}. "
                desc_w = ui.display_width(desc) if desc else 0
                show_desc = bool(desc) and iw >= 36 and desc_w + 12 < iw
                label_room = iw - 3 - (desc_w + 1 if show_desc else 0) - len(number)
                cv.put_text(
                    ix + 2,
                    yrow,
                    ui.clip_text(number + str(label), max(4, label_room), ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if is_selected else theme.ink,
                    bg=bg,
                    bold=is_selected,
                    max_width=max(4, label_room),
                )
                if show_desc:
                    cv.put_text(ix + iw - desc_w, yrow, desc, fg=theme.muted, bg=bg, max_width=desc_w)
                cv.add_hit(ix, yrow, iw, 1, ("modal_choice", idx))
            cv.put_text(
                ix,
                hint_y,
                ui.clip_text(t("modal_hint_choice"), iw, ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel_alt,
                max_width=iw,
            )
        else:
            label = str(modal.get("label", ""))
            cv.put_text(
                ix,
                row,
                ui.clip_text(label, iw, ellipsis=self.glyphs.ellipsis),
                fg=theme.accent_text,
                bg=theme.panel_alt,
                bold=True,
                max_width=iw,
            )
            row += 1
            field_y = row
            cv.fill(ix, field_y, iw, 1, bg=theme.panel_high)
            ui.draw_input_text(
                cv,
                ix + 1,
                field_y,
                max(4, iw - 2),
                modal["buffer"],
                placeholder=str(modal.get("placeholder", "")),
                bg=theme.panel_high,
                focused=True,
                max_lines=1,
                placeholder_fg=theme.faint,
            )
            cv.add_hit(ix, field_y, iw, 1, ("modal_block",))
            row += 1
            error = str(modal.get("error", ""))
            buttons_y = iy + ih - 1
            if error:
                cv.put_text(
                    ix,
                    row,
                    ui.clip_text(error, iw, ellipsis=self.glyphs.ellipsis),
                    fg=theme.danger,
                    bg=theme.panel_alt,
                    bold=True,
                    max_width=iw,
                )
                row += 1
            note = str(modal.get("note", ""))
            if note:
                for line in ui.wrap_text(note, max(8, iw - 2))[:3]:
                    if row >= buttons_y - 1:
                        break
                    cv.put_text(
                        ix,
                        row,
                        ui.clip_text(line, iw, ellipsis=self.glyphs.ellipsis),
                        fg=theme.muted,
                        bg=theme.panel_alt,
                        max_width=iw,
                    )
                    row += 1
            hint_y = max(row, buttons_y - 1)
            cv.put_text(
                ix,
                hint_y,
                ui.clip_text(t("modal_hint_text"), iw, ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel_alt,
                max_width=iw,
            )
        buttons_y = iy + ih - 1
        session = getattr(self, "_profile_guide_session", None) or {}
        if session.get("history"):
            back_label = t("profile_guide_back")
            self._button(
                cv,
                ix,
                buttons_y,
                back_label,
                ("profile_guide_back",),
                bg_override=theme.panel_alt,
                max_width=ui.display_width(f"[ {back_label} ]"),
            )
        cancel_label = t("cancel")
        next_label = (
            t("profile_guide_start")
            if modal.get("step") in {"retry", "retry_mode"}
            else t("profile_guide_next")
        )
        next_w = ui.display_width(f"[ {next_label} ]")
        cancel_w = ui.display_width(f"[ {cancel_label} ]")
        next_x = ix + iw - next_w
        cancel_x = next_x - cancel_w - 1
        self._button(
            cv,
            cancel_x,
            buttons_y,
            cancel_label,
            ("modal_cancel",),
            bg_override=theme.panel_alt,
            max_width=cancel_w,
        )
        self._button(
            cv,
            next_x,
            buttons_y,
            next_label,
            ("modal_ok",),
            primary=True,
            max_width=next_w,
            bg_override=theme.panel_alt,
        )

    def _draw_modal_choice(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        items = list(modal.get("items", []))
        max_visible = max(3, cv.height - 9)
        visible = min(len(items), max_visible) if items else 3
        visible = max(1, visible)
        modal["visible"] = visible
        h = visible + 5
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, 74, h, str(modal.get("title", "")))
        if iw < 8 or ih < 4:
            return
        subtitle = str(modal.get("subtitle", ""))
        cv.put_text(ix, iy, ui.clip_text(subtitle or self.tr("modal_hint_choice"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel_alt, max_width=iw)
        items_y = iy + 1
        if not items:
            cv.put_text(ix + 1, items_y, self.tr("no_matches"), fg=theme.muted, bg=theme.panel_alt)
        selected = max(0, min(len(items) - 1, int(modal.get("selected", 0)))) if items else 0
        modal["selected"] = selected
        scroll = int(modal.get("scroll", 0))
        if selected < scroll:
            scroll = selected
        elif selected >= scroll + visible:
            scroll = selected - visible + 1
        scroll = max(0, min(max(0, len(items) - visible), scroll))
        modal["scroll"] = scroll
        for row in range(visible):
            idx = scroll + row
            if idx >= len(items):
                break
            value, label, desc = items[idx]
            yrow = items_y + row
            is_selected = idx == selected
            bg = theme.accent_tint if is_selected else theme.panel_alt
            cv.fill(ix, yrow, iw, 1, bg=bg)
            if is_selected:
                cv.put_text(ix, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            desc_w = ui.display_width(desc) if desc else 0
            show_desc = bool(desc) and iw >= 34 and desc_w + 10 < iw
            label_w = iw - 3 - (desc_w + 1 if show_desc else 0)
            cv.put_text(ix + 2, yrow, ui.clip_text(str(label), max(4, label_w), ellipsis=self.glyphs.ellipsis), fg=theme.accent_text if is_selected else theme.ink, bg=bg, bold=is_selected, max_width=max(4, label_w))
            if show_desc:
                cv.put_text(ix + iw - desc_w, yrow, desc, fg=theme.muted, bg=bg, max_width=desc_w)
            cv.add_hit(ix, yrow, iw, 1, ("modal_choice", idx))
        hint_y = iy + visible + 1
        cv.put_text(ix, hint_y, ui.clip_text(self.tr("modal_hint_choice"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel_alt, max_width=iw)
        buttons_y = iy + ih - 1
        cancel_label = self.tr("cancel")
        ok_label = self.tr("select")
        ok_w = ui.display_width(f"[ {ok_label} ]")
        cancel_w = ui.display_width(f"[ {cancel_label} ]")
        ok_x = ix + iw - ok_w
        cancel_x = ok_x - cancel_w - 1
        self._button(cv, cancel_x, buttons_y, cancel_label, ("modal_cancel",), bg_override=theme.panel_alt, max_width=cancel_w)
        self._button(cv, ok_x, buttons_y, ok_label, ("modal_ok",), primary=True, max_width=ok_w, bg_override=theme.panel_alt)

    def _draw_modal_confirm(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        width, height = cv.width, cv.height
        frame_w = min(78, width - 8)
        checkbox_label = str(modal.get("checkbox_label", "") or "")
        has_checkbox = bool(checkbox_label)
        wrapped = ui.wrap_text(str(modal.get("body", "")), max(10, frame_w - 8))
        if not wrapped:
            wrapped = [""]
        max_body = max(1, height - (12 if has_checkbox else 10))
        body_lines = wrapped[:max_body]
        if len(wrapped) > len(body_lines):
            body_lines[-1] = body_lines[-1].rstrip() + ("…" if self.glyphs.unicode else "...")
        h = max(8, min(height - 4, len(body_lines) + (8 if has_checkbox else 6)))
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, frame_w, h, str(modal.get("title", "")), border=theme.danger if modal.get("danger") else theme.accent)
        if iw < 8 or ih < 4:
            return
        row_y = iy + ih - 1
        max_rows = max(1, ih - (4 if has_checkbox else 3))
        if len(body_lines) > max_rows:
            body_lines = body_lines[:max_rows]
            body_lines[-1] = body_lines[-1].rstrip() + ("…" if self.glyphs.unicode else "...")
        for idx, line in enumerate(body_lines):
            cv.put_text(ix + 1, iy + 1 + idx, ui.clip_text(line, iw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel_alt, max_width=iw - 2)
        if has_checkbox:
            check_y = row_y - 2
            if check_y > iy:
                checked = bool(modal.get("checkbox_checked"))
                marker = "[x]" if checked else "[ ]"
                hint = self.tr("modal_toggle_check_hint")
                hint_w = ui.display_width(hint) if hint else 0
                label = f"{marker} {checkbox_label}"
                show_hint = bool(hint_w) and iw >= 30
                label_w = max(4, iw - 2 - (hint_w + 1 if show_hint else 0))
                cv.put_text(
                    ix + 1,
                    check_y,
                    ui.clip_text(label, label_w, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if checked else theme.ink_soft,
                    bg=theme.panel_alt,
                    bold=checked,
                    max_width=label_w,
                )
                if show_hint:
                    cv.put_text(
                        ix + iw - hint_w,
                        check_y,
                        hint,
                        fg=theme.faint,
                        bg=theme.panel_alt,
                        max_width=hint_w,
                    )
                cv.add_hit(ix + 1, check_y, iw - 2, 1, ("modal_toggle_check",))
        confirm_label = str(modal.get("confirm_label", self.tr("confirm")))
        cancel_label = str(modal.get("cancel_label", self.tr("cancel")))
        confirm_w = ui.display_width(f"[ {confirm_label} ]")
        cancel_w = ui.display_width(f"[ {cancel_label} ]")
        confirm_x = ix + iw - confirm_w
        cancel_x = confirm_x - cancel_w - 1
        safe_select = bool(modal.get("default_cancel"))
        selected = int(modal.get("selected", 1)) if safe_select else 1
        self._button(
            cv,
            cancel_x,
            row_y,
            cancel_label,
            ("modal_cancel",),
            selected=safe_select and selected == 0,
            bg_override=theme.panel_alt,
            max_width=cancel_w,
        )
        self._button(
            cv,
            confirm_x,
            row_y,
            confirm_label,
            ("modal_ok",),
            primary=selected == 1,
            danger=bool(modal.get("danger")),
            selected=safe_select and selected == 1,
            max_width=confirm_w,
            bg_override=theme.panel_alt,
        )

    def _draw_modal_message(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        width, height = cv.width, cv.height
        frame_w = min(74, width - 8)
        wrapped: list[str] = []
        for raw in modal.get("lines", []):
            wrapped.extend(ui.wrap_text(str(raw), max(10, frame_w - 8)) or [""])
        max_lines = max(1, height - 12)
        if len(wrapped) > max_lines:
            wrapped = wrapped[: max_lines - 1] + [wrapped[-1][: max(4, frame_w - 10)] + ("…" if self.glyphs.unicode else "...")]
        buttons = list(modal.get("buttons", []))
        selected_idx = max(0, min(len(buttons) - 1, int(modal.get("selected", 0) or 0))) if buttons else 0
        h = max(7, len(wrapped) + 6)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, frame_w, h, str(modal.get("title", "")))
        if iw < 8 or ih < 4:
            return
        for idx, line in enumerate(wrapped[: max(1, ih - 3)]):
            cv.put_text(ix + 1, iy + 1 + idx, ui.clip_text(line, iw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel_alt, max_width=iw - 2)
        row_y = iy + ih - 1
        bx = ix + iw
        for idx in range(len(buttons) - 1, -1, -1):
            label, _callback = buttons[idx]
            label = str(label)
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            selected_btn = idx == selected_idx
            primary = selected_btn and len(buttons) > 1
            self._button(
                cv,
                bx,
                row_y,
                label,
                ("modal_button", idx),
                primary=primary,
                selected=selected_btn,
                bg_override=theme.panel_alt,
                max_width=bw,
            )
            bx -= 1

    def _draw_modal_notes(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        width, height = cv.width, cv.height
        frame_w = min(86, width - 8)
        wrapped: list[str] = []
        for raw in modal.get("lines", []):
            text = str(raw)
            if not text:
                wrapped.append("")
                continue
            wrapped.extend(ui.wrap_text(text, max(10, frame_w - 8)) or [""])
        wanted_body = min(max(1, height - 12), max(1, len(wrapped)))
        buttons = list(modal.get("buttons", []))
        selected_idx = max(0, min(len(buttons) - 1, int(modal.get("selected", 0) or 0))) if buttons else 0
        frame_h = min(height - 3, wanted_body + 5)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(
            cv,
            frame_w,
            frame_h,
            str(modal.get("title", "")),
            border=theme.accent,
        )
        if iw < 8 or ih < 4:
            return
        body_h = max(1, ih - 1)
        total = len(wrapped)
        max_scroll = max(0, total - body_h)
        scroll = max(0, min(max_scroll, int(modal.get("scroll", 0) or 0)))
        modal["scroll"] = scroll
        scrollable = total > body_h
        text_w = max(4, iw - 2 - (1 if scrollable else 0))
        for row in range(body_h):
            idx = scroll + row
            if idx >= total:
                break
            line = wrapped[idx]
            color = theme.ink_soft
            if line.startswith("http://") or line.startswith("https://"):
                color = theme.info
            elif row == 0 and idx == 0:
                color = theme.accent_text
            cv.put_text(
                ix + 1,
                iy + row,
                ui.clip_text(line, text_w, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel_alt,
                max_width=text_w,
            )
        if scrollable:
            self._scrollbar(
                cv,
                ix + iw - 1,
                iy,
                body_h,
                total=total,
                visible=body_h,
                top=scroll,
                bg=theme.panel_alt,
                target="notes",
            )
        row_y = iy + ih - 1
        bx = ix + iw
        buttons_w = 0
        for idx in range(len(buttons) - 1, -1, -1):
            label, _callback = buttons[idx]
            label = str(label)
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            buttons_w += bw + 1
            bx -= bw
            selected_btn = idx == selected_idx
            primary = selected_btn and len(buttons) > 1
            self._button(
                cv,
                bx,
                row_y,
                label,
                ("modal_button", idx),
                primary=primary,
                selected=selected_btn,
                bg_override=theme.panel_alt,
                max_width=bw,
            )
            bx -= 1
        hint = self.tr("modal_hint_notes")
        hint_w = max(0, iw - buttons_w - 2)
        if hint_w >= 12:
            cv.put_text(
                ix,
                row_y,
                ui.clip_text(hint, hint_w, ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel_alt,
                max_width=hint_w,
            )

    def _draw_modal_launch(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        t = self.tr
        snapshot = self.launch_snapshot()
        running = bool(snapshot.get("running"))
        done = bool(snapshot.get("done"))
        cancelling = bool(snapshot.get("cancelling"))
        cancelled = bool(snapshot.get("cancelled"))
        rc = snapshot.get("rc")
        if running:
            title = t("launch_cancelling") if cancelling else t("launch_modal_title")
            border = theme.warn if cancelling else theme.accent
        elif cancelled:
            title = t("launch_cancelled")
            border = theme.warn
        elif rc == 0:
            title = t("launch_modal_done")
            border = theme.ok
        else:
            title = t("launch_modal_failed")
            border = theme.danger
        width, height = cv.width, cv.height
        frame_w = min(96, width - 8)
        frame_h = min(30, height - 4)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, frame_w, frame_h, title, border=border)
        if iw < 8 or ih < 4:
            return
        elapsed = max(0.0, time.time() - float(snapshot.get("started") or time.time()))
        row_y = iy
        if running:
            status = (
                f"{self.spinner} {t('launch_cancelling')}  {elapsed:.0f}s"
                if cancelling
                else f"{self.spinner} {t('launch_modal_running')}  {elapsed:.0f}s"
            )
            status_color = theme.warn
            hint = t("launch_cancelling_status") if cancelling else t("starting_hint_cancel")
        elif cancelled:
            status = f"{'!' if self.glyphs.unicode else 'x'} {t('launch_cancelled')}"
            status_color = theme.warn
            hint = t("launch_cancelled_hint") if rc != 131 else t("launch_cancel_failed_hint")
        elif rc == 0:
            status = f"{'✓' if self.glyphs.unicode else '+'} {t('service_started')}"
            status_color = theme.ok
            hint = ""
        else:
            status = f"{'✖' if self.glyphs.unicode else 'x'} {t('service_start_failed')}"
            status_color = theme.danger
            hint = t("launch_failed_hint")
        cv.put_text(ix, row_y, ui.clip_text(status, iw, ellipsis=self.glyphs.ellipsis), fg=status_color, bg=theme.panel_alt, bold=True, max_width=iw)
        if hint:
            hw = ui.display_width(hint)
            if ui.display_width(status) + hw + 4 < iw:
                cv.put_text(ix + iw - hw, row_y, hint, fg=theme.muted, bg=theme.panel_alt, max_width=hw)
        log_y = iy + 1
        buttons_h = 1
        log_h = max(1, ih - 2)
        lines = snapshot.get("lines", [])
        total = len(lines)
        modal["log_total"] = total
        modal["log_visible"] = log_h
        max_top = max(0, total - log_h)
        if self.launch_log_top is None:
            top = max_top
        else:
            top = max(0, min(max_top, self.launch_log_top))
            if top >= max_top:
                self.launch_log_top = None
        scrollable = total > log_h
        text_w = max(8, iw - (1 if scrollable else 0))
        if not lines:
            cv.put_text(ix, log_y, ui.clip_text(t("launch_modal_running"), text_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel_alt, italic=True, max_width=text_w)
        else:
            visible = lines[top : top + log_h]
            for idx, line in enumerate(visible):
                lower = line.lower()
                if "error" in lower or "failed" in lower or line.startswith("✖"):
                    color = theme.danger
                elif "warn" in lower:
                    color = theme.warn
                elif line.startswith("$"):
                    color = theme.accent_text
                else:
                    color = theme.ink_soft
                cv.put_text(
                    ix,
                    log_y + idx,
                    ui.clip_text(line, text_w, ellipsis=self.glyphs.ellipsis),
                    fg=color,
                    bg=theme.panel_alt,
                    max_width=text_w,
                )
        cv.add_hit(ix, log_y, iw, log_h, ("launch_log_scroll",), wheel=True)
        if scrollable:
            self._scrollbar(
                cv,
                ix + iw - 1,
                log_y,
                log_h,
                total=total,
                visible=log_h,
                top=top,
                bg=theme.panel_alt,
                target="launch_log",
            )
        buttons_y = iy + ih - 1
        specs: list[tuple[str, object, bool, bool]] = []
        if running:
            if cancelling:
                specs = [(t("hide"), ("modal_close",), False, False)]
            else:
                specs = [
                    (t("launch_cancel"), ("launch_cancel",), True, True),
                    (t("hide"), ("modal_close",), False, False),
                ]
        elif cancelled:
            specs = [(t("close"), ("modal_close",), False, False)]
        elif rc == 0:
            specs = [
                (t("open_chat"), ("modal_launch_chat",), True, False),
                (t("close"), ("modal_close",), False, False),
            ]
        else:
            specs = [(t("close"), ("modal_close",), False, False)]
        bx = ix + iw
        for label, action, primary, danger in reversed(specs):
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            self._button(
                cv,
                bx,
                buttons_y,
                label,
                action,
                primary=primary,
                danger=danger,
                bg_override=theme.panel_alt,
                max_width=bw,
            )
            bx -= 1

    def _draw_modal_build(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        t = self.tr
        snapshot = self.build_snapshot()
        running = bool(snapshot.get("running"))
        cancelling = bool(snapshot.get("cancelling"))
        cancelled = bool(snapshot.get("cancelled"))
        rc = snapshot.get("rc")
        if running:
            title = t("build_cancelling") if cancelling else t("build_modal_title")
            border = theme.warn if cancelling else theme.accent
        elif cancelled:
            title = t("build_cancelled")
            border = theme.warn
        elif rc == 0:
            title = t("build_modal_done")
            border = theme.ok
        else:
            title = t("build_modal_failed")
            border = theme.danger
        width, height = cv.width, cv.height
        frame_w = min(96, width - 8)
        frame_h = min(30, height - 4)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, frame_w, frame_h, title, border=border)
        if iw < 8 or ih < 4:
            return
        elapsed = max(0.0, time.time() - float(snapshot.get("started") or time.time()))
        row_y = iy
        if running:
            status = (
                f"{self.spinner} {t('build_cancelling')}  {elapsed:.0f}s"
                if cancelling
                else f"{self.spinner} {t('build_modal_running')}  {elapsed:.0f}s"
            )
            status_color = theme.warn
            hint = t("build_cancelling_status") if cancelling else t("build_hint_cancel")
        elif cancelled:
            status = f"{'!' if self.glyphs.unicode else 'x'} {t('build_cancelled')}"
            status_color = theme.warn
            hint = t("build_cancelled_hint")
        elif rc == 0:
            status = f"{'✓' if self.glyphs.unicode else '+'} {t('build_modal_done')}"
            status_color = theme.ok
            hint = t("build_done_hint")
        else:
            status = f"{'✖' if self.glyphs.unicode else 'x'} {t('build_modal_failed')}"
            status_color = theme.danger
            hint = t("build_failed_hint")
        cv.put_text(ix, row_y, ui.clip_text(status, iw, ellipsis=self.glyphs.ellipsis), fg=status_color, bg=theme.panel_alt, bold=True, max_width=iw)
        if hint:
            hw = ui.display_width(hint)
            if ui.display_width(status) + hw + 4 < iw:
                cv.put_text(ix + iw - hw, row_y, hint, fg=theme.muted, bg=theme.panel_alt, max_width=hw)
        log_y = iy + 1
        log_h = max(1, ih - 2)
        lines = snapshot.get("lines", [])
        total = len(lines)
        modal["log_total"] = total
        modal["log_visible"] = log_h
        max_top = max(0, total - log_h)
        if self.build_log_top is None:
            top = max_top
        else:
            top = max(0, min(max_top, self.build_log_top))
            if top >= max_top:
                self.build_log_top = None
        scrollable = total > log_h
        text_w = max(8, iw - (1 if scrollable else 0))
        if not lines:
            cv.put_text(ix, log_y, ui.clip_text(t("build_modal_running"), text_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel_alt, italic=True, max_width=text_w)
        else:
            visible = lines[top : top + log_h]
            for idx, line in enumerate(visible):
                lower = line.lower()
                if "error" in lower or "failed" in lower or line.startswith("✖"):
                    color = theme.danger
                elif "warn" in lower:
                    color = theme.warn
                elif line.startswith("$"):
                    color = theme.accent_text
                else:
                    color = theme.ink_soft
                cv.put_text(
                    ix,
                    log_y + idx,
                    ui.clip_text(line, text_w, ellipsis=self.glyphs.ellipsis),
                    fg=color,
                    bg=theme.panel_alt,
                    max_width=text_w,
                )
        cv.add_hit(ix, log_y, iw, log_h, ("build_log_scroll",), wheel=True)
        if scrollable:
            self._scrollbar(
                cv,
                ix + iw - 1,
                log_y,
                log_h,
                total=total,
                visible=log_h,
                top=top,
                bg=theme.panel_alt,
                target="build_log",
            )
        buttons_y = iy + ih - 1
        specs: list[tuple[str, object, bool, bool]] = []
        if running:
            if cancelling:
                specs = [(t("hide"), ("modal_close",), False, False)]
            else:
                specs = [
                    (t("build_cancel"), ("build_cancel",), True, True),
                    (t("hide"), ("modal_close",), False, False),
                ]
        elif cancelled:
            specs = [(t("close"), ("modal_close",), False, False)]
        elif rc == 0:
            specs = [
                (t("build_start_service"), ("modal_build_start",), True, False),
                (t("close"), ("modal_close",), False, False),
            ]
        else:
            specs = [
                (t("build_retry"), ("build_retry",), True, False),
                (t("close"), ("modal_close",), False, False),
            ]
        bx = ix + iw
        for label, action, primary, danger in reversed(specs):
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            self._button(
                cv,
                bx,
                buttons_y,
                label,
                action,
                primary=primary,
                danger=danger,
                bg_override=theme.panel_alt,
                max_width=bw,
            )
            bx -= 1

    # ------------------------------------------------------------------
    # Instances page
    # ------------------------------------------------------------------

    def draw_instances(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        infos = self.instance_infos()
        active_id = self.active_instance_id
        active = next((item for item in infos if item["record"].id == active_id), None)
        if active is None and infos:
            active = infos[0]
            active_id = active["record"].id
        hero_h = 5 if h >= 16 else 4
        self._card(
            cv,
            x,
            y,
            w,
            hero_h,
            title=t("instances_title"),
            bg=theme.panel,
            border=theme.edge,
            accent_top=True,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, hero_h)
        if active is None:
            cv.put_text(ix, iy, ui.clip_text(t("instances_empty"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw)
            self._button_flow(cv, ix, iy + min(1, max(0, ih - 1)), iw, [(t("instances_new"), ("instance_new",), {"primary": True})])
            return
        if iw < 10 or ih < 1:
            return
        running = bool(active["running"] or active["launching"])
        if active["launching"]:
            status_text = t("instances_starting")
            status_color = theme.warn
        elif active["running"]:
            status_text = t("instances_running")
            status_color = theme.ok
        else:
            status_text = t("instances_stopped")
            status_color = theme.muted
        cv.fill(ix - 1, iy, iw + 2, 1, bg=theme.panel_alt)
        summary = f"◆ {active['name']}  :{active['port']}  ·  {active['model_name']}"
        status_w = ui.display_width(status_text)
        cv.put_text(
            ix,
            iy,
            ui.clip_text(summary, max(4, iw - status_w - 2), ellipsis=self.glyphs.ellipsis),
            fg=theme.accent_text,
            bg=theme.panel_alt,
            bold=True,
            max_width=max(4, iw - status_w - 2),
        )
        if iw >= status_w + 4:
            cv.put_text(ix + iw - status_w, iy, status_text, fg=status_color, bg=theme.panel_alt, bold=True, max_width=status_w)
        if ih >= 2:
            is_main = active["record"].is_main
            items: list[tuple[str, object | None, dict[str, Any]]] = [
                (t("instances_new"), ("instance_new",), {"primary": True}),
                (t("instances_rename"), ("instance_rename", active_id), {}),
                (t("instances_delete"), ("instance_delete", active_id), {"danger": True, "disabled": is_main}),
            ]
            if running:
                items.append((t("instances_stop"), ("instance_stop", active_id), {"disabled": bool(active["launching"])}))
                items.append((t("instances_restart"), ("instance_restart", active_id), {"disabled": bool(active["launching"])}))
            else:
                items.append((t("instances_start"), ("instance_start", active_id), {"primary": True}))
            items.append((t("instances_refresh"), ("instance_refresh",), {}))
            self._button_flow(cv, ix, iy + 1, iw, items)
            if ih >= 3:
                self._button_flow(
                    cv,
                    ix,
                    iy + 2,
                    iw,
                    [
                        (t("presets_load"), ("preset_load",), {}),
                        (t("presets_save"), ("preset_save",), {}),
                        (t("presets_import"), ("preset_import",), {}),
                    ],
                )
        body_y = y + hero_h + 1
        body_h = h - hero_h - 1
        if body_h < 4:
            return
        detail_x = x
        detail_y = body_y
        detail_w = w
        detail_h = body_h
        if detail_h < 3:
            return

        # Gateway / API detail
        api_h = min(max(6, body_h // 2 + 1), 9)
        if detail_h - api_h - 1 < 4:
            api_h = max(4, detail_h - 5)
        self._card(
            cv,
            detail_x,
            detail_y,
            detail_w,
            api_h,
            title=t("instances_gateway"),
            bg=theme.panel,
            border=theme.edge,
        )
        ax, ay, aw, ah = cv.content_rect(detail_x, detail_y, detail_w, api_h)
        if aw >= 8 and ah >= 1:
            state = active.get("state", {})
            api_local = active.get("api_local") or f"http://127.0.0.1:{active['port']}/v1"
            api_lan = active.get("api_lan") or "-"
            gpus = active.get("gpus") or []
            gpu_text = data.format_devices(gpus) if gpus else "-"
            pid = active.get("pid") if (active.get("running") or active.get("launching")) else "-"
            served = active.get("served_name") or active.get("model_name") or "-"
            api_lines: list[tuple[str, str]] = [
                (
                    f"{t('instances_served_name')}: {served}  ·  {t('instances_port')}: {active['port']}  ·  {t('instances_scope')}: {active.get('scope', 'local')}",
                    theme.ink_soft,
                ),
                (f"{t('instances_api_local')}: {api_local}", theme.info),
                (f"{t('instances_api_lan')}: {api_lan}", theme.info if active.get("api_lan") else theme.muted),
                (
                    f"{t('instances_health')}: {status_text}  ·  {t('instances_pid')}: {pid}  ·  {t('instances_gpus')}: {gpu_text}",
                    status_color,
                ),
                (f"{t('instances_openai')}: {api_local.rstrip('/')}/chat/completions", theme.muted),
            ]
            curl = t("instances_curl_hint", url=api_local.rstrip("/"), model=served)
            if curl:
                api_lines.extend((line, theme.faint) for line in ui.wrap_text(curl, max(10, aw)))
            reserve_buttons = 1 if ah >= 4 else 0
            rows_avail = max(0, ah - reserve_buttons)
            for idx, (line, color) in enumerate(api_lines[:rows_avail]):
                cv.put_text(
                    ax,
                    ay + idx,
                    ui.clip_text(line, aw, ellipsis=self.glyphs.ellipsis),
                    fg=color,
                    bg=theme.panel,
                    max_width=aw,
                )
            if reserve_buttons:
                self._button_flow(
                    cv,
                    ax,
                    ay + ah - 1,
                    aw,
                    [
                        (t("instances_open_chat"), ("instance_edit", "chat"), {}),
                        (t("instances_open_monitor"), ("instance_edit", "monitor"), {}),
                    ],
                )

        # Resource breakdown
        res_y = detail_y + api_h + 1
        res_h = detail_h - api_h - 1
        if res_h < 3:
            return
        self._card(
            cv,
            detail_x,
            res_y,
            detail_w,
            res_h,
            title=t("instances_resource_breakdown"),
            bg=theme.panel,
            border=theme.edge,
        )
        rx, ry, rw, rh = cv.content_rect(detail_x, res_y, detail_w, res_h)
        if rw < 8 or rh < 1:
            return
        bar_w = min(12, max(6, rw // 3))

        def draw_bar_row(row_y: int, text: str, fraction: float | None, color: str, *, bold: bool = False) -> None:
            if fraction is None:
                cv.put_text(
                    rx,
                    row_y,
                    ui.clip_text(text, rw, ellipsis=self.glyphs.ellipsis),
                    fg=color,
                    bg=theme.panel,
                    bold=bold,
                    max_width=rw,
                )
                return
            label_w = max(4, rw - bar_w - 1)
            cv.put_text(
                rx,
                row_y,
                ui.clip_text(text, label_w, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                bold=bold,
                max_width=label_w,
            )
            bar_color = theme.danger if fraction >= 0.92 else theme.warn if fraction >= 0.75 else theme.accent2
            self._meter(cv, rx + rw - bar_w, row_y, bar_w, fraction, bg=theme.panel, start=bar_color, end=theme.accent)

        state = active.get("state", {})
        known_gpus = {gpu.index: gpu for gpu in self.gpus}
        usage_rows: list[tuple[str, float | None, str, bool]] = []
        assigned_gpus = [int(idx) for idx in active.get("gpus", [])]
        # Only show the GPUs assigned to this instance; reserve rows for
        # CPU, memory, GPU budget, KV cache and disk staging.
        max_gpu_rows = max(1, rh - 5)
        shown_count = len(assigned_gpus)
        if shown_count > max_gpu_rows:
            shown_count = max(1, max_gpu_rows - 1)
        for gpu_index in assigned_gpus[:shown_count]:
            gpu = known_gpus.get(gpu_index)
            if gpu is None or gpu.memory_total <= 0:
                usage_rows.append((f"GPU{gpu_index} -", None, theme.muted, False))
                continue
            total = max(0, int(gpu.memory_total))
            used = max(0, int(gpu.memory_used))
            frac = (used / total) if total else None
            label = f"GPU{gpu.index} {used}/{total}M {gpu.utilization}%"
            usage_rows.append((label, frac, theme.ink_soft, False))
        if len(assigned_gpus) > shown_count:
            usage_rows.append((f"  +{len(assigned_gpus) - shown_count} GPU", None, theme.muted, False))
        if not assigned_gpus:
            usage_rows.append((f"{t('instances_gpus')}: -", None, theme.muted, False))
        running = bool(active.get("running") or active.get("launching"))
        if running:
            cpu_pct = float(active.get("cpu_pct") or 0.0)
            cpu_text = f"{t('instances_cpu')}: {cpu_pct:.1f}%"
            usage_rows.append((cpu_text, min(1.0, max(0.0, cpu_pct / 100.0)), theme.ink_soft, False))
            rss_mib = float(active.get("rss_mib") or 0.0)
            _host_used, host_total = data.host_memory_info()
            ram_frac = (rss_mib / host_total) if host_total > 0 else None
            usage_rows.append((f"{t('instances_rss')}: {rss_mib:.0f} MiB", ram_frac, theme.ink_soft, False))
        else:
            usage_rows.append((f"{t('instances_cpu')}: -", None, theme.muted, False))
            usage_rows.append((f"{t('instances_rss')}: -", None, theme.muted, False))
        selected_gpu_total = 0
        for gpu_index in assigned_gpus:
            gpu = known_gpus.get(gpu_index)
            if gpu is not None:
                selected_gpu_total += max(0, int(gpu.memory_total))
        try:
            gpu_util = float(state.get("GPU_UTIL") or 0.0)
        except (TypeError, ValueError):
            gpu_util = 0.0
        if selected_gpu_total > 0 and gpu_util > 0:
            budget_text = f"{int(selected_gpu_total * gpu_util)}/{selected_gpu_total} MiB"
        else:
            budget_text = "auto"
        usage_rows.append((f"{t('instances_vram')}: {budget_text}", None, theme.accent_text, False))
        kv_mib = state.get("KV_CACHE_MIB", "")
        kv_text = f"{kv_mib} MiB" if str(kv_mib).strip() else "auto"
        usage_rows.append((f"{t('instances_kv')}: {kv_text}", None, theme.accent_text, False))
        disk_raw = state.get("KV_DISK_CPU_BYTES", "")
        try:
            disk_bytes = int(float(disk_raw)) if str(disk_raw).strip() else 0
        except (TypeError, ValueError):
            disk_bytes = 0
        disk_text = data.format_bytes(disk_bytes) if disk_bytes > 0 else "-"
        usage_rows.append((f"{t('instances_disk_kv')}: {disk_text}", None, theme.muted, False))
        for row_idx, (text, frac, color, bold) in enumerate(usage_rows[:rh]):
            draw_bar_row(ry + row_idx, text, frac, color, bold=bold)

    # ------------------------------------------------------------------
    # JIT cache page
    # ------------------------------------------------------------------

    def draw_cache(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        entries = self._refresh_cache_entries(force=False)
        selected = self.selected_cache_entry()
        total_size = sum(entry.size_bytes for entry in entries)
        total_files = sum(entry.file_count for entry in entries)
        hero_h = 5 if h >= 16 else 4
        self._card(
            cv,
            x,
            y,
            w,
            hero_h,
            title=t("cache_title"),
            subtitle=t("cache_subtitle"),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, hero_h)
        if iw >= 10 and ih >= 1:
            summary = f"{len(entries)} bundles · {data.format_bytes(total_size)} · {total_files} files"
            if selected is not None:
                summary += f"  ·  ◆ {selected.short_sha}"
            cv.put_text(ix, iy, ui.clip_text(summary, iw, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=iw)
        if ih >= 2:
            has_entries = bool(entries)
            self._button_flow(
                cv,
                ix,
                iy + 1,
                iw,
                [
                    (t("cache_refresh"), ("cache_refresh",), {}),
                    (t("cache_reuse_short"), ("cache_reuse",), {"primary": True, "disabled": not has_entries or selected is None}),
                    (t("cache_bind_short"), ("cache_bind",), {"disabled": not has_entries}),
                    (t("cache_delete"), ("cache_delete",), {"danger": True, "disabled": not has_entries}),
                    (t("cache_clear"), ("cache_clear",), {"danger": True, "disabled": not has_entries}),
                ],
            )
        if ih >= 3 and not entries:
            cv.put_text(
                ix,
                iy + 2,
                ui.clip_text(t("cache_empty"), iw, ellipsis=self.glyphs.ellipsis),
                fg=theme.warn,
                bg=theme.panel,
                max_width=iw,
            )

        body_y = y + hero_h + 1
        body_h = h - hero_h - 1
        if body_h < 3:
            return
        if not entries:
            self._card(cv, x, body_y, w, body_h, title=t("cache_details"), bg=theme.panel, border=theme.edge)
            ex, ey, ew, eh = cv.content_rect(x, body_y, w, body_h)
            if ew >= 8 and eh >= 2:
                for idx, line in enumerate(ui.wrap_text(t("cache_hint"), max(10, ew))[:eh]):
                    cv.put_text(ex, ey + idx, line, fg=theme.muted, bg=theme.panel, max_width=ew)
            return
        split = w >= 66
        if split:
            list_w = max(26, min(40, w * 2 // 5))
            list_h = body_h
            detail_x = x + list_w + 1
            detail_y = body_y
            detail_w = w - list_w - 1
            detail_h = body_h
        else:
            list_w = w
            list_h = min(7, max(3, body_h // 2))
            detail_x = x
            detail_y = body_y + list_h + 1
            detail_w = w
            detail_h = body_h - list_h - 1
        self._card(
            cv,
            x,
            body_y,
            list_w,
            list_h,
            title=t("cache_list_title"),
            subtitle=str(len(entries)),
            bg=theme.panel,
            border=theme.edge,
        )
        lx, ly, lw, lh = cv.content_rect(x, body_y, list_w, list_h)
        if lw >= 8 and lh >= 1:
            row_h = 2 if lh >= len(entries) * 2 else 1
            visible = max(1, lh // row_h)
            selected_index = next((idx for idx, entry in enumerate(entries) if selected is not None and entry.sha == selected.sha), 0)
            start = getattr(self, "cache_list_start", 0)
            if selected_index < start:
                start = selected_index
            if selected_index >= start + visible:
                start = selected_index - visible + 1
            start = max(0, min(max(0, len(entries) - visible), start))
            self.cache_list_start = start
            has_scroll = len(entries) > visible
            text_w = lw - (1 if has_scroll else 0)
            for pos, entry in enumerate(entries[start : start + visible]):
                row_y = ly + pos * row_h
                is_selected = selected is not None and entry.sha == selected.sha and self.focus_pane == "content"
                row_bg = theme.accent_tint if is_selected else theme.panel_alt
                cv.fill(lx - 1, row_y, lw + 1, row_h, bg=row_bg)
                if is_selected:
                    cv.put_text(lx - 1, row_y, "▌" if self.glyphs.unicode else "|", fg=theme.info, bg=row_bg)
                size_text = data.format_bytes(entry.size_bytes)
                title = f"◆ {entry.short_sha}  {entry.label or entry.path.name}"
                size_w = ui.display_width(size_text)
                label_w = max(4, text_w - (size_w + 1 if text_w >= size_w + 8 else 0))
                cv.put_text(
                    lx,
                    row_y,
                    ui.clip_text(title, label_w, ellipsis=self.glyphs.ellipsis),
                    fg=theme.info if is_selected else theme.ink_soft,
                    bg=row_bg,
                    bold=is_selected,
                    max_width=label_w,
                )
                if text_w >= size_w + 8:
                    cv.put_text(lx + text_w - size_w, row_y, size_text, fg=theme.muted, bg=row_bg, max_width=size_w)
                if row_h >= 2:
                    comps = entry.components or {}
                    comp_text = " · ".join(f"{name}:{value}" for name, value in sorted(comps.items()) if value)
                    sub = comp_text or f"{entry.file_count} files"
                    if entry.config:
                        sub = f"{sub} · {entry.model_dir or entry.profile or 'bound'}"
                    cv.put_text(
                        lx,
                        row_y + 1,
                        ui.clip_text(f"  {sub}", text_w, ellipsis=self.glyphs.ellipsis),
                        fg=theme.faint if not is_selected else theme.muted,
                        bg=row_bg,
                        max_width=text_w,
                    )
                cv.add_hit(lx - 1, row_y, lw + 1, row_h, ("cache_row", entry.sha))
            cv.add_hit(lx, ly, lw, lh, ("cache_list_scroll",), wheel=True)
            if has_scroll:
                self._scrollbar(
                    cv,
                    lx + lw - 1,
                    ly,
                    lh,
                    total=len(entries),
                    visible=visible,
                    top=start,
                    bg=theme.panel,
                    target="cache_list",
                )

        if detail_h < 3:
            return
        if not split:
            detail_y = body_y + list_h + 1
        self._card(
            cv,
            detail_x,
            detail_y,
            detail_w,
            detail_h,
            title=t("cache_details"),
            bg=theme.panel,
            border=theme.edge,
        )
        dx, dy, dw, dh = cv.content_rect(detail_x, detail_y, detail_w, detail_h)
        if dw < 8 or dh < 1 or selected is None:
            return
        lines: list[tuple[str, str]] = [
            (f"{t('cache_sha')}: {selected.sha}", theme.ink_soft),
            (f"{t('cache_size')}: {data.format_bytes(selected.size_bytes)}  ·  {t('cache_files')}: {selected.file_count}", theme.ink_soft),
        ]
        if selected.updated_at:
            try:
                updated = time.strftime("%Y-%m-%d %H:%M", time.localtime(selected.updated_at))
            except (OSError, ValueError):
                updated = "-"
            lines.append((f"{t('instances_status')}: {updated}", theme.muted))
        path_wrapped = ui.wrap_text(f"{t('cache_path')}: {selected.path}", max(10, dw))
        lines.extend((line, theme.muted) for line in path_wrapped[:3])
        comps = selected.components or {}
        comp_text = " · ".join(f"{name}:{value}" for name, value in sorted(comps.items()) if value) or "-"
        lines.extend((line, theme.muted) for line in ui.wrap_text(f"{t('cache_components')}: {comp_text}", max(10, dw))[:2])
        lines.append(("", theme.ink_soft))
        lines.append((t("cache_config"), theme.accent_text))
        if selected.config:
            values = selected.config.get("values", {}) if isinstance(selected.config, dict) else {}
            model_dir = selected.model_dir or str(selected.config.get("model_dir") or "")
            profile = selected.profile or str(selected.config.get("profile") or "")
            model = Path(model_dir).name if model_dir else "-"
            lines.append((f"  {t('instances_model')}: {model}", theme.ink_soft))
            lines.append((f"  {t('instances_profile')}: {profile or '-'}", theme.ink_soft))
            detail_parts: list[str] = []
            if values.get("MODE"):
                detail_parts.append(f"MODE {values['MODE']}")
            if values.get("GPU_DEVICES"):
                detail_parts.append(f"GPU {values['GPU_DEVICES']}")
            if values.get("PORT"):
                detail_parts.append(f"PORT {values['PORT']}")
            if values.get("QUANTIZATION"):
                detail_parts.append(str(values["QUANTIZATION"]))
            if detail_parts:
                lines.append(("  " + "  ·  ".join(detail_parts), theme.muted))
            if values.get("OPTIMIZATION_LEVEL"):
                lines.append((f"  O{values['OPTIMIZATION_LEVEL']}", theme.muted))
            lines.append((f"  {t('cache_auto_bound') if values else ''}", theme.faint))
        else:
            lines.extend((line, theme.warn) for line in ui.wrap_text(f"⚠ {t('cache_no_config')}", max(10, dw))[:3])
        hints = ui.wrap_text(t("cache_reuse_hint"), max(10, dw)) + ui.wrap_text(t("cache_bind_hint"), max(10, dw))
        reserve_buttons = 1 if dh >= 5 else 0
        rows_avail = max(0, dh - reserve_buttons)
        base_used = min(len(lines), rows_avail)
        for idx, (line, color) in enumerate(lines[:base_used]):
            cv.put_text(dx, dy + idx, ui.clip_text(line, dw, ellipsis=self.glyphs.ellipsis), fg=color, bg=theme.panel, max_width=dw)
        remaining = rows_avail - base_used
        if remaining > 0:
            for idx, line in enumerate(hints[:remaining]):
                cv.put_text(
                    dx,
                    dy + base_used + idx,
                    ui.clip_text(line, dw, ellipsis=self.glyphs.ellipsis),
                    fg=theme.faint,
                    bg=theme.panel,
                    max_width=dw,
                )
        if reserve_buttons:
            self._button_flow(
                cv,
                dx,
                dy + dh - 1,
                dw,
                [
                    (t("cache_reuse_short"), ("cache_reuse",), {"primary": True}),
                    (t("cache_bind_short"), ("cache_bind",), {}),
                    (t("cache_delete"), ("cache_delete",), {"danger": True}),
                ],
            )

    # ------------------------------------------------------------------
    # Runtime update page
    # ------------------------------------------------------------------

    def draw_update(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        snap = self.update_manager.snapshot()
        running = bool(snap.get("running"))
        checking = bool(snap.get("checking"))
        busy = running or checking
        channel = data.normalize_update_channel(
            snap.get("channel") or self.update_manager.channel
        )
        hero_h = 10 if h >= 24 else 8
        self._card(
            cv,
            x,
            y,
            w,
            hero_h,
            title=t("update_title"),
            subtitle=t("update_subtitle"),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        ix, iy, iw, ih = cv.content_rect(x, y, w, hero_h)
        if iw < 10 or ih < 1:
            return
        error = str(snap.get("error") or "")
        local_v = str(snap.get("local_version") or "-")
        remote_v = str(snap.get("remote_version") or "-")
        checked_at = float(snap.get("checked_at") or 0.0)
        if checking:
            status_text = t("update_checking")
            status_color = theme.warn
        elif error:
            status_text = t("update_blocked")
            status_color = theme.danger
        elif running:
            status_text = t("update_started")
            status_color = theme.warn
        elif snap.get("available"):
            status_text = t("update_available")
            status_color = theme.warn
        elif checked_at:
            status_text = t("update_up_to_date")
            status_color = theme.ok
        else:
            status_text = "-"
            status_color = theme.muted
        status_w = ui.display_width(status_text)
        version_line = f"{t('update_local')}: {local_v}  ·  {t('update_remote')}: {remote_v}"
        cv.put_text(
            ix,
            iy,
            ui.clip_text(version_line, max(4, iw - status_w - 2), ellipsis=self.glyphs.ellipsis),
            fg=theme.ink_soft,
            bg=theme.panel,
            max_width=max(4, iw - status_w - 2),
        )
        if iw >= status_w + 4:
            cv.put_text(ix + iw - status_w, iy, status_text, fg=status_color, bg=theme.panel, bold=True, max_width=status_w)
        mode = str(snap.get("mode") or "-")
        if mode == "git":
            git_line = f"{t('update_mode_git')}  ·  {t('update_git_branch')}: {snap.get('branch') or '-'}  ·  {t('update_git_commit')}: {snap.get('commit') or '-'}"
        else:
            git_line = f"{t('update_mode_archive')}  ·  {snap.get('root') or self.root}"
        state_bits: list[str] = [f"{t('update_channel')}: {self.update_channel_label(snap)}"]
        if snap.get("dirty"):
            state_bits.append(f"{t('update_git_dirty')}: {t('update_yes')}")
        if snap.get("upstream"):
            state_bits.append(f"{t('update_git_upstream')}: {snap.get('upstream')}")
        if snap.get("git_behind") is not None:
            state_bits.append(f"{t('update_git_behind')}: {snap.get('git_behind')}")
        if snap.get("can_update") and not error:
            state_bits.append(f"{t('update_status')}: {t('update_run')}")

        extra_lines: list[tuple[str, str]] = [(git_line, theme.muted)]
        if error:
            extra_lines.append((f"{t('update_error', error=error)}", theme.danger))
        if state_bits:
            extra_lines.append(("  ·  ".join(state_bits), theme.warn if snap.get("dirty") else theme.muted))
        if running:
            elapsed = max(0.0, time.time() - float(snap.get("started") or time.time()))
            extra_lines.append((f"{self.spinner} {t('update_started')}  {elapsed:.0f}s", theme.warn))
        elif checking:
            extra_lines.append((f"{self.spinner} {t('update_checking')}", theme.warn))
        else:
            extra_lines.append((t("update_hint"), theme.faint))
        # Reserve rows: summary, extra lines, and two button rows at the bottom.
        extra_rows = max(0, ih - 3)
        for idx, (line, color) in enumerate(extra_lines[:extra_rows]):
            cv.put_text(
                ix,
                iy + 1 + idx,
                ui.clip_text(line, iw, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                max_width=iw,
            )
        script_ok = self.update_manager.script.is_file()
        self._button_flow(
            cv,
            ix,
            iy + ih - 2,
            iw,
            [
                (t("update_check"), ("update_check",), {"disabled": busy or not script_ok}),
                (
                    t("update_channel_stable"),
                    ("update_channel_stable",),
                    {"selected": channel == "stable", "disabled": busy or not script_ok},
                ),
                (
                    t("update_channel_dev"),
                    ("update_channel_dev",),
                    {"selected": channel == "dev", "disabled": busy or not script_ok},
                ),
                (t("update_run"), ("update_run", 0), {"primary": True, "disabled": busy or not script_ok}),
                (t("update_run_build"), ("update_run", 1), {"disabled": busy or not script_ok}),
            ],
        )
        self._button_flow(
            cv,
            ix,
            iy + ih - 1,
            iw,
            [
                (t("update_auto_on" if self.ui_state.update_auto_check else "update_auto_off"), ("update_toggle_auto_check",), {}),
                (t("update_notes_button"), ("update_notes",), {}),
                (t("update_rebuild"), ("update_rebuild",), {"disabled": busy or not script_ok}),
            ],
        )

        log_y = y + hero_h + 1
        log_h = h - hero_h - 1
        if log_h < 3:
            return
        self._card(
            cv,
            x,
            log_y,
            w,
            log_h,
            title=t("update_log"),
            subtitle=snap.get("rc") is not None and not running and f"rc={snap.get('rc')}" or "",
            bg=theme.panel,
            border=theme.edge,
        )
        lx, ly, lw, lh = cv.content_rect(x, log_y, w, log_h)
        if lw < 8 or lh < 1:
            return
        raw_lines = list(snap.get("lines") or [])
        display_lines: list[str] = []
        for raw in raw_lines[-300:]:
            wrapped = ui.wrap_text(str(raw), max(10, lw - 1)) or [""]
            display_lines.extend(wrapped)
        if not display_lines:
            empty_text = t("update_checking") if checking else t("update_no_log")
            cv.put_text(
                lx,
                ly,
                ui.clip_text(empty_text, lw, ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel,
                italic=True,
                max_width=lw,
            )
            cv.add_hit(lx, ly, lw, lh, ("update_log_scroll",), wheel=True)
            return
        max_scroll = max(0, len(display_lines) - lh)
        self.update_scroll = max(0, min(max_scroll, int(getattr(self, "update_scroll", 0) or 0)))
        start = max(0, len(display_lines) - lh - self.update_scroll)
        visible = display_lines[start : start + lh]
        for idx, line in enumerate(visible):
            lower = line.lower()
            if "error" in lower or "failed" in lower or line.startswith("✖"):
                color = theme.danger
            elif "warn" in lower:
                color = theme.warn
            elif line.startswith("$"):
                color = theme.accent_text
            elif "updated" in lower or "success" in lower or "done" in lower:
                color = theme.ok
            else:
                color = theme.ink_soft
            cv.put_text(
                lx,
                ly + idx,
                ui.clip_text(line, lw - 1 if max_scroll else lw, ellipsis=self.glyphs.ellipsis),
                fg=color,
                bg=theme.panel,
                max_width=lw - 1 if max_scroll else lw,
            )
        cv.add_hit(lx, ly, lw, lh, ("update_log_scroll",), wheel=True)
        if max_scroll:
            self._scrollbar(
                cv,
                lx + lw - 1,
                ly,
                lh,
                total=len(display_lines),
                visible=lh,
                top=start,
                bg=theme.panel,
                target="update_log",
            )

    # ------------------------------------------------------------------
    # Benchmark workspace
    # ------------------------------------------------------------------

    def _benchmark_service_line(self) -> tuple[bool, str, str]:
        theme = self.theme
        t = self.tr
        route = self.chat_route() if hasattr(self, "chat_route") else None
        if route is None or not (getattr(route, "port", None) or getattr(route, "api_root", None)):
            return False, t("benchmark_service_stopped"), theme.warn
        status_label, _status_color = self.route_status_label(route)
        endpoint = getattr(route, "api_root", None) or f"http://127.0.0.1:{getattr(route, 'port', 8000)}"
        model = self.chat_service_model(route)
        if not getattr(route, "api_root", None) and getattr(route, "port", None):
            endpoint = f"http://127.0.0.1:{route.port}"
        text = t("benchmark_service_ready", status=status_label, model=model, endpoint=endpoint)
        color = theme.ok if status_label in {"live", "stats-off"} else theme.info
        return True, text, color

    def draw_benchmark(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        snapshot = self.benchmark_snapshot() if hasattr(self, "benchmark_snapshot") else None
        running = bool(snapshot and snapshot.get("running"))
        done = bool(snapshot and snapshot.get("done"))
        rows = list(snapshot.get("rows") or []) if snapshot else []
        long_rows = list(snapshot.get("long") or []) if snapshot else []
        concurrency = (
            self.benchmark_concurrency_value()
            if hasattr(self, "benchmark_concurrency_value")
            else int((snapshot or {}).get("concurrency") or 2)
        )
        concurrency_supported = (
            self.benchmark_concurrent_supported()
            if hasattr(self, "benchmark_concurrent_supported")
            else int((snapshot or {}).get("max_num_seqs") or data.BENCHMARK_CONCURRENCY_MIN)
            >= data.BENCHMARK_CONCURRENCY_MIN
        )
        max_concurrency = (
            self.benchmark_max_concurrency()
            if hasattr(self, "benchmark_max_concurrency")
            else int((snapshot or {}).get("max_concurrency") or data.BENCHMARK_CONCURRENCY_MAX)
        )
        max_seqs = (
            self.benchmark_max_num_seqs()
            if hasattr(self, "benchmark_max_num_seqs")
            else int((snapshot or {}).get("max_num_seqs") or 1)
        )
        capability = (
            self.benchmark_thinking_capability()
            if hasattr(self, "benchmark_thinking_capability")
            else data.benchmark_thinking_capability(
                self.config.effective_family(),
                f"{self.config.get('SERVED_NAME', '')} {self.config.get('MODEL_DIR', '')}",
            )
        )
        thinking = (
            self.benchmark_thinking_value()
            if hasattr(self, "benchmark_thinking_value")
            else str(capability.get("default") or "off")
        )
        temperature = (
            self.benchmark_temperature_value()
            if hasattr(self, "benchmark_temperature_value")
            else data.BENCHMARK_TEMPERATURE_MIN
        )
        if running and snapshot:
            thinking = str(snapshot.get("thinking") or thinking)
            temperature = snapshot.get("temperature", temperature)
            concurrency = int(snapshot.get("concurrency") or concurrency)
        thinking_options = tuple(capability.get("options") or ())
        thinking_control_label = data.benchmark_thinking_control_label(self.lang, thinking)
        temperature_text = data.format_benchmark_temperature(temperature)
        has_route, service_text, service_color = self._benchmark_service_line()
        has_any_result = any(
            row.get("status") in {"ok", "failed", "cancelled"} for row in rows
        ) or any(
            row.get("status") in {"ok", "failed", "cancelled"} for row in long_rows
        )

        hero_h = 4 if h >= 20 else 3
        if h >= 30:
            plan_h = 15
        elif h >= 24:
            plan_h = 14
        else:
            plan_h = max(8, min(14, h - hero_h - 4))
        progress_h = max(4, h - hero_h - plan_h)
        if hero_h + plan_h + progress_h > h:
            plan_h = max(4, h - hero_h - progress_h)
        if hero_h + plan_h + progress_h < h:
            progress_h = max(4, h - hero_h - plan_h)

        self._card(
            cv,
            x,
            y,
            w,
            hero_h,
            title=t("benchmark_title"),
            subtitle=t("benchmark_subtitle"),
            bg=theme.panel,
            border=theme.accent if self.focus_pane == "content" else theme.edge,
            accent_top=True,
        )
        hx, hy, hw, hh = cv.content_rect(x, y, w, hero_h)
        if hw >= 8 and hh >= 1:
            dot = self.glyphs.bullet if self.glyphs.unicode else "*"
            cv.put_text(hx, hy, f"{dot} ", fg=service_color, bg=theme.panel)
            cv.put_text(
                hx + 2,
                hy,
                ui.clip_text(service_text, max(4, hw - 2), ellipsis=self.glyphs.ellipsis),
                fg=service_color,
                bg=theme.panel,
                bold=True,
                max_width=max(4, hw - 2),
            )
            if hh >= 2:
                route = self.chat_route() if hasattr(self, "chat_route") else None
                profile = (
                    (getattr(route, "profile", "") if route is not None else "")
                    or self.config.profile
                )
                if profile:
                    cv.put_text(
                        hx,
                        hy + 1,
                        ui.clip_text(
                            t("benchmark_profile_line", profile=profile),
                            hw,
                            ellipsis=self.glyphs.ellipsis,
                        ),
                        fg=theme.muted,
                        bg=theme.panel,
                        max_width=hw,
                    )

        plan_y = y + hero_h
        self._card(
            cv,
            x,
            plan_y,
            w,
            plan_h,
            title=t("benchmark_setup_title"),
            bg=theme.panel,
            border=theme.edge,
        )
        px, py, pw, ph = cv.content_rect(x, plan_y, w, plan_h)
        if pw >= 8 and ph >= 1:
            selected_groups = set(
                self.benchmark_selected_groups()
                if hasattr(self, "benchmark_selected_groups")
                else data.BENCHMARK_DEFAULT_SCOPES
            )
            context_value = 0
            if hasattr(self, "benchmark_context_limit"):
                context_value = self.benchmark_context_limit()
            if context_value <= 0 and snapshot:
                try:
                    context_value = int(snapshot.get("context_length") or 0)
                except (TypeError, ValueError):
                    context_value = 0
            context_label = (
                data.format_benchmark_token_count(context_value)
                if context_value > 0
                else t("benchmark_context_limit_unknown")
            )
            group_rows = [
                (
                    "standard",
                    t("benchmark_group_standard"),
                    t("benchmark_group_standard_desc"),
                ),
                (
                    "concurrent",
                    t("benchmark_group_concurrent"),
                    (
                        t("benchmark_group_concurrent_desc")
                        if concurrency_supported
                        else t(
                            "benchmark_group_concurrent_desc_disabled",
                            max_seqs=max_seqs,
                        )
                    ),
                ),
                (
                    "real",
                    t("benchmark_group_real"),
                    t("benchmark_group_real_desc"),
                ),
                (
                    "long",
                    t("benchmark_group_long"),
                    t("benchmark_group_long_desc", context=context_label),
                ),
            ]
            row_y = py
            if row_y < py + ph and ph >= 8:
                cv.put_text(
                    px,
                    row_y,
                    t("benchmark_test_sets_label"),
                    fg=theme.faint,
                    bg=theme.panel,
                    bold=True,
                )
                row_y += 1
            show_desc = ph >= 11
            for group, title, desc in group_rows:
                if row_y >= py + ph:
                    break
                checked = group in selected_groups
                box = "[x]" if checked else "[ ]"
                cv.put_text(
                    px,
                    row_y,
                    box,
                    fg=theme.ok if checked else theme.muted,
                    bg=theme.panel,
                    bold=True,
                )
                cv.put_text(
                    px + 4,
                    row_y,
                    ui.clip_text(title, max(4, pw - 4), ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if checked else theme.ink_soft,
                    bg=theme.panel,
                    bold=checked,
                    max_width=max(4, pw - 4),
                )
                cv.add_hit(px, row_y, pw, 1, ("bench_toggle", group))
                row_y += 1
                if show_desc and row_y < py + ph:
                    cv.put_text(
                        px + 4,
                        row_y,
                        ui.clip_text(desc, max(4, pw - 4), ellipsis=self.glyphs.ellipsis),
                        fg=theme.muted,
                        bg=theme.panel,
                        max_width=max(4, pw - 4),
                    )
                    row_y += 1

            def _draw_setting_group(
                cx: int,
                row: int,
                label: str,
                minus_action: tuple[Any, ...],
                plus_action: tuple[Any, ...],
                minus_disabled: bool,
                plus_disabled: bool,
            ) -> int:
                label = f" {label} "
                group_w = 3 + ui.display_width(label) + 3
                avail = px + pw - cx
                if group_w > avail:
                    max_label = avail - 6
                    if max_label < 4:
                        return cx
                    clipped = ui.clip_text(
                        label.strip(),
                        max_label,
                        ellipsis=self.glyphs.ellipsis,
                    )
                    label = f" {clipped} "
                    label_w = ui.display_width(label)
                else:
                    label_w = ui.display_width(label)

                def _compact_button(
                    button_x: int,
                    glyph: str,
                    action: tuple[Any, ...],
                    disabled: bool,
                ) -> int:
                    text = f"[{glyph}]"
                    fg = theme.faint if disabled else theme.ink
                    bg = theme.panel_alt
                    cv.fill(button_x, row, 3, 1, bg=bg)
                    cv.put_text(
                        button_x,
                        row,
                        text,
                        fg=fg,
                        bg=bg,
                        bold=not disabled,
                        max_width=3,
                    )
                    if not disabled:
                        cv.add_hit(button_x, row, 3, 1, action)
                    return 3

                cx += _compact_button(cx, "-", minus_action, minus_disabled)
                cv.put_text(
                    cx,
                    row,
                    ui.clip_text(label, max(2, label_w), ellipsis=self.glyphs.ellipsis),
                    fg=theme.ink_soft,
                    bg=theme.panel,
                    max_width=max(2, label_w),
                )
                cx += label_w
                cx += _compact_button(cx, "+", plus_action, plus_disabled)
                return cx

            def _place_button(
                cx: int,
                row: int,
                label: str,
                action: tuple[Any, ...],
                **options: Any,
            ) -> tuple[int, int, bool]:
                width = ui.display_width(f"[ {label} ]")
                if cx > px and cx + width > px + pw:
                    row += 1
                    cx = px
                if row >= py + ph:
                    return cx, row, False
                next_x = cx + self._button(cv, cx, row, label, action, **options)
                if next_x + 2 <= px + pw:
                    next_x += 2
                return next_x, row, True

            start_disabled = (
                running
                or not has_route
                or not selected_groups
                or (
                    selected_groups == {"concurrent"}
                    and not concurrency_supported
                )
            )
            setting_groups = [
                (
                    f"{t('benchmark_thinking_label')}: {thinking_control_label}",
                    ("bench_thinking", -1),
                    ("bench_thinking", 1),
                    running or len(thinking_options) <= 1,
                    running or len(thinking_options) <= 1,
                ),
                (
                    f"{t('benchmark_temperature_label')}: {temperature_text}",
                    ("bench_temperature", -1),
                    ("bench_temperature", 1),
                    running or temperature <= data.BENCHMARK_TEMPERATURE_MIN,
                    running or temperature >= data.BENCHMARK_TEMPERATURE_MAX,
                ),
            ]
            if concurrency_supported:
                setting_groups.append(
                    (
                        f"{t('benchmark_concurrency_label')}: {concurrency}",
                        ("bench_concurrency", -1),
                        ("bench_concurrency", 1),
                        running or concurrency <= data.BENCHMARK_CONCURRENCY_MIN,
                        running or concurrency >= max_concurrency,
                    )
                )
            control_row = row_y
            cx = px
            cx, control_row, placed = _place_button(
                cx,
                control_row,
                t("benchmark_start"),
                ("bench_start",),
                primary=True,
                disabled=start_disabled,
            )
            if placed:
                for group in setting_groups:
                    group_w = 3 + ui.display_width(f" {group[0]} ") + 3
                    if cx > px and cx + group_w > px + pw:
                        control_row += 1
                        cx = px
                    if control_row >= py + ph:
                        break
                    cx = _draw_setting_group(cx, control_row, *group)
                    if cx + 2 <= px + pw:
                        cx += 2
            row_y = control_row + 1
            if row_y < py + ph:
                cx = px
                for label, action, options in (
                    (t("benchmark_results"), ("bench_show_results",), {"disabled": not has_any_result}),
                    (t("benchmark_cancel"), ("bench_cancel",), {"danger": True, "disabled": not running}),
                ):
                    cx, row_y, _placed = _place_button(cx, row_y, label, action, **options)

        progress_y = plan_y + plan_h
        border = theme.accent if self.focus_pane == "content" else theme.edge
        self._card(
            cv,
            x,
            progress_y,
            w,
            progress_h,
            title=t("benchmark_progress_title"),
            bg=theme.panel,
            border=border,
        )
        gx, gy, gw, gh = cv.content_rect(x, progress_y, w, progress_h)
        if gw < 8 or gh < 1:
            return
        if snapshot is None:
            lines = [t("benchmark_progress_idle")]
            if not has_route:
                lines.append(t("benchmark_progress_no_service"))
            rendered: list[str] = []
            for raw in lines:
                rendered.extend(ui.wrap_text(raw, gw) or [""])
            for idx, line in enumerate(rendered[:gh]):
                cv.put_text(
                    gx,
                    gy + idx,
                    ui.clip_text(line, gw, ellipsis=self.glyphs.ellipsis),
                    fg=theme.muted if idx == 0 else theme.warn,
                    bg=theme.panel,
                    max_width=gw,
                )
            return
        if running:
            started = float(snapshot.get("started") or 0.0)
            elapsed = max(0.0, time.time() - started) if started else 0.0
            step = max(1, int(snapshot.get("step") or 1))
            total = max(step, int(snapshot.get("step_total") or 1))
            current = str(snapshot.get("current") or t("benchmark_progress_preparing"))
            status = t(
                "benchmark_progress_running",
                spinner=self.spinner,
                step=step,
                total=total,
                current=current,
                elapsed=elapsed,
            )
            cv.put_text(
                gx,
                gy,
                ui.clip_text(status, gw, ellipsis=self.glyphs.ellipsis),
                fg=theme.warn,
                bg=theme.panel,
                bold=True,
                max_width=gw,
            )
            if gh >= 2:
                completed = float(snapshot.get("completed") or max(0, step - 1))
                fraction = completed / max(1, total)
                self._meter(cv, gx, gy + 1, gw, fraction, bg=theme.panel)
            log_start = gy + 3 if gh >= 4 else gy + 2
            log_rows = max(0, gy + gh - log_start)
            if log_rows > 0:
                logs = list(snapshot.get("logs") or [])
                if not logs:
                    cv.put_text(
                        gx,
                        log_start,
                        ui.clip_text(t("benchmark_progress_waiting"), max(4, gw - 1), ellipsis=self.glyphs.ellipsis),
                        fg=theme.faint,
                        bg=theme.panel,
                        italic=True,
                        max_width=max(4, gw - 1),
                    )
                else:
                    for idx, line in enumerate(logs[-log_rows:]):
                        lower = line.lower()
                        if "error" in lower or "failed" in lower or "失败" in line:
                            color = theme.danger
                        elif "warn" in lower or "cancel" in lower or "取消" in line:
                            color = theme.warn
                        elif "done" in lower or "completed" in lower or "完成" in line:
                            color = theme.ok
                        else:
                            color = theme.ink_soft
                        cv.put_text(
                            gx,
                            log_start + idx,
                            ui.clip_text(line, gw, ellipsis=self.glyphs.ellipsis),
                            fg=color,
                            bg=theme.panel,
                            max_width=gw,
                        )
            return

        # Finished / idle with results.
        if any("selected" in row for row in rows) or any(
            "selected" in row for row in long_rows
        ):
            selected_rows = [row for row in rows if row.get("selected")]
            selected_long_rows = [
                row for row in long_rows if row.get("selected")
            ]
        else:
            selected_rows = [row for row in rows if row.get("status") != "skipped"]
            selected_long_rows = [
                row for row in long_rows if row.get("status") != "skipped"
            ]
        display_rows = [
            row
            for row in rows
            if row.get("selected") or row.get("status") != "skipped"
        ] + selected_long_rows
        total_rows = (
            len(selected_rows) + len(selected_long_rows)
            or len(rows)
            or len(data.BENCHMARK_ROW_KEYS)
        )
        ok_rows = sum(
            1
            for row in selected_rows + selected_long_rows
            if row.get("status") == "ok"
        )
        started = float(snapshot.get("started") or 0.0)
        finished = float(snapshot.get("finished") or 0.0)
        duration = (finished - started) if started and finished else 0.0
        if snapshot.get("cancelled"):
            headline = t("benchmark_progress_cancelled")
            headline_color = theme.warn
        elif snapshot.get("error") and ok_rows == 0:
            headline = t("benchmark_progress_failed", error=str(snapshot.get("error"))[:80])
            headline_color = theme.danger
        elif done:
            headline = t(
                "benchmark_progress_done",
                ok=ok_rows,
                total=total_rows,
                duration=data.format_benchmark_duration(duration),
            )
            headline_color = theme.ok
        else:
            headline = t("benchmark_progress_idle")
            headline_color = theme.muted
        cv.put_text(
            gx,
            gy,
            ui.clip_text(headline, gw, ellipsis=self.glyphs.ellipsis),
            fg=headline_color,
            bg=theme.panel,
            bold=True,
            max_width=gw,
        )
        row_y = gy + 1
        if row_y < gy + gh:
            header = f"{'Test':<{max(6, min(26, gw // 3))}}  {'decode / prefill (tok/s)':<24}"
            if self.lang == "zh":
                header = f"{'测试项':<{max(6, min(26, gw // 3))}}  {'decode / prefill (tok/s)':<24}"
            cv.put_text(
                gx,
                row_y,
                ui.clip_text(header, gw, ellipsis=self.glyphs.ellipsis),
                fg=theme.faint,
                bg=theme.panel,
                max_width=gw,
            )
            row_y += 1
        available_rows = max(0, gy + gh - row_y)
        if display_rows and available_rows > 0:
            label_w = max(12, min(28, gw // 3))
            for row in display_rows[:available_rows]:
                status = str(row.get("status") or "")
                if status == "ok":
                    decode_text = f"{float(row['decode_tok_s']):.1f}" if isinstance(row.get("decode_tok_s"), (int, float)) else "—"
                    prefill_text = f"{float(row['prefill_tok_s']):.1f}" if isinstance(row.get("prefill_tok_s"), (int, float)) else "—"
                    right = f"dec {decode_text} · pf {prefill_text}"
                    if row.get("thinking") and row.get("thinking") not in {"off", ""}:
                        if isinstance(row.get("thinking_tok_s"), (int, float)):
                            right += f" · th {float(row['thinking_tok_s']):.1f}"
                        else:
                            right += " · th —"
                    key = str(row.get("key") or "")
                    engine_value = row.get("engine_step_ms")
                    if (
                        key in {"std_4k", "std_32k", "concurrent_4k"}
                        and isinstance(engine_value, (int, float))
                        and math.isfinite(float(engine_value))
                    ):
                        right += f" · it {float(engine_value):.1f}ms"
                    if key.startswith("real_"):
                        acceptance = row.get("acceptance_rate")
                        if isinstance(acceptance, (int, float)) and math.isfinite(float(acceptance)):
                            right += f" · acc {float(acceptance) * 100.0:.1f}%"
                    if key.startswith("long_"):
                        engine_long = row.get("engine_step_ms")
                        if (
                            isinstance(engine_long, (int, float))
                            and math.isfinite(float(engine_long))
                        ):
                            right += f" · it {float(engine_long):.1f}ms"
                    color = theme.ink_soft
                    status_label = ""
                else:
                    label_key = {
                        "failed": "benchmark_row_failed",
                        "cancelled": "benchmark_row_cancelled",
                        "pending": "benchmark_row_pending",
                        "skipped": "benchmark_row_not_run",
                    }.get(status, "benchmark_row_pending")
                    right = t(label_key)
                    color = theme.danger if status == "failed" else theme.muted
                    status_label = right
                label = str(row.get("label") or row.get("key") or "")
                label_color = (
                    theme.info
                    if str(row.get("group") or "") == "long"
                    else theme.accent_text
                )
                cv.put_text(
                    gx,
                    row_y,
                    ui.clip_text(label, label_w, ellipsis=self.glyphs.ellipsis),
                    fg=label_color if status == "ok" else color,
                    bg=theme.panel,
                    max_width=label_w,
                )
                right_x = gx + gw - ui.display_width(right)
                if right_x > gx + label_w:
                    cv.put_text(
                        right_x,
                        row_y,
                        ui.clip_text(right, gw - label_w - 1, ellipsis=self.glyphs.ellipsis),
                        fg=color,
                        bg=theme.panel,
                        max_width=gw - label_w - 1,
                    )
                if has_any_result:
                    cv.add_hit(gx, row_y, gw, 1, ("bench_show_results",))
                row_y += 1
        elif not display_rows:
            idle_lines = [t("benchmark_progress_idle")]
            if not has_route:
                idle_lines.append(t("benchmark_progress_no_service"))
            for idx, raw in enumerate(idle_lines):
                if row_y + idx < gy + gh:
                    cv.put_text(
                        gx,
                        row_y + idx,
                        ui.clip_text(raw, gw, ellipsis=self.glyphs.ellipsis),
                        fg=theme.muted if idx == 0 else theme.warn,
                        bg=theme.panel,
                        max_width=gw,
                    )

    def _draw_benchmark_long_chart(
        self,
        cv: ui.Canvas,
        x: int,
        y: int,
        w: int,
        h: int,
        rows: list[dict[str, Any]],
    ) -> None:
        theme = self.theme
        t = self.tr
        if w < 20 or h < 5:
            return
        self._card(
            cv,
            x,
            y,
            w,
            h,
            title=t("benchmark_chart_long_title"),
            bg=theme.panel,
            border=theme.edge,
        )
        cx, cy, cw, ch = cv.content_rect(x, y, w, h)
        if cw < 8 or ch < 1:
            return
        numeric_rows: list[tuple[dict[str, Any], float, float]] = []
        for row in rows:
            if row.get("status") != "ok":
                continue
            prefill = row.get("prefill_tok_s")
            decode = row.get("decode_tok_s")
            if (
                isinstance(prefill, (int, float))
                and isinstance(decode, (int, float))
                and math.isfinite(float(prefill))
                and math.isfinite(float(decode))
                and float(prefill) > 0
                and float(decode) > 0
            ):
                numeric_rows.append((row, float(prefill), float(decode)))
        if not numeric_rows:
            if ch >= 2:
                cv.put_text(
                    cx,
                    cy + 1,
                    ui.clip_text(
                        t("benchmark_chart_long_no_data"),
                        cw,
                        ellipsis=self.glyphs.ellipsis,
                    ),
                    fg=theme.muted,
                    bg=theme.panel,
                    max_width=cw,
                )
            return
        prefill_max = max(item[1] for item in numeric_rows)
        decode_max = max(item[2] for item in numeric_rows)
        bullet = self.glyphs.bullet if self.glyphs.unicode else "*"
        prefill_legend = (
            f"{bullet} "
            + t("benchmark_chart_long_prefill", value=f"{prefill_max:,.1f}")
        )
        decode_legend = (
            f"{bullet} "
            + t("benchmark_chart_long_decode", value=f"{decode_max:,.1f}")
        )
        cv.put_text(
            cx,
            cy,
            ui.clip_text(prefill_legend, cw, ellipsis=self.glyphs.ellipsis),
            fg=theme.info,
            bg=theme.panel,
            bold=True,
            max_width=cw,
        )
        decode_x = cx + ui.display_width(prefill_legend) + 3
        if decode_x < cx + cw:
            cv.put_text(
                decode_x,
                cy,
                ui.clip_text(
                    decode_legend,
                    cx + cw - decode_x,
                    ellipsis=self.glyphs.ellipsis,
                ),
                fg=theme.ok,
                bg=theme.panel,
                bold=True,
                max_width=cx + cw - decode_x,
            )
        if ch < 3:
            return
        plot_rows = ch - 2
        plot_top = cy + 1
        label_y = cy + ch - 1
        count = len(rows)
        max_groups = max(1, cw // 2)
        if count > max_groups:
            rows = rows[-max_groups:]
            count = len(rows)
        if count <= 0:
            return
        available_cols = max(1, cw // count)
        if available_cols >= 7:
            bar_w = 2
            inner_gap = 1
        elif available_cols >= 3:
            bar_w = 1
            inner_gap = 1
        else:
            bar_w = 1
            inner_gap = 0
        pair_w = 2 * bar_w + inner_gap
        slot_w = cw / count
        positions: list[int] = []
        for index in range(count):
            centre = (index + 0.5) * slot_w
            col = int(round(centre - pair_w / 2.0))
            col = max(0, min(cw - pair_w, col))
            positions.append(col)
        blocks = self.glyphs.blocks or "#"
        full_block = blocks[-1] or "#"
        unicode_blocks = bool(self.glyphs.unicode)

        def draw_bar(
            row: dict[str, Any],
            col: int,
            value_key: str,
            maximum: float,
            color: str,
        ) -> None:
            if row.get("status") != "ok" or maximum <= 0:
                return
            value = row.get(value_key)
            if (
                not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                return
            fraction = max(0.0, min(1.0, float(value) / maximum))
            if fraction <= 0:
                return
            scaled = fraction * plot_rows
            for level_row in range(plot_rows):
                portion = scaled - level_row
                if portion <= 0:
                    break
                if portion >= 1:
                    glyph = full_block
                elif unicode_blocks:
                    cell_index = min(
                        len(blocks) - 1,
                        max(0, int(math.ceil(portion * len(blocks))) - 1),
                    )
                    glyph = blocks[cell_index] or full_block
                else:
                    cell_index = min(
                        len(blocks) - 1,
                        max(1, int(math.ceil(portion * len(blocks))) - 1),
                    )
                    glyph = blocks[cell_index] or full_block
                y_cell = plot_top + (plot_rows - 1 - level_row)
                for offset in range(bar_w):
                    cv.put_text(
                        cx + col + offset,
                        y_cell,
                        glyph,
                        fg=color,
                        bg=theme.panel,
                        bold=True,
                        max_width=1,
                    )

        for index, row in enumerate(rows):
            col = positions[index]
            draw_bar(row, col, "prefill_tok_s", prefill_max, theme.info)
            draw_bar(
                row,
                col + bar_w + inner_gap,
                "decode_tok_s",
                decode_max,
                theme.ok,
            )
        last_end = cx
        for index, row in enumerate(rows):
            label = str(row.get("label") or row.get("input_label") or "")
            if not label:
                continue
            label_width = ui.display_width(label)
            centre = cx + positions[index] + max(0, (pair_w - 1) // 2)
            start = centre - label_width // 2
            start = max(cx, min(cx + cw - label_width, start))
            if start < last_end + 1:
                continue
            status = str(row.get("status") or "")
            cv.put_text(
                start,
                label_y,
                ui.clip_text(label, label_width, ellipsis=self.glyphs.ellipsis),
                fg=theme.danger if status == "failed" else theme.muted,
                bg=theme.panel,
                max_width=label_width,
            )
            last_end = start + label_width

    def _draw_modal_benchmark_results(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        t = self.tr
        snapshot = modal.get("snapshot") or {}
        if modal.get("benchmark_live") and hasattr(self, "benchmark_snapshot"):
            try:
                latest = self.benchmark_snapshot()
            except Exception:  # noqa: BLE001 - keep modal rendering alive
                latest = None
            if latest and not latest.get("running"):
                snapshot = latest
                modal["snapshot"] = latest
        button_keys = modal.get("button_i18n")
        if button_keys:
            modal_buttons = list(modal.get("buttons") or [])
            for idx, key in enumerate(button_keys):
                if idx < len(modal_buttons):
                    _, callback = modal_buttons[idx]
                    modal_buttons[idx] = (t(str(key)), callback)
            modal["buttons"] = modal_buttons
        rows = list(snapshot.get("rows") or [])
        long_rows = list(snapshot.get("long") or [])
        selected_long_rows = [row for row in long_rows if row.get("selected")]
        long_active = bool(selected_long_rows) and any(
            row.get("status") in {"ok", "failed", "cancelled"}
            for row in selected_long_rows
        )
        width, height = cv.width, cv.height
        frame_w = min(96, width - 6)
        frame_h = min(36 if long_active else 30, height - 3)
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(
            cv,
            frame_w,
            frame_h,
            t("benchmark_results_title"),
            border=theme.accent,
        )
        if iw < 12 or ih < 4:
            return
        buttons = list(modal.get("buttons") or [])
        selected_idx = max(0, min(len(buttons) - 1, int(modal.get("selected", 0) or 0))) if buttons else 0
        prompt_lines = ui.wrap_text(t("benchmark_report_prompt"), max(10, iw))
        header_rows = 1
        summary_rows = 1
        prompt_rows = max(1, len(prompt_lines))
        buttons_rows = 1
        spacer_rows = 1
        fixed_rows = header_rows + summary_rows + spacer_rows + prompt_rows + buttons_rows
        available_rows = max(1, ih - fixed_rows)
        prompt_y = iy + ih - prompt_rows - buttons_rows - 1
        if prompt_y < iy:
            prompt_y = max(iy, iy + ih - prompt_rows - 1)
        bars_top = iy + 3
        total_available = max(0, prompt_y - bars_top)
        row_count = max(1, len(rows))
        long_h = 0
        if long_active:
            if total_available >= row_count * 2 + 7:
                long_h = min(10, max(7, total_available - row_count * 2))
            else:
                long_h = min(7, max(4, total_available - row_count))
            long_h = min(
                long_h,
                max(0, total_available - min(row_count, total_available)),
            )
        bar_area = max(0, total_available - long_h)
        two_line = bar_area >= row_count * 2
        decode_values = [
            float(row.get("decode_tok_s"))
            for row in rows
            if row.get("status") == "ok"
            and isinstance(row.get("decode_tok_s"), (int, float))
            and math.isfinite(float(row["decode_tok_s"]))
        ]
        decode_values.extend(
            float(row.get("decode_tok_s"))
            for row in selected_long_rows
            if row.get("status") == "ok"
            and isinstance(row.get("decode_tok_s"), (int, float))
            and math.isfinite(float(row["decode_tok_s"]))
        )
        max_decode = max(decode_values) if decode_values else 0.0
        ok_rows = sum(1 for row in rows if row.get("status") == "ok") + sum(
            1 for row in selected_long_rows if row.get("status") == "ok"
        )
        if any("selected" in row for row in rows):
            total_rows = sum(1 for row in rows if row.get("selected"))
        else:
            total_rows = sum(1 for row in rows if row.get("status") != "skipped")
        total_rows += len(selected_long_rows)
        total_rows = total_rows or len(rows) or len(data.BENCHMARK_ROW_KEYS)
        modal_temperature = data.format_benchmark_temperature(
            snapshot.get("temperature", data.BENCHMARK_TEMPERATURE_MIN)
        )
        modal_thinking = data.benchmark_thinking_label(
            self.lang, str(snapshot.get("thinking") or "off")
        )
        y_cur = iy
        cv.put_text(
            ix,
            y_cur,
            ui.clip_text(
                t(
                    "benchmark_results_subtitle",
                    temperature=modal_temperature,
                    thinking=modal_thinking,
                ),
                iw,
                ellipsis=self.glyphs.ellipsis,
            ),
            fg=theme.muted,
            bg=theme.panel_alt,
            max_width=iw,
        )
        y_cur += 1
        max_decode_text = f"{max_decode:.2f}" if max_decode > 0 else "—"
        summary = t(
            "benchmark_results_summary",
            ok=ok_rows,
            total=total_rows,
            max_decode=max_decode_text,
        )
        cv.put_text(
            ix,
            y_cur,
            ui.clip_text(summary, iw, ellipsis=self.glyphs.ellipsis),
            fg=theme.accent_text,
            bg=theme.panel_alt,
            bold=True,
            max_width=iw,
        )
        y_cur += 1 + spacer_rows
        bar_char = self.glyphs.blocks[-1] if self.glyphs.unicode and self.glyphs.blocks else "#"
        track_char = "·" if self.glyphs.unicode else "."
        row_lines_left = bar_area
        for row in rows:
            if row_lines_left <= 0:
                break
            key = str(row.get("key") or "")
            label = str(row.get("label") or key)
            status = str(row.get("status") or "")
            decode = row.get("decode_tok_s")
            prefill = row.get("prefill_tok_s")
            numeric_decode = (
                float(decode)
                if status == "ok" and isinstance(decode, (int, float)) and math.isfinite(float(decode))
                else None
            )
            if key == "concurrent_4k":
                bar_color = theme.info
            elif key.startswith("real_"):
                bar_color = theme.ok
            else:
                bar_color = theme.accent
            label_w = max(16, min(34, int(iw * 0.32)))
            decode_width = 13
            if two_line:
                bar_w = max(6, iw - label_w - 1 - decode_width - 1)
            else:
                bar_w = max(4, min(20, iw - label_w - decode_width - 16))
            if two_line:
                cv.put_text(
                    ix,
                    y_cur,
                    ui.clip_text(label, label_w, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if status == "ok" else theme.muted,
                    bg=theme.panel_alt,
                    bold=True,
                    max_width=label_w,
                )
                bar_x = ix + label_w + 1
                cv.fill(bar_x, y_cur, bar_w, 1, bg=theme.panel)
                if numeric_decode is not None and max_decode > 0:
                    fraction = max(0.0, min(1.0, numeric_decode / max_decode))
                    fill_len = max(1, int(round(bar_w * fraction))) if numeric_decode > 0 else 0
                    fill_len = min(bar_w, fill_len)
                    if fill_len > 0:
                        cv.put_text(
                            bar_x,
                            y_cur,
                            bar_char * fill_len,
                            fg=bar_color,
                            bg=theme.panel,
                            max_width=bar_w,
                        )
                    if fill_len < bar_w:
                        cv.put_text(
                            bar_x + fill_len,
                            y_cur,
                            track_char * (bar_w - fill_len),
                            fg=theme.faint,
                            bg=theme.panel,
                            max_width=bar_w - fill_len,
                        )
                else:
                    cv.put_text(
                        bar_x,
                        y_cur,
                        track_char * bar_w,
                        fg=theme.faint,
                        bg=theme.panel,
                        max_width=bar_w,
                    )
                value_text = f"{numeric_decode:,.1f} tok/s" if numeric_decode is not None else "—"
                cv.put_text(
                    ix + iw - decode_width,
                    y_cur,
                    ui.clip_text(value_text, decode_width, ellipsis=self.glyphs.ellipsis),
                    fg=bar_color if numeric_decode is not None else theme.faint,
                    bg=theme.panel_alt,
                    bold=numeric_decode is not None,
                    max_width=decode_width,
                )
                row_lines_left -= 1
                y_cur += 1
                if row_lines_left <= 0:
                    break
                if status == "ok":
                    prefill_text = (
                        f"{float(prefill):,.1f}"
                        if isinstance(prefill, (int, float)) and math.isfinite(float(prefill))
                        else "—"
                    )
                    annotation = t("benchmark_chart_prefill", value=prefill_text)
                    engine_value = row.get("engine_step_ms")
                    if (
                        key in {"std_4k", "std_32k", "concurrent_4k"}
                        and isinstance(engine_value, (int, float))
                        and math.isfinite(float(engine_value))
                    ):
                        annotation += " · " + t(
                            "benchmark_chart_engine",
                            value=f"{float(engine_value):.1f}",
                        )
                    if key.startswith("real_"):
                        acceptance = row.get("acceptance_rate")
                        if isinstance(acceptance, (int, float)) and math.isfinite(float(acceptance)):
                            annotation += " · " + t(
                                "benchmark_chart_acceptance",
                                value=f"{float(acceptance) * 100.0:.1f}",
                            )
                    if row.get("thinking") and row.get("thinking") not in {"off", ""}:
                        thinking_value = row.get("thinking_tok_s")
                        if isinstance(thinking_value, (int, float)) and math.isfinite(float(thinking_value)):
                            annotation += " · " + t(
                                "benchmark_chart_thinking",
                                value=f"{float(thinking_value):,.1f}",
                            )
                        else:
                            annotation += " · " + t("benchmark_chart_thinking_missing")
                    if key == "concurrent_4k" and isinstance(row.get("decode_aggregate_tok_s"), (int, float)):
                        annotation += " · " + t(
                            "benchmark_chart_aggregate",
                            value=f"{float(row['decode_aggregate_tok_s']):,.1f}",
                        )
                    cv.put_text(
                        ix + label_w + 1,
                        y_cur,
                        ui.clip_text(annotation, max(4, iw - label_w - 1), ellipsis=self.glyphs.ellipsis),
                        fg=theme.faint,
                        bg=theme.panel_alt,
                        dim=True,
                        max_width=max(4, iw - label_w - 1),
                    )
                else:
                    label_key = {
                        "failed": "benchmark_chart_failed",
                        "cancelled": "benchmark_row_cancelled",
                        "skipped": "benchmark_chart_not_run",
                        "pending": "benchmark_chart_pending",
                    }.get(status, "benchmark_chart_not_run")
                    reason = t(label_key)
                    if status == "failed" and row.get("error"):
                        reason += f" · {str(row.get('error'))[:70]}"
                    elif status == "skipped" and row.get("note"):
                        reason += f" · {str(row.get('note'))}"
                    cv.put_text(
                        ix + label_w + 1,
                        y_cur,
                        ui.clip_text(reason, max(4, iw - label_w - 1), ellipsis=self.glyphs.ellipsis),
                        fg=theme.danger if status == "failed" else theme.muted,
                        bg=theme.panel_alt,
                        max_width=max(4, iw - label_w - 1),
                    )
                row_lines_left -= 1
                y_cur += 1
            else:
                cv.put_text(
                    ix,
                    y_cur,
                    ui.clip_text(label, label_w, ellipsis=self.glyphs.ellipsis),
                    fg=theme.accent_text if status == "ok" else theme.muted,
                    bg=theme.panel_alt,
                    max_width=label_w,
                )
                bar_x = ix + label_w + 1
                cv.fill(bar_x, y_cur, bar_w, 1, bg=theme.panel)
                if numeric_decode is not None and max_decode > 0:
                    fill_len = max(1, int(round(bar_w * numeric_decode / max_decode)))
                    fill_len = min(bar_w, fill_len)
                    cv.put_text(
                        bar_x,
                        y_cur,
                        bar_char * fill_len,
                        fg=bar_color,
                        bg=theme.panel,
                        max_width=bar_w,
                    )
                value_text = f"{numeric_decode:,.1f} tok/s" if numeric_decode is not None else "—"
                cv.put_text(
                    bar_x + bar_w + 1,
                    y_cur,
                    ui.clip_text(value_text, max(4, decode_width), ellipsis=self.glyphs.ellipsis),
                    fg=bar_color if numeric_decode is not None else theme.faint,
                    bg=theme.panel_alt,
                    max_width=decode_width,
                )
                if status == "ok":
                    prefill_text = (
                        f"pf {float(prefill):,.0f}"
                        if isinstance(prefill, (int, float)) and math.isfinite(float(prefill))
                        else "pf —"
                    )
                    engine_value = row.get("engine_step_ms")
                    if (
                        key in {"std_4k", "std_32k", "concurrent_4k"}
                        and isinstance(engine_value, (int, float))
                        and math.isfinite(float(engine_value))
                    ):
                        prefill_text += f" · it {float(engine_value):.1f}ms"
                    if key.startswith("real_"):
                        acceptance = row.get("acceptance_rate")
                        if isinstance(acceptance, (int, float)) and math.isfinite(float(acceptance)):
                            prefill_text += f" · acc {float(acceptance) * 100.0:.1f}%"
                    if row.get("thinking") and row.get("thinking") not in {"off", ""}:
                        thinking_value = row.get("thinking_tok_s")
                        if isinstance(thinking_value, (int, float)) and math.isfinite(float(thinking_value)):
                            prefill_text += " · " + t(
                                "benchmark_chart_thinking_short",
                                value=f"{float(thinking_value):,.0f}",
                            )
                        else:
                            prefill_text += " · " + t("benchmark_chart_thinking_short_missing")
                    pf_x = bar_x + bar_w + 1 + decode_width + 1
                    if pf_x < ix + iw:
                        cv.put_text(
                            pf_x,
                            y_cur,
                            ui.clip_text(prefill_text, max(2, ix + iw - pf_x), ellipsis=self.glyphs.ellipsis),
                            fg=theme.faint,
                            bg=theme.panel_alt,
                            dim=True,
                            max_width=max(2, ix + iw - pf_x),
                        )
                row_lines_left -= 1
                y_cur += 1
        if long_active and long_h > 0:
            self._draw_benchmark_long_chart(
                cv,
                ix,
                prompt_y - long_h,
                iw,
                long_h,
                selected_long_rows,
            )
        for idx, line in enumerate(prompt_lines):
            if prompt_y + idx >= iy + ih - 1:
                break
            cv.put_text(
                ix,
                prompt_y + idx,
                ui.clip_text(line, iw, ellipsis=self.glyphs.ellipsis),
                fg=theme.accent2,
                bg=theme.panel_alt,
                bold=True,
                max_width=iw,
            )
        row_y = iy + ih - 1
        bx = ix + iw
        for idx in range(len(buttons) - 1, -1, -1):
            label, _callback = buttons[idx]
            label = str(label)
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            selected_btn = idx == selected_idx
            self._button(
                cv,
                bx,
                row_y,
                label,
                ("modal_button", idx),
                primary=selected_btn,
                selected=selected_btn,
                bg_override=theme.panel_alt,
                max_width=bw,
            )
            bx -= 1
