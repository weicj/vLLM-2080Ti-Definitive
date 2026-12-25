#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rendering mixin for the Launcher console (Canvas-based pages and modals)."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import launcher_ui as ui
import launcher_console_data as data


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
        elif self.page == "profiles" and self.profile_filter_focus:
            hint = self.tr("footer_editing")
        else:
            hint = self.tr(
                {
                    "home": "footer_home",
                    "models": "footer_list",
                    "profiles": "footer_profiles",
                    "topology": "footer_topology",
                    "settings": "footer_settings",
                    "monitor": "footer_monitor",
                    "chat": "footer_nav",
                }.get(self.page, "footer_nav")
            )
        right = "VLLM 2080 Ti Launcher"
        if self.monitor_frozen:
            right = self.tr("paused") + " · " + right
        right_w = ui.display_width(right)
        left_w = max(10, width - right_w - 6)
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
            ("profiles", "nav_profiles"),
            ("topology", "nav_topology"),
            ("settings", "nav_settings"),
            ("monitor", "nav_monitor"),
            ("chat", "nav_chat"),
        ]
        compact = ih < 20
        row_h = 1 if compact else 2
        y_cursor = iy
        for idx, (page_id, label_key) in enumerate(pages):
            selected = self.page == page_id and not self.help_open
            row_y = y_cursor
            if selected:
                cv.fill(ix - 1, row_y, iw + 1, 1, bg=theme.accent_tint)
                cv.put_text(ix - 1, row_y, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=theme.accent_tint)
            label = f"{idx + 1:02d}  {self.tr(label_key)}"
            fg = theme.accent_text if selected else theme.ink_soft
            cv.put_text(
                ix,
                row_y,
                ui.clip_text(label, iw - 2, ellipsis=self.glyphs.ellipsis),
                fg=fg,
                bg=theme.accent_tint if selected else theme.panel,
                bold=selected,
                max_width=iw - 2,
            )
            cv.add_hit(x + 1, row_y, w - 2, row_h, ("nav", page_id))
            y_cursor += row_h
        info_y = y_cursor + 1
        bottom = y + h - 2
        if info_y >= bottom:
            return
        cv.put_text(ix, info_y, self.glyphs.h * (iw - 1), fg=theme.line, bg=theme.panel, max_width=iw - 1)
        info_y += 1
        lines: list[tuple[str, ui.Style]] = []
        route = self.active_route()
        label, color = self._route_status(route)
        dot = self.glyphs.bullet if route is not None else self.glyphs.hollow
        lines.append((f"{dot} {label}", ui.Style(fg=color, bg=theme.panel, bold=True)))
        model = self.config.get("MODEL_DIR", "")
        if model:
            lines.append((f"◆ {Path(model).name}", ui.Style(fg=theme.ink_soft, bg=theme.panel)))
            family = self.config.get("MODEL_FAMILY", "")
            quant = self.config.get("QUANTIZATION", "")
            detail = " · ".join(x for x in (family, quant) if x)
            if detail:
                lines.append((detail, ui.Style(fg=theme.muted, bg=theme.panel)))
        else:
            lines.append((self.tr("model_missing"), ui.Style(fg=theme.warn, bg=theme.panel)))
        if self.config.profile:
            lines.append((f"◇ {self.config.profile}", ui.Style(fg=theme.muted, bg=theme.panel)))
        lines.append((self.topology_summary(), ui.Style(fg=theme.info, bg=theme.panel)))
        metrics_text = self.tr("chat_live_on" if self.ui_state.live_metrics else "chat_live_off")
        lines.append((metrics_text, ui.Style(fg=theme.ok if self.ui_state.live_metrics else theme.warn, bg=theme.panel)))
        for text, style in lines:
            if info_y > bottom:
                break
            wrapped = ui.wrap_text(text, max(4, iw - 2))
            for wline in wrapped[:2]:
                if info_y > bottom:
                    break
                cv.put_text(ix, info_y, wline, fg=style.fg, bg=style.bg, bold=style.bold, max_width=iw - 2)
                info_y += 1

    def draw_compact_tabs(self, cv: ui.Canvas, x: int, y: int, w: int) -> None:
        theme = self.theme
        css = [
            ("home", "nav_home"),
            ("models", "nav_models"),
            ("profiles", "nav_profiles"),
            ("topology", "nav_topology"),
            ("settings", "nav_settings"),
            ("monitor", "nav_monitor"),
            ("chat", "nav_chat"),
        ]
        cx = x
        for idx, (page_id, label_key) in enumerate(css):
            label = f"{idx + 1} {self.tr(label_key)}"
            tw = ui.display_width(label)
            if cx + tw > x + w:
                break
            selected = self.page == page_id and not self.help_open
            if selected:
                cv.fill(cx - 1, y, tw + 2, 1, bg=theme.accent_tint)
            cv.put_text(
                cx,
                y,
                label,
                fg=theme.accent_text if selected else theme.ink_soft,
                bg=theme.accent_tint if selected else theme.bg,
                bold=selected,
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
        elif self.page == "monitor":
            self.draw_monitor(cv, x, y, w, h)
        elif self.page == "chat":
            self.draw_chat(cv, x, y, w, h)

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
        ):
            add_bullet(key)
        add_heading("help_sources")
        for key in (
            "help_source_monitor",
            "help_source_browser",
            "help_source_state",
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
            cv.scrollbar(
                ix + iw - 1,
                iy,
                draw_rows,
                total=len(lines),
                visible=draw_rows,
                top=self.help_scroll,
                bg=theme.panel,
                glyphs=self.glyphs,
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
                cv.put_text(ix + base_w + 3, row_y, speed, fg=theme.accent_text, bg=theme.panel, max_width=iw - base_w - 3)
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
            "chat": t("open_chat"),
            "monitor": t("open_monitor"),
        }
        if launch.get("running"):
            labels["start"] = t("launch_modal_title")
        for idx, action in enumerate(actions):
            label = labels.get(action, action)
            primary = action in {"start", "stop"} and not (launch.get("running") and action == "start")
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
                f"{t('label_mode')} {self.config.get('MODE', 'fast')}",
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
                detail = self.config.get("PROFILE", "") or t("home_profile_none")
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
            f"{t('label_mode')} {self.config.get('MODE', 'fast')}",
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
            if row < iy + ih and route.model:
                cv.put_text(ix, row, ui.clip_text(route.model, iw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=iw)
                row += 1
            if row < iy + ih and route.log_tail:
                wrapped = ui.wrap_text(route.log_tail, max(6, iw - 1))
                for line in wrapped[: max(0, iy + ih - row)]:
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

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------

    def draw_models(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        state = self.browser()
        mode = state.mode
        title = t("models_draft_title") if mode == "draft" else t("models_title")
        subtitle = t("models_draft_subtitle") if mode == "draft" else t("models_subtitle")
        top_h = 4
        self._card(cv, x, y, w, top_h, title=title, subtitle=subtitle, bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        # Row 0: breadcrumb + target/draft switch
        mode_buttons = [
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
        use_label = t("model_use_here")
        use_w = ui.display_width(f"[ {use_label} ]")
        if use_w > max(10, iw // 3):
            short = t("model_use_here")
            use_w = min(use_w, max(10, iw // 3))
        use_x = ix + iw - use_w
        cwd_is_model = self.model_summary(state.cwd).looks_like_model
        self._button(
            cv,
            use_x,
            row_y,
            use_label,
            ("models_use", str(state.cwd), mode),
            primary=cwd_is_model,
            disabled=False,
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
        list_sub = t("folders_count", count=len(state.entries))
        if self.lang == "en" and len(state.entries) == 1:
            list_sub = f"1 folder"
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
            msg = state.error or (t("no_matches") if state.filter.text.strip() else t("empty_dir"))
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

    # ------------------------------------------------------------------
    # Profiles
    # ------------------------------------------------------------------

    def draw_profiles(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        profiles = self.profiles_list()
        selected = self.selected_profile()
        self._sync_profile_selection()
        selected = self.selected_profile()
        top_h = 4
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
        match_label = t("matches_only")
        bw = self._button(
            cv,
            bx,
            row_y,
            match_label,
            ("profiles_toggle_match",),
            selected=self.profile_match_only,
            bg_override=theme.panel,
        )
        bx += bw + 1
        for action_name, label, primary in (
            ("profiles_save", t("profiles_save"), False),
            ("profiles_clear", t("profiles_clear"), False),
        ):
            if bx >= ix + iw:
                break
            max_w = ix + iw - bx
            est = ui.display_width(f"[ {label} ]")
            if est > max_w:
                break
            bw = self._button(cv, bx, row_y, label, (action_name,), primary=primary, bg_override=theme.panel, max_width=max_w)
            bx += bw + 1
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
        self._card(cv, x, body_y, list_w, body_h, title=t("nav_profiles"), subtitle=f"{len(profiles)}", bg=theme.panel, border=theme.edge)
        lx, ly, lw, lh = cv.content_rect(x, body_y, list_w, body_h)
        if lw < 8 or lh < 2:
            return
        if not profiles:
            text = t("no_profiles", dir=self.config.profile_dir)
            wrapped = ui.wrap_text(text, max(6, lw - 2))[: max(1, lh - 1)]
            for idx, line in enumerate(wrapped):
                cv.put_text(lx + 1, ly + idx, line, fg=theme.muted, bg=theme.panel, italic=True, max_width=lw - 2)
            return
        selected_index = max(0, next((i for i, p in enumerate(profiles) if str(p.path) == self.profile_selected_path), 0))
        item_rows = 2 if lh >= 8 else 1
        visible_items = max(1, lh // item_rows)
        if selected_index < self.profile_scroll:
            self.profile_scroll = selected_index
        elif selected_index >= self.profile_scroll + visible_items:
            self.profile_scroll = selected_index - visible_items + 1
        max_scroll = max(0, len(profiles) - visible_items)
        self.profile_scroll = max(0, min(max_scroll, self.profile_scroll))
        for row in range(visible_items):
            idx = self.profile_scroll + row
            if idx >= len(profiles):
                break
            profile = profiles[idx]
            yrow = ly + row * item_rows
            is_selected = idx == selected_index
            is_active = profile.relative == self.config.profile
            bg = theme.accent_tint if is_selected else theme.panel
            cv.fill(lx, yrow, lw, item_rows, bg=bg)
            if is_selected:
                cv.put_text(lx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            name = profile.path.name
            score = f"★{profile.score}" if self.glyphs.unicode else f"*{profile.score}"
            score_color = theme.ok if profile.score >= 100 else (theme.info if profile.score > 0 else theme.faint)
            score_w = ui.display_width(score)
            cv.put_text(lx + 2, yrow, ui.clip_text(name, max(6, lw - 5 - score_w)), fg=theme.accent_text if is_selected else theme.ink, bg=bg, bold=is_selected or is_active, max_width=max(6, lw - 5 - score_w))
            if lw > 16:
                cv.put_text(lx + lw - score_w, yrow, score, fg=score_color, bg=bg, max_width=score_w)
            if item_rows == 2:
                if is_active:
                    active_badge = f" {t('profile_active')}"
                    parent = profile.relative
                else:
                    active_badge = ""
                    parent = profile.relative
                meta = f"{profile.family or '?'} · {profile.topo_hint if hasattr(profile, 'topo_hint') else profile.topology_hint or ''}".strip()
                bits = [profile.family or "?", profile.quant or "-", profile.kv_dtype or "kv?"]
                if profile.max_model_len:
                    bits.append(f"{t('label_ctx')} {profile.max_model_len}")
                if profile.speculative and profile.speculative not in {"none", "None"}:
                    bits.append(profile.speculative)
                meta_line = " · ".join(bits) + active_badge
                cv.put_text(lx + 2, yrow + 1, ui.clip_text(meta_line, max(4, lw - 3), ellipsis=self.glyphs.ellipsis), fg=theme.ok if is_active else theme.muted, bg=bg, max_width=max(4, lw - 3))
            cv.add_hit(lx, yrow, lw, item_rows, ("profiles_row", str(profile.path)))
        cv.add_hit(lx, ly, lw, visible_items * item_rows, ("profiles_scroll",), wheel=True)
        if split:
            self._draw_profile_preview(cv, x + list_w + 1, body_y, preview_w, body_h, selected)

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
            cv.scrollbar(ix + iw - 1, iy, visible_rows, total=len(lines), visible=visible_rows, top=self.profile_preview_scroll, bg=theme.panel, glyphs=self.glyphs)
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
                for idx, gpu in enumerate(self.gpus):
                    if idx >= gh:
                        break
                    yrow = gy + idx
                    selected = gpu.index in self.selected_gpus
                    bg = theme.accent_tint if selected else theme.panel
                    cv.fill(gx, yrow, gw, 1, bg=bg)
                    if selected:
                        cv.put_text(gx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                    mark = check if selected else empty
                    cv.put_text(gx + 2, yrow, f"[{mark}]", fg=theme.ok if selected else theme.muted, bg=bg, bold=selected)
                    label = f"GPU {gpu.index}  {gpu.name}"
                    mem = ""
                    if gpu.memory_total:
                        mem = t("gpu_memory", used=gpu.memory_used, total=gpu.memory_total)
                    mem_w = ui.display_width(mem)
                    show_mem = gw >= 38 and mem_w + 8 < gw
                    avail = gw - 9 - (mem_w + 1 if show_mem else 0)
                    if show_mem:
                        cv.put_text(gx + gw - mem_w, yrow, mem, fg=theme.muted, bg=bg, max_width=mem_w)
                    cv.put_text(gx + 7, yrow, ui.clip_text(label, max(6, avail), ellipsis=self.glyphs.ellipsis), fg=theme.ink if selected else theme.ink_soft, bg=bg, bold=selected, max_width=max(6, avail))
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
        tpp_h = min(7, max(5, remaining - dp_h - 1 - 4))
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
                groups = data.format_rank_groups(self.selected_gpus, tp_current, pp_current, dp_current)
                lines: list[tuple[str, ui.Style]] = []
                if groups:
                    for line in ui.wrap_text(groups, max(6, rw - 1))[: max(1, rh - 2)]:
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
        if w < 60:
            cat_w = 0
        else:
            cat_w = 24 if w >= 80 else 20
        field_x = x + cat_w + (1 if cat_w else 0)
        field_w = w - cat_w - (1 if cat_w else 0)
        if cat_w:
            self._card(cv, x, y, cat_w, h, title=t("nav_settings"), bg=theme.panel, border=theme.edge)
            cx, cy, cw, ch = cv.content_rect(x, y, cat_w, h)
            if cw >= 6 and ch >= 1:
                row_h = 2 if ch >= 14 else 1
                for idx, category in enumerate(cats):
                    if idx * row_h >= ch:
                        break
                    yrow = cy + idx * row_h
                    selected = idx == self.settings_cat
                    bg = theme.accent_tint if selected else theme.panel
                    cv.fill(cx - 1, yrow, cw + 1, 1, bg=bg)
                    if selected:
                        cv.put_text(cx - 1, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                    label = t(f"settings_cat_{category}")
                    cv.put_text(cx, yrow, ui.clip_text(label, cw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text if selected else theme.ink_soft, bg=bg, bold=selected, max_width=cw - 2)
                    cv.add_hit(x + 1, yrow, cat_w - 2, row_h, ("settings_cat", idx))
        cat_name = cats[self.settings_cat] if 0 <= self.settings_cat < len(cats) else "runtime"
        subtitle = t("settings_advanced_hint") if cat_name == "advanced" else t("settings_subtitle")
        self._card(cv, field_x, y, field_w, h, title=t("settings_title"), subtitle=subtitle, bg=theme.panel, border=theme.edge, accent_top=True)
        fx, fy, fw, fh = cv.content_rect(field_x, y, field_w, h)
        if fw < 8 or fh < 2:
            return
        hint = t("settings_field_hint") if cat_name != "advanced" else t("settings_advanced_hint")
        cv.put_text(fx, fy, ui.clip_text(hint, fw, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=fw)
        fields_y = fy + 1
        fields_h = fh - 1
        row_h = 2
        visible_fields = max(1, fields_h // row_h)
        if not fields:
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
            selected = idx == self.settings_field
            bg = theme.accent_tint if selected else theme.panel
            cv.fill(fx, yrow, content_w, row_h, bg=bg)
            if selected:
                cv.put_text(fx, yrow, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
            label = self.field_label(spec)
            cv.put_text(fx + 2, yrow, ui.clip_text(label, content_w - 3, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text if selected else theme.ink, bg=bg, bold=selected, max_width=content_w - 3)
            value_text, kind = self.field_display_value(spec)
            if kind == "on":
                vfg = theme.ok
            elif kind == "off":
                vfg = theme.muted
            elif kind == "empty":
                vfg = theme.faint
            else:
                vfg = theme.ink_soft
            display = value_text
            if spec.kind == "choice":
                display = f"{value_text} ▾" if self.glyphs.unicode else f"{value_text} v"
            elif kind in {"on", "off"}:
                glyph = self.glyphs.bullet if kind == "on" and self.glyphs.unicode else ("○" if self.glyphs.unicode else "o")
                display = f"{glyph} {value_text}"
            elif spec.kind == "toggle":
                display = value_text
            if kind == "empty":
                display = f"({value_text})"
            cv.put_text(fx + 3, yrow + 1, ui.clip_text(display, content_w - 4, ellipsis=self.glyphs.ellipsis), fg=vfg, bg=bg, max_width=content_w - 4)
            cv.add_hit(fx, yrow, content_w, row_h, ("settings_field", idx))
        if scrollbar_w:
            cv.scrollbar(
                fx + fw - 1,
                fields_y,
                fields_h,
                total=len(fields),
                visible=visible_fields,
                top=self.settings_scroll,
                bg=theme.panel,
                glyphs=self.glyphs,
            )
        cv.add_hit(fx, fields_y, fw, fields_h, ("settings_scroll",), wheel=True)

    # ------------------------------------------------------------------
    # Monitor
    # ------------------------------------------------------------------

    def draw_monitor(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        views = self.views()
        route = self.active_route()
        top_h = 6 if h >= 22 else 5
        self._card(cv, x, y, w, top_h, title=t("monitor_title"), subtitle=t("monitor_subtitle"), bg=theme.panel, border=theme.edge, accent_top=True)
        ix, iy, iw, ih = cv.content_rect(x, y, w, top_h)
        if iw < 8 or ih < 1:
            return
        # Top row: route chips + pause/help buttons
        buttons = [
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
        # Row 1: large throughput numbers
        row_y = iy + 1
        if route is not None:
            decode = max(0.0, float(route.decode or 0.0))
            prefill = max(0.0, float(route.prefill or 0.0))
            xcur = ix
            label_dec = t("decode").upper()
            cv.put_text(xcur, row_y, f"{label_dec} ↓ ", fg=theme.muted, bg=theme.panel, bold=True)
            xcur += ui.display_width(f"{label_dec} ↓ ")
            xcur += cv.gradient_text(xcur, row_y, f"{decode:5.1f}", start=theme.accent, end=theme.accent2, bg=theme.panel, bold=True, t=self.t)
            cv.put_text(xcur, row_y, " tok/s", fg=theme.muted, bg=theme.panel)
            xcur += ui.display_width(" tok/s   ")
            label_pre = t("prefill").upper()
            if xcur + 18 < ix + iw:
                cv.put_text(xcur, row_y, f"{label_pre} ↑ ", fg=theme.muted, bg=theme.panel, bold=True)
                xcur += ui.display_width(f"{label_pre} ↑ ")
                xcur += cv.gradient_text(xcur, row_y, f"{prefill:5.1f}", start=theme.accent2, end=theme.info, bg=theme.panel, bold=True, t=self.t)
                cv.put_text(xcur, row_y, " tok/s", fg=theme.muted, bg=theme.panel)
                xcur += ui.display_width(" tok/s")
            # right status
            status_text = t("paused") if self.monitor_frozen else t("live")
            status_color = theme.warn if self.monitor_frozen else theme.ok
            pulse = "●" if not self.glyphs.unicode else ("●" if int(self.t * 2.5) % 2 == 0 or self.monitor_frozen else "○")
            right = f"{pulse} {status_text}"
            rw = ui.display_width(right)
            if xcur + rw + 2 < ix + iw:
                cv.put_text(ix + iw - rw, row_y, right, fg=status_color, bg=theme.panel, bold=True, max_width=rw)
                if len(views) > 1:
                    extra = f"{len(views)} routes"
                    ew = ui.display_width(extra)
                    if ix + iw - rw - ew - 2 > xcur:
                        cv.put_text(ix + iw - rw - ew - 1, row_y, extra, fg=theme.muted, bg=theme.panel, max_width=ew)
            # Row 2: stats
            row_y = iy + 2
            stats = f"{t('req_s')} {route.req_rate:.2f}  ·  {t('running')} {route.running:.0f}  ·  {t('waiting')} {route.waiting:.0f}  ·  {t('kv_cache')} {route.kv:.0f}%  ·  {t('prefix_hit')} {route.prefix:.0f}%"
            if route.ttft_ms is not None:
                stats += f"  ·  {t('ttft')} {route.ttft_ms:.0f}ms"
            if route.itl_ms is not None:
                stats += f"  ·  {t('itl')} {route.itl_ms:.1f}ms"
            cv.put_text(ix, row_y, ui.clip_text(stats, iw, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel, max_width=iw)
            if ih >= 4:
                row_y = iy + 3
                if route.error:
                    msg = t("monitor_metrics_error", error=route.error)
                    color = theme.warn
                elif route.stats_disabled:
                    msg = t("monitor_stats_off")
                    color = theme.warn
                elif route.log_only:
                    msg = t("monitor_log_fallback")
                    color = theme.info
                else:
                    bits = []
                    if route.model:
                        bits.append(Path(route.model).name)
                    if route.layout:
                        bits.append(route.layout)
                    if route.mode:
                        bits.append(str(route.mode))
                    if route.profile:
                        bits.append(route.profile)
                    msg = "  ·  ".join(bits) or t("service_ready")
                    color = theme.muted
                cv.put_text(ix, row_y, ui.clip_text(msg, iw, ellipsis=self.glyphs.ellipsis), fg=color, bg=theme.panel, max_width=iw)
        else:
            cv.put_text(ix, iy + 1, f"{self.glyphs.hollow if self.glyphs.unicode else 'o'} {t('monitor_no_route')}", fg=theme.muted, bg=theme.panel, max_width=iw)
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
        spark_h = 10 if body_h >= 20 else 8
        self._card(cv, x, body_y, w, spark_h, title=t("monitor_history"), subtitle=t("monitor_last_60s"), bg=theme.panel, border=theme.edge)
        sx, sy, sw, sh = cv.content_rect(x, body_y, w, spark_h)
        history = list(route.history)
        prefill_values = [float(point.prefill or 0.0) for point in history]
        decode_values = [float(point.decode or 0.0) for point in history]
        if sw >= 12 and sh >= 3:
            label_w = min(15, max(10, sw // 5))
            spark_w = max(4, sw - label_w)
            label_pre = f"{t('prefill').upper()} ↑ {route.prefill:.1f}"
            label_dec = f"{t('decode').upper()} ↓ {route.decode:.1f}"
            if sh >= 8:
                cv.put_text(sx, sy, ui.clip_text(label_pre, sw, ellipsis=self.glyphs.ellipsis), fg=theme.info, bg=theme.panel, bold=True, max_width=sw)
                cv.sparkline(sx + label_w, sy + 1, prefill_values, spark_w, bg=theme.panel, glyphs=self.glyphs, start=theme.accent2, end=theme.info, t=self.t, height=2, peak=route.peak_prefill or None)
                cv.put_text(sx, sy + 3, ui.clip_text(label_dec, sw, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text, bg=theme.panel, bold=True, max_width=sw)
                cv.sparkline(sx + label_w, sy + 4, decode_values, spark_w, bg=theme.panel, glyphs=self.glyphs, start=theme.accent, end=theme.accent2, t=self.t, height=2, peak=route.peak_decode or None)
                kv_y = sy + 6
                prefix_y = sy + 7
            else:
                cv.put_text(sx, sy, ui.clip_text(label_pre, sw, ellipsis=self.glyphs.ellipsis), fg=theme.info, bg=theme.panel, bold=True, max_width=sw)
                cv.sparkline(sx + label_w, sy, prefill_values, spark_w, bg=theme.panel, glyphs=self.glyphs, start=theme.accent2, end=theme.info, t=self.t, height=1, peak=route.peak_prefill or None)
                cv.put_text(sx, sy + 1, ui.clip_text(label_dec, sw, ellipsis=self.glyphs.ellipsis), fg=theme.accent_text, bg=theme.panel, bold=True, max_width=sw)
                cv.sparkline(sx + label_w, sy + 1, decode_values, spark_w, bg=theme.panel, glyphs=self.glyphs, start=theme.accent, end=theme.accent2, t=self.t, height=1, peak=route.peak_decode or None)
                kv_y = sy + 3
                prefix_y = sy + 4 if sh >= 6 else sy + 3
            if kv_y < sy + sh:
                bar_w = max(4, min(18, sw - label_w - 8))
                kv_label = t("kv_cache")
                cv.put_text(sx, kv_y, ui.clip_text(kv_label, label_w, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=label_w)
                cv.bar(sx + label_w, kv_y, bar_w, max(0.0, min(1.0, route.kv / 100.0)), bg=theme.panel, glyphs=self.glyphs, start=theme.accent, end=theme.accent2, t=self.t)
                pct = f" {route.kv:3.0f}%"
                cv.put_text(sx + label_w + bar_w, kv_y, pct, fg=theme.ink_soft, bg=theme.panel)
                if prefix_y < sy + sh and prefix_y != kv_y:
                    prefix_label = t("prefix_hit")
                    cv.put_text(sx, prefix_y, ui.clip_text(prefix_label, label_w, ellipsis=self.glyphs.ellipsis), fg=theme.muted, bg=theme.panel, max_width=label_w)
                    cv.bar(sx + label_w, prefix_y, bar_w, max(0.0, min(1.0, route.prefix / 100.0)), bg=theme.panel, glyphs=self.glyphs, start=theme.info, end=theme.ok, t=self.t)
                    cv.put_text(sx + label_w + bar_w, prefix_y, f" {route.prefix:3.0f}%", fg=theme.ink_soft, bg=theme.panel)
                elif prefix_y < sy + sh:
                    extra = f"  ·  {t('prefix_hit')} {route.prefix:.0f}%"
                    ew = ui.display_width(extra)
                    if label_w + bar_w + 6 + ew < sw:
                        cv.put_text(sx + label_w + bar_w + 6, kv_y, extra, fg=theme.info, bg=theme.panel, max_width=ew)
            if not history:
                hint_y = sy + max(1, sh - 1)
                if route.stats_disabled:
                    msg = t("monitor_stats_off_hint")
                elif route.error:
                    msg = t("monitor_metrics_error", error=route.error)
                else:
                    msg = t("monitor_recent_empty")
                cv.put_text(sx + label_w, hint_y, ui.clip_text(msg, spark_w, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, max_width=spark_w)
        rest_y = body_y + spark_h + 1
        rest_h = h - (rest_y - y)
        if rest_h < 4:
            return
        if w >= 68:
            recent_w = int((w * 58) // 100)
            engine_w = w - recent_w - 1
        else:
            recent_w = w
            engine_w = 0
        self._draw_monitor_recent(cv, x, rest_y, recent_w, rest_h, route)
        if engine_w >= 20:
            self._draw_monitor_engine(cv, x + recent_w + 1, rest_y, engine_w, rest_h, route)

    def _draw_monitor_recent(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        recent = list(route.recent)
        self._card(cv, x, y, w, h, title=t("monitor_samples"), subtitle=f"{len(recent)}", bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 8 or ih < 2:
            return
        compact = iw < 48
        cols = [
            ("time", 8, t("monitor_sample_time")),
            ("pre", 6, t("monitor_sample_pre")[:5]),
            ("dec", 6, t("monitor_sample_dec")[:5]),
            ("tot", 6, t("monitor_sample_tot")[:5]),
            ("req", 4, "req"),
            ("rw", 4, "r/w"),
            ("kv", 4, "kv"),
            ("prefix", 4, "pfx"),
        ]
        if compact:
            cols = cols[:5] + cols[5:6]
        widths = [c[1] for c in cols]
        total_w = sum(widths) + (len(widths) - 1)
        if total_w > iw:
            cols = cols[:5]
            widths = [c[1] for c in cols]
        header = " ".join(c[2].rjust(c[1])[: c[1]] for c in cols)
        cv.put_text(ix, iy, ui.clip_text(header, iw), fg=theme.muted, bg=theme.panel, bold=True, max_width=iw)
        visible_rows = max(1, ih - 1)
        max_offset = max(0, len(recent) - visible_rows)
        self.monitor_scroll = max(0, min(max_offset, self.monitor_scroll))
        rows = recent[self.monitor_scroll : self.monitor_scroll + visible_rows]
        if not rows:
            cv.put_text(ix, iy + 1, ui.clip_text(t("monitor_recent_empty"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel, italic=True, max_width=iw)
        data_rows: list[list[tuple[str, str]]] = []
        for sample in rows:
            values: list[tuple[str, str]] = []
            stamp = sample.label or time.strftime("%H:%M:%S", time.localtime(sample.when))
            for key, width, _label in cols:
                if key == "time":
                    text, color = stamp[-width:], theme.muted
                elif key == "pre":
                    text, color = (f"{sample.prefill:.0f}" if sample.prefill is not None else "-"), theme.info
                elif key == "dec":
                    text, color = (f"{sample.decode:.1f}" if sample.decode is not None else "-"), theme.accent_text
                elif key == "tot":
                    total = sample.total
                    text, color = (f"{total:.0f}" if total is not None else "-"), theme.ink_soft
                elif key == "req":
                    text, color = (f"{sample.req:.1f}" if sample.req is not None else "-"), theme.muted
                elif key == "rw":
                    text, color = f"{sample.running}/{sample.waiting}", theme.muted
                elif key == "kv":
                    text, color = (f"{sample.kv:.0f}" if sample.kv is not None else "-"), theme.accent_text
                elif key == "prefix":
                    text, color = (f"{sample.prefix:.0f}" if sample.prefix is not None else "-"), theme.info
                else:
                    text, color = "-", theme.muted
                values.append((text[:width].rjust(width), color))
            data_rows.append(values)
        for row_idx, values in enumerate(data_rows):
            xcur = ix
            yrow = iy + 1 + row_idx
            if yrow >= iy + ih:
                break
            for col_idx, (text, color) in enumerate(values):
                cv.put_text(xcur, yrow, text, fg=color, bg=theme.panel, max_width=widths[col_idx])
                xcur += widths[col_idx] + 1
        cv.add_hit(ix, iy, iw, ih, ("monitor_scroll",), wheel=True)

    def _draw_monitor_engine(self, cv: ui.Canvas, x: int, y: int, w: int, h: int, route: Any) -> None:
        theme = self.theme
        t = self.tr
        self._card(cv, x, y, w, h, title=t("monitor_engine"), bg=theme.panel, border=theme.edge)
        ix, iy, iw, ih = cv.content_rect(x, y, w, h)
        if iw < 6 or ih < 1:
            return
        lines: list[tuple[str, ui.Style]] = []
        muted = ui.Style(fg=theme.muted, bg=theme.panel)
        normal = ui.Style(fg=theme.ink_soft, bg=theme.panel)
        if route.model:
            for line in ui.wrap_text(f"{t('home_target')}: {Path(route.model).name}", max(6, iw - 1))[:2]:
                lines.append((line, normal))
        label, color = self._route_status(route)
        lines.append((f"{t('service_api')}: {route.api_root or '-'}", normal))
        lines.append((f"{t('service_pid')}: {route.pid}  ·  {t('service_port')}: {route.port or '-'}", muted))
        if route.profile:
            lines.append((f"{t('home_profile')}: {route.profile}", muted))
        bits = []
        if route.mode:
            bits.append(f"{t('label_mode')} {route.mode}")
        if route.layout:
            bits.append(route.layout)
        if route.max_model_len:
            bits.append(f"{t('label_ctx')} {route.max_model_len}")
        if bits:
            for line in ui.wrap_text("  ·  ".join(bits), max(6, iw - 1))[:2]:
                lines.append((line, muted))
        if route.log_tail:
            for line in ui.wrap_text(f"{t('service_log_tail')}: {route.log_tail}", max(6, iw - 1))[: max(1, ih - len(lines))]:
                lines.append((line, ui.Style(fg=theme.faint, bg=theme.panel)))
        for idx, (text, style) in enumerate(lines[:ih]):
            cv.put_text(ix, iy + idx, ui.clip_text(text, iw, ellipsis=self.glyphs.ellipsis), fg=style.fg, bg=theme.panel, max_width=iw)

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def draw_chat(self, cv: ui.Canvas, x: int, y: int, w: int, h: int) -> None:
        theme = self.theme
        t = self.tr
        self.ensure_chat_slots()
        slots = self.chat_slots
        n = len(slots)
        self.chat_focus = max(0, min(self.chat_focus, n - 1))
        route = self.chat_route()
        top_h = 5 if h >= 24 else 4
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
        right_limit = ix + iw - sw - 2 if sw and xcur + sw + 7 < ix + iw else ix + iw
        if xcur + slot_sum_w + 3 < right_limit:
            cv.put_text(xcur + 3, row_y, slot_sum_label, fg=theme.info, bg=theme.panel, max_width=slot_sum_w)
            xcur += slot_sum_w + 3
        if xcur + sw + 7 < ix + iw:
            cv.put_text(ix + iw - sw, row_y, svc_text, fg=svc_color, bg=theme.panel, max_width=sw)
            if route is not None:
                cv.add_hit(ix + iw - sw, row_y, sw, 1, ("nav", "monitor"))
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
        # Slot strip when multiple windows
        strip_rows = 0
        pane_y = y + top_h + 1
        if n > 1:
            strip_y = pane_y
            cols = min(n, max(1, iw // 22)) if n <= 4 else min(n, max(2, iw // 18))
            rows = (n + cols - 1) // cols
            slot_indices = list(range(n))
            if rows > 3:
                rows = 3
                visible_count = cols * rows
                start_idx = max(0, min(self.chat_focus - cols, n - visible_count))
                slot_indices = list(range(start_idx, min(n, start_idx + visible_count)))
            chip_w = max(8, (iw - (cols - 1)) // cols)
            for visible_pos, slot_idx in enumerate(slot_indices):
                row = visible_pos // cols
                col = visible_pos % cols
                if row >= rows:
                    break
                slot = slots[slot_idx]
                chip_x = ix + col * (chip_w + 1)
                chip_y = strip_y + row
                selected = slot_idx == self.chat_focus
                bg = theme.accent_tint if selected else theme.panel_alt
                cv.fill(chip_x, chip_y, chip_w, 1, bg=bg)
                if selected:
                    cv.put_text(chip_x, chip_y, "▌" if self.glyphs.unicode else "|", fg=theme.accent, bg=bg)
                if slot.streaming:
                    dot = self.spinner
                    dot_color = theme.ok if slot.first_token_at else theme.warn
                    speed = slot.display_decode
                    pre = slot.prefill_rate or 0.0
                elif slot.messages:
                    dot = "●" if self.glyphs.unicode else "*"
                    dot_color = theme.danger if slot.status == "error" else theme.muted
                    speed = slot.active_speed()
                    pre = slot.prefill_rate or 0.0
                else:
                    dot = "○" if self.glyphs.unicode else "o"
                    dot_color = theme.faint
                    speed = 0.0
                    pre = 0.0
                text = f"{dot} {slot_idx + 1} ↓{speed:5.1f} ↑{pre:3.0f}"
                cv.put_text(chip_x + 2, chip_y, ui.clip_text(text, max(4, chip_w - 3), ellipsis=self.glyphs.ellipsis), fg=dot_color if selected else theme.ink_soft, bg=bg, bold=selected, max_width=chip_w - 3)
                cv.add_hit(chip_x, chip_y, chip_w, 1, ("chat_focus_input", slot_idx))
            strip_rows = rows
            pane_y = strip_y + rows + 1
        pane_h = y + h - pane_y
        if pane_h < 5:
            pane_h = max(3, y + h - pane_y)
        # Layout choice
        grid = False
        cols = 1
        rows = 1
        if n == 1:
            grid = True
        elif n == 2 and w >= 78 and pane_h >= 8:
            grid = True
            cols, rows = 2, 1
        elif n in (3, 4) and w >= 92 and pane_h >= 16:
            grid = True
            cols, rows = 2, 2
        if grid:
            pane_w = (w - (cols - 1)) // cols if cols > 1 else w
            pane_row_h = pane_h if rows == 1 else (pane_h - 1) // rows
            if pane_w < 34 or pane_row_h < 8:
                grid = False
        if grid:
            for slot_idx in range(n):
                row = slot_idx // cols
                col = slot_idx % cols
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
        # Toolbar row
        toolbar_y = iy
        specs: list[tuple[str, str, str, bool, bool]] = []
        if slot.streaming:
            specs.append((t("chat_stop"), f"chat_stop", "danger", False, True))
        else:
            specs.append((t("chat_send"), "chat_send", "primary", False, False))
        if slot.messages and not slot.streaming and iw >= 52:
            specs.append((t("chat_clear"), "chat_clear", "secondary", False, False))
        bx = ix + iw
        buttons_total = 0
        for label, action_name, style_kind, _unused, _is_stop in reversed(specs):
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix + 4:
                break
            bx -= bw
            self._button(
                cv,
                bx,
                toolbar_y,
                label,
                (action_name, slot_idx),
                primary=style_kind == "primary",
                danger=style_kind == "danger",
                bg_override=theme.panel,
                max_width=bw,
            )
            bx -= 1
            buttons_total += bw + 1
        left_w = max(4, iw - buttons_total - 1)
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
        input_w = max(4, iw - 2)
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
            hint_lines = ui.wrap_text(t("chat_empty_hint"), max(6, min(iw - 4, 54)))[:3]
            suggestions = [t("chat_suggestion_1"), t("chat_suggestion_2"), t("chat_suggestion_3")]
            total = 1 + 1 + len(hint_lines) + 1 + len(suggestions)
            y0 = vp_y + max(0, (vp_h - total) // 2)
            cv.put_text(ix + max(0, (iw - ui.display_width(empty_title)) // 2), y0, empty_title, fg=theme.accent_text, bg=theme.panel, bold=True, max_width=iw)
            for idx, line in enumerate(hint_lines):
                yy = y0 + 2 + idx
                if yy >= vp_y + vp_h:
                    break
                cv.put_text(ix + max(0, (iw - ui.display_width(line)) // 2), yy, line, fg=theme.muted, bg=theme.panel, italic=True, max_width=iw)
            sug_y = y0 + 2 + len(hint_lines) + 1
            for idx, suggestion in enumerate(suggestions):
                yy = sug_y + idx
                if yy >= vp_y + vp_h:
                    break
                marker = "▸ " if self.glyphs.unicode else "> "
                text = ui.clip_text(marker + suggestion, iw - 1, ellipsis=self.glyphs.ellipsis)
                cv.put_text(ix + 1, yy, text, fg=theme.info, bg=theme.panel, max_width=iw - 2)
                cv.add_hit(ix + 1, yy, iw - 2, 1, ("chat_suggest", slot_idx, suggestion))
        else:
            spinner_token = self.spinner if any(m.partial for m in slot.messages) else ""
            lines = self._conversation_lines(slot, content_w, spinner_token)
            total = len(lines)
            max_top = max(0, total - vp_h)
            if slot.auto_scroll:
                slot.scroll_top = max_top
            slot.scroll_top = max(0, min(max_top, slot.scroll_top))
            visible = lines[slot.scroll_top : slot.scroll_top + vp_h]
            for row in range(vp_h):
                yrow = vp_y + row
                if row < len(visible):
                    rline = visible[row]
                    bg = rline.bg or theme.panel
                    cv.fill(ix, yrow, content_w, 1, bg=bg)
                    if rline.line:
                        cv.put_segments(ix, yrow, rline.line, max_width=content_w, default_bg=bg)
                    if rline.action:
                        cv.add_hit(ix, yrow, content_w, 1, ("chat_toggle", slot_idx, rline.action))
                else:
                    cv.fill(ix, yrow, content_w, 1, bg=theme.panel)
            cv.scrollbar(
                ix + iw - 1,
                vp_y,
                vp_h,
                total=total,
                visible=vp_h,
                top=slot.scroll_top,
                bg=theme.panel,
                glyphs=self.glyphs,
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
        cv.add_hit(ix, input_y, iw, input_h, ("chat_focus_input", slot_idx))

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
        elif kind == "launch":
            self._draw_modal_launch(cv, modal)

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
        error = modal.get("error") or ""
        if error:
            cv.put_text(ix, iy + 3, ui.clip_text(error, iw, ellipsis=self.glyphs.ellipsis), fg=theme.danger, bg=theme.panel_alt, bold=True, max_width=iw)
        else:
            hint = self.tr("modal_hint_text")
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
        frame_w = min(64, width - 8)
        body_lines = ui.wrap_text(str(modal.get("body", "")), max(10, frame_w - 8))[:4]
        h = max(8, min(height - 4, len(body_lines) + 6))
        x, y, w, h, ix, iy, iw, ih = self._modal_frame(cv, frame_w, h, str(modal.get("title", "")), border=theme.danger if modal.get("danger") else theme.accent)
        if iw < 8 or ih < 4:
            return
        for idx, line in enumerate(body_lines[: max(1, ih - 3)]):
            cv.put_text(ix + 1, iy + 1 + idx, ui.clip_text(line, iw - 2, ellipsis=self.glyphs.ellipsis), fg=theme.ink_soft, bg=theme.panel_alt, max_width=iw - 2)
        row_y = iy + ih - 1
        confirm_label = str(modal.get("confirm_label", self.tr("confirm")))
        cancel_label = str(modal.get("cancel_label", self.tr("cancel")))
        confirm_w = ui.display_width(f"[ {confirm_label} ]")
        cancel_w = ui.display_width(f"[ {cancel_label} ]")
        confirm_x = ix + iw - confirm_w
        cancel_x = confirm_x - cancel_w - 1
        self._button(cv, cancel_x, row_y, cancel_label, ("modal_cancel",), bg_override=theme.panel_alt, max_width=cancel_w)
        self._button(
            cv,
            confirm_x,
            row_y,
            confirm_label,
            ("modal_ok",),
            primary=True,
            danger=bool(modal.get("danger")),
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
            primary = idx == 0 and len(buttons) > 1
            self._button(cv, bx, row_y, label, ("modal_button", idx), primary=primary, bg_override=theme.panel_alt, max_width=bw)
            bx -= 1

    def _draw_modal_launch(self, cv: ui.Canvas, modal: dict[str, Any]) -> None:
        theme = self.theme
        t = self.tr
        snapshot = self.launch_snapshot()
        running = bool(snapshot.get("running"))
        done = bool(snapshot.get("done"))
        rc = snapshot.get("rc")
        if running:
            title = t("launch_modal_title")
            border = theme.accent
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
            status = f"{self.spinner} {t('launch_modal_running')}  {elapsed:.0f}s"
            status_color = theme.warn
            hint = t("starting_hint")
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
        cv.add_hit(ix, log_y, iw, log_h, ("modal_block",))
        lines = snapshot.get("lines", [])
        if not lines:
            cv.put_text(ix, log_y, ui.clip_text(t("launch_modal_running"), iw, ellipsis=self.glyphs.ellipsis), fg=theme.faint, bg=theme.panel_alt, italic=True, max_width=iw)
        else:
            visible = lines[-log_h:]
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
                    ui.clip_text(line, iw, ellipsis=self.glyphs.ellipsis),
                    fg=color,
                    bg=theme.panel_alt,
                    max_width=iw,
                )
        buttons_y = iy + ih - 1
        specs: list[tuple[str, object, bool]] = []
        if running:
            specs = [(t("hide"), ("modal_close",), False)]
        elif rc == 0:
            specs = [(t("open_chat"), ("modal_launch_chat",), True), (t("close"), ("modal_close",), False)]
        else:
            specs = [(t("close"), ("modal_close",), False)]
        bx = ix + iw
        for label, action, primary in reversed(specs):
            bw = ui.display_width(f"[ {label} ]")
            if bx - bw < ix:
                break
            bx -= bw
            self._button(cv, bx, buttons_y, label, action, primary=primary, bg_override=theme.panel_alt, max_width=bw)
            bx -= 1
