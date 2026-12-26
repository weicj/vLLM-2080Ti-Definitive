#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency terminal UI primitives for the Launcher console.

The Launcher console needs richer interaction than the read-only monitor:
mouse clicks and wheel scrolling, UTF-8/Chinese wide-character layout, text
input, layered cards, and a reliable raw-terminal session.  Everything here
uses only the Python standard library so it works with the system Python or
the repository virtual environment.
"""

from __future__ import annotations

import math
import os
import re
import select
import shutil
import sys
import termios
import tty
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


# ---------------------------------------------------------------------------
# Themes and glyphs
# ---------------------------------------------------------------------------


ANSI16_PALETTE: tuple[str, ...] = (
    "#000000", "#800000", "#008000", "#808000",
    "#000080", "#800080", "#008080", "#c0c0c0",
    "#808080", "#ff0000", "#00ff00", "#ffff00",
    "#0000ff", "#ff00ff", "#00ffff", "#ffffff",
)


@dataclass(frozen=True, slots=True)
class Theme:
    name: str
    bg: str
    panel: str
    panel_alt: str
    panel_high: str
    edge: str
    line: str
    ink: str
    ink_soft: str
    muted: str
    faint: str
    accent: str
    accent2: str
    accent_text: str
    info: str
    ok: str
    ok_text: str
    warn: str
    danger: str
    accent_tint: str
    user_bubble: str
    assistant_bubble: str
    thought: str
    code: str
    ansi: bool = False


THEMES: dict[str, Theme] = {
    "dark": Theme(
        name="dark",
        bg="#0b0d10",
        panel="#12161c",
        panel_alt="#1a2028",
        panel_high="#222a35",
        edge="#334155",
        line="#28323f",
        ink="#f1f5f9",
        ink_soft="#cbd5e1",
        muted="#94a3b8",
        faint="#64748b",
        accent="#38bdf8",
        accent2="#818cf8",
        accent_text="#7dd3fc",
        info="#67e8f9",
        ok="#34d399",
        ok_text="#6ee7b7",
        warn="#fbbf24",
        danger="#fb7185",
        accent_tint="#172f3d",
        user_bubble="#162a36",
        assistant_bubble="#111820",
        thought="#c084fc",
        code="#7dd3fc",
    ),
    "aurora": Theme(
        name="aurora",
        bg="#080a12",
        panel="#0f1221",
        panel_alt="#171b33",
        panel_high="#1c2140",
        edge="#2d355c",
        line="#252b49",
        ink="#eceefe",
        ink_soft="#c3c7e6",
        muted="#8a8fb4",
        faint="#555b88",
        accent="#8b7cff",
        accent2="#38bdf8",
        accent_text="#b4aaff",
        info="#7dd3fc",
        ok="#34d399",
        ok_text="#6ee7b7",
        warn="#fbbf24",
        danger="#fb7185",
        accent_tint="#1d1b37",
        user_bubble="#17203c",
        assistant_bubble="#12162a",
        thought="#8a7fd8",
        code="#7dd3fc",
    ),
    "mint": Theme(
        name="mint",
        bg="#060d0d",
        panel="#0c1615",
        panel_alt="#122322",
        panel_high="#17302c",
        edge="#25443f",
        line="#1c3531",
        ink="#e9fbf5",
        ink_soft="#bfe8dd",
        muted="#82aaa1",
        faint="#4e6f69",
        accent="#2dd4bf",
        accent2="#60a5fa",
        accent_text="#7ff0dc",
        info="#7dd3fc",
        ok="#4ade80",
        ok_text="#86efac",
        warn="#fbbf24",
        danger="#fb7185",
        accent_tint="#12302a",
        user_bubble="#13312f",
        assistant_bubble="#0f211f",
        thought="#5eead4",
        code="#93c5fd",
    ),
    "ember": Theme(
        name="ember",
        bg="#0e0907",
        panel="#19110d",
        panel_alt="#251812",
        panel_high="#302017",
        edge="#4b3124",
        line="#38241b",
        ink="#fff2e8",
        ink_soft="#f0ccb5",
        muted="#b68f7a",
        faint="#7d5a48",
        accent="#fb923c",
        accent2="#f472b6",
        accent_text="#fdba74",
        info="#fdba74",
        ok="#4ade80",
        ok_text="#86efac",
        warn="#facc15",
        danger="#fb7185",
        accent_tint="#332016",
        user_bubble="#321c14",
        assistant_bubble="#21150f",
        thought="#fdba74",
        code="#f9a8d4",
    ),
    "nord": Theme(
        name="nord",
        bg="#2e3440",
        panel="#3b4252",
        panel_alt="#434c5e",
        panel_high="#4c566a",
        edge="#5e81ac",
        line="#434c5e",
        ink="#eceff4",
        ink_soft="#d8dee9",
        muted="#a3abbd",
        faint="#7b88a1",
        accent="#88c0d0",
        accent2="#81a1c1",
        accent_text="#8fbcbb",
        info="#88c0d0",
        ok="#a3be8c",
        ok_text="#b8d7a3",
        warn="#ebcb8b",
        danger="#bf616a",
        accent_tint="#3b4f5a",
        user_bubble="#3b4252",
        assistant_bubble="#343c4a",
        thought="#b48ead",
        code="#88c0d0",
    ),
    "tokyo": Theme(
        name="tokyo",
        bg="#1a1b26",
        panel="#24283b",
        panel_alt="#292e42",
        panel_high="#2f3549",
        edge="#3b4261",
        line="#2f3549",
        ink="#c0caf5",
        ink_soft="#a9b1d6",
        muted="#7982a9",
        faint="#565f89",
        accent="#7aa2f7",
        accent2="#bb9af7",
        accent_text="#7dcfff",
        info="#7dcfff",
        ok="#9ece6a",
        ok_text="#b9f27c",
        warn="#e0af68",
        danger="#f7768e",
        accent_tint="#283457",
        user_bubble="#28344c",
        assistant_bubble="#1f2335",
        thought="#bb9af7",
        code="#7dcfff",
    ),
    "gruvbox": Theme(
        name="gruvbox",
        bg="#1d2021",
        panel="#282828",
        panel_alt="#32302f",
        panel_high="#3c3836",
        edge="#504945",
        line="#3c3836",
        ink="#fbf1c7",
        ink_soft="#ebdbb2",
        muted="#a89984",
        faint="#7c6f64",
        accent="#fabd2f",
        accent2="#fe8019",
        accent_text="#fabd2f",
        info="#83a598",
        ok="#b8bb26",
        ok_text="#d5c47a",
        warn="#fabd2f",
        danger="#fb4934",
        accent_tint="#3a3428",
        user_bubble="#3a3326",
        assistant_bubble="#2a2825",
        thought="#d3869b",
        code="#8ec07c",
    ),
    "rose": Theme(
        name="rose",
        bg="#150c12",
        panel="#21131c",
        panel_alt="#2c1926",
        panel_high="#381f30",
        edge="#532d46",
        line="#3e2234",
        ink="#ffe8f3",
        ink_soft="#f3c8de",
        muted="#b58aa2",
        faint="#7b566c",
        accent="#f472b6",
        accent2="#c084fc",
        accent_text="#f9a8d4",
        info="#f0abfc",
        ok="#6ee7b7",
        ok_text="#a7f3d0",
        warn="#fcd34d",
        danger="#fb7185",
        accent_tint="#381d2f",
        user_bubble="#341a2b",
        assistant_bubble="#25141d",
        thought="#e879f9",
        code="#f9a8d4",
    ),
    "ocean": Theme(
        name="ocean",
        bg="#05131f",
        panel="#0a2032",
        panel_alt="#0f2c44",
        panel_high="#143954",
        edge="#1d4f73",
        line="#123149",
        ink="#e0f2fe",
        ink_soft="#bae6fd",
        muted="#7fa8c4",
        faint="#4d7896",
        accent="#38bdf8",
        accent2="#2dd4bf",
        accent_text="#7dd3fc",
        info="#67e8f9",
        ok="#34d399",
        ok_text="#6ee7b7",
        warn="#fbbf24",
        danger="#fb7185",
        accent_tint="#0f334d",
        user_bubble="#0f2f4a",
        assistant_bubble="#0a2236",
        thought="#5eead4",
        code="#7dd3fc",
    ),
    "amber": Theme(
        name="amber",
        bg="#120c05",
        panel="#1d1308",
        panel_alt="#2a1c0d",
        panel_high="#372512",
        edge="#573a1c",
        line="#3e2a14",
        ink="#fff4d6",
        ink_soft="#f5d9a6",
        muted="#b89863",
        faint="#80653d",
        accent="#f59e0b",
        accent2="#fbbf24",
        accent_text="#fcd34d",
        info="#fbbf24",
        ok="#84cc16",
        ok_text="#bef264",
        warn="#fde047",
        danger="#f87171",
        accent_tint="#3a2810",
        user_bubble="#34230d",
        assistant_bubble="#24170a",
        thought="#fbbf24",
        code="#fcd34d",
    ),
    "tty": Theme(
        name="tty",
        bg="#000000",
        panel="#000000",
        panel_alt="#000000",
        panel_high="#000080",
        edge="#00ffff",
        line="#008080",
        ink="#ffffff",
        ink_soft="#c0c0c0",
        muted="#808080",
        faint="#808080",
        accent="#00ffff",
        accent2="#0000ff",
        accent_text="#00ffff",
        info="#00ffff",
        ok="#00ff00",
        ok_text="#00ff00",
        warn="#ffff00",
        danger="#ff0000",
        accent_tint="#000080",
        user_bubble="#000080",
        assistant_bubble="#000000",
        thought="#ff00ff",
        code="#00ffff",
        ansi=True,
    ),
}

DEFAULT_THEME = "dark"
THEME_ORDER = [
    "dark",
    "aurora",
    "mint",
    "ember",
    "nord",
    "tokyo",
    "gruvbox",
    "rose",
    "ocean",
    "amber",
    "tty",
]


def get_theme(name: str | None) -> Theme:
    return THEMES.get(name or "", THEMES[DEFAULT_THEME])


@dataclass(frozen=True, slots=True)
class Glyphs:
    unicode: bool = True
    tl: str = "╭"
    tr: str = "╮"
    bl: str = "╰"
    br: str = "╯"
    h: str = "─"
    v: str = "│"
    bullet: str = "●"
    hollow: str = "○"
    marker: str = "▸"
    collapsed: str = "▸"
    expanded: str = "▾"
    arrow_right: str = "→"
    ellipsis: str = "…"
    dash: str = "—"
    cross: str = "×"
    check: str = "✓"
    spinner: str = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    blocks: str = "▁▂▃▄▅▆▇█"
    partial: str = " ▏▎▍▌▋▊▉█"
    scroll_track: str = "│"
    scroll_thumb: str = "█"
    scroll_thumb_alt: str = "▐"
    dot: str = "·"
    up: str = "↑"
    down: str = "↓"
    key_sep: str = "·"
    edit: str = "✎"
    folder: str = "▸"
    slash: str = "/"

    @classmethod
    def ascii(cls) -> "Glyphs":
        return cls(
            unicode=False,
            tl="+",
            tr="+",
            bl="+",
            br="+",
            h="-",
            v="|",
            bullet="*",
            hollow="o",
            marker=">",
            collapsed=">",
            expanded="v",
            arrow_right="->",
            ellipsis="...",
            dash="-",
            cross="x",
            check="+",
            spinner="|/-\\",
            blocks=" _.-~=*#",
            partial=" #",
            scroll_track="|",
            scroll_thumb="#",
            scroll_thumb_alt="#",
            dot="-",
            up="^",
            down="v",
            key_sep="-",
            edit="*",
            folder=">",
            slash="/",
        )


def choose_glyphs(encoding: str | None = None) -> Glyphs:
    encoding = encoding or getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        sample = "╭─│●▸▾…✓⠋▁█░"
        sample.encode(encoding)
        return Glyphs()
    except (LookupError, UnicodeEncodeError):
        return Glyphs.ascii()


def spinner_frame(t: float, glyphs: Glyphs) -> str:
    frames = glyphs.spinner
    if not frames:
        return "*"
    if len(frames) == 1:
        return frames
    return frames[int(t * 10) % len(frames)]


def resolve_color_mode(requested: str, stream: object | None = None) -> str:
    stream = stream if stream is not None else sys.stdout
    if requested == "never":
        return "none"
    is_tty = bool(getattr(stream, "isatty", lambda: False)())
    if requested == "always":
        if os.environ.get("COLORTERM", "").lower() in {"truecolor", "24bit"}:
            return "truecolor"
        if "truecolor" in os.environ.get("TERM", "").lower():
            return "truecolor"
        return "256"
    if os.environ.get("NO_COLOR") is not None:
        return "none"
    if not is_tty:
        return "none"
    term = os.environ.get("TERM", "")
    if term in {"", "dumb"}:
        return "none"
    if os.environ.get("COLORTERM", "").lower() in {"truecolor", "24bit"}:
        return "truecolor"
    if "truecolor" in term.lower() or "direct" in term.lower():
        return "truecolor"
    return "256"


# ---------------------------------------------------------------------------
# Styling and text measurement
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Style:
    fg: str | None = None
    bg: str | None = None
    bold: bool = False
    dim: bool = False
    italic: bool = False
    underline: bool = False
    reverse: bool = False

    def on(self, bg: str | None) -> "Style":
        if self.bg is not None or bg is None:
            return self
        return Style(
            self.fg,
            bg,
            self.bold,
            self.dim,
            self.italic,
            self.underline,
            self.reverse,
        )

    def replace(self, **kwargs: object) -> "Style":
        data = {
            "fg": self.fg,
            "bg": self.bg,
            "bold": self.bold,
            "dim": self.dim,
            "italic": self.italic,
            "underline": self.underline,
            "reverse": self.reverse,
        }
        data.update(kwargs)
        return Style(**data)


def st(
    fg: str | None = None,
    bg: str | None = None,
    bold: bool = False,
    dim: bool = False,
    italic: bool = False,
    underline: bool = False,
    reverse: bool = False,
) -> Style:
    return Style(fg, bg, bold, dim, italic, underline, reverse)


Segment = tuple[str, Style]
Line = list[Segment]


def parse_hex(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def mix_hex(a: str, b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    pa, pb = parse_hex(a), parse_hex(b)
    return "#" + "".join(
        f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb)
    )


def _build_xterm256_palette() -> list[tuple[int, int, int]]:
    levels = (0, 95, 135, 175, 215, 255)
    palette = [
        (levels[index // 36], levels[(index // 6) % 6], levels[index % 6])
        for index in range(216)
    ]
    palette.extend((8 + 10 * index,) * 3 for index in range(24))
    return palette


_XTERM256_PALETTE = _build_xterm256_palette()


def _xterm256(rgb: tuple[int, int, int]) -> int:
    """Map RGB to the nearest xterm-256 cube or grayscale-ramp color.

    Rounding each channel into the 6x6x6 cube turns every dark custom theme
    background into flat medium gray (#5f5f5f, index 59) because the cube has
    no dark steps.  Searching the full palette including the 24-step grayscale
    ramp keeps dark themes dark in 256-color terminals.
    """
    r, g, b = rgb
    best_index = 16
    best_distance = 3 * 255 * 255 + 1
    for offset, (pr, pg, pb) in enumerate(_XTERM256_PALETTE):
        distance = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if distance < best_distance:
            best_distance = distance
            best_index = 16 + offset
            if distance == 0:
                break
    return best_index


def _nearest_ansi16(rgb: tuple[int, int, int]) -> int:
    r, g, b = rgb
    return min(
        range(len(ANSI16_PALETTE)),
        key=lambda index: sum(
            (channel - target) ** 2
            for channel, target in zip((r, g, b), parse_hex(ANSI16_PALETTE[index]))
        ),
    )


class StyleRenderer:
    """Convert styles to ANSI SGR sequences (truecolor / 256 / none)."""

    def __init__(
        self,
        color_mode: str = "truecolor",
        default_bg: str | None = None,
        *,
        ansi: bool = False,
    ):
        self.color_mode = color_mode
        self.default_bg = default_bg
        self.ansi = ansi
        self._cache: dict[tuple[Style, str | None], str] = {}

    def _color(self, color: str | None, fg: bool) -> list[str]:
        if not color or self.color_mode == "none":
            return []
        if self.ansi:
            index = _nearest_ansi16(parse_hex(color))
            if index < 8:
                return [str((30 if fg else 40) + index)]
            return [str((90 if fg else 100) + index - 8)]
        prefix = "38" if fg else "48"
        if self.color_mode == "truecolor":
            r, g, b = parse_hex(color)
            return [f"{prefix};2;{r};{g};{b}"]
        return [f"{prefix};5;{_xterm256(parse_hex(color))}"]

    def code(self, style: Style, default_bg: str | None = None) -> str:
        if self.color_mode == "none":
            return ""
        bg = style.bg or default_bg or self.default_bg
        key = (
            Style(style.fg, bg, style.bold, style.dim, style.italic, style.underline, style.reverse),
            None,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        parts = ["0"]
        if style.bold:
            parts.append("1")
        if style.dim:
            parts.append("2")
        if style.italic:
            parts.append("3")
        if style.underline:
            parts.append("4")
        if style.reverse:
            parts.append("7")
        parts.extend(self._color(style.fg, fg=True))
        parts.extend(self._color(bg, fg=False))
        code = "\x1b[" + ";".join(parts) + "m"
        self._cache[key] = code
        return code


def char_width(ch: str) -> int:
    if not ch:
        return 0
    if ch == "\t":
        return 4
    if unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in {"W", "F"}:
        return 2
    return 1


def display_width(text: str) -> int:
    total = 0
    for ch in text:
        total += char_width(ch)
    return total


def clip_text(
    text: str,
    width: int,
    *,
    ellipsis: str = "…",
    pad: bool = False,
) -> str:
    if width <= 0:
        return ""
    if display_width(text) <= width:
        return text + (" " * (width - display_width(text)) if pad else "")
    ell_w = display_width(ellipsis)
    if ell_w >= width:
        ellipsis = ellipsis[:1] if width >= 1 else ""
        ell_w = display_width(ellipsis)
    limit = width - ell_w
    out: list[str] = []
    used = 0
    for ch in text:
        w = char_width(ch)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out) + ellipsis + (" " * (width - used - ell_w) if pad else "")


def pad_text(text: str, width: int, align: str = "left") -> str:
    if display_width(text) > width:
        text = clip_text(text, width)
    gap = max(0, width - display_width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def wrap_text(text: str, width: int, *, preserve_newlines: bool = True) -> list[str]:
    """Wrap text to display cells, handling wide CJK characters.

    Words are kept intact when they fit; long words are split at cell
    boundaries.  Runs of whitespace between words collapse to one space so a
    wrapped line never loses the separator between two words.
    """
    if width <= 0:
        return []
    if "	" in text:
        text = text.replace("	", "    ")
    text = text.replace("\r", "")

    def split_long_word(word: str) -> list[str]:
        chunks: list[str] = []
        current = ""
        current_w = 0
        for char in word:
            cw = char_width(char)
            if current and current_w + cw > width:
                chunks.append(current)
                current = ""
                current_w = 0
            current += char
            current_w += cw
        if current:
            chunks.append(current)
        return chunks or [""]

    def wrap_line(line: str) -> list[str]:
        if line == "":
            return [""]
        out: list[str] = []
        current = ""
        current_w = 0
        pending_space = False
        for piece in re.findall(r"\s+|\S+", line):
            if piece.isspace():
                if current:
                    pending_space = True
                continue
            word_w = display_width(piece)
            extra = (1 if pending_space and current else 0) + word_w
            if current and current_w + extra <= width:
                if pending_space:
                    current += " "
                    current_w += 1
                current += piece
                current_w += word_w
                pending_space = False
                continue
            if current:
                out.append(current.rstrip())
                current = ""
                current_w = 0
                pending_space = False
            if word_w <= width:
                current = piece
                current_w = word_w
            else:
                chunks = split_long_word(piece)
                out.extend(chunks[:-1])
                current = chunks[-1]
                current_w = display_width(current)
        if current or not out:
            out.append(current.rstrip())
        return out

    if preserve_newlines:
        paragraphs = text.split("\n")
    else:
        paragraphs = [text.replace("\n", " ")]
    lines: list[str] = []
    for paragraph in paragraphs:
        lines.extend(wrap_line(paragraph))
    return lines or [""]


def wrap_segments(
    segments: Sequence[Segment],
    width: int,
    *,
    first_prefix: Sequence[Segment] | None = None,
    prefix: Sequence[Segment] | None = None,
) -> list[Line]:
    """Wrap styled segments into lines of at most ``width`` cells.

    Supports explicit newlines in segment text and prefers space breaks for
    long Latin words while allowing CJK characters to break naturally.
    """
    if width <= 0:
        return []
    cells: list[tuple[str, Style]] = []
    for text, style in segments:
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\t":
                ch = "    "
            cells.append((ch, style))

    lines: list[Line] = []
    prefix_line = list(first_prefix or [])
    body_prefix = list(prefix if prefix is not None else first_prefix or [])
    cur: list[tuple[str, Style]] = list(prefix_line)
    cur_w = sum(display_width(t) for t, _ in cur)
    line_limit = width

    def flush(new_prefix: Sequence[Segment] | None = None) -> None:
        nonlocal cur, cur_w, line_limit
        # Trim trailing spaces before flushing.
        while cur and cur[-1][0] == " " and cur[-1][0] is not None:
            cur.pop()
        lines.append([(ch, style) for ch, style in cur if ch != ""])
        cur = [(t, style) for t, style in (new_prefix or [])]
        cur_w = sum(display_width(t) for t, _ in cur)
        line_limit = width

    index = 0
    while index < len(cells):
        ch, style = cells[index]
        if ch == "\n":
            flush(body_prefix)
            index += 1
            continue
        cw = char_width(ch)
        if cur_w + cw > width and cur:
            # Look back for a space break within the current line content.
            break_at = -1
            min_pos = max(0, len(cur) - max(8, width // 2))
            for pos in range(len(cur) - 1, min_pos - 1, -1):
                if cur[pos][0] == " ":
                    break_at = pos
                    break
            prefix_w = sum(display_width(t) for t, _ in body_prefix)
            if break_at > len(body_prefix) and break_at > 0:
                overflow = cur[break_at + 1 :]
                kept = cur[:break_at]
                cur = kept
                flush(body_prefix)
                for och, ost in overflow:
                    ocw = char_width(och)
                    if cur_w + ocw > width and cur:
                        flush(body_prefix)
                    cur.append((och, ost))
                    cur_w += ocw
                if cur_w + cw > width and cur:
                    flush(body_prefix)
                if ch != " " or cur:
                    cur.append((ch, style))
                    cur_w += cw
                index += 1
                continue
            flush(body_prefix)
            if ch == " ":
                index += 1
                continue
            if prefix_w + cw > width:
                # Extremely narrow pane; drop the prefix for content lines.
                body_prefix = []
                cur = []
                cur_w = 0
        if cw == 0 and cur:
            lch, lstyle = cur[-1]
            cur[-1] = (lch + ch, lstyle)
        else:
            cur.append((ch, style))
            cur_w += cw
        index += 1
    if cur or not lines:
        flush(None)
    return lines


def line_width(segments: Sequence[Segment]) -> int:
    return sum(display_width(text) for text, _ in segments)


def clip_segments(segments: Sequence[Segment], width: int) -> Line:
    if width <= 0:
        return []
    out: Line = []
    used = 0
    for text, style in segments:
        chunk: list[str] = []
        for ch in text:
            cw = char_width(ch)
            if used + cw > width:
                return out + ([(("".join(chunk), style))] if chunk else [])
            chunk.append(ch)
            used += cw
        if chunk:
            out.append(("".join(chunk), style))
    return out


def pad_line(segments: Sequence[Segment], width: int, bg: str | None = None) -> Line:
    out = list(clip_segments(segments, width))
    used = line_width(out)
    if used < width:
        out.append((" " * (width - used), Style(bg=bg)))
    return out


def left_right_segments(
    left: Sequence[Segment],
    right: Sequence[Segment],
    width: int,
    *,
    bg: str | None = None,
) -> Line:
    if width <= 0:
        return []
    rw = line_width(right)
    if rw > width:
        right = clip_segments(right, width)
        rw = line_width(right)
    max_left = max(0, width - rw - 1)
    left = clip_segments(left, max_left) if line_width(left) > max_left else list(left)
    lw = line_width(left)
    gap = max(0, width - lw - rw)
    return list(left) + [(" " * gap, Style(bg=bg))] + list(right)


# ---------------------------------------------------------------------------
# Canvas (cell grid) and mouse hit regions
# ---------------------------------------------------------------------------


@dataclass
class HitRegion:
    x: int
    y: int
    w: int
    h: int
    action: object
    data: object = None
    wheel: bool = False
    cursor: bool = True

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


@dataclass
class Cell:
    ch: str = " "
    style: Style = field(default_factory=Style)
    wide: bool = False
    cont: bool = False


class Canvas:
    """A fixed-size character-cell canvas with wide-character awareness."""

    def __init__(self, width: int, height: int, theme: Theme):
        self.width = max(1, width)
        self.height = max(1, height)
        self.theme = theme
        self.glyphs = Glyphs()
        blank = Style(bg=theme.bg)
        self.grid: list[list[Cell]] = [
            [Cell(" ", blank) for _ in range(self.width)]
            for _ in range(self.height)
        ]
        self.hits: list[HitRegion] = []

    def clear(self, bg: str | None = None) -> None:
        style = Style(bg=bg or self.theme.bg)
        for row in self.grid:
            for cell in row:
                cell.ch = " "
                cell.style = style
                cell.wide = False
                cell.cont = False
        self.hits.clear()

    def _inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _clear_cell(self, x: int, y: int, bg: str | None = None) -> None:
        if not self._inside(x, y):
            return
        cell = self.grid[y][x]
        if cell.cont and x > 0:
            prev = self.grid[y][x - 1]
            prev.ch = " "
            prev.wide = False
            prev.cont = False
        if cell.wide and x + 1 < self.width:
            nxt = self.grid[y][x + 1]
            nxt.ch = " "
            nxt.wide = False
            nxt.cont = False
        cell.ch = " "
        cell.wide = False
        cell.cont = False
        if bg is not None:
            cell.style = cell.style.replace(bg=bg)

    def fill(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        bg: str,
        fg: str | None = None,
        bold: bool = False,
        dim: bool = False,
    ) -> None:
        style = Style(fg=fg, bg=bg, bold=bold, dim=dim)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + w), min(self.height, y + h)
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                cell = self.grid[yy][xx]
                cell.ch = " "
                cell.style = style
                cell.wide = False
                cell.cont = False

    def _put_char(self, x: int, y: int, ch: str, style: Style, limit_x: int) -> int:
        if not self._inside(x, y) or x >= limit_x:
            return 0
        if ch == "\t":
            ch = " "
        cw = char_width(ch)
        if cw == 0:
            if x > 0:
                prev = self.grid[y][x - 1]
                if prev.ch:
                    prev.ch += ch
            return 0
        if x + cw > self.width or x + cw > limit_x:
            return 0
        self._clear_cell(x, y)
        if cw == 2:
            self._clear_cell(x + 1, y)
            self.grid[y][x] = Cell(ch, style, wide=True, cont=False)
            self.grid[y][x + 1] = Cell("", style, wide=False, cont=True)
        else:
            self.grid[y][x] = Cell(ch, style, wide=False, cont=False)
        return cw

    def put_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        fg: str | None = None,
        bg: str | None = None,
        bold: bool = False,
        dim: bool = False,
        italic: bool = False,
        underline: bool = False,
        reverse: bool = False,
        style: Style | None = None,
        max_width: int | None = None,
        ellipsis: bool = False,
    ) -> int:
        if text is None:
            return 0
        if style is None:
            style = Style(
                fg if fg is not None else self.theme.ink,
                bg if bg is not None else self.theme.bg,
                bold,
                dim,
                italic,
                underline,
                reverse,
            )
        elif style.bg is None:
            style = style.on(bg if bg is not None else self.theme.bg)
        limit = self.width if max_width is None else min(self.width, x + max_width)
        if ellipsis and max_width is not None and display_width(text) > max_width:
            text = clip_text(text, max_width, ellipsis=self.glyphs.ellipsis)
        used = 0
        for ch in text:
            if ch == "\n":
                return used
            if ch == "\r":
                continue
            adv = self._put_char(x + used, y, ch, style, limit)
            if adv == 0:
                if x + used < limit and char_width(ch) > 0:
                    break
            used += adv
        return used

    def put_segments(
        self,
        x: int,
        y: int,
        segments: Sequence[Segment],
        *,
        max_width: int | None = None,
        default_bg: str | None = None,
        clip: bool = True,
        ellipsis: bool = False,
    ) -> int:
        limit = self.width if max_width is None else min(self.width, x + max_width)
        if clip and max_width is not None:
            segments = clip_segments(segments, max_width)
            if ellipsis and line_width(segments) >= max_width:
                pass
        used = 0
        for text, style in segments:
            if text is None:
                continue
            style2 = style.on(default_bg or self.theme.bg)
            for ch in text:
                if ch == "\n":
                    return used
                if ch == "\r":
                    continue
                if ch == "\t":
                    ch = " "
                adv = self._put_char(x + used, y, ch, style2, limit)
                if adv == 0:
                    if x + used < limit and char_width(ch) > 0:
                        return used
                    continue
                used += adv
        return used

    def put_wrapped(
        self,
        x: int,
        y: int,
        text: str,
        width: int,
        *,
        fg: str | None = None,
        bg: str | None = None,
        bold: bool = False,
        dim: bool = False,
        italic: bool = False,
        style: Style | None = None,
        max_lines: int | None = None,
    ) -> int:
        lines = wrap_text(text, width)
        if max_lines is not None:
            lines = lines[:max_lines]
        for i, line in enumerate(lines):
            self.put_text(
                x,
                y + i,
                line,
                fg=fg,
                bg=bg,
                bold=bold,
                dim=dim,
                italic=italic,
                style=style,
                max_width=width,
            )
        return len(lines)

    def hline(
        self,
        x: int,
        y: int,
        width: int,
        *,
        fg: str,
        bg: str,
        glyphs: Glyphs | None = None,
    ) -> None:
        g = glyphs or self.glyphs
        self.put_text(x, y, g.h * max(0, width), fg=fg, bg=bg, max_width=width)

    def vline(
        self,
        x: int,
        y: int,
        height: int,
        *,
        fg: str,
        bg: str,
        glyphs: Glyphs | None = None,
    ) -> None:
        g = glyphs or self.glyphs
        for yy in range(y, y + height):
            self.put_text(x, yy, g.v, fg=fg, bg=bg)

    def card(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        title: str = "",
        title_segments: Sequence[Segment] | None = None,
        subtitle: str = "",
        subtitle_segments: Sequence[Segment] | None = None,
        bg: str | None = None,
        border: str | None = None,
        title_style: Style | None = None,
        subtitle_style: Style | None = None,
        glyphs: Glyphs | None = None,
        shadow: bool = False,
        accent_top: bool = False,
    ) -> None:
        if w < 2 or h < 2:
            return
        g = glyphs or self.glyphs
        theme = self.theme
        bg = bg or theme.panel
        border = border or theme.edge
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + w), min(self.height, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        self.fill(x0, y0, x1 - x0, y1 - y0, bg=bg)
        if shadow and y + h < self.height:
            for xx in range(x0 + 1, min(self.width, x1 + 1)):
                self._clear_cell(xx, y + h, self.theme.bg)
                self.grid[y + h][xx].style = Style(bg=mix_hex(theme.bg, "#000000", 0.35))
        border_style = Style(fg=border, bg=bg)
        corner = Style(fg=border, bg=bg)
        if accent_top:
            border_style = Style(fg=mix_hex(border, theme.accent, 0.35), bg=bg)
        # Edges
        for xx in range(x0 + 1, x1 - 1):
            self._clear_cell(xx, y0)
            self.grid[y0][xx] = Cell(g.h, border_style)
            self._clear_cell(xx, y0 + h - 1)
            if y0 + h - 1 < self.height:
                self.grid[y0 + h - 1][xx] = Cell(g.h, border_style)
        for yy in range(y0 + 1, y0 + h - 1):
            self._clear_cell(x0, yy)
            self.grid[yy][x0] = Cell(g.v, Style(fg=border, bg=bg))
            self._clear_cell(x1 - 1, yy)
            if x1 - 1 < self.width:
                self.grid[yy][x1 - 1] = Cell(g.v, Style(fg=border, bg=bg))
        self._set_ch(x0, y0, g.tl, corner)
        self._set_ch(x1 - 1, y0, g.tr, corner)
        self._set_ch(x0, y0 + h - 1, g.bl, corner)
        self._set_ch(x1 - 1, y0 + h - 1, g.br, corner)
        # Titles embedded into the top border.
        ts = title_style or Style(fg=theme.accent_text, bg=bg, bold=True)
        if title_segments is None:
            title_segments = [(title, ts)] if title else []
        sub_segments = subtitle_segments if subtitle_segments is not None else (
            [(subtitle, subtitle_style or Style(fg=theme.muted, bg=bg))] if subtitle else []
        )
        max_title = max(0, w - 6)
        title_segments = clip_segments(title_segments, max_title) if title_segments else []
        avail_sub = 0
        if sub_segments:
            tw = line_width(title_segments)
            avail_sub = max(0, w - 6 - tw - 2)
            if avail_sub < display_width(" " + "".join(t for t, _ in sub_segments)) and avail_sub < 6:
                sub_segments = []
            else:
                sub_segments = clip_segments(sub_segments, avail_sub)
        if title_segments:
            # Draw a short lead-in and a trailing dash so the title sits in the border.
            self.put_text(x0 + 1, y0, g.h, fg=border, bg=bg)
            self.put_text(x0 + 2, y0, " ", bg=bg)
            self.put_segments(x0 + 3, y0, title_segments, max_width=w - 5, default_bg=bg)
            title_end = x0 + 3 + line_width(title_segments)
            if title_end < x1 - 1:
                self.put_text(title_end, y0, " ", bg=bg)
        if sub_segments:
            sw = line_width(sub_segments)
            sx = max(x0 + 2, x1 - 2 - sw)
            if sx > x0 + 2:
                self.put_text(sx - 1, y0, " ", bg=bg)
            self.put_segments(sx, y0, sub_segments, max_width=sw, default_bg=bg)
            if sx + sw < x1 - 1:
                self.put_text(sx + sw, y0, " ", bg=bg)

    def _set_ch(self, x: int, y: int, ch: str, style: Style) -> None:
        if self._inside(x, y):
            self._clear_cell(x, y)
            self.grid[y][x] = Cell(ch, style)

    @staticmethod
    def content_rect(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
        """Inner rect with one cell of padding inside a card border."""
        return x + 2, y + 1, max(0, w - 4), max(0, h - 2)

    def add_hit(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        action: object,
        data: object = None,
        *,
        wheel: bool = False,
        cursor: bool = True,
    ) -> None:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.width, x + w), min(self.height, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        self.hits.append(
            HitRegion(x0, y0, x1 - x0, y1 - y0, action, data, wheel, cursor)
        )

    def hit_test(self, x: int, y: int) -> HitRegion | None:
        for region in reversed(self.hits):
            if region.contains(x, y) and not region.wheel:
                return region
        return None

    def wheel_test(self, x: int, y: int) -> HitRegion | None:
        for region in reversed(self.hits):
            if region.contains(x, y) and region.wheel:
                return region
        return None

    # -- drawing helpers ---------------------------------------------------

    def gradient_text(
        self,
        x: int,
        y: int,
        text: str,
        *,
        start: str,
        end: str,
        bg: str,
        bold: bool = True,
        t: float = 0.0,
        shimmer: bool = True,
        max_width: int | None = None,
    ) -> int:
        limit = self.width if max_width is None else min(self.width, x + max_width)
        count = max(1, len(text))
        position = ((t * 0.35) % 1.4 - 0.2) * count if shimmer else -999.0
        used = 0
        for i, ch in enumerate(text):
            fraction = i / max(1, count - 1)
            color = mix_hex(start, end, fraction)
            if shimmer:
                glow = math.exp(-((i - position) ** 2) / (2 * 3.2**2)) * 0.38
                if glow > 0.01:
                    color = mix_hex(color, "#ffffff", glow)
            adv = self._put_char(
                x + used,
                y,
                ch,
                Style(fg=color, bg=bg, bold=bold),
                limit,
            )
            if adv == 0:
                break
            used += adv
        return used

    def rule(
        self,
        x: int,
        y: int,
        width: int,
        *,
        bg: str,
        base: str | None = None,
        glow: str | None = None,
        t: float = 0.0,
        paused: bool = False,
        glyphs: Glyphs | None = None,
    ) -> None:
        g = glyphs or self.glyphs
        theme = self.theme
        base = base or theme.edge
        glow = glow or theme.accent2
        if paused:
            self.put_text(x, y, g.h * width, fg=mix_hex(base, theme.warn, 0.25), bg=bg, max_width=width)
            return
        pos = (t * max(2.0, width * 0.35)) % (width + 24) - 12
        for col in range(min(width, self.width - x)):
            dist = abs(col - pos)
            intensity = math.exp(-(dist * dist) / (2 * 5.0**2))
            color = mix_hex(base, glow, min(0.9, intensity * 0.9))
            self.put_text(x + col, y, g.h, fg=color, bg=bg, max_width=1)

    def sparkline(
        self,
        x: int,
        y: int,
        values: Sequence[float],
        width: int,
        *,
        bg: str,
        glyphs: Glyphs,
        start: str,
        end: str,
        t: float = 0.0,
        height: int = 1,
        peak: float | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            return
        if not values:
            self.put_text(x, y, glyphs.h * width, fg=self.theme.faint, bg=bg, max_width=width)
            return
        trimmed = list(values[-min(60, len(values)) :])
        if len(trimmed) > width:
            step = len(trimmed) / width
            resampled: list[float] = []
            for idx in range(width):
                lo = int(idx * step)
                hi = max(lo + 1, int((idx + 1) * step))
                resampled.append(max(trimmed[lo:hi]))
            trimmed = resampled
        high = max([peak or 0.0, *trimmed, 1e-9])
        blocks = glyphs.blocks
        levels = max(1, len(blocks) - 1)
        pad = width - len(trimmed)
        newest = len(trimmed) - 1
        for idx, value in enumerate(trimmed):
            col = pad + idx
            frac = max(0.0, min(1.0, value / high))
            level = int(round(frac * levels))
            ch = blocks[level]
            color = mix_hex(start, end, col / max(1, width - 1))
            if idx == newest:
                pulse = 0.5 + 0.5 * math.sin(t * 3.2)
                color = mix_hex(color, "#ffffff", 0.15 + 0.25 * pulse)
            for row in range(height):
                # Lower rows render only the peaks taller than the row threshold.
                threshold = (height - 1 - row) / max(1, height)
                if frac <= threshold and level == 0:
                    continue
                yy = y + row
                self.put_text(x + col, yy, ch, fg=color, bg=bg, max_width=1)

    def bar(
        self,
        x: int,
        y: int,
        width: int,
        fraction: float,
        *,
        bg: str,
        glyphs: Glyphs,
        start: str,
        end: str,
        empty: str | None = None,
        t: float = 0.0,
        shimmer: bool = True,
    ) -> None:
        if width <= 0:
            return
        fraction = max(0.0, min(1.0, fraction))
        if not glyphs.unicode:
            filled = int(round(fraction * width))
            self.put_text(x, y, "#" * filled, fg=start, bg=bg, max_width=width)
            if filled < width:
                self.put_text(x + filled, y, "-" * (width - filled), fg=empty or self.theme.faint, bg=bg, max_width=width - filled)
            return
        exact = fraction * width
        full = int(exact)
        rem = exact - full
        partial = ""
        if full < width and rem > 0.04:
            partial = glyphs.partial[min(len(glyphs.partial) - 1, int(round(rem * (len(glyphs.partial) - 1))))]
        pos = ((t * 0.5) % 1.2 - 0.1) * max(1, full) if shimmer else -999.0
        for col in range(width):
            color = mix_hex(start, end, col / max(1, width - 1))
            if col < full:
                ch = glyphs.blocks[-1]
                if shimmer:
                    glow = math.exp(-((col - pos) ** 2) / (2 * 3.0**2)) * 0.35
                    if glow > 0.01:
                        color = mix_hex(color, "#ffffff", glow)
            elif partial and col == full:
                ch = partial
            else:
                ch = "░"
                color = empty or self.theme.faint
            self.put_text(x + col, y, ch, fg=color, bg=bg, max_width=1)

    def waveform(
        self,
        x: int,
        y: int,
        values: Sequence[float],
        width: int,
        height: int,
        *,
        bg: str,
        glyphs: Glyphs,
        start: str,
        end: str,
        peak: float | None = None,
        max_samples: int = 60,
    ) -> None:
        """Draw a filled, multi-row waveform using stacked block glyphs."""
        if width <= 0 or height <= 0:
            return
        ramp = glyphs.blocks.strip() or "#"
        levels = len(ramp)
        track_char = ramp[0]
        track_color = self.theme.faint
        trimmed = [
            max(0.0, float(value))
            for value in list(values)[-max(1, max_samples) :]
        ]
        if not trimmed:
            self.put_text(
                x,
                y + height - 1,
                track_char * width,
                fg=track_color,
                bg=bg,
                max_width=width,
            )
            return
        if len(trimmed) > width:
            step = len(trimmed) / width
            resampled: list[float] = []
            for index in range(width):
                lo = int(index * step)
                hi = max(lo + 1, int((index + 1) * step))
                resampled.append(max(trimmed[lo:hi]))
            trimmed = resampled
        high = max([peak or 0.0, *trimmed, 1e-9])
        pad = width - len(trimmed)
        for col in range(width):
            if col < pad:
                continue
            frac = max(0.0, min(1.0, trimmed[col - pad] / high))
            if frac <= 0.0:
                self.put_text(
                    x + col,
                    y + height - 1,
                    track_char,
                    fg=track_color,
                    bg=bg,
                    max_width=1,
                )
                continue
            total = max(1, int(round(frac * height * levels)))
            color = mix_hex(start, end, 0.18 + 0.82 * frac)
            for row in range(height):
                from_bottom = height - 1 - row
                filled = total - from_bottom * levels
                if filled > 0:
                    ch = ramp[min(levels - 1, filled - 1)]
                    fg = color
                elif from_bottom == 0:
                    ch = track_char
                    fg = track_color
                else:
                    continue
                self.put_text(x + col, y + row, ch, fg=fg, bg=bg, max_width=1)

    def scrollbar(
        self,
        x: int,
        y: int,
        height: int,
        *,
        total: int,
        visible: int,
        top: int,
        bg: str,
        glyphs: Glyphs,
    ) -> None:
        if height <= 0:
            return
        if total <= visible:
            return
        track_color = self.theme.line
        thumb_color = self.theme.accent
        thumb_h = max(1, int(round(height * visible / max(1, total))))
        max_top = max(1, total - visible)
        thumb_y = y + int(round((height - thumb_h) * max(0, min(top, max_top)) / max_top))
        for row in range(height):
            yy = y + row
            if thumb_y <= yy < thumb_y + thumb_h:
                self.put_text(x, yy, glyphs.scroll_thumb_alt, fg=thumb_color, bg=bg, max_width=1)
            else:
                self.put_text(x, yy, glyphs.scroll_track, fg=track_color, bg=bg, max_width=1)

    def render(self, renderer: StyleRenderer, default_bg: str | None = None) -> list[str]:
        default_bg = default_bg or self.theme.bg
        rows: list[str] = []
        for cells in self.grid:
            if renderer.color_mode == "none":
                rows.append("".join(cell.ch for cell in cells if cell.ch != ""))
                continue
            pieces: list[str] = []
            last_code = "\x1b[0m"
            for cell in cells:
                if cell.ch == "":
                    continue
                code = renderer.code(cell.style, default_bg)
                if code != last_code:
                    pieces.append(code)
                    last_code = code
                pieces.append(cell.ch)
            pieces.append("\x1b[0m")
            rows.append("".join(pieces))
        return rows


# ---------------------------------------------------------------------------
# Input parsing (keyboard, UTF-8, SGR mouse, bracketed paste)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextEvent:
    text: str


@dataclass(frozen=True, slots=True)
class KeyEvent:
    key: str
    mods: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MouseEvent:
    kind: str  # press / release / drag / wheel_up / wheel_down
    x: int
    y: int
    button: int = 0
    mods: tuple[str, ...] = ()


class InputParser:
    """Incrementally parse terminal bytes into key/text/mouse events."""

    _mouse_re = re.compile(rb"^\x1b\[<(\d+);(\d+);(\d+)([Mm])")
    _paste_start = b"\x1b[200~"
    _paste_end = b"\x1b[201~"

    def __init__(self) -> None:
        self.buf = bytearray()

    @property
    def pending_escape(self) -> bool:
        return self.buf == bytearray(b"\x1b")

    def flush(self) -> list[object]:
        if self.buf == bytearray(b"\x1b"):
            self.buf.clear()
            return [KeyEvent("esc")]
        return []

    def feed(self, data: bytes) -> list[object]:
        if data:
            self.buf.extend(data)
        events: list[object] = []
        while self.buf:
            if self.buf[0] == 0x1B:
                consumed = self._parse_escape(events)
                if consumed == 0:
                    break
                continue
            byte = self.buf[0]
            if byte < 0x20 or byte == 0x7F:
                del self.buf[0]
                events.append(self._control_event(byte))
                continue
            length = self._utf8_length(byte)
            if length == 0:
                del self.buf[0]
                continue
            if len(self.buf) < length:
                break
            raw = bytes(self.buf[:length])
            del self.buf[:length]
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not text:
                continue
            events.append(TextEvent(text))
        return events

    @staticmethod
    def _utf8_length(byte: int) -> int:
        if byte < 0x80:
            return 1
        if 0xC2 <= byte <= 0xDF:
            return 2
        if 0xE0 <= byte <= 0xEF:
            return 3
        if 0xF0 <= byte <= 0xF4:
            return 4
        return 0

    @staticmethod
    def _mods_from_num(num: int) -> tuple[str, ...]:
        bits = max(0, num - 1)
        mods: list[str] = []
        if bits & 1:
            mods.append("shift")
        if bits & 2:
            mods.append("alt")
        if bits & 4:
            mods.append("ctrl")
        return tuple(mods)

    @staticmethod
    def _control_event(byte: int) -> object:
        mapping = {
            0x03: KeyEvent("ctrl-c"),
            0x09: KeyEvent("tab"),
            0x0D: KeyEvent("enter"),
            0x0A: KeyEvent("ctrl-j"),
            0x7F: KeyEvent("backspace"),
            0x08: KeyEvent("backspace"),
            0x15: KeyEvent("ctrl-u"),
            0x17: KeyEvent("ctrl-w"),
            0x0C: KeyEvent("ctrl-l"),
            0x01: KeyEvent("ctrl-a"),
            0x05: KeyEvent("ctrl-e"),
            0x02: KeyEvent("ctrl-b"),
            0x06: KeyEvent("ctrl-f"),
            0x0B: KeyEvent("ctrl-k"),
        }
        return mapping.get(byte, KeyEvent(f"ctrl-{byte}"))

    def _parse_escape(self, events: list[object]) -> int:
        data = bytes(self.buf)
        if len(data) == 1:
            return 0
        # Bracketed paste
        if data.startswith(self._paste_start):
            end = data.find(self._paste_end, len(self._paste_start))
            if end == -1:
                return 0
            content = data[len(self._paste_start) : end].decode("utf-8", "replace")
            del self.buf[: end + len(self._paste_end)]
            if content:
                events.append(TextEvent(content))
            return 1
        # SGR mouse
        match = self._mouse_re.match(data)
        if match:
            code, col, row, final = match.groups()
            del self.buf[: match.end()]
            self._emit_mouse(events, int(code), int(col), int(row), final == b"M")
            return 1
        if data.startswith(b"\x1b[<"):
            # Incomplete or malformed SGR mouse sequence.
            newline = data.find(b"M", 3)
            newline2 = data.find(b"m", 3)
            if newline == -1 and newline2 == -1:
                return 0
            del self.buf[:3]
            return 1
        if data.startswith(b"\x1b["):
            index = 2
            while index < len(data) and not (0x40 <= data[index] <= 0x7E):
                index += 1
            if index >= len(data):
                return 0
            seq = data[2 : index + 1].decode("latin1")
            del self.buf[: index + 1]
            event = self._csi_event(seq)
            if event is not None:
                events.append(event)
            return 1
        if data.startswith(b"\x1bO"):
            if len(data) < 3:
                return 0
            ch = chr(data[2])
            del self.buf[:3]
            event = self._ss3_event(ch)
            if event is not None:
                events.append(event)
            return 1
        # Alt + printable key
        if len(data) >= 2 and data[1] >= 0x20:
            length = self._utf8_length(data[1])
            if length == 0:
                del self.buf[:1]
                return 1
            if len(data) < 1 + length:
                return 0
            try:
                text = data[1 : 1 + length].decode("utf-8")
            except UnicodeDecodeError:
                text = ""
            del self.buf[: 1 + length]
            events.append(KeyEvent(text or "unknown", ("alt",)))
            return 1
        del self.buf[:1]
        events.append(KeyEvent("esc"))
        return 1

    def _emit_mouse(
        self,
        events: list[object],
        code: int,
        col: int,
        row: int,
        pressed: bool,
    ) -> None:
        x, y = max(0, col - 1), max(0, row - 1)
        base = code & 0x03
        if code & 64:
            kind = "wheel_up" if base == 0 else "wheel_down"
            events.append(MouseEvent(kind, x, y, base, ()))
            return
        mods: list[str] = []
        if code & 4:
            mods.append("shift")
        if code & 8:
            mods.append("alt")
        if code & 16:
            mods.append("ctrl")
        if code & 32:
            events.append(MouseEvent("drag" if pressed else "move", x, y, base, tuple(mods)))
            return
        events.append(MouseEvent("press" if pressed else "release", x, y, base, tuple(mods)))

    @staticmethod
    def _csi_event(seq: str) -> KeyEvent | None:
        if not seq:
            return None
        final = seq[-1]
        params = seq[:-1]
        mods: tuple[str, ...] = ()
        if ";" in params:
            parts = params.split(";")
            try:
                mod_num = int(parts[1])
                mods = InputParser._mods_from_num(mod_num)
            except (ValueError, IndexError):
                mods = ()
        simple = {
            "A": "up",
            "B": "down",
            "C": "right",
            "D": "left",
            "H": "home",
            "F": "end",
            "Z": "backtab",
        }
        if final in simple:
            return KeyEvent(simple[final], mods)
        if final == "~":
            code = params.split(";")[0]
            special = {
                "1": "home",
                "2": "insert",
                "3": "delete",
                "4": "end",
                "5": "pgup",
                "6": "pgdn",
                "7": "home",
                "8": "end",
            }
            if code in special:
                return KeyEvent(special[code], mods)
            return None
        return None

    @staticmethod
    def _ss3_event(ch: str) -> KeyEvent | None:
        mapping = {
            "A": "up",
            "B": "down",
            "C": "right",
            "D": "left",
            "H": "home",
            "F": "end",
            "P": "f1",
            "Q": "f2",
            "R": "f3",
            "S": "f4",
        }
        key = mapping.get(ch)
        return KeyEvent(key) if key else None


# ---------------------------------------------------------------------------
# Raw terminal session
# ---------------------------------------------------------------------------


class TerminalSession:
    """Alternate-screen session with mouse + bracketed paste enabled."""

    def __init__(self, stdin: object | None = None, stdout: object | None = None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout
        self.fd = self.stdin.fileno()
        self.old_attrs: list[object] | None = None
        self.active = False

    def __enter__(self) -> "TerminalSession":
        if not (self.stdin.isatty() and self.stdout.isatty()):
            return self
        self.old_attrs = termios.tcgetattr(self.fd)
        tty.setraw(self.fd)
        self.active = True
        self.write(
            "\x1b[?1049h"
            "\x1b[?25l"
            "\x1b[?1000h"
            "\x1b[?1006h"
            "\x1b[?2004h"
            "\x1b[2J\x1b[H"
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if not self.active:
            return
        try:
            self.write(
                "\x1b[?2004l"
                "\x1b[?1006l"
                "\x1b[?1000l"
                "\x1b[0m"
                "\x1b[?25h"
                "\x1b[?1049l"
            )
        finally:
            if self.old_attrs is not None:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_attrs)
            self.active = False

    def write(self, data: str) -> None:
        self.stdout.write(data)
        self.stdout.flush()

    def read(self, timeout: float) -> bytes:
        try:
            ready, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        except InterruptedError:
            return b""
        if not ready:
            return b""
        try:
            return os.read(self.fd, 65536)
        except OSError:
            return b""

    def size(self) -> tuple[int, int]:
        size = shutil.get_terminal_size(fallback=(110, 32))
        return max(40, size.columns), max(12, size.lines)


def screen_payload(lines: Sequence[str]) -> str:
    """Position and write every row without relying on newline translation."""
    parts: list[str] = []
    for index, line in enumerate(lines, start=1):
        parts.append(f"\x1b[{index};1H{line}")
    parts.append("\x1b[0m\x1b[J")
    return "".join(parts)


def render_plain_lines(canvas: Canvas, renderer: StyleRenderer | None = None) -> list[str]:
    renderer = renderer or StyleRenderer("none", canvas.theme.bg)
    return [line.rstrip() for line in canvas.render(renderer, canvas.theme.bg)]


# ---------------------------------------------------------------------------
# Text editing helpers
# ---------------------------------------------------------------------------


def word_left(text: str, cursor: int) -> int:
    index = cursor
    while index > 0 and text[index - 1].isspace():
        index -= 1
    while index > 0 and not text[index - 1].isspace():
        index -= 1
    return index


def word_right(text: str, cursor: int) -> int:
    index = cursor
    length = len(text)
    while index < length and text[index].isspace():
        index += 1
    while index < length and not text[index].isspace():
        index += 1
    return index


class TextBuffer:
    """Small editable text buffer used by inputs and modals."""

    def __init__(self, text: str = ""):
        self.text = text
        self.cursor = len(text)
        self.scroll_x = 0

    def set_text(self, text: str) -> None:
        self.text = text
        self.cursor = len(text)
        self.scroll_x = 0

    def insert(self, data: str) -> None:
        data = data.replace("\r\n", "\n").replace("\r", "\n")
        self.text = self.text[: self.cursor] + data + self.text[self.cursor :]
        self.cursor += len(data)

    def backspace(self) -> None:
        if self.cursor > 0:
            self.text = self.text[: self.cursor - 1] + self.text[self.cursor :]
            self.cursor -= 1

    def delete(self) -> None:
        if self.cursor < len(self.text):
            self.text = self.text[: self.cursor] + self.text[self.cursor + 1 :]

    def move_left(self) -> None:
        self.cursor = max(0, self.cursor - 1)

    def move_right(self) -> None:
        self.cursor = min(len(self.text), self.cursor + 1)

    def home(self) -> None:
        line_start = self.text.rfind("\n", 0, self.cursor) + 1
        self.cursor = line_start

    def end(self) -> None:
        line_end = self.text.find("\n", self.cursor)
        self.cursor = len(self.text) if line_end == -1 else line_end

    def word_left(self) -> None:
        self.cursor = word_left(self.text, self.cursor)

    def word_right(self) -> None:
        self.cursor = word_right(self.text, self.cursor)

    def clear(self) -> None:
        self.text = ""
        self.cursor = 0
        self.scroll_x = 0


def wrap_input(
    text: str,
    cursor: int,
    width: int,
    *,
    max_lines: int = 4,
) -> tuple[list[str], int, int]:
    """Wrap an input buffer and locate the cursor.

    Returns ``(visible_lines, cursor_row, cursor_col)`` where row/col are
    relative to the visible window.  The window scrolls vertically to keep
    the cursor line visible.
    """
    if width <= 0:
        return [""], 0, 0
    rows: list[list[tuple[str, int]]] = [[]]
    row_w = 0
    cur_row, cur_col = 0, 0
    for index, ch in enumerate(text):
        if ch == "\n":
            if index == cursor:
                cur_row, cur_col = len(rows) - 1, row_w
            rows.append([])
            row_w = 0
            continue
        cw = char_width(ch)
        if row_w + cw > width and rows[-1]:
            rows.append([])
            row_w = 0
        if index == cursor:
            cur_row, cur_col = len(rows) - 1, row_w
        rows[-1].append((ch, cw))
        row_w += cw
    if cursor >= len(text):
        cur_row, cur_col = len(rows) - 1, row_w
    line_texts = ["".join(ch for ch, _ in row) for row in rows]
    if len(line_texts) > max_lines:
        start = max(0, min(cur_row - (max_lines - 1), len(line_texts) - max_lines))
        end = start + max_lines
        return line_texts[start:end], cur_row - start, cur_col
    return line_texts, cur_row, cur_col


def draw_input_text(
    canvas: Canvas,
    x: int,
    y: int,
    width: int,
    buffer: TextBuffer,
    *,
    placeholder: str = "",
    bg: str,
    fg: str | None = None,
    placeholder_fg: str | None = None,
    focused: bool = True,
    max_lines: int = 3,
) -> int:
    """Draw an editable text buffer and custom cursor; returns rows used."""
    theme = canvas.theme
    lines, cur_row, cur_col = wrap_input(buffer.text, buffer.cursor, width, max_lines=max_lines)
    if not buffer.text and placeholder:
        canvas.put_text(
            x,
            y,
            clip_text(placeholder, width, ellipsis=canvas.glyphs.ellipsis),
            fg=placeholder_fg or theme.faint,
            bg=bg,
            max_width=width,
        )
        if focused:
            canvas.put_text(x, y, " ", fg=theme.ink, bg=mix_hex(bg, theme.accent, 0.55), reverse=True, max_width=1)
        return 1
    for row, line in enumerate(lines):
        canvas.put_text(x, y + row, line, fg=fg or theme.ink, bg=bg, max_width=width)
    if focused and 0 <= cur_row < len(lines):
        # Locate the character at the cursor to draw a reverse-video cell.
        line = lines[cur_row]
        if cur_col < display_width(line):
            # Find the char occupying cur_col.
            prefix = clip_text(line, cur_col, ellipsis="")
            ch = line[len(prefix)] if len(prefix) < len(line) else " "
            canvas.put_text(
                x + cur_col,
                y + cur_row,
                ch,
                fg=theme.bg,
                bg=theme.accent,
                max_width=max(1, char_width(ch)),
            )
        else:
            canvas.put_text(
                x + cur_col,
                y + cur_row,
                " ",
                fg=theme.bg,
                bg=theme.accent,
                max_width=1,
            )
    return max(1, len(lines))
