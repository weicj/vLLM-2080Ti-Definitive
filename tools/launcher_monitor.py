#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live, read-only CLI monitor for the vLLM 2080 Ti Launcher.

The monitor discovers Launcher-managed services from their PID/state files,
reads vLLM Prometheus counters from ``/metrics`` and tails the service logs.
It renders a full-screen terminal dashboard with per-route prefill/decode
throughput, recent completed requests reconstructed from counter deltas,
sparklines and engine health telemetry.

Only the Python standard library is used so the monitor works with either the
project virtual environment or the system Python.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import select
import shlex
import shutil
import signal
import sys
import termios
import threading
import time
import tty
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Palette and glyphs (dashboard dark theme, violet -> sky brand gradient)
# ---------------------------------------------------------------------------

BG = "#080a12"
PANEL = "#0f1221"
PANEL_ALT = "#171b33"
EDGE = "#2d355c"
LINE = "#252b49"
INK = "#eceefe"
INK_SOFT = "#c3c7e6"
MUTED = "#8a8fb4"
FAINT = "#555b88"
ACCENT = "#8b7cff"
ACCENT2 = "#38bdf8"
ACCENT_TEXT = "#b4aaff"
INFO_TEXT = "#7dd3fc"
OK = "#34d399"
OK_TEXT = "#6ee7b7"
WARN = "#fbbf24"
DANGER = "#fb7185"
ACCENT_TINT = "#1d1b37"

PREFILL_COLOR = ACCENT2
DECODE_COLOR = "#a78bfa"
TOTAL_COLOR = ACCENT_TEXT

SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
SPINNER_ASCII = "|/-\\"
QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"

# font8x8's digits (public domain), 2 x 2 pixels per character cell.
DIGITS = {
    "0": (0x3E, 0x63, 0x73, 0x7B, 0x6F, 0x67, 0x3E, 0x00),
    "1": (0x0C, 0x0E, 0x0C, 0x0C, 0x0C, 0x0C, 0x3F, 0x00),
    "2": (0x1E, 0x33, 0x30, 0x1C, 0x06, 0x33, 0x3F, 0x00),
    "3": (0x1E, 0x33, 0x30, 0x1C, 0x30, 0x33, 0x1E, 0x00),
    "4": (0x38, 0x3C, 0x36, 0x33, 0x7F, 0x30, 0x78, 0x00),
    "5": (0x3F, 0x03, 0x1F, 0x30, 0x30, 0x33, 0x1E, 0x00),
    "6": (0x1C, 0x06, 0x03, 0x1F, 0x33, 0x33, 0x1E, 0x00),
    "7": (0x3F, 0x33, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x00),
    "8": (0x1E, 0x33, 0x33, 0x1E, 0x33, 0x33, 0x1E, 0x00),
    "9": (0x1E, 0x33, 0x33, 0x3E, 0x30, 0x18, 0x0E, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C, 0x00),
    "-": (0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00),
}

UNICODE_BLOCKS = "▁▂▃▄▅▆▇█"
ASCII_BLOCKS = " _.-~=*#"
UNICODE_PARTIAL = " ▏▎▍▌▋▊▉█"
ASCII_PARTIAL = " #"
ASCII_TRANSLATE = str.maketrans(
    {
        "·": "-",
        "—": "-",
        "…": "...",
        "×": "x",
        "→": "->",
        "•": "*",
        "›": ">",
    }
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def parse_hex(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def mix_hex(a: str, b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    pa, pb = parse_hex(a), parse_hex(b)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def _build_xterm256_palette() -> list[tuple[int, int, int]]:
    levels = (0, 95, 135, 175, 215, 255)
    palette = [
        (levels[index // 36], levels[(index // 6) % 6], levels[index % 6])
        for index in range(216)
    ]
    palette.extend((8 + 10 * index,) * 3 for index in range(24))
    return palette


_XTERM256_PALETTE = _build_xterm256_palette()


def _xterm256(color: str) -> int:
    """Map a hex color to the nearest xterm-256 palette index.

    Including the grayscale ramp avoids mapping dark theme backgrounds to
    medium gray (index 59) in 256-color terminals.
    """
    r, g, b = parse_hex(color)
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


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def fmt_num(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:,.{decimals}f}"


def fmt_rate_compact(value: float | None) -> str:
    if value is None:
        return "—"
    value = max(0.0, value)
    if value >= 10000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    if value >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def fmt_int(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:,.0f}"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f} ms"
    if value >= 10:
        return f"{value:.1f} ms"
    return f"{value:.2f} ms"


def clip_text(text: str, width: int, ellipsis: str = "…") -> str:
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return ellipsis[:1] if ellipsis else " "
    cut = width - len(ellipsis)
    return text[: max(0, cut)] + ellipsis


@dataclass(frozen=True, slots=True)
class Glyphs:
    unicode: bool = True
    tl: str = "╭"
    tr: str = "╮"
    bl: str = "╰"
    br: str = "╯"
    h: str = "─"
    v: str = "│"
    blocks: str = UNICODE_BLOCKS
    partial: str = UNICODE_PARTIAL
    bullet: str = "●"
    marker: str = "▸"
    ellipsis: str = "…"
    dash: str = "—"
    up: str = "↑"
    down: str = "↓"
    pause: str = "❚❚"
    spinner: str = SPINNER

    @classmethod
    def ascii(cls) -> Glyphs:
        return cls(
            unicode=False,
            tl="+",
            tr="+",
            bl="+",
            br="+",
            h="-",
            v="|",
            blocks=ASCII_BLOCKS,
            partial=ASCII_PARTIAL,
            bullet="*",
            marker=">",
            ellipsis="...",
            dash="-",
            up="^",
            down="v",
            pause="||",
            spinner=SPINNER_ASCII,
        )


def choose_glyphs(encoding: str | None) -> Glyphs:
    if encoding and "utf" in encoding.lower():
        return Glyphs()
    try:
        "╭─│●▸…—↑↓".encode(encoding or "ascii")
        return Glyphs()
    except (LookupError, UnicodeEncodeError):
        return Glyphs.ascii()


# ---------------------------------------------------------------------------
# Metrics parsing and rate tracking
# ---------------------------------------------------------------------------

METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+(\S+)(?:\s+\S+)?$"
)

KNOWN_GAUGES = {
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_requests_waiting_by_reason",
    "vllm:kv_cache_usage_perc",
    "vllm:engine_sleep_state",
}
MAX_GAUGES = {"vllm:kv_cache_usage_perc", "vllm:engine_sleep_state"}


def canonical_metric(name: str) -> str:
    return name[:-6] if name.endswith("_total") else name


@dataclass
class MetricsData:
    counters: dict[str, float] = field(default_factory=dict)
    gauges: dict[str, float] = field(default_factory=dict)
    request_finished: dict[str, float] = field(default_factory=dict)
    cache_info: dict[str, str] = field(default_factory=dict)
    has_vllm: bool = False

    def counter(self, name: str) -> float | None:
        return self.counters.get(name)

    def gauge(self, name: str) -> float | None:
        return self.gauges.get(name)

    def hist_avg(self, name: str) -> float | None:
        count = self.counters.get(f"{name}_count")
        total = self.counters.get(f"{name}_sum")
        if count is None or total is None or count <= 0:
            return None
        return total / count

    @property
    def has_throughput_stats(self) -> bool:
        return any(
            key in self.counters or key in self.gauges
            for key in (
                "vllm:prompt_tokens",
                "vllm:prefill_computed_tokens",
                "vllm:generation_tokens",
                "vllm:request_success",
                "vllm:num_requests_running",
                "vllm:kv_cache_usage_perc",
            )
        )


def parse_prometheus(text: str) -> MetricsData:
    """Parse Prometheus exposition text into summed vLLM counters/gauges."""
    data = MetricsData()
    types: dict[str, str] = {}
    lines = text.splitlines()
    for raw in lines:
        if not raw.startswith("# TYPE "):
            continue
        parts = raw.split()
        if len(parts) >= 4:
            types[parts[2]] = parts[3]

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE_RE.match(line)
        if not match:
            continue
        name, labels, value_text = match.groups()
        try:
            value = float(value_text)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        base = canonical_metric(name)
        if not base.startswith("vllm:"):
            continue
        data.has_vllm = True
        if base == "vllm:cache_config_info" and labels:
            for label_key, label_value in re.findall(
                r'([A-Za-z0-9_]+)="([^"]*)"', labels
            ):
                data.cache_info.setdefault(label_key, label_value)
        metric_type = types.get(name) or types.get(base)
        if metric_type == "histogram" or name.endswith(("_bucket", "_sum", "_count")):
            data.counters[base] = data.counters.get(base, 0.0) + value
        elif metric_type == "gauge" or base in KNOWN_GAUGES:
            if base in MAX_GAUGES:
                previous = data.gauges.get(base)
                data.gauges[base] = value if previous is None else max(previous, value)
            elif base.endswith("_created"):
                previous = data.gauges.get(base)
                data.gauges[base] = value if previous is None else min(previous, value)
            else:
                data.gauges[base] = data.gauges.get(base, 0.0) + value
        else:
            data.counters[base] = data.counters.get(base, 0.0) + value
        if base == "vllm:request_success" and labels:
            reason = re.search(r'finished_reason="([^"]*)"', labels)
            if reason:
                key = reason.group(1)
                data.request_finished[key] = data.request_finished.get(key, 0.0) + value
    return data


class RateTracker:
    """Compute smooth counter rates over roughly one second."""

    def __init__(self, window: float = 1.0, max_samples: int = 12):
        self.window = window
        self.max_samples = max_samples
        self.samples: deque[tuple[float, dict[str, float]]] = deque(
            maxlen=max_samples
        )

    def reset(self) -> None:
        self.samples.clear()

    def update(self, now: float, counters: dict[str, float]) -> dict[str, float]:
        self.samples.append((now, dict(counters)))
        if len(self.samples) < 2:
            return {}
        candidates = [
            index
            for index, (stamp, _values) in enumerate(self.samples)
            if now - stamp >= self.window and stamp < now
        ]
        if candidates:
            base_stamp, base = self.samples[candidates[-1]]
        else:
            base_stamp, base = self.samples[0]
        dt = now - base_stamp
        if dt <= 0.05:
            return {}
        rates: dict[str, float] = {}
        for key, current in counters.items():
            if key not in base:
                continue
            delta = current - base[key]
            if delta < 0:  # counter reset (service restart)
                delta = 0.0
            rates[key] = delta / dt
        return rates


# ---------------------------------------------------------------------------
# Log parsing and service discovery
# ---------------------------------------------------------------------------

STATS_RE = re.compile(
    r"Avg prompt throughput:\s*(?P<prefill>[0-9]+(?:\.[0-9]+)?)\s*tokens/s"
    r".*?Avg generation throughput:\s*(?P<decode>[0-9]+(?:\.[0-9]+)?)\s*tokens/s"
    r".*?Running:\s*(?P<running>\d+)\s*reqs"
    r".*?Waiting:\s*(?P<waiting>\d+)\s*reqs"
    r".*?GPU KV cache usage:\s*(?P<kv>[0-9]+(?:\.[0-9]+)?)%"
    r".*?Prefix cache hit rate:\s*(?P<prefix>[0-9]+(?:\.[0-9]+)?)%"
)
LOG_TIMESTAMP_RE = re.compile(r"(?P<stamp>\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
SERVER_PORT_RE = re.compile(
    r"(?:Starting vLLM server|Uvicorn running)\s+on\s+http://[^:\s]+:(?P<port>\d+)"
)
HEADER_META_PATTERNS = {
    "served_name": re.compile(r"^\s*Served name:\s*(.+?)\s*$"),
    "model": re.compile(r"^\s*Model:\s*(.+?)\s*$"),
    "profile": re.compile(r"^\s*Profile:\s*(.+?)\s*$"),
    "mode": re.compile(r"^\s*Mode:\s*(.+?)\s*$"),
    "gpu_devices": re.compile(r"^\s*GPU devices:\s*(.+?)\s*$"),
    "layout": re.compile(r"^\s*Parallel layout:\s*(.+?)\s*$"),
    "port": re.compile(r"^\s*Port:\s*(\d+)\s*$"),
    "scope": re.compile(r"^\s*Scope:\s*(.+?)\s*$"),
    "image": re.compile(r"^\s*Image:\s*(.+?)\s*$"),
    "command": re.compile(r"^\s*Command:\s*(.+?)\s*$"),
}
KV_SIZE_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
KV_CONCURRENCY_RE = re.compile(r"Maximum concurrency:\s*([0-9.]+)x")
MAX_MODEL_LEN_RE = re.compile(r"--max-model-len\s+(\d+)")
MAX_NUM_SEQS_RE = re.compile(r"--max-num-seqs\s+(\d+)")
CMD_PORT_RE = re.compile(r"--port\s+(\d+)")
CMD_SERVED_RE = re.compile(r"--served-model-name\s+([^\s'\"\\]+)")
CMD_MODEL_RE = re.compile(r"--model\s+([^\s'\"\\]+)")


def clean_log_line(line: str) -> str:
    text = line.strip()
    text = re.sub(r"^\([^)]*\)\s*", "", text)
    text = re.sub(
        r"^(?:INFO|WARNING|ERROR|DEBUG|CRITICAL)\s+"
        r"(?:\d{2}-\d{2}\s+)?\d{2}:\d{2}:\d{2}\s+\[[^\]]+\]\s*",
        "",
        text,
    )
    return text


@dataclass
class SpeedSample:
    when: float
    prefill: float | None
    decode: float | None
    req: float | None = None
    running: int = 0
    waiting: int = 0
    kv: float | None = None
    prefix: float | None = None
    source: str = "live"
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            self.label = datetime.fromtimestamp(self.when).strftime("%H:%M:%S")

    @property
    def total(self) -> float | None:
        if self.prefill is None and self.decode is None:
            return None
        return (self.prefill or 0.0) + (self.decode or 0.0)


@dataclass
class HistoryPoint:
    when: float
    prefill: float
    decode: float
    total: float


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """One completed request (or a counter-delta activity window)."""

    when: float
    label: str
    finish: str
    count: int
    prompt_tokens: int
    reused_tokens: int
    prefill_tok_s: float | None
    output_tokens: int
    decode_tok_s: float | None
    ttft_ms: float | None
    took_s: float | None


@dataclass(frozen=True, slots=True)
class RequestTotals:
    since: float | None
    requests: int
    prompt_tokens: int
    reused_tokens: int
    output_tokens: int
    prefill_tok_s: float | None
    decode_tok_s: float | None
    ttft_ms: float | None
    took_s: float | None


def parse_log_stats_line(line: str, now_wall: float) -> SpeedSample | None:
    match = STATS_RE.search(line)
    if not match:
        return None
    stamp = None
    ts_match = LOG_TIMESTAMP_RE.search(line)
    if ts_match:
        try:
            when = datetime.strptime(
                f"{datetime.now().year}-{ts_match.group('stamp')}",
                "%Y-%m-%d %H:%M:%S",
            ).timestamp()
            if when > now_wall + 86400:
                when = datetime.strptime(
                    f"{datetime.now().year - 1}-{ts_match.group('stamp')}",
                    "%Y-%m-%d %H:%M:%S",
                ).timestamp()
            stamp = when
        except ValueError:
            stamp = None
    return SpeedSample(
        when=now_wall if stamp is None else stamp,
        prefill=float(match.group("prefill")),
        decode=float(match.group("decode")),
        running=int(match.group("running")),
        waiting=int(match.group("waiting")),
        kv=float(match.group("kv")),
        prefix=float(match.group("prefix")),
        source="log",
    )


def read_state_file(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result
    for raw in text.splitlines():
        if "=" not in raw or raw.lstrip().startswith("#"):
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip()
        try:
            parts = shlex.split(value, posix=True)
            value = parts[0] if len(parts) == 1 else " ".join(parts)
        except ValueError:
            value = value.strip("'\"")
        result[key] = value
    return result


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


@dataclass
class ServiceRef:
    name: str
    pid: int
    pid_file: Path
    container: str | None = None
    log_file: Path | None = None


def _same_pid_file(path: Path, state_pid_file: str) -> bool:
    if not state_pid_file:
        return False
    if str(path) == state_pid_file:
        return True
    try:
        return path.resolve() == Path(state_pid_file).resolve()
    except OSError:
        return path.name == Path(state_pid_file).name


def discover_services(
    log_dir: Path, state_file: Path
) -> tuple[list[ServiceRef], dict[str, str], int]:
    state = read_state_file(state_file)
    refs: list[ServiceRef] = []
    stale = 0
    if log_dir.is_dir():
        for pid_file in sorted(log_dir.glob("*.pid")):
            try:
                pid = int(pid_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                stale += 1
                continue
            if not pid_is_running(pid):
                stale += 1
                continue
            stem = pid_file.stem
            name = stem[5:] if stem.startswith("vllm-") else stem
            container = None
            container_file = Path(f"{pid_file}.container")
            try:
                container = container_file.read_text(encoding="utf-8").strip() or None
            except OSError:
                container = None
            log_file = None
            if _same_pid_file(pid_file, state.get("LAST_PID_FILE", "")):
                candidate = state.get("LAST_LOG_FILE", "")
                if candidate and Path(candidate).is_file():
                    log_file = Path(candidate)
            if log_file is None:
                candidates = sorted(
                    log_dir.glob(f"vllm-{name}-*.log"),
                    key=lambda item: item.stat().st_mtime if item.exists() else 0,
                    reverse=True,
                )
                if candidates:
                    log_file = candidates[0]
            refs.append(
                ServiceRef(
                    name=name,
                    pid=pid,
                    pid_file=pid_file,
                    container=container,
                    log_file=log_file,
                )
            )
    state_pid_file = state.get("LAST_PID_FILE", "")
    refs.sort(
        key=lambda ref: (
            0 if _same_pid_file(ref.pid_file, state_pid_file) else 1,
            ref.name.lower(),
        )
    )
    return refs, state, stale


def fetch_metrics_text(api_root: str, timeout: float = 0.45) -> str:
    url = f"{api_root.rstrip('/')}/metrics"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        url,
        headers={"Accept": "text/plain", "User-Agent": "vllm-launcher-monitor"},
    )
    with opener.open(request, timeout=timeout) as response:
        if getattr(response, "status", 200) != 200:
            raise RuntimeError(f"HTTP {response.status}")
        return response.read(4 * 1024 * 1024).decode("utf-8", "replace")


def _short_error(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    text = str(reason if reason is not None else exc)
    return text.replace("\n", " ").strip()[:120]


# ---------------------------------------------------------------------------
# Route state
# ---------------------------------------------------------------------------

TARGET_KEYS = (
    "prefill",
    "decode",
    "total",
    "req",
    "running",
    "waiting",
    "kv",
    "prefix",
    "peak_prefill",
    "peak_decode",
)


@dataclass
class SlotView:
    index: int
    active: bool
    context_tokens: float = 0.0
    max_context_tokens: int = 0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0


@dataclass
class RouteView:
    name: str
    display_name: str
    status: str = "starting"
    error: str | None = None
    pid: int = 0
    port: int | None = None
    api_root: str | None = None
    model: str | None = None
    profile: str | None = None
    mode: str | None = None
    layout: str | None = None
    log_file: str | None = None
    log_tail: str | None = None
    stats_disabled: bool = False
    kv_total: int | None = None
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    cache_blocks: int | None = None
    cache_block_size: int | None = None
    cache_dtype: str | None = None
    prefix_caching: bool = True
    kv_cache_max_concurrency: float | None = None
    prefix_hits: float = 0.0
    prefix_queries: float = 0.0
    cached_tokens: float = 0.0
    kv_used_tokens: float = 0.0
    context_total_tokens: float = 0.0
    slots: list[SlotView] = field(default_factory=list)
    prefill: float = 0.0
    decode: float = 0.0
    total: float = 0.0
    req_rate: float = 0.0
    running: float = 0.0
    waiting: float = 0.0
    kv: float = 0.0
    prefix: float = 0.0
    ttft_ms: float | None = None
    itl_ms: float | None = None
    avg_prompt: float | None = None
    avg_gen: float | None = None
    completed: float | None = None
    raw_prefill: float = 0.0
    raw_decode: float = 0.0
    peak_prefill: float = 0.0
    peak_decode: float = 0.0
    recent: list[SpeedSample] = field(default_factory=list)
    requests: list[RequestRecord] = field(default_factory=list)
    request_totals: RequestTotals | None = None
    history: list[HistoryPoint] = field(default_factory=list)
    log_only: bool = False


class RouteState:
    def __init__(
        self,
        ref: ServiceRef,
        state: dict[str, str],
        sample_interval: float = 0.5,
    ):
        self.ref = ref
        self.name = ref.name
        self.pid = ref.pid
        self.pid_file = ref.pid_file
        self.display_name = ref.name
        self.status = "starting"
        self.error: str | None = None
        self.port: int | None = None
        self.api_root: str | None = None
        self.model: str | None = None
        self.profile: str | None = None
        self.mode: str | None = None
        self.layout: str | None = None
        self.log_file = ref.log_file
        self.log_tail: str | None = None
        self.stats_disabled = False
        self.kv_total: int | None = None
        self.max_model_len: int | None = None
        self.max_num_seqs: int | None = None
        self.cache_blocks: int | None = None
        self.cache_block_size: int | None = None
        self.cache_dtype: str | None = None
        self.prefix_caching = True
        self.kv_cache_max_concurrency: float | None = None
        self.prefix_hits = 0.0
        self.prefix_queries = 0.0
        self.cached_tokens = 0.0
        self.targets: dict[str, float] = {key: 0.0 for key in TARGET_KEYS}
        self.disp: dict[str, float] = {key: 0.0 for key in TARGET_KEYS}
        self.ttft_ms: float | None = None
        self.itl_ms: float | None = None
        self.avg_prompt: float | None = None
        self.avg_gen: float | None = None
        self.completed: float | None = None
        self.sample_interval = max(0.1, float(sample_interval or 0.5))
        # Keep the display moving between polls instead of snapping most of
        # the way to a new target and then sitting still until the next one.
        self.smoothing_tau = max(0.25, min(2.0, self.sample_interval * 0.8))
        self.rate_tracker = RateTracker(window=1.0)
        self.history: deque[HistoryPoint] = deque(maxlen=240)
        self.recent: deque[SpeedSample] = deque(maxlen=96)
        self.requests: deque[RequestRecord] = deque(maxlen=240)
        self.request_totals: RequestTotals | None = None
        self._prev_counters: dict[str, float] | None = None
        self._prev_request_finished: dict[str, float] = {}
        self._first_metrics_wall: float | None = None
        self.last_history_mono = 0.0
        self.last_recent_mono = 0.0
        self.last_log_stat_mono = 0.0
        self.log_stream_seen = False
        self.startup_complete = False
        self.fail_count = 0
        self.log_inode: tuple[int, int] | None = None
        self.log_offset = 0
        self._apply_state_meta(state)
        if self.log_file is not None:
            self._initial_log_scan(time.monotonic(), time.time())

    # -- metadata ---------------------------------------------------------
    def _apply_state_meta(self, state: dict[str, str]) -> None:
        if not _same_pid_file(self.pid_file, state.get("LAST_PID_FILE", "")):
            return
        api_local = state.get("LAST_API_LOCAL", "")
        if api_local:
            root = api_local.rstrip("/")
            if root.endswith("/v1"):
                root = root[:-3]
            self.api_root = root
            match = re.search(r":(\d+)(?:/|$)", root)
            if match:
                self.port = int(match.group(1))
        served = state.get("SERVED_NAME", "")
        if served:
            self.display_name = served
        max_seqs = state.get("MAX_NUM_SEQS", "").strip()
        if max_seqs.isdigit() and int(max_seqs) > 0:
            self.max_num_seqs = int(max_seqs)
        max_len = state.get("MAX_MODEL_LEN", "").strip()
        if max_len.isdigit() and int(max_len) > 0:
            self.max_model_len = int(max_len)

    def _set_port(self, port: int) -> None:
        if port <= 0:
            return
        self.port = port
        self.api_root = f"http://127.0.0.1:{port}"

    def _parse_command(self, command: str) -> None:
        if "--disable-log-stats" in command:
            self.stats_disabled = True
        match = CMD_PORT_RE.search(command)
        if match:
            self._set_port(int(match.group(1)))
        match = CMD_SERVED_RE.search(command)
        if match:
            self.display_name = match.group(1)
        match = CMD_MODEL_RE.search(command)
        if match:
            self.model = match.group(1)
        match = MAX_MODEL_LEN_RE.search(command)
        if match:
            self.max_model_len = int(match.group(1))
        match = MAX_NUM_SEQS_RE.search(command)
        if match:
            self.max_num_seqs = int(match.group(1))

    def _apply_meta_line(self, line: str, now_wall: float) -> None:
        if not line.strip():
            return
        self.log_tail = clean_log_line(line)
        for key, pattern in HEADER_META_PATTERNS.items():
            match = pattern.match(line)
            if not match:
                continue
            value = match.group(1).strip()
            if key == "served_name":
                if value:
                    self.display_name = value
            elif key == "model":
                self.model = value
            elif key == "profile":
                self.profile = value
            elif key == "mode":
                self.mode = value
            elif key == "layout":
                self.layout = value
            elif key == "port":
                if value.isdigit():
                    self._set_port(int(value))
            elif key == "command":
                self._parse_command(value)
        if "--disable-log-stats" in line or "'disable_log_stats': True" in line:
            self.stats_disabled = True
        if "Application startup complete" in line or "Uvicorn running on" in line:
            self.startup_complete = True
        server_match = SERVER_PORT_RE.search(line)
        if server_match:
            self._set_port(int(server_match.group("port")))
            self.startup_complete = True
        kv_match = KV_SIZE_RE.search(line)
        if kv_match:
            try:
                self.kv_total = int(kv_match.group(1).replace(",", ""))
            except ValueError:
                pass
        if self.kv_cache_max_concurrency is None:
            conc_match = KV_CONCURRENCY_RE.search(line)
            if conc_match:
                try:
                    self.kv_cache_max_concurrency = float(conc_match.group(1))
                except ValueError:
                    pass
        if self.max_model_len is None:
            max_len = MAX_MODEL_LEN_RE.search(line)
            if max_len:
                self.max_model_len = int(max_len.group(1))

    # -- log tailing ------------------------------------------------------
    def _initial_log_scan(self, now_mono: float, now_wall: float) -> None:
        assert self.log_file is not None
        try:
            with self.log_file.open("rb") as handle:
                stat = os.fstat(handle.fileno())
                self.log_inode = (stat.st_dev, stat.st_ino)
                head = handle.read(64 * 1024).decode("utf-8", "replace")
                for line in head.splitlines():
                    self._apply_meta_line(line, now_wall)
                start = max(0, stat.st_size - 256 * 1024)
                handle.seek(start)
                tail = handle.read().decode("utf-8", "replace")
                self.log_offset = stat.st_size
        except OSError:
            return
        last_line = None
        seeds: list[SpeedSample] = []
        for line in tail.splitlines():
            if line.strip():
                last_line = line
            self._apply_meta_line(line, now_wall)
            sample = parse_log_stats_line(line, now_wall)
            if sample is not None:
                seeds.append(sample)
        if last_line:
            self.log_tail = clean_log_line(last_line)
        self.log_stream_seen = bool(seeds)
        if seeds:
            self.last_log_stat_mono = now_mono
            for sample in seeds[-60:]:
                self.history.append(
                    HistoryPoint(
                        sample.when,
                        sample.prefill or 0.0,
                        sample.decode or 0.0,
                        sample.total or 0.0,
                    )
                )
            for sample in seeds[-12:]:
                self.recent.append(sample)
            last = seeds[-1]
            self.targets["prefill"] = last.prefill or 0.0
            self.targets["decode"] = last.decode or 0.0
            self.targets["total"] = last.total or 0.0
            self.targets["running"] = float(last.running)
            self.targets["waiting"] = float(last.waiting)
            if last.kv is not None:
                self.targets["kv"] = last.kv
            if last.prefix is not None:
                self.targets["prefix"] = last.prefix
            self._update_target_peaks(now_wall)

    def update_log(self, now_mono: float, now_wall: float) -> None:
        if self.log_file is None:
            return
        try:
            stat = self.log_file.stat()
        except OSError:
            return
        inode = (stat.st_dev, stat.st_ino)
        if inode != self.log_inode or stat.st_size < self.log_offset:
            self._initial_log_scan(now_mono, now_wall)
            return
        if stat.st_size == self.log_offset:
            return
        lines_read = 0
        try:
            with self.log_file.open("rb") as handle:
                handle.seek(self.log_offset)
                while lines_read < 1000:
                    position = handle.tell()
                    raw = handle.readline()
                    if not raw:
                        break
                    if not raw.endswith(b"\n"):
                        handle.seek(position)
                        break
                    self.log_offset = handle.tell()
                    lines_read += 1
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if not line.strip():
                        continue
                    self.log_tail = clean_log_line(line)
                    self._apply_meta_line(line, now_wall)
                    sample = parse_log_stats_line(line, now_wall)
                    if sample is not None:
                        self._ingest_log_sample(sample, now_mono, now_wall)
        except OSError:
            return

    def _ingest_log_sample(
        self, sample: SpeedSample, now_mono: float, now_wall: float
    ) -> None:
        self.log_stream_seen = True
        self.last_log_stat_mono = now_mono
        if self.status == "live" or self.status == "stats-off":
            return
        if (
            self.recent
            and self.recent[-1].when == sample.when
            and self.recent[-1].prefill == sample.prefill
            and self.recent[-1].decode == sample.decode
        ):
            return
        self.recent.append(sample)
        self.history.append(
            HistoryPoint(
                sample.when,
                sample.prefill or 0.0,
                sample.decode or 0.0,
                sample.total or 0.0,
            )
        )
        self.targets["prefill"] = sample.prefill or 0.0
        self.targets["decode"] = sample.decode or 0.0
        self.targets["total"] = sample.total or 0.0
        self.targets["running"] = float(sample.running)
        self.targets["waiting"] = float(sample.waiting)
        self.targets["req"] = 0.0
        if sample.kv is not None:
            self.targets["kv"] = sample.kv
        if sample.prefix is not None:
            self.targets["prefix"] = sample.prefix
        self._update_target_peaks(now_wall)

    # -- live metrics -----------------------------------------------------
    def reset_rates(self) -> None:
        self.rate_tracker.reset()

    def _update_target_peaks(self, now_wall: float | None = None) -> None:
        recent_history = list(self.history)
        if now_wall is not None:
            windowed = [
                point
                for point in recent_history
                if point.when >= now_wall - 60.0
            ]
            if windowed:
                recent_history = windowed
        if recent_history:
            self.targets["peak_prefill"] = max(
                point.prefill for point in recent_history
            )
            self.targets["peak_decode"] = max(
                point.decode for point in recent_history
            )

    def apply_metrics(
        self, data: MetricsData, now_mono: float, now_wall: float
    ) -> None:
        rates = self.rate_tracker.update(now_mono, data.counters)
        running = data.gauge("vllm:num_requests_running") or 0.0
        waiting = data.gauge("vllm:num_requests_waiting") or 0.0
        self.targets["running"] = running
        self.targets["waiting"] = waiting
        kv_raw = data.gauge("vllm:kv_cache_usage_perc")
        if kv_raw is not None:
            kv_percent = kv_raw * 100.0 if kv_raw <= 1.0 else kv_raw
            self.targets["kv"] = clamp(kv_percent, 0.0, 100.0)
        if data.cache_info:
            info = data.cache_info
            for key, attr in (
                ("kv_cache_size_tokens", "kv_total"),
                ("num_gpu_blocks", "cache_blocks"),
                ("block_size", "cache_block_size"),
            ):
                raw_value = info.get(key, "")
                try:
                    parsed = int(float(raw_value))
                except ValueError:
                    continue
                if parsed > 0:
                    setattr(self, attr, parsed)
            dtype = info.get("cache_dtype", "").strip()
            if dtype:
                self.cache_dtype = dtype
            enabled = info.get("enable_prefix_caching", "").strip().lower()
            if enabled in {"true", "false"}:
                self.prefix_caching = enabled == "true"
            concurrency = info.get("kv_cache_max_concurrency", "")
            try:
                parsed_concurrency = float(concurrency)
            except ValueError:
                pass
            else:
                if parsed_concurrency > 0:
                    self.kv_cache_max_concurrency = parsed_concurrency
        hits = data.counter("vllm:prefix_cache_hits")
        queries = data.counter("vllm:prefix_cache_queries")
        if hits is not None:
            self.prefix_hits = max(0.0, hits)
        if queries is not None:
            self.prefix_queries = max(0.0, queries)
        cached = data.counter("vllm:prompt_tokens_cached")
        if cached is not None:
            self.cached_tokens = max(0.0, cached)

        prefix = None
        hits_rate = rates.get("vllm:prefix_cache_hits")
        queries_rate = rates.get("vllm:prefix_cache_queries")
        if hits_rate is not None and queries_rate is not None and queries_rate > 0:
            prefix = clamp(hits_rate / queries_rate * 100.0, 0.0, 100.0)
        else:
            hits = data.counter("vllm:prefix_cache_hits")
            queries = data.counter("vllm:prefix_cache_queries")
            if hits is not None and queries is not None and queries > 0:
                prefix = clamp(hits / queries * 100.0, 0.0, 100.0)
        if prefix is not None:
            self.targets["prefix"] = prefix

        ttft = data.hist_avg("vllm:time_to_first_token_seconds")
        itl = data.hist_avg("vllm:inter_token_latency_seconds")
        self.ttft_ms = ttft * 1000.0 if ttft is not None else None
        self.itl_ms = itl * 1000.0 if itl is not None else None
        self.avg_prompt = data.hist_avg("vllm:request_prompt_tokens")
        self.avg_gen = data.hist_avg("vllm:request_generation_tokens")
        self.completed = data.counter("vllm:request_success")

        prev_counters = self._prev_counters
        if prev_counters is None:
            self._first_metrics_wall = now_wall
        else:
            self._ingest_request_deltas(
                prev_counters, self._prev_request_finished, data, now_wall
            )
        self._prev_counters = dict(data.counters)
        self._prev_request_finished = dict(data.request_finished)
        self.request_totals = self._build_request_totals(data, now_wall)

        if not rates:
            return
        # Prefer the per-step computed-token counter so live prefill speed is
        # visible while a long prompt is still prefilling. prompt_tokens only
        # advances when the request emits its first token.
        prefill = rates.get("vllm:prefill_computed_tokens")
        if prefill is None:
            prefill = rates.get("vllm:prompt_tokens")
        decode = rates.get("vllm:generation_tokens")
        req_rate = rates.get("vllm:request_success")
        prefill_value = max(0.0, prefill or 0.0) if prefill is not None else 0.0
        decode_value = max(0.0, decode or 0.0) if decode is not None else 0.0
        req_value = max(0.0, req_rate or 0.0) if req_rate is not None else 0.0
        self.targets["prefill"] = prefill_value
        self.targets["decode"] = decode_value
        self.targets["total"] = prefill_value + decode_value
        self.targets["req"] = req_value
        self._record_live(
            now_mono,
            now_wall,
            prefill_value,
            decode_value,
            req_value,
            running,
            waiting,
            self.targets["kv"],
            prefix,
        )

    @staticmethod
    def _delta_value(
        data: MetricsData, prev: dict[str, float], key: str
    ) -> float | None:
        current = data.counters.get(key)
        before = prev.get(key)
        if current is None or before is None:
            return None
        delta = current - before
        if delta < 0:
            return None
        return delta

    @classmethod
    def _delta_or(
        cls,
        data: MetricsData,
        prev: dict[str, float],
        *keys: str,
    ) -> float | None:
        fallback: float | None = None
        for key in keys:
            value = cls._delta_value(data, prev, key)
            if value is None:
                continue
            if value > 0:
                return value
            if fallback is None:
                fallback = value
        return fallback

    @staticmethod
    def _normalize_finish_counts(
        counts: dict[str, int], total: int
    ) -> dict[str, int]:
        if not counts:
            return {"stop": max(1, total)}
        cleaned = {key: max(1, int(value)) for key, value in counts.items() if value > 0}
        if not cleaned:
            return {"stop": max(1, total)}
        current = sum(cleaned.values())
        if current == total:
            return cleaned
        if current < total:
            cleaned["stop"] = cleaned.get("stop", 0) + (total - current)
            return cleaned
        scaled = {
            key: max(1, int(round(value * total / current)))
            for key, value in cleaned.items()
        }
        diff = total - sum(scaled.values())
        largest = max(scaled, key=lambda key: scaled[key])
        while diff != 0:
            if diff > 0:
                scaled[largest] += diff
                diff = 0
            else:
                if scaled[largest] > 1:
                    scaled[largest] -= 1
                    diff += 1
                else:
                    other = next(
                        (key for key, value in scaled.items() if value > 1), None
                    )
                    if other is None:
                        break
                    scaled[other] -= 1
                    diff += 1
        return scaled

    def _ingest_request_deltas(
        self,
        prev: dict[str, float],
        prev_finished: dict[str, float],
        data: MetricsData,
        now_wall: float,
    ) -> None:
        success_now = data.counters.get("vllm:request_success")
        success_prev = prev.get("vllm:request_success")
        if success_now is not None and success_prev is not None:
            delta = success_now - success_prev
            if delta <= 0:
                return
            count = max(1, int(round(delta)))
        else:
            fallback = self._delta_or(
                data,
                prev,
                "vllm:e2e_request_latency_seconds_count",
                "vllm:request_prompt_tokens_count",
                "vllm:request_generation_tokens_count",
            )
            if fallback is None or fallback <= 0:
                return
            count = max(1, int(round(fallback)))

        prompt_total = (
            self._delta_or(
                data,
                prev,
                "vllm:request_prompt_tokens_sum",
                "vllm:prompt_tokens",
            )
            or 0.0
        )
        output_total = (
            self._delta_or(
                data,
                prev,
                "vllm:request_generation_tokens_sum",
                "vllm:generation_tokens",
            )
            or 0.0
        )
        reused_total = 0.0
        for key in ("vllm:prompt_tokens_cached", "vllm:prefix_cache_hits"):
            value = self._delta_value(data, prev, key)
            if value is not None and value > reused_total:
                reused_total = value
        if reused_total <= 0 and prompt_total > 0:
            computed = self._delta_value(
                data, prev, "vllm:request_prefill_kv_computed_tokens_sum"
            )
            if computed is not None:
                reused_total = max(0.0, prompt_total - computed)

        ttft_total = self._delta_value(
            data, prev, "vllm:time_to_first_token_seconds_sum"
        )
        prefill_time_total = self._delta_or(
            data,
            prev,
            "vllm:request_prefill_time_seconds_sum",
            "vllm:time_to_first_token_seconds_sum",
        )
        decode_time_total = self._delta_or(
            data,
            prev,
            "vllm:request_decode_time_seconds_sum",
            "vllm:inter_token_latency_seconds_sum",
        )
        duration_total = self._delta_or(
            data,
            prev,
            "vllm:e2e_request_latency_seconds_sum",
            "vllm:request_inference_time_seconds_sum",
        )
        if duration_total is not None:
            queue_total = self._delta_value(
                data, prev, "vllm:request_queue_time_seconds_sum"
            )
            if queue_total:
                duration_total += queue_total
        if not prompt_total:
            avg_prompt = data.hist_avg("vllm:request_prompt_tokens")
            if avg_prompt is not None:
                prompt_total = avg_prompt * count
        if not output_total:
            avg_output = data.hist_avg("vllm:request_generation_tokens")
            if avg_output is not None:
                output_total = avg_output * count
        if not ttft_total:
            avg_ttft = data.hist_avg("vllm:time_to_first_token_seconds")
            if avg_ttft is not None:
                ttft_total = avg_ttft * count
        if not prefill_time_total:
            avg_prefill = data.hist_avg("vllm:request_prefill_time_seconds")
            if avg_prefill is not None:
                prefill_time_total = avg_prefill * count
        if not decode_time_total:
            avg_decode = data.hist_avg("vllm:request_decode_time_seconds")
            if avg_decode is not None:
                decode_time_total = avg_decode * count
        if not duration_total:
            avg_e2e = data.hist_avg("vllm:e2e_request_latency_seconds")
            if avg_e2e is not None:
                duration_total = avg_e2e * count

        finish_counts: dict[str, int] = {}
        if data.request_finished:
            for reason, value in data.request_finished.items():
                delta = value - prev_finished.get(reason, 0.0)
                if delta >= 0.5:
                    finish_counts[reason] = max(1, int(round(delta)))
        finish_counts = self._normalize_finish_counts(finish_counts, count)

        prompt_avg = prompt_total / count
        reused_avg = min(prompt_avg, reused_total / count)
        output_avg = output_total / count
        read_avg = max(0.0, prompt_avg - reused_avg)
        prefill_rate: float | None = None
        if read_avg > 0 and prefill_time_total and prefill_time_total > 0:
            prefill_rate = read_avg * count / prefill_time_total
        elif prompt_avg > 0 and ttft_total and ttft_total > 0:
            prefill_rate = prompt_avg * count / ttft_total
        decode_rate: float | None = None
        if output_avg > 0 and decode_time_total and decode_time_total > 0:
            decode_rate = output_avg * count / decode_time_total
        elif (
            output_avg > 0
            and duration_total
            and duration_total > 0
            and ttft_total is not None
            and duration_total > ttft_total
        ):
            decode_rate = output_avg * count / (duration_total - ttft_total)
        ttft_ms = ttft_total / count * 1000.0 if ttft_total is not None else None
        took_s = duration_total / count if duration_total is not None else None
        label = datetime.fromtimestamp(now_wall).strftime("%H:%M:%S")
        for reason, reason_count in finish_counts.items():
            self.requests.append(
                RequestRecord(
                    when=now_wall,
                    label=label,
                    finish=reason,
                    count=reason_count,
                    prompt_tokens=max(0, int(round(prompt_avg))),
                    reused_tokens=max(0, int(round(reused_avg))),
                    prefill_tok_s=prefill_rate,
                    output_tokens=max(0, int(round(output_avg))),
                    decode_tok_s=decode_rate,
                    ttft_ms=ttft_ms,
                    took_s=took_s,
                )
            )

    @staticmethod
    def _counter_or(
        data: MetricsData, *keys: str
    ) -> float | None:
        for key in keys:
            value = data.counters.get(key)
            if value is not None:
                return value
        return None

    def _build_request_totals(
        self, data: MetricsData, now_wall: float
    ) -> RequestTotals:
        completed = data.counter("vllm:request_success")
        if completed is not None:
            requests = max(0, int(round(completed)))
        else:
            requests = sum(item.count for item in self.requests)
        created = data.gauge("vllm:request_success_created")
        if created is not None and created > 1_000_000_000:
            since = created
        else:
            since = self._first_metrics_wall or now_wall
        prompt_total = (
            self._counter_or(
                data, "vllm:request_prompt_tokens_sum", "vllm:prompt_tokens"
            )
            or 0.0
        )
        output_total = (
            self._counter_or(
                data,
                "vllm:request_generation_tokens_sum",
                "vllm:generation_tokens",
            )
            or 0.0
        )
        reused_total = 0.0
        for key in ("vllm:prompt_tokens_cached", "vllm:prefix_cache_hits"):
            value = self._counter_or(data, key)
            if value is not None and value > reused_total:
                reused_total = value
        if reused_total <= 0 and prompt_total > 0:
            computed = self._counter_or(
                data, "vllm:request_prefill_kv_computed_tokens_sum"
            )
            if computed is not None:
                reused_total = max(0.0, prompt_total - computed)
        prefill_time = self._counter_or(
            data,
            "vllm:request_prefill_time_seconds_sum",
            "vllm:time_to_first_token_seconds_sum",
        )
        decode_time = self._counter_or(
            data,
            "vllm:request_decode_time_seconds_sum",
            "vllm:inter_token_latency_seconds_sum",
        )
        e2e_total = self._counter_or(
            data,
            "vllm:e2e_request_latency_seconds_sum",
            "vllm:request_inference_time_seconds_sum",
        )
        ttft_total = self._counter_or(
            data, "vllm:time_to_first_token_seconds_sum"
        )
        read_total = max(0.0, prompt_total - min(prompt_total, reused_total))
        prefill_rate: float | None = None
        if read_total > 0 and prefill_time and prefill_time > 0:
            prefill_rate = read_total / prefill_time
        elif prompt_total > 0 and ttft_total and ttft_total > 0:
            prefill_rate = prompt_total / ttft_total
        decode_rate: float | None = None
        if output_total > 0 and decode_time and decode_time > 0:
            decode_rate = output_total / decode_time
        elif (
            output_total > 0
            and e2e_total
            and e2e_total > 0
            and ttft_total is not None
            and e2e_total > ttft_total
        ):
            decode_rate = output_total / (e2e_total - ttft_total)
        ttft_ms = (
            ttft_total / requests * 1000.0
            if ttft_total is not None and requests > 0
            else None
        )
        took_s = (
            e2e_total / requests if e2e_total is not None and requests > 0 else None
        )
        return RequestTotals(
            since=since,
            requests=requests,
            prompt_tokens=max(0, int(round(prompt_total))),
            reused_tokens=max(0, int(round(reused_total))),
            output_tokens=max(0, int(round(output_total))),
            prefill_tok_s=prefill_rate,
            decode_tok_s=decode_rate,
            ttft_ms=ttft_ms,
            took_s=took_s,
        )

    def _record_live(
        self,
        now_mono: float,
        now_wall: float,
        prefill: float,
        decode: float,
        req_rate: float,
        running: float,
        waiting: float,
        kv: float,
        prefix: float | None,
    ) -> None:
        sample_gap = max(0.1, self.sample_interval * 0.8)
        if now_mono - self.last_history_mono >= sample_gap:
            self.history.append(
                HistoryPoint(now_wall, prefill, decode, prefill + decode)
            )
            self.last_history_mono = now_mono
            self._update_target_peaks(now_wall)
        active = prefill + decode > 0.01 or req_rate > 0.0001
        if active and now_mono - self.last_recent_mono >= sample_gap:
            self.recent.append(
                SpeedSample(
                    when=now_wall,
                    prefill=prefill,
                    decode=decode,
                    req=req_rate,
                    running=round(running),
                    waiting=round(waiting),
                    kv=kv,
                    prefix=prefix,
                    source="live",
                    label=datetime.fromtimestamp(now_wall).strftime("%H:%M:%S"),
                )
            )
            self.last_recent_mono = now_mono

    # -- animation and snapshots -----------------------------------------
    def ease(self, dt: float, tau: float | None = None) -> None:
        tau = self.smoothing_tau if tau is None else max(0.05, tau)
        factor = 1.0 - math.exp(-max(0.0, dt) / tau)
        for key in TARGET_KEYS:
            current = self.disp.get(key, 0.0)
            target = self.targets.get(key, 0.0)
            self.disp[key] = current + (target - current) * factor

    def snap_display(self) -> None:
        for key in TARGET_KEYS:
            self.disp[key] = self.targets.get(key, 0.0)

    def view(self) -> RouteView:
        disp = self.disp
        recent = list(reversed(self.recent))
        requests = list(reversed(self.requests))
        kv = clamp(disp.get("kv", 0.0), 0.0, 100.0)
        running = max(0.0, disp.get("running", 0.0))
        active_slots = max(0, int(round(running)))
        max_context = self.max_model_len or 0
        kv_used_tokens = (
            (kv / 100.0) * self.kv_total if self.kv_total and kv > 0 else 0.0
        )
        if active_slots > 0:
            if kv_used_tokens > 0:
                context_total = kv_used_tokens
            else:
                avg_context = (self.avg_prompt or 0.0) + (self.avg_gen or 0.0)
                context_total = avg_context * active_slots
        else:
            context_total = 0.0
        context_per_slot = context_total / active_slots if active_slots else 0.0
        prefill = max(0.0, disp.get("prefill", 0.0))
        decode = max(0.0, disp.get("decode", 0.0))
        slot_count = min(8, max(active_slots, 1))
        prefill_per_slot = prefill / active_slots if active_slots else 0.0
        decode_per_slot = decode / active_slots if active_slots else 0.0
        slots = [
            SlotView(
                index=index + 1,
                active=index < active_slots,
                context_tokens=context_per_slot if index < active_slots else 0.0,
                max_context_tokens=max_context,
                prefill_tok_s=prefill_per_slot if index < active_slots else 0.0,
                decode_tok_s=decode_per_slot if index < active_slots else 0.0,
            )
            for index in range(slot_count)
        ]
        return RouteView(
            name=self.name,
            display_name=self.display_name,
            status=self.status,
            error=self.error,
            pid=self.pid,
            port=self.port,
            api_root=self.api_root,
            model=self.model,
            profile=self.profile,
            mode=self.mode,
            layout=self.layout,
            log_file=str(self.log_file) if self.log_file else None,
            log_tail=self.log_tail,
            stats_disabled=self.stats_disabled,
            kv_total=self.kv_total,
            max_model_len=self.max_model_len,
            max_num_seqs=self.max_num_seqs,
            cache_blocks=self.cache_blocks,
            cache_block_size=self.cache_block_size,
            cache_dtype=self.cache_dtype,
            prefix_caching=self.prefix_caching,
            kv_cache_max_concurrency=self.kv_cache_max_concurrency,
            prefix_hits=self.prefix_hits,
            prefix_queries=self.prefix_queries,
            cached_tokens=self.cached_tokens,
            kv_used_tokens=kv_used_tokens,
            context_total_tokens=context_total,
            slots=slots,
            prefill=max(0.0, disp.get("prefill", 0.0)),
            decode=max(0.0, disp.get("decode", 0.0)),
            total=max(0.0, disp.get("total", 0.0)),
            req_rate=max(0.0, disp.get("req", 0.0)),
            running=running,
            waiting=max(0.0, disp.get("waiting", 0.0)),
            kv=kv,
            prefix=clamp(disp.get("prefix", 0.0), 0.0, 100.0),
            ttft_ms=self.ttft_ms,
            itl_ms=self.itl_ms,
            avg_prompt=self.avg_prompt,
            avg_gen=self.avg_gen,
            completed=self.completed,
            raw_prefill=self.targets.get("prefill", 0.0),
            raw_decode=self.targets.get("decode", 0.0),
            peak_prefill=max(disp.get("peak_prefill", 0.0), 1e-9),
            peak_decode=max(disp.get("peak_decode", 0.0), 1e-9),
            recent=recent,
            requests=requests,
            request_totals=self.request_totals,
            history=list(self.history),
            log_only=self.status == "log",
        )


# ---------------------------------------------------------------------------
# Controller (discovery, polling, background thread)
# ---------------------------------------------------------------------------


class MonitorController:
    def __init__(self, log_dir: Path, state_file: Path, interval: float = 0.5):
        self.log_dir = log_dir
        self.state_file = state_file
        self.interval = max(0.1, interval)
        self.fetch_timeout = max(0.5, min(1.5, self.interval))
        self.lock = threading.RLock()
        self._poll_lock = threading.Lock()
        self.routes: dict[str, RouteState] = {}
        self.stale_pid_files = 0
        self.poll_count = 0
        self.last_poll_mono = 0.0
        self.last_error: str | None = None
        self.frozen = False
        self._stop = threading.Event()
        self._refresh = threading.Event()
        self._thread: threading.Thread | None = None

    def _discover_locked(self, now_mono: float, now_wall: float) -> None:
        refs, state, stale = discover_services(self.log_dir, self.state_file)
        new_routes: dict[str, RouteState] = {}
        for ref in refs:
            previous = self.routes.get(ref.name)
            if (
                previous is not None
                and previous.pid == ref.pid
                and previous.pid_file == ref.pid_file
            ):
                previous.ref = ref
                if ref.log_file is not None:
                    previous.log_file = ref.log_file
                new_routes[ref.name] = previous
            else:
                new_routes[ref.name] = RouteState(
                    ref, state, sample_interval=self.interval
                )
        self.routes = new_routes
        self.stale_pid_files = stale

    def _apply_fetch_locked(
        self,
        route: RouteState,
        data: MetricsData | None,
        error: str | None,
        now_mono: float,
        now_wall: float,
    ) -> None:
        if error is None and data is not None and data.has_throughput_stats:
            route.status = "live"
            route.error = None
            route.fail_count = 0
            route.apply_metrics(data, now_mono, now_wall)
            return
        if error is None and data is not None:
            route.fail_count = 0
            route.error = None
            if route.status == "live":
                route.reset_rates()
            if route.stats_disabled or route.startup_complete:
                route.status = "stats-off"
            else:
                route.status = "starting"
            for key in ("prefill", "decode", "total", "req", "running", "waiting", "kv", "prefix"):
                route.targets[key] = 0.0
            return
        route.fail_count += 1
        route.error = error or "metrics request failed"
        # A single scrape timeout should not clear the rolling rates or flip a
        # live route into log-fallback mode; tolerate one missed poll so the
        # animation keeps its cadence, and only fall back on repeated errors.
        if route.status == "live" and route.fail_count < 2:
            return
        if route.status == "live":
            route.reset_rates()
        if route.log_stream_seen:
            route.status = "log"
            return
        if route.status == "live" and route.fail_count < 2:
            return
        if route.startup_complete and route.fail_count >= 2:
            route.status = "unreachable"
            for key in ("prefill", "decode", "total", "req"):
                route.targets[key] = 0.0
        elif route.status != "stats-off":
            route.status = "starting"

    def poll_once(self, now_mono: float | None = None, now_wall: float | None = None) -> None:
        with self._poll_lock:
            now_mono = time.monotonic() if now_mono is None else now_mono
            now_wall = time.time() if now_wall is None else now_wall
            with self.lock:
                self._discover_locked(now_mono, now_wall)
                for route in self.routes.values():
                    route.update_log(now_mono, now_wall)
                targets = [
                    (name, route.api_root)
                    for name, route in self.routes.items()
                    if route.api_root
                ]
            results: dict[str, tuple[MetricsData | None, str | None]] = {}
            if targets:
                timeout = self.fetch_timeout
                if len(targets) == 1:
                    name, root = targets[0]
                    try:
                        text = fetch_metrics_text(root, timeout=timeout)
                    except Exception as exc:  # noqa: BLE001 - shown on screen
                        results[name] = (None, _short_error(exc))
                    else:
                        results[name] = (parse_prometheus(text), None)
                else:
                    workers = min(4, len(targets))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = {
                            pool.submit(fetch_metrics_text, root, timeout): name
                            for name, root in targets
                        }
                        for future in as_completed(futures):
                            name = futures[future]
                            try:
                                text = future.result()
                            except Exception as exc:  # noqa: BLE001 - shown on screen
                                results[name] = (None, _short_error(exc))
                            else:
                                results[name] = (parse_prometheus(text), None)
            with self.lock:
                for name, route in self.routes.items():
                    if name in results:
                        data, error = results[name]
                        self._apply_fetch_locked(
                            route, data, error, now_mono, now_wall
                        )
                self.poll_count += 1
                self.last_poll_mono = now_mono
                self.last_poll_wall = now_wall

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.frozen:
                self._refresh.wait(0.2)
                self._refresh.clear()
                continue
            started = time.monotonic()
            try:
                self.poll_once()
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 - keep the UI alive
                self.last_error = _short_error(exc)
            elapsed = time.monotonic() - started
            wait = self.interval - elapsed
            if wait < 0.05:
                # A slow scrape missed its slot; skip the missed tick instead
                # of immediately polling again and producing a backlog burst.
                wait = self.interval
            self._refresh.wait(wait)
            self._refresh.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="launcher-monitor-poll", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._refresh.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def request_refresh(self) -> None:
        self._refresh.set()

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            self.frozen = paused
            if not paused:
                for route in self.routes.values():
                    route.reset_rates()
                    route.last_history_mono = 0.0
        self.request_refresh()

    def views(self) -> list[RouteView]:
        with self.lock:
            return [route.view() for route in self.routes.values()]

    def route_names(self) -> list[str]:
        with self.lock:
            return list(self.routes.keys())

    def ease(self, dt: float) -> None:
        if self.frozen:
            return
        with self.lock:
            for route in self.routes.values():
                route.ease(dt)

    def snap_displays(self) -> None:
        with self.lock:
            for route in self.routes.values():
                route.snap_display()


# ---------------------------------------------------------------------------
# Segment rendering primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Style:
    fg: str | None = None
    bg: str | None = None
    bold: bool = False
    dim: bool = False

    def on(self, bg: str) -> Style:
        if self.bg is not None:
            return self
        return Style(self.fg, bg, self.bold, self.dim)


Segment = tuple[str, Style]
Line = list[Segment]


def txt(
    text: str,
    fg: str | None = None,
    bold: bool = False,
    dim: bool = False,
    bg: str | None = None,
) -> Line:
    return [(text, Style(fg, bg, bold, dim))] if text else []


def cat(*parts: object) -> Line:
    out: Line = []
    for part in parts:
        if not part:
            continue
        if isinstance(part, str):
            out.append((part, Style()))
        elif isinstance(part, list):
            out.extend(part)
        else:
            out.append(part)  # type: ignore[arg-type]
    return out


def line_width(line: Line) -> int:
    return sum(len(text) for text, _style in line)


def clip_line(line: Line, width: int) -> Line:
    if width <= 0:
        return []
    out: Line = []
    remaining = width
    for text, style in line:
        if remaining <= 0:
            break
        if len(text) <= remaining:
            out.append((text, style))
            remaining -= len(text)
        else:
            out.append((text[:remaining], style))
            remaining = 0
    return out


def pad_line(line: Line, width: int, bg: str | None = None) -> Line:
    out = clip_line(line, width)
    missing = width - line_width(out)
    if missing > 0:
        out.append((" " * missing, Style(bg=bg)))
    return out


def with_bg(line: Line, bg: str) -> Line:
    return [(text, style.on(bg)) for text, style in line if text]


def _fg_codes(color: str, mode: str) -> list[str]:
    if mode == "truecolor":
        r, g, b = parse_hex(color)
        return [f"38;2;{r};{g};{b}"]
    if mode == "256":
        return [f"38;5;{_xterm256(color)}"]
    return []


def _bg_codes(color: str, mode: str) -> list[str]:
    if mode == "truecolor":
        r, g, b = parse_hex(color)
        return [f"48;2;{r};{g};{b}"]
    if mode == "256":
        return [f"48;5;{_xterm256(color)}"]
    return []


class StyleRenderer:
    def __init__(
        self, mode: str, screen_bg: str = BG, *, ascii_only: bool = False
    ):
        self.mode = mode
        self.screen_bg = screen_bg
        self.ascii_only = ascii_only
        self._cache: dict[Style, str] = {}

    def code(self, style: Style) -> str:
        if self.mode == "none":
            return ""
        cached = self._cache.get(style)
        if cached is not None:
            return cached
        codes: list[str] = []
        if style.bold:
            codes.append("1")
        if style.dim:
            codes.append("2")
        if style.fg:
            codes.extend(_fg_codes(style.fg, self.mode))
        bg = style.bg or self.screen_bg
        if bg:
            codes.extend(_bg_codes(bg, self.mode))
        result = "\x1b[0;" + ";".join(codes) + "m" if codes else "\x1b[0m"
        self._cache[style] = result
        return result

    def render_line(self, line: Line) -> str:
        if self.ascii_only:
            line = [
                (text.translate(ASCII_TRANSLATE), style) for text, style in line
            ]
        if self.mode == "none":
            return "".join(text for text, _style in line)
        pieces: list[str] = []
        for text, style in line:
            if not text:
                continue
            pieces.append(self.code(style))
            pieces.append(text)
        pieces.append("\x1b[0m")
        return "".join(pieces)


def gradient_segments(
    text: str,
    start: str = ACCENT,
    end: str = ACCENT2,
    *,
    bold: bool = True,
    t: float = 0.0,
    shimmer: bool = True,
    dim: bool = False,
) -> Line:
    if not text:
        return []
    count = len(text)
    position = ((t * 0.35) % 1.4 - 0.2) * count if shimmer else -999.0
    out: Line = []
    for index, char in enumerate(text):
        fraction = index / max(1, count - 1)
        color = mix_hex(start, end, fraction)
        if shimmer:
            glow = math.exp(-((index - position) ** 2) / (2 * 3.2**2)) * 0.38
            if glow > 0.01:
                color = mix_hex(color, "#ffffff", glow)
        out.append((char, Style(color, None, bold, dim)))
    return out


def left_right(left: Line, right: Line, width: int) -> Line:
    if width <= 0:
        return []
    if line_width(right) > width:
        right = clip_line(right, width)
    max_left = max(0, width - line_width(right) - 1)
    if line_width(left) > max_left:
        left = clip_line(left, max_left)
    gap = max(0, width - line_width(left) - line_width(right))
    return cat(left, [(" " * gap, Style())], right)


def centered(line: Line, width: int, glyphs: Glyphs) -> Line:
    visible = line_width(line)
    if visible >= width:
        return clip_line(line, width)
    left = max(0, (width - visible) // 2)
    return cat([(" " * left, Style())], line)


# ---------------------------------------------------------------------------
# Dashboard components
# ---------------------------------------------------------------------------


def big_digits(value: str) -> list[str]:
    rows = [""] * 4
    for char in value:
        if char not in DIGITS:
            return []
        glyph = DIGITS[char]
        pixels = [[glyph[row] >> bit & 1 for bit in range(8)] for row in range(8)]
        cells = range(1, 2) if char == "." else range(4)
        for row_index, row in enumerate(range(0, 8, 2)):
            rows[row_index] += "".join(
                QUADRANTS[
                    pixels[row][2 * x]
                    | pixels[row][2 * x + 1] << 1
                    | pixels[row + 1][2 * x] << 2
                    | pixels[row + 1][2 * x + 1] << 3
                ]
                for x in cells
            )
    return rows


def fmt_big_rate(value: float) -> str | None:
    if value >= 10000:
        return None
    if value >= 1000:
        return f"{value:.0f}"
    return f"{value:.1f}"


def sparkline(
    values: list[float],
    width: int,
    *,
    glyphs: Glyphs,
    t: float = 0.0,
    peak: float | None = None,
) -> Line:
    if width <= 0:
        return []
    if not values:
        return [(" " * width, Style(bg=None))]
    trimmed = values[-min(60, len(values)) :]
    if len(trimmed) > width:
        step = len(trimmed) / width
        resampled: list[float] = []
        for index in range(width):
            start = int(index * step)
            end = max(start + 1, int((index + 1) * step))
            resampled.append(max(trimmed[start:end]))
        trimmed = resampled
    high = max([peak or 0.0, *trimmed, 1e-9])
    blocks = glyphs.blocks
    levels = len(blocks) - 1
    pad = width - len(trimmed)
    out: Line = [(" " * pad, Style())] if pad > 0 else []
    newest_index = len(trimmed) - 1
    for index, value in enumerate(trimmed):
        if value <= 0:
            out.append((blocks[0], Style(FAINT)))
            continue
        level = min(levels, max(1, round(value / high * levels)))
        color = mix_hex(ACCENT, ACCENT2, index / max(1, len(trimmed) - 1))
        if index == newest_index:
            pulse = 0.5 + 0.5 * math.sin(t * 6.0)
            color = mix_hex(color, "#ffffff", 0.18 + 0.22 * pulse)
        out.append((blocks[level], Style(color, bold=True)))
    return out


def waveform(
    values: list[float],
    width: int,
    rows: int,
    *,
    glyphs: Glyphs,
    start: str,
    end: str,
    peak: float | None = None,
    max_samples: int = 60,
) -> list[Line]:
    """Render a filled multi-row waveform as one Line per terminal row."""
    rows = max(1, rows)
    if width <= 0:
        return [[] for _ in range(rows)]
    ramp = glyphs.blocks.strip() or "#"
    levels = len(ramp)
    track_char = ramp[0]
    trimmed = [
        max(0.0, float(value))
        for value in list(values)[-max(1, max_samples) :]
    ]
    if not trimmed:
        line: Line = [(track_char * width, Style(FAINT))]
        return [line] + [[(" " * width, Style())] for _ in range(rows - 1)]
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
    out: list[Line] = [[] for _ in range(rows)]
    for col in range(width):
        if col < pad:
            for row in range(rows):
                out[row].append((" ", Style()))
            continue
        frac = max(0.0, min(1.0, trimmed[col - pad] / high))
        if frac <= 0.0:
            for row in range(rows):
                if row == rows - 1:
                    out[row].append((track_char, Style(FAINT)))
                else:
                    out[row].append((" ", Style()))
            continue
        total = max(1, int(round(frac * rows * levels)))
        color = mix_hex(start, end, 0.18 + 0.82 * frac)
        for row in range(rows):
            from_bottom = rows - 1 - row
            filled = total - from_bottom * levels
            if filled > 0:
                out[row].append((ramp[min(levels - 1, filled - 1)], Style(color, bold=True)))
            elif from_bottom == 0:
                out[row].append((track_char, Style(FAINT)))
            else:
                out[row].append((" ", Style()))
    return out


def _wave_header_line(
    label: str,
    current: float,
    peak: float,
    width: int,
    color: str,
    glyphs: Glyphs,
) -> Line:
    arrow = "↓" if "DECODE" in label else "↑"
    if not glyphs.unicode:
        arrow = "v" if arrow == "↓" else "^"
    left_text = f"{label} {arrow} {fmt_num(current)} tok/s"
    peak_text = f"peak {fmt_num(peak)} tok/s"
    if len(left_text) + len(peak_text) + 2 <= width:
        gap = width - len(left_text) - len(peak_text)
        return cat(
            (left_text, Style(color, bold=True)),
            (" " * gap, Style()),
            (peak_text, Style(FAINT)),
        )
    return [(clip_text(left_text, max(4, width), glyphs.ellipsis), Style(color, bold=True))]


def _append_route_waveforms(
    content: list[Line],
    route: RouteView,
    width: int,
    available: int,
    *,
    glyphs: Glyphs,
) -> bool:
    if width < 12 or available < 2:
        return False
    decode_vals = [max(0.0, float(point.decode or 0.0)) for point in route.history]
    prefill_vals = [max(0.0, float(point.prefill or 0.0)) for point in route.history]
    decode_peak = max(
        10.0,
        float(route.peak_decode or 0.0),
        max(decode_vals[-60:], default=0.0),
    )
    prefill_peak = max(
        100.0,
        float(route.peak_prefill or 0.0),
        max(prefill_vals[-60:], default=0.0),
    )
    if available >= 4:
        wave_rows = available - 2
        decode_rows = max(1, int(round(wave_rows * 0.62)))
        prefill_rows = max(1, wave_rows - decode_rows)
        if decode_rows + prefill_rows > wave_rows:
            decode_rows = max(1, wave_rows - 1)
            prefill_rows = max(1, wave_rows - decode_rows)
        content.append(
            _wave_header_line(
                "DECODE", route.decode, decode_peak, width, DECODE_COLOR, glyphs
            )
        )
        content.extend(
            waveform(
                decode_vals,
                width,
                decode_rows,
                glyphs=glyphs,
                start=DECODE_COLOR,
                end=ACCENT,
                peak=decode_peak,
            )
        )
        content.append(
            _wave_header_line(
                "PREFILL", route.prefill, prefill_peak, width, PREFILL_COLOR, glyphs
            )
        )
        content.extend(
            waveform(
                prefill_vals,
                width,
                prefill_rows,
                glyphs=glyphs,
                start=PREFILL_COLOR,
                end=ACCENT2,
                peak=prefill_peak,
            )
        )
        return True
    label_w = min(9, max(4, width // 8))
    wave_w = max(1, width - label_w)
    decode_line = waveform(
        decode_vals,
        wave_w,
        1,
        glyphs=glyphs,
        start=DECODE_COLOR,
        end=ACCENT,
        peak=decode_peak,
    )[0]
    prefill_line = waveform(
        prefill_vals,
        wave_w,
        1,
        glyphs=glyphs,
        start=PREFILL_COLOR,
        end=ACCENT2,
        peak=prefill_peak,
    )[0]
    content.append(
        cat(("DECODE ".ljust(label_w), Style(DECODE_COLOR, bold=True)), decode_line)
    )
    content.append(
        cat(("PREFILL".ljust(label_w), Style(PREFILL_COLOR, bold=True)), prefill_line)
    )
    return True


def smooth_bar(
    fraction: float,
    width: int,
    *,
    glyphs: Glyphs,
    start: str = ACCENT,
    end: str = ACCENT2,
    t: float = 0.0,
    shimmer: bool = True,
) -> Line:
    if width <= 0:
        return []
    fraction = clamp(fraction, 0.0, 1.0)
    if not glyphs.unicode:
        done = round(fraction * width)
        return [
            ("#" * done, Style(start, bold=True)),
            ("-" * (width - done), Style(FAINT)),
        ]
    exact = fraction * width
    full = int(exact)
    remainder = exact - full
    position = ((t * 0.55) % 1.5 - 0.25) * max(1, width)
    out: Line = []
    for index in range(width):
        if index < full:
            color = mix_hex(start, end, index / max(1, width - 1))
            if shimmer:
                glow = math.exp(-((index - position) ** 2) / (2 * 2.4**2)) * 0.32
                if glow > 0.01:
                    color = mix_hex(color, "#ffffff", glow)
            out.append(("█", Style(color, bold=True)))
        elif index == full and remainder > 0.04:
            partial_index = min(len(glyphs.partial) - 1, round(remainder * 8))
            color = mix_hex(start, end, index / max(1, width - 1))
            out.append((glyphs.partial[partial_index], Style(color, bold=True)))
        else:
            out.append(("░", Style(LINE)))
    return out


def panel(
    width: int,
    height: int,
    title: str,
    content: list[Line],
    glyphs: Glyphs,
    *,
    subtitle: str | None = None,
    bg: str = PANEL,
    border: str = EDGE,
    title_color: str = ACCENT_TEXT,
    t: float = 0.0,
) -> list[Line]:
    if width < 8 or height < 2:
        return [pad_line([], max(0, width), BG) for _ in range(max(0, height))]
    title = clip_text(title, max(4, width - 12), glyphs.ellipsis)
    left = cat(
        [(glyphs.tl, Style(border, bg))],
        [(glyphs.h, Style(border, bg))],
        [(" ", Style(None, bg))],
        (title, Style(title_color, bg, True)),
        [(" ", Style(None, bg))],
    )
    suffix: Line
    if subtitle:
        clipped_subtitle = clip_text(
            subtitle, max(0, width - line_width(left) - 8), glyphs.ellipsis
        )
    else:
        clipped_subtitle = ""
    if clipped_subtitle:
        suffix = cat(
            [(" ", Style(None, bg))],
            (clipped_subtitle, Style(MUTED, bg)),
            [(" ", Style(None, bg))],
            [(glyphs.h, Style(border, bg))],
            [(glyphs.tr, Style(border, bg))],
        )
    else:
        suffix = cat(
            [(glyphs.h, Style(border, bg))],
            [(glyphs.tr, Style(border, bg))],
        )
    fill = width - line_width(left) - line_width(suffix)
    if fill < 1:
        fill = 1
        # Drop the subtitle when the border no longer fits.
        suffix = cat(
            [(glyphs.h, Style(border, bg))],
            [(glyphs.tr, Style(border, bg))],
        )
        fill = width - line_width(left) - line_width(suffix)
    top = cat(
        left,
        [(glyphs.h * max(0, fill), Style(border, bg))],
        suffix,
    )
    top = pad_line(top, width, bg)
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)
    lines: list[Line] = [top]
    for index in range(inner_height):
        raw = content[index] if index < len(content) else []
        styled = with_bg(raw, bg)
        clipped = clip_line(styled, inner_width)
        padded = pad_line(clipped, inner_width, bg)
        row = cat(
            [(glyphs.v, Style(border, bg))],
            [(" ", Style(None, bg))],
            padded,
            [(" ", Style(None, bg))],
            [(glyphs.v, Style(border, bg))],
        )
        lines.append(pad_line(row, width, bg))
    bottom = cat(
        [(glyphs.bl, Style(border, bg))],
        [(glyphs.h * max(0, width - 2), Style(border, bg))],
        [(glyphs.br, Style(border, bg))],
    )
    lines.append(pad_line(bottom, width, bg))
    return lines


def shimmer_rule(width: int, t: float, paused: bool, glyphs: Glyphs) -> Line:
    if width <= 0:
        return []
    if paused:
        return [(glyphs.h * width, Style(EDGE))]
    position = (t * max(6.0, width * 0.32)) % (width + 24) - 12
    out: Line = []
    for index in range(width):
        distance = abs(index - position)
        glow = math.exp(-(distance * distance) / (2 * 6.0**2))
        color = mix_hex(EDGE, ACCENT2, glow * 0.9)
        out.append((glyphs.h, Style(color)))
    return out


def route_status(route: RouteView, t: float, glyphs: Glyphs) -> tuple[str, str]:
    if route.status == "live":
        pulse = 0.5 + 0.5 * math.sin(t * 4.0)
        return glyphs.bullet, mix_hex(OK, "#ffffff", 0.35 * pulse)
    if route.status == "log":
        return glyphs.bullet, ACCENT2
    if route.status == "starting":
        chars = glyphs.spinner
        return chars[int(t * 10) % len(chars)], WARN
    if route.status == "stats-off":
        return glyphs.bullet, WARN
    if route.status == "unreachable":
        return glyphs.bullet, DANGER
    return "○" if glyphs.unicode else "o", MUTED


def status_label(route: RouteView) -> tuple[str, str]:
    if route.status == "live":
        return "LIVE", OK
    if route.status == "log":
        return "LOG STREAM", ACCENT2
    if route.status == "starting":
        return "CONNECTING", WARN
    if route.status == "stats-off":
        return "METRICS OFF", WARN
    if route.status == "unreachable":
        return "UNREACHABLE", DANGER
    return "IDLE", MUTED


def activity_label(route: RouteView) -> tuple[str, str]:
    if route.status not in ("live", "log"):
        return ("idle", MUTED)
    if route.total <= 0.05 and route.running <= 0:
        return ("waiting for a request", MUTED)
    if route.decode > route.prefill * 0.5 and route.prefill > 0:
        return ("mixed prefill + decode", ACCENT_TEXT)
    if route.decode > 0.05:
        return ("decoding", DECODE_COLOR)
    if route.prefill > 0.05:
        return ("prefilling", PREFILL_COLOR)
    return ("active", OK)


def format_bar_row(
    label: str,
    value: float,
    peak: float,
    bar_width: int,
    color_start: str,
    color_end: str,
    *,
    glyphs: Glyphs,
    t: float,
    value_width: int = 9,
) -> Line:
    fraction = value / max(peak, 1e-9) if peak > 0 else 0.0
    bar = smooth_bar(
        fraction, bar_width, glyphs=glyphs, start=color_start, end=color_end, t=t
    )
    return cat(
        (label, Style(MUTED, bold=False)),
        ("  ", Style()),
        bar,
        ("  ", Style()),
        (f"{value:>{value_width},.1f}", Style(INK, bold=True)),
        (" tok/s", Style(MUTED)),
    )


# -- header and route strip -------------------------------------------------


def build_header(
    routes: list[RouteView],
    selected: int,
    inner_width: int,
    t: float,
    wall_now: float,
    paused: bool,
    glyphs: Glyphs,
) -> list[Line]:
    left = cat(
        gradient_segments("VLLM 2080 Ti", ACCENT, ACCENT2, bold=True, t=t),
        [("  ·  LIVE MONITOR", Style(MUTED, bold=False))],
    )
    live_routes = sum(1 for route in routes if route.status == "live")
    log_routes = sum(1 for route in routes if route.status == "log")
    starting = sum(1 for route in routes if route.status == "starting")
    if paused:
        badge = cat(
            (glyphs.pause + " ", Style(WARN, bold=True)),
            ("PAUSED", Style(WARN, bold=True)),
        )
    elif not routes:
        badge = cat((glyphs.bullet + " ", Style(MUTED)), ("IDLE", Style(MUTED, bold=True)))
    elif live_routes or log_routes:
        pulse = 0.5 + 0.5 * math.sin(t * 4.0)
        color = mix_hex(OK, "#ffffff", 0.25 * pulse)
        label = f"LIVE {live_routes + log_routes}/{len(routes)}"
        badge = cat((glyphs.bullet + " ", Style(color, bold=True)), (label, Style(OK, bold=True)))
    elif starting:
        chars = glyphs.spinner
        badge = cat(
            (chars[int(t * 10) % len(chars)] + " ", Style(WARN, bold=True)),
            ("CONNECTING", Style(WARN, bold=True)),
        )
    elif any(route.status == "stats-off" for route in routes):
        badge = cat((glyphs.bullet + " ", Style(WARN, bold=True)), ("METRICS OFF", Style(WARN, bold=True)))
    elif any(route.status == "unreachable" for route in routes):
        badge = cat((glyphs.bullet + " ", Style(DANGER, bold=True)), ("UNREACHABLE", Style(DANGER, bold=True)))
    else:
        badge = cat((glyphs.bullet + " ", Style(WARN, bold=True)), ("IDLE", Style(WARN, bold=True)))
    clock = datetime.fromtimestamp(wall_now).strftime("%H:%M:%S")
    right = cat(
        badge,
        ("   ", Style()),
        (clock, Style(INK_SOFT, bold=True)),
        ("  ", Style()),
    )
    first = pad_line(left_right(left, right, inner_width), inner_width, None)
    rule = pad_line(shimmer_rule(inner_width, t, paused, glyphs), inner_width, None)
    return [first, rule, build_route_strip(routes, selected, inner_width, t, glyphs)]


def _chip(
    route: RouteView,
    index: int,
    selected: bool,
    name_width: int,
    t: float,
    glyphs: Glyphs,
) -> Line:
    status_char, status_color = route_status(route, t, glyphs)
    name = clip_text(route.display_name or route.name, name_width, glyphs.ellipsis)
    live_like = route.status in ("live", "log")
    prefill = fmt_rate_compact(route.prefill) if live_like else "--"
    decode = fmt_rate_compact(route.decode) if live_like else "--"
    marker = glyphs.marker if selected else " "
    base_bg = ACCENT_TINT if selected else PANEL
    index_color = ACCENT_TEXT if selected else MUTED
    name_color = INK if selected else MUTED
    parts = [
        (" ", Style(None, base_bg)),
        (marker, Style(ACCENT if selected else FAINT, base_bg, True)),
        (f" {index + 1} ", Style(index_color, base_bg, True)),
        (name.ljust(name_width), Style(name_color, base_bg, selected)),
        ("  ", Style(None, base_bg)),
        (glyphs.down + " ", Style(DECODE_COLOR, base_bg, selected)),
        (f"{decode:>5}", Style(DECODE_COLOR if live_like else MUTED, base_bg, True)),
        ("  ", Style(None, base_bg)),
        (glyphs.up + " ", Style(PREFILL_COLOR, base_bg, selected)),
        (f"{prefill:>5}", Style(PREFILL_COLOR if live_like else MUTED, base_bg, True)),
        (" ", Style(None, base_bg)),
        (status_char, Style(status_color, base_bg, True)),
        (" ", Style(None, base_bg)),
    ]
    return parts


def build_route_strip(
    routes: list[RouteView],
    selected: int,
    inner_width: int,
    t: float,
    glyphs: Glyphs,
) -> Line:
    if not routes:
        left = cat(
            (" ROUTE  ", Style(MUTED, bold=True)),
            ("no managed service running", Style(FAINT)),
        )
        return pad_line(left, inner_width, None)
    selected = max(0, min(selected, len(routes) - 1))
    right_text: Line = []
    if len(routes) == 1:
        route = routes[0]
        pieces = []
        if route.port:
            pieces.append(f":{route.port}")
        if route.layout:
            pieces.append(route.layout.replace(" x ", "x"))
        if route.mode:
            pieces.append(route.mode)
        if pieces:
            right_text = cat(("  ", Style()), (" · ".join(pieces), Style(FAINT)))
    else:
        total_prefill = sum(
            route.prefill for route in routes if route.status in ("live", "log")
        )
        total_decode = sum(
            route.decode for route in routes if route.status in ("live", "log")
        )
        right_text = cat(
            ("  ", Style()),
            ("TOTAL ", Style(FAINT)),
            (glyphs.down + " ", Style(DECODE_COLOR)),
            (fmt_rate_compact(total_decode), Style(DECODE_COLOR, bold=True)),
            ("  ", Style()),
            (glyphs.up + " ", Style(PREFILL_COLOR)),
            (fmt_rate_compact(total_prefill), Style(PREFILL_COLOR, bold=True)),
        )
    right_width = line_width(right_text)
    available = inner_width - (right_width if inner_width >= 70 else 0)
    for name_width in (22, 18, 14, 11, 8, 5):
        chips = cat(*[
            _chip(route, index, index == selected, name_width, t, glyphs)
            for index, route in enumerate(routes)
        ])
        if line_width(chips) <= available:
            return pad_line(left_right(chips, right_text, inner_width), inner_width, None)
    # Many routes: show a window around the selected route.
    window: list[Line] = []
    names = [route.name for route in routes]
    shown = {selected}
    for offset in range(1, len(routes)):
        for candidate in (selected - offset, selected + offset):
            if 0 <= candidate < len(routes) and len(shown) < 4:
                shown.add(candidate)
        if len(shown) >= 4:
            break
    for index in sorted(shown):
        window.append(_chip(routes[index], index, index == selected, 12, t, glyphs))
    prefix = cat((f" +{max(0, len(routes) - len(shown))} ", Style(FAINT))) if len(routes) > len(shown) else []
    chips = cat(*window, prefix)
    return pad_line(left_right(chips, [], inner_width), inner_width, None)


def build_footer(
    inner_width: int,
    *,
    paused: bool,
    help_open: bool,
    interval: float,
    glyphs: Glyphs,
    poll_count: int,
) -> Line:
    arrow_keys = "↑↓" if glyphs.unicode else "up/dn"

    def join_hints(labels: list[str]) -> Line:
        out: Line = []
        for label in labels:
            out = cat(out, ("  ·  ", Style(FAINT))) if out else txt(" ", MUTED)
            out = cat(out, txt(label, MUTED))
        return out

    if paused:
        right = cat((glyphs.pause + " PAUSED", Style(WARN, bold=True)))
        candidates = [
            join_hints(["q quit", "space resume", "? help"]),
            join_hints(["q quit", "space", "?"]),
        ]
    else:
        pieces = [txt("read-only", FAINT)]
        if inner_width >= 86:
            pieces.append(txt(f"{interval:.1f}s poll", FAINT))
        if poll_count == 0:
            pieces.append(txt("syncing" + "." * (int(time.monotonic() * 2) % 4), WARN))
        right = []
        for piece in pieces:
            if right:
                right = cat(right, ("  ·  ", Style(FAINT)))
            right = cat(right, piece)
        if help_open:
            candidates = [join_hints(["any key closes help"])]
        else:
            candidates = [
                join_hints(
                    [
                        "q quit",
                        f"{arrow_keys}/tab route",
                        "space freeze",
                        "r refresh",
                        "? help",
                    ]
                ),
                join_hints(["q quit", "tab route", "space freeze", "r refresh", "? help"]),
                join_hints(["q quit", "tab route", "space freeze", "r refresh", "?"]),
                join_hints(["q quit", "tab", "space", "r", "?"]),
                join_hints(["q quit", "? help"]),
            ]
    left = candidates[-1]
    for candidate in candidates:
        if line_width(candidate) + line_width(right) + 1 <= inner_width:
            left = candidate
            break
    return pad_line(left_right(left, right, inner_width), inner_width, None)


# -- panels -----------------------------------------------------------------


def status_panel_content(
    route: RouteView,
    inner_width: int,
    inner_height: int,
    t: float,
    glyphs: Glyphs,
) -> list[Line]:
    lines: list[Line] = []
    if route.status == "stats-off":
        badge_color = WARN
        badge = cat(
            (glyphs.bullet + " ", Style(badge_color, bold=True)),
            ("METRICS DISABLED", Style(badge_color, bold=True)),
        )
        lines.append(badge)
        lines.append([])
        if route.stats_disabled:
            lines.append(txt("This service uses --disable-log-stats.", INK))
            lines.append(txt("Relaunch with LIVE_METRICS=1", MUTED))
            lines.append(txt("to stream live throughput and recent speeds.", MUTED))
        else:
            lines.append(txt("/metrics is reachable but exposes no vLLM counters.", INK))
            lines.append(txt("Enable LIVE_METRICS=1 and restart", MUTED))
            lines.append(txt("the service to see live throughput.", MUTED))
        lines.append([])
        lines.append(cat(("PID ", Style(FAINT)), (str(route.pid), Style(INK_SOFT))))
        if route.api_root:
            lines.append(cat(("API ", Style(FAINT)), (route.api_root, Style(INK_SOFT))))
    elif route.status == "unreachable":
        lines.append(
            cat(
                (glyphs.bullet + " ", Style(DANGER, bold=True)),
                ("METRICS UNREACHABLE", Style(DANGER, bold=True)),
            )
        )
        lines.append([])
        if route.api_root:
            lines.append(cat(("GET ", Style(FAINT)), (route.api_root + "/metrics", Style(INK_SOFT))))
        lines.append(txt(clip_text(route.error or "connection failed", max(10, inner_width - 8)), MUTED))
        lines.append([])
        lines.append(
            cat(
                ("PID ", Style(FAINT)),
                (str(route.pid), Style(INK_SOFT)),
                ("  ·  process is still running", Style(FAINT)),
            )
        )
        if route.log_tail:
            lines.append(cat(("log  ", Style(FAINT)), (clip_text(route.log_tail, max(10, inner_width - 8)), Style(INK_SOFT))))
    else:
        chars = glyphs.spinner
        spin = chars[int(t * 10) % len(chars)]
        dots = "." * (int(t * 2.5) % 4)
        lines.append(
            cat(
                (spin + " ", Style(WARN, bold=True)),
                (f"CONNECTING{dots}", Style(WARN, bold=True)),
            )
        )
        lines.append([])
        if route.api_root:
            lines.append(cat(("Waiting for ", Style(MUTED)), (route.api_root + "/metrics", Style(INK_SOFT))))
        else:
            lines.append(txt("Waiting for the service API address...", MUTED))
        lines.append(cat(("PID ", Style(FAINT)), (str(route.pid), Style(INK_SOFT))))
        if route.log_tail:
            lines.append([])
            lines.append(txt(clip_text(route.log_tail, max(10, inner_width - 6)), INK_SOFT))
        else:
            lines.append(txt("No log output yet.", MUTED))
    while len(lines) < inner_height:
        lines.append([])
    return lines[:inner_height]


def render_throughput_panel(
    width: int,
    height: int,
    route: RouteView,
    t: float,
    glyphs: Glyphs,
) -> list[Line]:
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)
    if route.status not in ("live", "log"):
        content = status_panel_content(route, inner_width, inner_height, t, glyphs)
        return panel(
            width,
            height,
            "THROUGHPUT",
            content,
            glyphs,
            t=t,
        )
    content: list[Line] = []
    label, label_color = activity_label(route)
    big_text = fmt_big_rate(route.decode)
    big_rows = (
        [gradient_segments(row, ACCENT, ACCENT2, bold=True, t=t) for row in big_digits(big_text)]
        if big_text is not None and glyphs.unicode
        else []
    )
    digit_line_width = max((len(row_text) for row_text in big_rows), default=0)
    side_space = inner_width - digit_line_width - 2
    if big_rows and side_space >= 14 and inner_height >= 7:
        status_name, status_color = status_label(route)
        if side_space >= 31:
            side = [
                cat(("tok/s", Style(MUTED, bold=True))),
                cat((glyphs.bullet + " ", Style(status_color)), (status_name, Style(status_color, bold=True)), (" · " + label, Style(label_color))),
                cat(("prefill ", Style(FAINT)), (fmt_num(route.prefill), Style(PREFILL_COLOR, bold=True)), (" tok/s", Style(FAINT))),
                cat(("total ", Style(FAINT)), (fmt_num(route.total), Style(TOTAL_COLOR, bold=True)), (" tok/s", Style(FAINT))),
            ]
        else:
            side = [
                cat(("tok/s", Style(MUTED, bold=True))),
                cat((glyphs.bullet + " ", Style(status_color)), (status_name, Style(status_color, bold=True))),
                cat(("pre ", Style(FAINT)), (fmt_num(route.prefill), Style(PREFILL_COLOR, bold=True))),
                cat(("tot ", Style(FAINT)), (fmt_num(route.total), Style(TOTAL_COLOR, bold=True))),
            ]
        for index in range(4):
            left_part = big_rows[index]
            right_index = index
            side_line = side[right_index] if right_index < len(side) else []
            gap = max(2, inner_width - digit_line_width - line_width(side_line))
            content.append(pad_line(cat(left_part, [(" " * gap, Style())], side_line), inner_width, None))
        _append_route_waveforms(
            content, route, inner_width, inner_height - len(content), glyphs=glyphs
        )
    else:
        status_char, status_color = route_status(route, t, glyphs)
        lines = [
            cat(
                (glyphs.bullet + " ", Style(status_color, bold=True)),
                (status_label(route)[0], Style(status_color, bold=True)),
                ("  ·  ", Style(FAINT)),
                (label, Style(label_color)),
            ),
            cat(
                ("DECODE  ", Style(MUTED, bold=True)),
                (f"{route.decode:,.1f}", Style(DECODE_COLOR, bold=True)),
                (" tok/s", Style(MUTED)),
                ("     PREFILL  ", Style(MUTED, bold=True)),
                (f"{route.prefill:,.1f}", Style(PREFILL_COLOR, bold=True)),
                (" tok/s", Style(MUTED)),
            ),
            cat(
                ("TOTAL   ", Style(MUTED, bold=True)),
                (f"{route.total:,.1f}", Style(TOTAL_COLOR, bold=True)),
                (" tok/s", Style(MUTED)),
                ("     REQ  ", Style(MUTED, bold=True)),
                (f"{route.req_rate:,.2f}", Style(INK, bold=True)),
                (" /s", Style(MUTED)),
            ),
        ]
        if not _append_route_waveforms(
            lines, route, inner_width, inner_height - len(lines), glyphs=glyphs
        ):
            history = [point.total for point in route.history]
            if inner_height >= len(lines) + 1:
                lines.append(
                    pad_line(cat(("LAST 60s  ", Style(FAINT)), sparkline(history, max(1, inner_width - 10), glyphs=glyphs, t=t)), inner_width, None)
                )
            else:
                lines.append(pad_line(sparkline(history, inner_width, glyphs=glyphs, t=t), inner_width, None))
        if inner_height >= len(lines) + 1:
            lines.append(
                cat(
                    ("run ", Style(FAINT)),
                    (f"{route.running:,.0f}", Style(INK_SOFT, bold=True)),
                    ("  wait ", Style(FAINT)),
                    (f"{route.waiting:,.0f}", Style(INK_SOFT, bold=True)),
                    ("  kv ", Style(FAINT)),
                    (f"{route.kv:.0f}%", Style(INK_SOFT, bold=True)),
                    ("  prefix ", Style(FAINT)),
                    (f"{route.prefix:.0f}%", Style(INK_SOFT, bold=True)),
                )
            )
        content = lines
    while len(content) < inner_height:
        content.append([])
    return panel(
        width,
        height,
        "THROUGHPUT",
        content[:inner_height],
        glyphs,
        subtitle="decode tok/s" if big_rows else None,
        t=t,
    )


def _bar_metric_row(
    label: str,
    value: float,
    width: int,
    *,
    glyphs: Glyphs,
    start: str = ACCENT,
    end: str = ACCENT2,
    t: float = 0.0,
    suffix: str = "%",
) -> Line:
    bar_width = max(6, width - len(label) - 11)
    fraction = clamp(value / 100.0, 0.0, 1.0)
    return cat(
        (f"{label:<11}", Style(MUTED)),
        (" ", Style()),
        smooth_bar(
            fraction,
            bar_width,
            glyphs=glyphs,
            start=start,
            end=end,
            t=t,
            shimmer=False,
        ),
        (" ", Style()),
        (f"{value:5.1f}{suffix}", Style(INK, bold=True)),
    )


def render_engine_panel(
    width: int,
    height: int,
    route: RouteView,
    t: float,
    glyphs: Glyphs,
) -> list[Line]:
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)
    status_char, status_color = route_status(route, t, glyphs)
    label, label_color = status_label(route)
    lines: list[Line] = []
    head_parts: list[object] = [
        (status_char + " ", Style(status_color, bold=True)),
        (label, Style(label_color, bold=True)),
    ]
    if route.pid:
        head_parts.append(("  PID ", Style(FAINT)))
        head_parts.append((str(route.pid), Style(INK_SOFT)))
    if route.port and inner_width >= 40:
        head_parts.append(("  :" + str(route.port), Style(INK_SOFT)))
    lines.append(cat(*head_parts))
    if route.status in ("live", "log"):
        lines.append(
            cat(
                ("Running  ", Style(MUTED)),
                (f"{route.running:,.0f}", Style(INK, bold=True)),
                ("     Waiting  ", Style(MUTED)),
                (f"{route.waiting:,.0f}", Style(INK, bold=True)),
            )
        )
        lines.append(
            _bar_metric_row(
                "KV cache",
                route.kv,
                inner_width,
                glyphs=glyphs,
                start=ACCENT,
                end=ACCENT2,
                t=t,
            )
        )
        lines.append(
            _bar_metric_row(
                "Prefix hit",
                route.prefix,
                inner_width,
                glyphs=glyphs,
                start=ACCENT2,
                end=OK,
                t=t,
            )
        )
        cache_parts: list[str] = []
        if route.cached_tokens > 0:
            cache_parts.append(f"cached {fmt_rate_compact(route.cached_tokens)}")
        if route.prefix_hits > 0 or route.prefix_queries > 0:
            cache_parts.append(
                f"hits {fmt_rate_compact(route.prefix_hits)}/{fmt_rate_compact(route.prefix_queries)}"
            )
        if cache_parts:
            lines.append(
                cat(
                    ("Cache  ", Style(MUTED)),
                    (
                        clip_text(
                            " · ".join(cache_parts),
                            max(8, inner_width - 7),
                            glyphs.ellipsis,
                        ),
                        Style(INK_SOFT),
                    ),
                )
            )
        compact = inner_width < 38
        if compact:
            lines.append(
                cat(
                    ("Req/s ", Style(MUTED)),
                    (f"{route.req_rate:,.2f}", Style(INK, bold=True)),
                    ("  Done ", Style(MUTED)),
                    (fmt_int(route.completed), Style(INK, bold=True)),
                )
            )
            lines.append(
                cat(
                    ("TTFT ", Style(MUTED)),
                    (fmt_ms(route.ttft_ms), Style(INK, bold=True)),
                    ("  ITL ", Style(MUTED)),
                    (fmt_ms(route.itl_ms), Style(INK, bold=True)),
                )
            )
            lines.append(
                cat(
                    ("Avg ", Style(MUTED)),
                    ("P ", Style(FAINT)),
                    (fmt_num(route.avg_prompt, 0), Style(INK, bold=True)),
                    (" G ", Style(FAINT)),
                    (fmt_num(route.avg_gen, 0), Style(INK, bold=True)),
                )
            )
        else:
            lines.append(
                cat(
                    ("Req/s  ", Style(MUTED)),
                    (f"{route.req_rate:,.2f}", Style(INK, bold=True)),
                    ("    Completed  ", Style(MUTED)),
                    (fmt_int(route.completed), Style(INK, bold=True)),
                )
            )
            lines.append(
                cat(
                    ("TTFT  ", Style(MUTED)),
                    (fmt_ms(route.ttft_ms), Style(INK, bold=True)),
                    ("    ITL  ", Style(MUTED)),
                    (fmt_ms(route.itl_ms), Style(INK, bold=True)),
                )
            )
            lines.append(
                cat(
                    ("Avg req  ", Style(MUTED)),
                    ("prompt ", Style(FAINT)),
                    (fmt_num(route.avg_prompt, 0), Style(INK, bold=True)),
                    ("  gen ", Style(FAINT)),
                    (fmt_num(route.avg_gen, 0), Style(INK, bold=True)),
                )
            )
        meta_parts = []
        if route.layout:
            meta_parts.append(route.layout.replace(" x ", "x"))
        if route.mode:
            meta_parts.append(route.mode)
        if route.log_file:
            meta_parts.append(Path(route.log_file).name)
        if meta_parts:
            lines.append(
                txt(
                    clip_text(" · ".join(meta_parts), inner_width, glyphs.ellipsis),
                    MUTED,
                )
            )
        slots_all = list(route.slots)
        if not slots_all and route.status == "live":
            slots_all = [
                SlotView(
                    index=1,
                    active=False,
                    max_context_tokens=route.max_model_len or 0,
                )
            ]
        if slots_all:
            active_slots = [slot for slot in slots_all if slot.active]
            idle_slots = [slot for slot in slots_all if not slot.active]
            active_count = len(active_slots)
            capacity = route.max_num_seqs or max(active_count, 1)
            header_line = cat(
                ("Slots ", Style(MUTED, bold=True)),
                (f"{active_count}/{capacity}", Style(INK, bold=True)),
            )
            cache_config: list[str] = []
            if route.cache_blocks:
                cache_config.append(f"{fmt_int(route.cache_blocks)} blk")
            if route.cache_block_size:
                cache_config.append(f"{fmt_int(route.cache_block_size)} tok")
            if route.cache_dtype:
                cache_config.append(route.cache_dtype)
            if not route.prefix_caching:
                cache_config.append("prefix off")
            config_text = " · ".join(cache_config)
            room = inner_width - line_width(header_line)
            if config_text and room >= len(config_text) + 2:
                header_line = cat(
                    header_line,
                    (" " * (room - len(config_text)), Style()),
                    (config_text, Style(FAINT)),
                )
            lines.append(pad_line(header_line, inner_width, None))
            for slot in active_slots + idle_slots:
                max_context = int(slot.max_context_tokens or route.max_model_len or 0)
                context = max(0.0, float(slot.context_tokens or 0.0))
                fraction = (
                    clamp(context / max_context, 0.0, 1.0)
                    if max_context > 0
                    else 0.0
                )
                label = f"S{slot.index}"
                pct_text = f"{fraction * 100:3.0f}%"
                tokens_text = (
                    f"{fmt_rate_compact(context)}/{fmt_rate_compact(max_context)}"
                    if max_context > 0
                    else fmt_rate_compact(context)
                )
                if slot.active:
                    p_text = f"P{fmt_rate_compact(slot.prefill_tok_s)}"
                    d_text = f"D{fmt_rate_compact(slot.decode_tok_s)}"
                    speed_w = len(p_text) + 1 + len(d_text)
                else:
                    p_text = d_text = ""
                    speed_w = len("idle")
                label_w = len(label)
                pct_w = len(pct_text)
                base_fixed = label_w + 1 + 1 + pct_w + 1 + speed_w
                include_tokens = (
                    base_fixed + 1 + len(tokens_text) + 3 <= inner_width
                )
                tokens_w = len(tokens_text) if include_tokens else 0
                fixed = base_fixed + (1 + tokens_w if include_tokens else 0)
                bar_w = max(1, inner_width - fixed)
                row: Line = [
                    (label, Style(ACCENT_TEXT if slot.active else FAINT, bold=slot.active)),
                    (" ", Style()),
                ]
                row.extend(
                    smooth_bar(
                        fraction,
                        bar_w,
                        glyphs=glyphs,
                        start=ACCENT,
                        end=ACCENT2,
                        t=t,
                        shimmer=False,
                    )
                )
                row.extend(
                    [
                        (" ", Style()),
                        (pct_text, Style(INK if slot.active else MUTED, bold=slot.active)),
                    ]
                )
                if include_tokens:
                    row.extend(
                        [
                            (" ", Style()),
                            (tokens_text, Style(INK_SOFT)),
                        ]
                    )
                row.append((" ", Style()))
                if slot.active:
                    row.extend(
                        [
                            (p_text, Style(PREFILL_COLOR, bold=True)),
                            (" ", Style()),
                            (d_text, Style(DECODE_COLOR, bold=True)),
                        ]
                    )
                else:
                    row.append(("idle", Style(FAINT)))
                lines.append(pad_line(row, inner_width, None))
        if route.status == "log":
            lines.append(txt("metrics endpoint unavailable; streaming log stats", WARN))
    elif route.status == "stats-off":
        lines.append(txt(clip_text("Stats logging is disabled for this service.", inner_width, glyphs.ellipsis), WARN))
        lines.append(txt(clip_text("Start with LIVE_METRICS=1 to enable metrics.", inner_width, glyphs.ellipsis), MUTED))
        if route.api_root:
            lines.append(cat(("API  ", Style(FAINT)), (clip_text(route.api_root, max(8, inner_width - 6), glyphs.ellipsis), Style(INK_SOFT))))
        if route.log_file:
            lines.append(cat(("Log  ", Style(FAINT)), (clip_text(Path(route.log_file).name, max(8, inner_width - 6), glyphs.ellipsis), Style(INK_SOFT))))
    elif route.status == "unreachable":
        lines.append(txt(clip_text("Metrics endpoint did not respond.", inner_width, glyphs.ellipsis), DANGER))
        if route.api_root:
            lines.append(cat(("API  ", Style(FAINT)), (clip_text(route.api_root, max(8, inner_width - 6), glyphs.ellipsis), Style(INK_SOFT))))
        if route.log_tail:
            lines.append(cat(("Last log  ", Style(FAINT)), (clip_text(route.log_tail, max(8, inner_width - 12), glyphs.ellipsis), Style(INK_SOFT))))
    else:
        lines.append(txt(clip_text("Waiting for metrics endpoint", inner_width, glyphs.ellipsis), MUTED))
        if route.api_root:
            lines.append(cat(("API  ", Style(FAINT)), (clip_text(route.api_root, max(8, inner_width - 6), glyphs.ellipsis), Style(INK_SOFT))))
        if route.log_file:
            lines.append(cat(("Log  ", Style(FAINT)), (clip_text(Path(route.log_file).name, max(8, inner_width - 6), glyphs.ellipsis), Style(INK_SOFT))))
    while len(lines) < inner_height:
        lines.append([])
    return panel(
        width,
        height,
        "ENGINE",
        lines[:inner_height],
        glyphs,
        t=t,
    )


def _table_columns() -> list[tuple[str, str, int, bool, bool]]:
    """(key, label, width, right_align, optional) for completed requests."""
    return [
        ("time", "TIME", 8, False, False),
        ("status", "STATUS", 10, False, False),
        ("prompt", "PROMPT", 6, True, False),
        ("reused", "CACHED", 6, True, True),
        ("prefill", "PREFILL", 7, True, True),
        ("output", "OUTPUT", 6, True, False),
        ("decode", "DECODE", 7, True, False),
        ("ttft", "TTFT", 6, True, True),
        ("took", "TOOK", 6, True, False),
    ]


def _select_columns(inner_width: int) -> list[tuple[str, str, int, bool, bool]]:
    columns = _table_columns()
    required = [column for column in columns if not column[4]]
    optional = [column for column in columns if column[4]]
    chosen = list(required)
    used = 2 + sum(width for _k, _l, width, _r, _o in chosen) + 2 * (len(chosen) - 1)
    for column in optional:
        needed = column[2] + 2
        if used + needed <= inner_width:
            chosen.append(column)
            used += needed
    chosen.sort(key=columns.index)
    return chosen


def _format_cells(
    cells: list[tuple[str, str | None, bool]],
    columns: list[tuple[str, str, int, bool, bool]],
    bg: str | None,
    *,
    dim: bool = False,
) -> Line:
    out: Line = []
    for index, ((text, fg, bold), (_key, _label, width, right_align, _opt)) in enumerate(
        zip(cells, columns)
    ):
        if index:
            out.extend([("  ", Style(None, bg, dim=dim))])
        clipped = clip_text(text, width)
        padded = clipped.rjust(width) if right_align else clipped.ljust(width)
        out.append((padded, Style(fg, bg, bold, dim)))
    return out


def finish_marker(reason: str) -> tuple[str, str]:
    normalized = reason.strip().lower()
    if normalized == "stop":
        return "Done", OK_TEXT
    if normalized == "length":
        return "Max tok", OK_TEXT
    if normalized == "abort":
        return "Stopped", WARN
    if normalized == "error":
        return "Error", DANGER
    if normalized in {"repetition", "repeat"}:
        return "Repeat", WARN
    return reason.title() or "Done", INK_SOFT


def _fmt_took(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    if seconds < 10:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    return f"{minutes}m{int(seconds % 60):02d}s"


def _fmt_ttft(ms: float | None) -> str:
    if ms is None:
        return "—"
    if ms >= 1000:
        return f"{ms / 1000:.2f}s"
    if ms >= 100:
        return f"{ms:.0f}ms"
    return f"{ms:.1f}ms"


def render_request_totals_line(totals: RequestTotals) -> Line:
    since = (
        datetime.fromtimestamp(totals.since).strftime("%H:%M")
        if totals.since is not None
        else "--:--"
    )
    return cat(
        (f"SINCE {since}  ", Style(FAINT, bold=True)),
        ("read ", Style(MUTED)),
        (fmt_int(totals.prompt_tokens), Style(INK, bold=True)),
        (" prompt @ ", Style(MUTED)),
        (fmt_rate_compact(totals.prefill_tok_s), Style(PREFILL_COLOR, bold=True)),
        (" tok/s (", Style(MUTED)),
        (fmt_int(totals.reused_tokens), Style(OK_TEXT, bold=True)),
        (" cached)", Style(MUTED)),
        ("  ·  wrote ", Style(MUTED)),
        (fmt_int(totals.output_tokens), Style(INK, bold=True)),
        (" out @ ", Style(MUTED)),
        (fmt_rate_compact(totals.decode_tok_s), Style(DECODE_COLOR, bold=True)),
        (" tok/s", Style(MUTED)),
    )


def _request_row_cells(
    record: RequestRecord,
    columns: list[tuple[str, str, int, bool, bool]],
    *,
    is_newest: bool,
    glyphs: Glyphs,
) -> list[tuple[str, str | None, bool]]:
    status_label, status_color = finish_marker(record.finish)
    if record.count > 1:
        status_label = f"{status_label} x{record.count}"
    cells: list[tuple[str, str | None, bool]] = []
    for key, _label, _width, _align, _opt in columns:
        if key == "time":
            cells.append((record.label or "--:--:--", INK if is_newest else INK_SOFT, is_newest))
        elif key == "status":
            cells.append((status_label, status_color, True))
        elif key == "prompt":
            cells.append((fmt_int(record.prompt_tokens), INK_SOFT, False))
        elif key == "reused":
            cells.append(
                (
                    fmt_int(record.reused_tokens),
                    OK_TEXT if record.reused_tokens > 0 else FAINT,
                    record.reused_tokens > 0,
                )
            )
        elif key == "prefill":
            cells.append((fmt_rate_compact(record.prefill_tok_s), PREFILL_COLOR, is_newest))
        elif key == "output":
            cells.append((fmt_int(record.output_tokens), INK_SOFT, False))
        elif key == "decode":
            cells.append((fmt_rate_compact(record.decode_tok_s), DECODE_COLOR, is_newest))
        elif key == "ttft":
            cells.append((_fmt_ttft(record.ttft_ms), INK_SOFT, False))
        elif key == "took":
            cells.append((_fmt_took(record.took_s), INK_SOFT, False))
        else:
            cells.append((glyphs.dash, INK_SOFT, False))
    return cells


def render_recent_panel(
    width: int,
    height: int,
    route: RouteView,
    t: float,
    wall_now: float,
    glyphs: Glyphs,
    *,
    paused: bool,
) -> list[Line]:
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)
    columns = _select_columns(inner_width)
    requests = list(route.requests)
    totals = route.request_totals
    if route.status not in ("live", "log") and not requests:
        if route.status == "stats-off":
            message = "Stats logging is disabled; per-request stats are unavailable."
        elif route.status == "unreachable":
            message = "Waiting for the metrics endpoint to recover"
        else:
            message = "Waiting for the service to become ready"
        dots = "." * (int(t * 2.5) % 4)
        content = [centered(txt(message + (dots if route.status == "starting" else ""), MUTED), inner_width, glyphs)]
        return panel(
            width,
            height,
            "RECENT REQUESTS",
            content,
            glyphs,
            subtitle="0 requests",
            t=t,
        )
    header_cells = [
        (label, MUTED, True) for _key, label, _w, _align, _opt in columns
    ]
    header = cat(
        ("  ", Style()),
        _format_cells(header_cells, columns, None, dim=False),
    )
    content: list[Line] = [pad_line(header, inner_width, None)]
    totals_line = (
        render_request_totals_line(totals)
        if totals is not None and inner_height >= 3
        else None
    )
    data_rows = max(0, inner_height - 1 - (1 if totals_line is not None else 0))
    if not requests:
        if route.log_only:
            message = "Per-request stats need the /metrics endpoint"
        else:
            message = "No completed requests yet — send a request to see per-request stats"
        hint = centered(
            txt(clip_text(message, max(8, inner_width - 4), glyphs.ellipsis), MUTED),
            inner_width,
            glyphs,
        )
        content.append(pad_line(hint, inner_width, None))
    for row_index, record in enumerate(requests[:data_rows]):
        is_newest = row_index == 0
        age = max(0.0, wall_now - record.when)
        if is_newest:
            if paused:
                strength = 0.7
            else:
                strength = 0.35 + 0.65 * math.exp(-age / 2.2)
            row_bg = mix_hex(PANEL, ACCENT_TINT, strength)
            marker_color = ACCENT
        else:
            row_bg = None
            marker_color = FAINT
        row_dim = row_index >= 6
        marker = glyphs.marker if is_newest else " "
        cells = _request_row_cells(
            record, columns, is_newest=is_newest, glyphs=glyphs
        )
        row = cat(
            (marker + " ", Style(marker_color, row_bg, True)),
            _format_cells(cells, columns, row_bg, dim=row_dim and not is_newest),
        )
        if row_bg:
            row = pad_line(row, inner_width, row_bg)
        else:
            row = pad_line(row, inner_width, None)
        content.append(row)
    if totals_line is not None:
        while len(content) < inner_height - 1:
            content.append(pad_line([], inner_width, None))
        content.append(pad_line(totals_line, inner_width, None))
    count = len(requests)
    subtitle = f"newest first · {count} req" + ("" if count == 1 else "s")
    return panel(
        width,
        height,
        "RECENT REQUESTS",
        content[:inner_height],
        glyphs,
        subtitle=subtitle,
        t=t,
    )


def render_empty(
    width: int,
    height: int,
    t: float,
    glyphs: Glyphs,
    log_dir: Path,
    stale_pid_files: int,
) -> list[Line]:
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)
    dots = "." * (int(t * 2.5) % 4)
    chars = glyphs.spinner
    spin = chars[int(t * 10) % len(chars)]
    rows: list[Line] = [
        centered(gradient_segments("VLLM 2080 Ti · CLI MONITOR", ACCENT, ACCENT2, bold=True, t=t), inner_width, glyphs),
        [],
        centered(txt("No managed service is running.", INK), inner_width, glyphs),
        centered(txt("Start a route from Launcher, then press r to attach.", MUTED), inner_width, glyphs),
        [],
        centered(
            cat((spin + " ", Style(ACCENT, bold=True)), (f"waiting for a service{dots}", Style(INK_SOFT))),
            inner_width,
            glyphs,
        ),
        [],
        centered(
            cat(("Watching  ", Style(FAINT)), (clip_text(str(log_dir), max(12, inner_width - 16), glyphs.ellipsis), Style(MUTED))),
            inner_width,
            glyphs,
        ),
    ]
    if stale_pid_files:
        rows.append(
            centered(
                txt(f"{stale_pid_files} stale PID file(s) ignored.", FAINT),
                inner_width,
                glyphs,
            )
        )
    top_pad = max(0, (inner_height - len(rows)) // 2)
    content: list[Line] = [[] for _ in range(top_pad)] + rows
    return panel(width, height, "LIVE MONITOR", content, glyphs, t=t)


def render_help(width: int, height: int, glyphs: Glyphs) -> list[Line]:
    inner_width = max(0, width - 4)
    inner_height = max(0, height - 2)

    def key_row(key: str, description: str) -> Line:
        return cat(
            ("  ", Style()),
            (key.ljust(13), Style(ACCENT_TEXT, bold=True)),
            (description, Style(INK)),
        )

    def source_row(key: str, description: str) -> Line:
        return cat(
            ("  ", Style()),
            (key.ljust(11), Style(PREFILL_COLOR, bold=True)),
            (description, Style(INK_SOFT)),
        )

    rows: list[Line] = [
        gradient_segments("LIVE MONITOR · KEYS", ACCENT, ACCENT2, bold=True),
        [],
        key_row(f"{glyphs.up} / {glyphs.down} / Tab", "switch route"),
        key_row("1 .. 9", "jump to route"),
        key_row("Space", "freeze / resume live polling"),
        key_row("r", "refresh immediately"),
        key_row("?", "toggle this help"),
        key_row("q / Esc", "quit to Launcher (service keeps running)"),
        [],
        txt("DATA SOURCES", MUTED, bold=True),
        source_row("/metrics", "vLLM Prometheus counters (prefill/decode, recent requests, KV, prefix, TTFT, ITL)"),
        source_row("log", "Launcher metadata, recent speed fallback and last startup line"),
        [],
        txt("NOTES", MUTED, bold=True),
        cat(("  ", Style()), ("Read-only: never starts, stops or restarts a service.", Style(INK_SOFT))),
        cat(("  ", Style()), ("Launcher enables ", Style(INK_SOFT)), ("LIVE_METRICS=1", Style(ACCENT_TEXT, bold=True)), (" by default to expose /metrics.", Style(INK_SOFT))),
        cat(("  ", Style()), ("Set LIVE_METRICS=0 or --no-live-metrics to pass --disable-log-stats.", Style(MUTED))),
    ]
    content = [clip_line(row, inner_width) for row in rows[:inner_height]]
    return panel(width, height, "HELP", content, glyphs)


# ---------------------------------------------------------------------------
# Full dashboard layout
# ---------------------------------------------------------------------------


def _empty_line(width: int, bg: str | None = None) -> Line:
    return [(" " * max(0, width), Style(bg=bg))]


def render_dashboard(
    routes: list[RouteView],
    selected: int,
    width: int,
    height: int,
    t: float,
    wall_now: float,
    *,
    paused: bool,
    help_open: bool,
    log_dir: Path,
    interval: float,
    glyphs: Glyphs,
    poll_count: int = 1,
    stale_pid_files: int = 0,
) -> list[Line]:
    width = max(1, width)
    height = max(1, height)
    margin = 1 if width >= 76 else 0
    inner_width = max(1, width - 2 * margin)
    if routes:
        selected = max(0, min(selected, len(routes) - 1))
        selected_route = routes[selected]
    else:
        selected = 0
        selected_route = None

    header = build_header(routes, selected, inner_width, t, wall_now, paused, glyphs)
    footer = build_footer(
        inner_width,
        paused=paused,
        help_open=help_open,
        interval=interval,
        glyphs=glyphs,
        poll_count=poll_count,
    )
    body_height = max(0, height - len(header) - 1)
    body: list[Line] = []
    if help_open:
        body = render_help(inner_width, body_height, glyphs)
    elif selected_route is None:
        body = render_empty(inner_width, body_height, t, glyphs, log_dir, stale_pid_files)
    else:
        gap = 1 if body_height >= 16 else 0
        usable = max(0, body_height - gap)
        two_column = inner_width >= 76 and usable >= 10
        if two_column:
            left_width = int(inner_width * 0.56)
            right_width = inner_width - left_width - 1
            if left_width < 46:
                left_width = 46
                right_width = inner_width - left_width - 1
            if right_width < 30:
                two_column = False
        if two_column:
            if usable >= 25:
                top_height = 15
            elif usable >= 22:
                top_height = 12
            else:
                top_height = max(8, min(10, usable - 6))
            recent_height = usable - top_height
            if recent_height < 4:
                recent_height = 0
                top_height = usable
            left_lines = render_throughput_panel(
                left_width, top_height, selected_route, t, glyphs
            )
            right_lines = render_engine_panel(
                right_width, top_height, selected_route, t, glyphs
            )
            for index in range(top_height):
                lhs = left_lines[index] if index < len(left_lines) else _empty_line(left_width)
                rhs = (
                    right_lines[index]
                    if index < len(right_lines)
                    else _empty_line(right_width)
                )
                body.append(pad_line(cat(lhs, [(" ", Style(bg=BG))], rhs), inner_width, BG))
            if gap:
                body.append(_empty_line(inner_width, BG))
            if recent_height > 0:
                body.extend(
                    render_recent_panel(
                        inner_width,
                        recent_height,
                        selected_route,
                        t,
                        wall_now,
                        glyphs,
                        paused=paused,
                    )
                )
        else:
            if usable >= 28:
                top_height = 14
                engine_height = 8
            elif usable >= 22:
                top_height = 12
                engine_height = 8
            else:
                top_height = min(10, max(6, usable - 6))
                engine_height = 0
            recent_height = usable - top_height - engine_height
            if recent_height < 4:
                recent_height = 0
                top_height = usable - engine_height
            body.extend(
                render_throughput_panel(inner_width, top_height, selected_route, t, glyphs)
            )
            if engine_height > 0:
                body.extend(
                    render_engine_panel(inner_width, engine_height, selected_route, t, glyphs)
                )
            if recent_height > 0:
                body.extend(
                    render_recent_panel(
                        inner_width,
                        recent_height,
                        selected_route,
                        t,
                        wall_now,
                        glyphs,
                        paused=paused,
                    )
                )
    lines = list(header) + body + [footer]
    while len(lines) < height:
        lines.append(_empty_line(inner_width, BG))
    lines = lines[:height]
    output: list[Line] = []
    for line in lines:
        if line_width(line) == inner_width:
            inner = line
        else:
            inner = pad_line(line, inner_width, BG)
        if margin:
            final = cat([(" " * margin, Style(bg=BG))], inner, [(" " * margin, Style(bg=BG))])
        else:
            final = inner
        output.append(pad_line(final, width, BG))
    return output


# ---------------------------------------------------------------------------
# Interactive terminal loop and one-shot output
# ---------------------------------------------------------------------------


def _render_dashboard_text(
    lines: list[Line], renderer: StyleRenderer
) -> list[str]:
    return [renderer.render_line(line) for line in lines]


def _screen_payload(rendered: list[str]) -> str:
    chunks = ["\x1b[H"]
    for index, line in enumerate(rendered):
        chunks.append(f"\x1b[{index + 1};1H")
        chunks.append(line)
    chunks.append("\x1b[0m\x1b[J")
    return "".join(chunks)


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def run_once(
    controller: MonitorController,
    *,
    width: int,
    height: int,
    color_mode: str,
    glyphs: Glyphs,
) -> int:
    controller.poll_once()
    any_api = any(route.api_root for route in controller.routes.values())
    if any_api:
        time.sleep(min(0.5, max(0.2, controller.interval)))
        controller.poll_once()
    controller.snap_displays()
    views = controller.views()
    lines = render_dashboard(
        views,
        0,
        width,
        height,
        time.monotonic(),
        time.time(),
        paused=False,
        help_open=False,
        log_dir=controller.log_dir,
        interval=controller.interval,
        glyphs=glyphs,
        poll_count=controller.poll_count,
        stale_pid_files=controller.stale_pid_files,
    )
    renderer = StyleRenderer(color_mode, BG, ascii_only=not glyphs.unicode)
    rendered = _render_dashboard_text(lines, renderer)
    if color_mode == "none":
        rendered = [line.rstrip() for line in rendered]
    print("\n".join(rendered))
    return 0


def run_interactive(
    controller: MonitorController,
    *,
    color_mode: str,
    glyphs: Glyphs,
    fps: float,
) -> int:
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return run_once(
            controller,
            width=max(80, shutil.get_terminal_size((104, 30)).columns),
            height=max(24, shutil.get_terminal_size((104, 30)).lines),
            color_mode="none",
            glyphs=glyphs,
        )
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    stop_requested = False

    def _handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    selected_name: str | None = None
    paused = False
    help_open = False
    last_frame = time.monotonic()
    frame_interval = 1.0 / max(1.0, fps)
    renderer = StyleRenderer(color_mode, BG, ascii_only=not glyphs.unicode)
    controller.start()
    _write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H")
    try:
        tty.setcbreak(fd)
        while not stop_requested:
            frame_started = time.monotonic()
            wall_now = time.time()
            dt = min(0.25, max(0.0, frame_started - last_frame))
            last_frame = frame_started
            if not paused:
                controller.ease(dt)
            size = shutil.get_terminal_size(fallback=(104, 30))
            width, height = size.columns, size.lines
            views = controller.views()
            names = [route.name for route in views]
            if selected_name not in names:
                selected_name = names[0] if names else None
            selected = names.index(selected_name) if selected_name in names else 0
            lines = render_dashboard(
                views,
                selected,
                width,
                height,
                frame_started,
                wall_now,
                paused=paused,
                help_open=help_open,
                log_dir=controller.log_dir,
                interval=controller.interval,
                glyphs=glyphs,
                poll_count=controller.poll_count,
                stale_pid_files=controller.stale_pid_files,
            )
            rendered = _render_dashboard_text(lines, renderer)
            _write(_screen_payload(rendered))

            wait = max(0.0, frame_interval - (time.monotonic() - frame_started))
            try:
                ready, _, _ = select.select([sys.stdin], [], [], wait)
            except InterruptedError:
                ready = []
            if not ready:
                continue
            key = os.read(fd, 1)
            if key == b"\x1b":
                more: bytes = b""
                try:
                    ready2, _, _ = select.select([sys.stdin], [], [], 0.03)
                    if ready2:
                        more = os.read(fd, 2)
                except (InterruptedError, OSError):
                    more = b""
                if more in (b"[A", b"OA"):
                    if names:
                        current = names.index(selected_name) if selected_name in names else 0
                        selected_name = names[(current - 1) % len(names)]
                    continue
                if more in (b"[B", b"OB"):
                    if names:
                        current = names.index(selected_name) if selected_name in names else 0
                        selected_name = names[(current + 1) % len(names)]
                    continue
                if more == b"[C":
                    if names:
                        current = names.index(selected_name) if selected_name in names else 0
                        selected_name = names[(current + 1) % len(names)]
                    continue
                if more == b"[D":
                    if names:
                        current = names.index(selected_name) if selected_name in names else 0
                        selected_name = names[(current - 1) % len(names)]
                    continue
                if more == b"[Z":
                    if names:
                        current = names.index(selected_name) if selected_name in names else 0
                        selected_name = names[(current - 1) % len(names)]
                    continue
                if help_open:
                    help_open = False
                    continue
                break
            if key in (b"q", b"Q", b"\x03"):
                break
            if key == b"?":
                help_open = not help_open
                continue
            if help_open:
                help_open = False
                continue
            if key in (b" ",):
                paused = not paused
                controller.set_paused(paused)
                continue
            if key in (b"r", b"R"):
                controller.request_refresh()
                continue
            if key in (b"\t",):
                if names:
                    current = names.index(selected_name) if selected_name in names else 0
                    selected_name = names[(current + 1) % len(names)]
                continue
            if key in tuple(str(i).encode() for i in range(1, 10)):
                index = int(key.decode()) - 1
                if 0 <= index < len(names):
                    selected_name = names[index]
                continue
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        except (OSError, termios.error):
            pass
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)
        _write("\x1b[0m\x1b[?25h\x1b[?1049l")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def resolve_color_mode(requested: str, stream: object) -> str:
    if requested == "never":
        return "none"
    term = os.environ.get("TERM", "")
    colorterm = os.environ.get("COLORTERM", "").lower()
    if requested == "always":
        if colorterm in ("truecolor", "24bit") or "truecolor" in term.lower():
            return "truecolor"
        return "256"
    if os.environ.get("NO_COLOR") is not None:
        return "none"
    if not getattr(stream, "isatty", lambda: False)():
        return "none"
    if term in ("", "dumb"):
        return "none"
    if colorterm in ("truecolor", "24bit") or "truecolor" in term.lower() or "direct" in term.lower():
        return "truecolor"
    return "256"


def build_parser() -> argparse.ArgumentParser:
    try:
        default_interval = float(
            os.environ.get("LAUNCHER_MONITOR_INTERVAL", "0.5")
        )
    except ValueError:
        default_interval = 0.5
    parser = argparse.ArgumentParser(
        prog="launcher_monitor.py",
        description=(
            "Read-only CLI monitor for Launcher-managed vLLM services: "
            "per-route throughput, recent completed requests and engine telemetry."
        ),
    )
    parser.add_argument(
        "--log-dir",
        default=str(Path(__file__).resolve().parents[1] / "run-logs"),
        help="Launcher log/PID directory (default: repository run-logs)",
    )
    parser.add_argument(
        "--state-file",
        default=None,
        help="Launcher state file (default: <log-dir>/start-manager.state)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=default_interval,
        help="Metrics polling interval in seconds (default: 0.5)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=12.0,
        help="Dashboard animation refresh rate (default: 12)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Print one dashboard snapshot and exit",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Alias for --once with no ANSI colours",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="Colour mode (default: auto; respects NO_COLOR)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Snapshot width (default: terminal width or 104)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Snapshot height (default: terminal height or 30)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    log_dir = Path(args.log_dir).expanduser()
    state_file = (
        Path(args.state_file).expanduser()
        if args.state_file
        else log_dir / "start-manager.state"
    )
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    glyphs = choose_glyphs(getattr(sys.stdout, "encoding", None))
    if args.plain:
        args.once = True
        args.color = "never"
    color_mode = resolve_color_mode(args.color, sys.stdout)
    controller = MonitorController(
        log_dir=log_dir,
        state_file=state_file,
        interval=args.interval,
    )
    if args.once or not (sys.stdin.isatty() and sys.stdout.isatty()):
        fallback = shutil.get_terminal_size((104, 30))
        width = args.width or max(80, fallback.columns)
        height = args.height or max(24, fallback.lines)
        return run_once(
            controller,
            width=width,
            height=height,
            color_mode=color_mode,
            glyphs=glyphs,
        )
    if args.width is not None or args.height is not None:
        parser.error("--width/--height are only supported with --once")
    return run_interactive(
        controller,
        color_mode=color_mode,
        glyphs=glyphs,
        fps=args.fps,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        raise SystemExit(0)
