"""Bounded, monotonic-TTL execution frame store and bilingual ellipsis detection."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from typing import Any

from llm_tool_router.models import RecentToolContext, ToolFrame

DEFAULT_FRAME_TTL_SECONDS = 600.0
DEFAULT_MAX_FRAMES = 8
MAX_SLOTS = 8
MAX_SLOT_CHARS = 100

_RELATIVE_DAY_OFFSETS: tuple[tuple[str, int], ...] = (
    ("大后天", 3),
    ("后天", 2),
    ("明晚", 1),
    ("明天", 1),
    ("今晚", 0),
    ("今天", 0),
    ("day after tomorrow", 2),
    ("tomorrow", 1),
    ("tonight", 0),
    ("today", 0),
)

_STRIP_CHARS = "，。！？、；：·～—…“”‘’()（）[]【】《》\"'!?.,;: \t\n"
_ZH_ELLIPSIS_MARKERS = ("呢", "是吧", "对吧", "是吗", "对吗", "那", "再来", "继续")
_EN_ELLIPSIS_PREFIXES = (
    "what about",
    "how about",
    "and ",
    "again",
    "louder",
    "quieter",
    "next one",
    "another one",
    "same for",
)


def normalize_relative_time(
    slots: dict[str, Any],
    wall_now: datetime,
) -> tuple[tuple[str, str], ...]:
    """Normalize spoken relative day words in tool slots into ISO calendar dates."""
    normalized: list[tuple[str, str]] = []
    for key, value in list(slots.items())[:MAX_SLOTS]:
        text = value if isinstance(value, str) else str(value)
        lowered = text.casefold()
        for word, offset in _RELATIVE_DAY_OFFSETS:
            if word in lowered:
                iso_date = (wall_now + timedelta(days=offset)).date().isoformat()
                if word.isascii():
                    idx = lowered.find(word)
                    text = text[:idx] + iso_date + text[idx + len(word) :]
                    lowered = text.casefold()
                else:
                    text = text.replace(word, iso_date)
                    lowered = text.casefold()
        normalized.append((str(key), text[:MAX_SLOT_CHARS]))
    return tuple(normalized)


def short_utterance_length(text: str) -> int:
    if not text:
        return 0
    return len(text.translate(str.maketrans("", "", _STRIP_CHARS)))


def looks_like_ellipsis(text: str, *, max_zh_chars: int = 16, max_en_words: int = 5) -> bool:
    """Detect short elliptical follow-ups (e.g. '那明天呢', 'what about tomorrow?')."""
    if not text or not text.strip():
        return False
    stripped = text.strip()
    lowered = stripped.casefold()
    if any(marker in stripped for marker in _ZH_ELLIPSIS_MARKERS):
        return True
    if any(lowered.startswith(prefix) for prefix in _EN_ELLIPSIS_PREFIXES):
        return True
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in stripped)
    if has_cjk:
        return 0 < short_utterance_length(stripped) <= max_zh_chars
    words = [w for w in lowered.split() if w]
    return 0 < len(words) <= max_en_words


class ToolFrameStore:
    """Thread-safe, bounded, monotonic-TTL store for session tool execution frames.

    Unlike naive caches, expired frames are actively pruned on read so long-running
    sessions never retain stale snapshots in memory.
    """

    def __init__(
        self,
        max_frames: int = DEFAULT_MAX_FRAMES,
        ttl_seconds: float = DEFAULT_FRAME_TTL_SECONDS,
    ):
        self._max_frames = max(1, int(max_frames))
        self._ttl_seconds = float(ttl_seconds)
        self._frames: list[ToolFrame] = []
        self._lock = threading.Lock()

    def record(
        self,
        tool_name: str,
        category: str,
        slots: dict[str, Any] | None = None,
        *,
        now: float | None = None,
        wall_now: datetime | None = None,
    ) -> ToolFrame:
        mono_now = time.monotonic() if now is None else float(now)
        dt_now = datetime.now() if wall_now is None else wall_now
        frame = ToolFrame(
            tool_name=tool_name,
            category=category,
            slots=normalize_relative_time(slots or {}, dt_now),
            created_at=mono_now,
            expires_at=mono_now + self._ttl_seconds,
            active=True,
        )
        with self._lock:
            self._frames.append(frame)
            if len(self._frames) > self._max_frames:
                del self._frames[0]
        return frame

    def active_frames(self, now: float | None = None) -> tuple[ToolFrame, ...]:
        mono_now = time.monotonic() if now is None else float(now)
        with self._lock:
            alive = [
                frame
                for frame in self._frames
                if frame.active and frame.expires_at > mono_now
            ]
            self._frames = alive
            return tuple(alive)

    def deactivate_by_tool(self, tool_name: str) -> int:
        """Event-driven invalidation (e.g. playback ended -> invalidate music frame)."""
        with self._lock:
            kept: list[ToolFrame] = []
            removed = 0
            for frame in self._frames:
                if frame.active and frame.tool_name == tool_name:
                    removed += 1
                else:
                    kept.append(frame)
            self._frames = kept
            return removed

    def to_recent_context(self, now: float | None = None) -> RecentToolContext:
        frames = self.active_frames(now=now)
        return RecentToolContext(
            tool_names=tuple(f.tool_name for f in frames),
            categories=frozenset(f.category for f in frames),
            frames=frames,
        )

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
