"""Lightweight persistent local voice reminders for hey-note."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import threading
import time
import uuid

from .config import PROJECT_ROOT

DEFAULT_STALE_GRACE_SEC = 600.0  # 10 min grace for missed reminders on restart
_MAX_DELAY_MINUTES = 10080.0  # 7 days

_GENERIC_TITLES = frozenset({"时间到了", "倒计时结束", "倒计时", "提醒"})
_DATE_TIME_RE = re.compile(
    r"^(?:(\d{4})-(\d{1,2})-(\d{1,2})[\sT]+)?(\d{1,2}):(\d{1,2})$"
)


@dataclass(frozen=True)
class Reminder:
    id: str
    title: str
    due_ts: float
    created_ts: float


def resolve_reminders_path(
    configured_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve reminders.json path (env override or project root default)."""
    if configured_path is not None:
        return configured_path.expanduser()
    return project_root / "reminders.json"


def parse_at_time(at_time: str, now: datetime | None = None) -> datetime:
    """Parse 'HH:MM', 'H:MM', or 'YYYY-MM-DD HH:MM' into a local datetime.
    When date is omitted and the target time has already passed today, rolls to tomorrow.
    """
    ref = now or datetime.now()
    cleaned = (at_time or "").strip().replace("：", ":")
    m = _DATE_TIME_RE.match(cleaned)
    if not m:
        raise ValueError(f"invalid_at_time:{at_time}")
    year_s, month_s, day_s, hour_s, min_s = m.groups()
    hour = int(hour_s)
    minute = int(min_s)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"invalid_at_time:{at_time}")
    if year_s and month_s and day_s:
        return datetime(int(year_s), int(month_s), int(day_s), hour, minute)
    candidate = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= ref:
        candidate += timedelta(days=1)
    return candidate


def _spoken_clock(dt: datetime) -> str:
    hour = dt.hour
    minute = dt.minute
    if hour < 6:
        period = "凌晨"
    elif hour < 9:
        period = "早上"
    elif hour < 12:
        period = "上午"
    elif hour == 12:
        period = "中午"
    elif hour < 18:
        period = "下午"
    else:
        period = "晚上"
    hour12 = 0 if hour == 0 else (hour % 12 or 12)
    return f"{period}{hour12}点整" if minute == 0 else f"{period}{hour12}点{minute}分"


def format_reminder_time(due_ts: float, now: datetime | None = None) -> str:
    """Format a reminder timestamp concisely for menu bar / HUD display."""
    ref = now or datetime.now()
    dt = datetime.fromtimestamp(due_ts)
    hm = dt.strftime("%H:%M")
    if dt.date() == ref.date():
        return hm
    if dt.date() == (ref.date() + timedelta(days=1)):
        return f"明天 {hm}"
    return dt.strftime("%m-%d %H:%M")


def format_reminder_added_speech(
    rem: Reminder,
    delay_minutes: float | None = None,
    now: datetime | None = None,
) -> str:
    """Format a natural concise Chinese confirmation after scheduling a reminder."""
    ref = now or datetime.now()
    title = rem.title.strip()
    is_generic = title in _GENERIC_TITLES
    if delay_minutes is not None:
        secs = round(delay_minutes * 60)
        if secs < 60:
            when = f"{secs}秒后"
        elif secs % 3600 == 0:
            when = f"{secs // 3600}小时后"
        elif secs == 1800:
            when = "半小时后"
        elif secs % 60 == 0:
            when = f"{secs // 60}分钟后"
        else:
            when = f"{secs // 60}分{secs % 60}秒后"
        if is_generic:
            return f"好的，{when}叫你。"
        return f"好的，{when}提醒你{title}。"

    dt = datetime.fromtimestamp(rem.due_ts)
    day_prefix = ""
    if dt.date() == (ref.date() + timedelta(days=1)):
        day_prefix = "明天"
    elif dt.date() != ref.date():
        day_prefix = f"{dt.month}月{dt.day}日"
    when = f"{day_prefix}{_spoken_clock(dt)}"
    if is_generic:
        return f"好的，{when}叫你。"
    return f"好的，{when}提醒你{title}。"


def format_reminders_list_speech(
    reminders: list[Reminder],
    now: datetime | None = None,
) -> str:
    """Format active reminders concisely for spoken playback."""
    if not reminders:
        return "你现在没有待触发的提醒。"
    ref = now or datetime.now()
    parts: list[str] = []
    for rem in reminders[:5]:
        dt = datetime.fromtimestamp(rem.due_ts)
        day_prefix = "明天" if dt.date() == (ref.date() + timedelta(days=1)) else ""
        if dt.date() > (ref.date() + timedelta(days=1)):
            day_prefix = f"{dt.month}月{dt.day}日"
        parts.append(f"{day_prefix}{_spoken_clock(dt)}{rem.title}")
    summary = "，".join(parts)
    if len(reminders) > 5:
        return f"目前有{len(reminders)}条提醒，最近的是：{summary}。"
    return f"目前有{len(reminders)}条提醒：{summary}。"


def format_reminder_due_speech(title: str) -> str:
    """Format the spoken alert when a reminder fires."""
    cleaned = (title or "").strip().strip("。！!，,")
    if not cleaned or cleaned in _GENERIC_TITLES:
        return "提醒你一下，倒计时结束了。"
    if cleaned.startswith("记得"):
        return f"提醒你一下，到点了，{cleaned}。"
    return f"提醒你一下，到点了，记得{cleaned}。"


class ReminderStore:
    """Thread-safe JSON-backed reminder scheduler store."""

    def __init__(
        self,
        path: Path,
        now_fn: Callable[[], float] = time.time,
        stale_grace_sec: float = DEFAULT_STALE_GRACE_SEC,
    ) -> None:
        self.path = path
        self._now = now_fn
        self._stale_grace_sec = stale_grace_sec
        self._lock = threading.Lock()
        self._items: list[Reminder] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, list):
            return
        now = self._now()
        loaded: list[Reminder] = []
        pruned = False
        for entry in raw:
            if not isinstance(entry, dict):
                pruned = True
                continue
            try:
                rem = Reminder(
                    id=str(entry["id"]),
                    title=str(entry["title"]).strip() or "倒计时结束",
                    due_ts=float(entry["due_ts"]),
                    created_ts=float(entry.get("created_ts", entry["due_ts"])),
                )
            except (KeyError, TypeError, ValueError):
                pruned = True
                continue
            if rem.due_ts < now - self._stale_grace_sec:
                pruned = True
                continue
            loaded.append(rem)
        loaded.sort(key=lambda r: r.due_ts)
        self._items = loaded
        if pruned:
            self._save_locked()

    def _save_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            payload = [
                {
                    "id": r.id,
                    "title": r.title,
                    "due_ts": r.due_ts,
                    "created_ts": r.created_ts,
                }
                for r in self._items
            ]
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.path)
        except OSError as exc:
            print(f"[Reminder] 保存提醒文件失败: {exc}", flush=True)

    def add(
        self,
        title: str,
        delay_minutes: float | None = None,
        at_time: str = "",
    ) -> tuple[Reminder | None, str]:
        now = self._now()
        clean_title = (title or "").strip().strip("。！!，,") or "倒计时结束"
        if delay_minutes is not None:
            try:
                mins = float(delay_minutes)
            except (TypeError, ValueError):
                return None, "invalid_delay"
            if mins <= 0 or mins > _MAX_DELAY_MINUTES:
                return None, "delay_out_of_range"
            due_ts = now + mins * 60.0
        elif at_time.strip():
            try:
                ref_dt = datetime.fromtimestamp(now)
                target_dt = parse_at_time(at_time, now=ref_dt)
            except ValueError as exc:
                return None, str(exc)
            due_ts = target_dt.timestamp()
        else:
            return None, "missing_time"

        rem = Reminder(
            id=uuid.uuid4().hex[:8],
            title=clean_title,
            due_ts=due_ts,
            created_ts=now,
        )
        with self._lock:
            self._items.append(rem)
            self._items.sort(key=lambda r: r.due_ts)
            self._save_locked()
        return rem, "ok"

    def list_active(self) -> list[Reminder]:
        with self._lock:
            return list(self._items)

    def cancel(
        self,
        query: str = "",
        cancel_all: bool = False,
        reminder_id: str = "",
    ) -> list[Reminder]:
        with self._lock:
            if not self._items:
                return []
            removed: list[Reminder] = []
            if cancel_all:
                removed = list(self._items)
                self._items = []
            elif reminder_id.strip():
                rid = reminder_id.strip()
                kept: list[Reminder] = []
                for item in self._items:
                    if item.id == rid:
                        removed.append(item)
                    else:
                        kept.append(item)
                self._items = kept
            elif query.strip():
                q = query.strip().lower()
                kept = []
                for item in self._items:
                    if q in item.title.lower():
                        removed.append(item)
                    else:
                        kept.append(item)
                self._items = kept
            else:
                # Default: cancel the most recently created reminder
                newest = max(self._items, key=lambda r: r.created_ts)
                self._items.remove(newest)
                removed = [newest]
            if removed:
                self._save_locked()
            return removed

    def pop_due(self, max_late_sec: float | None = None) -> list[Reminder]:
        now = self._now()
        grace = self._stale_grace_sec if max_late_sec is None else max_late_sec
        with self._lock:
            if not self._items:
                return []
            due: list[Reminder] = []
            kept: list[Reminder] = []
            changed = False
            for item in self._items:
                if item.due_ts <= now:
                    changed = True
                    if item.due_ts >= now - grace:
                        due.append(item)
                else:
                    kept.append(item)
            if changed:
                self._items = kept
                self._save_locked()
            return due
