"""Lightweight local macOS system & utility tools for hey-note ToolRegistry."""

from __future__ import annotations

from datetime import datetime
import re
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_BARE_DOMAIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::\d+)?(?:/.*)?$")


def get_current_time_info(now: datetime | None = None) -> dict[str, Any]:
    """Return local date, time, and Chinese weekday."""
    ts = now or datetime.now()
    return {
        "ok": True,
        "date": ts.strftime("%Y-%m-%d"),
        "time": ts.strftime("%H:%M"),
        "weekday": _WEEKDAYS_ZH[ts.weekday()],
        "iso": ts.isoformat(timespec="seconds"),
    }


def validate_http_url(url: str) -> str:
    """Validate and normalize an http/https URL; reject unsafe schemes."""
    raw = (url or "").strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise ValueError("invalid_url")
    candidate = raw
    if "://" not in candidate:
        if _BARE_DOMAIN_RE.match(candidate):
            candidate = "https://" + candidate
        else:
            raise ValueError("unsupported_url_scheme")
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("unsupported_url_scheme")
    return candidate


def execute_open_url(url: str) -> dict[str, Any]:
    """Open a validated http/https URL in the user's default browser."""
    try:
        clean_url = validate_http_url(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if sys.platform != "darwin":
        return {"ok": False, "error": "unsupported_platform"}
    try:
        res = subprocess.run(
            ["open", clean_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0:
            return {"ok": True, "url": clean_url}
        return {"ok": False, "error": "open_url_failed", "url": clean_url}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}


def _read_macos_volume() -> tuple[int, bool]:
    res = subprocess.run(
        ["osascript", "-e", "get volume settings"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    out = res.stdout.strip()
    m_vol = re.search(r"output volume:(\d+)", out)
    m_mute = re.search(r"output muted:(true|false)", out)
    vol = int(m_vol.group(1)) if m_vol else 50
    muted = (m_mute.group(1) == "true") if m_mute else False
    return vol, muted


def control_system_volume(action: str, level: int | None = None) -> dict[str, Any]:
    """Read or adjust macOS system output volume via osascript."""
    act = (action or "").strip().lower()
    if act not in ("get", "set", "up", "down", "mute", "unmute"):
        return {"ok": False, "error": f"unsupported_volume_action:{act}"}
    if sys.platform != "darwin":
        return {"ok": False, "error": "unsupported_platform"}
    try:
        cur_vol, cur_muted = _read_macos_volume()
        new_vol = cur_vol
        new_muted = cur_muted
        cmds: list[str] = []

        if act == "set":
            if level is None:
                return {"ok": False, "error": "missing_volume_level"}
            new_vol = max(0, min(100, int(level)))
            cmds.append(f"set volume output volume {new_vol}")
            if new_vol > 0 and cur_muted:
                new_muted = False
                cmds.append("set volume output muted false")
        elif act == "up":
            new_vol = max(0, min(100, cur_vol + 15))
            cmds.append(f"set volume output volume {new_vol}")
            if cur_muted:
                new_muted = False
                cmds.append("set volume output muted false")
        elif act == "down":
            new_vol = max(0, min(100, cur_vol - 15))
            cmds.append(f"set volume output volume {new_vol}")
        elif act == "mute":
            new_muted = True
            cmds.append("set volume output muted true")
        elif act == "unmute":
            new_muted = False
            cmds.append("set volume output muted false")

        for cmd in cmds:
            subprocess.run(
                ["osascript", "-e", cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5,
            )

        return {"ok": True, "action": act, "volume": new_vol, "muted": new_muted}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
