"""Lightweight local macOS system & utility tools for hey-note ToolRegistry."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse

_WEEKDAYS_ZH = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_BARE_DOMAIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::\d+)?(?:/.*)?$")

SAFE_SYSTEM_ACTIONS = frozenset(
    {
        "lock_screen",
        "open_settings",
        "sleep_display",
        "volume_up",
        "volume_down",
        "volume_mute",
        "volume_unmute",
    }
)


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


def format_time_speech(info: dict[str, Any], include_date: bool = False) -> str:
    """Format local time info into concise natural spoken Chinese."""
    date_str = str(info.get("date", ""))
    time_str = str(info.get("time", ""))
    weekday = str(info.get("weekday", ""))
    try:
        hour_s, min_s = time_str.split(":", 1)
        hour = int(hour_s)
        minute = int(min_s)
    except ValueError:
        return f"现在是{time_str}，今天是{weekday}。" if weekday else f"现在是{time_str}。"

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
    spoken_time = f"{period}{hour12}点整" if minute == 0 else f"{period}{hour12}点{minute}分"

    if include_date and "-" in date_str:
        parts = date_str.split("-")
        if len(parts) == 3:
            month = int(parts[1])
            day = int(parts[2])
            return f"今天是{month}月{day}日，{weekday}，现在是{spoken_time}。"
    return f"现在是{spoken_time}，今天是{weekday}。"


def format_volume_speech(res: dict[str, Any]) -> str:
    """Format volume tool result into concise natural spoken Chinese."""
    action = str(res.get("action", "")).lower()
    vol = int(res.get("volume", 50))
    muted = bool(res.get("muted", False))
    if action == "mute":
        return "已经静音了。"
    if action == "unmute":
        return f"已经取消静音，当前音量是百分之{vol}。"
    if action == "get":
        return "当前处于静音状态。" if muted else f"当前音量是百分之{vol}。"
    return f"音量已经调到百分之{vol}了。"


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
    """Read or adjust macOS system output volume in a single osascript call."""
    act = (action or "").strip().lower()
    if act not in ("get", "set", "up", "down", "mute", "unmute"):
        return {"ok": False, "error": f"unsupported_volume_action:{act}"}
    if sys.platform != "darwin":
        return {"ok": False, "error": "unsupported_platform"}
    try:
        if act == "get":
            cur_vol, cur_muted = _read_macos_volume()
            return {"ok": True, "action": act, "volume": cur_vol, "muted": cur_muted}

        if act == "set":
            if level is None:
                return {"ok": False, "error": "missing_volume_level"}
            new_vol = max(0, min(100, int(level)))
            args = ["osascript", "-e", f"set volume output volume {new_vol}"]
            if new_vol > 0:
                args.extend(["-e", "set volume output muted false"])
            subprocess.run(
                args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5,
            )
            return {"ok": True, "action": act, "volume": new_vol, "muted": False}

        if act == "mute":
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    "set volume output muted true",
                    "-e",
                    "output volume of (get volume settings)",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            raw = res.stdout.strip()
            vol = int(raw) if raw.isdigit() else 0
            return {"ok": True, "action": act, "volume": vol, "muted": True}

        if act == "unmute":
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    "set volume output muted false",
                    "-e",
                    "output volume of (get volume settings)",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            raw = res.stdout.strip()
            vol = int(raw) if raw.isdigit() else 50
            return {"ok": True, "action": act, "volume": vol, "muted": False}

        # up / down: compute and apply in a single AppleScript invocation
        delta = 15 if act == "up" else -15
        script_lines = [
            "set curVol to output volume of (get volume settings)",
            f"set newVol to curVol + ({delta})",
            "if newVol > 100 then set newVol to 100",
            "if newVol < 0 then set newVol to 0",
            "set volume output volume newVol",
        ]
        if act == "up":
            script_lines.append("set volume output muted false")
        script_lines.append("return newVol")
        cmd = ["osascript"]
        for line in script_lines:
            cmd.extend(["-e", line])
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        raw = res.stdout.strip()
        new_vol = int(raw) if raw.isdigit() else 50
        return {"ok": True, "action": act, "volume": new_vol, "muted": False}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def execute_open_folder(path: str) -> dict[str, Any]:
    """Open an existing local folder (expanding ~) in Finder."""
    raw = (path or "").strip()
    if not raw:
        return {"ok": False, "error": "empty_folder_path"}
    resolved = Path(raw).expanduser()
    if not resolved.exists():
        return {"ok": False, "error": "folder_not_found", "path": str(resolved)}
    if sys.platform != "darwin":
        return {"ok": False, "error": "unsupported_platform", "path": str(resolved)}
    try:
        res = subprocess.run(
            ["open", str(resolved)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if res.returncode == 0:
            return {"ok": True, "path": str(resolved)}
        return {"ok": False, "error": "open_folder_failed", "path": str(resolved)}
    except OSError as exc:
        return {"ok": False, "error": str(exc), "path": str(resolved)}


def execute_system_action(action: str) -> dict[str, Any]:
    """Execute one of the whitelisted, safe macOS system actions."""
    act = (action or "").strip().lower()
    if act not in SAFE_SYSTEM_ACTIONS:
        return {"ok": False, "error": f"unsupported_system_action:{act}"}
    if act == "volume_up":
        return control_system_volume("up")
    if act == "volume_down":
        return control_system_volume("down")
    if act == "volume_mute":
        return control_system_volume("mute")
    if act == "volume_unmute":
        return control_system_volume("unmute")
    if sys.platform != "darwin":
        return {"ok": False, "error": "unsupported_platform", "action": act}
    try:
        if act == "lock_screen":
            res = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to keystroke "q" using {command down, control down}',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
            return {"ok": res.returncode == 0, "action": act} if res.returncode == 0 else {"ok": False, "error": "lock_screen_failed", "action": act}
        if act == "sleep_display":
            res = subprocess.run(
                ["pmset", "displaysleepnow"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
            return {"ok": res.returncode == 0, "action": act} if res.returncode == 0 else {"ok": False, "error": "sleep_display_failed", "action": act}
        if act == "open_settings":
            res = subprocess.run(
                ["open", "-a", "System Settings"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
            return {"ok": res.returncode == 0, "action": act} if res.returncode == 0 else {"ok": False, "error": "open_settings_failed", "action": act}
        return {"ok": False, "error": f"unsupported_system_action:{act}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "action": act}
