"""macOS LaunchAgent manager for HeyNote.app login autostart."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import shlex
import subprocess

LAUNCH_AGENT_LABEL = "com.local.heynote"
LAUNCH_AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
PLIST_PATH = LAUNCH_AGENTS_DIR / f"{LAUNCH_AGENT_LABEL}.plist"
LOG_PATH = Path.home() / "Library" / "Logs" / "hey-note.log"


def build_launch_agent_plist(
    app_path: Path,
    log_path: Path = LOG_PATH,
) -> dict[str, object]:
    """Build LaunchAgent plist waiting up to 20s for external volume mount before launching app."""
    bin_path = app_path / "Contents" / "MacOS" / "HeyNote"
    script = (
        f'i=0; while [ ! -x {shlex.quote(str(bin_path))} ] && [ "$i" -lt 10 ]; do '
        'sleep 2; i=$((i+1)); done; '
        f'[ -x {shlex.quote(str(bin_path))} ] && exec open -a {shlex.quote(str(app_path))}'
    )
    return {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": ["/bin/sh", "-c", script],
        "RunAtLoad": True,
        "KeepAlive": False,
        "ProcessType": "Interactive",
        "LimitLoadToSessionType": "Aqua",
        "StandardOutPath": str(log_path),
        "StandardErrorPath": str(log_path),
    }


def is_autostart_enabled(plist_path: Path = PLIST_PATH) -> bool:
    return plist_path.is_file()


def enable_autostart(
    app_path: Path,
    plist_path: Path = PLIST_PATH,
    log_path: Path = LOG_PATH,
) -> tuple[bool, str]:
    """Write LaunchAgent plist so macOS launches HeyNote.app automatically at next login.

    Intentionally avoids `launchctl bootstrap` so we do not double-launch an already-running app.
    """
    if not (app_path / "Contents" / "MacOS" / "HeyNote").is_file():
        return False, f"未找到 {app_path.name}，请先运行 scripts/build_app.py 构建。"
    try:
        plist_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        data = build_launch_agent_plist(app_path, log_path=log_path)
        with plist_path.open("wb") as f:
            plistlib.dump(data, f)
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def disable_autostart(plist_path: Path = PLIST_PATH) -> tuple[bool, str]:
    """Remove LaunchAgent plist and unload if registered in launchd."""
    try:
        uid = os.getuid()
        subprocess.run(
            ["launchctl", "bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if plist_path.exists():
            plist_path.unlink()
        return True, "ok"
    except Exception as exc:
        return False, str(exc)
