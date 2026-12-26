"""macOS LaunchAgent manager for HeyNote.app login autostart."""

from __future__ import annotations

import os
from pathlib import Path
import plistlib
import re
import shlex
import subprocess

LAUNCH_AGENT_LABEL = "com.local.heynote"
LAUNCH_AGENTS_DIR = Path.home() / "Library" / "LaunchAgents"
PLIST_PATH = LAUNCH_AGENTS_DIR / f"{LAUNCH_AGENT_LABEL}.plist"
LOG_PATH = Path.home() / "Library" / "Logs" / "hey-note.log"

READY_MARKER = "Hey Note 已启动"
DEFAULT_STARTUP_DELAY_SEC = 8
DEFAULT_READY_TIMEOUT_SEC = 30
DEFAULT_MAX_ATTEMPTS = 3


def _escape_ere(value: str) -> str:
    """Escape POSIX extended regex metacharacters."""
    return re.sub(r"([\\.^$*+?()\[\]{}|])", r"\\\1", value)


def build_launch_agent_script(
    app_path: Path,
    log_path: Path = LOG_PATH,
    *,
    startup_delay_sec: int = DEFAULT_STARTUP_DELAY_SEC,
    ready_timeout_sec: int = DEFAULT_READY_TIMEOUT_SEC,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> str:
    """Build POSIX /bin/sh startup script with Aqua wait, settle delay, cleanup, and retries."""
    startup_delay_sec = max(0, int(startup_delay_sec))
    ready_timeout_sec = max(2, int(ready_timeout_sec))
    max_attempts = max(1, int(max_attempts))

    bin_path = app_path / "Contents" / "MacOS" / "HeyNote"
    app_pat = f"^{_escape_ere(str(bin_path))}($|[[:space:]])"
    bridge_pat = (
        f"^{_escape_ere(str(app_path.parent))}"
        r"/(HeyNote\.app/Contents/MacOS|bin)/HeyNoteAudioBridge($|[[:space:]])"
    )
    ready_polls = max(1, (ready_timeout_sec + 1) // 2)

    lines = [
        f"APP_PATH={shlex.quote(str(app_path))}",
        f"APP_BIN={shlex.quote(str(bin_path))}",
        f"LOG_FILE={shlex.quote(str(log_path))}",
        f"APP_PAT={shlex.quote(app_pat)}",
        f"BRIDGE_PAT={shlex.quote(bridge_pat)}",
        f"READY_MARKER={shlex.quote(READY_MARKER)}",
        "stop_stale() {",
        '  if pgrep -f "$APP_PAT" >/dev/null 2>&1 || pgrep -f "$BRIDGE_PAT" >/dev/null 2>&1; then',
        '    pkill -TERM -f "$APP_PAT" >/dev/null 2>&1 || true',
        '    pkill -TERM -f "$BRIDGE_PAT" >/dev/null 2>&1 || true',
        "    s=0",
        '    while [ "$s" -lt 5 ]; do',
        '      if ! pgrep -f "$APP_PAT" >/dev/null 2>&1 && ! pgrep -f "$BRIDGE_PAT" >/dev/null 2>&1; then',
        "        return 0",
        "      fi",
        "      sleep 1",
        "      s=$((s+1))",
        "    done",
        '    if pgrep -f "$APP_PAT" >/dev/null 2>&1; then pkill -KILL -f "$APP_PAT" >/dev/null 2>&1 || true; fi',
        '    if pgrep -f "$BRIDGE_PAT" >/dev/null 2>&1; then pkill -KILL -f "$BRIDGE_PAT" >/dev/null 2>&1 || true; fi',
        "    sleep 1",
        "  fi",
        "}",
        "i=0",
        'while [ ! -x "$APP_BIN" ] && [ "$i" -lt 10 ]; do sleep 2; i=$((i+1)); done',
        'if [ ! -x "$APP_BIN" ]; then echo "[AutoStart] binary not found: $APP_BIN"; exit 1; fi',
        "w=0",
        'while ! pgrep -x Dock >/dev/null 2>&1 && [ "$w" -lt 10 ]; do sleep 2; w=$((w+1)); done',
    ]
    if startup_delay_sec > 0:
        lines.append(f"sleep {startup_delay_sec}")
    lines.extend(
        [
            'if pgrep -f "$APP_PAT" >/dev/null 2>&1 && pgrep -f "$BRIDGE_PAT" >/dev/null 2>&1; then',
            '  echo "[AutoStart] HeyNote already running cleanly, skipping."',
            "  exit 0",
            "fi",
            "attempt=1",
            f'while [ "$attempt" -le {max_attempts} ]; do',
            "  stop_stale",
            '  if [ -f "$LOG_FILE" ]; then START_LINE=$(wc -l < "$LOG_FILE" | tr -d " "); else START_LINE=0; fi',
            f'  echo "[AutoStart] attempt $attempt/{max_attempts}: launching HeyNote.app"',
            '  open -a "$APP_PATH"',
            "  p=0",
            f'  while [ "$p" -lt {ready_polls} ]; do',
            "    sleep 2",
            "    p=$((p+1))",
            '    if pgrep -f "$APP_PAT" >/dev/null 2>&1 && tail -n +"$((START_LINE + 1))" "$LOG_FILE" 2>/dev/null | grep -qF "$READY_MARKER"; then',
            '      echo "[AutoStart] HeyNote ready on attempt $attempt"',
            "      exit 0",
            "    fi",
            "  done",
            f'  echo "[AutoStart] attempt $attempt/{max_attempts} timed out, cleaning up..."',
            "  stop_stale",
            f'  if [ "$attempt" -lt {max_attempts} ]; then sleep 3; fi',
            "  attempt=$((attempt+1))",
            "done",
            f'echo "[AutoStart] failed to verify startup after {max_attempts} attempts"',
            "exit 1",
        ]
    )
    return "\n".join(lines)


def build_launch_agent_plist(
    app_path: Path,
    log_path: Path = LOG_PATH,
    *,
    startup_delay_sec: int = DEFAULT_STARTUP_DELAY_SEC,
    ready_timeout_sec: int = DEFAULT_READY_TIMEOUT_SEC,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, object]:
    """Build LaunchAgent plist waiting for volume/Aqua/audio settle with readiness retries."""
    script = build_launch_agent_script(
        app_path,
        log_path=log_path,
        startup_delay_sec=startup_delay_sec,
        ready_timeout_sec=ready_timeout_sec,
        max_attempts=max_attempts,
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
