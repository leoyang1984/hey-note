"""Non-blocking macOS system sound cues."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

WAKE_SOUND = Path("/System/Library/Sounds/Tink.aiff")
DONE_SOUND = Path("/System/Library/Sounds/Glass.aiff")
SLEEP_SOUND = Path("/System/Library/Sounds/Pop.aiff")


def _play(path: Path) -> None:
    if sys.platform != "darwin" or not path.is_file():
        return
    try:
        subprocess.Popen(
            ["afplay", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def play_wake() -> None:
    _play(WAKE_SOUND)


def play_done() -> None:
    _play(DONE_SOUND)


def play_sleep() -> None:
    _play(SLEEP_SOUND)
