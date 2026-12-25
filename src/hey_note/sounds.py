"""Non-blocking macOS system sound cues."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .audio_bridge import BaseAudioIO

WAKE_SOUND = Path("/System/Library/Sounds/Tink.aiff")
DONE_SOUND = Path("/System/Library/Sounds/Glass.aiff")
SLEEP_SOUND = Path("/System/Library/Sounds/Pop.aiff")

_READY_TONE_CACHE: dict[int, bytes] = {}


def _synth_soft_note(
    freq_hz: float,
    dur_sec: float,
    sample_rate: int,
    attack_sec: float = 0.005,
    decay_tau_sec: float = 0.022,
) -> np.ndarray:
    n = max(1, int(sample_rate * dur_sec))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = np.sin(2.0 * np.pi * freq_hz * t) + 0.15 * np.sin(2.0 * np.pi * freq_hz * 2.0 * t)
    env = np.exp(-t / decay_tau_sec).astype(np.float32)
    attack_n = min(n, max(1, int(sample_rate * attack_sec)))
    env[:attack_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, attack_n, dtype=np.float32)))
    fade_out_n = min(n, max(1, int(sample_rate * 0.006)))
    env[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)
    return wave * env


def synthesize_ready_tone_pcm(sample_rate: int = 24000) -> bytes:
    """Synthesize a soft ~80ms rising E5->A5 PCM cue (+35ms tail silence) for mic-ready feedback."""
    cached = _READY_TONE_CACHE.get(sample_rate)
    if cached is not None:
        return cached

    total_tone_sec = 0.080
    tail_sec = 0.035
    total_n = int(sample_rate * (total_tone_sec + tail_sec))
    mix = np.zeros(total_n, dtype=np.float32)

    n1 = _synth_soft_note(660.0, 0.045, sample_rate, attack_sec=0.005, decay_tau_sec=0.020)
    mix[: n1.size] += n1

    n2_start = int(sample_rate * 0.030)
    n2 = _synth_soft_note(880.0, 0.050, sample_rate, attack_sec=0.005, decay_tau_sec=0.024)
    mix[n2_start : n2_start + n2.size] += n2 * 0.90

    peak = float(np.max(np.abs(mix))) or 1.0
    scaled = mix * (0.18 / peak)
    pcm = (np.clip(scaled, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    _READY_TONE_CACHE[sample_rate] = pcm
    return pcm


def play_ready_tone(
    audio_io: BaseAudioIO | None,
    cancel_event: threading.Event | None = None,
    sample_rate: int = 24000,
) -> bool:
    """Play the gentle mic-ready chime synchronously through audio_io. Returns True if interrupted."""
    if audio_io is None:
        return False
    pcm = synthesize_ready_tone_pcm(sample_rate)
    ev = cancel_event if cancel_event is not None else threading.Event()
    try:
        audio_io.begin_tts_playback()
        audio_io.write_tts_pcm(pcm)
        return bool(audio_io.finish_tts_playback(ev))
    except Exception:
        try:
            audio_io.stop_tts_playback()
        except Exception:
            pass
        return False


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
