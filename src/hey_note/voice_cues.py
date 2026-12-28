"""Local pre-recorded voice cues (zero-token, <30ms Xiaohe 3.0 cached PCM playback)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import threading
from typing import TYPE_CHECKING

from .config import PROJECT_ROOT
from .performance import playback, play_event

if TYPE_CHECKING:
    from .audio_bridge import BaseAudioIO
    from .tts import DoubaoStreamingTTS, NeuTTSStreamingTTS

VOICE_CUES: dict[str, str] = {
    "wake": "我在，你说。",
    "note_ready": "你说吧，我已经准备好记录。",
    "note_saved": "已经整理好，记进今天的笔记了。",
    "note_failed": "没记上，笔记文件现在写不进去。",
    "dictate_ready": "请说要输入的内容。",
    "dictate_done": "已经输好了。",
    "dictate_sent": "已经输入并发送了。",
    "dictate_undone": "已经撤回了。",
    "app_opened": "好，正在打开。",
    "light_done": "好了。",
    "working": "好，我看一下。",
}

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


class VoiceCuePlayer:
    """Caches short fixed voice prompts as raw 24 kHz mono int16 LE PCM files."""

    def __init__(
        self,
        voice: str,
        project_root: Path = PROJECT_ROOT,
        sample_rate: int = 24000,
    ) -> None:
        self.voice = voice
        self.sample_rate = sample_rate
        slug = _SAFE_SLUG_RE.sub("_", voice.strip()).strip("_") or "default"
        self.cache_dir = project_root / "assets" / "voice_cache" / slug
        self._lock = threading.Lock()
        self._pcm_cache: dict[str, bytes] = {}
        self.reload()

    def cue_text(self, key: str) -> str:
        return VOICE_CUES.get(key, "")

    def reload(self) -> int:
        loaded: dict[str, bytes] = {}
        for key in VOICE_CUES:
            pcm_path = self.cache_dir / f"{key}.pcm"
            if pcm_path.is_file():
                data = pcm_path.read_bytes()
                if len(data) >= 2:
                    # Ensure even byte length for int16 PCM frames
                    if len(data) % 2:
                        data = data[:-1]
                    loaded[key] = data
        with self._lock:
            self._pcm_cache = loaded
        return len(loaded)

    def cached_count(self) -> int:
        with self._lock:
            return len(self._pcm_cache)

    def has_cue(self, key: str) -> bool:
        with self._lock:
            return key in self._pcm_cache

    def duration_sec(self, key: str) -> float:
        with self._lock:
            data = self._pcm_cache.get(key)
        if not data:
            return 0.0
        return len(data) / (self.sample_rate * 2)

    def ensure_cached(
        self,
        tts: "DoubaoStreamingTTS | NeuTTSStreamingTTS | None",
        on_progress: Callable[[str, int, float], None] | None = None,
    ) -> int:
        """Synthesize any missing voice cue PCM files atomically."""
        if tts is None:
            return self.cached_count()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for key, text in VOICE_CUES.items():
            if self.has_cue(key):
                continue
            pcm_path = self.cache_dir / f"{key}.pcm"
            tmp_path = self.cache_dir / f".{key}.pcm.tmp"
            try:
                pcm = tts.synthesize_pcm(text)
                if len(pcm) % 2:
                    pcm = pcm[:-1]
                tmp_path.write_bytes(pcm)
                tmp_path.replace(pcm_path)
                with self._lock:
                    self._pcm_cache[key] = pcm
                if on_progress is not None:
                    on_progress(key, len(pcm), len(pcm) / (self.sample_rate * 2))
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                print(f"[VoiceCues] 预生成 {key!r} 失败: {exc}")
        return self.cached_count()

    @playback("cache")
    def play(
        self,
        key: str,
        audio_io: BaseAudioIO | None,
        cancel_event: threading.Event | None = None,
        fallback_fn: Callable[[], None] | None = None,
    ) -> tuple[bool, bool]:
        """Play a cached voice cue through audio_io. Returns (played_voice, interrupted)."""
        ev = cancel_event if cancel_event is not None else threading.Event()
        if ev.is_set():
            return False, True
        with self._lock:
            pcm = self._pcm_cache.get(key)
        if not pcm or audio_io is None:
            if fallback_fn is not None and not ev.is_set():
                fallback_fn()
            return False, ev.is_set()

        slice_bytes = int(self.sample_rate * 0.04) * 2  # 40ms @ 24kHz int16
        interrupted = False

        play_event("first_pcm")
        audio_io.begin_tts_playback()
        try:
            for offset in range(0, len(pcm), slice_bytes):
                if ev.is_set():
                    interrupted = True
                    break
                audio_io.write_tts_pcm(pcm[offset : offset + slice_bytes])
                if offset == 0:
                    play_event("first_write")
            if interrupted or ev.is_set():
                audio_io.stop_tts_playback()
                interrupted = True
            else:
                interrupted = audio_io.finish_tts_playback(ev)
        except Exception:
            try:
                audio_io.stop_tts_playback()
            except Exception:
                pass
            if fallback_fn is not None and not ev.is_set():
                fallback_fn()
            return False, ev.is_set()
        return True, interrupted
