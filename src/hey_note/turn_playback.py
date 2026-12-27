"""Keep playback commands tied to the turn and stream that issued them."""

from __future__ import annotations

from contextvars import ContextVar
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .audio_bridge import BaseAudioIO

_tool_cancel: ContextVar[threading.Event | None] = ContextVar("tool_turn_cancel", default=None)


def tool_turn_cancelled() -> bool:
    cancel = _tool_cancel.get()
    return cancel is not None and cancel.is_set()


def run_turn_tool(cancel: threading.Event, execute, *args, **kwargs):
    if cancel.is_set():
        return {"ok": False, "error": "turn_cancelled"}
    token = _tool_cancel.set(cancel)
    try:
        return execute(*args, **kwargs)
    finally:
        _tool_cancel.reset(token)


class PlaybackGate:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.owner: TurnPlayback | None = None

    def cancel(self, event: threading.Event) -> None:
        # Do not wait for the output lock on the microphone or UI thread.
        if event.is_set():
            return
        event.set()
        owner = self.owner
        if owner is not None and owner.cancel_event is event:
            threading.Thread(target=owner.stop_tts_playback, daemon=True).start()


class TurnPlayback:
    def __init__(self, target: BaseAudioIO, gate: PlaybackGate, cancel_event: threading.Event):
        self.target = target
        self.gate = gate
        self.cancel_event = cancel_event

    def begin_tts_playback(self) -> None:
        if self.cancel_event.is_set():
            return
        with self.gate.lock:
            if self.cancel_event.is_set():
                return
            owner = self.gate.owner
            if owner is not None:
                owner._stop_locked()
            self.gate.owner = self
            if self.cancel_event.is_set():
                self.gate.owner = None
                return
            try:
                self.target.begin_tts_playback()
            except Exception:
                self._stop_locked()
                raise

    def write_tts_pcm(self, pcm: bytes) -> None:
        if self.cancel_event.is_set() or self.gate.owner is not self:
            return
        with self.gate.lock:
            if self.gate.owner is self and not self.cancel_event.is_set():
                self.target.write_tts_pcm(pcm)

    def finish_tts_playback(self, cancel_event: threading.Event) -> bool:
        if self.gate.owner is not self:
            return True
        with self.gate.lock:
            if self.gate.owner is not self:
                return True
            if self.cancel_event.is_set():
                self._stop_locked()
                return True
            try:
                return self.target.finish_tts_playback(self.cancel_event)
            except Exception:
                self._stop_locked()
                raise
            finally:
                self.gate.owner = None

    def stop_tts_playback(self) -> None:
        if self.gate.owner is not self:
            return
        with self.gate.lock:
            if self.gate.owner is self:
                self._stop_locked()

    def _stop_locked(self) -> None:
        self.gate.owner = None
        try:
            self.target.stop_tts_playback()
        except Exception as exc:
            print(f"[Audio] 停止播报失败 ({type(exc).__name__})", flush=True)
