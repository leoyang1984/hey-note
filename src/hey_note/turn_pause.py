"""Observe candidate pauses without making endpoint or dispatch decisions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class MicSpan:
    stream: int
    start: int


@dataclass(frozen=True, slots=True)
class PauseCandidate:
    turn: int
    mode: str
    revision: int
    stream: int
    start: int
    end: int
    pause_start: int
    sample_rate: int
    pcm: bytes = field(repr=False)  # native float32 mono; read-only via np.frombuffer


class PauseCapture:
    """One local capture, owned and serialized by the daemon's state lock."""

    def __init__(self, turn: int, mode: str, sample_rate: int) -> None:
        self.turn = turn
        self.mode = mode
        self.sample_rate = sample_rate
        self.candidate: PauseCandidate | None = None
        self._revision = 0
        self._window = max(1, sample_rate // 50)
        self._pause_samples = int(sample_rate * 0.3)
        self._capacity = sample_rate * 3 * 4
        self._audio: deque[bytes] = deque()
        self._clear_signal()

    def _clear_signal(self) -> None:
        self.candidate = None
        self._span: MicSpan | None = None  # next expected source position
        self._audio.clear()
        self._bytes = 0
        self._tail = np.empty(0, dtype=np.float32)
        self._noise = 0.001
        self._last_voiced: int | None = None

    def observe(self, samples: np.ndarray, span: MicSpan | None, saw_speech: bool) -> None:
        if span is None or (self._span is not None and self._span != span):
            self._clear_signal()
        if span is None or not samples.size:
            return

        end = span.start + samples.size
        self._span = MicSpan(span.stream, end)
        pcm = samples[-self._capacity // 4:].tobytes()
        self._audio.append(pcm)
        self._bytes += len(pcm)
        while self._bytes > self._capacity:
            first = self._audio.popleft()
            excess = self._bytes - self._capacity
            self._bytes -= len(first)
            if len(first) > excess:
                kept = first[excess:]
                self._audio.appendleft(kept)
                self._bytes += len(kept)

        start = span.start - self._tail.size
        joined = np.concatenate((self._tail, samples)) if self._tail.size else samples
        count = joined.size // self._window * self._window
        self._tail = joined[count:].copy()
        frames = joined[:count].reshape(-1, self._window)
        for i, rms in enumerate(np.sqrt(np.mean(frames * frames, axis=1))):
            frame_end = start + (i + 1) * self._window
            if not saw_speech:
                self._noise = 0.95 * self._noise + 0.05 * min(float(rms), 0.01)
            elif rms >= max(0.003, 2.5 * self._noise):
                self._last_voiced = frame_end
                self.candidate = None

        # Publish at a chunk boundary, after checking every complete window for resumed speech.
        if (
            self.candidate is None and self._last_voiced is not None
            and start + count - self._last_voiced >= self._pause_samples
        ):
            self._revision += 1
            self.candidate = PauseCandidate(
                self.turn, self.mode, self._revision, span.stream, end - self._bytes // 4,
                end, self._last_voiced, self.sample_rate, b"".join(self._audio),
            )
