"""Wake-word detector (Sherpa-ONNX KWS) and Silero VAD utterance collector."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np
import sherpa_onnx


def _pick_onnx(directory: Path, prefix: str) -> Path:
    int8_matches = sorted(directory.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    matches = sorted(directory.glob(f"{prefix}*.onnx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing {prefix}*.onnx in {directory}")


class WakeWordDetector:
    def __init__(
        self,
        kws_dir: Path,
        keywords_file: Path,
        sample_rate: int = 16000,
        num_threads: int = 2,
        keywords_score: float = 1.5,
        keywords_threshold: float = 0.15,
    ) -> None:
        if not kws_dir.is_dir():
            raise FileNotFoundError(
                f"KWS model directory missing: {kws_dir}; run scripts/download_models.py first."
            )
        if not keywords_file.is_file():
            raise FileNotFoundError(
                f"Keywords file missing: {keywords_file}; run scripts/download_models.py first."
            )

        encoder = _pick_onnx(kws_dir, "encoder")
        decoder = _pick_onnx(kws_dir, "decoder")
        joiner = _pick_onnx(kws_dir, "joiner")
        tokens = kws_dir / "tokens.txt"
        if not tokens.is_file():
            raise FileNotFoundError(f"Missing tokens.txt in {kws_dir}")

        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            keywords_file=str(keywords_file),
            num_threads=num_threads,
            sample_rate=int(sample_rate),
            keywords_score=keywords_score,
            keywords_threshold=keywords_threshold,
        )
        self._stream = self._spotter.create_stream()

    def reset(self) -> None:
        with self._lock:
            self._spotter.reset_stream(self._stream)

    def accept_chunk(self, samples: np.ndarray) -> str | None:
        """Feed a float32 mono chunk. Returns matched keyword label if triggered."""
        if samples.size == 0:
            return None
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            self._stream.accept_waveform(self._sample_rate, audio)
            while self._spotter.is_ready(self._stream):
                self._spotter.decode_stream(self._stream)
                result = self._spotter.get_result(self._stream)
                if result:
                    self._spotter.reset_stream(self._stream)
                    return result
        return None


class UtteranceCollector:
    """Wraps Silero VAD to collect a single complete spoken utterance."""

    def __init__(
        self,
        vad_path: Path,
        sample_rate: int = 16000,
        threshold: float = 0.55,
        min_silence_duration: float = 0.85,
        min_speech_duration: float = 0.25,
        window_size: int = 512,
        max_speech_duration: float = 20.0,
    ) -> None:
        if not vad_path.is_file():
            raise FileNotFoundError(
                f"Silero VAD model missing: {vad_path}; run scripts/download_models.py first."
            )
        silero_cfg = sherpa_onnx.SileroVadModelConfig(
            model=str(vad_path),
            threshold=threshold,
            min_silence_duration=min_silence_duration,
            min_speech_duration=min_speech_duration,
            window_size=window_size,
            max_speech_duration=max_speech_duration,
        )
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=silero_cfg,
            sample_rate=sample_rate,
            num_threads=1,
        )
        self._window_size = window_size
        self._lock = threading.Lock()
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60.0)
        self._remainder = np.zeros(0, dtype=np.float32)
        self._started_at = time.monotonic()
        self._saw_speech = False

    def reset(self) -> None:
        with self._lock:
            self._vad.reset()
            self._remainder = np.zeros(0, dtype=np.float32)
            self._started_at = time.monotonic()
            self._saw_speech = False

    def accept_chunk(
        self,
        samples: np.ndarray,
        initial_timeout: float = 6.0,
    ) -> tuple[str, np.ndarray | None]:
        """Feed float32 mono samples into Silero VAD.

        Returns (status, audio):
          - ("listening", None): still waiting / recording
          - ("utterance", np.ndarray): complete speech segment ready for STT
          - ("timeout", None): user stayed silent past initial_timeout
        """
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            if audio.size > 0:
                merged = np.concatenate([self._remainder, audio]) if self._remainder.size else audio
                offset = 0
                while offset + self._window_size <= merged.size:
                    frame = merged[offset : offset + self._window_size]
                    self._vad.accept_waveform(frame)
                    if self._vad.is_speech_detected():
                        self._saw_speech = True
                    offset += self._window_size
                self._remainder = merged[offset:]

            if not self._vad.empty():
                segments: list[np.ndarray] = []
                while not self._vad.empty():
                    seg = np.asarray(self._vad.front.samples, dtype=np.float32)
                    if seg.size > 0:
                        segments.append(seg)
                    self._vad.pop()
                if segments:
                    return "utterance", np.concatenate(segments)

            if not self._saw_speech and (time.monotonic() - self._started_at) >= initial_timeout:
                return "timeout", None

            return "listening", None

    @property
    def saw_speech(self) -> bool:
        """Whether the current collection has seen speech, without feeding Silero."""
        with self._lock:
            return self._saw_speech

    def is_speech_chunk(self, samples: np.ndarray) -> bool:
        """Feed chunk into Silero VAD and return True if speech is currently active."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return False
        with self._lock:
            merged = np.concatenate([self._remainder, audio]) if self._remainder.size else audio
            offset = 0
            detected = False
            while offset + self._window_size <= merged.size:
                frame = merged[offset : offset + self._window_size]
                self._vad.accept_waveform(frame)
                if self._vad.is_speech_detected():
                    detected = True
                offset += self._window_size
            self._remainder = merged[offset:]
            # Drain queued segments so internal buffer never grows during long playback
            while not self._vad.empty():
                self._vad.pop()
            return detected or self._vad.is_speech_detected()

    def flush(self) -> np.ndarray | None:
        """Flush buffered audio (useful for offline testing)."""
        with self._lock:
            if self._remainder.size > 0:
                padded = np.zeros(self._window_size, dtype=np.float32)
                padded[: self._remainder.size] = self._remainder
                self._vad.accept_waveform(padded)
                self._remainder = np.zeros(0, dtype=np.float32)
            self._vad.flush()
            segments: list[np.ndarray] = []
            while not self._vad.empty():
                seg = np.asarray(self._vad.front.samples, dtype=np.float32)
                if seg.size > 0:
                    segments.append(seg)
                self._vad.pop()
            if not segments:
                return None
            return np.concatenate(segments)
