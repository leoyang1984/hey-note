"""Fast local SenseVoice-small STT wrapper using sherpa-onnx."""

from __future__ import annotations

from pathlib import Path
import re
import threading
import time

import numpy as np
import sherpa_onnx

from .performance import mark

_TAG_RE = re.compile(r"<\|[^|]+\|>")


class SenseVoiceSTT:
    def __init__(self, stt_dir: Path, num_threads: int = 4) -> None:
        model_path = stt_dir / "model.int8.onnx"
        if not model_path.is_file():
            model_path = stt_dir / "model.onnx"
        tokens_path = stt_dir / "tokens.txt"
        if not model_path.is_file() or not tokens_path.is_file():
            raise FileNotFoundError(
                f"SenseVoice model files missing in {stt_dir}; run scripts/download_models.py first."
            )
        self._lock = threading.Lock()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=num_threads,
            use_itn=True,
            language="auto",
        )

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> tuple[str, int]:
        """Transcribe float32 mono samples. Returns (cleaned_text, elapsed_ms)."""
        if samples.size == 0:
            return "", 0
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        t0 = time.perf_counter()
        mark("stt_wait")
        with self._lock:
            mark("stt_decode")
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, audio)
            self._recognizer.decode_stream(stream)
            raw = stream.result.text or ""
        mark("stt_done")
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        cleaned = _TAG_RE.sub("", raw).strip()
        return cleaned, elapsed_ms
