"""Pluggable local STT providers: SenseVoice-small (sherpa-onnx, default) and TinyASR (ctypes)."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import sherpa_onnx

from .performance import mark

if TYPE_CHECKING:
    from .config import Settings

_TAG_RE = re.compile(r"<\|[^|]+\|>")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")

DEFAULT_TINYASR_CONTEXT_TITLE = "露西 Hey Note"
DEFAULT_TINYASR_CONTEXT_WORDS = (
    "Obsidian Home Assistant AWR W2K GitHub README API "
    "DeepSeek NeuTTS SenseVoice TinyASR Lucy Watch "
    "退出 退下 退出吧 退下吧 休眠 速记 语音输入"
)


def _is_cjk_char(ch: str) -> bool:
    return bool(ch and _CJK_RE.match(ch))


def join_tinyasr_words(words: list[dict[str, Any]]) -> str:
    """Join TinyASR word tokens preserving spaces between Latin words while keeping CJK tight."""
    if not words:
        return ""
    parts: list[str] = []
    for word in words:
        tok = str(word.get("text", ""))
        if not tok:
            continue
        if word.get("join") is True or not parts:
            parts.append(tok)
            continue
        prev = parts[-1]
        if prev.endswith(("\n", " ")) or tok.startswith(("\n", " ")):
            parts.append(tok)
        elif _is_cjk_char(prev[-1]) or _is_cjk_char(tok[0]):
            parts.append(tok)
        elif tok[0] in ".,!?;:)]}%":
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def _merge_context_words(*groups: str) -> str:
    seen: set[str] = set()
    tokens: list[str] = []
    for group in groups:
        for raw in (group or "").replace(",", " ").replace("，", " ").split():
            cleaned = raw.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                tokens.append(cleaned)
    return " ".join(tokens)


def _resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000 or samples.size == 0:
        return np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    n_out = max(1, int(round(audio.size * 16000.0 / float(sample_rate))))
    x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.ascontiguousarray(np.interp(x_new, x_old, audio), dtype=np.float32)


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

    def close(self) -> None:
        return None

    def update_context_words(self, extra_words: str) -> None:
        return None


class TinyASRSTT:
    """Optional local TinyASR offline full-context STT via ctypes (zero extra Python deps).

    Uses an externally placed libtinyasr.dylib + .tzf + silero_vad.onnx (not bundled in repo).
    """

    def __init__(
        self,
        tinyasr_dir: Path,
        lang: str = "zh",
        num_threads: int = 4,
        context_title: str = DEFAULT_TINYASR_CONTEXT_TITLE,
        context_words: str = "",
        context_score: float = 0.0,
        beam: int = 0,
    ) -> None:
        base_dir = Path(tinyasr_dir).expanduser().resolve()
        lib_path = base_dir / "libtinyasr.dylib"
        vad_path = base_dir / "silero_vad.onnx"
        lang_clean = (lang or "zh").strip()
        lang_prefix = lang_clean.split("-", 1)[0]
        asr_path = base_dir / f"{lang_prefix}.tzf"
        if not asr_path.is_file():
            tzf_matches = sorted(base_dir.glob("*.tzf"))
            if tzf_matches:
                asr_path = tzf_matches[0]

        missing = [str(p) for p in (lib_path, asr_path, vad_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"TinyASR files missing in {base_dir}: {', '.join(missing)}"
            )

        lib = ctypes.CDLL(str(lib_path))
        lib.tinyasr_version.argtypes = []
        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_lang.restype = ctypes.c_char_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        lib.tinyasr_file_set_context.restype = None
        lib.tinyasr_file_push.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

        self._lib = lib
        self._lock = threading.Lock()
        self._m: int | None = None

        err = ctypes.create_string_buffer(1024)
        handle = lib.tinyasr_load_file(
            str(asr_path).encode("utf-8"),
            str(vad_path).encode("utf-8"),
            err,
            len(err),
        )
        if not handle:
            msg = err.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"tinyasr_load_file failed: {msg}")
        self._m = int(handle)

        threads = max(1, int(num_threads))
        if threads > 1:
            lib.tinyasr_set_threads(self._m, threads)

        self.api_version = int(lib.tinyasr_version())
        count = int(lib.tinyasr_lang_count(self._m))
        self.langs = tuple(
            (lib.tinyasr_lang(self._m, i) or b"").decode("utf-8", errors="replace")
            for i in range(count)
        )
        self.lang = lang_clean
        self.beam = max(0, int(beam))
        self._context_title = (context_title or "").strip().encode("utf-8") or None
        self._static_context_words = ""
        merged_desc = _merge_context_words(DEFAULT_TINYASR_CONTEXT_WORDS, context_words)
        self._context_desc = merged_desc.encode("utf-8") if merged_desc else None
        self._context_score = float(context_score)

    def update_context_words(self, extra_words: str) -> None:
        merged = _merge_context_words(
            DEFAULT_TINYASR_CONTEXT_WORDS,
            self._static_context_words,
            extra_words,
        )
        encoded = merged.encode("utf-8") if merged else None
        with self._lock:
            self._context_desc = encoded

    def transcribe(self, samples: np.ndarray, sample_rate: int = 16000) -> tuple[str, int]:
        """Transcribe float32 mono samples. Returns (cleaned_text, elapsed_ms)."""
        if samples.size == 0:
            return "", 0
        audio = _resample_to_16k(samples, sample_rate)
        t0 = time.perf_counter()
        mark("stt_wait")
        with self._lock:
            if not self._m:
                raise RuntimeError("TinyASRSTT is closed")
            mark("stt_decode")
            err = ctypes.create_string_buffer(1024)
            f = self._lib.tinyasr_file_new(
                self._m,
                self.lang.encode("utf-8"),
                self.beam,
                err,
                len(err),
            )
            if not f:
                msg = err.value.decode("utf-8", errors="replace")
                raise RuntimeError(f"tinyasr_file_new failed: {msg}")
            try:
                if self._context_title or self._context_desc:
                    self._lib.tinyasr_file_set_context(
                        f,
                        self._context_title,
                        self._context_desc,
                        None,
                        ctypes.c_float(self._context_score),
                    )
                ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.tinyasr_file_push(f, ptr, int(audio.size))
                words: list[dict[str, Any]] = []
                while True:
                    raw = self._lib.tinyasr_file_next(f)
                    if not raw:
                        break
                    piece = json.loads(raw.decode("utf-8"))
                    if isinstance(piece, list):
                        words.extend(piece)
                self._lib.tinyasr_file_finish(f)
                while True:
                    raw = self._lib.tinyasr_file_next(f)
                    if not raw:
                        break
                    piece = json.loads(raw.decode("utf-8"))
                    if isinstance(piece, list):
                        words.extend(piece)
            finally:
                self._lib.tinyasr_file_free(f)
        mark("stt_done")
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return join_tinyasr_words(words), elapsed_ms

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        lib = getattr(self, "_lib", None)
        if lock is None or lib is None:
            return
        with lock:
            handle = getattr(self, "_m", None)
            if handle:
                lib.tinyasr_free(handle)
                self._m = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def create_stt(
    settings: "Settings",
    extra_context_words: str = "",
    num_threads: int = 4,
) -> SenseVoiceSTT | TinyASRSTT:
    """Create configured STT provider, falling back to SenseVoice if TinyASR cannot load."""
    if getattr(settings, "stt_provider", "sensevoice") == "tinyasr":
        try:
            combined_words = _merge_context_words(
                getattr(settings, "tinyasr_context_words", ""),
                extra_context_words,
            )
            engine = TinyASRSTT(
                tinyasr_dir=settings.tinyasr_dir,
                lang=settings.tinyasr_lang,
                num_threads=num_threads,
                context_words=combined_words,
                context_score=settings.tinyasr_context_score,
                beam=settings.tinyasr_beam,
            )
            engine._static_context_words = str(getattr(settings, "tinyasr_context_words", "") or "")
            print(
                f"[Init] TinyASR 本地识别引擎已就绪 "
                f"(v{engine.api_version}, langs={list(engine.langs)}, threads={num_threads})"
            )
            return engine
        except Exception as exc:
            print(f"[Init] TinyASR 加载失败，自动回退 SenseVoice: {exc}")
    print("[Init] 正在加载 SenseVoice-small 本地识别模型...")
    return SenseVoiceSTT(stt_dir=settings.stt_dir, num_threads=num_threads)
