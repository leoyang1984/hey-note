"""Unit and local smoke tests for pluggable TinyASR STT provider."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hey_note.config import Settings
from hey_note.stt import TinyASRSTT, create_stt, join_tinyasr_words

LOCAL_TINYASR_DIR = Path(
    os.environ.get("TINYASR_TEST_DIR", "").strip()
    or (Path.home() / "Code" / "hey-note" / "models" / "tinyasr")
)
MIX_SAMPLE_WAV = Path(os.environ.get("TINYASR_TEST_MIX_WAV", "").strip()) if os.environ.get("TINYASR_TEST_MIX_WAV", "").strip() else Path()


class TinyASRProviderTests(unittest.TestCase):
    def test_settings_default_and_env_parsing(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            # Ignore any .env file by passing patched load_dotenv
            with mock.patch("hey_note.config.load_dotenv"):
                s = Settings.from_env()
                self.assertEqual(s.stt_provider, "sensevoice")
                self.assertEqual(s.tinyasr_lang, "zh")
                self.assertEqual(s.tinyasr_beam, 0)

        env = {
            "STT_PROVIDER": "tinyasr",
            "TINYASR_DIR": "~/models/custom-tinyasr",
            "TINYASR_LANG": "zh-Hans",
            "TINYASR_CONTEXT_WORDS": "Obsidian, AWR",
            "TINYASR_CONTEXT_SCORE": "2.0",
            "TINYASR_BEAM": "12",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("hey_note.config.load_dotenv"):
                s = Settings.from_env()
                self.assertEqual(s.stt_provider, "tinyasr")
                self.assertEqual(s.tinyasr_dir, Path("~/models/custom-tinyasr").expanduser())
                self.assertEqual(s.tinyasr_lang, "zh-Hans")
                self.assertEqual(s.tinyasr_context_words, "Obsidian, AWR")
                self.assertEqual(s.tinyasr_context_score, 2.0)
                self.assertEqual(s.tinyasr_beam, 8)  # clamped

        with mock.patch.dict(os.environ, {"STT_PROVIDER": "unknown"}, clear=True):
            with mock.patch("hey_note.config.load_dotenv"):
                s = Settings.from_env()
                self.assertEqual(s.stt_provider, "sensevoice")

    def test_join_tinyasr_words_mixed_and_punct(self) -> None:
        words = [
            {"text": "帮"},
            {"text": "我"},
            {"text": "读"},
            {"text": "GitHub"},
            {"text": "README"},
            {"text": "，"},
            {"text": "再"},
            {"text": "看"},
            {"text": "API"},
            {"text": "."},
        ]
        self.assertEqual(join_tinyasr_words(words), "帮我读GitHub README，再看API.")

    def test_join_tinyasr_words_honors_join_flag(self) -> None:
        words = [
            {"text": "ESP"},
            {"text": "32", "join": True},
            {"text": "-S3", "join": True},
            {"text": "DMA"},
        ]
        self.assertEqual(join_tinyasr_words(words), "ESP32-S3 DMA")

    def test_create_stt_falls_back_to_sensevoice_when_tinyasr_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            settings = Settings(stt_provider="tinyasr", tinyasr_dir=Path(td))
            sentinel = object()
            with mock.patch("hey_note.stt.SenseVoiceSTT", return_value=sentinel) as sv_mock:
                engine = create_stt(settings, extra_context_words="Obsidian", num_threads=2)
            self.assertIs(engine, sentinel)
            sv_mock.assert_called_once_with(stt_dir=settings.stt_dir, num_threads=2)

    @unittest.skipUnless(
        (LOCAL_TINYASR_DIR / "libtinyasr.dylib").is_file()
        and (LOCAL_TINYASR_DIR / "zh.tzf").is_file()
        and (LOCAL_TINYASR_DIR / "silero_vad.onnx").is_file(),
        "Local TinyASR runtime files not deployed",
    )
    def test_real_tinyasr_smoke(self) -> None:
        engine = TinyASRSTT(tinyasr_dir=LOCAL_TINYASR_DIR, lang="zh", num_threads=4)
        try:
            self.assertIn("zh-Hans", engine.langs)
            self.assertEqual(engine.transcribe(np.zeros(0, dtype=np.float32), 16000), ("", 0))
            # 1s silence returns empty
            text_sil, _ms = engine.transcribe(np.zeros(16000, dtype=np.float32), 16000)
            self.assertEqual(text_sil, "")
            # Resampling 24kHz -> 16kHz runs cleanly
            text_rs, _ms = engine.transcribe(np.zeros(24000, dtype=np.float32), 24000)
            self.assertEqual(text_rs, "")
            # Mixed CN/EN benchmark fixture with default context biasing
            if MIX_SAMPLE_WAV.is_file():
                with wave.open(str(MIX_SAMPLE_WAV), "rb") as wf:
                    sr = wf.getframerate()
                    audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
                text, elapsed_ms = engine.transcribe(audio, sr)
                print(f"\n[Smoke] TinyASR mix ({elapsed_ms} ms): {text!r}")
                self.assertIn("GitHub", text)
                self.assertIn("AWR", text)
        finally:
            engine.close()
            # Idempotent close
            engine.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
