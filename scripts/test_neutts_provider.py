"""Unit tests for pluggable NeuTTSStreamingTTS, offline fallback, and Settings."""

from __future__ import annotations

import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hey_note.config import Settings
from hey_note.tts import (
    NeuTTSStreamingTTS,
    _float_to_pcm16_bytes,
    _pop_next_clause,
    register_offline_tts,
    speak_offline_say,
)


class _FakeAudioIO:
    def __init__(self) -> None:
        self.begun = 0
        self.written = bytearray()
        self.stopped = 0
        self.finished = 0

    def begin_tts_playback(self) -> None:
        self.begun += 1

    def write_tts_pcm(self, data: bytes) -> None:
        self.written.extend(data)

    def finish_tts_playback(self, cancel_event: threading.Event) -> bool:
        self.finished += 1
        return cancel_event.is_set()

    def stop_tts_playback(self) -> None:
        self.stopped += 1


class _FakeNeuTTSModel:
    sample_rate = 24000

    def __init__(self, chunks: list[np.ndarray]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.closed = False

    def warmup(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def infer_stream(self, text: str, speaker: str | None = None, language: str | None = None):
        self.calls.append((text, speaker, language))
        for ch in self._chunks:
            yield ch


class NeuTTSProviderTests(unittest.TestCase):
    def tearDown(self) -> None:
        register_offline_tts(None)

    def test_settings_env_parsing(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TTS_PROVIDER": "neutts",
                "NEUTTS_LANGUAGE": "zh",
                "NEUTTS_SPEAKER": "lucy",
                "NEUTTS_NEURAL_ENGINE": "on",
            },
            clear=False,
        ):
            s = Settings.from_env()
        self.assertEqual(s.tts_provider, "neutts")
        self.assertEqual(s.neutts_language, "zh")
        self.assertEqual(s.neutts_speaker, "lucy")
        self.assertEqual(s.neutts_neural_engine, "on")

        with patch.dict(os.environ, {"TTS_PROVIDER": "unknown_val", "NEUTTS_NEURAL_ENGINE": "weird"}, clear=False):
            s2 = Settings.from_env()
        self.assertEqual(s2.tts_provider, "doubao")
        self.assertEqual(s2.neutts_neural_engine, "background")

    def test_clause_segmentation(self) -> None:
        c1, rest = _pop_next_clause("你好，今天天气真不错。明天呢", final=False)
        self.assertEqual(c1, "你好，今天天气真不错。")
        self.assertEqual(rest, "明天呢")
        c2, rest2 = _pop_next_clause(rest, final=True)
        self.assertEqual(c2, "明天呢")
        self.assertEqual(rest2, "")

    def test_float_to_pcm16_clip_and_resample(self) -> None:
        src = np.array([-2.0, 0.0, 0.5, 2.0], dtype=np.float32)
        raw = _float_to_pcm16_bytes(src, 24000, 24000)
        self.assertEqual(len(raw), 8)
        decoded = np.frombuffer(raw, dtype="<i2")
        self.assertEqual(int(decoded[0]), -32767)
        self.assertEqual(int(decoded[1]), 0)
        self.assertEqual(int(decoded[3]), 32767)

        resampled = _float_to_pcm16_bytes(np.zeros(240, dtype=np.float32), 24000, 16000)
        self.assertEqual(len(resampled), 160 * 2)

    def test_speak_chunks_ws_streams_clauses_and_fires_callbacks(self) -> None:
        tts = NeuTTSStreamingTTS(language="zh")
        fake_model = _FakeNeuTTSModel([np.full(240, 0.1, dtype=np.float32), np.full(240, -0.1, dtype=np.float32)])
        tts._model = fake_model
        audio_io = _FakeAudioIO()
        sent_clauses: list[str] = []
        first_audio_hits: list[int] = []
        cancel = threading.Event()

        spoken, interrupted = tts.speak_chunks_ws(
            ["你好呀。", "今天", "过得怎么样？"],
            cancel,
            audio_io=audio_io,
            on_text_sent=sent_clauses.append,
            on_first_audio=lambda: first_audio_hits.append(1),
        )
        self.assertFalse(interrupted)
        self.assertEqual(sent_clauses, ["你好呀。", "今天过得怎么样？"])
        self.assertEqual(spoken, "你好呀。今天过得怎么样？")
        self.assertEqual(len(first_audio_hits), 1)
        self.assertEqual(audio_io.begun, 1)
        self.assertEqual(audio_io.finished, 1)
        self.assertEqual(audio_io.stopped, 0)
        self.assertEqual(len(audio_io.written), 2 * 2 * 240 * 2)
        self.assertEqual(tts.voice, "neutts-zh-default")
        tts.close()
        self.assertTrue(fake_model.closed)

    def test_barge_in_cancels_cleanly(self) -> None:
        tts = NeuTTSStreamingTTS(language="zh")
        cancel = threading.Event()

        class _CancellingModel(_FakeNeuTTSModel):
            def infer_stream(self, text: str, speaker: str | None = None, language: str | None = None):
                yield np.full(240, 0.1, dtype=np.float32)
                cancel.set()
                yield np.full(240, 0.2, dtype=np.float32)

        tts._model = _CancellingModel([])
        audio_io = _FakeAudioIO()
        _spoken, interrupted = tts.speak_stream(["第一句。", "第二句。"], cancel, audio_io=audio_io)
        self.assertTrue(interrupted)
        self.assertEqual(audio_io.stopped, 1)
        self.assertEqual(audio_io.finished, 0)

    def test_offline_fallback_prefers_neutts_and_honors_cancel(self) -> None:
        tts = NeuTTSStreamingTTS(language="zh")
        fake_model = _FakeNeuTTSModel([np.full(120, 0.1, dtype=np.float32)])
        tts._model = fake_model
        register_offline_tts(tts)

        ev_cancelled = threading.Event()
        ev_cancelled.set()
        with patch("hey_note.tts.subprocess.Popen") as m_popen:
            self.assertTrue(speak_offline_say("断网了", ev_cancelled))
        self.assertEqual(fake_model.calls, [])
        m_popen.assert_not_called()

        audio_io = _FakeAudioIO()
        with patch("hey_note.tts.subprocess.Popen") as m_popen:
            self.assertFalse(speak_offline_say("现在连不上网络", threading.Event(), audio_io=audio_io))
        self.assertEqual(len(fake_model.calls), 1)
        self.assertGreater(len(audio_io.written), 0)
        m_popen.assert_not_called()

    def test_load_custom_voices_registers_mtv_with_metadata(self) -> None:
        import json
        import tempfile

        class _VoiceModel(_FakeNeuTTSModel):
            SPEAKERS = ("mei", "hao")

            def __init__(self) -> None:
                super().__init__([np.full(120, 0.1, dtype=np.float32)])
                self.added: list[tuple[str, str, str, str | None]] = []

            def add_voice(self, name: str, path: str, transcript: str, language: str | None = None) -> None:
                self.added.append((name, path, transcript, language))

        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            (vdir / "lingling.mtv").write_bytes(b"fake-mtv")
            (vdir / "lingling.json").write_text(
                json.dumps({"name": "lingling", "language": "zh", "transcript": "我在，你说。"}, ensure_ascii=False),
                encoding="utf-8",
            )
            # Missing metadata should be skipped cleanly
            (vdir / "orphan.mtv").write_bytes(b"fake-orphan")

            tts = NeuTTSStreamingTTS(language="zh", speaker="lingling", voices_dir=vdir)
            model = _VoiceModel()
            tts._load_custom_voices(model)

            self.assertEqual(len(model.added), 1)
            self.assertEqual(model.added[0][0], "lingling")
            self.assertEqual(model.added[0][2], "我在，你说。")
            self.assertEqual(model.added[0][3], "zh")
            self.assertEqual(tts._resolve_speaker(model), "lingling")

    def test_unknown_speaker_falls_back_to_default(self) -> None:
        class _SpeakerModel(_FakeNeuTTSModel):
            SPEAKERS = ("mei", "hao")

        tts = NeuTTSStreamingTTS(language="zh", speaker="nonexistent_voice")
        model = _SpeakerModel([np.full(120, 0.1, dtype=np.float32)])
        tts._model = model
        self.assertIsNone(tts._resolve_speaker(model))
        audio_io = _FakeAudioIO()
        _spoken, interrupted = tts.speak_stream(["测试回退。"], threading.Event(), audio_io=audio_io)
        self.assertFalse(interrupted)
        self.assertEqual(model.calls[0][1], None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
