#!/usr/bin/env python3
"""Offline automated tests for P1 Voice UX polish: semantic pause hold, one-breath wake, Markdown speech clean, open_app history."""

from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hey_note import performance as perf
from hey_note.agent import ConversationEngine
from hey_note.app import (
    HeyNoteDaemon,
    STATE_IDLE,
    STATE_LISTENING,
    STATE_MUTED,
    STATE_SPEAKING,
)
from hey_note.config import Settings
from hey_note.llm import DeepSeekBrain, prepare_markdown_for_speech
from hey_note.semantic_pause import should_hold_pause
from hey_note.tools import ToolRegistry
from hey_note.turn_playback import PlaybackGate
from hey_note.voice_cues import VoiceCuePlayer


def _make_stub_daemon(
    *,
    semantic_pause_hold_enabled: bool = True,
    one_breath_wake_enabled: bool = True,
    with_tts: bool = True,
) -> HeyNoteDaemon:
    d = HeyNoteDaemon.__new__(HeyNoteDaemon)
    d.settings = replace(
        Settings(),
        doubao_use_websocket=False,
        enable_bilingual_wake_fallback=False,
        walkie_enabled=False,
        semantic_pause_hold_enabled=semantic_pause_hold_enabled,
        semantic_pause_grace_sec=1.4,
        one_breath_wake_enabled=one_breath_wake_enabled,
    )
    d.performance = perf.TurnMonitor()
    d.state_lock = threading.Lock()
    d.state = STATE_IDLE
    d._turn_id = 0
    d._turn_cancel = threading.Event()
    d._playback_gate = PlaybackGate()
    d._remote_audio_by_turn = {}
    d._deep_thinking_active = False
    d._on_demand_panel_speech = False
    d._pending_listen_mode = "listen"
    d._force_finish_capture = threading.Event()
    d._panel_voice_stop = threading.Event()
    d._panel_voice_callbacks = (None, None, None)
    d._barge_preroll = deque(maxlen=12)
    d._barge_speech_streak = 0
    d._idle_wake_busy = False
    d._pause_capture = None
    d.followup_mode = False
    d.muted = False
    d.current_voice = "test_voice"
    d.dictation_polish_enabled = False
    d.stop_event = threading.Event()
    d.device_gateway = None
    d.worker_thread = None
    d.light = None
    d.command_table = Mock(
        apps={"Obsidian": ("obsidian",)},
        urls={},
        folders={},
        actions={},
        errors=[],
        source_path=None,
    )
    d.vocab = Mock(source_path=None, entries=[])
    d._ext_report = Mock(loaded_custom=[], loaded_mcp=[], errors=[])
    d.reminders = Mock(list_active=Mock(return_value=[]))
    d.personal_memory = ""
    d.memory_path = Path("memory.md")
    d.memory_truncated = False
    d.wake = Mock(accept_chunk=Mock(return_value=None))
    d.vad = Mock()
    d.dictate_vad = Mock()
    d.barge_vad = Mock(is_speech_chunk=Mock(return_value=True))
    d.idle_vad = Mock()
    d.stt = Mock()
    d.registry = ToolRegistry()
    d.brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash", base_url="https://example.invalid")
    d.panel_brain = None
    d.agent = ConversationEngine(d.brain, d.registry)
    d.tts = Mock() if with_tts else None
    d.cues = VoiceCuePlayer.__new__(VoiceCuePlayer)
    d.cues.sample_rate = 24000
    d.cues._lock = threading.Lock()
    d.cues._pcm_cache = {}
    d.audio_io = Mock()
    d.audio_io.aec_enabled = False
    d.audio_io.is_stalled.return_value = False
    d.activities: list[str] = []
    d.toasts: list[str] = []
    d.states: list[tuple[str, str]] = []
    d._on_activity = d.activities.append
    d._on_toast = d.toasts.append
    d._on_state_change = lambda st, lbl: d.states.append((st, lbl))
    d._attach_audio_observers = Mock()
    d._warmup_connections = Mock()
    d._close_mcp_clients = Mock()
    d._enter_followup_after_guard = Mock()
    return d


def _loud_chunk(n: int = 1600, amp: float = 0.08) -> np.ndarray:
    return np.full(n, amp, dtype=np.float32)


def _silent_chunk(n: int = 1600) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


class P1SemanticPauseHoldTests(unittest.TestCase):
    def test_should_hold_pause_classifications(self) -> None:
        for text in ("我想问一下，就是", "帮我把", "因为", "还有", "呃", "第一点", "也就是说", "但是"):
            self.assertTrue(should_hold_pause(text), f"Expected hold for {text!r}")

        for text in ("打开吸顶灯", "现在几点了", "帮我查一下今天的天气", "明天天气怎么样"):
            self.assertFalse(should_hold_pause(text), f"Did not expect hold for {text!r}")

        # Never hold when a confirmation gate is pending
        self.assertFalse(should_hold_pause("因为", confirmation_pending=True))
        self.assertFalse(should_hold_pause("呃", confirmation_pending=True))

    def test_process_listening_segment_holds_then_merges_with_gap(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        seg1 = _loud_chunk(3200, 0.05)
        seg2 = _loud_chunk(2400, 0.06)
        d.stt.transcribe.side_effect = [
            ("帮我把", 42),
            ("帮我把客厅灯调亮一点", 58),
        ]

        action1, text1, ms1, _ = d._process_listening_segment(seg1)
        self.assertEqual(action1, "hold")
        self.assertEqual(text1, "帮我把")
        self.assertEqual(ms1, 42)
        d.vad.reset.assert_called_once()
        self.assertEqual(d._held_listen_extensions, 1)
        self.assertIsNotNone(d._held_listen_audio)

        action2, text2, ms2, merged = d._process_listening_segment(seg2)
        self.assertEqual(action2, "dispatch")
        self.assertEqual(text2, "帮我把客厅灯调亮一点")
        self.assertEqual(ms2, 58)
        self.assertIsNone(d._held_listen_audio)
        self.assertEqual(d._held_listen_extensions, 0)
        expected_len = seg1.size + int(d.settings.sample_rate * 0.15) + seg2.size
        self.assertIsNotNone(merged)
        self.assertEqual(merged.size, expected_len)

    def test_extension_cap_falls_back_after_two_holds(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        d.stt.transcribe.return_value = ("我想问一下就是", 40)
        seg = _loud_chunk(1600, 0.05)

        a1, *_ = d._process_listening_segment(seg)
        a2, *_ = d._process_listening_segment(seg)
        a3, *_ = d._process_listening_segment(seg)

        self.assertEqual((a1, a2, a3), ("hold", "hold", "fallback_audio"))
        self.assertEqual(d._held_listen_extensions, 0)
        self.assertIsNone(d._held_listen_audio)
        self.assertEqual(d.stt.transcribe.call_count, 2)

    def test_disabled_flag_returns_fallback_without_extra_stt(self) -> None:
        d = _make_stub_daemon(semantic_pause_hold_enabled=False)
        self.addCleanup(d.brain.close)
        seg = _loud_chunk(1600, 0.05)
        action, cleaned, stt_ms, merged = d._process_listening_segment(seg)
        self.assertEqual((action, cleaned, stt_ms), ("fallback_audio", "", 0))
        self.assertIs(merged, seg)
        d.stt.transcribe.assert_not_called()

    def test_held_timeout_in_listening_dispatches_held_text_without_sleep_sound(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)
        d._set_state(STATE_LISTENING)
        d._held_listen_audio = [_loud_chunk(1600, 0.05)]
        d._held_listen_text = "我想把"
        d._held_listen_stt_ms = 37
        d._held_listen_extensions = 1

        dispatched: list[tuple[str, int, int]] = []
        d._handle_text_utterance = lambda txt, tid, ms=0: dispatched.append((txt, tid, ms))
        d.vad.accept_chunk.return_value = ("timeout", None)

        seen_timeouts: list[float] = []

        def fake_accept(chunk, initial_timeout=0.0):
            seen_timeouts.append(initial_timeout)
            d.stop_event.set()
            return ("timeout", None)

        d.vad.accept_chunk.side_effect = fake_accept
        d.audio_io.read_mic_chunk.return_value = _silent_chunk()

        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.create_audio_io", return_value=d.audio_io),
            patch("hey_note.app.play_sleep") as m_sleep,
        ):
            d.run(enable_stdin=False)
            if d.worker_thread is not None:
                d.worker_thread.join(timeout=2.0)

        m_sleep.assert_not_called()
        self.assertEqual(seen_timeouts, [d.settings.semantic_pause_grace_sec])
        self.assertEqual(len(dispatched), 1)
        self.assertEqual(dispatched[0][0], "我想把")
        self.assertEqual(dispatched[0][2], 37)
        self.assertIsNone(d._held_listen_audio)


class P1OneBreathWakeTests(unittest.TestCase):
    def _init_probe(self, d: HeyNoteDaemon, pre_chunks: list[np.ndarray] | None = None) -> None:
        d.wake_probe_vad = Mock(is_speech_chunk=Mock(return_value=True))
        d._wake_probe_pre_chunks = list(pre_chunks) if pre_chunks is not None else []
        d._wake_probe_chunks = []
        d._wake_probe_checked = 0
        d._wake_probe_first_speech = False
        d._wake_probe_post_speech = 0
        d._wake_probe_max_rms = 0.0

    def test_silent_chunks_play_cue_after_400ms(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        d._begin_cue_turn = Mock()
        d._start_listening = Mock()
        self._init_probe(d)

        with redirect_stdout(io.StringIO()):
            results = [d._step_wake_probe(_silent_chunk()) for _ in range(4)]

        self.assertEqual(results, ["probing", "probing", "probing", "play_cue"])
        d._begin_cue_turn.assert_called_once_with("wake", "listen")
        d._start_listening.assert_not_called()
        self.assertIsNone(d._wake_probe_chunks)

    def test_trailing_wake_vowel_then_silence_plays_cue(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        d._begin_cue_turn = Mock()
        d._start_listening = Mock()
        self._init_probe(d)
        d.wake_probe_vad.is_speech_chunk.side_effect = [True, False, False, False]

        with redirect_stdout(io.StringIO()):
            results = [
                d._step_wake_probe(_loud_chunk()),
                d._step_wake_probe(_silent_chunk()),
                d._step_wake_probe(_silent_chunk()),
                d._step_wake_probe(_silent_chunk()),
            ]

        self.assertEqual(results, ["probing", "probing", "probing", "play_cue"])
        d._begin_cue_turn.assert_called_once_with("wake", "listen")
        d._start_listening.assert_not_called()

    def test_continuous_speech_triggers_one_breath_at_200ms_with_preroll(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        d._begin_cue_turn = Mock()
        d._start_listening = Mock()
        pre = _loud_chunk(amp=0.04)
        self._init_probe(d, pre_chunks=[pre])
        c1, c2 = _loud_chunk(amp=0.05), _loud_chunk(amp=0.06)

        with redirect_stdout(io.StringIO()):
            r1 = d._step_wake_probe(c1)
            r2 = d._step_wake_probe(c2)

        self.assertEqual((r1, r2), ("probing", "one_breath"))
        d._begin_cue_turn.assert_not_called()
        d._start_listening.assert_called_once()
        kwargs = d._start_listening.call_args.kwargs
        self.assertFalse(kwargs["followup"])
        self.assertTrue(kwargs["from_one_breath"])
        self.assertEqual(kwargs["preroll"], [pre, c1, c2])
        self.assertIsNone(d._wake_probe_chunks)

    def test_brief_breath_then_speech_triggers_one_breath_with_preroll(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        d._begin_cue_turn = Mock()
        d._start_listening = Mock()
        pre = _loud_chunk(amp=0.04)
        self._init_probe(d, pre_chunks=[pre])
        c1, c2, c3, c4 = (
            _loud_chunk(amp=0.05),
            _silent_chunk(),
            _silent_chunk(),
            _loud_chunk(amp=0.07),
        )
        d.wake_probe_vad.is_speech_chunk.side_effect = [True, True]

        with redirect_stdout(io.StringIO()):
            results = [d._step_wake_probe(c) for c in (c1, c2, c3, c4)]

        self.assertEqual(results, ["probing", "probing", "probing", "one_breath"])
        d._begin_cue_turn.assert_not_called()
        d._start_listening.assert_called_once()
        kwargs = d._start_listening.call_args.kwargs
        self.assertTrue(kwargs["from_one_breath"])
        self.assertEqual(kwargs["preroll"], [pre, c1, c2, c3, c4])

    def test_empty_remainder_after_one_breath_falls_back_to_wake_cue(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)
        d._set_state(STATE_LISTENING)
        d._listening_from_one_breath = True
        d._begin_cue_turn = Mock()
        d.stt.transcribe.return_value = ("你好露西", 45)

        def fake_accept(chunk, initial_timeout=0.0):
            d.stop_event.set()
            return ("utterance", _loud_chunk(3200, 0.04))

        d.vad.accept_chunk.side_effect = fake_accept
        d.audio_io.read_mic_chunk.return_value = _silent_chunk()

        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.create_audio_io", return_value=d.audio_io),
        ):
            d.run(enable_stdin=False)

        self.assertFalse(d._listening_from_one_breath)
        d._begin_cue_turn.assert_called_once_with("wake", "listen")

    def test_leaving_idle_clears_active_wake_probe(self) -> None:
        d = _make_stub_daemon()
        self.addCleanup(d.brain.close)
        self._init_probe(d, pre_chunks=[_loud_chunk()])
        d._idle_preroll = deque([_loud_chunk()], maxlen=12)
        d._step_wake_probe(_loud_chunk())
        self.assertIsNotNone(d._wake_probe_chunks)

        d._set_state(STATE_MUTED)
        self.assertIsNone(d._wake_probe_chunks)
        self.assertIsNone(d._wake_probe_pre_chunks)
        self.assertEqual(d._wake_probe_checked, 0)
        self.assertEqual(len(d._idle_preroll), 0)

        self._init_probe(d)
        d._set_state(STATE_IDLE)
        d._begin_cue_turn = Mock()
        d.trigger_wake_toggle()
        self.assertIsNone(d._wake_probe_chunks)
        d._begin_cue_turn.assert_called_once_with("wake", "listen")

    def test_real_models_one_breath_vs_wake_only(self) -> None:
        from tempfile import TemporaryDirectory
        from hey_note.router import strip_wake_prefix
        from hey_note.stt import SenseVoiceSTT
        from hey_note.wake_vad import UtteranceCollector, WakeWordDetector
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from self_test import synthesize_16k_wav

        settings = Settings.from_env()
        if not settings.vad_path.is_file():
            self.skipTest("Runtime models not available")

        kws = WakeWordDetector(settings.kws_dir, settings.keywords_file, sample_rate=16000)
        probe_vad = UtteranceCollector(
            settings.vad_path,
            sample_rate=16000,
            threshold=0.45,
            min_silence_duration=0.30,
            min_speech_duration=0.06,
        )
        listen_vad = UtteranceCollector(
            settings.vad_path,
            sample_rate=16000,
            threshold=settings.vad_threshold,
            min_silence_duration=settings.vad_min_silence_sec,
        )
        stt = SenseVoiceSTT(settings.stt_dir, num_threads=4)

        cases = [
            ("你好露西", "play_cue", None),
            ("你好露西现在几点了", "one_breath", "现在几点了"),
            ("你好露西，帮我打开备忘录", "one_breath", "帮我打开备忘录"),
        ]
        with TemporaryDirectory(prefix="heynote-onebreath-") as tmp:
            for idx, (phrase, expected_decision, expected_sub) in enumerate(cases):
                wav = synthesize_16k_wav(phrase, "Tingting", Path(tmp) / f"ob-{idx}.wav")
                # Scale to quiet realistic AEC desk level
                wav = np.concatenate([
                    np.zeros(3200, dtype=np.float32),
                    (wav * 0.25).astype(np.float32),
                    np.zeros(24000, dtype=np.float32),
                ])
                kws.reset()
                probe_vad.reset()
                listen_vad.reset()

                d = _make_stub_daemon(with_tts=False)
                d.wake = kws
                d.wake_probe_vad = probe_vad
                d.vad = listen_vad
                d._idle_preroll = deque(maxlen=12)

                decision = None
                captured_preroll: list[np.ndarray] = []
                d._begin_cue_turn = Mock()

                def _capture_start(followup=False, preroll=None, **kw):
                    nonlocal captured_preroll
                    captured_preroll = list(preroll or [])
                    d.state = STATE_LISTENING

                d._start_listening = _capture_start
                recognized = None

                with redirect_stdout(io.StringIO()):
                    for pos in range(0, wav.size, 1600):
                        chunk = wav[pos : pos + 1600]
                        if d.state == STATE_IDLE:
                            if d._wake_probe_chunks is not None:
                                res = d._step_wake_probe(chunk)
                                if res in ("one_breath", "play_cue"):
                                    decision = res
                                    if res == "play_cue":
                                        break
                                    d.vad.reset()
                                    for pc in captured_preroll:
                                        d.vad.accept_chunk(pc, initial_timeout=6.0)
                            else:
                                d._idle_preroll.append(chunk)
                                if d.wake.accept_chunk(chunk):
                                    d.wake_probe_vad.reset()
                                    d._wake_probe_pre_chunks = list(d._idle_preroll)
                                    d._idle_preroll.clear()
                                    d._wake_probe_chunks = []
                                    d._wake_probe_checked = 0
                                    d._wake_probe_post_speech = 0
                                    d._wake_probe_max_rms = 0.0
                        elif d.state == STATE_LISTENING:
                            st, utt = d.vad.accept_chunk(chunk, initial_timeout=6.0)
                            if st == "utterance" and utt is not None:
                                raw, _ = stt.transcribe(utt, 16000)
                                recognized = strip_wake_prefix(raw)
                                break

                d.brain.close()
                self.assertEqual(decision, expected_decision, f"Phrase={phrase!r}")
                if expected_sub is not None:
                    self.assertIsNotNone(recognized, f"No STT output for {phrase!r}")
                    self.assertIn(expected_sub, recognized, f"Phrase={phrase!r} got {recognized!r}")


class P1MarkdownAndHistoryTests(unittest.TestCase):
    def test_prepare_markdown_for_speech_cleans_syntax_and_splits_long_text(self) -> None:
        md = (
            "# 核心结论\n"
            "> 这是 **加粗** 和 *斜体* 以及 `inline_code`。\n"
            "更多见 [Anthropic](https://anthropic.com/research) 或 https://example.com/a/b 。\n"
            "\n"
            "---\n"
            "| 指标 | 数值 |\n"
            "| --- | --- |\n"
            "| 延迟 | 50ms |\n"
            "\n"
            "```python\n"
            "print('secret code')\n"
            "```\n"
            + ("这是很长的一段说明文字，用于测试自动分句切块。" * 10)
        )
        chunks = prepare_markdown_for_speech(md, max_chunk_chars=80)
        self.assertGreaterEqual(len(chunks), 3)
        joined = " ".join(chunks)
        for banned in ("#", "**", "`", "```", "https://", "---", "|", "print('secret code')"):
            self.assertNotIn(banned, joined, f"Found uncleaned token {banned!r} in {joined!r}")
        self.assertIn("核心结论", joined)
        self.assertIn("加粗", joined)
        self.assertIn("Anthropic", joined)
        self.assertIn("代码片段略", joined)
        self.assertIn("延迟，50ms", joined)

    def test_speak_text_on_demand_passes_cleaned_chunks(self) -> None:
        d = _make_stub_daemon(with_tts=True)
        self.addCleanup(d.brain.close)
        done = threading.Event()
        received: list[str] = []

        def fake_speak(chunks, cancel, audio_io=None):
            received.extend(chunks)
            return (" ".join(chunks), False)

        d.tts.speak_stream.side_effect = fake_speak
        d.speak_text_on_demand(
            "## 标题\n- 第一点：**重要**\n```js\nconst x = 1;\n```\n详情见 https://example.com",
            on_done=done.set,
        )
        self.assertTrue(done.wait(timeout=2.0))
        self.assertTrue(received)
        joined = " ".join(received)
        for banned in ("##", "**", "```", "https://", "const x"):
            self.assertNotIn(banned, joined)
        self.assertIn("代码片段略", joined)
        self.assertEqual(d._get_state(), STATE_IDLE)

    def test_open_app_local_route_writes_history_only_on_success(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)
        d._play_cue = Mock(return_value=False)

        t1 = d._next_turn_id()
        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.execute_open_app", return_value=True),
        ):
            d._handle_text_utterance("打开 Obsidian", t1, stt_ms=25)

        self.assertEqual(
            d.brain._history,
            [
                {"role": "user", "content": "打开 Obsidian"},
                {"role": "assistant", "content": "已为你打开 Obsidian。"},
            ],
        )

        # Failed launch must NOT record fake success
        t2 = d._next_turn_id()
        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.execute_open_app", return_value=False),
            patch("hey_note.app.play_sleep") as m_sleep,
        ):
            d._handle_text_utterance("打开 Obsidian", t2, stt_ms=20)

        m_sleep.assert_called_once()
        self.assertEqual(len(d.brain._history), 2)
        self.assertEqual(d._get_state(), STATE_IDLE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
