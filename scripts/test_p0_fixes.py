#!/usr/bin/env python3
"""Offline automated tests for Voice AI Architecture Audit P0 #1–#3 fixes."""

from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hey_note import performance as perf
from hey_note.agent import ConversationEngine, PendingConfirmation
from hey_note.app import (
    HeyNoteDaemon,
    STATE_IDLE,
    STATE_LISTENING,
    STATE_SPEAKING,
    STATE_THINKING,
    _turn_audio_ctx,
    format_turn_error_message,
)
from hey_note.config import Settings
from hey_note.llm import DeepSeekBrain, StreamTurnState, ToolCall
from hey_note.tools import ToolRegistry, ToolSpec
from hey_note.tts import speak_offline_say
from hey_note.turn_playback import PlaybackGate
from hey_note.voice_cues import VoiceCuePlayer


def _make_stub_daemon(*, with_tts: bool = True) -> HeyNoteDaemon:
    d = HeyNoteDaemon.__new__(HeyNoteDaemon)
    d.settings = replace(
        Settings(),
        doubao_use_websocket=False,
        enable_bilingual_wake_fallback=False,
        walkie_enabled=False,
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
    d._barge_preroll = deque(maxlen=12)
    d._barge_speech_streak = 0
    d._idle_wake_busy = False
    d.followup_mode = False
    d.muted = False
    d.current_voice = "test_voice"
    d.dictation_polish_enabled = False
    d.stop_event = threading.Event()
    d.device_gateway = None
    d.worker_thread = None
    d.command_table = Mock(
        apps={},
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
    d.light = None
    d.wake = Mock(accept_chunk=Mock(return_value=None))
    d.vad = Mock()
    d.dictate_vad = Mock()
    d.barge_vad = Mock()
    d.idle_vad = Mock()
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
    d._start_listening = Mock()
    d._start_dictating = Mock()
    d._start_note_capturing = Mock()
    d._attach_audio_observers = Mock()
    d._warmup_connections = Mock()
    d._close_mcp_clients = Mock()
    d._enter_followup_after_guard = Mock()
    return d


class P0AudioRecoveryTests(unittest.TestCase):
    def test_loop_survives_12_plus_errors_and_recovers(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)
        chunk = np.zeros(1600, dtype=np.float32)

        def make_bad_io(name: str) -> Mock:
            io_obj = Mock()
            io_obj.name = name
            io_obj.read_mic_chunk.side_effect = RuntimeError(f"boom-{name}")
            io_obj.is_stalled.return_value = False
            return io_obj

        good_io = Mock()
        good_io.name = "recovered"
        good_io.aec_enabled = False
        good_io.is_stalled.return_value = False
        read_calls = 0

        def good_read(timeout: float = 0.1):
            nonlocal read_calls
            read_calls += 1
            if read_calls >= 2:
                d.stop_event.set()
            return chunk

        good_io.read_mic_chunk.side_effect = good_read

        create_attempts = 0
        # 1st attempt: initial IO succeeds (then fails reads 3 times -> triggers recover)
        # Next 5 recovery attempts raise RuntimeError (driving loop past 12+ total errors!)
        # 7th attempt returns good_io and loop recovers cleanly.
        def fake_create_audio_io(_settings):
            nonlocal create_attempts
            create_attempts += 1
            if create_attempts == 1:
                return make_bad_io("init")
            if create_attempts <= 6:
                raise RuntimeError(f"audio-device-busy-{create_attempts}")
            return good_io

        waits: list[float] = []
        d.stop_event = Mock()
        stopped = {"v": False}
        d.stop_event.is_set.side_effect = lambda: stopped["v"]
        d.stop_event.set.side_effect = lambda: stopped.__setitem__("v", True)
        d.stop_event.wait.side_effect = lambda sec: (waits.append(sec), False)[1]

        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.create_audio_io", side_effect=fake_create_audio_io),
            patch("hey_note.app.threading.Thread") as mock_thread,
        ):
            mock_thread.return_value.start.return_value = None
            d.run(enable_stdin=False)

        self.assertGreaterEqual(create_attempts, 7)
        self.assertIs(d.audio_io, good_io)
        self.assertGreaterEqual(read_calls, 2)
        self.assertTrue(any("音频通道异常" in msg for msg in d.toasts))
        self.assertTrue(any("音频通道已自动恢复" in msg for msg in d.toasts))
        self.assertTrue(waits)
        self.assertLessEqual(max(waits), 15.0)

    def test_startup_audio_failure_enters_loop_and_recovers(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)
        good_io = Mock()
        good_io.is_stalled.return_value = False

        def good_read(timeout: float = 0.1):
            d.stop_event.set()
            return None

        good_io.read_mic_chunk.side_effect = good_read
        attempts = 0

        def fake_create(_settings):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("initial-coreaudio-fail")
            return good_io

        stopped = {"v": False}
        d.stop_event = Mock()
        d.stop_event.is_set.side_effect = lambda: stopped["v"]
        d.stop_event.set.side_effect = lambda: stopped.__setitem__("v", True)
        d.stop_event.wait.return_value = False

        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.create_audio_io", side_effect=fake_create),
            patch("hey_note.app.threading.Thread") as mock_thread,
        ):
            mock_thread.return_value.start.return_value = None
            d.run(enable_stdin=False)

        self.assertEqual(attempts, 2)
        self.assertIs(d.audio_io, good_io)
        self.assertTrue(any("音频初始化失败" in msg for msg in d.activities))

    def test_stalled_recovery_failure_retries_without_crashing(self) -> None:
        d = _make_stub_daemon(with_tts=False)
        self.addCleanup(d.brain.close)

        stalled_io = Mock()
        stalled_io.read_mic_chunk.return_value = None
        stalled_io.is_stalled.return_value = True

        recovered_io = Mock()
        recovered_io.is_stalled.return_value = False

        def recovered_read(timeout: float = 0.1):
            d.stop_event.set()
            return None

        recovered_io.read_mic_chunk.side_effect = recovered_read
        attempts = 0

        def fake_create(_settings):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return stalled_io
            if attempts == 2:
                raise RuntimeError("still-disconnected")
            return recovered_io

        stopped = {"v": False}
        d.stop_event = Mock()
        d.stop_event.is_set.side_effect = lambda: stopped["v"]
        d.stop_event.set.side_effect = lambda: stopped.__setitem__("v", True)
        d.stop_event.wait.return_value = False

        with (
            redirect_stdout(io.StringIO()),
            patch("hey_note.app.create_audio_io", side_effect=fake_create),
            patch("hey_note.app.threading.Thread") as mock_thread,
        ):
            mock_thread.return_value.start.return_value = None
            d.run(enable_stdin=False)

        self.assertEqual(attempts, 3)
        self.assertIs(d.audio_io, recovered_io)
        self.assertTrue(any("音频通道已自动恢复" in msg for msg in d.toasts))


class P0ErrorFeedbackTests(unittest.TestCase):
    def test_format_turn_error_message_classifications(self) -> None:
        cases = [
            (httpx.ReadTimeout("timeout"), "请求超时了，请稍后再试。", "请求超时"),
            (TimeoutError("t"), "请求超时了，请稍后再试。", "请求超时"),
            (httpx.ConnectError("dns fail"), "现在连不上网络，请检查网络连接。", "网络连接失败"),
            (ConnectionError("reset"), "现在连不上网络，请检查网络连接。", "网络连接失败"),
            (RuntimeError("DeepSeek HTTP 401: bad key"), "接口密钥无效或权限不足，请检查配置。", "接口认证失败"),
            (RuntimeError("DeepSeek HTTP 403: denied"), "接口密钥无效或权限不足，请检查配置。", "接口认证失败"),
            (RuntimeError("DeepSeek HTTP 429: rate limit"), "请求太频繁或额度不足，请稍后再试。", "接口限流或额度不足"),
            (RuntimeError("DeepSeek HTTP 503: unavailable"), "云端服务暂时异常，请稍后再试。", "云端服务异常"),
            (ValueError("unexpected"), "刚才处理出错了，请再试一次。", "处理出错"),
        ]
        for exc, expected_speech, expected_ui in cases:
            speech, ui = format_turn_error_message(exc)
            self.assertEqual(speech, expected_speech, repr(exc))
            self.assertEqual(ui, expected_ui, repr(exc))

    def test_handle_text_utterance_speaks_offline_on_network_and_timeout(self) -> None:
        for exc, expected_speech in (
            (httpx.ConnectError("no network"), "现在连不上网络，请检查网络连接。"),
            (httpx.ReadTimeout("read timeout"), "请求超时了，请稍后再试。"),
        ):
            d = _make_stub_daemon(with_tts=True)
            try:
                turn_id = d._next_turn_id()
                d.agent = Mock()
                d.agent.has_pending_confirmation.return_value = False
                d.agent.handle_turn.side_effect = exc

                with (
                    redirect_stdout(io.StringIO()),
                    patch("hey_note.app.speak_offline_say", return_value=False) as m_say,
                    patch("hey_note.app.play_sleep") as m_sleep,
                ):
                    d._handle_text_utterance("今天天气怎么样", turn_id, stt_ms=50)

                m_sleep.assert_called_once()
                m_say.assert_called_once()
                self.assertEqual(m_say.call_args.args[0], expected_speech)
                d.tts.speak_stream.assert_not_called()
                d.tts.speak_chunks_ws.assert_not_called()
                self.assertEqual(d._get_state(), STATE_IDLE)
                self.assertIn(expected_speech, d.toasts)
                self.assertTrue(any(a.startswith("失败：") for a in d.activities))
            finally:
                d.brain.close()

    def test_speak_offline_say_cancelled_skips_popen(self) -> None:
        ev = threading.Event()
        ev.set()
        with patch("hey_note.tts.subprocess.Popen") as m_popen:
            interrupted = speak_offline_say("现在连不上网络", ev)
        self.assertTrue(interrupted)
        m_popen.assert_not_called()

    def test_notify_turn_error_silent_mode_skips_say(self) -> None:
        d = _make_stub_daemon(with_tts=True)
        self.addCleanup(d.brain.close)
        turn_id = d._next_turn_id()
        prev_silent = getattr(_turn_audio_ctx, "silent", False)
        _turn_audio_ctx.silent = True
        try:
            with (
                redirect_stdout(io.StringIO()),
                patch("hey_note.app.speak_offline_say") as m_say,
                patch("hey_note.app.play_sleep") as m_sleep,
            ):
                d._notify_turn_error(turn_id, httpx.ConnectError("offline"))
        finally:
            _turn_audio_ctx.silent = prev_silent
        m_sleep.assert_called_once()
        m_say.assert_not_called()
        self.assertEqual(d._get_state(), STATE_IDLE)


class P0BargeInContextTests(unittest.TestCase):
    def test_mid_speech_interruption_saves_partial_with_tag(self) -> None:
        brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash")
        self.addCleanup(brain.close)
        registry = ToolRegistry()
        engine = ConversationEngine(brain, registry)
        cancel = threading.Event()

        def fake_stream(*args, **kwargs):
            return iter(["第一句已经说完。", "第二句还没说完"])

        def fake_speak(stream, _on_first):
            first = next(stream)
            cancel.set()
            return first, True

        with patch.object(brain, "stream_with_tools", side_effect=fake_stream):
            outcome = engine.handle_turn(
                "介绍一下架构",
                cancel,
                speak_stream_fn=fake_speak,
            )

        self.assertTrue(outcome.interrupted)
        self.assertEqual(outcome.spoken_text, "第一句已经说完。")
        self.assertEqual(len(brain._history), 2)
        self.assertEqual(brain._history[0], {"role": "user", "content": "介绍一下架构"})
        self.assertEqual(
            brain._history[1],
            {"role": "assistant", "content": "第一句已经说完。 [被打断]"},
        )

    def test_cancel_before_speaking_saves_no_assistant_message(self) -> None:
        brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash")
        self.addCleanup(brain.close)
        registry = ToolRegistry()
        engine = ConversationEngine(brain, registry)
        cancel = threading.Event()

        def fake_stream(*args, **kwargs):
            cancel.set()
            return iter(["绝对不能被记下的回复"])

        replies = Mock()
        with patch.object(brain, "stream_with_tools", side_effect=fake_stream):
            outcome = engine.handle_turn("你好", cancel, speak_stream_fn=replies)

        self.assertTrue(outcome.interrupted)
        self.assertEqual(outcome.spoken_text, "")
        replies.assert_not_called()
        self.assertEqual(brain._history, [{"role": "user", "content": "你好"}])

    def test_late_interrupted_reply_inserts_before_next_user_turn(self) -> None:
        brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash")
        self.addCleanup(brain.close)
        brain.append_user_message("第一个问题")
        brain.append_user_message("第二个插话问题")
        brain.append_assistant_text("前半句回复", interrupted=True)
        self.assertEqual(
            brain._history,
            [
                {"role": "user", "content": "第一个问题"},
                {"role": "assistant", "content": "前半句回复 [被打断]"},
                {"role": "user", "content": "第二个插话问题"},
            ],
        )

    def test_interrupted_reply_after_clear_memory_is_ignored(self) -> None:
        brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash")
        self.addCleanup(brain.close)
        brain.append_user_message("旧问题")
        brain.clear_memory()
        brain.append_assistant_text("迟到的旧半句", interrupted=True)
        self.assertEqual(brain._history, [])

    def test_tool_short_circuit_cancelled_before_speak_does_not_write_phantom_reply(self) -> None:
        brain = DeepSeekBrain(api_key="dummy", model="deepseek-flash")
        self.addCleanup(brain.close)
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="open_app",
                description="test open app",
                capability_summary="打开应用（测试）",
                parameters={"type": "object", "properties": {}},
                risk_level="write",
                handler=lambda args: {"ok": True, "app": "Obsidian"},
            )
        )
        engine = ConversationEngine(brain, registry)
        cancel = threading.Event()

        def fake_stream(*args, **kwargs):
            kwargs["state"].tool_calls.append(ToolCall("t1", "open_app", "{}"))
            return iter(())

        def fake_cue(_key: str):
            cancel.set()
            return False, True

        with patch.object(brain, "stream_with_tools", side_effect=fake_stream):
            engine.handle_turn("打开 Obsidian", cancel, play_cue_fn=fake_cue)

        assistant_msgs = [m for m in brain._history if m.get("role") == "assistant" and m.get("content")]
        self.assertEqual(assistant_msgs, [])

    def test_barge_in_during_speaking_preserves_pending_confirmation_and_executes(self) -> None:
        executed: list[dict] = []

        def build_daemon_with_confirm() -> HeyNoteDaemon:
            d = _make_stub_daemon(with_tts=False)
            d.registry.register(
                ToolSpec(
                    name="danger_op",
                    description="risky op",
                    capability_summary="风险操作（测试）",
                    parameters={"type": "object", "properties": {}},
                    risk_level="confirm",
                    handler=lambda args: (executed.append(args), {"ok": True, "done": True})[1],
                )
            )
            d.agent = ConversationEngine(d.brain, d.registry)
            with d.agent._confirm_lock:
                d.agent._pending_confirmation = PendingConfirmation(
                    tool_name="danger_op",
                    arguments="{}",
                    created_at=time.monotonic(),
                )
            return d

        # 1) Barge-in during STATE_SPEAKING with start_listen=True -> PRESERVES -> "确认" executes
        d1 = build_daemon_with_confirm()
        try:
            d1._set_state(STATE_SPEAKING)
            with redirect_stdout(io.StringIO()):
                d1._trigger_barge_in("direct barge-in", start_listen=True, play_chime=False)
            self.assertTrue(d1.agent.has_pending_confirmation())
            with patch.object(d1.brain, "stream_with_tools", return_value=iter(["已执行完成。"])):
                out = d1.agent.handle_turn("确认", threading.Event())
            self.assertEqual(len(executed), 1)
            self.assertTrue(out.tool_events and out.tool_events[0].get("confirmed") is True)
            self.assertFalse(d1.agent.has_pending_confirmation())
        finally:
            d1.brain.close()

        # 2) Same flow with "取消" -> cancels without executing
        executed.clear()
        d2 = build_daemon_with_confirm()
        try:
            d2._set_state(STATE_SPEAKING)
            with redirect_stdout(io.StringIO()):
                d2._trigger_barge_in("direct barge-in", start_listen=True, play_chime=False)
            self.assertTrue(d2.agent.has_pending_confirmation())
            out = d2.agent.handle_turn("取消", threading.Event())
            self.assertEqual(len(executed), 0)
            self.assertIn("取消", out.spoken_text)
            self.assertFalse(d2.agent.has_pending_confirmation())
        finally:
            d2.brain.close()

        # 3) Same flow with unrelated utterance -> pops confirmation without executing
        executed.clear()
        d3 = build_daemon_with_confirm()
        try:
            d3._set_state(STATE_SPEAKING)
            with redirect_stdout(io.StringIO()):
                d3._trigger_barge_in("direct barge-in", start_listen=True, play_chime=False)
            self.assertTrue(d3.agent.has_pending_confirmation())
            with patch.object(d3.brain, "stream_with_tools", return_value=iter(["现在三点了。"])):
                d3.agent.handle_turn("现在几点", threading.Event())
            self.assertEqual(len(executed), 0)
            self.assertFalse(d3.agent.has_pending_confirmation())
        finally:
            d3.brain.close()

        # 4) Barge-in with start_listen=False STILL discards pending_confirmation
        d4 = build_daemon_with_confirm()
        try:
            d4._set_state(STATE_SPEAKING)
            with redirect_stdout(io.StringIO()):
                d4._trigger_barge_in("manual stop", start_listen=False, play_chime=False)
            self.assertFalse(d4.agent.has_pending_confirmation())
        finally:
            d4.brain.close()

        # 5) Barge-in during STATE_THINKING STILL discards pending_confirmation
        d5 = build_daemon_with_confirm()
        try:
            d5._set_state(STATE_THINKING)
            with redirect_stdout(io.StringIO()):
                d5._trigger_barge_in("thinking stop", start_listen=True, play_chime=False)
            self.assertFalse(d5.agent.has_pending_confirmation())
        finally:
            d5.brain.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
