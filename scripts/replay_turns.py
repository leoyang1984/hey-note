"""Replay cancelled voice turns with late cloud data and a shared audio output."""

from __future__ import annotations

import base64
from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import permutations, islice
import json
import threading
from unittest.mock import Mock, patch

from replay_performance import Clock, fixture

from hey_note.agent import ConversationEngine
from hey_note.app import STATE_IDLE, STATE_LISTENING, STATE_SPEAKING
from hey_note.audio_bridge import AECAudioBridge
from hey_note.config import PROJECT_ROOT
from hey_note.input_injector import paste_text_and_maybe_send
from hey_note.llm import ToolCall
from hey_note.turn_playback import PlaybackGate, TurnPlayback, run_turn_tool

OLD = b"\x01\x00"
NEW = b"\x02\x00"


def launch(fn):
    errors = []

    def run():
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker, errors


def joined(handle):
    worker, errors = handle
    worker.join(4)
    assert not worker.is_alive()
    if errors:
        raise errors[0]


def ownership_replay():
    def one(order):
        gate = PlaybackGate()
        sink = Mock()
        sink.finish_tts_playback.return_value = False
        cancel = threading.Event()
        old = TurnPlayback(sink, gate, cancel)
        new = TurnPlayback(sink, gate, threading.Event())
        old.begin_tts_playback()
        old.write_tts_pcm(OLD)
        cancel.set()
        late = (
            old.begin_tts_playback,
            lambda: old.write_tts_pcm(OLD),
            lambda: old.finish_tts_playback(cancel),
            old.stop_tts_playback,
            new.begin_tts_playback,
            lambda: new.write_tts_pcm(NEW),
        )
        for ix in order:
            late[ix]()
        assert new.finish_tts_playback(new.cancel_event) is False
        assert [c.args[0] for c in sink.write_tts_pcm.call_args_list] == [OLD, NEW]
        assert sink.begin_tts_playback.call_count == 2
        assert sink.stop_tts_playback.call_count == 1
        assert sink.finish_tts_playback.call_count == 1
        execute = Mock(return_value={"ok": True})
        assert run_turn_tool(cancel, execute)["ok"] is False
        assert run_turn_tool(new.cancel_event, execute)["ok"] is True
        execute.assert_called_once()

    valid = [p for p in permutations(range(6)) if p.index(4) < p.index(5)]
    for p in islice((p for _ in range(3) for p in valid), 1000):
        one(p)


def stale_cloud_reply(path, cancel_only):
    d = fixture(Clock(), True, 0)
    d.state = STATE_SPEAKING
    d.settings = replace(d.settings, doubao_use_websocket=path == "ws")
    old_waiting, release_old, new_started, release_new = (
        threading.Event(), threading.Event(), threading.Event(), threading.Event()
    )
    old_turn = d._next_turn_id()
    old_cancel = d._cancel_for_turn(old_turn)
    seen = []
    d.audio_io.write_tts_pcm.side_effect = seen.append

    def recv(source, waiting, release):
        def audio():
            if waiting:
                waiting.set()
            if release:
                assert release.wait(3)
            return json.dumps({"event": "audio", "audio": base64.b64encode(source).decode()})
        frames = iter([audio, lambda: '{"event":"final"}'])
        return lambda **kwargs: next(frames)()

    def stream(kind, source, waiting, release, turn_id):
        cancel = d._cancel_for_turn(turn_id)
        out = d._output_audio_io(turn_id)
        if kind == "ws":
            ws = Mock()
            ws.recv.side_effect = recv(source, waiting, release)
            session = Mock()
            session.wait_ready.return_value = ws
            return d.tts.speak_chunks_ws(["测试"], cancel, out, session)
        return d.tts.speak_stream(["测试"], cancel, out)

    def http_stream(text, cancel):
        assert text == "测试"
        old_waiting.set()
        assert release_old.wait(3)
        yield OLD  # inject even when the provider failed to honor cancellation

    def finish_new(cancel):
        new_started.set()
        assert release_new.wait(3)
        return cancel.is_set()

    try:
        with patch.object(d.tts, "_iter_doubao_pcm", side_effect=http_stream):
            old = launch(lambda: stream(path, OLD, old_waiting, release_old, old_turn))
            assert old_waiting.wait(2)
            d.worker_thread = old[0]
            d._trigger_barge_in("test", start_listen=not cancel_only, play_chime=False)
            assert old_cancel.is_set() and old[0].is_alive()
            assert d._get_state() == (STATE_IDLE if cancel_only else STATE_LISTENING)
            if cancel_only:
                d.audio_io.drain_mic_queue.assert_called_once()
            else:
                d.audio_io.drain_mic_queue.assert_not_called()
            new_turn = d._begin_thinking_turn("fallback_ready")
            assert not d._cancel_for_turn(new_turn).is_set()
            d.audio_io.finish_tts_playback.side_effect = finish_new
            fresh = launch(lambda: stream("ws", NEW, None, None, new_turn))
            assert new_started.wait(2)
            stops = d.audio_io.stop_tts_playback.call_count
            release_old.set()
            joined(old)
            assert seen == [NEW]
            assert d.audio_io.stop_tts_playback.call_count == stops
            assert d._is_turn_active(new_turn)
            release_new.set()
            joined(fresh)
    finally:
        release_old.set()
        release_new.set()
        d.stop_event.set()
        d.performance.enable(False)
        d.brain.close()
        d.tts.close()


def late_model_and_tool():
    for case in ("late_text", "late_proposal", "late_tool_result"):
        cancel_in_tool = case == "late_tool_result"
        brain = Mock()
        registry = Mock()
        registry.get.return_value = None
        cancel = threading.Event()
        waiting, release = threading.Event(), threading.Event()

        def propose(**kwargs):
            if not cancel_in_tool:
                waiting.set()
                assert release.wait(3)
            if case == "late_text":
                return iter(["旧回复"])
            kwargs["state"].tool_calls.extend((
                ToolCall("one", "open_app", "{}"),
                ToolCall("two", "press_send", "{}"),
            ))
            return iter(())

        def execute(*args, **kwargs):
            waiting.set()
            assert release.wait(3)
            return {"ok": False, "needs_confirmation": True}

        brain.stream_with_tools.side_effect = propose
        registry.execute.side_effect = execute
        agent = ConversationEngine(brain, registry)
        replies = Mock()
        outcomes = []
        old = launch(lambda: outcomes.append(agent.handle_turn(
            "测试", cancel, play_cue_fn=replies, speak_stream_fn=replies
        )))
        try:
            assert waiting.wait(2)
            cancel.set()
            agent.discard_pending_confirmation()
        finally:
            release.set()
            joined(old)
        assert outcomes[0].interrupted
        assert registry.execute.call_count == int(cancel_in_tool)
        assert not agent.has_pending_confirmation()
        replies.assert_not_called()
        brain.append_tool_exchange.assert_not_called()
        brain.append_assistant_text.assert_not_called()


def cancelled_polish():
    d = fixture(Clock(), False, 0)
    d.dictation_polish_enabled = True
    d.polisher = Mock()
    d.use_cmd_enter = False
    turn = d._begin_thinking_turn("fallback_ready")

    def polish(*args, **kwargs):
        d._begin_thinking_turn("fallback_ready")
        return "旧轮润色晚到", {}

    d.polisher.polish.side_effect = polish
    try:
        with patch("hey_note.app.get_frontmost_app_name", return_value="Editor"), patch(
            "hey_note.app.paste_text_and_maybe_send"
        ) as paste, patch.object(d.polisher, "count_content_chars", return_value=30):
            d._perform_injection(turn, "测试取消", auto_send=True)
            paste.assert_not_called()
    finally:
        d.brain.close()
        d.tts.close()


def cancelled_after_paste():
    cancel = threading.Event()
    clipboard = Mock()
    clipboard.changeCount.return_value = 7
    api = Mock()
    api.NSPasteboard.generalPasteboard.return_value = clipboard
    with patch.dict("sys.modules", {"AppKit": api}), patch(
        "hey_note.input_injector.is_accessibility_trusted", return_value=True
    ), patch("hey_note.input_injector.time") as clock, patch(
        "hey_note.input_injector._snapshot_pasteboard"
    ) as snapshot, patch("hey_note.input_injector._restore_pasteboard") as restore, patch(
        "hey_note.input_injector.send_key_combo", side_effect=lambda *a, **kw: cancel.set()
    ) as keys:
        ok, reason = paste_text_and_maybe_send("测试", send=True, cancelled=cancel.is_set)
        assert not ok and reason == "turn_cancelled"
        assert keys.call_args_list == [((9,), {"command": True})]
        restore.assert_called_once_with(clipboard, snapshot.return_value)
        assert clock.sleep.call_count == 2


def partial_http_is_not_replayed():
    d = fixture(Clock(), False, 0)

    def fail_after_pcm(*args):
        yield OLD
        raise RuntimeError("test stream error")

    try:
        with patch.object(d.tts, "_iter_doubao_pcm", side_effect=fail_after_pcm), patch.object(
            d.tts, "_fallback_say"
        ) as fallback:
            turn = d._next_turn_id()
            _, interrupted = d.tts.speak_stream(
                ["测试"], d._cancel_for_turn(turn), d._output_audio_io(turn)
            )
            assert interrupted
            d.audio_io.write_tts_pcm.assert_called_once_with(OLD)
            fallback.assert_not_called()
    finally:
        d.tts.close()
        d.brain.close()


def missing_bridge_confirmation():
    clock = Clock()
    command = Mock()
    event = Mock()
    event.is_set.return_value = False
    event.wait.side_effect = lambda timeout: clock.advance(int(timeout * 1000))
    bridge = AECAudioBridge(PROJECT_ROOT / "bin" / "HeyNoteAudioBridge")
    bridge._playback_done_event = event
    bridge._send_cmd = command
    with patch("hey_note.audio_bridge.time") as fake_time:
        fake_time.monotonic.side_effect = lambda: clock.ns / 1_000_000_000
        bridge.begin_tts_playback()
        bridge.write_tts_pcm(bytes(4800))
        assert bridge.finish_tts_playback(threading.Event())
    assert 2300 <= clock.ns / 1_000_000 <= 2330
    assert command.call_count == 3


def main():
    ownership_replay()
    with redirect_stdout(io.StringIO()):
        for path in ("ws", "http"):
            for cancel_only in (False, True):
                stale_cloud_reply(path, cancel_only)
        late_model_and_tool()
        cancelled_polish()
        cancelled_after_paste()
        partial_http_is_not_replayed()
        missing_bridge_confirmation()
    print("[PASS] 1000 playback interleavings, delayed WS/HTTP after barge-in and cancel,")
    print("       late tool proposals/results, cancelled dictation and missing AEC completion")


if __name__ == "__main__":
    main()
