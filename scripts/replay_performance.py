"""Deterministic offline A1 replay, without microphone, speakers, network or live actions."""

from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import threading
from unittest.mock import Mock, patch

import httpx
import numpy as np
from websockets.protocol import State

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hey_note import performance as perf
from hey_note.agent import ConversationEngine
from hey_note.app import HeyNoteDaemon
from hey_note.audio_bridge import SoundDeviceAudioIO
from hey_note.config import Settings
from hey_note.llm import DeepSeekBrain
from hey_note.stt import SenseVoiceSTT
from hey_note.tools import build_core_registry
from hey_note.tts import DoubaoBidiWebSocketSession, DoubaoStreamingTTS
from hey_note.turn_playback import PlaybackGate
from hey_note.voice_cues import VoiceCuePlayer

SENTINEL = "private-fixture-must-not-appear"
CASES = ("cache", "dynamic", "cancel", "timeout", "silent")


class Clock:
    ns = 0

    def advance(self, ms):
        self.ns += ms * 1_000_000


def fixture(clock, enabled, extra):
    # Use the production dispatch, router, registry, SSE, HTTP and PCM code.
    d = HeyNoteDaemon.__new__(HeyNoteDaemon)
    d.settings = replace(Settings(), doubao_use_websocket=False)
    d.performance = perf.TurnMonitor(lambda: clock.ns)
    d.performance.enable(enabled)
    d.state_lock = threading.Lock()
    d._turn_id = 0
    d._on_activity = d._on_state_change = d._on_toast = None
    d.device_gateway = d.worker_thread = d.command_table = None
    d._remote_audio_by_turn = {}
    d.muted = False
    d._barge_preroll = deque(maxlen=8)
    d._pending_listen_mode = "listen"
    d._force_finish_capture = threading.Event()
    d._turn_cancel = threading.Event()
    d._playback_gate = PlaybackGate()
    d.stop_event = threading.Event()
    d.wake, d.vad, d.barge_vad = Mock(), Mock(), Mock()
    d._enter_followup_after_guard = Mock()
    d.audio_io = Mock()
    d.audio_io.finish_tts_playback.return_value = False
    d.output = []

    def write(data):
        clock.advance(2)
        d.output.append(("pcm", bytes(data)))

    d.audio_io.write_tts_pcm.side_effect = write
    d.audio_io.stop_tts_playback.side_effect = lambda: clock.advance(15)
    d.stt = SenseVoiceSTT.__new__(SenseVoiceSTT)
    d.stt._lock = threading.Lock()
    d.stt._recognizer = Mock()
    d.stt._recognizer.decode_stream.side_effect = lambda stream: clock.advance(40)
    d.cues = VoiceCuePlayer.__new__(VoiceCuePlayer)
    d.cues.sample_rate = 24000
    d.cues._lock = threading.Lock()
    d.cues._pcm_cache = {"light_done": bytes(960)}

    def light(args):
        d.output.append(("tool", args["action"]))
        clock.advance(50 + extra)
        return {"ok": True, "on": True, "action": "on", "private": SENTINEL}

    d.light = light
    d.registry = build_core_registry(Mock(), Mock(), Mock(), Mock(), light_fn=light)
    d.brain = DeepSeekBrain("dummy", "offline", base_url="https://example.invalid")
    d.tts = DoubaoStreamingTTS("dummy", "https://example.invalid", "offline", "fixture")

    def fake_model(request):
        clock.advance(120)
        msg = json.dumps({"choices": [{"delta": {"content": "这是一条测试回复。"}}]})
        return httpx.Response(200, text="data: " + msg + "\n\ndata: [DONE]\n")

    def fake_audio(request):
        clock.advance(80)
        return httpx.Response(200, text='data: {"event":"audio","audio":"AAE="}\n')

    for obj, handler in ((d.brain, fake_model), (d.tts, fake_audio)):
        obj.close()
        obj._client = httpx.Client(
            transport=httpx.MockTransport(handler), trust_env=False
        )
    d.agent = ConversationEngine(d.brain, d.registry)
    return d


def replay(enabled=True, extra=0, repeats=20):
    clock = Clock()
    d = fixture(clock, enabled, extra)
    block = np.zeros(1600, dtype=np.float32)
    mic = SoundDeviceAudioIO()
    mic.performance = d.performance
    try:
        with redirect_stdout(io.StringIO()), patch("hey_note.app.play_done"), patch(
            "hey_note.app.play_sleep"
        ):
            for _ in range(repeats):
                for case in CASES:
                    d._start_listening()
                    mic._put_mic(block)
                    clock.advance(3)
                    assert mic.read_mic_chunk() is block
                    if case == "timeout":
                        clock.advance(5997)
                        d.performance.finish("timeout", d._turn_id)
                        continue
                    clock.advance(600)
                    if case == "cancel":
                        d._trigger_barge_in(SENTINEL, start_listen=False)
                        continue
                    text = {
                        "cache": "打开吸顶灯",
                        "dynamic": "请解释月相" + SENTINEL,
                        "silent": "清空记忆",
                    }[case]
                    d.stt._recognizer.create_stream.return_value.result.text = text
                    turn = d._begin_thinking_turn("vad_return")
                    clock.advance(4)
                    d._handle_utterance(block, turn)
                    d.performance.finish(
                        "failed", turn
                    )  # duplicate completion must be ignored
        return d.performance.snapshot(), d.output
    finally:
        d.performance.enable(False)
        d.brain.close()
        d.tts.close()


def edge_cases():
    m = perf.TurnMonitor()
    assert not m.enabled
    m.enable(True)
    m.begin("wake", 1)
    m.event(SENTINEL)
    m.finish("complete")
    m.begin("listen", 2)
    m.dispatch(3, "manual_end")
    m.finish("complete")
    rows = m.snapshot()["turns"]
    assert rows[1]["parent_id"] == rows[0]["capture_id"]
    assert "stt_done" in rows[1]["missing"]
    assert SENTINEL not in json.dumps(rows)
    m.begin("listen", 4)
    mic = SoundDeviceAudioIO()
    mic.performance = m
    block = np.zeros(1600, dtype=np.float32)
    for _ in range(201):
        mic._put_mic(block)
    assert mic.read_mic_chunk() is block
    m.finish("cancelled")
    row = m.snapshot()["turns"][-1]
    assert row["mic"]["dropped"] == 1 and row["mic"]["first_sample"] == 1600
    for i in range(210):
        m.begin("text", i + 5)
        m.finish("complete")
        if i % 50 == 0:
            m.snapshot()
    report = m.snapshot()
    assert len(report["turns"]) == 200 and report["evicted"] == 13
    m.enable(False)
    assert not m.snapshot()["turns"] and mic.read_mic_chunk() is block
    m.enable(True)
    assert m.count == 0
    m.enable(False)


def playback_cases():
    clock = Clock()
    d = fixture(clock, True, 0)
    try:
        d.settings = replace(d.settings, doubao_use_websocket=True)
        with redirect_stdout(io.StringIO()), patch("hey_note.app.play_sleep"):
            for fallback in (False, True):
                d._start_listening()
                session = Mock()
                if fallback:
                    session.wait_ready.side_effect = TimeoutError(SENTINEL)
                else:
                    ws = session.wait_ready.return_value
                    sent = threading.Event()

                    def send(raw):
                        if json.loads(raw)["event"] == "text":
                            d.audio_io.begin_tts_playback.assert_not_called()
                            sent.set()

                    ws.send.side_effect = send
                    frames = iter(
                        ['{"event":"audio","audio":"AAE="}', '{"event":"final"}']
                    )

                    def response(**kwargs):
                        assert sent.wait(2)
                        return next(frames)

                    ws.recv.side_effect = response
                d._take_bidi_ws = Mock(return_value=session)
                turn = d._begin_thinking_turn("manual_end")
                d.stt._recognizer.create_stream.return_value.result.text = "请解释月相"
                d._handle_utterance(np.zeros(1600, dtype=np.float32), turn)
            d._start_listening()
            turn = d._begin_thinking_turn("vad_return")
            d.stt._recognizer.create_stream.return_value.result.text = "打开吸顶灯"
            entered = threading.Event()
            release = threading.Event()

            def hold(cancel):
                entered.set()
                return release.wait(3)

            d.audio_io.finish_tts_playback.side_effect = hold
            t = threading.Thread(
                target=d._handle_utterance,
                args=(np.zeros(1600, dtype=np.float32), turn),
            )
            t.start()
            assert entered.wait(2)
            d._trigger_barge_in(SENTINEL, start_listen=False)
            release.set()
            t.join(2)
            assert not t.is_alive()
        rows = d.performance.snapshot()["turns"]
        assert [r["path"] for r in rows] == ["ws", "http", "cache"]
        assert not any(r["missing"] for r in rows)
        assert "route_to_model" in rows[0]["ms"]
        assert "model_1_prepare" in rows[0]["ms"]
        assert "play_1_ws_wait" in rows[0]["ms"]
        assert "play_1_ws_ready_to_send" in rows[0]["ms"]
        assert any(e[1] == "fallback_http" for e in rows[1]["events"])
        assert rows[-1]["status"] == "cancelled" and rows[-1]["pending_on_cancel"] == [
            ["playback_end", 1]
        ]
        assert SENTINEL not in json.dumps(rows)
    finally:
        d.performance.enable(False)
        d.tts.close()
        d.brain.close()


def websocket_lifecycle():
    def new_session():
        return DoubaoBidiWebSocketSession("dummy", "wss://example.invalid", "fixture")

    def socket():
        ws = Mock(state=State.OPEN)
        ws.recv.return_value = '{"event":"ready"}'
        return ws

    # A slow closing handshake must not block acquisition or a new model request.
    old = socket()
    replacement = socket()
    closing, release = threading.Event(), threading.Event()

    def slow_close():
        closing.set()
        assert release.wait(4)

    old.close.side_effect = slow_close
    with patch("hey_note.tts.ws_connect", side_effect=[old, replacement]):
        clock = Clock()
        d = fixture(clock, False, 0)
        d.settings = replace(d.settings, doubao_use_websocket=True)
        d._ws_lock = threading.Lock()
        d._prewarmed_ws = stale = new_session()
        assert stale.wait_ready(timeout=2) is old
        stale.created_at -= 13
        taken = []
        worker = threading.Thread(target=lambda: taken.append(d._take_bidi_ws()))
        worker.start()
        try:
            assert closing.wait(2)
            worker.join(1)
            assert not worker.is_alive(), "closing the old socket blocked the worker"
            assert taken[0].wait_ready(timeout=2) is replacement
            replacement.state = State.CLOSED
            assert not taken[0].is_usable()
        finally:
            release.set()
            worker.join(2)
            for session in taken:
                session.close()
            d.tts.close()
            d.brain.close()

    # Cancellation before init finishes must wake the waiter and close the eventual socket.
    pending = socket()
    connecting, unblock, disposed = threading.Event(), threading.Event(), threading.Event()
    pending.close.side_effect = disposed.set

    def handshake():
        connecting.set()
        assert unblock.wait(4)
        return '{"event":"ready"}'

    pending.recv.side_effect = lambda **kwargs: handshake()
    with patch("hey_note.tts.ws_connect", return_value=pending):
        session = new_session()
        try:
            assert connecting.wait(2)
            cancel = threading.Event()
            cancel.set()
            try:
                session.wait_ready(timeout=0.5, cancel_event=cancel)
                raise AssertionError("cancelled handshake should abort")
            except InterruptedError:
                pass
            session.close(wait=False)
        finally:
            unblock.set()
        assert disposed.wait(2) and not session.is_usable()

    bad = socket()
    bad.recv.return_value = '{"event":"error"}'
    disposed.clear()
    bad.close.side_effect = disposed.set
    with patch("hey_note.tts.ws_connect", return_value=bad):
        session = new_session()
        assert disposed.wait(2) and not session.is_usable()

    # A frame arriving as the turn is interrupted must not reopen audio output.
    tts = DoubaoStreamingTTS("dummy", "https://example.invalid", "offline", "fixture")
    audio = Mock()
    session = Mock()
    cancel = threading.Event()

    def cancelled_audio(**kwargs):
        cancel.set()
        return '{"event":"audio","audio":"AAE="}'

    session.wait_ready.return_value.recv.side_effect = cancelled_audio
    try:
        _, interrupted = tts.speak_chunks_ws(["测试"], cancel, audio, bidi_session=session)
        assert interrupted
        audio.begin_tts_playback.assert_not_called()
        audio.write_tts_pcm.assert_not_called()
    finally:
        tts.close()


def main():
    off, baseline = replay(False)
    report, output = replay()
    assert not off["turns"] and output == baseline and len(output) == 60
    rows = report["turns"]
    assert len(rows) == len({r["capture_id"] for r in rows}) == 100
    assert not report["dropped"] and not any(r["missing"] for r in rows)
    assert SENTINEL not in json.dumps(report)
    expected = [
        ("cache", "complete"),
        ("http", "complete"),
        ("silent", "cancelled"),
        ("silent", "timeout"),
        ("silent", "complete"),
    ]
    for ix, row in enumerate(rows):
        assert (row["path"], row["status"]) == expected[ix % 5], row
        assert row["mic"]["max_queue_ms"] == 3
        assert (
            sum(
                e[1] in ("complete", "failed", "timeout", "cancelled", "empty")
                for e in row["events"]
            )
            == 1
        )
    assert rows[1]["ms"]["model_1_content"] == 120
    assert rows[1]["ms"]["play_1_synthesis"] == 80
    assert rows[2]["ms"]["stop_request"] == 0  # scheduling stop does not wait for the output device
    delayed, out = replay(extra=300, repeats=1)
    assert out == baseline[:3]
    for normal, slow in zip(rows, delayed["turns"]):
        for key, value in normal["ms"].items():
            delta = (
                300
                if normal["path"] == "cache"
                and key
                in (
                    "tool_1",
                    "total",
                    "capture_to_first_write",
                    "endpoint_to_first_write",
                )
                else 0
            )
            assert abs(slow["ms"][key] - value - delta) <= 1, (key, normal, slow)
    edge_cases()
    playback_cases()
    websocket_lifecycle()
    print("path/status | n | P50/P95 ms (simulated)")
    for g in report["groups"]:
        print(f'{g["path"]}/{g["status"]} | {g["n"]} | {g["p50_ms"]}/{g["p95_ms"]}')
    print("Delayed tool timeline (ms, event, index)", delayed["turns"][0]["events"])
    print(
        "[PASS] 100 terminal states, equal outputs, +300 ms isolation, missing spans, privacy, bounds and switching"
    )


if __name__ == "__main__":
    main()
