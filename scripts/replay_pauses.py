"""Compare shadow pause capture on and off with local models and simulated actions."""

from __future__ import annotations

from collections import deque
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, monotonic
from unittest.mock import Mock, patch

import numpy as np

from replay_performance import Clock, fixture
from self_test import synthesize_16k_wav

from hey_note.agent import PendingConfirmation
from hey_note.app import (
    STATE_DICTATING, STATE_IDLE, STATE_LISTENING, STATE_NOTE_CAPTURING, STATE_SPEAKING,
    _BARGE_PREROLL_CHUNKS,
)
from hey_note.audio_bridge import SoundDeviceAudioIO
from hey_note.config import Settings
from hey_note.stt import SenseVoiceSTT
from hey_note.tools import ToolSpec
from hey_note.turn_pause import MicSpan, PauseCapture
from hey_note.wake_vad import UtteranceCollector

RATE = 16000
BLOCK = 1600
MODES = (STATE_LISTENING, STATE_DICTATING, STATE_NOTE_CAPTURING)
PROMPTS = ("打开吸顶灯", "现在几点了", "确认", "取消", "明天把测试结果整理一遍")
SECOND = "然后补上验收记录"


def clips():
    with TemporaryDirectory(prefix="heynote-pause-replay-") as tmp:
        waves = []
        for i, prompt in enumerate((*PROMPTS, SECOND)):
            wave = synthesize_16k_wav(prompt, "Tingting", Path(tmp) / f"clip-{i}.wav")
            active = np.flatnonzero(np.abs(wave) > np.max(np.abs(wave)) * 0.035)
            waves.append(wave[max(0, active[0] - 320):active[-1] + 321])
        return waves[:-1], waves[-1]


def make_daemon(settings, stt, enabled):
    d = fixture(Clock(), False, 0)
    d.settings = replace(settings, doubao_use_websocket=False, pause_shadow_enabled=enabled)
    # Exercise the production mic queue while keeping every playback call in memory.
    sink = d.audio_io
    d.audio_io = SoundDeviceAudioIO()
    d.audio_io.begin_tts_playback = sink.begin_tts_playback
    d.audio_io.write_tts_pcm = sink.write_tts_pcm
    d.audio_io.finish_tts_playback = sink.finish_tts_playback
    d.audio_io.stop_tts_playback = sink.stop_tts_playback
    d._attach_audio_observers()
    common = dict(vad_path=settings.vad_path, threshold=settings.vad_threshold, sample_rate=RATE)
    d.vad = UtteranceCollector(**common, min_silence_duration=settings.vad_min_silence_sec,
                               max_speech_duration=settings.max_utterance_seconds)
    d.dictate_vad = UtteranceCollector(**common, min_silence_duration=1.4, max_speech_duration=45)
    d.idle_vad = Mock()
    d._play_cue = Mock(return_value=False)
    d._speak_local_reply = Mock(side_effect=lambda *args: d.output.append(("local_reply",)))
    d._perform_injection = Mock(side_effect=lambda _, text, send, **kw:
                                d.output.append(("injection", text, send)))
    d.registry.register(ToolSpec(
        name="fixture_confirm", description="offline fixture", parameters={},
        handler=lambda args: d.output.append(("confirmed",)) or {"ok": True},
        capability_summary="offline fixture", risk_level="confirm",
    ))
    d._save_quick_note = Mock(side_effect=lambda _, text: d.output.append(("note", text)))
    real_transcribe = stt.transcribe
    d.stt_lock_wait_ms = []

    def capture_transcript(*args):
        marks = {}

        def timestamp(event):
            marks[event] = perf_counter_ns()

        with patch("hey_note.stt.mark", new=timestamp):
            result = real_transcribe(*args)
        d.stt_lock_wait_ms.append((marks["stt_decode"] - marks["stt_wait"]) / 1e6)
        d.transcript = result[0]
        return result

    d.stt = Mock(transcribe=capture_transcript)
    return d


def start(d, mode):
    d._set_state(STATE_IDLE)
    return {
        STATE_LISTENING: (d._start_listening, d.vad),
        STATE_DICTATING: (d._start_dictating, d.dictate_vad),
        STATE_NOTE_CAPTURING: (d._start_note_capturing, d.dictate_vad),
    }[mode]


def feed(d, vad, mode, chunk):
    d.audio_io._put_mic(chunk)
    assert d.audio_io.read_mic_chunk() is chunk
    return d._accept_capture_audio(chunk, vad, 10.0, mode)


def run_turn(d, mode, wave, manual, pending, measure):
    begin, vad = start(d, mode)
    begin()
    d.output.clear()
    d.transcript = None
    d.agent.discard_pending_confirmation()
    if pending:
        d.agent._pending_confirmation = PendingConfirmation("fixture_confirm", "{}", monotonic())
    before = d.agent.has_pending_confirmation()
    candidates = 0
    previous = None
    for pos in range(0, wave.size, BLOCK):
        chunk = wave[pos:pos + BLOCK]
        t0 = perf_counter_ns()
        status, audio = feed(d, vad, mode, chunk)
        last_step = perf_counter_ns() - t0
        candidate = d.current_pause_candidate()
        if candidate is not None and candidate is not previous:
            assert candidate.turn == d._turn_id and candidate.mode == mode
            assert candidate.end - candidate.start == len(candidate.pcm) // 4 <= 3 * RATE
            candidates += 1
        previous = candidate
        assert not d.output and d.agent.has_pending_confirmation() == before
        if status == "utterance":
            boundary = "vad_return"
            break
    else:
        assert manual, (mode, status)
        d._discard_pause_capture()
        audio = vad.flush()
        boundary = "manual_end"
    assert audio is not None and audio.size
    submit = d._begin_thinking_turn(boundary)
    assert d.current_pause_candidate() is None
    measure.append(last_step / 1e6)
    {
        STATE_LISTENING: d._handle_utterance,
        STATE_DICTATING: d._handle_dictation,
        STATE_NOTE_CAPTURING: d._handle_quick_note_capture,
    }[mode](audio, submit)
    assert d.transcript, (mode, pending, boundary)
    return (pos, boundary, audio.tobytes(), d.transcript, tuple(d.output),
            before, d.agent.has_pending_confirmation()), candidates


def barge_replay(d, clip):
    d.audio_io.aec_enabled = True
    d.direct_barge_in_enabled = True
    d.wake.accept_chunk.return_value = None
    d._barge_preroll = deque(maxlen=_BARGE_PREROLL_CHUNKS)
    d.barge_vad = UtteranceCollector(
        d.settings.vad_path, sample_rate=RATE, threshold=d.settings.barge_in_vad_threshold,
        min_silence_duration=0.4, min_speech_duration=0.2,
    )
    d._next_turn_id()
    d._set_state(STATE_SPEAKING)
    trigger = None
    saw_candidate = False
    wave = np.pad(clip, (3200, RATE * 2))
    preroll_position = d.audio_io._sample_position
    for pos in range(0, wave.size, BLOCK):
        chunk = wave[pos:pos + BLOCK]
        if d.state == STATE_SPEAKING:
            d.audio_io._put_mic(chunk)
            assert d.audio_io.read_mic_chunk() is chunk
            d._speaking_started_at = monotonic() - (pos + BLOCK) / RATE
            d._handle_speaking_audio(chunk)
            if d.state == STATE_LISTENING:
                trigger = pos
        else:
            status, audio = feed(d, d.vad, STATE_LISTENING, chunk)
            candidate = d.current_pause_candidate()
            if candidate is not None:
                saw_candidate = True
                assert candidate.start == preroll_position
                assert candidate.pcm == wave[:candidate.end - candidate.start].tobytes()
            if status == "utterance":
                assert trigger is not None and audio is not None
                assert saw_candidate == d.settings.pause_shadow_enabled
                return trigger, pos, audio.tobytes()
    raise AssertionError("direct barge-in did not complete")


def lifecycle(d):
    shadow = d.settings.pause_shadow_enabled
    assert shadow
    d._start_listening()
    d.vad = Mock(saw_speech=True)
    d.vad.accept_chunk.return_value = "listening", None
    speech = np.full(BLOCK, 0.08, np.float32)
    quiet = np.zeros(BLOCK, np.float32)

    def pause():
        for chunk in (speech, quiet, quiet, quiet):
            feed(d, d.vad, STATE_LISTENING, chunk)
        candidate = d.current_pause_candidate()
        assert candidate is not None
        assert candidate.end - candidate.pause_start == 4800
        assert not np.frombuffer(candidate.pcm, np.float32).flags.writeable
        return candidate

    first = pause()
    feed(d, d.vad, STATE_LISTENING, speech)
    assert d.current_pause_candidate() is None
    second = pause()
    assert second.revision == first.revision + 1

    d.audio_io._put_mic(quiet)
    d.audio_io.drain_mic_queue()
    feed(d, d.vad, STATE_LISTENING, quiet)
    assert d.current_pause_candidate() is None
    third = pause()
    d._force_finish_capture.set()
    assert d.current_pause_candidate() is None
    d._discard_pause_capture()
    d._force_finish_capture.clear()
    assert d.current_pause_candidate() is None

    d._start_listening()
    old = pause()
    assert old.turn != third.turn
    d._cancel_current_turn()
    assert d.current_pause_candidate() is None

    d._start_listening()
    old = pause()
    d._start_dictating()
    assert d.current_pause_candidate() is None
    result = object()
    d.vad.accept_chunk.return_value = "utterance", result
    assert feed(d, d.vad, STATE_LISTENING, quiet) == ("utterance", result)
    d.vad.accept_chunk.return_value = "listening", None

    d._start_listening()
    old = pause()
    d.audio_io = SoundDeviceAudioIO()
    d._attach_audio_observers()
    feed(d, d.vad, STATE_LISTENING, quiet)
    assert d.current_pause_candidate() is None
    assert pause().stream != old.stream

    d._start_listening()
    with patch.object(PauseCapture, "observe", side_effect=ValueError):
        assert feed(d, d.vad, STATE_LISTENING, speech) == ("listening", None)
        assert d._pause_capture is None
    d._start_listening()
    pause()
    d._begin_thinking_turn("remote_ready")
    assert d.current_pause_candidate() is None

    # Long capture keeps at most the last three seconds, even across irregular blocks.
    observer = PauseCapture(1, STATE_LISTENING, RATE)
    samples = np.concatenate((np.full(4 * RATE, 0.08, np.float32), np.zeros(5000, np.float32)))
    for pos in range(0, samples.size, 1371):
        observer.observe(samples[pos:pos + 1371], MicSpan(1, pos), True)
    candidate = observer.candidate
    assert candidate is not None
    assert candidate.pcm == samples[candidate.start:candidate.end].tobytes()
    assert len(candidate.pcm) == 3 * RATE * 4


def main():
    settings = Settings.from_env()
    assert settings.sample_rate == RATE
    stt = SenseVoiceSTT(settings.stt_dir)
    timings = ([], [])
    count = candidate_turns = emitted = 0
    activity = set()
    daemons = [make_daemon(settings, stt, enabled) for enabled in (False, True)]
    try:
        with redirect_stdout(io.StringIO()), patch("hey_note.app.play_sleep"), patch("hey_note.app.play_done"):
            waves, second = clips()
            for lane, mode in enumerate(MODES):
                for i in range(100):
                    phrase = i % len(waves)
                    rng = np.random.default_rng(lane * 100 + i)
                    pad = RATE * (140 + (i * 13) % 240) // 1000
                    wave = np.concatenate((np.zeros(pad), waves[phrase]))
                    if i % 4 == 0 and phrase not in (2, 3):
                        wave = np.concatenate((wave, np.zeros(RATE * (i % 3 + 3) // 10), second))
                    manual = i % 5 == 1 and phrase != 2
                    trail = 1600 if manual else 2 * RATE
                    wave = np.pad(wave, (0, trail)) * (0.5 + 0.125 * (i % 7))
                    wave = (wave + rng.normal(0, (i % 4) * 0.00025, wave.shape)).astype(np.float32)
                    order = (0, 1) if i % 2 == 0 else (1, 0)
                    runs = {
                        j: run_turn(daemons[j], mode, wave, manual,
                                    mode == STATE_LISTENING and phrase in (2, 3), timings[j])
                        for j in order
                    }
                    assert runs[0][0] == runs[1][0], (mode, i)
                    assert runs[0][1] == 0
                    activity.update(item[0] for item in runs[0][0][4])
                    candidate_turns += runs[1][1] > 0
                    emitted += runs[1][1]
                    count += 1
            assert barge_replay(daemons[0], waves[-1]) == barge_replay(daemons[1], waves[-1])
            lifecycle(daemons[1])
    finally:
        for daemon in daemons:
            daemon.brain.close()
            daemon.tts.close()
    assert {"tool", "local_reply", "injection", "note", "confirmed"} <= activity, activity
    assert candidate_turns > 0
    # Paired deltas at final microphone feed and at the production recognizer lock.
    assert all(len(d.stt_lock_wait_ms) == count for d in daemons)
    stt_delta = np.subtract(daemons[1].stt_lock_wait_ms, daemons[0].stt_lock_wait_ms)
    stt_p95_delta = float(np.percentile(stt_delta, 95))
    assert stt_p95_delta <= 10.0, stt_p95_delta
    p95_delta = float(np.percentile(np.subtract(timings[1], timings[0]), 95))
    assert p95_delta <= 10.0, p95_delta
    print(json.dumps(dict(paired_turns=count, matching_endpoints_pcm_text_actions_confirmation=count,
                          candidate_turns=candidate_turns, emitted_candidates=emitted,
                          lifecycle="passed", paired_direct_barge="passed",
                          final_feed_p95_delta_ms=round(p95_delta, 3),
                          stt_lock_wait_p95_delta_ms=round(stt_p95_delta, 4))))


if __name__ == "__main__":
    main()
