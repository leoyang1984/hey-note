"""Reproduce direct barge-in with fixed Chinese clips and optionally measure speaker stop."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np

from replay_performance import Clock, fixture
from self_test import synthesize_16k_wav

from hey_note.app import STATE_LISTENING, STATE_SPEAKING, _BARGE_PREROLL_CHUNKS
from hey_note.audio_bridge import AECAudioBridge, find_audio_bridge_binary
from hey_note.config import Settings
from hey_note.stt import SenseVoiceSTT
from hey_note.wake_vad import UtteranceCollector

RATE = 16000
BLOCK = 1600
PROMPTS = (
    "紫色气球离开了地面",
    "海边的风吹动了旗子",
    "窗台上放着一盆绿萝",
    "小熊正在翻过木桥",
    "星星为什么会眨眼睛",
)
DELAYS_MS = (40, 200, 360, 490, 650, 910)


def collectors(settings):
    common = dict(
        vad_path=settings.vad_path,
        sample_rate=settings.sample_rate,
    )
    return (
        UtteranceCollector(**common, threshold=settings.vad_threshold,
                           min_silence_duration=settings.vad_min_silence_sec,
                           max_speech_duration=settings.max_utterance_seconds),
        UtteranceCollector(**common, threshold=settings.barge_in_vad_threshold,
                           min_silence_duration=0.4, min_speech_duration=0.2),
    )


def normal_transcript(stt, vad, audio):
    vad.reset()
    segment = None
    for start in range(0, audio.size, BLOCK):
        _, segment = vad.accept_chunk(audio[start : start + BLOCK])
        if segment is not None:
            break
    if segment is None:
        return ""
    return stt.transcribe(segment, RATE)[0]


def speech_clips():
    with TemporaryDirectory(prefix="heynote-scripted-speech-") as tmp:
        for i, phrase in enumerate(PROMPTS, 1):
            wave = synthesize_16k_wav(phrase, "Tingting", Path(tmp) / f"clip-{i}.wav")
            energy = np.max(np.abs(wave[: (wave.size // 160) * 160].reshape(-1, 160)), axis=1)
            onset = int(np.flatnonzero(energy >= np.max(energy) * .04)[0]) * 160
            yield i, phrase, wave[onset:]


def profile_first_words(settings, clips, preroll_chunks):
    d = fixture(Clock(), False, 0)
    d.settings = settings
    d.direct_barge_in_enabled = True
    d._barge_preroll = deque(maxlen=preroll_chunks)
    d.audio_io.aec_enabled = True
    d.wake.accept_chunk.return_value = None
    d.vad, d.barge_vad = collectors(settings)
    control_vad, _ = collectors(settings)
    stt = SenseVoiceSTT(stt_dir=settings.stt_dir, num_threads=4)
    results = []
    normal_accept = d.vad.accept_chunk
    onset_covered = False
    positions = {}
    onset = 0

    def record_feed(chunk, **kwargs):
        nonlocal onset_covered
        position = positions[id(chunk)]
        if position <= onset < position + len(chunk):
            onset_covered = True
        return normal_accept(chunk, **kwargs)

    d.vad.accept_chunk = record_feed
    try:
        for case, phrase, clip in clips:
            reference = normal_transcript(stt, control_vad, np.pad(clip, (RATE // 2, RATE)))
            for delay in DELAYS_MS:
                onset = RATE * delay // 1000
                audio = np.pad(clip, (onset, RATE))
                chunks = [audio[i:i+BLOCK] for i in range(0, audio.size, BLOCK)]
                positions = {id(c): i*BLOCK for i, c in enumerate(chunks)}
                onset_covered = False
                d.state = STATE_SPEAKING
                d._next_turn_id()
                d._barge_preroll.clear()
                d._barge_speech_streak = 0
                d.barge_vad.reset()
                speech = None
                trigger_sample = None
                for idx, chunk in enumerate(chunks):
                    if d._get_state() == STATE_SPEAKING:
                        # The same 100 ms capture clock as the native bridge.
                        d._speaking_started_at = time.monotonic() - (idx+1)/10
                        d._handle_speaking_audio(chunk)
                        if d._get_state() == STATE_LISTENING:
                            trigger_sample = (idx+1)*BLOCK
                    else:
                        _, speech = d.vad.accept_chunk(chunk)
                        if speech is not None:
                            break
                text = stt.transcribe(speech, RATE)[0] if speech is not None else ""
                prefix = phrase[:2]
                results.append(dict(case=case, onset_after_play_ms=delay, preroll_ms=preroll_chunks*100,
                                    triggered=trigger_sample is not None,
                                    recognize_completed=speech is not None,
                                    onset_chunk_delivered=onset_covered,
                                    baseline_head_matches=reference.startswith(prefix),
                                    head_matches=text.startswith(prefix),
                                    detect_ms=(trigger_sample-onset)/16 if trigger_sample else None))
    finally:
        d.brain.close()
        d.tts.close()
    return results


class Reference:
    """Raw reference microphone, with ADC time mapped onto Python monotonic time."""

    rate = 48000

    def __init__(self, device):
        import sounddevice as sd
        self.rows = []
        self.wave = np.exp(-2j*np.pi*1020*np.arange(480)/self.rate)
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate,
                                     blocksize=480, callback=self.on_input)

    def on_input(self, pcm, frames, stamp, status):
        now = time.monotonic()
        offset = float(stamp.inputBufferAdcTime - stamp.currentTime)
        level = abs(self.wave @ pcm[:, 0])*2/frames if frames == 480 else 0
        self.rows.append((now+offset, float(level), bool(status) or frames != 480, offset))

    def result(self, playback_start, cancel_time):
        rows = list(self.rows)
        quiet = [a for t,a,_,_ in rows if t < playback_start-.03]
        sustained = [a for t,a,_,_ in rows if cancel_time-.28 < t < cancel_time-.06]
        if not quiet or not sustained:
            return {"valid":False, "reason":"missing_reference_windows"}
        floor, signal = np.median(quiet), np.median(sustained)
        ratio = float(signal/max(floor,1e-8))
        levels = [max(3*floor, signal*fraction) for fraction in (.12, .20)]
        tails = [
            [t+.01 for t,a,_,_ in rows if t > cancel_time-.04 and a >= bound]
            for bound in levels
        ]
        if (ratio < 8 or any(bad for _,_,bad,_ in rows)
            or not all(tail and max(tail) < cancel_time+.30 for tail in tails)):
            return {"valid":False, "reason":"no_clean_stop", "reference_ratio":round(ratio,1)}
        return dict(valid=True, reference_ratio=round(ratio,1),
                    adc_offset_ms=round(float(np.median([r[3] for r in rows]))*1000,1),
                    stop_ms=round((max(tails[0])-cancel_time)*1000,1),
                    stop_at_20pct_ms=round((max(tails[1])-cancel_time)*1000,1))


def measure_acoustic_stop(settings, mic, repeats):
    d = fixture(Clock(), False, 0)
    d.settings = settings
    binary = find_audio_bridge_binary(settings.project_root)
    if binary is None:
        raise RuntimeError("HeyNoteAudioBridge binary required for acoustic measurement")
    bridge = AECAudioBridge(binary, settings.tts_sample_rate)
    d.audio_io = bridge
    issued = None
    native_send = bridge._send_cmd

    def trace_send(command, payload=b""):
        nonlocal issued
        if command == ord("S") and issued is None:
            issued = time.monotonic()
        return native_send(command, payload)

    bridge._send_cmd = trace_send
    tone = (.07*np.sin(2*np.pi*1020*np.arange(48000)/24000)*32767).astype("<i2").tobytes()
    output = []
    try:
        bridge.start()
        assert bridge.read_mic_chunk(timeout=2) is not None
        ref = Reference(mic)
        with ref.stream:
            for i in range(repeats):
                ref.rows.clear()
                time.sleep(.26)
                turn = d._next_turn_id()
                d.state = STATE_SPEAKING
                play = d._output_audio_io(turn)
                play.begin_tts_playback()
                start = time.monotonic()
                issued = None
                play.write_tts_pcm(tone)
                time.sleep(.69+i%4*.09)
                trigger = time.monotonic()
                d.trigger_interrupt_manual()
                time.sleep(.39)
                row = ref.result(start, trigger)
                row.update(trial=i+1, stop_command_ms=round((issued-trigger)*1000,2) if issued else None)
                output.append(row)
                bridge.drain_mic_queue()
    finally:
        bridge.close()
        d.brain.close()
        d.tts.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic-mic", type=int,
                        help="opt in to brief in-memory raw microphone capture during test tones")
    parser.add_argument("--acoustic-trials", type=int, default=15)
    parser.add_argument("--compare-preroll", action="store_true",
                        help="include the original 800 ms buffer as a control")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = Settings.from_env()
    if settings.sample_rate != RATE:
        parser.error("the replay requires 16 kHz microphone PCM")
    if args.acoustic_mic is not None and (
        settings.tts_sample_rate != 24000 or args.acoustic_trials < 1
    ):
        parser.error("the acoustic replay requires 24 kHz output and at least one trial")
    with redirect_stdout(io.StringIO()):
        clips = list(speech_clips())
        widths = (8, _BARGE_PREROLL_CHUNKS) if args.compare_preroll else (_BARGE_PREROLL_CHUNKS,)
        software = [row for width in widths for row in profile_first_words(settings, clips, width)]
        acoustic = (measure_acoustic_stop(settings, args.acoustic_mic, args.acoustic_trials)
                    if args.acoustic_mic is not None else [])
    report = {
        "software_method":"Fixed synthetic speech, real Silero VAD and SenseVoice, production SPEAKING handler, 100 ms PCM frames.",
        "acoustic_method":"Manual stop callback through real AEC bridge and default speaker. Raw reference, 10 ms carrier windows, above 12% steady level and 3x quiet floor.",
        "first_words":software,
        "acoustic_stop":acoustic,
    }
    data = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(data+"\n", encoding="utf-8")
    else:
        print(data)
    for width in widths:
        rows = [row for row in software if row["preroll_ms"] == width*100]
        print("Preroll ms", width*100, "first words",sum(t["head_matches"] for t in rows),"/",len(rows),
              "onset fed",sum(t["onset_chunk_delivered"] for t in rows))
    print("Valid acoustic stop trials",sum(t["valid"] for t in acoustic),"/",len(acoustic))


if __name__ == "__main__":
    main()
