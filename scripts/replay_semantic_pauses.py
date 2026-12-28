"""Label a scripted pause, score only the audio available then, and compare with D."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from replay_pauses import BLOCK, RATE, barge_replay, feed, make_daemon, start
from self_test import synthesize_16k_wav
from hey_note.app import STATE_DICTATING, STATE_LISTENING, STATE_NOTE_CAPTURING
from hey_note.config import Settings
from hey_note.semantic_pause import classify, inspect_candidate
from hey_note.stt import SenseVoiceSTT
from hey_note.turn_pause import MicSpan, PauseCandidate


@dataclass(frozen=True)
class Case:
    prefix: str
    rest: str = ""
    mode: str = STATE_LISTENING
    pending: bool = False


# rest is ground truth for scoring only. The advisor receives neither phrase nor labels.
CASES = (
    Case("现在几点了"), Case("现在几点了", "我还想问今天几号"),
    Case("今天星期几"), Case("明天是几号"), Case("后天是星期几"),
    Case("这个词是什么意思"), Case("这个词是什么意思", "还有它怎么读"),
    Case("那本书在哪里"), Case("为什么月亮会发光"), Case("这个我也不知道"),
    Case("我想把", "会议放到明天"), Case("我之所以犹豫是因为", "明天可能下雨"),
    Case("周末可以去公园或者", "去河边散步"), Case("需要准备的材料包括", "纸和胶带"),
    Case("如果明天下雨", "我们就在家看书"), Case("还有", "下一件事"),
    Case("打开吸顶灯"), Case("打开吸顶灯", "不对先别开了"),
    Case("把亮度调到百分之", "三十"), Case("把灯调到五十", "不对改成三十"),
    Case("确认", pending=True), Case("确认", "等等先取消", pending=True),
    Case("把文件发送出去"), Case("不要删除文件"),
    Case("会议已经结束了", mode=STATE_DICTATING),
    Case("会议已经结束了", "大家可以回家了", STATE_DICTATING),
    Case("收件人的地址是", "东街三号", STATE_DICTATING),
    Case("订单金额是百分之", "五", STATE_DICTATING),
    Case("这是一个比较长的例子我还想再补充一句现在几点了", mode=STATE_LISTENING),
    Case("第一项任务完成了", mode=STATE_NOTE_CAPTURING),
    Case("下一步我想", "看看天气", STATE_NOTE_CAPTURING),
    Case("有两个原因第一点", "预算还没定", STATE_NOTE_CAPTURING),
)


def synthesize(tmp):
    clips = {}
    for phrase in dict.fromkeys(p for case in CASES for p in (case.prefix, case.rest) if p):
        wav = synthesize_16k_wav(phrase, "Tingting", tmp / f"clip-{len(clips)}.wav")
        if not wav.size or not np.any(wav):
            raise RuntimeError("No local Tingting speech available for the replay")
        active = np.flatnonzero(np.abs(wav) >= np.max(np.abs(wav)) * 0.02)
        clips[phrase] = wav[max(0, active[0] - 160):active[-1] + 161]
    return clips


def capture(d, mode, wave, inspect=None):
    begin, vad = start(d, mode)
    begin()
    origin = MicSpan(d.audio_io._stream_version, d.audio_io._sample_position)
    last = None
    observations = []
    for pos in range(0, wave.size, BLOCK):
        status, audio = feed(d, vad, mode, wave[pos:pos + BLOCK])
        candidate = d.current_pause_candidate()
        if inspect and candidate is not None and candidate is not last:
            advice = inspect(candidate, origin, d.current_pause_candidate)
            assert advice is not None
            observations.append((candidate.end - origin.start, advice))
        last = candidate
        if status == "utterance":
            return pos, audio.tobytes(), observations
    raise AssertionError("expected a final Silero segment")


def safeguards():
    kw = dict(mode=STATE_LISTENING, confirmation_pending=False)
    assert classify("现在几点了", full_prefix=False, **kw).suggestion == "default"
    assert classify("现在几点了", mode=STATE_LISTENING, full_prefix=True,
                    confirmation_pending=True).suggestion == "default"
    snap = PauseCandidate(1, STATE_LISTENING, 1, 1, 0, 1600, 0, RATE, bytes(6400))
    origin = MicSpan(1, 0)
    def failed(*args):
        raise ValueError("offline failure")
    assert inspect_candidate(snap, origin, failed, lambda: snap).reason == "recognition_failed"
    def late(*args):
        return "现在几点了", 1
    checks = iter((snap, None))
    assert inspect_candidate(snap, origin, late, lambda: next(checks)) is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="save counts and anonymized decisions as JSON")
    args = parser.parse_args()
    safeguards()
    settings = Settings.from_env()
    assert settings.sample_rate == RATE
    stt = SenseVoiceSTT(settings.stt_dir)
    d = make_daemon(settings, stt, True)
    counts = defaultdict(Counter)
    advice_counts = defaultdict(Counter)
    by_mode = defaultdict(Counter)
    early_end_examples = set()
    records = []
    correct_pairs = before_resume = 0
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        try:
            clips = synthesize(Path(tmp))
            for case_id, case in enumerate(CASES, 1):
                for variant, gap_ms in enumerate((500, 900)):
                    gap = RATE * gap_ms // 1000
                    prefix = np.pad(clips[case.prefix], (3200, 0))
                    boundary = len(prefix)
                    suffix = clips[case.rest] if case.rest else np.empty(0)
                    wave = np.concatenate((prefix, np.zeros(gap), suffix, np.zeros(2 * RATE)))
                    # Identical audio up to the marked pause for each matched prefix pair.
                    rng = np.random.default_rng(variant)
                    wave = (wave * (0.8 if variant else 1) +
                            rng.normal(0, 0.0007 if variant else 0, wave.size)).astype(np.float32)
                    def inspect(candidate, origin, current):
                        return inspect_candidate(candidate, origin, stt.transcribe, current,
                                                 confirmation_pending=case.pending)
                    control = capture(d, case.mode, wave)
                    pos, pcm, observations = capture(d, case.mode, wave, inspect)
                    assert (pos, pcm) == control[:2]
                    correct_pairs += 1
                    label = "mid" if case.rest else "end"
                    if case.rest and pos + BLOCK <= boundary + gap:
                        before_resume += 1
                    # Evaluate the first suggestion available inside the annotated gap.
                    # Allow final cases the identical observation window as their mid cases.
                    advice = next((a for sample, a in observations
                                   if boundary <= sample <= boundary + gap), None)
                    evidence = advice.evidence if advice else "no_candidate"
                    decision = advice.suggestion if advice else "no_candidate"
                    records.append(dict(case_id=case_id, gap_ms=gap_ms, mode=case.mode, label=label,
                                        evidence=evidence, suggestion=decision,
                                        reason=advice.reason if advice else "no_candidate"))
                    counts[label][evidence] += 1
                    advice_counts[label][decision] += 1
                    by_mode[case.mode][label + "/" + decision] += 1
                    if case.rest and decision == "possible_end":
                        early_end_examples.add(case_id)
                    if case.pending or case.mode != STATE_LISTENING:
                        assert decision != "possible_end"
            clip = clips["这个词是什么意思"]
            control = barge_replay(d, clip)
            origin = MicSpan(d.audio_io._stream_version, d.audio_io._sample_position)
            accept = d._accept_capture_audio
            revisions = set()

            def observe_barge(*args, **kwargs):
                status = accept(*args, **kwargs)
                snap = d.current_pause_candidate()
                if snap is not None and snap.revision not in revisions:
                    advice = inspect_candidate(snap, origin, stt.transcribe, d.current_pause_candidate)
                    assert advice is not None
                    revisions.add(snap.revision)
                return status

            with patch.object(d, "_accept_capture_audio", new=observe_barge):
                assert barge_replay(d, clip) == control
            assert revisions
        finally:
            d.brain.close()
            d.tts.close()
    summary = dict(paired_replays=correct_pairs, labeled_cases=len(CASES),
                          evidence=counts, recommendations=advice_counts, by_mode=by_mode,
                          mid_possible_end_case_ids=sorted(early_end_examples),
                          baseline_end_before_resume=before_resume)
    print(json.dumps(summary, indent=2))
    if args.report:
        args.report.write_text(json.dumps(dict(summary=summary, trials=records), indent=2) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
