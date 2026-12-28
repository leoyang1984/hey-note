"""Shadow endpoint suggestions from a D snapshot. Run by the offline replay only."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
import unicodedata

import numpy as np

from .turn_pause import MicSpan, PauseCandidate


@dataclass(frozen=True, slots=True)
class Advice:
    evidence: str  # complete, unfinished, or uncertain
    suggestion: str  # possible_end, wait, or default
    reason: str


# A pause after one of these endings leaves an argument or a clause outstanding.
_OPEN_END = re.compile(
    r"(?:因为|如果|然后|还有|或者|比如|比如说|包括|分别是|第一[个点项]?|第二[个点项]?|第三[个点项]?|"
    r"首先|其次|就是|就是说|也就是|也就是说|那么|所以|但是|不过|另外|以及|关于|"
    r"我想[要把问说]?|帮我把|帮我|给我|请问|告诉我|调到|设[置成]为?|改成|百分之|呃|嗯|那个)$"
)
_QUERY = re.compile(
    r"(?:(?:请问|告诉我)?(?:现在|今天|明天|后天)?(?:是)?"
    r"(?:几点(?:钟)?(?:了)?|几月几[日号]|几号|星期几|周几)|"
    r"[^，。！？；]{1,16}(?:是什么|是什么意思|怎么读|在哪里))"
)
_PROTECTED = re.compile(r"灯|亮度|色温|发送|发出去|确认|确定|删除|撤[回销]|取消|别|不要|开锁|执行")
_COMPLETED = re.compile(r".{1,16}(?:做完了|写完了|准备好了|结束了|完成了)")


def classify(text: str, *, mode: str, full_prefix: bool, confirmation_pending: bool) -> Advice:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", "", text).rstrip("。.!！?？,，、…")
    if not text:
        return Advice("uncertain", "default", "empty")
    guarded = confirmation_pending or bool(_PROTECTED.search(text))
    if _OPEN_END.search(text):
        return Advice("unfinished", "default" if confirmation_pending else "wait", "open_ending")
    if not full_prefix:
        return Advice("uncertain", "default", "partial_context")
    if guarded:
        return Advice("uncertain", "default", "protected")
    if _QUERY.fullmatch(text) or _COMPLETED.fullmatch(text):
        if mode == "LISTENING":
            return Advice("complete", "possible_end", "closed_phrase")
        return Advice("complete", "default", "preserve_capture_mode")
    return Advice("uncertain", "default", "no_clear_evidence")


def inspect_candidate(
    candidate: PauseCandidate,
    capture_origin: MicSpan,
    transcribe: Callable[[np.ndarray, int], tuple[str, int]],
    current: Callable[[], PauseCandidate | None],
    *,
    confirmation_pending: bool = False,
) -> Advice | None:
    """Decode only available PCM. Never return transcripts, audio or action callbacks."""
    if current() is not candidate:
        return None
    try:
        text, _ = transcribe(np.frombuffer(candidate.pcm, np.float32), candidate.sample_rate)
        advice = classify(
            text,
            mode=candidate.mode,
            full_prefix=(candidate.stream, candidate.start) == (capture_origin.stream, capture_origin.start),
            confirmation_pending=confirmation_pending,
        )
    except Exception:
        advice = Advice("uncertain", "default", "recognition_failed")
    return advice if current() is candidate else None


def should_hold_pause(
    text: str,
    *,
    mode: str = "LISTENING",
    confirmation_pending: bool = False,
) -> bool:
    """Return True only when an utterance clearly ends mid-clause or mid-hesitation."""
    advice = classify(
        text,
        mode=mode,
        full_prefix=True,
        confirmation_pending=confirmation_pending,
    )
    return advice.suggestion == "wait"
