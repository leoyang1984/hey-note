"""Autonomous multi-step tool-planning conversation engine for hey-note."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import itertools
import re
import threading
import time
from typing import Any

from .llm import DeepSeekBrain, StreamTurnState, ToolCall, join_speech_chunks
from .tools import ToolRegistry

SpeakStreamFn = Callable[[Iterator[str], Callable[[], None] | None], tuple[str, bool]]

_MULTISTEP_CONNECTOR_RE = re.compile(
    r"(?:然后再|再帮我|再顺手|再顺便|顺手|顺便|并且|同时|接着|以及|然后|之后|再打开|再记|再存|再输|再查|再翻)"
)
_NARRATION_ONLY_RE = re.compile(
    r"^(?:好的?[，,。\s]*)?我(?:先|来|这就|马上|现在就?)(?:去)?(?:帮?你)?(?:读取|查一下|查看|查|看看|看|读一下|读|打开|记下|保存|写进|输入)"
)


def _looks_multistep(user_text: str) -> bool:
    return bool(_MULTISTEP_CONNECTOR_RE.search(user_text))


@dataclass
class TurnOutcome:
    spoken_text: str = ""
    interrupted: bool = False
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    llm_first_ms: int = 0
    total_ms: int = 0
    did_open_app: bool = False
    next_mode: str = ""  # "" | "note" | "dictate"


class ConversationEngine:
    """Orchestrates multi-step autonomous tool planning with verified execution and fast cues."""

    def __init__(
        self,
        brain: DeepSeekBrain,
        tool_executor: ToolRegistry,
        max_tool_rounds: int = 5,
    ) -> None:
        self._brain = brain
        self._tools = tool_executor
        self._max_tool_rounds = max_tool_rounds

    def handle_turn(
        self,
        user_text: str,
        cancel_event: threading.Event,
        chunk_mode: str = "ws",
        speak_stream_fn: SpeakStreamFn | None = None,
        on_tool_event: Callable[[str, dict[str, Any]], None] | None = None,
        on_before_speak: Callable[[], bool] | None = None,
        on_first_llm_chunk: Callable[[int], None] | None = None,
        play_cue_fn: Callable[[str], tuple[bool, bool]] | None = None,
    ) -> TurnOutcome:
        turn_t0 = time.perf_counter()
        outcome = TurnOutcome()
        self._brain.append_user_message(user_text)
        multistep_hint = _looks_multistep(user_text)

        def _deliver_stream(stream: Iterator[str]) -> tuple[str, bool]:
            if on_before_speak is not None and not on_before_speak():
                return "", True
            if speak_stream_fn is not None:
                return speak_stream_fn(stream, None)
            parts: list[str] = []
            for piece in stream:
                if cancel_event.is_set():
                    return join_speech_chunks(parts), True
                parts.append(piece)
            return join_speech_chunks(parts), False

        did_nudge_tool = False
        for round_idx in range(self._max_tool_rounds):
            if cancel_event.is_set():
                outcome.interrupted = True
                break

            state = StreamTurnState()
            gen = self._brain.stream_with_tools(
                cancel_event=cancel_event,
                chunk_mode=chunk_mode,
                enable_tools=True,
                state=state,
                extra_system_note=(
                    "请立刻直接发起所需工具的 tool_calls，不要输出“我先读取/我先查一下”等口头过渡句。"
                    if did_nudge_tool
                    else ""
                ),
                tool_choice="required" if did_nudge_tool else None,
            )

            first_piece = next(gen, None)
            if outcome.llm_first_ms == 0:
                outcome.llm_first_ms = int((time.perf_counter() - turn_t0) * 1000)
                if on_first_llm_chunk is not None:
                    on_first_llm_chunk(outcome.llm_first_ms)

            # Plain text response (planning complete or pure conversation)
            if first_piece is not None:
                # Guard against LLM narrating an intent ("我先读取...") without invoking a tool
                if (
                    not outcome.tool_events
                    and not did_nudge_tool
                    and _NARRATION_ONLY_RE.match(first_piece.strip())
                ):
                    for _ in gen:
                        if cancel_event.is_set():
                            break
                    if not state.tool_calls and len(state.full_text) <= 32:
                        did_nudge_tool = True
                        continue
                    stream = iter([state.full_text]) if state.full_text else iter(())
                else:
                    stream = itertools.chain([first_piece], gen)
                spoken, interrupted = _deliver_stream(stream)
                outcome.spoken_text = spoken
                outcome.interrupted = interrupted
                self._brain.append_assistant_text(spoken, interrupted=interrupted)
                break

            if not state.tool_calls:
                break

            results: list[tuple[ToolCall, dict[str, Any]]] = []
            for tc in state.tool_calls:
                res = self._tools.execute(tc.name, tc.arguments)
                results.append((tc, res))
                outcome.tool_events.append(
                    {"name": tc.name, "arguments": tc.arguments, "result": res}
                )
                if tc.name == "open_app" and res.get("ok") is True:
                    outcome.did_open_app = True
                if on_tool_event is not None:
                    try:
                        on_tool_event(tc.name, res)
                    except Exception:
                        pass

            self._brain.append_tool_exchange(state.tool_calls, results)

            # Task-mode hand-offs always return immediately into dedicated calm capture mode
            if len(results) == 1:
                tc, res = results[0]
                spec = self._tools.get(tc.name)
                if res.get("ok") is True and spec is not None and spec.next_mode_on_success:
                    outcome.next_mode = spec.next_mode_on_success
                    prompt_text = (
                        "你说吧，我已经准备好记录。"
                        if spec.next_mode_on_success == "note"
                        else "我已经准备好，请说出你要输入的内容。"
                    )
                    if play_cue_fn is not None and spec.cue_on_success:
                        played, interrupted = play_cue_fn(spec.cue_on_success)
                        if played:
                            outcome.spoken_text = prompt_text
                            outcome.interrupted = interrupted
                            self._brain.append_assistant_text(prompt_text, interrupted=interrupted)
                            break
                    spoken, interrupted = _deliver_stream(iter([prompt_text]))
                    outcome.spoken_text = spoken or prompt_text
                    outcome.interrupted = interrupted
                    self._brain.append_assistant_text(outcome.spoken_text, interrupted=interrupted)
                    break

            # Verified single-step short-circuit ONLY on non-multistep round 0 requests
            # (saves ~1.1s extra LLM round trip while allowing full multi-step autonomous chains!)
            if round_idx == 0 and len(results) == 1 and not multistep_hint:
                tc, res = results[0]
                if res.get("ok") is True:
                    if tc.name == "save_note":
                        confirm = "已经整理好，记进今天的笔记了。"
                        if play_cue_fn is not None:
                            played, interrupted = play_cue_fn("note_saved")
                            if played:
                                outcome.spoken_text = confirm
                                outcome.interrupted = interrupted
                                self._brain.append_assistant_text(confirm, interrupted=interrupted)
                                break
                        spoken, interrupted = _deliver_stream(iter([confirm]))
                        outcome.spoken_text = spoken
                        outcome.interrupted = interrupted
                        self._brain.append_assistant_text(spoken, interrupted=interrupted)
                        break
                    if tc.name == "open_app":
                        app_name = str(res.get("app", ""))
                        if play_cue_fn is not None:
                            play_cue_fn("app_opened")
                        self._brain.append_assistant_text(f"已为你打开 {app_name}。")
                        break
                    if tc.name == "open_url":
                        if play_cue_fn is not None:
                            play_cue_fn("app_opened")
                        self._brain.append_assistant_text("已为你打开网页。")
                        break
                    if tc.name == "type_text":
                        sent = bool(res.get("sent"))
                        if play_cue_fn is not None:
                            play_cue_fn("dictate_sent" if sent else "dictate_done")
                        self._brain.append_assistant_text(
                            "已经输入并发送了。" if sent else "已经输好了。"
                        )
                        break
                    if tc.name == "press_send":
                        if play_cue_fn is not None:
                            play_cue_fn("dictate_sent")
                        self._brain.append_assistant_text("已经输入并发送了。")
                        break

        outcome.total_ms = int((time.perf_counter() - turn_t0) * 1000)
        return outcome
