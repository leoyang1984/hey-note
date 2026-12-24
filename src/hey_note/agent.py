"""Unified tool-calling conversation engine shared by live daemon and user-agent eval."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import itertools
import threading
import time
from typing import Any

from .llm import DeepSeekBrain, StreamTurnState, ToolCall, join_speech_chunks
from .tools import ToolExecutor

SpeakStreamFn = Callable[[Iterator[str], Callable[[], None] | None], tuple[str, bool]]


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
    """Orchestrates streaming LLM turns with real, verified local tool execution."""

    def __init__(
        self,
        brain: DeepSeekBrain,
        tool_executor: ToolExecutor,
        max_tool_rounds: int = 3,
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

        for _round in range(self._max_tool_rounds):
            if cancel_event.is_set():
                outcome.interrupted = True
                break

            state = StreamTurnState()
            gen = self._brain.stream_with_tools(
                cancel_event=cancel_event,
                chunk_mode=chunk_mode,
                enable_tools=True,
                state=state,
            )

            first_piece = next(gen, None)
            if outcome.llm_first_ms == 0:
                outcome.llm_first_ms = int((time.perf_counter() - turn_t0) * 1000)
                if on_first_llm_chunk is not None:
                    on_first_llm_chunk(outcome.llm_first_ms)

            # Plain text response (no tool call requested): stream straight to TTS!
            if first_piece is not None:
                stream = itertools.chain([first_piece], gen)
                spoken, interrupted = _deliver_stream(stream)
                outcome.spoken_text = spoken
                outcome.interrupted = interrupted
                self._brain.append_assistant_text(spoken, interrupted=interrupted)
                break

            # Exhausted generator cleanly: check for tool calls
            if not state.tool_calls:
                break

            results: list[tuple[ToolCall, dict[str, Any]]] = []
            for tc in state.tool_calls:
                res = self._tools.execute(tc.name, tc.arguments)
                results.append((tc, res))
                outcome.tool_events.append(
                    {"name": tc.name, "arguments": tc.arguments, "result": res}
                )
                if on_tool_event is not None:
                    try:
                        on_tool_event(tc.name, res)
                    except Exception:
                        pass

            self._brain.append_tool_exchange(state.tool_calls, results)

            # Verified fast short-circuits save an extra LLM round trip (~1.1s)
            if len(results) == 1:
                tc, res = results[0]
                if tc.name == "save_note" and res.get("ok") is True:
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
                if tc.name == "open_app" and res.get("ok") is True:
                    app_name = str(res.get("app", ""))
                    outcome.did_open_app = True
                    if play_cue_fn is not None:
                        play_cue_fn("app_opened")
                    self._brain.append_assistant_text(f"已为你打开 {app_name}。")
                    break
                if tc.name == "type_text" and res.get("ok") is True:
                    sent = bool(res.get("sent"))
                    if play_cue_fn is not None:
                        play_cue_fn("dictate_sent" if sent else "dictate_done")
                    self._brain.append_assistant_text(
                        "已经输入并发送了。" if sent else "已经输好了。"
                    )
                    break
                if tc.name == "enter_note_mode" and res.get("ok") is True:
                    prompt_text = "你说吧，我已经准备好记录。"
                    outcome.next_mode = "note"
                    if play_cue_fn is not None:
                        played, interrupted = play_cue_fn("note_ready")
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
                if tc.name == "enter_dictation_mode" and res.get("ok") is True:
                    prompt_text = "我已经准备好，请说出你要输入的内容。"
                    outcome.next_mode = "dictate"
                    if play_cue_fn is not None:
                        played, interrupted = play_cue_fn("dictate_ready")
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

        outcome.total_ms = int((time.perf_counter() - turn_t0) * 1000)
        return outcome
