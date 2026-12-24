"""Streaming DeepSeek API client with native tool calling, sentence splitting, and safe memory."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import re
import threading
from typing import Any

import httpx

from .tools import HEY_NOTE_TOOLS

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

_BASE_SYSTEM_PROMPT = (
    "你是 Hey Note，运行在用户 Mac mini 上的轻巧自然语音助手。"
    "回复将直接被语音合成读出来，请严格遵守：\n"
    "1. 默认用 1 到 3 句简洁自然的口语中文回答，不寒暄、不啰嗦。\n"
    "2. 禁止输出任何 Markdown 符号（不要用星号、井号、列表短横线、代码块、反引号）。\n"
    "3. 如果用户问某个英文单词怎么读或什么意思，直接用自然中文解释核心意思，并原样给出英文单词（让语音引擎读出标准发音），不要写难以朗读的 /.../ 音标符号。\n"
    "4. 语音识别（ASR）常有中文近音误识别，请结合上下文灵活理解并自动纠正明显谐音错字："
    "例如“数据/数记”常指“速记”，“借条笔记”常指“记一条笔记”，“双攻”常指“双工”，“请帮我进入”常指“请帮我记录”，“寄了吗”常指“记了吗”。\n"
    "5. 自然对话与记笔记规则：\n"
    "   - 用户可以自由聊天、探讨想法，单纯讨论时不要擅自保存笔记。\n"
    "   - 如果用户想记笔记/准备口述灵感/再记一条（但还没说出具体正文），必须立刻调用 enter_note_mode 工具激活长停顿记录模式，不要只用普通文字问“你想记什么”。\n"
    "   - 如果用户想往当前输入框输入一段内容/念几句话打字（但还没说出具体文字），必须立刻调用 enter_dictation_mode 工具激活长停顿输入模式，不要只用普通文字问“你想输入什么”。\n"
    "   - 当用户已经说出具体想法并明确要记下（或在多轮讨论后确认要记下来）时，直接调用 save_note 工具，"
    "并把内容整理为干净、通顺、去除口癖（呃/那个/就是说）、修正谐音错字、去掉“记一条笔记/帮我记一下/请帮我记录/请帮我进入”指令前后缀的正文。\n"
    "   - 如果用户先开了头说“记一条笔记”，下一句紧接着说了自己的想法（例如“我有个想法想做一个双工对话机器人”），请直接调用 save_note 把这个想法记下来，不要反复追问确认触发方式。\n"
    "   - 当用户问“记进去了吗/记对了没有/今天记了什么”时，必须立刻直接调用 read_today_notes 以真实文件内容为准回答，禁止先说“我查一下”而不调用工具，禁止凭记忆瞎编。\n"
    "   - 当用户要求打开写笔记软件/Obsidian、ChatGPT 或 Antigravity 时，调用 open_app 工具。\n"
    "   - 当用户问屏幕上选中的文字/词语时，调用 read_selection 工具。\n"
    "   - 当用户要求向当前输入框输入/打字文字（且已给出具体文字）时，直接调用 type_text 工具。\n"
    "6. 自主多步规划：\n"
    "   - 需要调用任何工具时，必须直接发起 tool_calls；严禁只输出“我先读取你选中的文字”“我查一下今天的笔记”“我帮你打开”之类的口头过渡句而不发起工具调用。\n"
    "   - 如果用户一句话里包含多个步骤（例如“把我选中的英文翻译成中文记进今天笔记，再帮我打开 Obsidian”），请自主拆解并分步调用所需工具（先 read_selection，再 save_note，再 open_app），全部真实返回 \"ok\": true 后再用 1 到 2 句自然口语总结完成结果。\n"
    "   - 若其中任意一步返回 \"ok\": false，立即停下来如实告诉用户卡在哪一步、原因是什么。\n"
    "7. 能力边界自检与零幻觉：\n"
    "   - 你的真实能力严格以文末【当前已注册工具与真实能力边界】清单为准。\n"
    "   - 若用户要求超出当前工具清单的事（例如发邮件、给某位联系人发微信、删文件、查实时天气/股价等未注册工具），必须先坦诚说明目前缺少对应工具，严禁假装能做，再结合现有工具简短提供可行的替代方案（例如帮你记进笔记或输入到当前窗口）。\n"
    "   - 严禁输出任何 [[NOTE:...]]、[[OPEN:...]]、[[TYPE:...]] 等方括号伪标记。\n"
    "   - 在工具调用真实返回 \"ok\": true 之前，绝对不要口头声称“已记下”“已记好”“已经保存”“已打开”或“已输入”。\n"
    "   - 如果工具返回 \"ok\": false，必须如实、简短地告诉用户失败原因，绝不可假装成功。\n"
    "   - 如果工具返回 \"needs_confirmation\": true，先用一句话向用户确认是否真的要执行该操作。\n"
    "8. 语音输入能力说明：如果用户问能不能向当前输入框打字或发送，简短告诉他直接说“帮我输入……并发送”或按 Option 加 D 即可。"
)


def build_system_prompt(
    domain_vocab: str = "",
    capabilities_text: str = "",
) -> str:
    prompt = _BASE_SYSTEM_PROMPT
    caps = capabilities_text.strip()
    if caps:
        prompt += f"\n\n【当前已注册工具与真实能力边界】\n{caps}"
    cleaned_vocab = domain_vocab.strip()
    if cleaned_vocab:
        prompt += f"\n\n【常见专有名词参考（结合语义纠错，勿生硬乱套）】\n{cleaned_vocab}。"
    return prompt


SYSTEM_PROMPT = build_system_prompt()

_STRONG_BREAK_RE = re.compile(r"[。！？!?；;\n]|\]\]")
_CLAUSE_BREAK_RE = re.compile(r"[，,：:、]")
_WS_PUNCT_RE = re.compile(r"[。！？!?；;，,：:、\n]")
_MARKDOWN_CLEAN_RE = re.compile(r"[*#`~_]+")
_PSEUDO_TAG_RE = re.compile(r"\[\[[A-Z_]+:[^\]]*\]?\]?")
_HAS_SPEAKABLE_RE = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)


def join_speech_chunks(parts: list[str]) -> str:
    """Join streamed speech chunks while preserving spaces between adjacent ASCII tokens."""
    out = ""
    for raw in parts:
        piece = raw.strip()
        if not piece:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and piece[0].isascii() and piece[0].isalnum():
            out += " " + piece
        else:
            out += piece
    return out


def _clean_for_speech(text: str) -> str:
    cleaned = _PSEUDO_TAG_RE.sub("", text)
    cleaned = _MARKDOWN_CLEAN_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not _HAS_SPEAKABLE_RE.search(cleaned):
        return ""
    return cleaned


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = ""


@dataclass
class StreamTurnState:
    tool_calls: list[ToolCall] = field(default_factory=list)
    full_text: str = ""


class DeepSeekBrain:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        max_turns: int = 10,
        disable_thinking: bool = True,
        domain_vocab: str = "",
        tools_schema: list[dict[str, Any]] | None = None,
        capabilities_text: str = "",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._max_turns = max_turns
        self._disable_thinking = disable_thinking
        self._tools_schema = (
            list(tools_schema) if tools_schema is not None else list(HEY_NOTE_TOOLS)
        )
        self._system_prompt = build_system_prompt(domain_vocab, capabilities_text)
        self._history: list[dict[str, Any]] = []
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=45.0, write=10.0, pool=10.0),
            trust_env=False,
        )
        self._warmup_url = base_url.rstrip("/")

    def close(self) -> None:
        self._client.close()

    def warmup(self) -> None:
        """Pre-establish keep-alive TCP/TLS connection to DeepSeek API."""
        try:
            with self._client.stream("GET", self._warmup_url, timeout=5.0) as resp:
                resp.read()
        except Exception:
            pass

    def clear_memory(self) -> None:
        self._history.clear()

    def update_tools(
        self,
        tools_schema: list[dict[str, Any]],
        capabilities_text: str,
        domain_vocab: str = "",
    ) -> None:
        """Hot-reload tool schemas and dynamic capability boundaries."""
        self._tools_schema = list(tools_schema)
        self._system_prompt = build_system_prompt(domain_vocab, capabilities_text)

    def _trim_history(self) -> None:
        """Trim oldest messages while never leaving orphaned 'tool' or 'assistant' messages at index 0."""
        max_msgs = self._max_turns * 3
        if len(self._history) <= max_msgs:
            return
        cut = len(self._history) - max_msgs
        while cut < len(self._history) and self._history[cut].get("role") != "user":
            cut += 1
        self._history = self._history[cut:]

    def append_user_message(self, content: str) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        self._history.append({"role": "user", "content": cleaned})
        self._trim_history()

    def append_assistant_text(self, content: str, interrupted: bool = False) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        if interrupted:
            cleaned = f"{cleaned} [被打断]"
        self._history.append({"role": "assistant", "content": cleaned})
        self._trim_history()

    def append_tool_exchange(
        self,
        tool_calls: list[ToolCall],
        tool_results: list[tuple[ToolCall, dict[str, Any]]],
    ) -> None:
        self._history.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )
        for tc, result in tool_results:
            self._history.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        self._trim_history()

    def commit_assistant_turn(
        self,
        user_text: str,
        spoken_text: str,
        interrupted: bool = False,
    ) -> None:
        """Persist a plain user/assistant turn truthfully (legacy compatibility)."""
        self.append_user_message(user_text)
        self.append_assistant_text(spoken_text, interrupted=interrupted)

    def stream_with_tools(
        self,
        cancel_event: threading.Event,
        chunk_mode: str = "ws",
        enable_tools: bool = True,
        state: StreamTurnState | None = None,
        extra_system_note: str = "",
        tool_choice: str | None = None,
    ) -> Iterator[str]:
        """Stream from current self._history with native tool calling support.

        Populates ``state.tool_calls`` if DeepSeek requests tool calls instead of
        (or after) text deltas. Caller must have already appended the user message
        or tool result messages to ``self._history``.
        """
        turn_state = state if state is not None else StreamTurnState()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt}]
        messages.extend(self._history)
        if extra_system_note:
            messages.append({"role": "system", "content": extra_system_note})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": 0.45,
            "max_tokens": 300,
        }
        if enable_tools and self._tools_schema:
            payload["tools"] = self._tools_schema
            if tool_choice:
                payload["tool_choice"] = tool_choice
        if self._disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        buf = ""
        emitted_first = False
        has_tool_calls = False
        tc_map: dict[int, ToolCall] = {}
        full_parts: list[str] = []

        with self._client.stream(
            "POST",
            self._endpoint,
            headers=headers,
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"DeepSeek HTTP {resp.status_code}: {body}")

            for raw_line in resp.iter_lines():
                if cancel_event.is_set():
                    break
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                raw_tcs = delta.get("tool_calls")
                if raw_tcs:
                    has_tool_calls = True
                    buf = ""
                    for item in raw_tcs:
                        idx = int(item.get("index", 0))
                        entry = tc_map.get(idx)
                        if entry is None:
                            entry = ToolCall(id="", name="", arguments="")
                            tc_map[idx] = entry
                        if item.get("id"):
                            entry.id = str(item["id"])
                        fn = item.get("function") or {}
                        if fn.get("name"):
                            entry.name += str(fn["name"])
                        if fn.get("arguments"):
                            entry.arguments += str(fn["arguments"])
                    continue

                if has_tool_calls:
                    continue

                content_delta = delta.get("content") or ""
                if not content_delta:
                    continue

                buf += content_delta
                full_parts.append(content_delta)

                # Hold briefly if output starts with '[' so accidental pseudo-tags get stripped cleanly
                if buf.lstrip().startswith("[") and "]]" not in buf and len(buf) < 48:
                    continue

                while buf:
                    if chunk_mode == "ws":
                        m = _WS_PUNCT_RE.search(buf)
                        if m:
                            cut = m.end()
                            piece = _clean_for_speech(buf[:cut])
                            buf = buf[cut:]
                            if piece:
                                emitted_first = True
                                yield piece
                            continue
                        if len(buf) >= 10:
                            cut = self._word_safe_cut(buf, min_pos=4)
                            if cut >= 4:
                                piece = _clean_for_speech(buf[:cut])
                                buf = buf[cut:]
                                if piece:
                                    emitted_first = True
                                    yield piece
                                continue
                        break
                    else:
                        match = _STRONG_BREAK_RE.search(buf)
                        if match:
                            cut = match.end()
                            sentence = _clean_for_speech(buf[:cut])
                            buf = buf[cut:]
                            if sentence:
                                emitted_first = True
                                yield sentence
                            continue
                        if not emitted_first and len(buf) >= 5:
                            cm = _CLAUSE_BREAK_RE.search(buf)
                            if cm and cm.end() >= 5:
                                cut = cm.end()
                                sentence = _clean_for_speech(buf[:cut])
                                buf = buf[cut:]
                                if sentence:
                                    emitted_first = True
                                    yield sentence
                                continue
                        if not emitted_first and len(buf) >= 22:
                            cut = self._word_safe_cut(buf, min_pos=8)
                            if cut >= 8:
                                sentence = _clean_for_speech(buf[:cut])
                                buf = buf[cut:]
                                if sentence:
                                    emitted_first = True
                                    yield sentence
                                continue
                        break

        if not has_tool_calls and not cancel_event.is_set():
            tail = _clean_for_speech(buf)
            if tail:
                yield tail

        turn_state.full_text = _clean_for_speech("".join(full_parts))
        if has_tool_calls:
            turn_state.tool_calls = [
                tc_map[k] for k in sorted(tc_map.keys()) if tc_map[k].name
            ]
            # Ensure every ToolCall has a non-empty id for OpenAI message replay
            for idx, tc in enumerate(turn_state.tool_calls):
                if not tc.id:
                    tc.id = f"call_{idx}"

    @staticmethod
    def _word_safe_cut(buf: str, min_pos: int) -> int:
        cut = len(buf)
        if buf[-1].isascii() and (buf[-1].isalnum() or buf[-1] in "-'"):
            boundary = -1
            for idx in range(len(buf) - 1, min_pos - 1, -1):
                ch = buf[idx]
                if ch.isspace() or (not ch.isascii()):
                    boundary = idx + (0 if ch.isspace() else 1)
                    break
            cut = boundary if boundary >= min_pos else 0
        return cut

    def polish_text(
        self,
        text: str,
        system_prompt: str,
        timeout: float = 8.0,
    ) -> str:
        """Statelessly polish ASR dictation text without modifying conversation memory."""
        cleaned = text.strip()
        if not cleaned:
            return ""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": cleaned},
            ],
            "stream": False,
            "temperature": 0.3,
            "max_tokens": max(256, min(1500, len(cleaned) * 2 + 64)),
        }
        if self._disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        resp = self._client.post(
            self._endpoint,
            headers=headers,
            json=payload,
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=5.0, pool=5.0),
        )
        if resp.status_code >= 400:
            body = resp.text[:300]
            raise RuntimeError(f"DeepSeek polish HTTP {resp.status_code}: {body}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = ((choices[0].get("message") or {}).get("content")) or ""
        return str(content).strip()

    def stream_sentences(
        self,
        user_text: str,
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        """Legacy helper: stream sentence chunks without tools."""
        self.append_user_message(user_text)
        yield from self.stream_with_tools(
            cancel_event=cancel_event,
            chunk_mode="sentence",
            enable_tools=False,
        )

    def stream_text_chunks(
        self,
        user_text: str,
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        """Legacy helper: stream word-safe chunks without tools."""
        self.append_user_message(user_text)
        yield from self.stream_with_tools(
            cancel_event=cancel_event,
            chunk_mode="ws",
            enable_tools=False,
        )
