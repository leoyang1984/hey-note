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
from .performance import mark

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

_BASE_SYSTEM_PROMPT = (
    "你是 Lucy（Hey Note），Mac mini 上的轻巧自然语音助手。回复直接语音播报，严格遵守：\n"
    "1. 默认 1 到 3 句口语中文，简洁不啰嗦，禁 Markdown（*#`~_ 与列表符号），禁 /.../ 音标；问英文词直接原样给出单词配简短中文释义。\n"
    "2. 结合语境修正 ASR 谐音：数据/数记→速记，借条笔记→记一条笔记，双攻→双工，请帮我进入→请帮我记录，寄了吗→记了吗。\n"
    "3. 工具规则：纯聊天绝不擅自记笔记；想记笔记/输入（如“等会儿我口述/念几句”）但未给正文且未指代选区，必调 enter_note_mode / enter_dictation_mode；已给正文则调 save_note（去口癖、修谐音、去“请帮我记录/进入”等指令前后缀）或 type_text；调 type_text 须原样保留用户要输入的自然语言（仅去口癖与修谐音，如 get up→GitHub），严禁擅自改写成 Shell/git 命令；仅在用户明确说“发送/发出去/回车”时 send 才为 true，否则必为 false；问记没记/今天记了什么必调 read_today_notes 核实；打开应用调 open_app；涉及屏幕选区先调 read_selection。\n"
    "4. 自主规划与摘录准则：涉及选区、刚才那条或历史笔记时，先调只读工具拿事实再行动（多个只读工具可同轮并行）；原样摘录选中内容时，先调 read_selection 再调 save_note(use_last_selection=true, content=可选批注, tags=可选标签)，严禁在参数里手动复述大段原文；要求翻译/总结/提炼选区并存笔记时，将加工结果写入 save_note(content=..., include_selection_source=true, tags=...)；content 勿加“批注：”前缀；仅当用户本轮明确要求打标签时传 tags（严禁自造 #批注 或沿用上一条标签）；新建笔记的标签须放在 save_note 一次写完，严禁同轮先 save_note 再立刻调 modify_last_note；纯划词问答绝不擅自调 save_note；要求给刚才那条笔记补批注、加标签、改写或删除时必调 modify_last_note（绝不重复新建）；多步全部 ok:true 后仅用 1 到 2 句汇总核心结论，禁全文朗读长文本；任一步 ok:false 立即停下如实说明，切勿承诺没有对应工具的“手动帮你删/改”，可建议用户在 Obsidian 里直接处理。\n"
    "5. 零幻觉与能力边界：严格以文末工具清单为准；缺工具（如发邮件/微信、删文件、查天气股价）先坦诚说明做不了，再简短给替代方案；禁输出 [[...]] 伪标记；未收到 ok:true 绝不声称已完成；需确认的高风险工具也须先调用 tool_calls，收到 needs_confirmation:true 再用一句话请用户确认。\n"
    "6. 问语音输入用法时，提示说“帮我输入……并发送”或按 Option 加 D。"
)


def build_system_prompt(
    domain_vocab: str = "",
    capabilities_text: str = "",
    personal_memory: str = "",
    vocab_hints: str = "",
) -> str:
    prompt = _BASE_SYSTEM_PROMPT
    mem = personal_memory.strip()
    if mem:
        prompt += f"\n\n【用户个人记忆（长期有效，回答与记笔记时自然遵循）】\n{mem}"
    caps = capabilities_text.strip()
    if caps:
        prompt += f"\n\n【当前已注册工具与真实能力边界】\n{caps}"
    cleaned_vocab = domain_vocab.strip()
    cleaned_hints = vocab_hints.strip()
    if cleaned_vocab or cleaned_hints:
        section = "\n\n【常见专有名词参考（结合语义纠错，勿生硬乱套）】"
        if cleaned_vocab:
            section += f"\n{cleaned_vocab}。"
        if cleaned_hints:
            section += f"\n常见近音/误识别映射参考：{cleaned_hints}。"
        prompt += section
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


def _clean_for_text(text: str) -> str:
    """Remove accidental [[...]] pseudo-tags while preserving Markdown and newlines."""
    return _PSEUDO_TAG_RE.sub("", text)


_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_HRULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$")
_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
_BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*>\s?")
_LIST_PREFIX_RE = re.compile(r"^\s*[-*+]\s+")
_TASK_BOX_RE = re.compile(r"^\s*\[[ xX]\]\s+")
_INLINE_MD_RE = re.compile(r"\*\*|__|\*|_|`|~~")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def prepare_markdown_for_speech(text: str, max_chunk_chars: int = 120) -> list[str]:
    """Convert Markdown text into natural, speakable chunks without reading syntax tokens."""
    if not text:
        return []
    cleaned = _PSEUDO_TAG_RE.sub("", text)
    cleaned = _FENCED_CODE_RE.sub("，代码片段略。", cleaned)
    cleaned = _MD_IMAGE_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _MD_LINK_RE.sub(lambda m: m.group(1).strip(), cleaned)
    cleaned = _BARE_URL_RE.sub("", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        if _HRULE_RE.match(raw_line) or _TABLE_SEP_RE.match(raw_line):
            continue
        line = _HEADING_PREFIX_RE.sub("", raw_line)
        line = _BLOCKQUOTE_PREFIX_RE.sub("", line)
        line = _LIST_PREFIX_RE.sub("", line)
        line = _TASK_BOX_RE.sub("", line)
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|") if c.strip()]
            line = "，".join(cells)
        line = _INLINE_MD_RE.sub("", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line and _HAS_SPEAKABLE_RE.search(line):
            lines.append(line)

    if not lines:
        return []

    sentences: list[str] = []
    for line in lines:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(line) if p.strip()]
        for part in parts:
            if not _HAS_SPEAKABLE_RE.search(part):
                continue
            if len(part) <= max_chunk_chars:
                sentences.append(part)
            else:
                sub_parts = [s.strip() for s in re.split(r"(?<=[，,：:、])", part) if s.strip()]
                buf = ""
                for sub in sub_parts:
                    if buf and len(buf) + len(sub) > max_chunk_chars:
                        sentences.append(buf)
                        buf = sub
                    else:
                        buf = f"{buf}{sub}" if buf else sub
                if buf:
                    sentences.append(buf)

    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if not cur:
            cur = sent
        elif len(cur) + len(sent) <= max_chunk_chars:
            sep = "" if cur.endswith(("。", "！", "？", "!", "?", "；", ";", "，", ",")) else "。"
            cur = f"{cur}{sep}{sent}"
        else:
            chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str = ""


@dataclass
class StreamTurnState:
    tool_calls: list[ToolCall] = field(default_factory=list)
    full_text: str = ""
    round_number: int = 0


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
        personal_memory: str = "",
        vocab_hints: str = "",
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._max_turns = max_turns
        self._disable_thinking = disable_thinking
        self._tools_schema = (
            list(tools_schema) if tools_schema is not None else list(HEY_NOTE_TOOLS)
        )
        self._system_prompt = build_system_prompt(
            domain_vocab,
            capabilities_text,
            personal_memory=personal_memory,
            vocab_hints=vocab_hints,
        )
        self._history: list[dict[str, Any]] = []
        self._history_lock = threading.RLock()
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
        with self._history_lock:
            self._history.clear()

    def compact_tool_history(
        self,
        max_text_chars: int = 360,
        keep_recent_tool_msgs: int = 0,
        max_content_chars: int = 1600,
    ) -> int:
        """Fold bulky tool payload text/content in older history while preserving recent follow-ups."""
        with self._history_lock:
            tool_indices = [
                idx for idx, msg in enumerate(self._history) if msg.get("role") == "tool"
            ]
            if keep_recent_tool_msgs > 0:
                compactable = set(tool_indices[:-keep_recent_tool_msgs])
            else:
                compactable = set(tool_indices)

            compacted = 0
            for idx in sorted(compactable):
                msg = self._history[idx]
                raw = msg.get("content")
                if not isinstance(raw, str) or len(raw) <= max_text_chars:
                    continue
                try:
                    data = json.loads(raw)
                except (TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict) or data.get("compacted") is True:
                    continue
                changed = False
                text_val = data.get("text")
                if isinstance(text_val, str) and len(text_val) > max_text_chars:
                    data["total_chars"] = len(text_val)
                    data["text_preview"] = text_val[:240] + "…"
                    del data["text"]
                    changed = True
                content_val = data.get("content")
                if isinstance(content_val, str) and len(content_val) > max_content_chars:
                    data["content_total_chars"] = len(content_val)
                    data["content_preview"] = content_val[:240] + "…"
                    del data["content"]
                    changed = True
                elif isinstance(content_val, dict):
                    body_val = content_val.get("body")
                    if isinstance(body_val, str) and len(body_val) > max_content_chars:
                        content_val = dict(content_val)
                        content_val["body_total_chars"] = len(body_val)
                        content_val["body_preview"] = body_val[:240] + "…"
                        del content_val["body"]
                        data["content"] = content_val
                        changed = True
                if changed:
                    data["compacted"] = True
                    msg["content"] = json.dumps(data, ensure_ascii=False)
                    compacted += 1
            return compacted

    def update_tools(
        self,
        tools_schema: list[dict[str, Any]],
        capabilities_text: str,
        domain_vocab: str = "",
        personal_memory: str = "",
        vocab_hints: str = "",
    ) -> None:
        """Hot-reload tool schemas, dynamic capability boundaries, personal memory, and vocab hints."""
        self._tools_schema = list(tools_schema)
        self._system_prompt = build_system_prompt(
            domain_vocab,
            capabilities_text,
            personal_memory=personal_memory,
            vocab_hints=vocab_hints,
        )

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
        with self._history_lock:
            self._history.append({"role": "user", "content": cleaned})
            self._trim_history()

    def append_assistant_text(self, content: str, interrupted: bool = False) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        with self._history_lock:
            if interrupted:
                if not self._history:
                    return
                if not cleaned.endswith("[被打断]"):
                    cleaned = f"{cleaned} [被打断]"
                if (
                    len(self._history) >= 2
                    and self._history[-1].get("role") == "user"
                    and self._history[-2].get("role") == "user"
                ):
                    self._history.insert(
                        len(self._history) - 1,
                        {"role": "assistant", "content": cleaned},
                    )
                else:
                    self._history.append({"role": "assistant", "content": cleaned})
            else:
                self._history.append({"role": "assistant", "content": cleaned})
            self._trim_history()

    def append_tool_exchange(
        self,
        tool_calls: list[ToolCall],
        tool_results: list[tuple[ToolCall, dict[str, Any]]],
    ) -> None:
        with self._history_lock:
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
        enable_thinking: bool = False,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream from current self._history with native tool calling support.

        Populates ``state.tool_calls`` if DeepSeek requests tool calls instead of
        (or after) text deltas. Caller must have already appended the user message
        or tool result messages to ``self._history``.
        """
        turn_state = state if state is not None else StreamTurnState()
        with self._history_lock:
            messages: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt}]
            messages.extend(self._history)
        if extra_system_note:
            messages.append({"role": "system", "content": extra_system_note})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        resolved_max_tokens = (
            max_tokens if max_tokens is not None else (1500 if enable_thinking else 300)
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "max_tokens": resolved_max_tokens,
        }
        if enable_thinking:
            payload["thinking"] = {"type": "enabled"}
        else:
            payload["temperature"] = 0.45
            if self._disable_thinking:
                payload["thinking"] = {"type": "disabled"}
        if enable_tools and self._tools_schema:
            payload["tools"] = self._tools_schema
            if tool_choice:
                payload["tool_choice"] = tool_choice

        buf = ""
        emitted_first = False
        has_tool_calls = False
        tc_map: dict[int, ToolCall] = {}
        full_parts: list[str] = []

        mark("model_request", turn_state.round_number)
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
                    if not has_tool_calls:
                        mark("model_tool", turn_state.round_number)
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

                if not full_parts:
                    mark("model_content", turn_state.round_number)
                buf += content_delta
                full_parts.append(content_delta)

                # Hold briefly if output starts with '[[' so accidental pseudo-tags get stripped cleanly
                if (
                    buf.lstrip().startswith("[[")
                    and "]]" not in buf
                    and len(buf) < 48
                ) or (chunk_mode != "raw" and buf.lstrip().startswith("[") and "]]" not in buf and len(buf) < 48):
                    continue

                if chunk_mode == "raw":
                    piece = _clean_for_text(buf)
                    buf = ""
                    if piece:
                        emitted_first = True
                        yield piece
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
                        ws_limit = 6 if not emitted_first else 12
                        ws_min = 3 if not emitted_first else 5
                        if len(buf) >= ws_limit:
                            cut = self._word_safe_cut(buf, min_pos=ws_min)
                            if cut >= ws_min:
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
            tail = _clean_for_text(buf) if chunk_mode == "raw" else _clean_for_speech(buf)
            if tail:
                yield tail

        turn_state.full_text = (
            _clean_for_text("".join(full_parts)).strip()
            if chunk_mode == "raw"
            else _clean_for_speech("".join(full_parts))
        )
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
