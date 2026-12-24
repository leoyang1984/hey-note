"""Streaming DeepSeek API client with sentence splitting and interrupted-turn memory."""

from __future__ import annotations

from collections.abc import Iterator
import json
import re
import threading

import httpx

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = (
    "你是 Hey Note，运行在用户 Mac mini 上的轻巧语音助手。"
    "回复将直接被语音合成读出来，请严格遵守："
    "1. 默认用 1 到 3 句简洁自然的口语中文回答，不寒暄、不啰嗦。"
    "2. 禁止输出任何 Markdown 符号（不要用星号、井号、列表短横线、代码块、反引号）。"
    "3. 如果用户问某个英文单词怎么读或什么意思，直接用自然中文解释核心意思，并原样给出英文单词（让语音引擎读出标准发音），不要写难以朗读的音标符号。"
    "4. 你本身具备四项本地能力："
    "第一，打开 Obsidian、ChatGPT、Antigravity 这三个应用（即使语音识别把名字拼错了，比如 opidia、opidian、C点儿就是 Obsidian，anti gravity 就是 Antigravity），此时请只输出对应的标记，不要加任何其他文字：[[OPEN:Obsidian]] 或 [[OPEN:ChatGPT]] 或 [[OPEN:Antigravity]]，除非输出该标记，否则不要声称已打开应用。"
    "第二，向当前输入框语音输入文字并发送：如果用户问你能不能输入或发送，直接简短告诉他可以，让他说“帮我输入……并发送”“语音输入”或按 Option 加 D 即可。"
    "第三，划词即问：如果用户问能不能解释或翻译屏幕上选中的文字，告诉他选中文本后说“解释一下我选中的”或“我选中的这个词怎么读”即可。"
    "第四，一句话速记进 Obsidian：告诉他说“速记……”或“记一条笔记……”就会自动带时间戳写入笔记文件。"
)

_STRONG_BREAK_RE = re.compile(r"[。！？!?；;\n]|\]\]")
_CLAUSE_BREAK_RE = re.compile(r"[，,：:、]")
_MARKDOWN_CLEAN_RE = re.compile(r"[*#`~_]+")
_HAS_SPEAKABLE_RE = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)


def _clean_for_speech(text: str) -> str:
    cleaned = _MARKDOWN_CLEAN_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not _HAS_SPEAKABLE_RE.search(cleaned):
        return ""
    return cleaned


class DeepSeekBrain:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        max_turns: int = 8,
        disable_thinking: bool = True,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._max_turns = max_turns
        self._disable_thinking = disable_thinking
        self._history: list[dict[str, str]] = []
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

    def commit_assistant_turn(
        self,
        user_text: str,
        spoken_text: str,
        interrupted: bool = False,
    ) -> None:
        """Persist only what was actually spoken so memory stays truthful after barge-in."""
        user_clean = user_text.strip()
        assistant_clean = spoken_text.strip()
        if not user_clean:
            return
        self._history.append({"role": "user", "content": user_clean})
        if assistant_clean:
            if interrupted:
                assistant_clean = f"{assistant_clean} [被打断]"
            self._history.append({"role": "assistant", "content": assistant_clean})
        max_msgs = self._max_turns * 2
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]

    def stream_sentences(
        self,
        user_text: str,
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_text.strip()})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": 0.6,
            "max_tokens": 200,
        }
        if self._disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        buf = ""
        emitted_first = False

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
                    return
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
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue

                buf += delta
                while True:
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
                    if (
                        not emitted_first
                        and len(buf) >= 22
                        and not buf.lstrip().startswith("[")
                    ):
                        cut = len(buf)
                        # Avoid splitting in the middle of an ASCII word (e.g. "you-bik-wi-tus")
                        if buf[-1].isascii() and (buf[-1].isalnum() or buf[-1] in "-'"):
                            boundary = -1
                            for idx in range(len(buf) - 1, 7, -1):
                                ch = buf[idx]
                                if ch.isspace() or (not ch.isascii()):
                                    boundary = idx + (0 if ch.isspace() else 1)
                                    break
                            cut = boundary if boundary >= 8 else 0
                        if cut >= 8:
                            sentence = _clean_for_speech(buf[:cut])
                            buf = buf[cut:]
                            if sentence:
                                emitted_first = True
                                yield sentence
                            continue
                    break

        if not cancel_event.is_set():
            tail = _clean_for_speech(buf)
            if tail:
                yield tail

    def stream_text_chunks(
        self,
        user_text: str,
        cancel_event: threading.Event,
    ) -> Iterator[str]:
        """Yield fine-grained word-safe text chunks for Doubao Bidirectional WebSocket TTS."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self._history)
        messages.append({"role": "user", "content": user_text.strip()})

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": 0.6,
            "max_tokens": 200,
        }
        if self._disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        buf = ""
        checked_action = False
        punct_re = re.compile(r"[。！？!?；;，,：:、\n]")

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
                    return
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
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue

                buf += delta

                # Wait briefly if the output might be an [[OPEN:...]] action tag
                if not checked_action:
                    stripped = buf.lstrip()
                    if not stripped:
                        continue
                    if stripped.startswith("["):
                        if "]]" in stripped or len(stripped) >= 32:
                            checked_action = True
                            yield _clean_for_speech(buf)
                            buf = ""
                        continue
                    checked_action = True

                while buf:
                    m = punct_re.search(buf)
                    if m:
                        cut = m.end()
                        piece = _clean_for_speech(buf[:cut])
                        buf = buf[cut:]
                        if piece:
                            yield piece
                        continue
                    if len(buf) >= 10:
                        cut = len(buf)
                        if buf[-1].isascii() and (buf[-1].isalnum() or buf[-1] in "-'"):
                            boundary = -1
                            for idx in range(len(buf) - 1, 3, -1):
                                ch = buf[idx]
                                if ch.isspace() or (not ch.isascii()):
                                    boundary = idx + (0 if ch.isspace() else 1)
                                    break
                            cut = boundary if boundary >= 4 else 0
                        if cut >= 4:
                            piece = _clean_for_speech(buf[:cut])
                            buf = buf[cut:]
                            if piece:
                                yield piece
                            continue
                    break

        if not cancel_event.is_set():
            tail = _clean_for_speech(buf)
            if tail:
                yield tail
