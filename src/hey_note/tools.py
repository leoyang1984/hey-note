"""Native function-calling tool schemas and shared executor for hey-note."""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

HEY_NOTE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": (
                "将整理好的干净笔记正文真实追加写入用户的 Obsidian 笔记文件。"
                "仅在用户已经说出具体要记的内容，且明确要求记笔记、速记、记灵感，或同意把刚才讨论的内容记下来时调用。"
                "严禁在用户只说了“记一条笔记/借条笔记/速记/帮我记一下”而没有具体内容时调用（那种情况应先简短反问“你想记什么内容？”）。"
                "调用时必须已去除口癖（呃/那个/就是说）、修正明显语音识别谐音错字（如“双攻→双工”），"
                "并去掉“记一条笔记/帮我记一下/请帮我记录/请帮我进入”等指令前后缀。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "整理后的干净笔记正文（不带时间戳，不带指令词）。",
                    }
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_today_notes",
            "description": (
                "读取用户今天的 Obsidian 笔记文件真实内容。"
                "当用户询问“刚才记进去了吗”“记对了没有”“我今天记了哪些笔记”时必须调用此工具核实真实文件，禁止凭空猜测。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "在 macOS 上打开或切换到指定应用（Obsidian、ChatGPT 或 Antigravity）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "enum": ["Obsidian", "ChatGPT", "Antigravity"],
                        "description": "要打开的标准应用名称。",
                    }
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_selection",
            "description": (
                "读取用户当前在屏幕上鼠标划选的文字。"
                "当用户问“我选中的这个词怎么读”“解释一下屏幕里这段话”“翻译选中的内容”时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": (
                "将整理好的文字无痕粘贴输入到用户当前光标所在的输入框（可选自动按回车发送）。"
                "仅在用户明确要求在当前输入框输入/打字/发送具体文字时调用；"
                "如果用户只说了“帮我输入一段话”而没给具体内容，不要调用，应先简短反问“你想输入什么内容？”。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "要输入到当前输入框的干净文字（去掉“请输入/帮我输入”等指令前缀）。",
                    },
                    "send": {
                        "type": "boolean",
                        "description": "是否顺便按发送键（默认 false；只有用户明确说发送/发出去时才设为 true）。",
                    },
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enter_note_mode",
            "description": (
                "激活专心记笔记模式（1.4秒长停顿、最长45秒）并播报“你说吧，我已经准备好记录。”。"
                "当用户表达想记笔记、准备口述一段灵感、再记一条、存进黑曜石/Obsidian，但还没有说出具体要记录的正文时必须调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "enter_dictation_mode",
            "description": (
                "激活专心语音输入模式（1.4秒长停顿、最长45秒）并播报“我已经准备好，请说出你要输入的内容。”。"
                "当用户表达想往当前输入框/对话框输入一段内容、念几句话打字、再输入一段，但还没有说出具体要输入的文字时必须调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


class ToolExecutor:
    """Executes native tool calls against real local capabilities and returns truthful JSON dicts."""

    def __init__(
        self,
        save_note_fn: Callable[[str], dict[str, Any]],
        read_notes_fn: Callable[[], dict[str, Any]],
        open_app_fn: Callable[[str], dict[str, Any]],
        read_selection_fn: Callable[[], dict[str, Any]],
        type_text_fn: Callable[[str, bool], dict[str, Any]] | None = None,
        enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
        enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self._save_note_fn = save_note_fn
        self._read_notes_fn = read_notes_fn
        self._open_app_fn = open_app_fn
        self._read_selection_fn = read_selection_fn
        self._type_text_fn = type_text_fn
        self._enter_note_mode_fn = enter_note_mode_fn
        self._enter_dictation_mode_fn = enter_dictation_mode_fn

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            raw = (raw_arguments or "").strip()
            if not raw:
                args = {}
            else:
                try:
                    parsed = json.loads(raw)
                    args = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    return {"ok": False, "error": "invalid_arguments"}

        try:
            if name == "save_note":
                content = str(args.get("content", "")).strip()
                if not content:
                    return {"ok": False, "error": "empty_note_content"}
                return self._save_note_fn(content)

            if name == "read_today_notes":
                return self._read_notes_fn()

            if name == "open_app":
                app_name = str(args.get("app_name", "")).strip()
                if app_name not in ("Obsidian", "ChatGPT", "Antigravity"):
                    return {"ok": False, "error": f"unsupported_app:{app_name}"}
                return self._open_app_fn(app_name)

            if name == "read_selection":
                return self._read_selection_fn()

            if name == "type_text":
                if self._type_text_fn is None:
                    return {"ok": False, "error": "type_text_unavailable"}
                text = str(args.get("text", "")).strip()
                if not text:
                    return {"ok": False, "error": "empty_text"}
                send = bool(args.get("send", False))
                return self._type_text_fn(text, send)

            if name == "enter_note_mode":
                if self._enter_note_mode_fn is not None:
                    return self._enter_note_mode_fn()
                return {"ok": True, "mode": "note"}

            if name == "enter_dictation_mode":
                if self._enter_dictation_mode_fn is not None:
                    return self._enter_dictation_mode_fn()
                return {"ok": True, "mode": "dictate"}

            return {"ok": False, "error": f"unknown_tool:{name}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
