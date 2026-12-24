"""Self-describing declarative ToolRegistry and risk-gated execution for hey-note."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    """Single source of truth for a tool's schema, capability summary, and safety policy."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    capability_summary: str
    risk_level: str = "read"  # "read" | "write" | "confirm"
    cue_on_success: str = ""
    next_mode_on_success: str = ""

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry holding atomic tools, risk gates, and dynamic capability descriptions."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return list(self._specs.keys())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._specs.values()]

    def describe_capabilities(self) -> str:
        """Generate prompt-ready capability list directly from registered tools."""
        risk_labels = {
            "read": "只读",
            "write": "可执行",
            "confirm": "需用户确认",
        }
        lines: list[str] = []
        for idx, spec in enumerate(self._specs.values(), 1):
            tag = risk_labels.get(spec.risk_level, spec.risk_level)
            lines.append(f"{idx}. {spec.name}（{tag}）：{spec.capability_summary}")
        return "\n".join(lines)

    def execute(
        self,
        name: str,
        raw_arguments: str | dict[str, Any],
        confirmed: bool = False,
    ) -> dict[str, Any]:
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

        spec = self._specs.get(name)
        if spec is None:
            return {"ok": False, "error": f"unknown_tool:{name}"}

        if spec.risk_level == "confirm" and not confirmed:
            return {
                "ok": False,
                "needs_confirmation": True,
                "tool": name,
                "error": "confirmation_required",
            }

        try:
            result = spec.handler(args)
            if not isinstance(result, dict):
                return {"ok": True, "result": result}
            return result
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def build_core_registry(
    save_note_fn: Callable[[str], dict[str, Any]],
    read_notes_fn: Callable[[], dict[str, Any]],
    open_app_fn: Callable[[str], dict[str, Any]],
    read_selection_fn: Callable[[], dict[str, Any]],
    type_text_fn: Callable[[str, bool], dict[str, Any]] | None = None,
    press_send_fn: Callable[[], dict[str, Any]] | None = None,
    get_frontmost_app_fn: Callable[[], dict[str, Any]] | None = None,
    enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
    enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
) -> ToolRegistry:
    """Register the 9 core atomic tools for hey-note."""
    reg = ToolRegistry()

    def _handle_save_note(args: dict[str, Any]) -> dict[str, Any]:
        content = str(args.get("content", "")).strip()
        if not content:
            return {"ok": False, "error": "empty_note_content"}
        return save_note_fn(content)

    def _handle_open_app(args: dict[str, Any]) -> dict[str, Any]:
        app_name = str(args.get("app_name", "")).strip()
        if app_name not in ("Obsidian", "ChatGPT", "Antigravity"):
            return {"ok": False, "error": f"unsupported_app:{app_name}"}
        return open_app_fn(app_name)

    def _handle_type_text(args: dict[str, Any]) -> dict[str, Any]:
        if type_text_fn is None:
            return {"ok": False, "error": "type_text_unavailable"}
        text = str(args.get("text", "")).strip()
        if not text:
            return {"ok": False, "error": "empty_text"}
        return type_text_fn(text, bool(args.get("send", False)))

    def _handle_press_send(_args: dict[str, Any]) -> dict[str, Any]:
        if press_send_fn is None:
            return {"ok": False, "error": "press_send_unavailable"}
        return press_send_fn()

    def _handle_frontmost_app(_args: dict[str, Any]) -> dict[str, Any]:
        if get_frontmost_app_fn is None:
            return {"ok": False, "error": "frontmost_app_unavailable"}
        return get_frontmost_app_fn()

    reg.register(
        ToolSpec(
            name="save_note",
            description=(
                "将整理好的干净笔记正文真实追加写入用户的 Obsidian 笔记文件。"
                "仅在用户已经说出具体要记的内容，且明确要求记笔记、速记、记灵感，或同意把刚才讨论的内容记下来时调用。"
                "严禁在用户只说了“记一条笔记/借条笔记/速记/帮我记一下”而没有具体内容时调用（那种情况应调用 enter_note_mode）。"
                "调用时必须已去除口癖（呃/那个/就是说）、修正明显语音识别谐音错字（如“双攻→双工”），"
                "并去掉“记一条笔记/帮我记一下/请帮我记录/请帮我进入”等指令前后缀。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "整理后的干净笔记正文（不带时间戳，不带指令词）。",
                    }
                },
                "required": ["content"],
            },
            handler=_handle_save_note,
            capability_summary="把整理好的干净笔记真实写入今天的 Obsidian Markdown 文件",
            risk_level="write",
            cue_on_success="note_saved",
        )
    )

    reg.register(
        ToolSpec(
            name="read_today_notes",
            description=(
                "读取用户今天的 Obsidian 笔记文件真实内容。"
                "当用户询问“刚才记进去了吗”“记对了没有”“我今天记了哪些笔记”时必须调用此工具核实真实文件，禁止凭空猜测。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: read_notes_fn(),
            capability_summary="读取今天的 Obsidian 笔记真实内容用于核实或回顾",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="enter_note_mode",
            description=(
                "激活专心记笔记模式（1.4秒长停顿、最长45秒）并播报“你说吧，我已经准备好记录。”。"
                "当用户表达想记笔记、准备口述一段灵感、再记一条、存进黑曜石/Obsidian，但还没有说出具体要记录的正文时必须调用。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: (
                enter_note_mode_fn()
                if enter_note_mode_fn is not None
                else {"ok": True, "mode": "note"}
            ),
            capability_summary="切换为长停顿专心记笔记模式，等待用户从容口述灵感",
            risk_level="write",
            cue_on_success="note_ready",
            next_mode_on_success="note",
        )
    )

    reg.register(
        ToolSpec(
            name="type_text",
            description=(
                "将整理好的文字无痕粘贴输入到用户当前光标所在的输入框（可选自动按回车发送）。"
                "仅在用户明确要求在当前输入框输入/打字/发送具体文字时调用；"
                "如果用户只说了“帮我输入一段话”而没给具体内容，应调用 enter_dictation_mode。"
            ),
            parameters={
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
            handler=_handle_type_text,
            capability_summary="把文字无痕粘贴进当前光标所在输入框（保留原剪贴板，可选回车发送）",
            risk_level="write",
        )
    )

    reg.register(
        ToolSpec(
            name="press_send",
            description="在用户当前光标所在的输入框按下发送键（Return 或 Cmd+Return）。仅在用户明确要求发送当前输入框内容时调用。",
            parameters={"type": "object", "properties": {}},
            handler=_handle_press_send,
            capability_summary="对当前已输入内容的输入框触发发送快捷键",
            risk_level="write",
            cue_on_success="dictate_sent",
        )
    )

    reg.register(
        ToolSpec(
            name="enter_dictation_mode",
            description=(
                "激活专心语音输入模式（1.4秒长停顿、最长45秒）并播报“我已经准备好，请说出你要输入的内容。”。"
                "当用户表达想往当前输入框/对话框输入一段内容、念几句话打字、再输入一段，但还没有说出具体要输入的文字时必须调用。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: (
                enter_dictation_mode_fn()
                if enter_dictation_mode_fn is not None
                else {"ok": True, "mode": "dictate"}
            ),
            capability_summary="切换为长停顿专心语音输入模式，等待用户口述要输入的文字",
            risk_level="write",
            cue_on_success="dictate_ready",
            next_mode_on_success="dictate",
        )
    )

    reg.register(
        ToolSpec(
            name="read_selection",
            description=(
                "读取用户当前在屏幕上鼠标划选的文字。"
                "当用户问“我选中的这个词怎么读”“解释一下屏幕里这段话”“翻译选中的内容”时调用。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: read_selection_fn(),
            capability_summary="无痕读取屏幕上鼠标划选的文本（保留原剪贴板）",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="get_frontmost_app",
            description="查询用户当前屏幕上处于最前台（正在使用）的应用名称。",
            parameters={"type": "object", "properties": {}},
            handler=_handle_frontmost_app,
            capability_summary="感知用户当前最前台正在使用的应用名称",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="open_app",
            description="在 macOS 上打开或切换到指定应用（Obsidian、ChatGPT 或 Antigravity）。",
            parameters={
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
            handler=_handle_open_app,
            capability_summary="打开或切换到 Obsidian、ChatGPT、Antigravity",
            risk_level="write",
            cue_on_success="app_opened",
        )
    )

    return reg


# Backwards-compatible default schemas & wrapper class
HEY_NOTE_TOOLS: list[dict[str, Any]] = build_core_registry(
    save_note_fn=lambda _c: {"ok": False, "error": "unconfigured"},
    read_notes_fn=lambda: {"ok": False, "error": "unconfigured"},
    open_app_fn=lambda _a: {"ok": False, "error": "unconfigured"},
    read_selection_fn=lambda: {"ok": False, "error": "unconfigured"},
).openai_schemas()


class ToolExecutor(ToolRegistry):
    """Backwards-compatible wrapper around build_core_registry."""

    def __init__(
        self,
        save_note_fn: Callable[[str], dict[str, Any]],
        read_notes_fn: Callable[[], dict[str, Any]],
        open_app_fn: Callable[[str], dict[str, Any]],
        read_selection_fn: Callable[[], dict[str, Any]],
        type_text_fn: Callable[[str, bool], dict[str, Any]] | None = None,
        press_send_fn: Callable[[], dict[str, Any]] | None = None,
        get_frontmost_app_fn: Callable[[], dict[str, Any]] | None = None,
        enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
        enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        core = build_core_registry(
            save_note_fn=save_note_fn,
            read_notes_fn=read_notes_fn,
            open_app_fn=open_app_fn,
            read_selection_fn=read_selection_fn,
            type_text_fn=type_text_fn,
            press_send_fn=press_send_fn,
            get_frontmost_app_fn=get_frontmost_app_fn,
            enter_note_mode_fn=enter_note_mode_fn,
            enter_dictation_mode_fn=enter_dictation_mode_fn,
        )
        self._specs = dict(core._specs)
