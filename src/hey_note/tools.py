"""Self-describing declarative ToolRegistry and risk-gated execution for hey-note."""

from __future__ import annotations

from collections.abc import Callable, Iterable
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
    undo_last_input_fn: Callable[[], dict[str, Any]] | None = None,
    get_frontmost_app_fn: Callable[[], dict[str, Any]] | None = None,
    enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
    enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
    get_time_fn: Callable[[], dict[str, Any]] | None = None,
    search_notes_fn: Callable[[str, int], dict[str, Any]] | None = None,
    open_url_fn: Callable[[str], dict[str, Any]] | None = None,
    set_volume_fn: Callable[[str, int | None], dict[str, Any]] | None = None,
    manage_reminder_fn: Callable[[str, str, float | None, str, bool], dict[str, Any]] | None = None,
    allowed_apps: Iterable[str] | None = None,
) -> ToolRegistry:
    """Register the 15 core atomic tools for hey-note."""
    reg = ToolRegistry()
    allowed_app_tuple = tuple(
        dict.fromkeys(
            str(a).strip()
            for a in (allowed_apps or ("Obsidian", "ChatGPT", "Antigravity"))
            if str(a).strip()
        )
    ) or ("Obsidian", "ChatGPT", "Antigravity")

    def _handle_save_note(args: dict[str, Any]) -> dict[str, Any]:
        content = str(args.get("content", "")).strip()
        if not content:
            return {"ok": False, "error": "empty_note_content"}
        return save_note_fn(content)

    def _handle_open_app(args: dict[str, Any]) -> dict[str, Any]:
        app_name = str(args.get("app_name", "")).strip()
        if app_name not in allowed_app_tuple:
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

    def _handle_undo_last_input(_args: dict[str, Any]) -> dict[str, Any]:
        if undo_last_input_fn is None:
            return {"ok": False, "error": "undo_last_input_unavailable"}
        return undo_last_input_fn()

    def _handle_frontmost_app(_args: dict[str, Any]) -> dict[str, Any]:
        if get_frontmost_app_fn is None:
            return {"ok": False, "error": "frontmost_app_unavailable"}
        return get_frontmost_app_fn()

    def _handle_get_time(_args: dict[str, Any]) -> dict[str, Any]:
        if get_time_fn is None:
            return {"ok": False, "error": "get_time_unavailable"}
        return get_time_fn()

    def _handle_search_notes(args: dict[str, Any]) -> dict[str, Any]:
        if search_notes_fn is None:
            return {"ok": False, "error": "search_notes_unavailable"}
        query = str(args.get("query", "")).strip()
        raw_days = args.get("days", 7)
        try:
            days = int(raw_days)
        except (TypeError, ValueError):
            days = 7
        return search_notes_fn(query, days)

    def _handle_open_url(args: dict[str, Any]) -> dict[str, Any]:
        if open_url_fn is None:
            return {"ok": False, "error": "open_url_unavailable"}
        url = str(args.get("url", "")).strip()
        if not url:
            return {"ok": False, "error": "empty_url"}
        return open_url_fn(url)

    def _handle_volume(args: dict[str, Any]) -> dict[str, Any]:
        if set_volume_fn is None:
            return {"ok": False, "error": "volume_control_unavailable"}
        action = str(args.get("action", "get")).strip().lower()
        raw_level = args.get("level")
        level: int | None = None
        if raw_level is not None:
            try:
                level = int(raw_level)
            except (TypeError, ValueError):
                return {"ok": False, "error": "invalid_volume_level"}
        return set_volume_fn(action, level)

    def _handle_manage_reminder(args: dict[str, Any]) -> dict[str, Any]:
        if manage_reminder_fn is None:
            return {"ok": False, "error": "reminder_unavailable"}
        action = str(args.get("action", "list")).strip().lower()
        title = str(args.get("title", "")).strip()
        raw_delay = args.get("delay_minutes")
        delay_minutes: float | None = None
        if raw_delay is not None and raw_delay != "":
            try:
                delay_minutes = float(raw_delay)
            except (TypeError, ValueError):
                return {"ok": False, "error": "invalid_delay_minutes"}
        at_time = str(args.get("at_time", "")).strip()
        cancel_all = bool(args.get("cancel_all", False))
        return manage_reminder_fn(action, title, delay_minutes, at_time, cancel_all)

    reg.register(
        ToolSpec(
            name="save_note",
            description=(
                "将整理后的干净正文写入 Obsidian 笔记。仅在用户已给出具体内容并要记下时调用"
                "（只说“记一条笔记”无正文时应调 enter_note_mode）。须去口癖、修谐音、去指令前后缀。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "干净正文（无时间戳和指令词）。",
                    }
                },
                "required": ["content"],
            },
            handler=_handle_save_note,
            capability_summary="写入今天的 Obsidian 笔记",
            risk_level="write",
            cue_on_success="note_saved",
        )
    )

    reg.register(
        ToolSpec(
            name="read_today_notes",
            description="读取今天 Obsidian 笔记真实内容。问“记进去了吗/今天记了什么”时必调。",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: read_notes_fn(),
            capability_summary="读取今天的 Obsidian 笔记",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="enter_note_mode",
            description="激活长停顿记笔记模式。用户想记笔记/再记一条但未说出正文时必调。",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: (
                enter_note_mode_fn()
                if enter_note_mode_fn is not None
                else {"ok": True, "mode": "note"}
            ),
            capability_summary="进入长停顿记笔记模式",
            risk_level="write",
            cue_on_success="note_ready",
            next_mode_on_success="note",
        )
    )

    reg.register(
        ToolSpec(
            name="type_text",
            description="将用户口述文字原样整理（去口癖/修谐音）后粘贴到当前输入框；严禁改写成 Shell/git 命令；未给正文调 enter_dictation_mode。",
            parameters={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "要输入的干净文字。",
                    },
                    "send": {
                        "type": "boolean",
                        "description": "默认 false；仅用户明确说“发送/发出去/回车”时设为 true，严禁擅自发送。",
                    },
                },
                "required": ["text"],
            },
            handler=_handle_type_text,
            capability_summary="把文字粘贴到当前输入框（可选发送）",
            risk_level="write",
        )
    )

    reg.register(
        ToolSpec(
            name="press_send",
            description="在当前输入框按发送键。",
            parameters={"type": "object", "properties": {}},
            handler=_handle_press_send,
            capability_summary="触发发送快捷键",
            risk_level="write",
            cue_on_success="dictate_sent",
        )
    )

    reg.register(
        ToolSpec(
            name="undo_last_input",
            description=(
                "撤回刚才通过语音输入粘贴到当前输入框的未发送文字（安全触发一次 Cmd+Z，"
                "受25秒时间窗、未发送、非终端、未切窗护栏保护）。仅在尚未撤回且用户明确要撤回/删掉刚才输入、"
                "或要把尚未撤回的输入改成新内容时调用；若上一轮已撤回过或用户只是说“重新输入/准备好输入”，"
                "请直接调 enter_dictation_mode，切勿重复撤回。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=_handle_undo_last_input,
            capability_summary="撤回刚才未发送的语音输入（受安全护栏保护的 Cmd+Z）",
            risk_level="write",
            cue_on_success="dictate_undone",
        )
    )

    reg.register(
        ToolSpec(
            name="enter_dictation_mode",
            description="激活长停顿语音输入模式。用户想输入文字但未给出正文时必调。",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: (
                enter_dictation_mode_fn()
                if enter_dictation_mode_fn is not None
                else {"ok": True, "mode": "dictate"}
            ),
            capability_summary="进入长停顿语音输入模式",
            risk_level="write",
            cue_on_success="dictate_ready",
            next_mode_on_success="dictate",
        )
    )

    reg.register(
        ToolSpec(
            name="read_selection",
            description="读取屏幕上鼠标划选的文字。",
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: read_selection_fn(),
            capability_summary="读取屏幕划选文本",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="get_frontmost_app",
            description="获取当前最前台应用名称。",
            parameters={"type": "object", "properties": {}},
            handler=_handle_frontmost_app,
            capability_summary="查看最前台应用",
            risk_level="read",
        )
    )

    apps_label = "、".join(allowed_app_tuple)
    reg.register(
        ToolSpec(
            name="open_app",
            description=f"打开或切换到已配置的应用：{apps_label}。",
            parameters={
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "enum": list(allowed_app_tuple),
                    }
                },
                "required": ["app_name"],
            },
            handler=_handle_open_app,
            capability_summary=f"打开 {apps_label}",
            risk_level="write",
            cue_on_success="app_opened",
        )
    )

    reg.register(
        ToolSpec(
            name="get_current_time",
            description="获取当前日期、时间（24小时制）和星期几。",
            parameters={"type": "object", "properties": {}},
            handler=_handle_get_time,
            capability_summary="查当前日期、时间和星期",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="search_recent_notes",
            description="按关键词搜索最近几天的 Obsidian 笔记。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "关键词，可空。"},
                    "days": {"type": "integer", "description": "1-30，默认 7。"},
                },
            },
            handler=_handle_search_notes,
            capability_summary="检索最近 1-30 天 Obsidian 笔记",
            risk_level="read",
        )
    )

    reg.register(
        ToolSpec(
            name="open_url",
            description="用默认浏览器打开 http/https 网址。",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                },
                "required": ["url"],
            },
            handler=_handle_open_url,
            capability_summary="打开 http/https 网页",
            risk_level="write",
            cue_on_success="app_opened",
        )
    )

    reg.register(
        ToolSpec(
            name="set_system_volume",
            description="查询或调节 macOS 音量（get/set/up/down/mute/unmute）。",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "set", "up", "down", "mute", "unmute"],
                    },
                    "level": {
                        "type": "integer",
                        "description": "set 时填 0-100。",
                    },
                },
                "required": ["action"],
            },
            handler=_handle_volume,
            capability_summary="查询或调节 Mac 系统音量",
            risk_level="write",
        )
    )

    reg.register(
        ToolSpec(
            name="manage_reminder",
            description=(
                "管理本地语音定时提醒（仅在电脑开机且 HeyNote 运行期间到点开口播报）。"
                "add 支持 delay_minutes（如 5 或 0.5）或 at_time（'HH:MM' 或 'YYYY-MM-DD HH:MM'）；"
                "list 查询待触发提醒；cancel 按 title 关键词、cancel_all=true 或默认取消最新一条。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "cancel"],
                    },
                    "title": {
                        "type": "string",
                        "description": "add 时填提醒事项（如喝茶、开会）；cancel 时可填关键词。",
                    },
                    "delay_minutes": {
                        "type": "number",
                        "description": "相对分钟数，支持小数（如 0.5 表示 30 秒，30 表示半小时）。",
                    },
                    "at_time": {
                        "type": "string",
                        "description": "绝对时间 'HH:MM' 或 'YYYY-MM-DD HH:MM'；若无日期且已过则自动顺延明天。",
                    },
                    "cancel_all": {
                        "type": "boolean",
                        "description": "cancel 时为 true 表示清空所有待触发提醒。",
                    },
                },
                "required": ["action"],
            },
            handler=_handle_manage_reminder,
            capability_summary="设置、查询或取消本地语音定时提醒（到点自动播报）",
            risk_level="write",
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
        undo_last_input_fn: Callable[[], dict[str, Any]] | None = None,
        get_frontmost_app_fn: Callable[[], dict[str, Any]] | None = None,
        enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
        enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
        get_time_fn: Callable[[], dict[str, Any]] | None = None,
        search_notes_fn: Callable[[str, int], dict[str, Any]] | None = None,
        open_url_fn: Callable[[str], dict[str, Any]] | None = None,
        set_volume_fn: Callable[[str, int | None], dict[str, Any]] | None = None,
        manage_reminder_fn: Callable[[str, str, float | None, str, bool], dict[str, Any]] | None = None,
        allowed_apps: Iterable[str] | None = None,
    ) -> None:
        super().__init__()
        core = build_core_registry(
            save_note_fn=save_note_fn,
            read_notes_fn=read_notes_fn,
            open_app_fn=open_app_fn,
            read_selection_fn=read_selection_fn,
            type_text_fn=type_text_fn,
            press_send_fn=press_send_fn,
            undo_last_input_fn=undo_last_input_fn,
            get_frontmost_app_fn=get_frontmost_app_fn,
            enter_note_mode_fn=enter_note_mode_fn,
            enter_dictation_mode_fn=enter_dictation_mode_fn,
            get_time_fn=get_time_fn,
            search_notes_fn=search_notes_fn,
            open_url_fn=open_url_fn,
            set_volume_fn=set_volume_fn,
            manage_reminder_fn=manage_reminder_fn,
            allowed_apps=allowed_apps,
        )
        self._specs = dict(core._specs)
