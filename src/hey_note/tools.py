"""Self-describing declarative ToolRegistry and risk-gated execution for hey-note."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json
from typing import Any

from .performance import measured_action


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

    @measured_action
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
    get_active_page_context_fn: Callable[[], dict[str, Any]] | None = None,
    enter_note_mode_fn: Callable[[], dict[str, Any]] | None = None,
    enter_dictation_mode_fn: Callable[[], dict[str, Any]] | None = None,
    get_time_fn: Callable[[], dict[str, Any]] | None = None,
    search_notes_fn: Callable[[str, int], dict[str, Any]] | None = None,
    open_url_fn: Callable[[str], dict[str, Any]] | None = None,
    set_volume_fn: Callable[[str, int | None], dict[str, Any]] | None = None,
    manage_reminder_fn: Callable[[str, str, float | None, str, bool], dict[str, Any]] | None = None,
    save_note_rich_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    modify_last_note_fn: Callable[[str, str, list[str]], dict[str, Any]] | None = None,
    archive_webpage_fn: Callable[[str, list[str], str, bool], dict[str, Any]] | None = None,
    learn_vocab_fn: Callable[[str, str, str], dict[str, Any]] | None = None,
    manage_vocab_fn: Callable[[str, str, str, int], dict[str, Any]] | None = None,
    allowed_apps: Iterable[str] | None = None,
    light_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ToolRegistry:
    """Register the 16 core atomic tools for hey-note."""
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
        quote = str(args.get("quote", "")).strip()
        use_last_sel = bool(args.get("use_last_selection", False))
        include_sel_src = bool(args.get("include_selection_source", False))
        source_title = str(args.get("source_title", "")).strip()
        source_url = str(args.get("source_url", "")).strip()
        source_app = str(args.get("source_app", "")).strip()
        raw_tags = args.get("tags")
        tags = [str(t).strip() for t in raw_tags] if isinstance(raw_tags, list) else []
        if not content and not quote and not use_last_sel:
            return {"ok": False, "error": "empty_note_content"}
        if save_note_rich_fn is not None:
            return save_note_rich_fn(
                {
                    "content": content,
                    "quote": quote,
                    "use_last_selection": use_last_sel,
                    "include_selection_source": include_sel_src,
                    "source_title": source_title,
                    "source_url": source_url,
                    "source_app": source_app,
                    "tags": tags,
                }
            )
        from .obsidian_note import format_note_body

        body = format_note_body(
            content,
            quote=quote,
            source_title=source_title,
            source_url=source_url,
            source_app=source_app,
            tags=tags,
        )
        if not body:
            return {"ok": False, "error": "empty_note_content"}
        return save_note_fn(body)

    def _handle_modify_last_note(args: dict[str, Any]) -> dict[str, Any]:
        if modify_last_note_fn is None:
            return {"ok": False, "error": "modify_last_note_unavailable"}
        action = str(args.get("action", "")).strip().lower()
        content = str(args.get("content", "")).strip()
        raw_tags = args.get("tags")
        tags = [str(t).strip() for t in raw_tags] if isinstance(raw_tags, list) else []
        if not action:
            return {"ok": False, "error": "missing_action"}
        return modify_last_note_fn(action, content, tags)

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
                "将整理后的干净内容或选区摘录写入 Obsidian 笔记。仅在用户明确要记下/摘录/存进笔记时调用"
                "（只说“记一条笔记”无正文且未指代选区时应调 enter_note_mode）。"
                "原样摘录刚读取的选区时，务必传 use_last_selection=true（零拷贝保真并自动附来源，严禁复述大段原文），"
                "可在 content 传入简短批注；若要存翻译/总结等加工结果，则写入 content 并传 include_selection_source=true。"
                "新建笔记时如需标签请直接在本次 tags 中一次传入，切勿在 save_note 后立刻追加 modify_last_note。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "正文或批注（勿带“批注：”前缀、时间戳或指令词）。配合 use_last_selection=true 时仅放简短批注，严禁复述选区原文。",
                    },
                    "use_last_selection": {
                        "type": "boolean",
                        "description": "为 true 时零拷贝直接引用刚 read_selection 读到的完整原文及出处。",
                    },
                    "include_selection_source": {
                        "type": "boolean",
                        "description": "为 true 时把刚 read_selection 读到的出处链接附到加工后的 content 末尾。",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：仅当用户本轮明确要求打标签时传入（不含 #，如 ['选题']）；未要求时不要传，切勿沿用上一条笔记的标签。",
                    },
                },
                "required": [],
            },
            handler=_handle_save_note,
            capability_summary="写入今天的 Obsidian 笔记（支持选区零拷贝引用、出处与标签）",
            risk_level="write",
            cue_on_success="note_saved",
        )
    )

    reg.register(
        ToolSpec(
            name="modify_last_note",
            description=(
                "修改、追加批注、补充标签、改写或删除本会话最近写入的一条笔记（30分钟内且未被外部改动时生效）。"
                "用户说“给刚才那条补句批注/打个标签/改短一点/删掉刚才那条摘录”时必调，切勿重复新建。"
                "仅用于修改已存在的上一条笔记，切勿在同轮刚调完 save_note 后立刻追加调用。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["append", "add_tags", "replace", "delete"],
                        "description": "append=追加批注，add_tags=补充标签，replace=替换正文，delete=删除该条。",
                    },
                    "content": {
                        "type": "string",
                        "description": "append 或 replace 时的文本内容。",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "add_tags 时的标签列表。",
                    },
                },
                "required": ["action"],
            },
            handler=_handle_modify_last_note,
            capability_summary="追加批注、补标签、改写或删除刚才写入的笔记",
            risk_level="write",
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
            description=(
                "读取屏幕上鼠标划选的文字及来源上下文（text, app_name, window_title, url, page_title, char_count），"
                "并自动缓存在本地供 save_note(use_last_selection=true) 零拷贝引用。"
            ),
            parameters={"type": "object", "properties": {}},
            handler=lambda _args: read_selection_fn(),
            capability_summary="读取屏幕划选文本及来源应用/网页上下文",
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

    if get_active_page_context_fn is not None:
        reg.register(
            ToolSpec(
                name="get_active_page_context",
                description=(
                    "获取当前前台浏览器的活动标签页 URL、页面标题与应用名（无需选中文字，"
                    "仅读取当前活动标签页，绝不读取其它标签页）。"
                ),
                parameters={"type": "object", "properties": {}},
                handler=lambda _args: get_active_page_context_fn(),
                capability_summary="获取当前浏览器活动标签页 URL 与标题（无需划词）",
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

    if archive_webpage_fn is not None:
        reg.register(
            ToolSpec(
                name="archive_webpage",
                description=(
                    "使用 Web2Knowledge（W2K）收藏/归档完整网页原文到知识库剪藏目录"
                    "（含标准 YAML Frontmatter、URL/哈希去重与索引；不覆盖用户已有修改）。"
                    "区别于 save_note（个人速记、翻译、理解分析追加到每日收件箱）。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "要归档的 http/https 网址；若留空则尝试使用当前活动网页上下文。",
                        },
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选标签列表（仅用户明确要求时填写）。",
                        },
                        "update": {
                            "type": "boolean",
                            "description": "若内容变化是否覆盖更新已有文件，默认 false（保护已有编辑）。",
                        },
                    },
                },
                handler=lambda args: archive_webpage_fn(
                    str(args.get("url", "")).strip(),
                    [str(t).strip() for t in (args.get("tags") or []) if str(t).strip()]
                    if isinstance(args.get("tags"), list)
                    else [],
                    "",
                    bool(args.get("update", False)),
                ),
                capability_summary="用 W2K 将完整网页归档到 Obsidian 剪藏目录（去重、Frontmatter、索引）",
                risk_level="write",
            )
        )

    if learn_vocab_fn is not None:
        reg.register(
            ToolSpec(
                name="learn_vocabulary_alias",
                description=(
                    "当用户明确教露西语音纠错规则时调用，例如“以后听到 C点 就是 Obsidian”"
                    "或“单独听到 最初 当作 退出”。会立即写入 vocabulary.json 并热生效。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "wrong": {"type": "string", "description": "容易听错的词或短句，例如 C点、最初。"},
                        "right": {"type": "string", "description": "正确的目标词，例如 Obsidian、退出。"},
                        "mode": {
                            "type": "string",
                            "enum": ["auto", "exact", "substring", "hint"],
                            "description": "auto 自动选择（控制词与短英文用整句 exact，中文专词用 substring）。",
                        },
                    },
                    "required": ["wrong", "right"],
                    "additionalProperties": False,
                },
                handler=lambda args: learn_vocab_fn(
                    str(args.get("wrong", "")).strip(),
                    str(args.get("right", "")).strip(),
                    str(args.get("mode", "auto")).strip() or "auto",
                ),
                capability_summary="记住用户口头教授的语音误识别纠错规则并即时热生效",
                risk_level="write",
            )
        )

    if manage_vocab_fn is not None:
        reg.register(
            ToolSpec(
                name="manage_vocabulary",
                description=(
                    "查看或管理词表纠错规则与待审候选建议。"
                    "action=list 查看现有规则；remove 移除规则；review_candidates 查看待审建议；"
                    "accept_candidate/reject_candidate 按 wrong+right 或 1-based index 采纳或忽略候选。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list", "remove", "review_candidates", "accept_candidate", "reject_candidate"],
                        },
                        "wrong": {"type": "string"},
                        "right": {"type": "string"},
                        "index": {"type": "integer", "description": "待审建议序号（从 1 开始）"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
                handler=lambda args: manage_vocab_fn(
                    str(args.get("action", "")).strip(),
                    str(args.get("wrong", "")).strip(),
                    str(args.get("right", "")).strip(),
                    int(args.get("index", 0) or 0),
                ),
                capability_summary="查询、删除自定义词表规则，或审阅采纳/忽略系统采集的词表建议",
                risk_level="write",
            )
        )

    if light_fn is not None:
        from .home_assistant import ACTIONS, LIGHT_EFFECTS

        reg.register(ToolSpec(
            name="control_light",
            description="仅按用户明确要求控制客厅吸顶灯。brightness 为 0–100，0 关灯；kelvin 为色温。"
                        "指定模式时用 action=effect 和对应的 effect，关灯时也可直接设置，不用亮度色温模拟。"
                        "up/down 调整 10 个百分点，warmer/cooler 调整 300K。否定、引用、提醒和听写禁止执行。",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "level": {"type": "integer", "description": "仅 brightness 和 kelvin 需要"},
                    "effect": {"type": "string", "enum": list(LIGHT_EFFECTS)},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            handler=light_fn,
            capability_summary="查询、开关客厅吸顶灯，调节亮度和色温，切换明亮、夜灯、电视、温馨模式",
            risk_level="write",
        ))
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
        save_note_rich_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        modify_last_note_fn: Callable[[str, str, list[str]], dict[str, Any]] | None = None,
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
            save_note_rich_fn=save_note_rich_fn,
            modify_last_note_fn=modify_last_note_fn,
            allowed_apps=allowed_apps,
        )
        self._specs = dict(core._specs)
