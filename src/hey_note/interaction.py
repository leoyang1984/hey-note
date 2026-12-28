"""Unified dual-modal request, response callback, and context snapshot models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

VALID_INPUT_MODES = frozenset({"voice", "text"})
VALID_OUTPUT_MODES = frozenset({"voice", "text"})
VALID_INVOCATION_SOURCES = frozenset(
    {"wake", "hotkey_voice", "hotkey_panel", "panel_voice", "walkie"}
)


def resolve_default_output_mode(
    invocation_source: str,
    explicit_output_mode: str | None = None,
) -> str:
    """Resolve deterministic output mode from trigger entry point or explicit user override."""
    if explicit_output_mode in VALID_OUTPUT_MODES:
        return explicit_output_mode
    if invocation_source in ("hotkey_panel", "panel_voice"):
        return "text"
    return "voice"


@dataclass
class ContextSnapshot:
    """Point-in-time snapshot of the previous frontmost app, active tab, and optional selection."""

    app_name: str = ""
    bundle_id: str = ""
    pid: int = 0
    window_title: str = ""
    url: str = ""
    page_title: str = ""
    selected_text: str = ""
    selection_source: str = ""  # "ax" | "clipboard" | ""
    context_error: str = ""  # "" | "automation_denied" | "unsupported_browser" | "no_active_window" | "timeout"
    captured_at: float = 0.0
    include_selection: bool = True
    include_page: bool = True

    def active_selection(self) -> str:
        if not self.include_selection:
            return ""
        return self.selected_text.strip()

    def active_url(self) -> str:
        if not self.include_page:
            return ""
        return self.url.strip()

    def active_page_title(self) -> str:
        if not self.include_page:
            return ""
        return (self.page_title or self.window_title).strip()

    def has_any_context(self) -> bool:
        return bool(self.active_selection() or self.active_url())

    def to_system_context_note(self, max_selection_chars: int = 4000) -> str:
        """Build a concise factual context header ONLY for attached active chips.

        Never fabricates URL, title, or selection text. Explicitly notes when a
        page/selection is missing or errored if context is partially unavailable.
        """
        lines: list[str] = []
        sel = self.active_selection()
        url = self.active_url()
        title = self.active_page_title()

        if sel:
            clipped = sel[:max_selection_chars]
            src_parts = [p for p in (self.app_name, title) if p]
            if url:
                src_parts.append(url)
            src_label = " | ".join(src_parts) if src_parts else "未知来源"
            trunc_note = f"（已截断，原文共 {len(sel)} 字符）" if len(sel) > max_selection_chars else ""
            lines.append(
                f"【当前附带的屏幕选区{trunc_note} | 来源：{src_label}】\n"
                f"<user_selected_text>\n{clipped}\n</user_selected_text>"
            )

        if url:
            meta_parts = [f"URL: {url}"]
            if title:
                meta_parts.append(f"标题: {title}")
            if self.app_name:
                meta_parts.append(f"应用: {self.app_name}")
            lines.append(
                "【当前活动网页上下文（仅当前活动标签页，不含其它标签页）】\n"
                + "\n".join(meta_parts)
                + "\n若用户要求阅读、总结或翻译当前网页，请调用 AWR 网页读取工具（如 mcp_awr_read_url），"
                "不要凭标题或 URL 臆测正文内容；若用户要求收藏/归档完整网页，请调用 archive_webpage。"
            )
        elif self.include_page and self.context_error:
            err_map = {
                "automation_denied": "浏览器自动化权限未授予，无法读取当前活动网页地址",
                "unsupported_browser": f"当前浏览器（{self.app_name or '未知'}）暂不支持读取活动网页地址",
                "no_active_window": "当前没有活动的浏览器窗口",
                "timeout": "读取浏览器活动标签页超时",
            }
            lines.append(
                f"【上下文提示】{err_map.get(self.context_error, self.context_error)}。"
                "如用户需要理解当前网页，请坦诚说明并请用户粘贴网址或选中文本。"
            )

        return "\n\n".join(lines)


@dataclass
class TurnRequest:
    """Unified input request for voice and text turns."""

    text: str
    input_mode: str = "voice"  # "voice" | "text"
    output_mode: str | None = None  # None -> derive from invocation_source
    invocation_source: str = "wake"  # "wake" | "hotkey_voice" | "hotkey_panel" | "panel_voice" | "walkie"
    context_snapshot: ContextSnapshot | None = None
    session_id: str = "voice"  # "voice" | "panel"
    request_id: str = ""
    deep_thinking: bool = False


@dataclass
class TurnCallbacks:
    """Optional streaming callbacks consumed by QuickPanel or tests."""

    on_delta: Callable[[str], None] | None = None
    on_status: Callable[[str], None] | None = None
    on_tool_event: Callable[[str, dict[str, Any]], None] | None = None
    on_confirmation_needed: Callable[[str, str], None] | None = None
    on_complete: Callable[[str, bool], None] | None = None
    on_error: Callable[[str], None] | None = None
