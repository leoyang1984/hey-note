"""Lightweight native Markdown parser and NSAttributedString renderer for QuickPanel."""

from __future__ import annotations

from dataclasses import dataclass
import re

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.+)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+[.)])\s+(.+)$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")

_INLINE_RE = re.compile(
    r"`([^`\n]+)`"
    r"|\*\*([^*\n]+)\*\*"
    r"|__([^_\n]+)__"
    r"|\[([^\]\n]+)\]\((https?://[^)\s]+)\)"
    r"|\*([^*\n]+)\*"
)


@dataclass(frozen=True)
class MarkdownBlock:
    kind: str  # "heading" | "paragraph" | "bullet" | "ordered" | "quote" | "code" | "hr" | "blank"
    text: str = ""
    level: int = 0
    prefix: str = ""
    indent: int = 0


@dataclass(frozen=True)
class InlineSpan:
    kind: str  # "text" | "bold" | "italic" | "code" | "link"
    text: str
    url: str = ""


def parse_inline_spans(text: str) -> list[InlineSpan]:
    """Parse inline Markdown spans (`code`, **bold**, *italic*, [label](url))."""
    spans: list[InlineSpan] = []
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            spans.append(InlineSpan("text", text[pos : m.start()]))
        if m.group(1) is not None:
            spans.append(InlineSpan("code", m.group(1)))
        elif m.group(2) is not None:
            spans.append(InlineSpan("bold", m.group(2)))
        elif m.group(3) is not None:
            spans.append(InlineSpan("bold", m.group(3)))
        elif m.group(4) is not None and m.group(5) is not None:
            spans.append(InlineSpan("link", m.group(4), url=m.group(5)))
        elif m.group(6) is not None:
            spans.append(InlineSpan("italic", m.group(6)))
        pos = m.end()
    if pos < len(text):
        spans.append(InlineSpan("text", text[pos:]))
    if not spans:
        spans.append(InlineSpan("text", ""))
    return spans


def parse_markdown_blocks(markdown_text: str) -> list[MarkdownBlock]:
    """Parse Markdown into structured blocks safely (handles unclosed fences during streaming)."""
    lines = (markdown_text or "").replace("\r\n", "\n").split("\n")
    blocks: list[MarkdownBlock] = []
    in_code = False
    code_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                blocks.append(MarkdownBlock("code", text="\n".join(code_lines)))
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lines = []
            continue
        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            if blocks and blocks[-1].kind != "blank":
                blocks.append(MarkdownBlock("blank"))
            continue

        m_hr = _HR_RE.match(line)
        if m_hr:
            blocks.append(MarkdownBlock("hr"))
            continue

        m_h = _HEADING_RE.match(line)
        if m_h:
            blocks.append(MarkdownBlock("heading", text=m_h.group(2), level=len(m_h.group(1))))
            continue

        m_q = _QUOTE_RE.match(line)
        if m_q:
            blocks.append(MarkdownBlock("quote", text=m_q.group(1)))
            continue

        m_b = _BULLET_RE.match(line)
        if m_b:
            level = min(3, len(m_b.group(1)) // 2)
            blocks.append(MarkdownBlock("bullet", text=m_b.group(2), prefix="• ", indent=level))
            continue

        m_o = _ORDERED_RE.match(line)
        if m_o:
            level = min(3, len(m_o.group(1)) // 2)
            blocks.append(
                MarkdownBlock("ordered", text=m_o.group(3), prefix=f"{m_o.group(2)} ", indent=level)
            )
            continue

        blocks.append(MarkdownBlock("paragraph", text=line))

    if in_code and code_lines:
        blocks.append(MarkdownBlock("code", text="\n".join(code_lines)))

    while blocks and blocks[-1].kind == "blank":
        blocks.pop()
    return blocks


def render_transcript_attributed(
    entries: list[tuple[str, str]],
    streaming_reply: str = "",
):
    """Render QuickPanel conversation entries as a styled native NSAttributedString."""
    from AppKit import (
        NSAttributedString,
        NSBackgroundColorAttributeName,
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSFontWeightMedium,
        NSFontWeightSemibold,
        NSForegroundColorAttributeName,
        NSLinkAttributeName,
        NSMutableAttributedString,
        NSMutableParagraphStyle,
        NSParagraphStyleAttributeName,
    )
    from Foundation import NSURL

    base_size = 13.0
    body_font = NSFont.systemFontOfSize_(base_size)
    bold_font = NSFont.boldSystemFontOfSize_(base_size)
    italic_font = NSFont.fontWithDescriptor_size_(
        body_font.fontDescriptor().fontDescriptorWithSymbolicTraits_(1),  # NSFontDescriptorTraitItalic
        base_size,
    ) or body_font
    mono_font = NSFont.monospacedSystemFontOfSize_weight_(12.0, 0.0)
    role_user_font = NSFont.systemFontOfSize_weight_(11.5, NSFontWeightSemibold)
    role_ai_font = NSFont.systemFontOfSize_weight_(11.5, NSFontWeightSemibold)
    h1_font = NSFont.boldSystemFontOfSize_(16.5)
    h2_font = NSFont.boldSystemFontOfSize_(14.5)
    h3_font = NSFont.systemFontOfSize_weight_(13.5, NSFontWeightSemibold)
    medium_font = NSFont.systemFontOfSize_weight_(base_size, NSFontWeightMedium)

    label_color = NSColor.labelColor()
    secondary_color = NSColor.secondaryLabelColor()
    link_color = NSColor.linkColor()
    code_bg = NSColor.quaternaryLabelColor()
    divider_color = NSColor.separatorColor()

    out = NSMutableAttributedString.alloc().init()

    def _append_raw(text: str, attrs: dict) -> None:
        if not text:
            return
        chunk = NSAttributedString.alloc().initWithString_attributes_(text, attrs)
        out.appendAttributedString_(chunk)

    def _make_para(
        line_spacing: float = 3.5,
        para_spacing: float = 4.0,
        para_before: float = 0.0,
        first_indent: float = 0.0,
        head_indent: float = 0.0,
    ):
        ps = NSMutableParagraphStyle.alloc().init()
        ps.setLineSpacing_(line_spacing)
        ps.setParagraphSpacing_(para_spacing)
        ps.setParagraphSpacingBefore_(para_before)
        ps.setFirstLineHeadIndent_(first_indent)
        ps.setHeadIndent_(head_indent)
        return ps

    def _append_inline(
        text: str,
        default_font,
        default_color,
        para_style,
        *,
        force_bold: bool = False,
    ) -> None:
        for span in parse_inline_spans(text):
            attrs = {
                NSFontAttributeName: default_font if force_bold else (bold_font if span.kind == "bold" else default_font),
                NSForegroundColorAttributeName: default_color,
                NSParagraphStyleAttributeName: para_style,
            }
            if span.kind == "italic":
                attrs[NSFontAttributeName] = italic_font
            elif span.kind == "code":
                attrs[NSFontAttributeName] = mono_font
                attrs[NSBackgroundColorAttributeName] = code_bg
            elif span.kind == "link":
                attrs[NSForegroundColorAttributeName] = link_color
                ns_url = NSURL.URLWithString_(span.url)
                if ns_url is not None:
                    attrs[NSLinkAttributeName] = ns_url
            _append_raw(span.text, attrs)

    def _append_markdown(md_text: str) -> None:
        blocks = parse_markdown_blocks(md_text)
        for idx, blk in enumerate(blocks):
            is_last = idx == len(blocks) - 1
            nl = "" if is_last else "\n"
            if blk.kind == "blank":
                _append_raw(
                    "\n",
                    {
                        NSFontAttributeName: NSFont.systemFontOfSize_(4.0),
                        NSParagraphStyleAttributeName: _make_para(line_spacing=0.0, para_spacing=2.0),
                    },
                )
            elif blk.kind == "hr":
                _append_raw(
                    "────────────────────────────" + nl,
                    {
                        NSFontAttributeName: NSFont.systemFontOfSize_(8.0),
                        NSForegroundColorAttributeName: divider_color,
                        NSParagraphStyleAttributeName: _make_para(line_spacing=0.0, para_spacing=5.0, para_before=4.0),
                    },
                )
            elif blk.kind == "heading":
                h_font = h1_font if blk.level == 1 else (h2_font if blk.level == 2 else h3_font)
                ps = _make_para(
                    line_spacing=2.5,
                    para_spacing=4.0,
                    para_before=8.0 if idx > 0 else 2.0,
                )
                _append_inline(blk.text, h_font, label_color, ps, force_bold=True)
                if nl:
                    _append_raw(nl, {NSFontAttributeName: h_font, NSParagraphStyleAttributeName: ps})
            elif blk.kind == "bullet":
                base_indent = blk.indent * 16.0
                ps = _make_para(
                    line_spacing=3.0,
                    para_spacing=2.5,
                    first_indent=base_indent + 4.0,
                    head_indent=base_indent + 17.0,
                )
                _append_raw(
                    blk.prefix,
                    {
                        NSFontAttributeName: medium_font,
                        NSForegroundColorAttributeName: secondary_color,
                        NSParagraphStyleAttributeName: ps,
                    },
                )
                _append_inline(blk.text, body_font, label_color, ps)
                if nl:
                    _append_raw(nl, {NSFontAttributeName: body_font, NSParagraphStyleAttributeName: ps})
            elif blk.kind == "ordered":
                base_indent = blk.indent * 16.0
                ps = _make_para(
                    line_spacing=3.0,
                    para_spacing=2.5,
                    first_indent=base_indent + 2.0,
                    head_indent=base_indent + 18.0,
                )
                _append_raw(
                    blk.prefix,
                    {
                        NSFontAttributeName: medium_font,
                        NSForegroundColorAttributeName: secondary_color,
                        NSParagraphStyleAttributeName: ps,
                    },
                )
                _append_inline(blk.text, body_font, label_color, ps)
                if nl:
                    _append_raw(nl, {NSFontAttributeName: body_font, NSParagraphStyleAttributeName: ps})
            elif blk.kind == "quote":
                ps = _make_para(
                    line_spacing=3.0,
                    para_spacing=3.0,
                    first_indent=12.0,
                    head_indent=12.0,
                )
                _append_inline(blk.text, body_font, secondary_color, ps)
                if nl:
                    _append_raw(nl, {NSFontAttributeName: body_font, NSParagraphStyleAttributeName: ps})
            elif blk.kind == "code":
                ps = _make_para(
                    line_spacing=2.5,
                    para_spacing=6.0,
                    para_before=4.0,
                    first_indent=8.0,
                    head_indent=8.0,
                )
                _append_raw(
                    blk.text + nl,
                    {
                        NSFontAttributeName: mono_font,
                        NSForegroundColorAttributeName: label_color,
                        NSBackgroundColorAttributeName: code_bg,
                        NSParagraphStyleAttributeName: ps,
                    },
                )
            else:
                ps = _make_para(line_spacing=3.5, para_spacing=3.5)
                _append_inline(blk.text, body_font, label_color, ps)
                if nl:
                    _append_raw(nl, {NSFontAttributeName: body_font, NSParagraphStyleAttributeName: ps})

    all_entries = list(entries)
    if streaming_reply:
        all_entries.append(("assistant", streaming_reply))

    for i, (role, text) in enumerate(all_entries):
        if i > 0:
            _append_raw(
                "\n\n",
                {
                    NSFontAttributeName: NSFont.systemFontOfSize_(6.0),
                    NSParagraphStyleAttributeName: _make_para(line_spacing=0.0, para_spacing=6.0),
                },
            )
        if role == "user":
            ps_hdr = _make_para(line_spacing=1.5, para_spacing=2.0)
            _append_raw(
                "你\n",
                {
                    NSFontAttributeName: role_user_font,
                    NSForegroundColorAttributeName: secondary_color,
                    NSParagraphStyleAttributeName: ps_hdr,
                },
            )
            _append_raw(
                text,
                {
                    NSFontAttributeName: medium_font,
                    NSForegroundColorAttributeName: label_color,
                    NSParagraphStyleAttributeName: _make_para(line_spacing=3.0, para_spacing=2.0),
                },
            )
        else:
            ps_hdr = _make_para(line_spacing=1.5, para_spacing=3.0)
            _append_raw(
                "露西\n",
                {
                    NSFontAttributeName: role_ai_font,
                    NSForegroundColorAttributeName: NSColor.systemBlueColor(),
                    NSParagraphStyleAttributeName: ps_hdr,
                },
            )
            _append_markdown(text)

    return out
