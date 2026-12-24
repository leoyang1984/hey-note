"""Zero-latency Obsidian Markdown quick-note writer and reader for hey-note."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re

DEFAULT_FALLBACK_INBOX = Path.home() / "Documents" / "HeyNote-Inbox.md"

_TRAILING_NOTE_CMD_RE = re.compile(
    r"[\s,，。.!！?？:：;；、]*"
    r"(?:请帮我记录|请帮我进入|请帮我记一下|帮我记录一下|帮我记录|帮我进入|帮我记一下|帮我记下来|记下来|记录一下|记一下|存进笔记|存到笔记|写进笔记|记进笔记)"
    r"[\s,，。.!！?？:：;；、]*$"
)


def _check_volume_mounted(target_path: Path) -> None:
    """Fail fast if target points to an unmounted external volume under /Volumes."""
    parts = target_path.parts
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "Volumes":
        volume_root = Path(parts[0]) / parts[1] / parts[2]
        if not volume_root.exists():
            raise OSError(f"外部硬盘 {parts[2]} 未挂载，无法访问笔记文件")


def strip_note_command_tail(text: str) -> str:
    """Remove trailing dictation command phrases like '请帮我记录' or ASR typo '请帮我进入'."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    stripped = _TRAILING_NOTE_CMD_RE.sub("", cleaned).strip()
    return stripped or cleaned


def resolve_note_path(
    configured_path: str,
    now: datetime | None = None,
) -> tuple[Path, bool]:
    """Resolve target Markdown file path. Returns (path, is_custom_configured)."""
    raw = (configured_path or "").strip()
    if not raw:
        return DEFAULT_FALLBACK_INBOX, False
    ts = now or datetime.now()
    date_str = ts.strftime("%Y-%m-%d")
    expanded = raw.replace("{date}", date_str)
    return Path(expanded).expanduser(), True


def read_today_notes(
    configured_path: str = "",
    now: datetime | None = None,
    max_chars: int = 2000,
) -> tuple[Path, str, bool]:
    """Read today's note file from disk so replies stay 100% grounded."""
    ts = now or datetime.now()
    target_path, _ = resolve_note_path(configured_path, now=ts)
    _check_volume_mounted(target_path)
    if not target_path.is_file():
        return target_path, "", False
    text = target_path.read_text(encoding="utf-8")
    if max_chars > 0 and len(text) > max_chars:
        text = text[-max_chars:]
    return target_path, text, True


def append_quick_note(
    content: str,
    configured_path: str = "",
    now: datetime | None = None,
    note_format: str = "bullet",
) -> tuple[Path, str, bool]:
    """Append a timestamped Markdown entry to a daily note or single inbox file."""
    body = content.strip()
    if not body:
        raise ValueError("Quick note content cannot be empty")

    ts = now or datetime.now()
    date_str = ts.strftime("%Y-%m-%d")
    time_str = ts.strftime("%H:%M")
    time_sec_str = ts.strftime("%H:%M:%S")
    fmt = note_format.strip().lower() if note_format else "bullet"

    is_daily_template = "{date}" in (configured_path or "")
    target_path, is_custom = resolve_note_path(configured_path, now=ts)
    _check_volume_mounted(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "heading":
        entry = f"## {time_sec_str}\n\n{body}"
    else:
        lines = body.splitlines()
        if len(lines) == 1:
            entry = f"- {time_str} {lines[0].strip()}"
        else:
            cont = "\n".join(f"  {ln.rstrip()}" for ln in lines[1:])
            entry = f"- {time_str} {lines[0].strip()}\n{cont}"

    existing = ""
    if target_path.exists():
        existing = target_path.read_text(encoding="utf-8")

    chunks: list[str] = []
    if not existing.strip():
        if is_daily_template:
            if fmt == "heading":
                chunks.append("\n")
            else:
                chunks.append(f"# {date_str}\n\n")
        else:
            chunks.append("# Hey Note 速记收件箱\n\n")
            if fmt != "heading":
                chunks.append(f"## {date_str}\n\n")
    else:
        chunks.append(existing)
        if not existing.endswith("\n"):
            chunks.append("\n")
        if fmt == "heading":
            if not existing.endswith("\n\n"):
                chunks.append("\n")
        elif not is_daily_template:
            heading = f"## {date_str}"
            if not any(line.strip() == heading for line in existing.splitlines()):
                if not existing.endswith("\n\n"):
                    chunks.append("\n")
                chunks.append(f"{heading}\n\n")

    chunks.append(f"{entry}\n")
    target_path.write_text("".join(chunks), encoding="utf-8")
    return target_path, entry, is_custom
