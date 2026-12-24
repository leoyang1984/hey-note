"""Zero-latency Obsidian Markdown quick-note writer for hey-note."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

DEFAULT_FALLBACK_INBOX = Path.home() / "Documents" / "HeyNote-Inbox.md"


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
