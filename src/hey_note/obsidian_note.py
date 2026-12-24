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


_FILENAME_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_ENTRY_SPLIT_RE = re.compile(r"(?=^##\s+|\n-\s+\d{2}:\d{2}\s+)", re.MULTILINE)


def search_recent_notes(
    query: str = "",
    configured_path: str = "",
    days: int = 7,
    now: datetime | None = None,
    max_files: int = 20,
    max_chars: int = 2400,
) -> dict[str, object]:
    """Search or list recent Obsidian Markdown notes in the configured note directory."""
    ts = now or datetime.now()
    base_dir = resolve_note_path(configured_path, now=ts)[0].parent
    _check_volume_mounted(base_dir)
    if not base_dir.is_dir():
        return {
            "ok": True,
            "directory": base_dir.name,
            "days": max(1, min(30, int(days))),
            "query": query.strip(),
            "count": 0,
            "matches": [],
        }

    clamped_days = max(1, min(30, int(days)))
    cutoff_date = ts.date().toordinal() - (clamped_days - 1)
    cutoff_ts = ts.timestamp() - clamped_days * 86400

    candidates: list[tuple[float, Path]] = []
    for path in base_dir.iterdir():
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() != ".md":
            continue
        m_date = _FILENAME_DATE_RE.search(path.name)
        in_window = False
        sort_key = 0.0
        if m_date:
            try:
                file_date = datetime.strptime(m_date.group(1), "%Y-%m-%d").date()
                if file_date.toordinal() >= cutoff_date and file_date.toordinal() <= ts.date().toordinal() + 1:
                    in_window = True
                    sort_key = float(file_date.toordinal())
            except ValueError:
                pass
        if not in_window:
            try:
                mtime = path.stat().st_mtime
                if mtime >= cutoff_ts:
                    in_window = True
                    sort_key = mtime / 86400.0
            except OSError:
                continue
        if in_window:
            candidates.append((sort_key, path))

    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    needle = query.strip().lower()
    tokens = [tok for tok in re.split(r"[\s,，。、/]+", needle) if tok]

    matches: list[dict[str, str]] = []
    used_chars = 0
    for _score, path in candidates[:max_files]:
        if used_chars >= max_chars:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue

        if not tokens:
            snippet = text[-300:] if len(text) > 300 else text
            matches.append({"file": path.name, "snippet": snippet})
            used_chars += len(snippet)
            continue

        blocks = [b.strip() for b in _ENTRY_SPLIT_RE.split(text) if b.strip()]
        for block in blocks:
            low = block.lower()
            if needle in low or all(tok in low for tok in tokens):
                snippet = block[:320]
                matches.append({"file": path.name, "snippet": snippet})
                used_chars += len(snippet)
                if used_chars >= max_chars or len(matches) >= 8:
                    break
        if len(matches) >= 8:
            break

    return {
        "ok": True,
        "directory": base_dir.name,
        "days": clamped_days,
        "query": query.strip(),
        "count": len(matches),
        "matches": matches,
    }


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
