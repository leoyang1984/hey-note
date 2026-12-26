"""Zero-latency Obsidian Markdown quick-note writer and reader for hey-note."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
import threading
import time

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


def _normalize_tags(tags: Iterable[str] | None) -> list[str]:
    if not tags:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        clean = str(raw).strip().lstrip("#").strip()
        clean = re.sub(r"\s+", "", clean)
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            out.append(f"#{clean}")
    return out


_TAG_LINE_RE = re.compile(r"^(?:#[^\s#]+)(?:\s+#[^\s#]+)*$")


def _sanitize_source_title(raw: str, max_chars: int = 60) -> str:
    title = re.sub(r"\s+", " ", raw).strip()
    if not title:
        return ""
    title = re.sub(r"^(?:\(\d+\)|\[\d+\])\s*", "", title).strip()
    if max_chars > 1 and len(title) > max_chars:
        title = title[: max_chars - 1].rstrip(" ,，。:：;；\"'“”") + "…"
    return title.replace("[", r"\[").replace("]", r"\]")


def _split_trailing_tag_line(entry: str, note_format: str) -> tuple[str, str]:
    if note_format == "heading":
        idx = entry.rfind("\n\n")
        if idx != -1:
            tail = entry[idx + 2 :].strip()
            if _TAG_LINE_RE.match(tail):
                return entry[:idx], tail
    return entry, ""


def _format_source_line(source_title: str = "", source_url: str = "", source_app: str = "") -> str:
    title = _sanitize_source_title(source_title)
    url = source_url.strip()
    app = source_app.strip()
    if title and url:
        head = f"[{title}]({url})"
    elif url:
        head = url
    elif title:
        head = title
    else:
        head = ""
    if head and app:
        return f"{head} · {app}"
    return head or app


_LEADING_ANNOTATION_RE = re.compile(r"^(?:\*\*|__)?批注(?:\*\*|__)?\s*[:：]\s*")


def _strip_annotation_prefix(text: str) -> str:
    stripped = _LEADING_ANNOTATION_RE.sub("", text.strip()).strip()
    return stripped or text.strip()


def format_note_body(
    content: str = "",
    *,
    quote: str = "",
    source_title: str = "",
    source_url: str = "",
    source_app: str = "",
    tags: Iterable[str] | None = None,
) -> str:
    """Build clean Markdown note body supporting verbatim quotes, provenance, annotations, and tags."""
    q = quote.strip()
    c = content.strip()
    source_line = _format_source_line(source_title, source_url, source_app)
    tag_list = _normalize_tags(tags)
    parts: list[str] = []

    if q:
        q_lines = [f"> {line}" if line.strip() else ">" for line in q.splitlines()]
        if source_line:
            q_lines.append(">")
            q_lines.append(f"> — 来源：{source_line}")
        parts.append("\n".join(q_lines))
        if c:
            if "\n" in c:
                parts.append(c)
            else:
                parts.append(f"**批注**：{_strip_annotation_prefix(c)}")
    else:
        if c:
            parts.append(c)
        if source_line:
            parts.append(f"来源：{source_line}")

    if tag_list:
        parts.append(" ".join(tag_list))

    return "\n\n".join(parts).strip()


@dataclass
class LastNoteRecord:
    path: Path
    entry: str
    created_at: float
    note_format: str
    preview: str


class LastNoteTracker:
    """Tracks the most recent note entry written in this session for safe modify/delete."""

    def __init__(
        self,
        window_sec: float = 1800.0,
        now_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_sec = window_sec
        self._now = now_fn
        self._lock = threading.Lock()
        self._record: LastNoteRecord | None = None

    def record(
        self,
        path: Path,
        entry: str,
        note_format: str = "bullet",
        preview: str = "",
    ) -> None:
        with self._lock:
            self._record = LastNoteRecord(
                path=path,
                entry=entry,
                created_at=self._now(),
                note_format=(note_format or "bullet").strip().lower(),
                preview=(preview or entry).strip()[:80],
            )

    def latest_timestamp(self) -> float | None:
        with self._lock:
            rec = self._record
            if rec is None or (self._now() - rec.created_at) > self.window_sec:
                return None
            return rec.created_at

    def get_active(self) -> LastNoteRecord | None:
        with self._lock:
            rec = self._record
            if rec is None or (self._now() - rec.created_at) > self.window_sec:
                self._record = None
                return None
            return rec

    def modify_last(
        self,
        action: str,
        *,
        content: str = "",
        tags: Iterable[str] | None = None,
    ) -> dict[str, object]:
        act = (action or "").strip().lower()
        if act not in ("append", "add_tags", "replace", "delete"):
            return {"ok": False, "error": f"unsupported_action:{act}"}

        with self._lock:
            rec = self._record
            if rec is None:
                return {"ok": False, "reason": "no_recent_note"}
            if (self._now() - rec.created_at) > self.window_sec:
                self._record = None
                return {"ok": False, "reason": "window_expired"}

            _check_volume_mounted(rec.path)
            if not rec.path.is_file():
                return {"ok": False, "reason": "note_file_missing"}

            full_text = rec.path.read_text(encoding="utf-8")
            trimmed_full = full_text.rstrip()
            old_entry = rec.entry.rstrip()
            if not old_entry or not trimmed_full.endswith(old_entry):
                return {"ok": False, "reason": "note_modified_externally"}

            prefix = trimmed_full[: len(trimmed_full) - len(old_entry)]

            if act == "delete":
                new_full = prefix.rstrip("\n")
                new_full = (new_full + "\n") if new_full else ""
                rec.path.write_text(new_full, encoding="utf-8")
                deleted_preview = rec.preview
                self._record = None
                return {
                    "ok": True,
                    "action": "delete",
                    "file": rec.path.name,
                    "deleted_preview": deleted_preview,
                }

            if act == "append":
                note = content.strip()
                if not note:
                    return {"ok": False, "error": "empty_append_content"}
                sep = "\n\n" if rec.note_format == "heading" else "\n  "
                addition = (
                    f"**批注**：{_strip_annotation_prefix(note)}"
                    if (rec.note_format == "heading" and "\n" not in note)
                    else note
                )
                body_part, existing_tag_line = _split_trailing_tag_line(old_entry, rec.note_format)
                if existing_tag_line:
                    new_entry = f"{body_part}\n\n{addition}\n\n{existing_tag_line}"
                else:
                    new_entry = f"{old_entry}{sep}{addition}"
            elif act == "add_tags":
                tag_list = _normalize_tags(tags)
                if not tag_list and content.strip():
                    tag_list = _normalize_tags(re.split(r"[\s,，、;；]+", content.strip()))
                if not tag_list:
                    return {"ok": False, "error": "empty_tags"}
                existing_low = set(re.findall(r"#[^\s#]+", old_entry.lower()))
                fresh = [t for t in tag_list if t.lower() not in existing_low]
                if not fresh:
                    return {
                        "ok": True,
                        "action": "add_tags",
                        "file": rec.path.name,
                        "tags": tag_list,
                        "unchanged": True,
                    }
                tag_line = " ".join(fresh)
                body_part, existing_tag_line = _split_trailing_tag_line(old_entry, rec.note_format)
                if existing_tag_line:
                    new_entry = f"{body_part}\n\n{existing_tag_line} {tag_line}"
                else:
                    sep = "\n\n" if rec.note_format == "heading" else " "
                    new_entry = f"{old_entry}{sep}{tag_line}"
            else:  # replace
                body = content.strip()
                if not body:
                    return {"ok": False, "error": "empty_replace_content"}
                if rec.note_format == "heading":
                    m_head = re.match(r"^(##\s+\d{2}:\d{2}:\d{2}\n\n)", old_entry)
                    header = m_head.group(1) if m_head else ""
                    new_entry = f"{header}{body}"
                else:
                    m_bul = re.match(r"^(-\s+\d{2}:\d{2}\s+)", old_entry)
                    header = m_bul.group(1) if m_bul else ""
                    lines = body.splitlines()
                    if len(lines) == 1:
                        new_entry = f"{header}{lines[0].strip()}"
                    else:
                        cont = "\n".join(f"  {ln.rstrip()}" for ln in lines[1:])
                        new_entry = f"{header}{lines[0].strip()}\n{cont}"

            rec.path.write_text(f"{prefix}{new_entry}\n", encoding="utf-8")
            rec.entry = new_entry
            rec.created_at = self._now()
            rec.preview = new_entry.strip()[:80]
            return {
                "ok": True,
                "action": act,
                "file": rec.path.name,
                "preview": rec.preview,
            }
