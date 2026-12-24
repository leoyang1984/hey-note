"""Lightweight plain-text personal memory loader for hey-note."""

from __future__ import annotations

from pathlib import Path

from .config import PROJECT_ROOT

DEFAULT_MEMORY_FILENAME = "memory.md"
DEFAULT_MEMORY_MAX_CHARS = 1200


def resolve_memory_path(
    configured_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve the active personal memory Markdown path."""
    if configured_path is not None:
        return configured_path.expanduser()
    return project_root / DEFAULT_MEMORY_FILENAME


def load_personal_memory(
    configured_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    max_chars: int = DEFAULT_MEMORY_MAX_CHARS,
) -> tuple[str, Path, bool]:
    """Load and safely cap personal memory text.

    Returns (text, resolved_path, truncated). Missing or unreadable files return "".
    """
    path = resolve_memory_path(configured_path, project_root=project_root)
    if not path.is_file():
        return "", path, False
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return "", path, False
    if not raw:
        return "", path, False
    if max_chars > 0 and len(raw) > max_chars:
        cut = raw.rfind("\n", 0, max_chars)
        trimmed = raw[:cut].rstrip() if cut > max_chars // 2 else raw[:max_chars].rstrip()
        return trimmed, path, True
    return raw, path, False
