"""Configurable local YAML command table (apps, URLs, folders, safe system actions)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import DEFAULT_APP_ALIASES, PROJECT_ROOT
from .system_tools import SAFE_SYSTEM_ACTIONS, validate_http_url


@dataclass(frozen=True)
class UrlShortcut:
    name: str
    url: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class FolderShortcut:
    name: str
    path: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionShortcut:
    action: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CommandTable:
    apps: dict[str, tuple[str, ...]]
    urls: tuple[UrlShortcut, ...] = ()
    folders: tuple[FolderShortcut, ...] = ()
    actions: tuple[ActionShortcut, ...] = ()
    source_path: Path | None = None
    errors: tuple[str, ...] = ()

    @property
    def custom_count(self) -> int:
        return len(self.urls) + len(self.folders) + len(self.actions)


def resolve_commands_path(
    configured_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolve commands.yaml path (env override or project root default)."""
    if configured_path is not None:
        return configured_path.expanduser()
    return project_root / "commands.yaml"


def _normalize_aliases(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        val = raw.strip()
        return (val,) if val else ()
    if isinstance(raw, list):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, (str, int, float)):
                continue
            val = str(item).strip()
            key = val.lower()
            if val and key not in seen:
                seen.add(key)
                out.append(val)
        return tuple(out)
    return ()


def _merge_aliases(existing: tuple[str, ...], extra: tuple[str, ...]) -> tuple[str, ...]:
    out = list(existing)
    seen = {item.lower() for item in existing}
    for item in extra:
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return tuple(out)


def load_command_table(
    configured_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    base_apps: dict[str, tuple[str, ...]] | None = None,
) -> CommandTable:
    """Load and validate commands.yaml safely. Falls back cleanly on missing or bad YAML."""
    merged_apps: dict[str, tuple[str, ...]] = dict(
        base_apps if base_apps is not None else DEFAULT_APP_ALIASES
    )
    target = resolve_commands_path(configured_path, project_root)
    if not target.is_file():
        return CommandTable(apps=merged_apps)

    errors: list[str] = []
    try:
        raw_text = target.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except Exception as exc:
        return CommandTable(
            apps=merged_apps,
            source_path=target,
            errors=(f"YAML 解析失败: {exc}",),
        )

    if data is None:
        return CommandTable(apps=merged_apps, source_path=target)
    if not isinstance(data, dict):
        return CommandTable(
            apps=merged_apps,
            source_path=target,
            errors=("commands.yaml 顶层必须是键值映射",),
        )

    # 1. Apps: merge extra aliases or register new canonical macOS app names
    raw_apps = data.get("apps")
    if isinstance(raw_apps, dict):
        for app_name, raw_aliases in raw_apps.items():
            canonical = str(app_name).strip()
            if not canonical:
                continue
            extra = _normalize_aliases(raw_aliases)
            existing = merged_apps.get(canonical, ())
            merged_apps[canonical] = _merge_aliases(existing, extra)
    elif raw_apps is not None:
        errors.append("apps 段必须是映射")

    # 2. URLs: dict or list form, strictly validated to http/https
    urls: list[UrlShortcut] = []
    raw_urls = data.get("urls")
    if isinstance(raw_urls, dict):
        for raw_name, spec in raw_urls.items():
            name = str(raw_name).strip()
            if not name:
                continue
            if isinstance(spec, str):
                raw_url, aliases = spec, ()
            elif isinstance(spec, dict):
                raw_url = str(spec.get("url", "")).strip()
                aliases = _normalize_aliases(spec.get("aliases"))
            else:
                errors.append(f"urls.{name} 格式无效")
                continue
            try:
                clean_url = validate_http_url(raw_url)
            except ValueError as exc:
                errors.append(f"urls.{name} 网址无效: {exc}")
                continue
            urls.append(UrlShortcut(name=name, url=clean_url, aliases=aliases))
    elif isinstance(raw_urls, list):
        for idx, item in enumerate(raw_urls):
            if not isinstance(item, dict):
                errors.append(f"urls[{idx}] 格式无效")
                continue
            name = str(item.get("name", "")).strip()
            raw_url = str(item.get("url", "")).strip()
            aliases = _normalize_aliases(item.get("aliases"))
            if not name or not raw_url:
                errors.append(f"urls[{idx}] 缺少 name 或 url")
                continue
            try:
                clean_url = validate_http_url(raw_url)
            except ValueError as exc:
                errors.append(f"urls[{idx}]({name}) 网址无效: {exc}")
                continue
            urls.append(UrlShortcut(name=name, url=clean_url, aliases=aliases))
    elif raw_urls is not None:
        errors.append("urls 段必须是映射或列表")

    # 3. Folders: dict or list form, expands ~
    folders: list[FolderShortcut] = []
    raw_folders = data.get("folders")
    if isinstance(raw_folders, dict):
        for raw_name, spec in raw_folders.items():
            name = str(raw_name).strip()
            if not name:
                continue
            if isinstance(spec, str):
                raw_path, aliases = spec.strip(), ()
            elif isinstance(spec, dict):
                raw_path = str(spec.get("path", "")).strip()
                aliases = _normalize_aliases(spec.get("aliases"))
            else:
                errors.append(f"folders.{name} 格式无效")
                continue
            if not raw_path:
                errors.append(f"folders.{name} 缺少 path")
                continue
            folders.append(
                FolderShortcut(
                    name=name,
                    path=str(Path(raw_path).expanduser()),
                    aliases=aliases,
                )
            )
    elif isinstance(raw_folders, list):
        for idx, item in enumerate(raw_folders):
            if not isinstance(item, dict):
                errors.append(f"folders[{idx}] 格式无效")
                continue
            name = str(item.get("name", "")).strip()
            raw_path = str(item.get("path", "")).strip()
            aliases = _normalize_aliases(item.get("aliases"))
            if not name or not raw_path:
                errors.append(f"folders[{idx}] 缺少 name 或 path")
                continue
            folders.append(
                FolderShortcut(
                    name=name,
                    path=str(Path(raw_path).expanduser()),
                    aliases=aliases,
                )
            )
    elif raw_folders is not None:
        errors.append("folders 段必须是映射或列表")

    # 4. Safe system actions: strictly checked against SAFE_SYSTEM_ACTIONS
    actions: list[ActionShortcut] = []
    raw_actions = data.get("actions")
    if isinstance(raw_actions, dict):
        for raw_act, raw_aliases in raw_actions.items():
            act = str(raw_act).strip().lower()
            if act not in SAFE_SYSTEM_ACTIONS:
                errors.append(f"未知系统动作已跳过: {act}")
                continue
            aliases = _normalize_aliases(raw_aliases)
            if not aliases:
                continue
            actions.append(ActionShortcut(action=act, aliases=aliases))
    elif isinstance(raw_actions, list):
        for idx, item in enumerate(raw_actions):
            if not isinstance(item, dict):
                errors.append(f"actions[{idx}] 格式无效")
                continue
            act = str(item.get("action", "")).strip().lower()
            if act not in SAFE_SYSTEM_ACTIONS:
                errors.append(f"未知系统动作已跳过: {act}")
                continue
            aliases = _normalize_aliases(item.get("aliases"))
            if not aliases:
                continue
            actions.append(ActionShortcut(action=act, aliases=aliases))
    elif raw_actions is not None:
        errors.append("actions 段必须是映射或列表")

    return CommandTable(
        apps=merged_apps,
        urls=tuple(urls),
        folders=tuple(folders),
        actions=tuple(actions),
        source_path=target,
        errors=tuple(errors),
    )
