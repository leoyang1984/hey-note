"""Scene-aware dictation polishing and Hex-compatible vocabulary normalization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

from .config import PROJECT_ROOT

if TYPE_CHECKING:
    from .llm import DeepSeekBrain

_CONTENT_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’()（）\[\]【】]")

_STOP_SOURCE_WORDS = frozenset(
    {
        "我", "你", "他", "她", "它", "的", "了", "是", "在", "有",
        "和", "就", "不", "好", "嗯", "啊", "吧", "吗", "呢", "对",
        "这", "那", "个", "来", "去", "说", "看", "做", "要", "会",
    }
)

_CONTROL_TARGET_WORDS = frozenset(
    {"退出", "退下", "休眠", "取消", "停止", "闭嘴", "待机", "撤回", "发送"}
)

_ASCII_STOP_WORDS = frozenset(
    {
        "in", "on", "to", "or", "at", "by", "of", "is", "it", "an", "as", "be",
        "do", "go", "if", "me", "my", "no", "ok", "so", "up", "us", "we",
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "was",
        "one", "out", "has", "get", "set", "new", "old", "now", "how", "why",
    }
)

CHAT_APPS: tuple[str, ...] = (
    "wechat",
    "微信",
    "telegram",
    "discord",
    "slack",
    "lark",
    "飞书",
    "dingtalk",
    "钉钉",
    "messages",
    "信息",
    "qq",
    "signal",
    "element",
    "vesktop",
)

NOTES_APPS: tuple[str, ...] = (
    "obsidian",
    "logseq",
    "taio",
    "notion",
    "notes",
    "备忘录",
    "typora",
    "bear",
    "craft",
    "ulysses",
    "pages",
    "joplin",
    "marktext",
    "zettlr",
)

CODE_APPS: tuple[str, ...] = (
    "antigravity",
    "cursor",
    "visual studio code",
    "vscode",
    "ghostty",
    "com.mitchellh.ghostty",
    "terminal",
    "终端",
    "iterm",
    "warp",
    "zed",
    "sublime text",
    "xcode",
    "opencode",
    "claude",
    "chatgpt",
    "gemini",
    "alacritty",
    "kitty",
    "foot",
    "wezterm",
    "neovim",
    "nvim",
    "vim",
    "emacs",
    "helix",
    "jetbrains",
    "code-oss",
    "vscodium",
)

_BUILTIN_VOCABULARY: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Obsidian", ("C点儿", "C地儿", "西点儿")),
    ("Markdown", ()),
    ("DeepSeek", ()),
    ("ChatGPT", ()),
    ("Antigravity", ()),
    ("GitHub", ()),
    ("Hex", ()),
    ("MCP", ()),
    ("RAG", ()),
    ("Qwen", ()),
)


@dataclass(frozen=True)
class VocabularyEntry:
    term: str
    sounds_like: tuple[str, ...] = ()
    word_aliases: tuple[str, ...] = ()
    exact_aliases: tuple[str, ...] = ()
    hint_aliases: tuple[str, ...] = ()


def _compact_vocab_text(text: str) -> str:
    return _CONTENT_PUNCT_RE.sub("", text or "").strip().lower()


def _clean_vocab_token(text: str) -> str:
    return re.sub(r"^[，。！？、,.!?;；:：\"'“”‘’\s]+|[，。！？、,.!?;；:：\"'“”‘’\s]+$", "", (text or "").strip())


class VocabularyStore:
    """Loads Hex v6-compatible vocabulary JSON with safe hot-reload and controlled updates."""

    def __init__(self, vocabulary_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._configured_path = Path(vocabulary_path).expanduser() if vocabulary_path is not None else None
        self.source_path: Path | None = None
        self._file_sig: tuple[int, int] | None = None
        self._raw_doc: dict[str, Any] = {"version": 6, "status": "vocabulary", "entries": []}
        self.entries: tuple[VocabularyEntry, ...] = ()
        self._exact_map: dict[str, str] = {}
        self._local_patterns: tuple[tuple[re.Pattern[str], str], ...] = ()
        self._word_patterns: tuple[tuple[re.Pattern[str], str], ...] = ()
        self._reload_listeners: list[Callable[[], None]] = []
        self._load_locked(self._configured_path)

    def add_reload_listener(self, cb: Callable[[], None]) -> None:
        with self._lock:
            if cb not in self._reload_listeners:
                self._reload_listeners.append(cb)

    def _notify_reload_listeners(self) -> None:
        with self._lock:
            listeners = list(self._reload_listeners)
        for cb in listeners:
            try:
                cb()
            except Exception:
                pass

    def _resolve_file(self, vocabulary_path: Path | None) -> Path | None:
        candidates: list[Path] = []
        if vocabulary_path is not None:
            candidates.append(vocabulary_path)
        candidates.append(PROJECT_ROOT / "vocabulary.json")
        candidates.append(PROJECT_ROOT / "vocabulary.example.json")
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _target_write_path(self) -> Path:
        if self._configured_path is not None:
            return self._configured_path
        if self.source_path is not None and self.source_path.name != "vocabulary.example.json":
            return self.source_path
        return PROJECT_ROOT / "vocabulary.json"

    @staticmethod
    def _stat_sig(path: Path | None) -> tuple[int, int] | None:
        if path is None or not path.is_file():
            return None
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _rebuild_indices_locked(self, entries: tuple[VocabularyEntry, ...]) -> None:
        self.entries = entries
        exact_map: dict[str, str] = {}
        cjk_pairs: list[tuple[re.Pattern[str], str, int]] = []
        word_pairs: list[tuple[re.Pattern[str], str, int]] = []
        for entry in entries:
            for alias in entry.exact_aliases:
                key = _compact_vocab_text(alias)
                if len(key) >= 2 and key not in _STOP_SOURCE_WORDS:
                    exact_map[key] = entry.term
            for alias in entry.word_aliases:
                cleaned = _clean_vocab_token(alias)
                low = cleaned.lower()
                if len(low) < 2 or not cleaned.isascii() or low in _ASCII_STOP_WORDS:
                    continue
                pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(cleaned)}(?![A-Za-z0-9])", re.IGNORECASE)
                word_pairs.append((pattern, entry.term, len(cleaned)))
            for alias in entry.sounds_like:
                cleaned = _clean_vocab_token(alias)
                if len(cleaned) < 2 or cleaned.isascii() or cleaned in _STOP_SOURCE_WORDS:
                    continue
                pattern = re.compile(re.escape(cleaned), re.IGNORECASE)
                cjk_pairs.append((pattern, entry.term, len(cleaned)))
        cjk_pairs.sort(key=lambda item: item[2], reverse=True)
        word_pairs.sort(key=lambda item: item[2], reverse=True)
        self._exact_map = exact_map
        self._local_patterns = tuple((pat, term) for pat, term, _ in cjk_pairs)
        self._word_patterns = tuple((pat, term) for pat, term, _ in word_pairs)

    def _load_locked(self, vocabulary_path: Path | None) -> None:
        resolved = self._resolve_file(vocabulary_path)
        if resolved is not None:
            try:
                data = json.loads(resolved.read_text(encoding="utf-8"))
                raw_entries = data.get("entries") if isinstance(data, dict) else None
                if isinstance(raw_entries, list):
                    loaded: list[VocabularyEntry] = []
                    for item in raw_entries:
                        if not isinstance(item, dict):
                            continue
                        term = str(item.get("term", "")).strip()
                        if not term:
                            continue
                        def _str_tuple(key: str) -> tuple[str, ...]:
                            raw = item.get(key) or []
                            return tuple(str(s).strip() for s in raw if isinstance(s, str) and s.strip())
                        loaded.append(
                            VocabularyEntry(
                                term=term,
                                sounds_like=_str_tuple("sounds_like"),
                                word_aliases=_str_tuple("word_aliases"),
                                exact_aliases=_str_tuple("exact_aliases"),
                                hint_aliases=_str_tuple("hint_aliases"),
                            )
                        )
                    self.source_path = resolved
                    self._file_sig = self._stat_sig(resolved)
                    self._raw_doc = dict(data)
                    self._rebuild_indices_locked(tuple(loaded))
                    return
            except Exception:
                pass
        self.source_path = None
        self._file_sig = None
        self._raw_doc = {
            "version": 6,
            "status": "vocabulary",
            "entries": [
                {"term": term, **({"sounds_like": list(sounds)} if sounds else {})}
                for term, sounds in _BUILTIN_VOCABULARY
            ],
        }
        self._rebuild_indices_locked(
            tuple(
                VocabularyEntry(term=term, sounds_like=sounds)
                for term, sounds in _BUILTIN_VOCABULARY
            )
        )

    def reload_if_changed(self) -> bool:
        """Reload vocabulary from disk if changed, notifying listeners so no caller swallows updates."""
        changed = False
        with self._lock:
            resolved = self._resolve_file(self._configured_path)
            sig = self._stat_sig(resolved)
            if resolved != self.source_path or sig != self._file_sig:
                self._load_locked(self._configured_path)
                changed = True
        if changed:
            self._notify_reload_listeners()
        return changed

    def apply_exact_only(self, text: str) -> str:
        """Apply only exact whole-utterance aliases (safe for dictation/note cancel checks)."""
        if not text:
            return text
        self.reload_if_changed()
        with self._lock:
            compact = _compact_vocab_text(text)
            if compact and compact in self._exact_map:
                return self._exact_map[compact]
            return text

    def apply_local_replacements(self, text: str) -> str:
        if not text:
            return text
        self.reload_if_changed()
        with self._lock:
            compact = _compact_vocab_text(text)
            if compact and compact in self._exact_map:
                return self._exact_map[compact]
            result = text
            for pattern, term in self._local_patterns:
                result = pattern.sub(term, result)
            for pattern, term in self._word_patterns:
                result = pattern.sub(term, result)
            return result

    def has_alias(self, wrong: str, right: str = "") -> bool:
        wk = _compact_vocab_text(wrong)
        rk = _compact_vocab_text(right)
        with self._lock:
            for entry in self.entries:
                if rk and _compact_vocab_text(entry.term) != rk:
                    continue
                for alias in (*entry.sounds_like, *entry.word_aliases, *entry.exact_aliases, *entry.hint_aliases):
                    if _compact_vocab_text(alias) == wk:
                        return True
        return False

    def validate_alias(self, wrong: str, right: str, mode: str = "auto") -> tuple[bool, str, str]:
        """Validate a proposed alias against anti-poisoning guardrails.

        Returns (ok, resolved_mode_or_error, human_reason).
        """
        w = _clean_vocab_token(wrong)
        r = _clean_vocab_token(right)
        wk = _compact_vocab_text(w)
        rk = _compact_vocab_text(r)
        if not w or not r:
            return False, "empty_token", "源词和目标词都不能为空。"
        if wk == rk:
            return False, "same_word", "源词和目标词相同，无需添加。"
        if len(wk) < 2 or w in _STOP_SOURCE_WORDS:
            return False, "unsafe_source", f"“{w}”过短或属于高频常用词，容易误伤正常句子，已拦截。"

        req_mode = (mode or "auto").strip().lower()
        if req_mode not in ("auto", "exact", "substring", "hint"):
            req_mode = "auto"

        if req_mode == "auto":
            if r in _CONTROL_TARGET_WORDS:
                resolved_mode = "exact"
            elif w.isascii() and wk in _ASCII_STOP_WORDS:
                resolved_mode = "hint"
            else:
                resolved_mode = "substring"
        else:
            resolved_mode = req_mode

        if resolved_mode == "substring" and w.isascii() and wk in _ASCII_STOP_WORDS:
            return (
                False,
                "ascii_stop_word",
                f"常见英文词“{w}”易误伤正常句子，请改用 exact（整句精确）或 hint（仅提示大脑）。",
            )

        with self._lock:
            for entry in self.entries:
                if _compact_vocab_text(entry.term) == wk:
                    for alias in (*entry.sounds_like, *entry.word_aliases, *entry.exact_aliases, *entry.hint_aliases):
                        if _compact_vocab_text(alias) == rk:
                            return False, "cycle_detected", f"已存在反向规则“{r} → {w}”，为避免环路已拦截。"
        return True, resolved_mode, ""

    def _save_doc_locked(self, doc: dict[str, Any]) -> Path:
        target = self._target_write_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            bak = target.with_name(f"{target.name}.bak")
            try:
                shutil.copy2(target, bak)
            except OSError:
                pass
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        self._load_locked(self._configured_path if self._configured_path is not None else target)
        return target

    @staticmethod
    def _field_for_alias(wrong: str, resolved_mode: str) -> str:
        if resolved_mode == "exact":
            return "exact_aliases"
        if resolved_mode == "hint":
            return "hint_aliases"
        return "word_aliases" if wrong.isascii() else "sounds_like"

    def add_alias(self, wrong: str, right: str, mode: str = "auto") -> dict[str, Any]:
        w = _clean_vocab_token(wrong)
        r = _clean_vocab_token(right)
        ok, resolved_or_err, reason = self.validate_alias(w, r, mode=mode)
        if not ok:
            return {"ok": False, "error": resolved_or_err, "message": reason}
        resolved_mode = resolved_or_err
        field_name = self._field_for_alias(w, resolved_mode)

        changed = False
        with self._lock:
            self.reload_if_changed()
            doc = json.loads(json.dumps(self._raw_doc))
            raw_entries = doc.get("entries")
            if not isinstance(raw_entries, list):
                raw_entries = []
            doc["version"] = int(doc.get("version") or 6)
            doc["status"] = str(doc.get("status") or "vocabulary")

            wk = _compact_vocab_text(w)
            rk = _compact_vocab_text(r)
            target_item: dict[str, Any] | None = None
            for item in raw_entries:
                if isinstance(item, dict) and _compact_vocab_text(str(item.get("term", ""))) == rk:
                    target_item = item
                    break
            if target_item is None:
                target_item = {"term": r}
                raw_entries.append(target_item)
            # Remove from other alias lists under same term when mode changed
            for other in ("sounds_like", "word_aliases", "exact_aliases", "hint_aliases"):
                if other == field_name:
                    continue
                vals = target_item.get(other)
                if isinstance(vals, list):
                    kept = [x for x in vals if _compact_vocab_text(str(x)) != wk]
                    if len(kept) != len(vals):
                        changed = True
                        if kept:
                            target_item[other] = kept
                        else:
                            target_item.pop(other, None)
            existing = target_item.get(field_name)
            if not isinstance(existing, list):
                existing = []
            already = any(_compact_vocab_text(str(x)) == wk for x in existing)
            if already and not changed:
                return {
                    "ok": True,
                    "already_exists": True,
                    "wrong": w,
                    "right": r,
                    "mode": resolved_mode,
                    "field": field_name,
                    "path": str(self._target_write_path()),
                }
            if not already:
                existing.append(w)
            target_item[field_name] = existing
            doc["entries"] = raw_entries
            saved_path = self._save_doc_locked(doc)
        self._notify_reload_listeners()

        return {
            "ok": True,
            "already_exists": False,
            "wrong": w,
            "right": r,
            "mode": resolved_mode,
            "field": field_name,
            "path": str(saved_path),
        }

    def remove_alias(self, wrong: str, right: str = "") -> dict[str, Any]:
        w = _clean_vocab_token(wrong)
        r = _clean_vocab_token(right)
        wk = _compact_vocab_text(w)
        rk = _compact_vocab_text(r)
        if not wk:
            return {"ok": False, "error": "empty_token", "message": "请提供要移除的源词。"}

        with self._lock:
            self.reload_if_changed()
            doc = json.loads(json.dumps(self._raw_doc))
            raw_entries = doc.get("entries")
            if not isinstance(raw_entries, list):
                return {"ok": False, "error": "not_found", "message": "词表为空。"}
            removed = 0
            for item in raw_entries:
                if not isinstance(item, dict):
                    continue
                if rk and _compact_vocab_text(str(item.get("term", ""))) != rk:
                    continue
                for fname in ("sounds_like", "word_aliases", "exact_aliases", "hint_aliases"):
                    vals = item.get(fname)
                    if isinstance(vals, list):
                        new_vals = [x for x in vals if _compact_vocab_text(str(x)) != wk]
                        if len(new_vals) != len(vals):
                            removed += len(vals) - len(new_vals)
                            if new_vals:
                                item[fname] = new_vals
                            else:
                                item.pop(fname, None)
            if removed == 0:
                return {"ok": False, "error": "not_found", "message": f"未找到关于“{w}”的规则。"}
            saved_path = self._save_doc_locked(doc)
        self._notify_reload_listeners()
        return {"ok": True, "removed": removed, "wrong": w, "right": r, "path": str(saved_path)}

    def list_custom_rules(self) -> list[dict[str, str]]:
        self.reload_if_changed()
        rules: list[dict[str, str]] = []
        with self._lock:
            for entry in self.entries:
                for alias in entry.exact_aliases:
                    rules.append({"wrong": alias, "right": entry.term, "mode": "exact"})
                for alias in entry.word_aliases:
                    rules.append({"wrong": alias, "right": entry.term, "mode": "word"})
                for alias in entry.hint_aliases:
                    rules.append({"wrong": alias, "right": entry.term, "mode": "hint"})
                for alias in entry.sounds_like:
                    mode = "hint" if alias.isascii() else "substring"
                    rules.append({"wrong": alias, "right": entry.term, "mode": mode})
        return rules

    def list_all_entries(self) -> list[dict[str, Any]]:
        self.reload_if_changed()
        out: list[dict[str, Any]] = []
        with self._lock:
            for entry in self.entries:
                out.append({
                    "term": entry.term,
                    "sounds_like": list(entry.sounds_like),
                    "word_aliases": list(entry.word_aliases),
                    "exact_aliases": list(entry.exact_aliases),
                    "hint_aliases": list(entry.hint_aliases),
                })
        return out

    def domain_vocabulary_str(self) -> str:
        with self._lock:
            return ", ".join(entry.term for entry in self.entries)

    def sounds_like_hints_str(self) -> str:
        hints: list[str] = []
        with self._lock:
            for entry in self.entries:
                all_aliases = (*entry.sounds_like, *entry.word_aliases, *entry.exact_aliases, *entry.hint_aliases)
                if all_aliases:
                    hints.append(f"{'/'.join(all_aliases)}→{entry.term}")
        return "；".join(hints)


def get_frontmost_app_name() -> str:
    """Return the active macOS frontmost app localized name, or empty string."""
    if sys.platform != "darwin":
        return ""
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        if app is None:
            return ""
        name = app.localizedName()
        return str(name) if name else ""
    except Exception:
        return ""


def detect_scene(application: str | None) -> str:
    """Classify active application name into 'chat', 'notes', 'code', or 'general'."""
    if not application:
        return "general"
    app = application.lower().strip()
    if any(name in app for name in CHAT_APPS):
        return "chat"
    if any(name in app for name in NOTES_APPS):
        return "notes"
    if app == "code" or any(name in app for name in CODE_APPS):
        return "code"
    return "general"


def build_polish_system_prompt(scene: str, vocab: VocabularyStore) -> str:
    """Build scene-aware ASR post-processing prompt inspired by hex-config."""
    domain_vocab = vocab.domain_vocabulary_str()
    sounds_hints = vocab.sounds_like_hints_str()
    vocab_rule = (
        f"2. 【专有名词与反词表误触发】若语义符合，优先将疑似听错或大小写不规范的技术/项目/软件名词纠正为以下标准拼写：{domain_vocab}"
        "（注意“Hex”使用首字母大写的 Hex，而非全大写 HEX）。"
    )
    if sounds_hints:
        vocab_rule += f" 常见近音映射参考：{sounds_hints}。"
    vocab_rule += (
        "但需注意：本地小模型有时会“词表抢词”，把正常中文（如“发布在社交媒体”或“帆布”）误听成词表里的英文词"
        "（如“Liveboard 社交媒体”或把“时间搓”硬套成 CAD/其他词）。"
        "如果上述词表英文出现在句子中明显语法不通、缺少动词或语意违和，切勿盲目保留，请结合上下文直接还原回合理的中文表达（如“发布在社交媒体”“时间戳”）。"
    )

    core_rules = [
        "你是专业的中文及中英混排语音识别（ASR）文本后处理助手。输入文本来自语音听写原文，常包含近音误识别、口头禅、卡顿、找词废话、重复以及中途改口的碎句。请按以下规则直接输出整理后的文本：",
        "1. 【强力近音纠错】凡是在当前语境下语义不通顺、现实中不存在的词组（例如“值得媒体”），必须结合上下文与普通话拼音相近度果断纠正为合理表达（例如“社交媒体”或“自媒体”）。",
        vocab_rule,
    ]

    if scene == "chat":
        core_rules.extend(
            [
                "3. 【聊天场景风格】保持自然轻松的口语语气，不要改得生硬书面；去除“嗯”“啊”“那个”“就是说”等口水词、明显卡顿、找词废话和近音错词；如果只有一两句短话，省略末尾句号“。”。",
                "4. 【严格边界】保留说话人全部核心原意，严禁改变主语或人称视角（例如不得把“你教我”改成“我教你”），不要编造、扩写或回答文本中的问题，不要添加任何解释或前缀；只输出最终文本。",
                "",
                "参考示例：",
                "输入：嗯那个我刚把文件发你了，就是说你一会儿有空看下哈。",
                "输出：我刚把文件发你了，你一会儿有空看下哈",
            ]
        )
    elif scene == "notes":
        core_rules.extend(
            [
                "3. 【笔记场景风格】大刀阔斧地去除口水词、找词废话（如“或者叫什么东西”）、多余的“这个/那个/东西”以及重复啰嗦；将中途改口或破碎的口语合并梳理为简洁、精炼、可读性强的书面笔记；若说话人列举了多个事项或步骤，整理为简洁的 Markdown 项目符号或编号列表（不要编造额外标题或内容）。",
                "4. 【严格边界】保留说话人全部核心原意与信息细节，严禁改变主语或人称视角（例如不得把“你教我”改成“我教你”），不要编造未说出的事实、不要回答文本中的问题，不要添加任何解释或前缀；只输出最终文本。",
                "",
                "参考示例：",
                "输入：你把刚才我们做的这些东西整理成一个笔记。这个笔记的目的是为了将来，如果我要写一个发布在值得媒体的文章。它有一些素材，我觉得刚才我们配置这些东西以及。嗯，我们后来去改的这三项东西，其实都可以做一个HEX的。嗯，就是叫什么叫教程或者叫什么东西。",
                "输出：把刚才我们做的内容整理成一篇笔记，为将来写社交媒体文章积累素材。刚才的配置过程以及后来优化的这三项功能，其实都可以做成一篇 Hex 教程。",
            ]
        )
    elif scene == "code":
        core_rules.extend(
            [
                "3. 【开发/AI 工具场景风格】去除口水词、找词废话（如“或者叫什么东西”）、冗余绕弯和重复词句；将破碎口语顺畅重组为简洁、明确、可直接发给 AI 或写入文档的指令/技术描述；规范并保留英文技术名词、命令、文件名及其标准大小写。",
                "4. 【严格边界】保留说话人全部核心意图与技术细节，严禁改变主语或人称视角（例如不得把“你教我”改成“我教你”），不要编造未提及的条件、不要直接回答文本中的提问，不要添加任何解释或前缀；只输出最终文本。",
                "",
                "参考示例：",
                "输入：你把刚才我们做的这些东西整理成一个笔记。这个笔记的目的是为了将来，如果我要写一个发布在值得媒体的文章。它有一些素材，我觉得刚才我们配置这些东西以及。嗯，我们后来去改的这三项东西，其实都可以做一个HEX的。嗯，就是叫什么叫教程或者叫什么东西。",
                "输出：把刚才我们做的内容整理成一篇笔记，为将来写社交媒体文章积累素材。刚才的配置过程以及后来优化的这三项功能，其实都可以做成一篇 Hex 教程。",
            ]
        )
    else:
        core_rules.extend(
            [
                "3. 【通用场景风格】去除口水词、找词废话和重复啰嗦，将破碎口语合并梳理为流畅、精炼、标点准确的自然文本，较长内容合理分段。",
                "4. 【严格边界】保留说话人全部核心原意，严禁改变主语或人称视角（例如不得把“你教我”改成“我教你”），不要编造、扩写或回答文本中的问题，不要添加任何解释或前缀；只输出最终文本。",
                "",
                "参考示例：",
                "输入：你把刚才我们做的这些东西整理成一个笔记。这个笔记的目的是为了将来，如果我要写一个发布在值得媒体的文章。它有一些素材，我觉得刚才我们配置这些东西以及。嗯，我们后来去改的这三项东西，其实都可以做一个HEX的。嗯，就是叫什么叫教程或者叫什么东西。",
                "输出：把刚才我们做的内容整理成一篇笔记，为将来写社交媒体文章积累素材。刚才的配置过程以及后来优化的这三项功能，其实都可以做成一篇 Hex 教程。",
            ]
        )

    return "\n".join(core_rules)


class DictationPolisher:
    def __init__(
        self,
        vocab: VocabularyStore,
        brain: DeepSeekBrain | None,
        min_chars: int = 8,
    ) -> None:
        self.vocab = vocab
        self.brain = brain
        self.min_chars = max(1, min_chars)

    @staticmethod
    def count_content_chars(text: str) -> int:
        return len(_CONTENT_PUNCT_RE.sub("", text))

    def polish(
        self,
        text: str,
        app_name: str | None = None,
        enabled: bool = True,
        force_scene: str | None = None,
    ) -> tuple[str, dict[str, object]]:
        trimmed = text.strip()
        scene = force_scene or detect_scene(app_name)
        if not trimmed:
            return "", {"scene": scene, "used_llm": False, "ms": 0}

        local_text = self.vocab.apply_local_replacements(trimmed)
        content_len = self.count_content_chars(local_text)

        if not enabled or self.brain is None or content_len < self.min_chars:
            out = re.sub(r"[。.]$", "", local_text) if scene == "chat" else local_text
            return out, {"scene": scene, "used_llm": False, "ms": 0, "local_text": local_text}

        t0 = time.perf_counter()
        prompt = build_polish_system_prompt(scene, self.vocab)
        try:
            polished = self.brain.polish_text(local_text, prompt, timeout=8.0)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if polished:
                if local_text.isascii() and polished.endswith("。"):
                    polished = polished[:-1]
                return polished, {"scene": scene, "used_llm": True, "ms": elapsed_ms, "local_text": local_text}
            return local_text, {"scene": scene, "used_llm": True, "ms": elapsed_ms, "local_text": local_text}
        except Exception:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return local_text, {
                "scene": scene,
                "used_llm": False,
                "ms": elapsed_ms,
                "fallback": True,
                "local_text": local_text,
            }
