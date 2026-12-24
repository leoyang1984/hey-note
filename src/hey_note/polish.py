"""Scene-aware dictation polishing and Hex-compatible vocabulary normalization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import TYPE_CHECKING

from .config import PROJECT_ROOT

if TYPE_CHECKING:
    from .llm import DeepSeekBrain

_CONTENT_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’()（）\[\]【】]")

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


class VocabularyStore:
    """Loads Hex v6-compatible vocabulary JSON and applies safe local normalizations."""

    def __init__(self, vocabulary_path: Path | None = None) -> None:
        self.source_path: Path | None = None
        self.entries: tuple[VocabularyEntry, ...] = self._load(vocabulary_path)
        # Precompute non-ASCII (CJK/mixed) alias replacements longest-first.
        # Pure-ASCII aliases (e.g. "Scale" -> "skill") are intentionally NOT replaced
        # blindly to avoid "词表抢词" over-triggering; they are passed to the LLM as hints.
        pairs: list[tuple[re.Pattern[str], str, int]] = []
        for entry in self.entries:
            for alias in entry.sounds_like:
                cleaned = alias.strip()
                if not cleaned or cleaned.isascii():
                    continue
                pattern = re.compile(re.escape(cleaned), re.IGNORECASE)
                pairs.append((pattern, entry.term, len(cleaned)))
        pairs.sort(key=lambda item: item[2], reverse=True)
        self._local_patterns: tuple[tuple[re.Pattern[str], str], ...] = tuple(
            (pat, term) for pat, term, _ in pairs
        )

    @staticmethod
    def _resolve_file(vocabulary_path: Path | None) -> Path | None:
        candidates: list[Path] = []
        if vocabulary_path is not None:
            candidates.append(vocabulary_path)
        candidates.append(PROJECT_ROOT / "vocabulary.json")
        candidates.append(PROJECT_ROOT / "vocabulary.example.json")
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _load(self, vocabulary_path: Path | None) -> tuple[VocabularyEntry, ...]:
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
                        raw_sounds = item.get("sounds_like") or []
                        sounds = tuple(
                            str(s).strip()
                            for s in raw_sounds
                            if isinstance(s, str) and s.strip()
                        )
                        loaded.append(VocabularyEntry(term=term, sounds_like=sounds))
                    if loaded:
                        self.source_path = resolved
                        return tuple(loaded)
            except Exception:
                pass
        return tuple(
            VocabularyEntry(term=term, sounds_like=sounds)
            for term, sounds in _BUILTIN_VOCABULARY
        )

    def apply_local_replacements(self, text: str) -> str:
        result = text
        for pattern, term in self._local_patterns:
            result = pattern.sub(term, result)
        return result

    def domain_vocabulary_str(self) -> str:
        return ", ".join(entry.term for entry in self.entries)

    def sounds_like_hints_str(self) -> str:
        hints: list[str] = []
        for entry in self.entries:
            if entry.sounds_like:
                aliases = "/".join(entry.sounds_like)
                hints.append(f"{aliases}→{entry.term}")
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
            return out, {"scene": scene, "used_llm": False, "ms": 0}

        t0 = time.perf_counter()
        prompt = build_polish_system_prompt(scene, self.vocab)
        try:
            polished = self.brain.polish_text(local_text, prompt, timeout=8.0)
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if polished:
                if local_text.isascii() and polished.endswith("。"):
                    polished = polished[:-1]
                return polished, {"scene": scene, "used_llm": True, "ms": elapsed_ms}
            return local_text, {"scene": scene, "used_llm": True, "ms": elapsed_ms}
        except Exception:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return local_text, {
                "scene": scene,
                "used_llm": False,
                "ms": elapsed_ms,
                "fallback": True,
            }
