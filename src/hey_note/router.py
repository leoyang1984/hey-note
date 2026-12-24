"""Zero-latency deterministic local intent router for hey-note."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
import subprocess
import sys

from .config import DEFAULT_APP_ALIASES

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:hey\s*,?\s*note(?:ote)?|hi\s*,?\s*note(?:ote)?|heynote|hey\s*,?\s*not|hey\s*,?\s*node|hay\s*,?\s*note|re\s*,?\s*note|ha\s*,?\s*note(?:ote)?|は\s*,?\s*note(?:ote)?|嘿\s*note|嗨\s*note|黑\s*note|嘿诺特|黑诺特|嘿糯特|黑糯特|海诺特|嘿诺|黑诺)"
    r"[\s,，。.!！?？:：、]*",
    re.IGNORECASE,
)

# Guarded "hey no" pattern: only matches standalone or followed by punctuation/CJK (never "hey no way")
_WAKE_HEY_NO_RE = re.compile(
    r"^\s*hey\s*,?\s*no(?:[\s,，。.!！?？:：、]+(?=$|[\u4e00-\u9fff])|$)",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:呃|嗯|啊|哦|诶|哎|那个|就是说|就是|好的|好|行|对了|对|那|然后)[\s,，。.!！?？:：、]+"
)

_PUNCT_RE = re.compile(r"[\s,，。.!！?？:：;；、\"'“”‘’()（）\[\]【】]+")

_OPEN_ACTION_RE = re.compile(r"\[\[OPEN:([^\[\]]+)\]\]", re.IGNORECASE)

_OPEN_VERBS = (
    "打开",
    "开启",
    "启动",
    "切到",
    "切换到",
    "拉起",
    "帮我开",
    "开一下",
    "open",
    "launch",
    "start",
    "switchto",
)

_OPEN_VERB_TAIL_RE = re.compile(
    r"(?:" + "|".join(re.escape(v) for v in sorted(_OPEN_VERBS, key=len, reverse=True)) + r")(.+)$"
)

_SLEEP_PHRASES = (
    "退下",
    "闭嘴",
    "没事了",
    "不用了",
    "停止",
    "先这样",
    "安静",
    "休眠",
    "再见",
    "拜拜",
    "算了",
    "取消",
    "stop",
    "cancel",
    "sleep",
    "nevermind",
    "dismiss",
)

_CLEAR_MEMORY_PHRASES = (
    "清空记忆",
    "清除记忆",
    "忘记刚才",
    "新对话",
    "重新开始",
    "reset",
    "clearmemory",
    "newchat",
)

_SEND_NOW_EXACT = {
    "发送",
    "点击发送",
    "直接发送",
    "帮我发送",
    "现在发送",
    "发出去",
    "回车发送",
    "按回车",
    "回车",
    "提交",
    "send",
    "sendit",
    "submit",
}

_TRAILING_SEND_RE = re.compile(
    r"[\s,，。.!！?？:：;；、]*"
    r"(?:然后点击发送|并点击发送|并且发送|然后发送|直接发送|点击发送|帮我发送|回车发送|并回车|然后回车|并发送|发送一下|发送|and\s+send|then\s+send|send\s+it|send)"
    r"[\s,，。.!！?？:：;；、]*$",
    re.IGNORECASE,
)

_DICTATE_MODE_EXACT = {
    "语音输入",
    "开始输入",
    "进入输入模式",
    "帮我输入",
    "帮我打字",
    "开始打字",
    "输入模式",
    "听写模式",
    "语音听写",
    "dictate",
}

_DICTATE_MODE_RE = re.compile(
    r"^\s*(?:再|还|还要|继续)?(?:请帮我|帮我|请|我想|我要|给我)?(?:再|继续)?"
    r"(?:在(?:当前)?(?:的)?(?:这个)?输入框(?:中|里)?)?"
    r"(?:语音输入|开始听写|听写模式|输入模式|打一段字|打字|输入(?:一段|一些|点|个)?(?:内容|话|文字)?)"
    r"[\s,，。.!！?？:：、]*$"
)

_DICTATE_PREFIX_RE = re.compile(
    r"^\s*(?:请帮我|帮我|给我|请)?(?:语音输入|输入一下|输入|打字|type|dictate)"
    r"[\s,，:：、]*(.+)$",
    re.IGNORECASE,
)

_QUICK_NOTE_MODE_EXACT = {
    "速记",
    "语音速记",
    "记一条笔记",
    "借条笔记",
    "记笔记",
    "记灵感",
    "记录灵感",
    "quicknote",
}

_QUICK_NOTE_MODE_RE = re.compile(
    r"^\s*(?:再|还|还要|继续)?(?:请帮我|帮我|请|我想|我要|给我)?(?:再|继续)?"
    r"(?:语音速记|速记一下|速记|记一条笔记|记录一条笔记|记一条灵感|记录一条灵感|记一条|记录一条|记笔记|记录笔记|记录一下|记一下|记灵感|记录灵感|借条笔记|写条笔记|记个笔记)"
    r"[\s,，。.!！?？:：、]*$"
)

_QUICK_NOTE_TAIL_RE = re.compile(
    r"[,，。、\s]*(?:请帮我记录|请帮我进入|帮我记录一下|帮我记录|帮我记一下|帮我记下来|记进笔记|存进笔记|写进笔记)[\s,，。.!！]*$"
)

_QUESTION_WORD_RE = re.compile(r"(?:[?？]|怎么|如何|为什么|什么|吗|呢)")

_COMPOUND_CONNECTOR_RE = re.compile(
    r"(?:然后再|再帮我|再顺手|再顺便|顺手|顺便|并且|同时|接着|然后)"
)
_TASK_VERB_GROUPS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:打开|开启|启动|切到|切换到|open|launch)"),
    re.compile(r"(?:记一下|记下来|记进|存进|写进|速记|记一条|笔记)"),
    re.compile(r"(?:输入|打字|dictate|type)"),
    re.compile(r"(?:选中|划选|高亮|翻译|解释|看看|读取|读一下|查一下)"),
    re.compile(r"(?:音量|声音|静音|几点|星期|日期|搜索|翻一下|找一下)"),
)


def _is_compound_request(text: str) -> bool:
    """Detect multi-step compound commands so they route to the autonomous planner."""
    if not _COMPOUND_CONNECTOR_RE.search(text):
        return False
    # Exclude simple one-shot dictation ending in "然后发送"
    if re.search(r"^(?:请帮我|帮我|给我|请)?(?:语音输入|输入一下|输入|打字)", text) and re.search(
        r"(?:然后|并|并且)发送[\s,，。.!！]*$", text
    ):
        return False
    hits = sum(1 for pat in _TASK_VERB_GROUPS if pat.search(text))
    return hits >= 2

_QUICK_NOTE_PREFIX_RE = re.compile(
    r"^\s*(?:帮我|请帮我|给我)?"
    r"(?:记一条笔记|记一条灵感|记一条|语音速记|速记一下|速记|帮我记一下|记一下|记录灵感|记灵感|存到笔记|存进笔记|写进笔记|quick\s*note|note\s+down)"
    r"[\s,，:：、]*(.+)$",
    re.IGNORECASE,
)

_SELECTION_REF_RE = re.compile(
    r"(?:我?选中的|我?划选的|我?高亮的|选的这(?:个|段|句|些|行|块|词|字)|所选(?:文本|内容|文字|词)|selected\s+(?:text|word|words|code|passage)|this\s+selection)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LocalIntent:
    kind: str  # "open_app" | "sleep" | "clear_memory" | "dictate_mode" | "type_text" | "send_now" | "quick_note" | "quick_note_mode" | "ask_selection" | "none"
    target: str = ""
    reply_text: str = ""
    auto_send: bool = False


def strip_wake_prefix(text: str) -> str:
    """Strip a leading 'hey note' phrase if user spoke wake word + command in one breath."""
    cleaned = text.strip()
    return _WAKE_PREFIX_RE.sub("", cleaned).strip()


def match_wake_phrase(text: str) -> tuple[bool, str]:
    """Check if SenseVoice recognized a bilingual wake phrase. Returns (matched, remainder)."""
    cleaned = strip_leading_fillers(text.strip())
    if not cleaned:
        return False, ""
    m = _WAKE_PREFIX_RE.match(cleaned)
    if m:
        rem = cleaned[m.end() :].strip(" \t\r\n,，。.!！?？:：、")
        return True, rem
    m2 = _WAKE_HEY_NO_RE.match(cleaned)
    if m2:
        rem = cleaned[m2.end() :].strip(" \t\r\n,，。.!！?？:：、")
        return True, rem
    return False, ""


def strip_leading_fillers(text: str) -> str:
    """Repeatedly strip leading spoken fillers like '呃，' or '好的，' while preserving body."""
    current = text.strip()
    while current:
        next_text = _LEADING_FILLER_RE.sub("", current, count=1).strip()
        if not next_text or next_text == current:
            break
        current = next_text
    return current


def _compact(text: str) -> str:
    return _PUNCT_RE.sub("", text.strip().lower())


def split_trailing_send(text: str) -> tuple[str, bool]:
    """Strip a trailing send command if present. Returns (body, should_send)."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    compact = _compact(cleaned)
    if compact in _SEND_NOW_EXACT:
        return "", True
    match = _TRAILING_SEND_RE.search(cleaned)
    if not match:
        return cleaned, False
    body = cleaned[: match.start()].rstrip(" \t\r\n,，。.!！?？:：;；、")
    if not body:
        return "", True
    return body, True


def extract_open_action(text: str, valid_apps: Iterable[str]) -> tuple[str | None, str]:
    """Extract a [[OPEN:<AppName>]] action tag from LLM output."""
    valid_map = {app.lower(): app for app in valid_apps}
    match = _OPEN_ACTION_RE.search(text)
    if not match:
        return None, text
    raw_app = match.group(1).strip()
    canonical = valid_map.get(raw_app.lower())
    remaining = _OPEN_ACTION_RE.sub("", text).strip()
    return canonical, remaining


def match_intent(
    text: str,
    app_aliases: dict[str, tuple[str, ...]] | None = None,
) -> LocalIntent:
    """Classify text into a local fast-path intent (<1ms, 0 API cost)."""
    aliases = app_aliases if app_aliases is not None else DEFAULT_APP_ALIASES
    stripped = strip_leading_fillers(strip_wake_prefix(text))
    if not stripped:
        return LocalIntent(kind="none")

    compact = _compact(stripped)
    lower_spaced = re.sub(r"[\s,，。.!！?？:：;；、]+", " ", stripped.strip().lower()).strip()

    # Clear memory check
    for phrase in _CLEAR_MEMORY_PHRASES:
        if phrase in compact:
            return LocalIntent(kind="clear_memory", reply_text="好的，记忆已清空。")

    # Standalone send check (short utterances only so questions containing "发送" never press Enter)
    if len(compact) <= 8 and compact in _SEND_NOW_EXACT:
        return LocalIntent(kind="send_now", auto_send=True)

    # Standalone dictation mode trigger (including natural bare requests like "我想输入一段内容")
    if compact in _DICTATE_MODE_EXACT or _DICTATE_MODE_RE.match(stripped):
        return LocalIntent(kind="dictate_mode")

    # Sleep / cancel check (short utterances only, to avoid false positives in questions)
    if len(compact) <= 10:
        for phrase in _SLEEP_PHRASES:
            if compact == phrase or compact.startswith(phrase) or compact.endswith(phrase):
                return LocalIntent(kind="sleep")

    # Quick-note mode trigger (exact or natural bare request like "请帮我记录一条笔记" / "借条笔记")
    if compact in _QUICK_NOTE_MODE_EXACT or _QUICK_NOTE_MODE_RE.match(stripped):
        return LocalIntent(kind="quick_note_mode")

    # Compound multi-step requests bypass single-step local fast-paths so the planner handles all steps
    if _is_compound_request(stripped):
        return LocalIntent(kind="none")

    # One-shot quick note into Obsidian ("速记 明天记得买牛奶" / "记一条笔记 ...")
    note_match = _QUICK_NOTE_PREFIX_RE.match(stripped)
    if note_match:
        raw_body = note_match.group(1).strip()
        if not _compact(raw_body):
            return LocalIntent(kind="quick_note_mode")
        return LocalIntent(kind="quick_note", target=raw_body)

    # Explicit trailing save command ("明天上午10点整整理文章大纲，请帮我记录。")
    if not _QUESTION_WORD_RE.search(stripped):
        tail_note_match = _QUICK_NOTE_TAIL_RE.search(stripped)
        if tail_note_match:
            body = stripped[: tail_note_match.start()].rstrip(" \t\r\n,，。.!！:：;；、")
            if _compact(body):
                return LocalIntent(kind="quick_note", target=body)

    # One-shot dictation with inline text ("帮我输入 明天开会 并发送")
    dict_match = _DICTATE_PREFIX_RE.match(stripped)
    if dict_match:
        raw_body = dict_match.group(1).strip()
        # Strip trailing punctuation-only bodies
        if not _compact(raw_body):
            return LocalIntent(kind="dictate_mode")
        body, auto_send = split_trailing_send(raw_body)
        if body:
            return LocalIntent(kind="type_text", target=body, auto_send=auto_send)
        if auto_send:
            return LocalIntent(kind="send_now", auto_send=True)
        return LocalIntent(kind="dictate_mode")

    # Selection-context Q&A ("我选中的这个词怎么读" / "解释一下我选中的")
    if _SELECTION_REF_RE.search(stripped):
        return LocalIntent(kind="ask_selection", target=stripped)

    # Open app check (exact/substring match first, then fuzzy phonetic fallback)
    has_open_verb = any(v in compact for v in _OPEN_VERBS)
    if has_open_verb:
        candidates: list[tuple[str, str]] = []
        for canonical, names in aliases.items():
            candidates.append((canonical.lower(), canonical))
            for name in names:
                candidates.append((name.lower(), canonical))
        candidates.sort(key=lambda pair: len(pair[0]), reverse=True)

        for alias, canonical in candidates:
            alias_compact = _compact(alias)
            if not alias_compact:
                continue
            if len(alias_compact) <= 3:
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lower_spaced):
                    return LocalIntent(kind="open_app", target=canonical)
            elif alias_compact in compact:
                return LocalIntent(kind="open_app", target=canonical)

        tail_match = _OPEN_VERB_TAIL_RE.search(compact)
        if tail_match:
            trailing = tail_match.group(1)
            # Only fuzzy-match sufficiently long ASCII app names to avoid false positives on CJK nouns
            if len(trailing) >= 4 and trailing.isascii():
                best_ratio = 0.0
                best_canonical = ""
                for alias, canonical in candidates:
                    alias_compact = _compact(alias)
                    if len(alias_compact) < 4 or not alias_compact.isascii():
                        continue
                    ratio = SequenceMatcher(None, trailing, alias_compact).ratio()
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_canonical = canonical
                if best_ratio >= 0.65 and best_canonical:
                    return LocalIntent(kind="open_app", target=best_canonical)

    return LocalIntent(kind="none")


def execute_open_app(app_name: str) -> bool:
    """Launch or focus a macOS application by canonical name."""
    if sys.platform != "darwin":
        return False
    try:
        res = subprocess.run(
            ["open", "-a", app_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False
