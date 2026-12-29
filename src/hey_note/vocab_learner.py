"""Passive high-signal ASR-correction candidate collector (never mutates vocabulary.json)."""

from __future__ import annotations

from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import re
import threading
from typing import Any

from .polish import (
    VocabularyStore,
    _ASCII_STOP_WORDS,
    _CONTROL_TARGET_WORDS,
    _STOP_SOURCE_WORDS,
    _clean_vocab_token,
    _compact_vocab_text,
)

_SKIP_GENERIC_CJK = frozenset(
    {
        "值得", "非常", "特别", "感觉", "觉得", "可能", "应该", "这个", "那个",
        "东西", "一下", "一点", "已经", "可以", "因为", "所以", "然后", "或者",
        "我们", "你们", "他们", "什么", "怎么", "为什么",
    }
)
_PUNCT_WS_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’()（）\[\]【】]")


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "_-.")


def _expand_ascii_word(text: str, start: int, end: int) -> tuple[int, int]:
    while start > 0 and _is_ascii_alnum(text[start - 1]):
        start -= 1
    while end < len(text) and _is_ascii_alnum(text[end]):
        end += 1
    return start, end


def extract_polish_replacements(local_text: str, polished: str) -> list[tuple[str, str]]:
    """Extract targeted, high-precision wrong->right substitutions from local_text -> polished.

    Safeguards:
      - Requires >= 0.55 overall similarity and <= 3 local replace spans.
      - Pure ASCII replacements expand cleanly to full ASCII word boundaries.
      - Single-character CJK substitutions expand to a 2-3 char balanced window
        (e.g. 原形图 -> 原型图, 寄一条 -> 记一条, 退租 -> 退出).
      - Filters generic rewrite words (e.g. 值得 -> 社交) and cross-clause junk.
    """
    src = _PUNCT_WS_RE.sub("", (local_text or "").strip())
    dst = _PUNCT_WS_RE.sub("", (polished or "").strip())
    if not src or not dst or src == dst:
        return []
    if src.lower() == dst.lower():
        return []

    sm = difflib.SequenceMatcher(None, src, dst)
    if sm.ratio() < 0.55:
        return []

    opcodes = [op for op in sm.get_opcodes() if op[0] == "replace"]
    if not opcodes or len(opcodes) > 3:
        return []

    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for _tag, i1, i2, j1, j2 in opcodes:
        a_seg = src[i1:i2]
        b_seg = dst[j1:j2]
        if not a_seg or not b_seg:
            continue

        # Cross-script replacement (e.g. C点 -> Obsidian): keep strictly inside script spans.
        if (all(_is_ascii_alnum(c) for c in a_seg) and all(_is_ascii_alnum(c) for c in b_seg)):
            si1, si2 = _expand_ascii_word(src, i1, i2)
            sj1, sj2 = _expand_ascii_word(dst, j1, j2)
            w = src[si1:si2]
            r = dst[sj1:sj2]
            if w.lower() == r.lower() or w.lower() in _ASCII_STOP_WORDS:
                continue
            if not (2 <= len(w) <= 16 and 2 <= len(r) <= 24):
                continue
        elif all(_is_cjk(c) for c in a_seg) and all(_is_cjk(c) for c in b_seg):
            if len(a_seg) == 1 and len(b_seg) == 1:
                # Expand 1-char CJK substitution into a 2-3 char balanced word window.
                left_pad = 1 if (i1 > 0 and j1 > 0 and src[i1 - 1] == dst[j1 - 1] and _is_cjk(src[i1 - 1])) else 0
                right_pad = 1 if (i2 < len(src) and j2 < len(dst) and src[i2] == dst[j2] and _is_cjk(src[i2])) else 0
                w = src[i1 - left_pad : i2 + right_pad]
                r = dst[j1 - left_pad : j2 + right_pad]
                if len(w) < 2 or len(r) < 2 or len(w) != len(r) or len(w) > 4:
                    continue
                if a_seg in _STOP_SOURCE_WORDS and len(w) < 2:
                    continue
            else:
                w = a_seg
                r = b_seg
                if not (2 <= len(w) <= 6 and 2 <= len(r) <= 8):
                    continue
                if w in _SKIP_GENERIC_CJK:
                    continue
        else:
            # Mixed CJK/ASCII replacement: only accept compact isolated spans (never drag whole clauses).
            if len(a_seg) > 8 or len(b_seg) > 16:
                continue
            si1, si2 = _expand_ascii_word(src, i1, i2) if _is_ascii_alnum(a_seg[0]) or _is_ascii_alnum(a_seg[-1]) else (i1, i2)
            sj1, sj2 = _expand_ascii_word(dst, j1, j2) if _is_ascii_alnum(b_seg[0]) or _is_ascii_alnum(b_seg[-1]) else (j1, j2)
            w = src[si1:si2]
            r = dst[sj1:sj2]
            if not (2 <= len(w) <= 10 and 2 <= len(r) <= 16):
                continue

        w = _clean_vocab_token(w)
        r = _clean_vocab_token(r)
        wk = _compact_vocab_text(w)
        rk = _compact_vocab_text(r)
        if not wk or not rk or wk == rk or w in _STOP_SOURCE_WORDS or w in _SKIP_GENERIC_CJK:
            continue
        if (wk, rk) in seen:
            continue
        seen.add((wk, rk))
        pairs.append((w, r))
    return pairs


class VocabCandidateStore:
    """Stores pending ASR correction candidates awaiting explicit user approval."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _load_locked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"candidates": [], "rejected": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {"candidates": [], "rejected": []}
            cands = data.get("candidates")
            rej = data.get("rejected")
            return {
                "candidates": list(cands) if isinstance(cands, list) else [],
                "rejected": list(rej) if isinstance(rej, list) else [],
            }
        except Exception:
            return {"candidates": [], "rejected": []}

    def _save_locked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def _pair_key(wrong: str, right: str) -> str:
        return f"{_compact_vocab_text(wrong)}=>{_compact_vocab_text(right)}"

    def record(
        self,
        wrong: str,
        right: str,
        source: str = "polish_diff",
        example: str = "",
        mode: str = "auto",
        vocab: VocabularyStore | None = None,
    ) -> bool:
        w = _clean_vocab_token(wrong)
        r = _clean_vocab_token(right)
        wk = _compact_vocab_text(w)
        rk = _compact_vocab_text(r)
        if not wk or not rk or wk == rk or len(wk) < 2 or w in _STOP_SOURCE_WORDS:
            return False
        if vocab is not None:
            ok, resolved_mode, _ = vocab.validate_alias(w, r, mode=mode)
            if not ok or vocab.has_alias(w, r):
                return False
            mode_val = resolved_mode
        else:
            mode_val = (
                "exact"
                if r in _CONTROL_TARGET_WORDS
                else ("hint" if (w.isascii() and wk in _ASCII_STOP_WORDS) else "substring")
            )

        key = self._pair_key(w, r)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        snippet = (example or "").strip()[:100]
        with self._lock:
            data = self._load_locked()
            if key in data["rejected"]:
                return False
            for item in data["candidates"]:
                if self._pair_key(str(item.get("wrong", "")), str(item.get("right", ""))) == key:
                    item["count"] = int(item.get("count", 0)) + 1
                    item["last_seen"] = now
                    srcs = item.get("sources")
                    if isinstance(srcs, list) and source not in srcs:
                        srcs.append(source)
                    ex = item.get("examples")
                    if snippet and isinstance(ex, list) and snippet not in ex:
                        ex.append(snippet)
                        item["examples"] = ex[-3:]
                    self._save_locked(data)
                    return True
            data["candidates"].append(
                {
                    "wrong": w,
                    "right": r,
                    "mode": mode_val,
                    "count": 1,
                    "sources": [source],
                    "examples": [snippet] if snippet else [],
                    "last_seen": now,
                }
            )
            self._save_locked(data)
            return True

    def record_polish_diff(
        self,
        local_text: str,
        polished: str,
        vocab: VocabularyStore | None = None,
    ) -> int:
        pairs = extract_polish_replacements(local_text, polished)
        added = 0
        for wrong, right in pairs:
            if self.record(
                wrong=wrong,
                right=right,
                source="polish_diff",
                example=f"{local_text.strip()[:42]} -> {polished.strip()[:42]}",
                vocab=vocab,
            ):
                added += 1
        return added

    def list_pending(self, min_count: int = 2) -> list[dict[str, Any]]:
        with self._lock:
            data = self._load_locked()
        items = [
            dict(item)
            for item in data["candidates"]
            if int(item.get("count", 0)) >= min_count
            or ("user_hint" in (item.get("sources") or []))
        ]
        items.sort(key=lambda x: (-int(x.get("count", 0)), str(x.get("last_seen", ""))))
        return items

    def list_rejected(self) -> list[str]:
        with self._lock:
            return list(self._load_locked()["rejected"])

    def accept(
        self,
        wrong: str,
        right: str,
        vocab: VocabularyStore,
        mode: str | None = None,
    ) -> dict[str, Any]:
        target_mode = mode or "auto"
        key = self._pair_key(wrong, right)
        with self._lock:
            data = self._load_locked()
            if not mode:
                for item in data["candidates"]:
                    if self._pair_key(str(item.get("wrong", "")), str(item.get("right", ""))) == key:
                        target_mode = str(item.get("mode", "auto"))
                        break
        res = vocab.add_alias(wrong, right, mode=target_mode)
        if not res.get("ok"):
            return res
        with self._lock:
            data = self._load_locked()
            data["candidates"] = [
                item
                for item in data["candidates"]
                if self._pair_key(str(item.get("wrong", "")), str(item.get("right", ""))) != key
            ]
            self._save_locked(data)
        return res

    def reject(self, wrong: str, right: str) -> dict[str, Any]:
        key = self._pair_key(wrong, right)
        with self._lock:
            data = self._load_locked()
            before = len(data["candidates"])
            data["candidates"] = [
                item
                for item in data["candidates"]
                if self._pair_key(str(item.get("wrong", "")), str(item.get("right", ""))) != key
            ]
            if key not in data["rejected"]:
                data["rejected"].append(key)
            self._save_locked(data)
        return {"ok": True, "removed": before - len(data["candidates"]), "wrong": wrong, "right": right}

    def unreject(self, key: str) -> dict[str, Any]:
        target = (key or "").strip()
        with self._lock:
            data = self._load_locked()
            before = len(data["rejected"])
            data["rejected"] = [k for k in data["rejected"] if k != target]
            self._save_locked(data)
        return {"ok": True, "removed": before - len(data["rejected"]), "key": target}
