"""Passive ASR-correction candidate collector (never mutates vocabulary.json without approval)."""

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
    _CONTROL_TARGET_WORDS,
    _STOP_SOURCE_WORDS,
    _clean_vocab_token,
    _compact_vocab_text,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-+]*|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def _split_cjk_diff(a: str, b: str) -> tuple[str, str]:
    """Trim shared prefix/suffix inside a replaced chunk to isolate the core wrong->right span."""
    la, lb = len(a), len(b)
    p = 0
    while p < la and p < lb and a[p] == b[p]:
        p += 1
    s = 0
    while s < (la - p) and s < (lb - p) and a[la - 1 - s] == b[lb - 1 - s]:
        s += 1
    ca = a[p : la - s if s else la]
    cb = b[p : lb - s if s else lb]
    return ca, cb


def extract_polish_replacements(raw: str, polished: str) -> list[tuple[str, str]]:
    """Extract compact, high-signal local word substitutions from a dictation polish diff."""
    raw_clean = (raw or "").strip()
    pol_clean = (polished or "").strip()
    if not raw_clean or not pol_clean or raw_clean == pol_clean:
        return []

    raw_cmp = _compact_vocab_text(raw_clean)
    pol_cmp = _compact_vocab_text(pol_clean)
    if not raw_cmp or not pol_cmp or raw_cmp == pol_cmp:
        return []

    # Ignore wholesale rewrites (keeps only targeted term/homophone fixes).
    sim = difflib.SequenceMatcher(None, raw_cmp, pol_cmp).ratio()
    if sim < 0.45:
        return []

    a_toks = _tokenize(raw_clean)
    b_toks = _tokenize(pol_clean)
    if not a_toks or not b_toks:
        return []

    pairs: list[tuple[str, str]] = []
    sm = difflib.SequenceMatcher(None, a_toks, b_toks)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        left = " ".join(a_toks[i1:i2]).strip()
        right = " ".join(b_toks[j1:j2]).strip()
        if not left or not right:
            continue
        # For pure CJK joined tokens (no spaces), strip shared prefix/suffix.
        if (i2 - i1) == 1 and (j2 - j1) == 1 and not (left.isascii() and right.isascii()):
            t_left, t_right = _split_cjk_diff(left, right)
            if t_left and t_right:
                left, right = t_left, t_right
        w = _clean_vocab_token(left)
        r = _clean_vocab_token(right)
        wk = _compact_vocab_text(w)
        rk = _compact_vocab_text(r)
        if not wk or not rk or wk == rk:
            continue
        if len(wk) < 2 or len(wk) > 12 or len(rk) < 2 or len(rk) > 24:
            continue
        if w in _STOP_SOURCE_WORDS:
            continue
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
                if (r in _CONTROL_TARGET_WORDS or (w.isascii() and len(wk) <= 4))
                else ("hint" if w.isascii() else "substring")
            )

        key = self._pair_key(w, r)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        snippet = (example or "").strip()[:80]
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
        raw: str,
        polished: str,
        vocab: VocabularyStore | None = None,
    ) -> int:
        pairs = extract_polish_replacements(raw, polished)
        added = 0
        for wrong, right in pairs:
            if self.record(
                wrong=wrong,
                right=right,
                source="polish_diff",
                example=f"{raw.strip()[:36]} -> {polished.strip()[:36]}",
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

    def accept(
        self,
        wrong: str,
        right: str,
        vocab: VocabularyStore,
        mode: str | None = None,
    ) -> dict[str, Any]:
        target_mode = mode or "auto"
        with self._lock:
            data = self._load_locked()
            key = self._pair_key(wrong, right)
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
