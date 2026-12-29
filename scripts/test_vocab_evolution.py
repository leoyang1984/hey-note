"""Unit tests for the V2 3-layer vocabulary evolution mechanism (covering all audited P0/P1 cases)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hey_note.app import HeyNoteDaemon, _is_vocab_meta_utterance
from hey_note.llm import build_system_prompt
from hey_note.polish import VocabularyStore
from hey_note.stt import TinyASRSTT
from hey_note.tools import build_core_registry
from hey_note.vocab_learner import VocabCandidateStore, extract_polish_replacements

LOCAL_TINYASR_DIR = Path(
    os.environ.get("TINYASR_TEST_DIR", "").strip()
    or (Path.home() / "Code" / "hey-note" / "models" / "tinyasr")
)


class VocabEvolutionV2Tests(unittest.TestCase):
    def _make_vocab(self, td: str) -> tuple[Path, VocabularyStore]:
        p = Path(td) / "vocabulary.json"
        p.write_text(
            json.dumps(
                {
                    "version": 6,
                    "status": "vocabulary",
                    "entries": [
                        {"term": "Obsidian", "sounds_like": ["C点儿", "C点"]},
                        {"term": "Markdown"},
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return p, VocabularyStore(p)

    def test_exact_word_substring_and_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, store = self._make_vocab(td)
            # Control target defaults to exact whole-utterance matching
            r1 = store.add_alias("退租", "退出", mode="auto")
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["mode"], "exact")
            self.assertEqual(store.apply_local_replacements("退租。"), "退出")
            self.assertEqual(store.apply_local_replacements("帮我写一份退租通知"), "帮我写一份退租通知")
            self.assertEqual(store.apply_exact_only("退租。"), "退出")
            self.assertEqual(store.apply_exact_only("帮我写一份退租通知"), "帮我写一份退租通知")
            self.assertTrue((Path(td) / "vocabulary.json.bak").is_file())

            # Short ASCII uses safe word-boundary matching (fixes P1-1 `打开 op`)
            r_op = store.add_alias("op", "Obsidian", mode="auto")
            self.assertTrue(r_op["ok"])
            self.assertEqual(r_op["field"], "word_aliases")
            self.assertEqual(store.apply_local_replacements("打开 op"), "打开 Obsidian")
            self.assertEqual(store.apply_local_replacements("open option"), "open option")
            # apply_exact_only must NOT rewrite non-control words
            self.assertEqual(store.apply_exact_only("打开 op"), "打开 op")

            # ASCII stop-word auto-routes to hint and refuses substring
            r_in = store.add_alias("in", "Index", mode="auto")
            self.assertTrue(r_in["ok"])
            self.assertEqual(r_in["mode"], "hint")
            self.assertFalse(store.add_alias("in", "Index", mode="substring")["ok"])

            # Non-ASCII single-char & stop-word & cycle guardrails
            self.assertFalse(store.add_alias("退", "退出")["ok"])
            self.assertFalse(store.add_alias("的", "得")["ok"])
            self.assertFalse(store.add_alias("退出", "退租")["ok"])

            # Hex v6 fields preserved & list_all_entries includes pure terms
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], 6)
            self.assertEqual(raw["status"], "vocabulary")
            all_terms = [e["term"] for e in store.list_all_entries()]
            self.assertIn("Markdown", all_terms)

    def test_meta_utterances_bypass_routing_and_self_eating(self) -> None:
        # All P0-1 / P0-2 / P0-3 cases must be recognized as vocab meta utterances
        meta_cases = [
            "以后听到退租就是退出",
            "以后听到最初就是退出",
            "单独听到最初当作退出",
            "记住退租就是退出",
            "帮我把退租改成退出",
            "以后听到最初当作休眠",
            "把C点删掉",
            "删除词表里的C点",
            "帮我看看C点在不在词表里",
            "帮我记一下以后听到C点就是Obsidian",
            "以后听到打开C点就是打开Obsidian",
            "/vocab 最初=退出",
        ]
        for s in meta_cases:
            self.assertTrue(_is_vocab_meta_utterance(s), f"expected vocab meta: {s}")

        # Normal commands must NOT be classified as vocab meta
        for s in ("退出", "打开Obsidian", "帮我记一条笔记明天开会", "今天天气怎么样"):
            self.assertFalse(_is_vocab_meta_utterance(s), f"should not be vocab meta: {s}")

    def test_slash_vocab_command_in_quick_panel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, store = self._make_vocab(td)
            d = HeyNoteDaemon.__new__(HeyNoteDaemon)
            d.vocab = store
            d.command_table = mock.Mock()
            d.light = None

            ok, reply = d._run_local_intent_text("/vocab 最初=退出", None)
            self.assertTrue(ok)
            self.assertIn("最初", reply)
            self.assertEqual(store.apply_local_replacements("最初"), "退出")

            ok2, reply2 = d._run_local_intent_text("/vocab del 最初", None)
            self.assertTrue(ok2)
            self.assertIn("已移除", reply2)
            self.assertEqual(store.apply_local_replacements("最初"), "最初")

            # Natural language teaching in QuickPanel must NOT hit local sleep route
            ok3, _ = d._run_local_intent_text("以后听到最初就是退出", None)
            self.assertFalse(ok3)

    def test_reload_listener_never_swallowed_by_apply_local(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, writer = self._make_vocab(td)
            reader = VocabularyStore(p)
            fired: list[int] = []
            reader.add_reload_listener(lambda: fired.append(1))
            time.sleep(0.02)
            writer.add_alias("黑曜石", "Obsidian", mode="substring")
            # Even when apply_local_replacements triggers reload first, listener MUST fire!
            self.assertEqual(reader.apply_local_replacements("打开黑曜石"), "打开Obsidian")
            self.assertEqual(len(fired), 1)
            self.assertFalse(reader.reload_if_changed())

    def test_system_prompt_includes_vocab_hints(self) -> None:
        prompt = build_system_prompt(
            domain_vocab="Obsidian, skill",
            vocab_hints="Scale→skill；op→Obsidian",
        )
        self.assertIn("Scale→skill", prompt)
        self.assertIn("op→Obsidian", prompt)

    def test_diff_extractor_v2_precision(self) -> None:
        # ASCII word
        self.assertIn(("opsidian", "Obsidian"), extract_polish_replacements("帮我打开 opsidian 看一下", "帮我打开 Obsidian 看一下"))
        # Single-char CJK homophones expanded to balanced 2-3 char windows
        self.assertIn(("原形图", "原型图"), extract_polish_replacements("帮我画一个原形图发给老板", "帮我画一个原型图发给老板"))
        self.assertIn(("退租", "退出"), extract_polish_replacements("帮我查一下退租", "帮我查一下退出"))
        self.assertIn(("寄一", "记一"), extract_polish_replacements("寄一条笔记明天开会", "记一条笔记明天开会"))
        # Dangerous generic word must NOT be emitted
        self.assertEqual(
            extract_polish_replacements("这个值得媒体的文章可以发一下", "这个社交媒体的文章可以发一下"),
            [],
        )
        # Wholesale rewrite ignored
        self.assertEqual(
            extract_polish_replacements("今天天气真不错我们出去玩吧", "请帮我检查数据库迁移脚本是否报错"),
            [],
        )

    def test_candidate_reject_and_unreject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, vocab = self._make_vocab(td)
            cands = VocabCandidateStore(Path(td) / "vocab_candidates.json")
            cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab)
            cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab)
            self.assertEqual(len(cands.list_pending(min_count=2)), 1)
            cands.reject("寄一条", "记一条")
            self.assertEqual(len(cands.list_pending(min_count=1)), 0)
            self.assertFalse(cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab))
            rej = cands.list_rejected()
            self.assertEqual(len(rej), 1)
            cands.unreject(rej[0])
            self.assertEqual(len(cands.list_rejected()), 0)
            self.assertTrue(cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab))

    def test_tool_registry_learn_and_manage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, vocab = self._make_vocab(td)
            cands = VocabCandidateStore(Path(td) / "vocab_candidates.json")
            reg = build_core_registry(
                save_note_fn=lambda _c: {"ok": True},
                read_notes_fn=lambda: {"ok": True},
                open_app_fn=lambda _a: {"ok": True},
                read_selection_fn=lambda: {"ok": True},
                learn_vocab_fn=lambda w, r, m: vocab.add_alias(w, r, mode=m),
                manage_vocab_fn=lambda act, w, r, idx: (
                    {"ok": True, "terms": [e["term"] for e in vocab.list_all_entries()]}
                    if act == "list"
                    else cands.reject(w, r)
                ),
            )
            res = reg.execute("learn_vocabulary_alias", {"wrong": "黑曜石", "right": "Obsidian"})
            self.assertTrue(res["ok"])
            self.assertEqual(vocab.apply_local_replacements("打开黑曜石"), "打开Obsidian")
            res_list = reg.execute("manage_vocabulary", {"action": "list"})
            self.assertIn("Markdown", res_list["terms"])

    @unittest.skipUnless(
        (LOCAL_TINYASR_DIR / "libtinyasr.dylib").is_file()
        and (LOCAL_TINYASR_DIR / "zh.tzf").is_file()
        and (LOCAL_TINYASR_DIR / "silero_vad.onnx").is_file(),
        "Local TinyASR runtime files not deployed",
    )
    def test_tinyasr_dynamic_context_replaces_not_grows(self) -> None:
        engine = TinyASRSTT(tinyasr_dir=LOCAL_TINYASR_DIR, lang="zh", num_threads=2)
        try:
            engine.update_context_words("AlphaTermOne")
            self.assertIn(b"AlphaTermOne", engine._context_desc or b"")
            engine.update_context_words("BetaTermTwo")
            self.assertNotIn(b"AlphaTermOne", engine._context_desc or b"")
            self.assertIn(b"BetaTermTwo", engine._context_desc or b"")
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
