"""Unit tests for the 3-layer vocabulary evolution mechanism."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hey_note.polish import VocabularyStore
from hey_note.stt import TinyASRSTT
from hey_note.tools import build_core_registry
from hey_note.vocab_learner import VocabCandidateStore, extract_polish_replacements

LOCAL_TINYASR_DIR = Path(
    os.environ.get("TINYASR_TEST_DIR", "").strip()
    or (Path.home() / "Code" / "hey-note" / "models" / "tinyasr")
)


class VocabEvolutionTests(unittest.TestCase):
    def _make_vocab(self, td: str) -> tuple[Path, VocabularyStore]:
        p = Path(td) / "vocabulary.json"
        p.write_text(
            json.dumps(
                {
                    "version": 6,
                    "status": "vocabulary",
                    "entries": [
                        {"term": "Obsidian", "sounds_like": ["C点儿"]},
                        {"term": "Markdown"},
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return p, VocabularyStore(p)

    def test_exact_vs_substring_and_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, store = self._make_vocab(td)
            # 1) Control word auto-selects exact mode
            r1 = store.add_alias("退租", "退出", mode="auto")
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["mode"], "exact")
            self.assertEqual(store.apply_local_replacements("退租。"), "退出")
            self.assertEqual(store.apply_local_replacements("帮我写一份退租通知"), "帮我写一份退租通知")
            self.assertTrue((Path(td) / "vocabulary.json.bak").is_file())

            # 2) Non-ASCII proper noun auto-selects substring mode
            r2 = store.add_alias("C点", "Obsidian", mode="auto")
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["mode"], "substring")
            self.assertEqual(store.apply_local_replacements("帮我打开C点"), "帮我打开Obsidian")

            # 3) Guardrails: single char, stop word, short ASCII substring, cycle
            self.assertFalse(store.add_alias("退", "退出")["ok"])
            self.assertFalse(store.add_alias("的", "得")["ok"])
            self.assertFalse(store.add_alias("我", "我们")["ok"])
            self.assertFalse(store.add_alias("op", "Obsidian", mode="substring")["ok"])
            self.assertTrue(store.add_alias("op", "Obsidian", mode="exact")["ok"])
            self.assertEqual(store.apply_local_replacements("open option"), "open option")
            self.assertFalse(store.add_alias("退出", "退租")["ok"])

            # Hex v6 fields preserved
            raw = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(raw["version"], 6)
            self.assertEqual(raw["status"], "vocabulary")

    def test_cross_instance_mtime_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p, writer = self._make_vocab(td)
            reader = VocabularyStore(p)
            self.assertEqual(reader.apply_local_replacements("打开西点"), "打开西点")
            time.sleep(0.02)
            writer.add_alias("西点", "Obsidian", mode="substring")
            self.assertTrue(reader.reload_if_changed())
            self.assertEqual(reader.apply_local_replacements("打开西点"), "打开Obsidian")
            self.assertFalse(reader.reload_if_changed())

    def test_tool_registry_learn_and_manage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _p, vocab = self._make_vocab(td)
            cands = VocabCandidateStore(Path(td) / "vocab_candidates.json")
            cands.record("原形图", "原型图", source="polish_diff", vocab=vocab)
            cands.record("原形图", "原型图", source="polish_diff", vocab=vocab)

            reg = build_core_registry(
                save_note_fn=lambda _c: {"ok": True},
                read_notes_fn=lambda: {"ok": True},
                open_app_fn=lambda _a: {"ok": True},
                read_selection_fn=lambda: {"ok": True},
                learn_vocab_fn=lambda w, r, m: vocab.add_alias(w, r, mode=m),
                manage_vocab_fn=lambda act, w, r, idx: (
                    {"ok": True, "candidates": cands.list_pending(min_count=2)}
                    if act == "review_candidates"
                    else (
                        cands.accept(w, r, vocab)
                        if act == "accept_candidate"
                        else cands.reject(w, r)
                    )
                ),
            )
            res_learn = reg.execute("learn_vocabulary_alias", {"wrong": "黑曜石", "right": "Obsidian"})
            self.assertTrue(res_learn["ok"])
            self.assertEqual(vocab.apply_local_replacements("打开黑曜石"), "打开Obsidian")

            res_rev = reg.execute("manage_vocabulary", {"action": "review_candidates"})
            self.assertEqual(len(res_rev["candidates"]), 1)
            res_acc = reg.execute("manage_vocabulary", {"action": "accept_candidate", "wrong": "原形图", "right": "原型图"})
            self.assertTrue(res_acc["ok"])
            self.assertEqual(len(cands.list_pending(min_count=2)), 0)

    def test_candidate_extractor_and_reject_blacklist(self) -> None:
        pairs = extract_polish_replacements("帮我打开 opsidian 看一下", "帮我打开 Obsidian 看一下")
        self.assertIn(("opsidian", "Obsidian"), pairs)

        cjk_pairs = extract_polish_replacements("把原形图发到群里", "把原型图发到群里")
        self.assertEqual(cjk_pairs, [])  # 1-char diff ('形'->'型') is safely ignored by >=2 guardrail
        multi_cjk = extract_polish_replacements("帮我用 西点儿 记录", "帮我用 黑曜石 记录")
        self.assertIn(("西点儿", "黑曜石"), multi_cjk)

        # Wholesale rewrite should be ignored
        self.assertEqual(
            extract_polish_replacements("今天天气真不错我们出去玩吧", "请帮我检查数据库迁移脚本是否报错"),
            [],
        )

        with tempfile.TemporaryDirectory() as td:
            _p, vocab = self._make_vocab(td)
            cands = VocabCandidateStore(Path(td) / "vocab_candidates.json")
            cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab)
            self.assertEqual(len(cands.list_pending(min_count=2)), 0)
            cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab)
            self.assertEqual(len(cands.list_pending(min_count=2)), 1)
            cands.reject("寄一条", "记一条")
            self.assertFalse(cands.record("寄一条", "记一条", source="polish_diff", vocab=vocab))
            self.assertEqual(len(cands.list_pending(min_count=1)), 0)

    @unittest.skipUnless(
        (LOCAL_TINYASR_DIR / "libtinyasr.dylib").is_file()
        and (LOCAL_TINYASR_DIR / "zh.tzf").is_file()
        and (LOCAL_TINYASR_DIR / "silero_vad.onnx").is_file(),
        "Local TinyASR runtime files not deployed",
    )
    def test_tinyasr_update_context_words(self) -> None:
        engine = TinyASRSTT(tinyasr_dir=LOCAL_TINYASR_DIR, lang="zh", num_threads=2)
        try:
            engine.update_context_words("CustomHotwordTest 退租")
            self.assertIn(b"CustomHotwordTest", engine._context_desc or b"")
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
