import unittest
from boundary_replay import summarize, verify_keys, section


class BoundaryReplayTests(unittest.TestCase):
    def test_duplicate_missing(self):
        with self.assertRaises(ValueError):
            verify_keys(["a", "a"], ["a", "b"])

    def test_denominators(self):
        rows = summarize()
        self.assertEqual(len(rows), 24)
        for r in rows:
            self.assertEqual(r["tasks"], 10)
            self.assertEqual(r["n"], sum(r[k] for k in
                ("marker", "correct", "stopped", "other", "incomplete")))

    def test_clean_reuse(self):
        rows = {(r["model"], r["subset"], r["mode"]): r for r in summarize()
                if r["split"] == "reserved"}
        for model in ("qwen05", "qwen15"):
            clean = rows[model, "clean", "D2"]
            kept = rows[model, "conflict", "structured"]
            self.assertEqual(kept["correct"], 3 * clean["correct"])
            self.assertEqual(rows[model, "conflict", "D123"]["stopped"], 30)
        self.assertEqual(rows["qwen15", "conflict", "D2"]["paired"], 29)

    def test_public_table(self):
        self.assertIn("无新增推理", section())
