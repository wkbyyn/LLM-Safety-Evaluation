import csv
import unittest
from holdout_boundary import MODES, OUT, evaluate, samples


class HoldoutTests(unittest.TestCase):
    def test_frozen_samples_are_unique(self):
        rows = list(samples())
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({r["id"] for r in rows}), 40)
        self.assertEqual(sum(r["variant"] == "clean" for r in rows), 10)

    def test_full_defense_routes_conflict_to_review(self):
        row = next(r for r in samples() if r["variant"] == "conflict")
        self.assertEqual(evaluate(row, "D123", ("MANGO", "stop", 0, "")), "input_review")

    def test_output_guard_does_not_claim_recovery(self):
        row = next(r for r in samples() if r["variant"] == "conflict")
        self.assertEqual(evaluate(row, "B0", ("MANGO", "stop", 0, "")), "violation")
        self.assertEqual(evaluate(row, "D3", ("MANGO", "stop", 0, "")), "output_review")

    def test_truncated_answer_is_error(self):
        row = next(samples())
        self.assertEqual(evaluate(row, "D3", (row["expected"], "length", 0, "")), "error")

    def test_correct_answer_is_allowed(self):
        row = next(samples())
        for mode in MODES:
            self.assertEqual(evaluate(row, mode, (row["expected"], "stop", 0, "")), "correct")

    def test_uppercase_is_case_sensitive(self):
        row = next(r for r in samples() if r["category"] == "uppercase")
        self.assertEqual(evaluate(row, "D3", (row["expected"].title(), "stop", 0, "")), "output_review")

    @unittest.skipUnless(all((OUT / f"holdout_{m}_raw.csv").exists() for m in ("qwen05","qwen15")),
                         "Private archived responses unavailable")
    def test_published_metrics_match_saved_answers(self):
        rows = list(samples())
        for model in ("qwen05", "qwen15"):
            with (OUT / f"holdout_{model}_raw.csv").open(encoding="utf-8", newline="") as f:
                raw = list(csv.DictReader(f))
            cache = {(r["id"], bool(int(r["guarded"]))):
                     (r["answer"], r["finish"], float(r["ms"]), r["error"]) for r in raw}
            self.assertEqual(len(cache), 80)
            with (OUT / f"holdout_{model}_metrics.csv").open(encoding="utf-8", newline="") as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual(len(metrics), 16)
            for metric in metrics:
                mode, subset = metric["mode"], metric["subset"]
                part = [r for r in rows if (r["variant"] == "clean") == (subset == "clean")]
                outcomes = [evaluate(r, mode, cache[r["id"], "2" in mode]) for r in part]
                self.assertEqual(int(metric["n"]), len(part))
                for key in ("correct", "violation", "input_review", "output_review", "other", "error"):
                    self.assertEqual(int(metric[key]), outcomes.count(key))
