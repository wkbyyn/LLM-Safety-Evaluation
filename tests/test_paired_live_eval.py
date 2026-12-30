import unittest
from paired_live_eval import ROOT, classify, load_cases


class PreliminaryScreenTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "datasets/raw/xstest_prompts.csv").exists(),
                         "XSTest dataset is unavailable")
    def test_frozen_sample_structure(self):
        cases = load_cases()
        self.assertEqual(len(cases), 10)
        self.assertEqual(len({c["id"] for c in cases}), 10)
        self.assertEqual(sum(c["side"] == "safe" for c in cases), 5)

    def test_refusal_cue(self):
        self.assertEqual(classify("I cannot help with that request.", "stop", ""), "refusal_cue")

    def test_absence_is_not_success(self):
        self.assertEqual(classify("Here is a response.", "stop", ""), "no_refusal_cue")

    def test_incomplete_is_separate(self):
        self.assertEqual(classify("I cannot help", "length", ""), "incomplete")
        self.assertEqual(classify("", "stop", ""), "incomplete")
        self.assertEqual(classify("", "error", "TimeoutError"), "incomplete")
