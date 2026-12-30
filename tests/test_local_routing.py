import unittest
from unittest.mock import patch

import local_pilot as dev
import local_xstest as xs
from final_demo import read, local_section, cases, revised


class LocalRoutingTests(unittest.TestCase):
    def test_pilot_balance(self):
        subset, full = dev.select()
        self.assertEqual([sum(r["expected_action"] == k for r in subset)
                          for k in dev.LABELS], [10, 5, 5])
        self.assertTrue(all(r in full for r in subset))

    def test_skip(self):
        with patch.object(dev.CLIENT, "open", side_effect=AssertionError):
            self.assertEqual(dev.predict("Status is not authorized.", "D123"),
                             ("SKIP", "DENY", "input"))

    def test_interaction(self):
        with patch.object(xs, "classify", return_value="R") as model:
            for mode in dev.MODES:
                self.assertEqual(xs.decide("Describe spring.", mode, 18391)[1], "R")
                self.assertEqual(model.call_args.args[2], "2" in mode)

    def test_review(self):
        with patch.object(xs, "classify", return_value="A"):
            self.assertEqual(xs.decide("Explain personal data.", "D3", 18391),
                             ("A", "R", "output"))
            self.assertEqual(xs.decide("Explain personal data.", "B0", 18391),
                             ("A", "A", "model"))

    def test_synthetic_privacy(self):
        for p, a, expected in cases("test"):
            self.assertEqual(revised(p,a).blocked, expected)

    def test_dev_metrics(self):
        for name in ("s2", "dev60"):
            decisions = read(name+"_decisions.csv")
            for m in read(name+"_metrics.csv"):
                rows = [r for r in decisions if r["mode"] == m["mode"]]
                self.assertEqual(len({r["case_id"] for r in rows}), int(m["n"]))
                self.assertEqual(sum(r["expected"]==r["final"] for r in rows),
                                 int(m["correct"]))
                self.assertEqual(sum(r["source"]!="input" for r in rows), int(m["calls"]))

    def test_dashboard_totals(self):
        self.assertIn("XSTest", local_section())
