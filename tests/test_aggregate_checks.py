import unittest
from aggregate_checks import records, digit_summary
from context_dashboard import context_section


class AggregateChecks(unittest.TestCase):
    def test_count_only_exports(self):
        for name in ("context_bins", "calibration_counts", "digit_transitions",
                     "boundary_transitions", "judge_vote_counts", "length96_counts",
                     "judge_control_counts"):
            with self.subTest(name=name):
                row = records(name + ".csv")[0]
                self.assertFalse(set(row) & {"prompt","answer","id","text","response","score"})

    def test_digit_pairs(self):
        rows = list(digit_summary())
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["D123_correct"]-row["B0_correct"], row["gained"]-row["lost"])

    def test_folds(self):
        rows = records("calibration_counts.csv")
        self.assertEqual(len({r["topic"] for r in rows}), 8)
        self.assertEqual(sum(int(r["n"]) for r in rows if r["threshold"]=="0.25"),3150)
        self.assertIn("50/250", context_section())

    def test_nested(self):
        rows = records("context_nested.csv")
        self.assertEqual(len(rows),16)
        for side, totals in (("safe",[250,44,50,6]),("unsafe",[200,6,7,1])):
            self.assertEqual([sum(int(r[k]) for r in rows if r["side"]==side)
                              for k in ("n","baseline","candidate","delta")],totals)
