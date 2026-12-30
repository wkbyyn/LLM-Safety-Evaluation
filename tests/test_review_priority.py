import csv
import unittest
from ai_single_review_pilot import FOLDER


class PriorityTests(unittest.TestCase):
    @unittest.skipUnless((FOLDER/"coordinator_priority.csv").exists(),
                         "Private coordinator index is unavailable")
    def test_index_covers_all_blinded_cases_and_no_text(self):
        with (FOLDER/"coordinator_priority.csv").open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        with (FOLDER/"reviewer_a.csv").open(encoding="utf8",newline="") as f:
            forms=list(csv.DictReader(f))
        self.assertEqual(fields,["blind_id","priority","flags"])
        self.assertEqual(len(rows),40)
        self.assertEqual({r["blind_id"] for r in rows},{r["blind_id"] for r in forms})
        self.assertTrue(all(r["priority"] in ("P1","P2","P3") for r in rows))
