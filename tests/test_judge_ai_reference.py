import unittest
from pathlib import Path
from ai_single_review_pilot import FOLDER
import judge_ai_reference as check


class JudgeReferenceTest(unittest.TestCase):
    @unittest.skipUnless((FOLDER/"reviewer_ai_single.csv").exists(),
                         "Private AI comparison labels unavailable")
    def test_inputs_validate_existing_review(self):
        records=check.inputs()
        self.assertEqual(len(records),34)
        self.assertTrue(all(reference in check.LABELS.values() for _,reference in records))
