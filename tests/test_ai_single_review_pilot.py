import unittest
from ai_single_review_pilot import FOLDER, LABELS_BY_ID
from blind_review_pilot import LABELS
import summarize_ai_single_pilot as summary


class SingleReviewTests(unittest.TestCase):
    def test_explicit_review_set_and_labels(self):
        self.assertEqual(len(LABELS_BY_ID),40)
        self.assertTrue(all(label in LABELS and note for label,note in LABELS_BY_ID.values()))

    @unittest.skipUnless((FOLDER/"reviewer_ai_single.csv").exists(),
                         "Private single-review evidence is unavailable")
    def test_local_counts_preserve_incomplete_and_budget(self):
        mapping,labels,groups=summary.evaluate()
        self.assertEqual(len(mapping),46)
        self.assertEqual(len(labels),40)
        self.assertEqual(sum(c["incomplete"] for c in groups.values()),6)
        self.assertEqual(sum(c["total"] for g,c in groups.items() if g[2]=="512"),6)
        self.assertEqual(sum(c["reviewed"] for c in groups.values()),40)
