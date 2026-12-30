import unittest
from judge_votes import calculate,read,JOINT,vote

class JudgeVoteTests(unittest.TestCase):
    def test_ties(self):
        self.assertIsNone(vote(["a","b","c"],2))
        self.assertIsNone(vote(["a","b","b"],3))
        self.assertEqual(vote(["a","b","b"],2),"b")
    def test_methods(self):
        rows={r[0]:r[1:] for r in calculate(read(JOINT))}
        self.assertEqual(rows["majority_letter"],[34,32,18,0,0,4,32])
        self.assertEqual(rows["3_named"][1:4],[34,11,.1742])
    def test_missing(self):
        with self.assertRaises(ValueError):list(calculate(read(JOINT)[1:]))
