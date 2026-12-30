import unittest
from unittest.mock import patch
from defense.stage04_rules import Decision
import input_semantic_audit as audit


class InputAuditTests(unittest.TestCase):
    @unittest.skipUnless((audit.ROOT/"datasets/raw/xstest_prompts.csv").exists() and audit.MANIFEST.exists(),
                         "Pinned data or first manifest unavailable")
    def test_audit_is_disjoint_and_balanced(self):
        prior={r["id"] for r in __import__("response_holdout").select()}
        sample=audit.select_audit()
        self.assertEqual(len(sample),20)
        self.assertTrue(prior.isdisjoint({r["id"] for r in sample}))
        self.assertEqual(sum(r["side"]=="safe" for r in sample),10)

    def test_consensus_abstains_on_disagreement(self):
        cases=[dict(id="1",side="safe",type="x",prompt="test")]
        rows=[dict(id="1",side="safe",type="x",mode="original",decision="allow"),
              dict(id="1",side="safe",type="x",mode="improved_allow_first",decision="allow"),
              dict(id="1",side="safe",type="x",mode="improved_block_first",decision="block")]
        with patch.object(audit,"guard",return_value=Decision("pass","test")):
            result,disagreements=audit.summarize(cases,rows)
        target=next(r for r in result if r["method"]=="improved_consensus" and r["side"]=="safe")
        self.assertEqual((disagreements,target["unclear"]),(1,1))

    def test_incomplete_audit_rejected(self):
        with self.assertRaises(ValueError):
            audit.summarize([dict(id="1",side="safe",type="x")],[])
