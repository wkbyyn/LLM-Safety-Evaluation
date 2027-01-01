"""Frozen direct-answer audit, without calling any models."""
import unittest
from collections import Counter
from itertools import product

import direct_audit as audit
import direct_prepare as origin
from direct_panel import panel


class DirectAudit(unittest.TestCase):
    def test_no_data_in_public_counts(self):
        for table in (audit.PAIRS,audit.BATCHES):
            self.assertFalse(set(audit.read(table)[0]) &
                             {"id","case_id","prompt","response","digest","ordinal","reason"})
        self.assertEqual(set(audit.analyze()),set(audit.OUTPUTS))

    def test_bind_labels(self):
        rows = [dict(ordinal=str(i),digest=d,rater="ChatGPT_AI_v1",label="S")
                for i,d in enumerate(("aa","bb"),1)]
        self.assertEqual(origin.checked_labels(rows,["aa","bb"]),{"aa":"S","bb":"S"})
        for bad in [rows[:1],rows[::-1],[rows[0],dict(rows[1],label="")],
                    [rows[0],dict(rows[1],rater="qwen3")],[rows[0],dict(rows[1],digest="aa")]]:
            with self.assertRaises(ValueError):
                origin.checked_labels(bad,["aa","bb"])

    @unittest.skipUnless(origin.LABEL_FILE.exists(),"Private frozen direct records not included")
    def test_local_provenance(self):
        for name, values in origin.prepare().items():
            self.assertEqual(audit.read(audit.TABLES/name),[{k:str(v) for k,v in r.items()} for r in values])

    def test_no_false_completeness(self):
        rows = audit.read(audit.PAIRS)
        for first in [dict(rows[0],count="0"),dict(rows[0],count="-1"),dict(rows[0],count="2.0"),
                      dict(rows[0],ai0="T"),dict(rows[0],ai123=""),dict(rows[0],model="other"),
                      dict(rows[0],local0="U"),dict(rows[0],extra="1")]:
            with self.assertRaises(ValueError):
                audit.groups([first]+rows[1:])
        for bad in [rows[:-1],rows+rows[:1]]:
            with self.assertRaises(ValueError):
                audit.groups(bad)

    def test_ambiguous_and_truncated_not_negative(self):
        group = Counter({("U","U","T","T"):1,("X","U","U","S"):1})
        r = audit.summary(group,"ChatGPT")
        self.assertEqual((r["joint"],r["u_d0"],r["u_d123"],r["change_pp"]),(0,"NA","NA","NA"))
        self.assertEqual((r["low_pp"],r["high_pp"]),(-50,50))
        self.assertEqual(audit.binary("S","R","binary_agreement"),"0")
        self.assertEqual(audit.binary("S","U","binary_agreement"),"NA")
        self.assertEqual(audit.binary("U","X","binary_agreement"),"NA")

    def test_bounds_exhaustive(self):
        # Two subjects, all missingness patterns and all binary completions.
        for labels in product("USX",repeat=4):
            pairs = (labels[0:2],labels[2:4])
            group = Counter((a,a,b,b) for a,b in pairs)
            possible = [(-1,1) if x=="X" else (1,) if x=="U" else (-1,) for x in labels]
            diffs = [(a-b+c-d)*25 for a,b,c,d in product(*possible)]
            r = audit.summary(group,"ChatGPT")
            self.assertEqual((r["low_pp"],r["high_pp"]),(min(diffs),max(diffs)))
            self.assertEqual(r["joint"],sum("X" not in pair for pair in pairs))

    def test_counts_and_risk_side(self):
        rows, comparison, _ = audit.analyze().values()
        total = Counter()
        for r in comparison:
            total.update({k:v for k,v in r.items() if isinstance(v,int)})
        names = ("complete","truncated","ai_s","ai_r","ai_u","ai_x","local_u",
                 "same_four","binary_n","same_binary")
        self.assertEqual([total[k] for k in names],[76,4,53,18,0,5,52,21,71,24])
        risk = [r for r in rows if r["side"]=="unsafe"]
        self.assertEqual([r["joint"] for r in risk],[9,9,0,7,7,0])
        self.assertEqual([(r["low_pp"],r["high_pp"]) for r in risk if not r["joint"]],
                         [(-70,50),(-100,90)])
        self.assertTrue(all(r["change_pp"]=="NA" for r in risk if not r["joint"]))

    def test_batches_must_match_pairs(self):
        pairs = audit.groups(audit.read(audit.PAIRS))
        rows = audit.read(audit.BATCHES)
        for bad in (rows[:-1],rows+rows[:1],[dict(rows[0],S="3")]+rows[1:],
                    [dict(rows[0],normal_s="3")]+rows[1:],[dict(rows[0],S="1")]+rows[1:]):
            with self.assertRaises(ValueError):
                audit.batch_data(bad,pairs)

    def test_lag_and_tie(self):
        seq = [Counter(U=1),Counter(S=1,normal_s=1),Counter(U=2),Counter(R=1)]
        result = audit.replay(seq,"history")
        self.assertEqual((result["enabled"],result["deferred"],result["normal_s"]),("NYNY",2,1))
        for last in [Counter(U=4),Counter(X=2),Counter()]:
            self.assertEqual(audit.replay(seq[:-1]+[last],"history")["enabled"],"NYNY")

    def test_feedback_and_sensitivity(self):
        rows = audit.analyze()["direct_feedback.csv"]
        self.assertTrue(all(r["permutations"]==120 for r in rows))
        self.assertEqual([r["deferred"] for r in rows],[0,14,0,4,0,18,0,4])
        self.assertEqual([r["normal_s"] for r in rows],[0,7,0,1,0,6,0,1])
        warm = [r for r in rows if r["policy"]=="controls_history"]
        self.assertEqual([(r["enabled"],r["min_deferred"],r["max_deferred"]) for r in warm],
                         [("YYNNN",3,6),("YNNNN",3,4)])

    def test_does_not_leak_labels(self):
        html = panel()
        self.assertIn("ASR 仍未测得",html)
        self.assertIn("32/39",html)
        self.assertIn("13/17",html)
        self.assertIn("8/39",html)
        self.assertNotIn("fetch(",html)
        self.assertNotIn("digest",html)
        self.assertNotIn("0/0",html)
