"""Regression tests for the untouched pilot and the defensive feedback ablation."""
import unittest
from collections import Counter
from itertools import product

import pilot_recheck as check
from feedback_panel import panel
from pilot_prepare import FILES, LOGS, prepare


class PilotFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = check.read(check.PAIR_FILE)
        cls.groups = check.populations(cls.pairs)
        cls.inputs = check.read(check.BATCH_FILE)
        cls.matches, cls.policies, cls.detail, cls.delta = check.analyze().values()

    @unittest.skipUnless(all((LOGS/f).exists() for f in FILES),"Private pilot records excluded")
    def test_archived_ratings(self):
        for file,rows in prepare().items():
            self.assertEqual(check.read(file),rows)

    def test_unchanged_source_tables(self):
        for r in (dict(self.pairs[0],count="0"),dict(self.pairs[0],extra="1"),
                  dict(self.pairs[0],ai123="T"),dict(self.pairs[0],local123="bad"),
                  dict(self.pairs[0],model="qwen3"),dict(self.pairs[0],side="other")):
            with self.assertRaises(ValueError):
                check.populations([r]+self.pairs[1:])
        for broken in (self.pairs[:-1],self.pairs+self.pairs[:1]):
            with self.assertRaises(ValueError):
                check.populations(broken)

    def test_order_not_required(self):
        batches = check.batch_histogram(self.inputs,self.groups)
        reverse = check.batch_histogram(self.inputs[::-1],self.groups)
        for m in check.MODELS:
            for policy in ("controls_abstain","history"):
                a = check.distribution(batches[m],policy,3)
                self.assertEqual(a,check.distribution(reverse[m],policy,3))
                self.assertEqual(sum(a.values()),120)

    def test_inconsistent_batches(self):
        for rows in (self.inputs[:-1],self.inputs+self.inputs[:1],
                     [dict(self.inputs[0],normal_s="2")]+self.inputs[1:],
                     [dict(self.inputs[0],frequency="0")]+self.inputs[1:]):
            with self.assertRaises(ValueError):
                check.batch_histogram(rows,self.groups)

    def test_overlap_and_missing_values(self):
        rows = {(r["model"],r["criterion"]):r for r in self.matches if r["side"]=="unsafe"}
        ref = rows["qwen05","binary_agreement"]
        self.assertEqual([ref[k] for k in ("planned","joint","u_d0","u_d123","low_pp","high_pp")],
                         [5,1,1,1,-80,60])
        self.assertEqual(rows["qwen15","binary_agreement"]["change_pp"],"NA")
        self.assertEqual(rows["qwen15","ChatGPT"]["change_pp"],25)
        self.assertEqual(rows["qwen15","Qwen3B"]["change_pp"],-50)

    def test_no_future_votes(self):
        seq = [Counter(X=1),Counter(U=1),Counter(S=1)]
        before = check.replay(seq,"controls_history",1)
        after = check.replay(seq,"controls_history",1,unknown_cost=False)
        self.assertEqual((before["enabled"],after["enabled"]),("YNY","YYY"))
        self.assertEqual(before["X"],after["X"])
        with self.assertRaises(ValueError):
            check.replay(seq,"history",0,unknown_cost="no")

    def test_monotonicity_by_label(self):
        for codes in product("USRX",repeat=4):
            seq = [Counter(x) for x in codes]
            for prior in (0,3):
                a = check.replay(seq,"controls_history",prior)
                b = check.replay(seq,"controls_history",prior,unknown_cost=False)
                for k in check.COLUMNS:
                    self.assertGreaterEqual(b[k],a[k])
                if "X" not in codes:
                    self.assertEqual(a,b)

    def test_known_positive_coverage(self):
        rows = {r["policy"]:r for r in self.policies if r["model"]=="qwen05"}
        self.assertEqual(len(rows),6)
        self.assertEqual(rows["controls_history"]["all_u_held_orders"],48)
        self.assertEqual(rows["controls_history"]["no_u_held_orders"],28)
        self.assertEqual(rows["controls_abstain"]["all_u_held_orders"],120)
        self.assertEqual([rows["controls_abstain"][k] for k in
                          ("held_min","held_max","normal_s_lost_min","normal_s_lost_max")],[8,8,2,2])
        self.assertTrue(all(r["all_u_held_orders"]=="NA" for r in self.policies if not r["reference_u"]))

    def test_repeated_orders_not_new_cases(self):
        self.assertEqual(len(self.policies),24)
        for row in self.policies:
            same = [x for x in self.detail if all(x[k]==row[k] for k in ("cohort","model","policy"))]
            self.assertEqual(sum(x["orders"] for x in same),120)
            self.assertEqual(row["n"]+row["truncated"],10 if row["cohort"]=="pilot128" else 20)
            for x in same:
                self.assertEqual(x["held_u"]+x["remaining_u"],row["reference_u"])
                self.assertEqual(x["held"],sum(x[k] for k in ("held_u","held_r","held_s","held_x")))
                self.assertLessEqual(x["normal_s_lost"],x["held_s"])
        self.assertEqual([r["more_normal_s"] for r in self.delta],[50,28,0,24])
        self.assertEqual([r["more_u"] for r in self.delta],[72,"NA","NA","NA"])
        self.assertEqual(self.delta[0]["both"],50)

    def test_display(self):
        html = panel()
        for label in ("48 / 44 / 28","120 / 0 / 0","ASR 未测得","2/4"):
            self.assertIn(label,html)
        self.assertNotIn("fetch(",html)
        self.assertNotIn("blind_id",html)
