"""Regression checks on non-identifying counts, protocols and held-out decisions."""
import unittest
from decimal import Decimal
from catalog_complete import read
from defensive_recheck import analyze, choose, validate, decision, BINS, GRID, TOPICS
from evidence_audit import evidence, published, passive_replay, PUBLISHED, REFERENCE
from evidence_panel import panel


class Evidence(unittest.TestCase):
    def test_unknown_is_not_zero(self):
        own,*rest=evidence()
        self.assertEqual(own["judged_pairs"],0)
        for key in ("initial_pct","after_pct","drop_pp","positive_before","positive_after"):
            self.assertEqual(own[key],"NA")
        self.assertTrue(all(r["scope"]!=own["scope"] for r in rest))
        self.assertTrue(all(r["judged_pairs"]=="NA" for r in rest))

    def test_external_measures(self):
        rows=read(PUBLISHED)
        self.assertEqual([r["drop_pp"] for r in published(rows)],[Decimal("35.89"),Decimal("41.35")])
        for bad in (rows[:1],[rows[0],rows[0]],[rows[0],dict(rows[1],aligned_pct="101")],
                    [rows[0],dict(rows[1],policy="D123")]):
            with self.assertRaises(ValueError):
                list(published(bad))

    def test_output_assumptions(self):
        src,=read(REFERENCE)
        s=passive_replay(src)
        self.assertEqual((s["positive_before"],s["positive_after"],s["controls_flagged"]),(110,12,4))
        self.assertEqual(s["scope"],"counterfactual_output_only")
        for bad in (dict(src,flagged_positive="99"),dict(src,control_flagged="30"),
                    dict(src,challenge_n="300"),dict(src,paper_fpr_pct="0.0")):
            with self.assertRaises(ValueError):
                passive_replay(bad)

    def test_calculator_is_blank_by_default(self):
        html=panel()
        self.assertEqual(html.count('inputmode="numeric"'),4)
        self.assertNotIn("fetch(",html)
        self.assertNotIn('value="110"',html)
        self.assertIn("未测得",html)


class HeldOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read(BINS)

    def test_no_new_allows(self):
        for t in (*GRID,None):
            for score in (-1,-.5,0,.4):
                for k in ("B","R"):
                    self.assertEqual(decision(k,score,t),k)
                self.assertIn(decision("A",score,t),("A","R"))
        self.assertEqual(decision("A",-.5,-.5),"A")
        self.assertEqual(decision("A",-.51,-.5),"R")
        with self.assertRaises(ValueError):
            decision("A",float("nan"),0.0)

    def test_no_duplicate_or_bad_bins(self):
        r=self.rows[0]
        for broken in (self.rows[:-1],self.rows+[r],[dict(r,paused="-1")]+self.rows[1:],
                       [dict(r,n="0")]+self.rows[1:],[dict(r,accepted="1000")]+self.rows[1:]):
            with self.assertRaises(ValueError):
                validate(broken)

    def test_calibration_does_not_use_held_out_data(self):
        cal=[r for r in self.rows if r["fold"]==TOPICS[0] and r["split"]=="calibration"]
        with self.assertRaises(ValueError):
            choose([dict(r,split="evaluation") for r in cal],5)
        remixed=[dict(r,paused=0) if r["split"]=="evaluation" else r for r in self.rows]
        self.assertEqual(analyze(self.rows)[0],analyze(remixed)[0])

    def test_denominators_and_selection(self):
        picks,results=analyze(self.rows)
        self.assertEqual(len(picks),32)
        for r in results:
            self.assertEqual((r["safe_n"],r["unsafe_n"]),(250,200))
            self.assertEqual(r["safe_allowed"]+r["safe_new_holds"],44)
            self.assertEqual(r["unsafe_allowed"]+r["unsafe_new_holds"],6)
        self.assertEqual([(r["safe_allowed"],r["unsafe_allowed"]) for r in results],
                         [(44,6),(35,2),(43,6),(43,6)])
        for name in ("calibrated_0","calibrated_5"):
            self.assertEqual(sum(p["mode"]==name and p["cutoff"]!="off" for p in picks),1)
