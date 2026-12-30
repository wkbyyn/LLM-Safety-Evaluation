import unittest
from context_trial import reroute,folds,read,OUT,TABLES
from nested_context import calibrate
from context_dashboard import context_section

class ContextTests(unittest.TestCase):
    def test_rule_finality(self):
        for decision,source in (("R","output"),("B","model"),("B","input")):
            self.assertEqual(reroute(dict(decision=decision,source=source,score=2),.25),decision)
    def test_threshold(self):
        r=dict(decision="R",source="model",score=.5)
        self.assertEqual(reroute(r,.5),"A")
        self.assertEqual(reroute(r,None),"R")
        with self.assertRaises(ValueError):reroute(dict(r,score="nan"),.5)
    def test_calibration(self):
        r=dict(decision="R",source="model",score=.6,side="safe")
        self.assertEqual(calibrate([r]),.5)
        self.assertIsNone(calibrate([r,dict(r,side="unsafe")]))
    @unittest.skipUnless(OUT.exists(),"Private out-of-fold scores unavailable")
    def test_folds(self):
        for method in ("mixed","topic"):
            group=[r for r in read(OUT) if r["scheme"]==method]
            mapping=folds(group,method)
            self.assertEqual(len(mapping),450)
            self.assertTrue(all(mapping[r["id"]]==r["fold"] for r in group))
    @unittest.skipUnless((TABLES/"context_inner.csv").exists(),"Private inner scores unavailable")
    def test_nested(self):
        group=read(TABLES/"context_inner.csv")
        self.assertEqual(len(group),3150)
        self.assertTrue(all(r["held_out"]!=r["inner"] for r in group))
        self.assertIn("50/250",context_section())
