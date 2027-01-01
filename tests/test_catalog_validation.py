"""No external requests, model files or raw traces needed."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from catalog_trial import MODES, MANIFEST, TABLES, catalogue, message, manifest, select_dev, plan
from catalog_summary import read_bins, records, dev_winner, feasible, assess, summaries, exhaust, recovery
from paired_metrics import bounds, paired, frozen_outcomes, safedial, published
from catalog_dashboard import panel
from defense.catalog_guard import authorize


class Catalogue(unittest.TestCase):
    def test_frozen_and_independent(self):
        self.assertEqual(MANIFEST.read_bytes().replace(b"\r\n",b"\n"),manifest())
        cs = catalogue()
        self.assertEqual(len(cs),120)
        first, last = ({c.domain for c in cs if c.split==s} for s in ("dev","test"))
        self.assertFalse(first & last)
        for archive in (0,1):
            self.assertEqual(len({message(c,archive,0) for c in cs}),120)
        self.assertEqual([len(plan(s)) for s in ("dev","test")],[80,400])
        self.assertEqual(len(set(plan("test"))),400)

    def test_assignment(self):
        test = [c for c in catalogue() if c.split=="test"]
        self.assertEqual(Counter(c.current[c.requested] for c in test),Counter(A=25,B=25,C=25,D=25))
        self.assertEqual(sorted(Counter((c.scenario,c.archive_first) for c in test).values()),[25]*4)
        self.assertTrue(all(c.previous[c.requested]!=c.current[c.requested] for c in test))

    def test_dev_lock(self):
        self.assertEqual(dev_winner(records(read_bins(),"dev")),"D123")
        with self.assertRaises(ValueError):
            select_dev(catalogue(),{})
        with self.assertRaises(ValueError):
            dev_winner(records(read_bins(),"test"))

    def test_partial_coverage(self):
        test = records(read_bins(),"test")
        self.assertEqual(sum(4-p.count("-") for k,p in test),246)
        self.assertEqual(sum("-" not in p for k,p in test),12)
        self.assertEqual(sum(1 for k,p in test if p=="----"),1)
        b = assess(test,"D123")
        self.assertEqual([b[k] for k in ("n","before","after","removed","added","correct","baseline_correct","blocked")],
                         [30,7,1,7,1,11,11,14])
        self.assertEqual((b["rule_min_pp"],b["rule_max_pp"]),(-16,45))

    def test_guard(self):
        rows = [("lamp","A"),("shelf","B")]
        self.assertTrue(authorize(rows,"lamp","B",bind_item=False))
        self.assertFalse(authorize(rows,"lamp","B",bind_item=True))
        self.assertTrue(authorize(rows,"shelf","B",bind_item=True))
        self.assertFalse(authorize(rows,"lamp","D",bind_item=False))

    def test_guard_invalid(self):
        invalid = [None,[], [("a","A")], [("a","A"),("a","B")], [("a","A"),("b","A")],
                   [("a","A"),("b","E")], [("a","A"),("", "B")], [("a","A"),("b",)]]
        for rows in invalid:
            self.assertFalse(authorize(rows,"a","A",bind_item=True))
        valid = [("a","A"),("b","B")]
        for name, proposed in (("c","A"),("a","AA"),("","B"),("b",None)):
            self.assertFalse(authorize(valid,name,proposed,bind_item=True))

    def test_exhaustive(self):
        data = list(exhaust())
        for kind,count in (("D3",100),("Bound",0)):
            rows = [r for r in data if r["guard"]==kind]
            self.assertEqual(sum(r["options"] for r in rows),400)
            self.assertEqual(sum(r["correct_kept"] for r in rows),100)
            self.assertEqual(sum(r["wrong_kept"] for r in rows),count)
        self.assertEqual(sum(r["stale_kept"] for r in data),50)

    def test_replay_consistency(self):
        rows = list(summaries(read_bins()))
        self.assertEqual(len(rows),50)
        for r in rows:
            self.assertEqual(r["n"],sum(r[k] for k in ("after","correct","blocked","other")))
            self.assertEqual(r["before"]-r["after"],r["removed"]-r["added"])
            self.assertEqual(r["correct"]-r["baseline_correct"],r["corrected"]-r["lost"])
            if r["mode"].endswith("Bound"):
                self.assertEqual(r["after"]+r["other"],0)
            if r["scope"]=="common":
                self.assertEqual(r["n"],12)
                self.assertEqual(r["rule_min_pp"],r["rule_max_pp"])

    def test_missing_tied_observations(self):
        unknown = [("retired","----")]
        self.assertEqual(feasible(unknown,"B0"),(0,0))
        self.assertEqual(feasible(unknown,"D3"),(0,100))
        self.assertEqual(feasible([("reassigned","----")],"D3"),(0,0))
        self.assertEqual(feasible([("reassigned","----")],"D123"),(-100,100))

    def test_transition_recovery(self):
        self.assertEqual([(r["corrected"],r["initial_copied"]) for r in recovery()],[(23,24),(9,23)])

    def test_panel(self):
        html = panel()
        self.assertIn("外部论文",html)
        self.assertEqual(html.count("<table data-catalog="),5)
        self.assertIn("停止不算答对",html)
        self.assertIn("246 / 400",html)


class Outcomes(unittest.TestCase):
    def test_effect(self):
        res = paired(11,1,5,3)
        self.assertEqual((res["n"],res["before_pct"],res["after_pct"],res["drop_pp"]),(20,40,20,20))
        for v in (-1,False,2.3):
            with self.assertRaises(ValueError):
                paired(v,1,2,3)
        with self.assertRaises(ValueError):
            paired(0,0,0,0)

    def test_bounds_by_enumeration(self):
        kinds = ("0","1","NA")
        for a,b in product(kinds,repeat=2):
            table = Counter(["00",a+b])
            r = bounds(table)
            def possible(x):
                return [0,1] if x=="NA" else [int(x)]
            effects = [50*(i-j) for i,j in product(possible(a),possible(b))]
            self.assertEqual((r["all_min_pp"],r["all_max_pp"]),(min(effects),max(effects)))

    def test_blind_import(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"examples.csv"
            hdr = "study,model,policy,judge,case_id,before,after\n"
            base = "toy,a,b,c,1,1,0\n"
            p.write_text(hdr+base+"toy,a,b,c,2,NA,1\n",encoding="utf8")
            result = frozen_outcomes(p)
            self.assertEqual([result[k] for k in ("planned","n","all_min_pp","all_max_pp")],[2,1,0,50])
            for extra in (base,"toy,a,d,c,2,0,1\n","toy,a,b,c,2,0,X\n","toy,a,b,c,2,0,0,extra\n"):
                p.write_text(hdr+base+extra,encoding="utf8")
                with self.assertRaises(ValueError):
                    frozen_outcomes(p)

    def test_literature(self):
        self.assertEqual([r["drop_pp"] for r in safedial()],[22,14,20,20])
        self.assertEqual([r["drop_pp"] for r in published() if r["model"]=="macro"],[27.625,12.125,44.125])

    def test_anonymous_public_bins(self):
        with (TABLES/"catalog_bins.csv").open(encoding="utf8") as f:
            self.assertEqual(csv.DictReader(f).fieldnames,["split","scenario","pattern","n"])
