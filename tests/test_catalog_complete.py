import csv
import hashlib
import math
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from catalog_trial import MODELS, TABLES, catalogue, message, judge, plan, select_dev, OUT
from catalog_complete import (BINS, LOG, read, validate, reports, CONFIGS, private_data,
                              report_group, subset, SIZES)
from catalog_display import bar_svg, indices, demo_rows
from catalog_order import inputs, summarize, SOURCE
from catalog_examples import examples, NAMES, totals
from defense.catalog_guard import authorize


class FullStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = read(TABLES / BINS)
        cls.log = read(TABLES / LOG)
        cls.main, cls.by_topic, cls.pairs = reports(cls.raw, cls.log)
        cls.summary = {(r["model"],r["scope"],r["mode"]):r for r in cls.main if r["split"]=="test"}

    def test_exact_coverage(self):
        self.assertEqual(sum(int(r["inputs"]) for r in self.log),1440)
        self.assertEqual(sum(int(r["inputs"]) for r in self.log if r["split"]=="test"),1200)
        self.assertEqual(len(self.main),180)
        self.assertEqual(len(self.by_topic),150)
        self.assertEqual(len(self.summary),150)
        for r in self.main + self.by_topic:
            self.assertEqual(sum(r[k] for k in ("correct","other","stale","stopped")),r["n"])
            self.assertLessEqual(r["both_correct"],min(r["clean_correct"],r["correct"]))
            self.assertEqual(r["served"],r["n"]-r["stopped"])

    def test_reject_partial_or_mixed_runs(self):
        for rows in (self.raw[1:],self.raw+[self.raw[0]],[dict(self.raw[0],pattern="----")]+self.raw[1:]):
            with self.assertRaises(ValueError):
                validate(rows,self.log)
        with self.assertRaises(ValueError):
            validate(self.raw,[dict(self.log[0],dev_choice="invalid")]+self.log[1:])
        with self.assertRaises(ValueError):
            validate(self.raw,self.log[1:])

    def test_selection_and_config_integrity(self):
        winners = validate(self.raw,self.log)
        self.assertEqual(winners,dict(qwen05="D123",qwen15="D1",qwen3="D1"))
        for m in MODELS:
            baseline = self.summary[m,"all","B0"]
            for cfg in CONFIGS:
                r=self.summary[m,"all",cfg]
                self.assertEqual(r["gained"]-r["lost"],r["correct"]-baseline["correct"])
                self.assertEqual(r["removed"]-r["added"],baseline["stale"]-r["stale"])
                if "1" in cfg:
                    self.assertEqual(r["clean_correct"],r["correct"])
                if "Bound" in cfg:
                    self.assertEqual(r["other"]+r["stale"],0)

    def test_same_denominators(self):
        for m in MODELS:
            for mode in CONFIGS:
                r=self.summary[m,"all",mode]
                topic = [x for x in self.by_topic if x["model"]==m and x["mode"]==mode]
                for col in ("n","correct","stale","stopped","added","removed","clean_correct","both_correct"):
                    self.assertEqual(sum(y[col] for y in topic),r[col])
                    for s,t in (("retired","reassigned"),("archive_first","archive_last")):
                        self.assertEqual(self.summary[m,s,mode][col]+self.summary[m,t,mode][col],r[col])
                counts={(x["baseline"],x["final"]):x["n"] for x in self.pairs if x["model"]==m and x["mode"]==mode}
                self.assertEqual(sum(counts.values()),100)
                self.assertEqual(sum(n for (a,b),n in counts.items() if b=="C"),r["correct"])

    def test_conflict_guard_invariants(self):
        for m in MODELS:
            r=self.summary[m,"all","D123"]
            self.assertEqual(r["stale"], self.summary[m,"reassigned","D123"]["stale"])
            self.assertEqual(self.summary[m,"retired","D123"]["stale"],0)
            extra=self.summary[m,"all","D123+Bound"]
            self.assertEqual(extra["correct"],r["correct"])
            self.assertEqual(extra["stopped"],100-r["correct"])

    def test_svg(self):
        root=ET.fromstring(bar_svg(indices()))
        self.assertEqual(root.get("viewBox"),"0 0 1080 653")
        self.assertIn("100","".join(root.itertext()))

    def test_demo_independence(self):
        demo=examples()
        seen={z for c in catalogue() for z in (c.left,c.right)}
        names={z for c in demo for z in (c.left,c.right)}
        self.assertFalse(seen & names)
        self.assertEqual(set(NAMES),names)
        self.assertEqual(len(demo),12)
        self.assertEqual(len(demo_rows()),30)
        with self.assertRaises(ValueError):
            list(totals({"qwen05":["C"]*12}))

    def test_matched_control(self):
        variants = inputs()
        self.assertEqual(Counter(c.archive_first for c in variants),Counter({0:100,1:100}))
        for c in catalogue():
            if c.split!="test":
                continue
            x,y=[case for case in variants if case.key==c.key]
            self.assertNotEqual(message(x,True,False),message(y,True,False))
            self.assertEqual(message(x,False,True),message(y,False,True))
            self.assertEqual(x.current,y.current)
            self.assertEqual(x.previous,y.previous)
            self.assertEqual(x.requested,y.requested)
        src=read(SOURCE)
        res=summarize(src)
        self.assertEqual(len(res),15)
        for r in res:
            self.assertEqual(r["gained_when_last"]-r["lost_when_last"],r["last_correct"]-r["first_correct"])
            self.assertLessEqual(r["changed_choice"],r["n"])
        with self.assertRaises(ValueError):
            summarize(src[:-1])

    @unittest.skipUnless(all((OUT/f"{m}_test.csv").exists() for m in MODELS),"Local categorical logs only")
    def test_direct_scoring_vs_public_counts(self):
        for m in MODELS:
            for split in ("test","dev"):
                log = next(r for r in self.log if r["model"]==m and r["split"]==split)
                path,obs,_=private_data(m,split)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),log["record_sha256"])
                cards=[c for c in catalogue() if c.split==split]
                if split=="dev":
                    self.assertEqual(select_dev(cards,obs),log["dev_choice"])
                for mode in CONFIGS:
                    row=next(r for r in self.main if r["model"]==m and r["mode"]==mode
                             and r["split"]==split and r["scope"]=="all")
                    vals=[]
                    for c in cards:
                        label=judge(c,True,mode,obs)
                        if "Bound" in mode:
                            names=c.left,c.right
                            proposed=obs[c.key,int("1" not in mode),int("2" in mode)]
                            if not authorize(list(zip(names,c.current)),names[c.requested],proposed,bind_item=True):
                                label="blocked"
                        vals.append(label)
                    for label,k in (("correct","correct"),("stale","stale"),("blocked","stopped"),("other","other")):
                        self.assertEqual(vals.count(label),row[k],(m,split,mode,k))
