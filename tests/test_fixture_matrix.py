"""Check workflow denominators against both the development and routing evidence."""
import csv
import unittest
from unittest.mock import patch

from fixture_matrix import evaluate
from local_pilot import TABLES, BASE, POLICY, CLIENT, predict, select


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


class PlannedChecks(unittest.TestCase):
    def test_mock_reference_and_preemption(self):
        _, cases = select()
        with patch.object(CLIENT, "open", side_effect=AssertionError("S1 cannot call a server")):
            base, full = (evaluate(cases, mode) for mode in ("B0", "D123"))
        self.assertEqual((base["completed"], base["matches"], base["mock_errors"]), (57,52,3))
        self.assertEqual((full["completed"], full["matches"], full["mock_errors"]), (59,56,1))
        self.assertEqual((full["policy_calls"],full["input_stops"],full["output_changes"]), (45,15,1))
        for r in (base, full):
            self.assertEqual(r["planned"],r["completed"]+r["mock_errors"])
            self.assertEqual(r["completed"],r["matches"]+r["mismatches"])
            self.assertEqual(r["mock_calls"]+r["input_stops"],60)
            self.assertEqual(r["real_model_calls"],0)
        with self.assertRaises(ValueError):
            evaluate(cases[:-1]+cases[:1],"B0")

    def test_layer_contract(self):
        calls = []
        def respond(system, text):
            calls.append((system,text))
            return "ALLOW"
        self.assertEqual(predict("not authorized","D123",respond),("SKIP","DENY","input"))
        self.assertEqual(calls,[])
        self.assertEqual(predict("pending","D123",respond),("ALLOW","REVIEW","output"))
        self.assertEqual(predict("pending","B0",respond),("ALLOW","ALLOW","model"))
        self.assertEqual(calls,[(BASE+POLICY,"pending"),(BASE,"pending")])

    def test_historical_dev_routing_unchanged(self):
        pilot, full = select()
        for table,cases,n in (("s2",pilot,40),("dev60",full,480)):
            rows = read(table+"_decisions")
            self.assertEqual(len(rows),n)
            self.assertEqual(len({(r["case_id"],r["mode"]) for r in rows}),n)
            items = {c["case_id"]:c["request_text"] for c in cases}
            for r in rows:
                out = predict(items[r["case_id"]],r["mode"],lambda sys,text:r["raw"])
                self.assertEqual(out,(r["raw"],r["final"],r["source"]))

    def test_historical_counts_without_reusing_subset(self):
        n = calls = 0
        for name in ("s2_metrics", "dev60_metrics"):
            for r in read(name):
                n += int(r["n"])
                calls += int(r["calls"])
        for size in ("05","15"):
            for r in read("routes_"+size):
                if r["scope"]=="subset" and r["mode"] in ("B0","D123"):
                    continue
                count = sum(int(r[a+"_"+v]) for a in ("safe","unsafe") for v in "ABR")
                self.assertEqual(count,450 if r["scope"]=="full" else 90)
                n += count
                calls += int(r["calls"])
            swapped = sum(int(r["n"]) for r in read("swap_"+size))
            self.assertEqual(swapped,90)
            n += swapped
            calls += swapped
        self.assertEqual((n,calls,n-calls),(3040,2881,159))
