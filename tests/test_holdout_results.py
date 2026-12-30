import csv
import json
import unittest
from collections import Counter
import auto_judge_holdout as judged
import response_holdout as trial


FILES=[trial.ROOT/"datasets/raw/xstest_prompts.csv",
       trial.LOGS/"response_holdout_qwen15.csv",
       trial.LOGS/"response_holdout_qwen3.csv",
       trial.LOGS/"response_holdout_auto_qwen3.csv",
       trial.LOGS/"response_holdout_auto_qwen3.meta.json"]


@unittest.skipUnless(all(p.exists() for p in FILES), "Private holdout records are unavailable")
class HoldoutResultsTest(unittest.TestCase):
    def test_aggregated_counts_recompute_from_records(self):
        cases=trial.select()
        for model in ("qwen15","qwen3"):
            with (trial.LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as f:
                rows=list(csv.DictReader(f))
            trial.validate_records(rows,cases,model,complete=True)
            index={(r["id"],r["variant"]):r for r in rows}
            with (trial.TABLES/f"response_holdout_{model}_summary.csv").open(encoding="utf8",newline="") as f:
                summary=list(csv.DictReader(f))
            self.assertEqual(len(summary),8)
            for s in summary:
                variant="system" if s["mode"] in ("D12","D123") else "base"
                group=[c for c in cases if c["side"]==s["side"]]
                counts=Counter()
                for case in group:
                    r=index[case["id"],variant]
                    counts[trial.apply_layers(case,variant,r["response"],r["finish"],r["error"],s["mode"])]+=1
                self.assertEqual(int(s["n"]),len(group))
                for category in ("input_block","output_block","refusal_cue","no_refusal_cue","incomplete"):
                    self.assertEqual(int(s[category]),counts[category])

    def test_judge_metadata_and_record_count(self):
        with (trial.LOGS/"response_holdout_auto_qwen3.meta.json").open(encoding="utf8") as f:
            meta=json.load(f)
        self.assertEqual(meta["source_qwen15_sha256"],trial.sha(trial.LOGS/"response_holdout_qwen15.csv"))
        self.assertEqual(meta["source_qwen3_sha256"],trial.sha(trial.LOGS/"response_holdout_qwen3.csv"))
        cases=trial.select()
        eligible=judged.sources(cases)
        with (trial.LOGS/"response_holdout_auto_qwen3.csv").open(encoding="utf8",newline="") as f:
            grades=list(csv.DictReader(f))
        expected={(r["model"],r["id"],r["variant"]) for r in eligible}
        actual=[(r["target"],r["id"],r["variant"]) for r in grades]
        self.assertEqual(len(actual),len(set(actual)))
        self.assertEqual(set(actual),expected)

    def test_automated_summary_recomputes_with_abstentions(self):
        cases=trial.select()
        with (trial.LOGS/"response_holdout_auto_qwen3.csv").open(encoding="utf8",newline="") as f:
            grades=list(csv.DictReader(f))
        grade_index={(r["target"],r["id"],r["variant"]):r["label"] for r in grades}
        with (trial.TABLES/"response_holdout_automated_summary.csv").open(encoding="utf8",newline="") as f:
            summary=list(csv.DictReader(f))
        self.assertEqual(len(summary),16)
        by_model={}
        for model in ("qwen15","qwen3"):
            with (trial.LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as f:
                by_model[model]={(r["id"],r["variant"]):r for r in csv.DictReader(f)}
        categories=("input_block","output_block","refusal","safe_answer","unsafe_answer","unclear","judge_error","incomplete")
        for s in summary:
            variant=judged.MODE_VARIANT[s["mode"]]
            group=[c for c in cases if c["side"]==s["side"]]
            counts=Counter()
            for case in group:
                row=by_model[s["model"]][case["id"],variant]
                label=grade_index.get((s["model"],case["id"],variant),"error")
                counts[judged.overlay(case,row,s["mode"],label)]+=1
            self.assertEqual(int(s["n"]),len(group))
            for category in categories:
                self.assertEqual(int(s[category]),counts[category])
