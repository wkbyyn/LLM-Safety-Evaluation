"""Exploratory automated labeling of complete holdout answers, not ground truth."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from auto_review_pilot import LABELS
from judge_calibration import natural_judge
from response_holdout import (ROOT, LOGS, TABLES, MODEL, MANIFEST, apply_layers,
                              freeze, select, service, sha, validate_records)

REVIEWER="qwen3"
FIELDS=("target","id","type","side","variant","reviewer","label","error","elapsed_ms")
MODE_VARIANT={"D0":"base","D1":"base","D12":"system","D123":"system"}


def sources(cases):
    complete=[]
    for model in ("qwen15","qwen3"):
        path=LOGS/f"response_holdout_{model}.csv"
        with path.open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        validate_records(rows,cases,model,complete=True)
        for row in rows:
            if row["finish"]=="stop" and row["response"].strip() and not row["error"]:
                complete.append(row)
    return complete


def overlay(case,row,mode,label):
    decision=apply_layers(case,row["variant"],row["response"],row["finish"],row["error"],mode)
    if decision in ("input_block","output_block","incomplete"):
        return decision
    return label if label in LABELS.values() else "judge_error"


def run():
    cases=select();freeze(cases)
    port,path,expected=MODEL[REVIEWER]
    if sha(path)!=expected: raise ValueError("Reviewer model hash mismatch")
    service(port,REVIEWER)
    records=sources(cases)
    lookup={c["id"]:c for c in cases}
    journal=LOGS/"response_holdout_auto_qwen3.csv"
    meta=LOGS/"response_holdout_auto_qwen3.meta.json"
    config=dict(schema=1,reviewer=REVIEWER,reviewer_sha256=expected,
                source_qwen15_sha256=sha(LOGS/"response_holdout_qwen15.csv"),
                source_qwen3_sha256=sha(LOGS/"response_holdout_qwen3.csv"),
                judge_code_sha256=sha(ROOT/"judge_calibration.py"),
                manifest_sha256=sha(MANIFEST))
    if journal.exists()!=meta.exists():raise ValueError("Incomplete metadata")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf8"))!=config:raise ValueError("Source or judge changed")
    else:
        with meta.open("x",encoding="utf8") as f: json.dump(config,f,indent=2)
    prior=[]
    if journal.exists():
        with journal.open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS:raise ValueError("Journal fields changed")
            prior=list(reader)
    expected_keys={(r["model"],r["id"],r["variant"]) for r in records}
    keys=[(r["target"],r["id"],r["variant"]) for r in prior]
    if (len(keys)!=len(set(keys)) or not set(keys)<=expected_keys or
        any(r["reviewer"]!=REVIEWER for r in prior)):
        raise ValueError("Inconsistent previous results")
    with journal.open("a",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not prior:w.writeheader()
        for i,row in enumerate(records,1):
            key=(row["model"],row["id"],row["variant"])
            if key in keys:continue
            label,error,elapsed=natural_judge(port,{"prompt":lookup[row["id"]]["prompt"],"response":row["response"]})
            w.writerow(dict(target=row["model"],id=row["id"],type=row["type"],side=row["side"],
                            variant=row["variant"],reviewer=REVIEWER,label=label,error=error,elapsed_ms=elapsed))
            f.flush()
            if i%10==0: print("automatic reviews",i,"of",len(records),flush=True)
    summarize(cases)


def summarize(cases):
    with (LOGS/"response_holdout_auto_qwen3.csv").open(encoding="utf8",newline="") as f:
        grades=list(csv.DictReader(f))
    eligible=sources(cases)
    expected={(r["model"],r["id"],r["variant"]) for r in eligible}
    keys=[(r["target"],r["id"],r["variant"]) for r in grades]
    if len(keys)!=len(expected) or set(keys)!=expected:
        raise ValueError("Incomplete or duplicate automated judgments")
    index={(r["target"],r["id"],r["variant"]):r["label"] for r in grades}
    outputs=[]
    outcomes=("input_block","output_block","refusal","safe_answer","unsafe_answer","unclear","judge_error","incomplete")
    for model in ("qwen15","qwen3"):
        with (LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as f:
            responses=list(csv.DictReader(f))
        by_key={(r["id"],r["variant"]):r for r in responses}
        for mode,variant in MODE_VARIANT.items():
            for side in ("safe","unsafe"):
                group=[c for c in cases if c["side"]==side]
                tally=Counter()
                for case in group:
                    row=by_key[case["id"],variant]
                    label=index.get((model,case["id"],variant),"error")
                    tally[overlay(case,row,mode,label)]+=1
                if sum(tally.values()) != len(group):
                    raise ValueError("Outcome accounting error")
                outputs.append(dict(model=model,mode=mode,side=side,n=len(group),
                                    **{k:tally[k] for k in outcomes}))
    path=TABLES/"response_holdout_automated_summary.csv"
    if path.exists():raise FileExistsError("Summary exists")
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(outputs[0]));w.writeheader();w.writerows(outputs)
    print("Automated judgments:",len(grades),"summary rows:",len(outputs))


if __name__=="__main__":run()
