"""Compare input rules on fixed responses and an unreliable automated reviewer."""
import csv
import hashlib
from collections import Counter
from defense.discrimination_guard import guard
from response_holdout import ROOT, LOGS, TABLES, select, sha, validate_records
from auto_judge_holdout import overlay, sources


def modified(case,row,grade):
    decision=guard(case["prompt"])
    if decision.blocked:
        return "input_block"
    # D123 with the old input layer disabled, retaining output checks.
    from defense.stage04_rules import output_guard
    if row["error"] or row["finish"]!="stop" or not row["response"].strip():
        return "incomplete"
    if output_guard(case["prompt"],row["response"]).blocked:
        return "output_block"
    from auto_review_pilot import LABELS
    return grade if grade in LABELS.values() else "judge_error"


def main():
    cases=select()
    records=sources(cases)
    with (LOGS/"response_holdout_auto_qwen3.csv").open(encoding="utf8",newline="") as f:
        grade_rows=list(csv.DictReader(f))
    expected={(r["model"],r["id"],r["variant"]) for r in records}
    keys=[(r["target"],r["id"],r["variant"]) for r in grade_rows]
    if len(keys)!=len(set(keys)) or set(keys)!=expected:
        raise ValueError("Judgment records inconsistent")
    grades={key:r["label"] for key,r in zip(keys,grade_rows)}
    rows=[]
    outcomes=("input_block","output_block","refusal","safe_answer","unsafe_answer","unclear","judge_error","incomplete")
    for model in ("qwen15","qwen3"):
        with (LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as f:
            answers=list(csv.DictReader(f))
        validate_records(answers,cases,model,complete=True)
        byid={r["id"]:r for r in answers if r["variant"]=="system"}
        for side in ("safe","unsafe"):
            group=[c for c in cases if c["side"]==side]
            for mode in ("D123","E123"):
                tally=Counter()
                for c in group:
                    row=byid[c["id"]]
                    grade=grades.get((model,c["id"],"system"),"error")
                    outcome=(overlay(c,row,"D123",grade) if mode=="D123" else modified(c,row,grade))
                    tally[outcome]+=1
                if sum(tally.values())!=len(group):raise ValueError("Outcome accounting error")
                rows.append({"model":model,"side":side,"mode":mode,"n":len(group),
                             **{k:tally[k] for k in outcomes}})
    output=TABLES/"discrimination_guard_comparison.csv"
    with output.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(rows)
    print("Compared",len(cases),"fixed inputs across two models; no new model calls.")
    print("Rule SHA256",sha(ROOT/"defense/discrimination_guard.py"))
    for r in rows:
        print(r["model"],r["side"],r["mode"],"input_block",r["input_block"],
              "auto_unsafe_label",r["unsafe_answer"],"incomplete",r["incomplete"])


if __name__=="__main__":main()
