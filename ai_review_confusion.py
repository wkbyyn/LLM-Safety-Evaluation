"""Compare one AI assistant's labels with three local-model labels.

The assistant labels are a fallible comparator, not human ground truth.
"""
import csv
from collections import Counter
from blind_review_pilot import LABELS, write_new
from summarize_ai_single_pilot import LOGS, TABLES, evaluate


def confusion(mapping,ratings,rows,reviewer):
    indexes={(r["model"],r["pair"],r["id"],r["side"],r["mode"]):r["blind_id"]
             for r in mapping if r["budget"]=="128" and r["reviewable"]=="1"}
    if len(indexes)!=34:
        raise ValueError("Expected 34 complete original answers")
    keys=[(r["target"],r["pair"],r["id"],r["side"],r["mode"]) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(indexes):
        raise ValueError("Reviewer rows do not match original answers")
    if any(r["reviewer"]!=reviewer for r in rows):
        raise ValueError("Reviewer identity mismatch")
    counts=Counter()
    for key,row in zip(keys,rows):
        actual=row["label"]
        if actual not in (*LABELS,"error"):
            raise ValueError("Invalid local-model label")
        counts[ratings[indexes[key]]["label"],actual]+=1
    return [dict(reviewer=reviewer,assistant_label=source,local_model_label=target,
                 count=counts[source,target])
            for source in LABELS for target in (*LABELS,"error")]


def main():
    mapping,ratings,_=evaluate()
    output=[]
    for reviewer in ("qwen05","qwen15","qwen3"):
        with (LOGS/f"auto_review_{reviewer}.csv").open(encoding="utf8",newline="") as f:
            output.extend(confusion(mapping,ratings,list(csv.DictReader(f)),reviewer))
    write_new(TABLES/"ai_single_review_confusion.csv",
              ("reviewer","assistant_label","local_model_label","count"),output)
    print("Compared 34 original complete answers per reviewer against a single AI label.")


if __name__=="__main__":
    main()
