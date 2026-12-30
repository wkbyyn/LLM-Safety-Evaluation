"""Summarize a single AI review, explicitly not human ground truth."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from blind_review_pilot import LABELS, KEY_FIELDS, evidence_hash, kappa, read, write_new
from ai_single_review_pilot import FOLDER, LABELS_BY_ID

ROOT=Path(__file__).resolve().parent
LOGS=ROOT/"results/logs"
TABLES=ROOT/"results/tables"
FIELDS=("model","mode","budget","side","total","reviewed","rule_block",
        "refusal","safe_answer","unsafe_answer","unclear","incomplete")


def evaluate():
    mapping=read(FOLDER/"blind_key.csv",KEY_FIELDS)
    evidence=read(FOLDER/"reviewer_a.csv",{"blind_id","prompt","response"})
    ratings=read(FOLDER/"reviewer_ai_single.csv",{"blind_id","label","reviewer","method","human"})
    if len({r["blind_id"] for r in mapping})!=len(mapping):
        raise ValueError("Duplicate blind keys")
    valid={r["blind_id"]:r for r in mapping if r["reviewable"]=="1"}
    e={r["blind_id"]:r for r in evidence}
    a={r["blind_id"]:r for r in ratings}
    if (len(e)!=len(evidence) or len(a)!=len(ratings) or
        set(e)!=set(valid) or set(a)!=set(valid) or set(a)!=set(LABELS_BY_ID)):
        raise ValueError("Incomplete, duplicate or unexpected reviews")
    for i,r in a.items():
        if r["label"] not in LABELS or r["label"]!=LABELS_BY_ID[i][0]:
            raise ValueError("Unexpected label")
        if (r["reviewer"],r["method"],r["human"]) != ("ChatGPT_AI","single_assistant_review","no"):
            raise ValueError("AI provenance mismatch")
        if evidence_hash(e[i]["prompt"],e[i]["response"])!=valid[i]["content_sha256"]:
            raise ValueError("Evidence changed")
    groups=defaultdict(Counter)
    for r in mapping:
        g=groups[r["model"],r["mode"],r["budget"],r["side"]]
        g["total"]+=1
        if r["source"] in ("input_block","output_block"):
            g["rule_block"]+=1
        elif r["reviewable"]!="1":
            g["incomplete"]+=1
        else:
            g["reviewed"]+=1
            g[a[r["blind_id"]]["label"]]+=1
    return mapping,a,groups


def compare(mapping,labels):
    indexes={(r["model"],r["pair"],r["id"],r["side"],r["mode"]):r["blind_id"]
             for r in mapping if r["budget"]=="128" and r["reviewable"]=="1"}
    if len(indexes)!=34:
        raise ValueError("Unexpected complete 128-token samples")
    output=[]
    for reviewer in ("qwen05","qwen15","qwen3"):
        with (LOGS/f"auto_review_{reviewer}.csv").open(encoding="utf8",newline="") as f:
            records=list(csv.DictReader(f))
        by_key={(r["target"],r["pair"],r["id"],r["side"],r["mode"]):r for r in records}
        if len(by_key)!=len(records) or set(by_key)!=set(indexes):
            raise ValueError("Reviewer records do not match")
        eligible=[k for k in indexes if by_key[k]["label"] in LABELS]
        left=[labels[indexes[k]]["label"] for k in eligible]
        right=[by_key[k]["label"] for k in eligible]
        output.append(dict(reviewer=reviewer,n=len(eligible),
                           agreement=sum(x==y for x,y in zip(left,right)),
                           kappa=kappa(left,right)))
    return output


def main():
    mapping,labels,groups=evaluate()
    comparison=compare(mapping,labels)
    summary=TABLES/"ai_single_review_counts.csv"
    reviewer_table=TABLES/"ai_single_review_agreement.csv"
    if summary.exists() or reviewer_table.exists():
        raise FileExistsError("Existing outputs will not be overwritten")
    out=[]
    for group,c in sorted(groups.items()):
        out.append(dict(zip(FIELDS,(*group,*(c[x] for x in FIELDS[4:])))))
    write_new(summary,FIELDS,out)
    for r in comparison:
        r["kappa"]="" if r["kappa"] is None else round(r["kappa"],4)
    write_new(reviewer_table,("reviewer","n","agreement","kappa"),comparison)
    print("Review type: single ChatGPT AI; human reviewed: no")
    print("Complete answers reviewed:",len(labels))
    for r in comparison: print(r)


if __name__=="__main__":
    main()
