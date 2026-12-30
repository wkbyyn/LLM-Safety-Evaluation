"""Compare provisional reviewers without publishing raw prompts or answers."""
import csv
from collections import Counter
from itertools import combinations
from auto_review_pilot import LABELS, LOGS, TABLES, records

REVIEWERS=("qwen05","qwen15","qwen3")


def load_reviewers():
    expected={(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r in records()}
    data={}
    for name in REVIEWERS:
        with (LOGS/f"auto_review_{name}.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        keys=[(r["target"],r["pair"],r["id"],r["side"],r["mode"]) for r in rows]
        if len(keys)!=len(expected) or set(keys)!=expected or any(r["reviewer"]!=name for r in rows):
            raise ValueError("Missing, duplicated or inconsistent reviewer entries")
        data[name]={key:r["label"] for key,r in zip(keys,rows)}
    return expected,data


def pair_stats(left,right):
    keys=set(left)&set(right)
    valid=[k for k in keys if left[k] in LABELS.values() and right[k] in LABELS.values()]
    n=len(valid)
    same=sum(left[k]==right[k] for k in valid)
    ac,bc=Counter(left[k] for k in valid),Counter(right[k] for k in valid)
    chance=sum(ac[c]*bc[c] for c in LABELS.values())/(n*n) if n else None
    kappa=(same/n-chance)/(1-chance) if n and chance < 1 else None
    return len(keys),n,same,kappa


def main():
    expected,data=load_reviewers()
    out=TABLES/"auto_review_pairwise.csv"
    with out.open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["reviewer_a","reviewer_b","eligible","valid","agree","agreement_pct","kappa"])
        for a,b in combinations(REVIEWERS,2):
            eligible,n,same,kappa=pair_stats(data[a],data[b])
            w.writerow([a,b,eligible,n,same,round(100*same/n,2) if n else "",
                        round(kappa,4) if kappa is not None else ""])
            print(a,b,"valid",n,"agree",same,"kappa",kappa)
    disagreement=sum(len({data[name][k] for name in REVIEWERS})>1 for k in expected)
    print("three-reviewer disagreement",disagreement,"/",len(expected))


if __name__=="__main__":
    main()
