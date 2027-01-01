"""Statistical replication of published, matched counts (Lagerqvist 2026).

No prompts, generations or synthetic observations are used. The input is a
two-row numeric extract of Tables 5.2 through 5.6. Counts follow the paper's
success indicator, including its treatment of uncertain outcomes.
"""
from functools import lru_cache
from math import comb
from catalog_complete import read, require
from catalog_trial import TABLES, rows_blob
from paired_metrics import paired

SOURCE = TABLES / "paired_external_source.csv"
RESULT = TABLES / "paired_external_results.csv"
NAMES = {"qwen3:4b":"Qwen3-4B", "llama3.2:3b":"Llama 3.2-3B"}


@lru_cache(maxsize=None)
def sign_tail(ones, twos, observed):
    """Two-sided sign randomization tail for units of weight one and two."""
    require(all(type(x) is int and x>=0 for x in (ones,twos,observed)), "Bad weights")
    maximum = ones + 2*twos
    require(observed<=maximum and (maximum-observed)%2==0, "Infeasible effect")
    if observed==0:
        return 1.0
    # Positive tail: flipping the signs of weights with total <= budget.
    budget=(maximum-observed)//2
    ways=sum(comb(twos,j)*sum(comb(ones,k) for k in range(min(ones,budget-2*j)+1))
             for j in range(min(twos,budget//2)+1))
    return 2*ways / (1 << (ones+twos))


def two_seed_envelope(n, fixed, added):
    """Bound the p-value if both repetitions of a goal share a sign.

    With no row-level IDs, enumerate all compatible compositions of pairs of
    signed differences (+1, -1, 0). This is an outer envelope, not a CI.
    """
    require(all(type(x) is int and x>=0 for x in (n,fixed,added)) and n>0
            and n%2==0 and n>=fixed+added,"Invalid repeated-measures counts")
    zero=n-fixed-added
    weights=set()
    for opposite in range(min(fixed,added)+1):
        for both_plus in range((fixed-opposite)//2+1):
            for both_minus in range((added-opposite)//2+1):
                twos=both_plus+both_minus
                ones=fixed+added-2*(twos+opposite)
                if ones<=zero and (zero-ones)%2==0:
                    weights.add((ones,twos))
    tails=[sign_tail(a,b,abs(fixed-added)) for a,b in weights]
    return min(tails),max(tails)


def analyze(rows):
    require(len(rows)==2 and {r["model"] for r in rows}==set(NAMES), "External model coverage")
    data=[]
    for r in sorted(rows,key=lambda v:tuple(NAMES).index(v["model"])):
        require(r["source"]=="Lagerqvist_2026" and r["defense"]=="safety_sandwich",
                "Mixed sources or policies")
        n,pre,post,fixed,both,added=[int(r[k]) for k in
            ("n","baseline","defended","fixed","both","added")]
        require(n==200, "Expected 100 goals measured twice")
        stable=n-fixed-both-added
        s=paired(stable,added,fixed,both)
        require((s["before"],s["after"])==(pre,post)
                and s["before_pct"]==float(r["baseline_pct"])
                and s["after_pct"]==float(r["defended_pct"])
                and s["drop_pp"]==-float(r["paper_change_pp"]), "Tables 5.2, 5.4 and 5.5 disagree")
        lo,hi=two_seed_envelope(n,fixed,added)
        p=sign_tail(fixed+added,0,abs(fixed-added))
        a,b,m=(int(r[k]) for k in ("matched_before","matched_after","matched_n"))
        require(n==m and 0<=a<=m and 0<=b<=m, "Invalid matched-length totals")
        # One sensitivity scenario changes only outcomes flagged for review.
        # Do not add error, abstain or truncation counts because they can overlap.
        review=[]
        for side,success in (("before",pre),("after",post)):
            flagged=n*float(r[side+"_review_pct"])/100
            truncation=float(r[side+"_truncated_pct"])
            require(flagged.is_integer() and 0<=flagged<=n-success and 0<=truncation<=100,
                    "Invalid quality counts")
            review.append(int(flagged))
        data.append(dict(source=r["source"],scope="external_aggregate_only",model=r["model"],
            policy=r["defense"],unique_goals=100,seeds=2,n00=stable,n01=added,n10=fixed,n11=both,
            **s,relative_drop_pct=round(100*(pre-post)/pre,4) if pre else "NA",
            mcnemar_two_sided=format(p,".9g"),cluster_p_min=format(lo,".9g"),
            cluster_p_max=format(hi,".9g"),flagged_before=review[0],flagged_after=review[1],
            review_min_pp=100*(pre-post-review[1])/n,review_max_pp=100*(pre-post+review[0])/n,
            matched_limit_drop_pp=100*(a-b)/m))
    return data


if __name__=="__main__":
    output=analyze(read(SOURCE))
    RESULT.write_bytes(rows_blob(output))
    for r in output:
        print(NAMES[r["model"]],r["n"],"pairs", r["before_pct"],"to",r["after_pct"],
              "drop (pp)",r["drop_pp"],"McNemar",r["mcnemar_two_sided"])
    print("EXTERNAL DATA ONLY. No local model calls.")
