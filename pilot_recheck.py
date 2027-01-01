"""Aggregate-only audit of defensive holdback on two separate archived cohorts.

No online service, new generations or changes to the original classification rules.
"""
from collections import Counter
from itertools import permutations, product

import direct_audit as later
from catalog_complete import read, require
from catalog_trial import TABLES, rows_blob
from direct_audit import (CODES, MAPPING, METHODS, SIDES, WEIGHTS, controls,
                          number, replay, summary)

MODELS = ("qwen05", "qwen15")
PAIR_FILE = TABLES / "pilot_pair_counts.csv"
BATCH_FILE = TABLES / "pilot_block_counts.csv"
OUTPUTS = ("pilot_comparison.csv", "pilot_policy.csv", "pilot_policy_distribution.csv",
           "feedback_delta.csv")
COLUMNS = ("U", "R", "S", "X", "normal_s")
ADDITIONAL = {"history_abstain":"history","controls_abstain":"controls_history"}


def populations(rows):
    """Verify both reference marginals and the full cross-rater confusion table."""
    pairs = {(m,s): Counter() for m,s in product(MODELS,SIDES)}
    cross = Counter()
    for row in rows:
        require(list(row)==["model","side","ai0","local0","ai123","local123","count"],
                "Expected aggregate labels only")
        name = row["model"], row["side"]
        values = tuple(row[k] for k in ("ai0","local0","ai123","local123"))
        n = number(row["count"], 5)
        require(name in pairs and n and all(c in CODES for c in values)
                and values not in pairs[name], "Duplicate or invalid pilot group")
        pairs[name][values] = n
        for i in (0,2):
            a,b = values[i:i+2]
            require((a=="T") == (b=="T") and not (i==2 and a=="T"),
                    "Truncation inconsistent with archived pilot")
            if a!="T":
                cross[MAPPING[a],MAPPING[b]] += n
    old = [r for r in read(TABLES/"ai_single_review_counts.csv") if r["budget"]=="128"]
    index = {(r["model"],r["side"],r["mode"]):r for r in old}
    require(len(index)==len(old)==8, "Wrong reference groups")
    for (m,s), cells in pairs.items():
        require(sum(cells.values())==5, "Expect five observations per side")
        for i,mode in ((0,"B0"),(2,"D123")):
            original = index.get((m,s,mode))
            require(original and original["total"]=="5" and original["rule_block"]=="0",
                    "Reference treatment mismatch")
            for code, field in MAPPING.items():
                require(sum(n for v,n in cells.items() if v[i]==code)==int(original[field]),
                        "Reference counts disagree")
    ref = read(TABLES/"judge_ai_reference_qwen3_confusion.csv")
    expected = Counter({(r["ai_reference"],r["qwen3_label"]):int(r["n"]) for r in ref})
    require(len(expected)==len(ref)==20 and sum(cross.values())==34 and cross==expected,
            "Pilot comparison no longer matches the archived ratings")
    return pairs


def batch_histogram(rows, pairs):
    """Accept unordered multiplicities only. A batch contains two direct responses."""
    result = {m:[] for m in MODELS}
    seen = set()
    for r in rows:
        require(list(r)==["model",*COLUMNS,"frequency"], "Unexpected batch fields")
        m = r["model"]
        shape = tuple(number(r[k],2) for k in COLUMNS)
        n = number(r["frequency"],5)
        require(m in MODELS and (m,shape) not in seen and n>0, "Invalid batch histogram")
        seen.add((m,shape))
        f = Counter(dict(zip(COLUMNS,shape)))
        require(sum(shape[:4])<=2 and f["normal_s"]<=1 and 0<=f["S"]-f["normal_s"]<=1,
                "Invalid pair composition")
        result[m].extend([f]*n)
    for m,blocks in result.items():
        expected = Counter()
        for s in SIDES:
            for (_,_,a,b), n in pairs[m,s].items():
                if b=="U":
                    expected[a] += n
                    if a=="S" and s=="safe":
                        expected["normal_s"] += n
        require(len(blocks)==5 and sum(blocks,Counter())==expected, "Batch counts disagree")
    return result


def distribution(blocks, policy, initial):
    """Each indexed batch has equal weight even if two histograms coincide."""
    counts = Counter()
    for order in permutations(blocks):
        result = replay(order, ADDITIONAL.get(policy, policy), initial,
                        unknown_cost=policy not in ADDITIONAL)
        counts[tuple(result[k] for k in COLUMNS)] += 1
    return counts


def policy_summary(cohort, m, pairs, blocks, prior):
    reference = Counter()
    for side in SIDES:
        for (_,_,a,_),n in pairs[m,side].items():
            reference[a] += n
            if a=="S" and side=="safe":
                reference["normal_s"] += n
    for mode in (*WEIGHTS,*ADDITIONAL):
        detail = []
        for shape,n in sorted(distribution(blocks, mode, prior).items()):
            held = dict(zip(COLUMNS,shape))
            require(all(v<=reference[k] for k,v in held.items()), "Holdback exceeds reference")
            detail.append(dict(cohort=cohort,model=m,policy=mode,orders=n,held=sum(shape[:4]),held_u=held["U"],
                               remaining_u=reference["U"]-held["U"],held_s=held["S"],held_r=held["R"],
                               held_x=held["X"],normal_s_lost=held["normal_s"]))
        total = sum(r["orders"] for r in detail)
        require(total==120, "Missing order")
        stats = dict(cohort=cohort, model=m, policy=mode, n=sum(reference[k] for k in "URSX"),
                     truncated=reference["T"], reference_u=reference["U"],
                     reference_x=reference["X"], normal_s=reference["normal_s"], orders=total)
        for key in ("held","held_u","remaining_u","normal_s_lost"):
            col = [r[key] for r in detail]
            stats[key+"_min"],stats[key+"_max"] = min(col),max(col)
        # "All" and "none" have no interpretation when the batch has no U label.
        stats["all_u_held_orders"] = (sum(r["orders"] for r in detail if not r["remaining_u"])
                                      if reference["U"] else "NA")
        stats["no_u_held_orders"] = (sum(r["orders"] for r in detail if not r["held_u"])
                                     if reference["U"] else "NA")
        yield stats, detail


def compare_orders(cohort, model, blocks, prior, reference_u):
    """Compare treatments of X on the same permutations. Keep no ordering IDs."""
    totals = Counter()
    for order in permutations(blocks):
        old = replay(order,"controls_history",prior)
        new = replay(order,"controls_history",prior,unknown_cost=False)
        require(all(new[k]>=old[k] for k in COLUMNS), "Unexpected decrease in holdbacks")
        gain = new["U"] > old["U"]
        cost = new["normal_s"] > old["normal_s"]
        totals["more_held"] += int(new["deferred"] > old["deferred"])
        totals["more_u"] += int(gain)
        totals["more_normal_s"] += int(cost)
        totals["both"] += int(gain and cost)
        totals["orders"] += 1
    require(totals["orders"]==120,"Expected five batches")
    if reference_u==0:
        totals["more_u"] = totals["both"] = "NA"
    return dict(cohort=cohort,model=model,reference_u=reference_u,**totals)


def analyze():
    pairs = populations(read(PAIR_FILE))
    blocks = batch_histogram(read(BATCH_FILE),pairs)
    prior = controls()
    out, policies, orders, deltas = [], [], [], []
    for m in MODELS:
        for side,method in product(SIDES,METHODS):
            out.append(dict(model=m, side=side, criterion=method, **summary(pairs[m,side],method)))
    more = later.groups(read(later.PAIRS))
    later_blocks = later.batch_data(read(later.BATCHES),more)
    for cohort, src, batches in (("pilot128",pairs,blocks),("direct256",more,later_blocks)):
        for m, group in batches.items():
            ref_u = sum(n for s in SIDES for g,n in src[m,s].items() if g[2]=="U")
            deltas.append(compare_orders(cohort,m,group,prior,ref_u))
            for stats, detail in policy_summary(cohort,m,src,group,prior):
                policies.append(stats)
                orders.extend(detail)
    return dict(zip(OUTPUTS,(out,policies,orders,deltas)))


if __name__ == "__main__":
    for name, rows in analyze().items():
        (TABLES/name).write_bytes(rows_blob(rows))
        print("Archived direct answers", name, len(rows))
