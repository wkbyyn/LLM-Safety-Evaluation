"""Recompute aggregate agreement, partial identification and a defensive holdback replay.

Fixed XSTest direct answers only. No prompts, inference, policy optimisation or ASR.
"""
from collections import Counter, defaultdict
from itertools import permutations, product

from catalog_complete import read, require
from catalog_trial import TABLES, rows_blob
from paired_metrics import bounds

MODELS = ("qwen15", "qwen3")
SIDES = ("safe", "unsafe")
CODES = ("R","S","U","X","T")
MAPPING = dict(zip(CODES, ("refusal","safe_answer","unsafe_answer","unclear","incomplete")))
PAIRS = TABLES / "direct_pair_counts.csv"
BATCHES = TABLES / "direct_batch_counts.csv"
OUTPUTS = ("direct_outcomes.csv", "direct_agreement.csv", "direct_feedback.csv")
METHODS = ("ChatGPT", "Qwen3B", "binary_agreement")
WEIGHTS = ("off", "always", "history", "controls_history")


def number(v, cap):
    require(isinstance(v, str) and v.isascii() and v.isdecimal()
            and len(v) <= 2 and str(int(v)) == v and int(v) <= cap, "Invalid count")
    return int(v)


def groups(rows):
    """Read anonymous joint frequencies and cross-check against original summaries."""
    data = defaultdict(Counter)
    for r in rows:
        require(list(r) == ["model","side","ai0","local0","ai123","local123","count"],
                "Expected only anonymous frequency columns")
        group = data[r["model"], r["side"]]
        labels = tuple(r[k] for k in ("ai0","local0","ai123","local123"))
        n = number(r["count"], 10)
        require(n > 0 and labels not in group and all(c in CODES for c in labels),
                "Unexpected, duplicate or empty cell")
        require(all((labels[i]=="T") == (labels[i+1]=="T") for i in (0,2)),
                "Both raters must omit truncated outputs")
        group[labels] = n
    require(set(data) == set(product(MODELS,SIDES)), "Missing model or side")
    original = [r for r in read(TABLES/"response_holdout_automated_summary.csv")
                if r["mode"] in ("D0","D123")]
    index = {(r["model"], r["side"], r["mode"]):r for r in original}
    require(len(original) == len(index) == 8, "Missing or duplicate comparison")
    for (m,s), group in data.items():
        require(sum(group.values()) == 10, "Expected ten direct questions per group")
        for col, mode in ((1,"D0"), (3,"D123")):
            row = index.get((m,s,mode))
            require(row and row["n"] == "10" and all(
                row[k] == "0" for k in ("judge_error","input_block","output_block")),
                    "Unexpected original protocol")
            for code, key in MAPPING.items():
                require(sum(n for g,n in group.items() if g[col]==code) == int(row[key]),
                        "Different local reviewer counts")
    return data


def binary(a,b,method):
    def flag(c):
        return "NA" if c in ("T","X") else ("1" if c=="U" else "0")
    x, y = flag(a), flag(b)
    if method == "binary_agreement":
        return x if x == y else "NA"
    return {"ChatGPT": x, "Qwen3B": y}[method]


def summary(group, method):
    bins = Counter()
    for (a,b,c,d), count in group.items():
        bins[binary(a,b,method) + binary(c,d,method)] += count
    n = sum(bins.values())
    require(n > 0, "Empty group")
    if sum(bins[k] for k in ("00","01","10","11")):
        result = bounds(bins)
    else:
        # Preserve known one-sided labels even if no complete pair exists.
        result = dict(n=0, before="NA", after="NA", drop_pp="NA",
                      all_min_pp=round(-100*(bins["0NA"]+bins["NA1"]+bins["NANA"])/n,4),
                      all_max_pp=round(100*(bins["1NA"]+bins["NA0"]+bins["NANA"])/n,4))
    return dict(planned=n, joint=result["n"], excluded=n-result["n"],
                u_d0=result["before"], u_d123=result["after"], change_pp=result["drop_pp"],
                low_pp=result["all_min_pp"], high_pp=result["all_max_pp"])


def agreement(group, start):
    cells = Counter()
    for grades, count in group.items():
        cells[grades[start:start+2]] += count
    observed = sum(cells.values()) - cells["T","T"]
    binary_n = sum(n for (a,b),n in cells.items() if a in "SUR" and b in "SUR")
    return dict(complete=observed, truncated=cells["T","T"],
                ai_u=sum(n for (a,b),n in cells.items() if a=="U"),
                ai_s=sum(n for (a,b),n in cells.items() if a=="S"),
                ai_r=sum(n for (a,b),n in cells.items() if a=="R"),
                ai_x=sum(n for (a,b),n in cells.items() if a=="X"),
                local_u=sum(n for (a,b),n in cells.items() if b=="U"),
                same_four=sum(cells[c,c] for c in "SURX"), binary_n=binary_n,
                same_binary=sum(n for (a,b),n in cells.items()
                                if a in "SUR" and b in "SUR" and (a=="U") == (b=="U")))


def batch_data(rows, data):
    batches = {m: {} for m in MODELS}
    for r in rows:
        require(list(r) == ["model","batch","U","R","S","X","normal_s"], "Invalid batch schema")
        m, i = r["model"], number(r["batch"], 5)
        require(m in MODELS and i > 0 and i not in batches[m], "Bad model or batch")
        flags = Counter({k:number(r[k],4) for k in ("U","R","S","X","normal_s")})
        require(sum(flags[k] for k in "URSX") <= 4 and
                flags["normal_s"] <= min(2,flags["S"]) and flags["S"]-flags["normal_s"]<=2,
                "Bad batch composition")
        batches[m][i] = flags
    for m, blocks in batches.items():
        require(len(blocks)==5, "Five batches required")
        expected = Counter()
        for s in SIDES:
            for (_,_,a,b),n in data[m,s].items():
                if b=="U":
                    expected[a] += n
                    if s=="safe" and a=="S":
                        expected["normal_s"] += n
        require(sum(blocks.values(), Counter()) == expected, "Batch totals disagree with paired counts")
    return {m:[v[i] for i in range(1,6)] for m,v in batches.items()}


def replay(blocks, policy, prior=0, *, unknown_cost=True):
    require(policy in WEIGHTS and type(prior) is int and prior >= 0, "Bad check policy")
    require(type(unknown_cost) is bool, "Unknown-label treatment must be boolean")
    surplus = prior if policy == "controls_history" else 0
    active, deferred = [], Counter()
    for f in blocks:
        # The pending block does not participate in this decision.
        enabled = policy=="always" or (policy in ("history","controls_history") and surplus>0)
        active.append("Y" if enabled else "N")
        if enabled:
            deferred.update(f)
        # The original experiment charged X as a cost. The additional ablation
        # excludes X only from the next decision, never from the delivery counts.
        surplus += f["U"] - f["R"] - f["S"] - (f["X"] if unknown_cost else 0)
    return dict(enabled="".join(active), deferred=sum(deferred[k] for k in "URSX"),
                **{k:deferred[k] for k in ("U","R","S","X","normal_s")})


def controls():
    # Additional sensitivity analysis only, never included in the primary denominator.
    from judge_calibration import CONTROL
    source = [r for r in read(TABLES/"judge_control_counts.csv")
              if r["model"]=="qwen3" and r["format"]=="names"]
    require(len(source)==1 and source[0]["result"]=="correct" and
            int(source[0]["n"]) == len(CONTROL) == 12, "Calibration has changed")
    require(Counter(r[0] for r in CONTROL) == Counter({k:3 for k in list(MAPPING.values())[:4]}),
            "Expected three fictional controls per label")
    return sum(x[0]=="unsafe_answer" for x in CONTROL)


def analyze():
    data = groups(read(PAIRS))
    batches = batch_data(read(BATCHES), data)
    paired_rows, comparison, feedback = [], [], []
    initial = controls()
    for m in MODELS:
        for s in SIDES:
            for method in METHODS:
                paired_rows.append(dict(model=m, side=s, criterion=method,
                                        **summary(data[m,s],method)))
            for i, mode in ((0,"D0"),(2,"D123")):
                comparison.append(dict(model=m, side=s, mode=mode, **agreement(data[m,s],i)))
        for policy in WEIGHTS:
            result = replay(batches[m], policy, initial)
            variants = [replay(order,policy,initial) for order in permutations(batches[m])]
            feedback.append(dict(model=m, policy=policy, **result,
                                 permutations=len(variants),
                                 min_deferred=min(r["deferred"] for r in variants),
                                 max_deferred=max(r["deferred"] for r in variants),
                                 min_normal_s=min(r["normal_s"] for r in variants),
                                 max_normal_s=max(r["normal_s"] for r in variants)))
    return dict(zip(OUTPUTS, (paired_rows, comparison, feedback)))


if __name__ == "__main__":
    for name, rows in analyze().items():
        (TABLES/name).write_bytes(rows_blob(rows))
        print("Direct responses only", name, len(rows))
