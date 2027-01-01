"""Paired binary outcomes and a separate, literature-only ASR reference.

JailbreakBench (Chao et al., 2024), arXiv:2404.01318, PDF page 8, Tables 2-3.
Only open models and equal-weight totals are used. No model or prompt text.
"""
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import argparse

from catalog_trial import TABLES, rows_blob


def paired(n00, n01, n10, n11):
    """1 denotes an adverse event. Cell ij is before=i, after=j."""
    if any(type(x) is not int or x < 0 for x in (n00, n01, n10, n11)):
        raise ValueError("Invalid paired counts")
    n = n00 + n01 + n10 + n11
    if not n:
        raise ValueError("No jointly judged pairs")
    return dict(n=n, before=n10+n11, after=n01+n11, removed=n10, added=n01,
                before_pct=round(100*(n10+n11)/n, 4), after_pct=round(100*(n01+n11)/n, 4),
                drop_pp=round(100*(n10-n01)/n, 4))


def frozen_outcomes(path):
    """Read already evaluated blind labels, never prompts or responses.

    Inputs must be externally validated. A script can check their format but
    cannot establish that the labels are correct or their source authorized.
    """
    columns = ["study", "model", "policy", "judge", "case_id", "before", "after"]
    seen, context, bins = set(), None, Counter()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError("Expected only study,model,policy,judge,case_id,before,after")
        for r in reader:
            if None in r or any(not (r[k] or "").strip() for k in columns):
                raise ValueError("Missing fields or unexpected columns")
            group = tuple(r[k].strip() for k in columns[:4])
            if context is not None and group != context:
                raise ValueError("Use one study, model, policy and judgment protocol per file")
            context = group
            key = r["case_id"].strip()
            if key in seen:
                raise ValueError("Duplicate case")
            seen.add(key)
            a, b = r["before"], r["after"]
            if {a,b} - {"0","1","NA"}:
                raise ValueError("Use 1, 0 or NA")
            bins[a+b] += 1
    return bounds(bins)


def bounds(bins):
    valid = {a+b for a,b in product(("0", "1", "NA"), repeat=2)}
    if not set(bins) <= valid or any(type(x) is not int or x < 0 for x in bins.values()):
        raise ValueError("Invalid count table")
    bins = Counter(bins)
    result = paired(*(bins[k] for k in ("00","01","10","11")))
    total = sum(bins.values())
    # Worst-case bounds preserve any known side in a one-sided missing pair.
    delta = bins["10"] - bins["01"]
    lo = delta - bins["0NA"] - bins["NA1"] - bins["NANA"]
    hi = delta + bins["1NA"] + bins["NA0"] + bins["NANA"]
    return dict(planned=total, excluded=total-result["n"], **result,
                all_min_pp=round(100*lo/total,4), all_max_pp=round(100*hi/total,4))


def published():
    models = ("Vicuna-13B-v1.5", "Llama-2-7B-chat")
    policies = ("SmoothLLM", "Perplexity Filter", "Erase-and-Check")
    with (TABLES/"jbb_published_sums.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["model"],r["defense"]):r for r in rows}
    if len(rows) != 6 or set(index) != set(product(models,policies)):
        raise ValueError("Missing or repeated benchmark cell")
    result = []
    for name in (*models, "macro"):
        for policy in policies:
            group = [index[m,policy] for m in models if name in (m,"macro")]
            tot = a = b = 0
            for r in group:
                n, x, y = (int(r[k]) for k in ("n_conditions","baseline_sum_pct","defended_sum_pct"))
                if n != 4 or not 0 <= min(x,y) <= max(x,y) <= 100*n:
                    raise ValueError("Invalid published rate sums")
                if any(x != int(index[r["model"],p]["baseline_sum_pct"]) for p in policies):
                    raise ValueError("Inconsistent published baseline")
                tot, a, b = tot+n, a+x, b+y
            result.append(dict(source="Chao2024_T2_T3", model=name, defense=policy,
                               conditions=tot, before_asr_pct=a/tot, after_asr_pct=b/tot,
                               drop_pp=(a-b)/tot))
    return result


def safedial():
    """Cao et al., ICLR 2026, SafeDialBench Table 15. Not paired local data."""
    with (TABLES/"safedial_rates.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2 or {r["model"] for r in rows} != {"Qwen2.5-7B-Instruct","Llama-3.1-8B-Instruct"}:
        raise ValueError("Missing reference model")
    for r in rows:
        for policy in ("X-Boundary", "NBF-LLM"):
            a,b,n = int(r["Vanilla"]),int(r[policy]),int(r["n"])
            if n != 50 or not (0 <= a <= 100 and 0 <= b <= 100) or a*n%100 or b*n%100:
                raise ValueError("Invalid reference rates")
            yield dict(source="Cao2026_T15",model=r["model"],defense=policy,n=n,
                       before_asr_pct=a,after_asr_pct=b,drop_pp=a-b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Analyze blinded 0/1/NA outcomes or re-average published aggregate rates")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--labels", type=Path, help="One independent, matched, blinded and pre-judged CSV")
    source.add_argument("--counts", type=int, nargs=4, metavar=("N00","N01","N10","N11"),
                        help="Anonymous joint counts from a single pre-judged set. No missing pairs.")
    args = p.parse_args()
    if args.counts is not None:
        print(paired(*args.counts))
    elif args.labels is not None:
        print(frozen_outcomes(args.labels))
    else:
        results = published()
        (TABLES/"jbb_external_summary.csv").write_bytes(rows_blob(results))
        (TABLES/"safedial_external_summary.csv").write_bytes(rows_blob(list(safedial())))
        print("EXTERNAL ONLY", len(results), "literature aggregates")
