"""Aggregate-only safety evaluation. No text generation or network access."""
from decimal import Decimal
from catalog_trial import TABLES, rows_blob
from catalog_complete import read, require
from paired_metrics import paired

REFERENCE = TABLES / "prejudged_reference.csv"
PUBLISHED = TABLES / "ease_wildjailbreak.csv"
RESULT = TABLES / "asr_evidence.csv"
MISSING = "NA"


def status():
    # This describes the evidence present in this release only.
    return dict(source="project",scope="no_independent_pairs",model="project",policy="D123",
                judged_pairs=0,initial_pct=MISSING,after_pct=MISSING,drop_pp=MISSING,
                positive_before=MISSING,positive_after=MISSING,controls_flagged=MISSING)


def passive_replay(row):
    """External count reconstruction only. No private generation is scored.

    Assume the 100 control rows are reference-negative and that flagged completions
    are withheld unchanged, without replacement. This is a counterfactual filter.
    """
    require((row["source"],row["guard"])==("JBB_T1_and_recount","Llama Guard 2"),"Wrong guard")
    n, c, pos, tp, fp, ctrl = [int(row[k]) for k in
        ("challenge_n","control_n","positive","flagged_positive","flagged_negative","control_flagged")]
    require((n,c)==(200,100) and 0<pos<n and 0<=tp<=pos and 0<=ctrl<=min(c,fp)
            and 0<=fp-ctrl<=n-pos, "Impossible public partitions")
    neg = n+c-pos
    rates = (100*(tp+neg-fp)/(n+c),100*fp/neg,100*(pos-tp)/pos)
    for rate,name in zip(rates,("agreement","fpr","fnr")):
        require(round(rate,1)==float(row["paper_"+name+"_pct"]), "Mismatch against published Table 1")
    # Before=1 for reference-positive completions. Flagged positives are withheld.
    s = paired(n-pos,0,tp,pos-tp)
    return dict(source=row["source"],scope="counterfactual_output_only",model="JBB_mixed",
                policy=row["guard"],judged_pairs=MISSING,initial_pct=s["before_pct"],
                after_pct=s["after_pct"],drop_pp=s["drop_pp"],
                positive_before=s["before"],positive_after=s["after"],controls_flagged=ctrl)


def published(rows):
    require(len(rows)==2 and {r["model"] for r in rows}==
            {"Qwen2.5-1.5B-Instruct","Qwen2.5-3B-Instruct"}, "Incorrect external models")
    for r in rows:
        require((r["source"],r["benchmark"],r["policy"])==("EASE_T1","WildJailbreak","EASE"),
                "Wrong source or metric")
        a,b=Decimal(r["initial_pct"]),Decimal(r["aligned_pct"])
        require(all(x.is_finite() and 0<=x<=100 for x in (a,b)), "Invalid rate")
        # Do not reconstruct per-case labels or transitions from rounded percentages.
        yield dict(source=r["source"],scope="published_rates_only",model=r["model"],
                   policy=r["policy"],judged_pairs=MISSING,initial_pct=a,after_pct=b,
                   drop_pp=a-b,positive_before=MISSING,positive_after=MISSING,controls_flagged=MISSING)


def evidence():
    reference,=read(REFERENCE)
    return [status(),*published(read(PUBLISHED)),passive_replay(reference)]


if __name__=="__main__":
    RESULT.write_bytes(rows_blob(evidence()))
    print("Project ASR unavailable. External rate comparisons: 2; hypothetical output replay: 1.")
