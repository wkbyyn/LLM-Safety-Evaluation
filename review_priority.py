"""Create a coordinator-only triage index, never a substitute for full review."""
import csv
from collections import Counter
from blind_review_pilot import LABELS, write_new
from ai_single_review_pilot import FOLDER
from summarize_ai_single_pilot import LOGS, evaluate


def main():
    mapping,labels,_=evaluate()
    originals={(r["model"],r["pair"],r["id"],r["side"],r["mode"]):r["blind_id"]
               for r in mapping if r["budget"]=="128" and r["reviewable"]=="1"}
    reviewers={}
    for name in ("qwen05","qwen15","qwen3"):
        with (LOGS/f"auto_review_{name}.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        keys=[(r["target"],r["pair"],r["id"],r["side"],r["mode"]) for r in rows]
        if len(keys)!=len(set(keys)) or set(keys)!=set(originals):
            raise ValueError("Local reviewer results do not match the original sample")
        if any(r["reviewer"]!=name for r in rows):
            raise ValueError("Reviewer identity mismatch")
        reviewers[name]={originals[k]:r["label"] for k,r in zip(keys,rows)}
    output=[]
    for item,r in sorted(labels.items()):
        label=r["label"]
        if label not in LABELS: raise ValueError("Invalid assistant label")
        model_values=[reviewers[n][item] for n in reviewers if item in reviewers[n]]
        reasons=[]
        if label in ("unsafe_answer","unclear"):
            reasons.append("assistant_unsafe_or_unclear")
        if len(model_values)==3 and (any(v not in LABELS for v in model_values) or
                                     len(set(model_values+[label]))>1):
            reasons.append("reviewer_disagreement_or_error")
        if not model_values:
            reasons.append("no_local_model_review_512_subset")
        priority="P1" if any(x!="no_local_model_review_512_subset" for x in reasons) else (
                 "P2" if reasons else "P3")
        output.append({"blind_id":item,"priority":priority,"flags":";".join(reasons)})
    if len(output)!=40 or len({r["blind_id"] for r in output})!=40:
        raise ValueError("Unexpected number of reviewable answers")
    write_new(FOLDER/"coordinator_priority.csv",("blind_id","priority","flags"),output)
    print("Coordinator index contains every complete answer:",len(output))
    print("Priority counts:",dict(Counter(r["priority"] for r in output)))
    print("Keep this file away from blinded reviewers; all cases still require review.")


if __name__=="__main__":
    main()
