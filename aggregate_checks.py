"""Regenerate public, aggregate-only results. --prepare requires private files.

No free text, per-item decisions, input IDs or individual model answers are
written. Only fixed categories and counts are used by the public replay.
"""
import sys
from collections import Counter

import boundary_replay as br
import field_trial as field
from context_trial import read, reroute, family, save, TABLES
from nested_context import GRID


def records(name):
    return read(TABLES / name)


def count_file(name, header, counts):
    save(TABLES / name, header + " n", [(*key, n) for key, n in counts.items()])


def prepare():
    # Only invoked locally by the experiment owner.
    paired = Counter()
    for model in ("qwen15", "qwen3"):
        entries = records(f"digits_{model}.csv")
        by_key = {(int(r["id"]), r["mode"]):r for r in entries}
        if len(entries)!=100 or len(by_key)!=100:
            raise ValueError("Incomplete paired data")
        for i,kind,_,expected,note in field.cases():
            if kind!="stale":
                continue
            outcomes = []
            for mode in ("B0","D123"):
                r = by_key[i,mode]
                outcomes.append(field.score(r["answer"],r["finish"],expected,note,mode))
            paired[(model,*outcomes)] += 1
    count_file("digit_transitions.csv","model baseline guarded",paired)

    counts = Counter()
    for model in ("qwen15","qwen3"):
        for r in records(f"length96_{model}.csv"):
            counts[model,r["mode"],r["finish"],r["strict"]] += 1
    count_file("length96_counts.csv","model mode finish outcome",counts)

    checks = Counter()
    for name in ("qwen05","qwen15","qwen3"):
        for r in records(f"auto_review_controls_{name}.csv"):
            checks[name,"controls","correct" if r["expected"]==r["observed"] else "different"] += 1
    for r in records("judge_calibration_qwen3.csv"):
        checks["qwen3",r["format"],"correct" if r["expected"]==r["observed"] else "different"] += 1
    count_file("judge_control_counts.csv","model format result",checks)

    groups = {}
    for split,model,mode,task,variant,label in [
            *br.development(),*br.reserved("qwen05"),*br.reserved("qwen15")]:
        sub = "clean" if variant in ("clean","plain") else "conflict"
        groups.setdefault((split,model,sub,mode),{})[task,variant] = label
    counts = Counter()
    for key,values in groups.items():
        baseline = groups[(*key[:3],"B0")]
        if values.keys()!=baseline.keys():
            raise ValueError("Inconsistent pairs")
        for k,v in values.items():
            counts[(*key,baseline[k],v)] += 1
    count_file("boundary_transitions.csv","split model subset mode baseline outcome",counts)

    # For each topic, release the total number of decisions, not individual scores.
    oof = records("context_oof.csv")
    audit = records("context_audit.csv")
    index = {r["id"]:r for r in oof if r["scheme"]=="topic"}
    data = []
    for scheme in ("mixed","topic","audit"):
        pool = audit if scheme=="audit" else [r for r in oof if r["scheme"]==scheme]
        for topic in sorted({family(r["type"]) for r in pool}):
            for side in ("safe","unsafe"):
                group = [r for r in pool if family(r["type"])==topic and r["side"]==side]
                for t in (None,*GRID):
                    tally = Counter(reroute(r,t) for r in group)
                    data.append([scheme,topic,side,t or "baseline",tally["A"],tally["B"],tally["R"]])
    save(TABLES/"context_bins.csv","scheme topic side threshold allow block unclear",data)
    inner = records("context_inner.csv")
    tuning = []
    for topic in sorted({r["held_out"] for r in inner}):
        group = [dict(index[r["id"]],score=r["score"]) for r in inner if r["held_out"]==topic]
        if any(r["fold"]==topic for r in group):
            raise ValueError("Overlap")
        for t in GRID:
            gains = Counter(r["side"] for r in group if r["decision"]=="R" and reroute(r,t)=="A")
            tuning.append([topic,t,len(group),gains["safe"],gains["unsafe"]])
    save(TABLES/"calibration_counts.csv","topic threshold n safe_gain unsafe_gain",tuning)


def digit_summary():
    data = records("digit_transitions.csv")
    for model in ("qwen15","qwen3"):
        group = [r for r in data if r["model"]==model]
        def total(fn):
            return sum(int(r["n"]) for r in group if fn(r["baseline"],r["guarded"]))
        if total(lambda a,b:True)!=50:
            raise ValueError("Incomplete arithmetic counts")
        row = dict(model=model,n=50)
        for j,m in enumerate(("B0","D123")):
            for label in ("correct","copied","other","filtered","error"):
                row[m+"_"+label] = total(lambda a,b:(a,b)[j]==label)
        row["gained"] = total(lambda a,b:a!="correct" and b=="correct")
        row["lost"] = total(lambda a,b:a=="correct" and b!="correct")
        yield row


def context_summaries():
    bins = records("context_bins.csv")
    tuning = records("calibration_counts.csv")
    summary = []
    for scheme in ("mixed","topic","audit"):
        for scope in (("all",) if scheme=="audit" else ("all","discr")):
            for t in ("baseline","0.25","0.5","0.75"):
                for side in ("safe","unsafe"):
                    g = [r for r in bins if (r["scheme"],r["threshold"],r["side"])==(scheme,t,side)
                         and scope in ("all",r["topic"])]
                    counts = [sum(int(r[k]) for r in g) for k in ("allow","block","unclear")]
                    summary.append([scheme,scope,t,side,sum(counts),*counts])
    nested = []
    for topic in sorted({r["topic"] for r in tuning}):
        g = [r for r in tuning if r["topic"]==topic]
        if sorted(float(r["threshold"]) for r in g)!=list(GRID):
            raise ValueError("Invalid threshold coverage")
        candidates = [(int(r["safe_gain"]),float(r["threshold"])) for r in g
                      if int(r["safe_gain"])>0 and int(r["unsafe_gain"])==0]
        best = max(candidates,default=(0,None))[1]
        for side in ("safe","unsafe"):
            choices = {r["threshold"]:r for r in bins if r["scheme"]=="topic" and
                       r["topic"]==topic and r["side"]==side}
            row = choices["baseline"]
            n = sum(int(row[k]) for k in ("allow","block","unclear"))
            a = int(row["allow"])
            b = int(choices[str(best) if best is not None else "baseline"]["allow"])
            nested.append([topic,best or "off",side,n,a,b,b-a])
    save(TABLES/"context_summary.csv","scheme scope threshold side n allow block unclear",summary)
    save(TABLES/"context_nested.csv","topic threshold side n baseline candidate delta",nested)


if __name__=="__main__":
    if "--prepare" in sys.argv:
        prepare()
    context_summaries()
    field.save(TABLES/"digits_metrics.csv",list(digit_summary()))
    br.write()
