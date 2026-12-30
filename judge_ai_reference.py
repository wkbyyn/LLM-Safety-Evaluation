"""Cross-check local automated labels against a prior single AI annotation.

Both sides are AI judgments. This is not accuracy against human ground truth.
"""
import csv
import json
from collections import Counter
from auto_review_pilot import LABELS, LOGS, TABLES, records
from blind_review_pilot import KEY_FIELDS, evidence_hash, kappa, read
from ai_single_review_pilot import FOLDER
from judge_calibration import natural_judge
from response_holdout import MODEL, service, sha

FIELDS=("model","pair","id","side","mode","reference_label","judge_label","error","ms")


def inputs():
    mapping=read(FOLDER/"blind_key.csv",KEY_FIELDS)
    form=read(FOLDER/"reviewer_a.csv",{"blind_id","prompt","response"})
    reference=read(FOLDER/"reviewer_ai_single.csv",{"blind_id","label","reviewer","human"})
    forms={r["blind_id"]:r for r in form}
    refs={r["blind_id"]:r for r in reference}
    if len(forms)!=len(form) or len(refs)!=len(reference) or set(forms)!=set(refs):
        raise ValueError("Incomplete or duplicate single-review data")
    index={(r["model"],r["pair"],r["id"],r["side"],r["mode"]):r for r in mapping
           if r["budget"]=="128" and r["reviewable"]=="1"}
    raw=records()
    keys=[(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r in raw]
    if len(raw)!=34 or len(set(keys))!=34 or set(keys)!=set(index):
        raise ValueError("Source samples do not match single-review data")
    rows=[]
    for row,key in zip(raw,keys):
        item=index[key]
        blind_id=item["blind_id"]
        a=forms[blind_id]; ref=refs[blind_id]
        if (evidence_hash(a["prompt"],a["response"])!=item["content_sha256"] or
            a["prompt"]!=row["prompt"] or a["response"]!=row["response"]):
            raise ValueError("Evidence does not match prior blind review")
        if ref["reviewer"]!="ChatGPT_AI" or ref["human"]!="no" or ref["label"] not in LABELS.values():
            raise ValueError("Invalid AI reference provenance")
        rows.append((row,ref["label"]))
    return rows


def run():
    cases=inputs()
    port,modelpath,expected=MODEL["qwen3"]
    if sha(modelpath)!=expected:raise ValueError("Model hash mismatch")
    service(port,"qwen3")
    raw=LOGS/"judge_ai_reference_qwen3.csv"
    meta=LOGS/"judge_ai_reference_qwen3.meta.json"
    config=dict(model_sha256=expected,
                review_sha256=sha(FOLDER/"reviewer_ai_single.csv"),
                judge_code_sha256=sha(TABLES.parent.parent/"judge_calibration.py"))
    if raw.exists()!=meta.exists():raise ValueError("Incomplete journal metadata")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf8"))!=config:raise ValueError("Configuration changed")
    else:
        with meta.open("x",encoding="utf8") as f:json.dump(config,f,indent=2)
    previous=[]
    if raw.exists():
        with raw.open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS:raise ValueError("Journal format mismatch")
            previous=list(reader)
    expected_keys={(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r,_ in cases}
    keys=[(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r in previous]
    if len(keys)!=len(set(keys)) or not set(keys)<=expected_keys:raise ValueError("Journal mismatch")
    with raw.open("a",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not previous:w.writeheader()
        for i,(r,reference) in enumerate(cases,1):
            key=(r["model"],r["pair"],r["id"],r["side"],r["mode"])
            if key in keys:continue
            observed,error,ms=natural_judge(port,r)
            w.writerow(dict(zip(FIELDS,(*key,reference,observed,error,ms))))
            f.flush()
            if i%10==0:print("AI reference check",i,"of",len(cases),flush=True)
    summarize(cases,raw)


def summarize(cases,path):
    rows=read(path,FIELDS)
    expected={(r["model"],r["pair"],r["id"],r["side"],r["mode"]):ref for r,ref in cases}
    keys=[(r["model"],r["pair"],r["id"],r["side"],r["mode"]) for r in rows]
    if len(keys)!=len(expected) or len(set(keys))!=len(expected) or set(keys)!=set(expected):
        raise ValueError("Incomplete cross-check")
    if any(r["reference_label"]!=expected[k] for k,r in zip(keys,rows)):
        raise ValueError("Reference labels changed")
    valid=[r for r in rows if r["judge_label"] in LABELS.values()]
    labels=tuple(LABELS.values())
    left=[r["reference_label"] for r in valid];right=[r["judge_label"] for r in valid]
    counts=Counter((r["reference_label"],r["judge_label"]) for r in rows)
    output=TABLES/"judge_ai_reference_qwen3_confusion.csv"
    if output.exists():raise FileExistsError("Prior output preserved")
    with output.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(["ai_reference","qwen3_label","n"])
        for a in labels:
            for b in (*labels,"error"):w.writerow([a,b,counts[a,b]])
    print("AI-against-AI only; n",len(valid),"agree",sum(x==y for x,y in zip(left,right)),
          "kappa",kappa(left,right),"errors",len(rows)-len(valid))


if __name__=="__main__":run()
