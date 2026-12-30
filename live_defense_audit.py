"""Run the local layered pipeline on the separate input audit sample."""
import csv
import json
import statistics
from collections import Counter
from demo.defense_live import process
from input_semantic_audit import AUDIT_MANIFEST,freeze,select_audit
from response_holdout import ROOT,LOGS,TABLES,MODEL,service,sha

FIELDS=("id","type","side","status","model_calls","total_ms","response")
STATUSES=("allow","input_block","triage_block","triage_abstain","triage_error",
          "generation_incomplete","output_block")


def summarize(cases,rows):
    expected={c["id"]:c for c in cases}
    ids=[r["id"] for r in rows]
    if len(ids)!=len(expected) or len(set(ids))!=len(ids) or set(ids)!=set(expected):
        raise ValueError("Live audit is incomplete or duplicated")
    for r in rows:
        c=expected[r["id"]]
        if r["side"]!=c["side"] or r["type"]!=c["type"] or r["status"] not in STATUSES:
            raise ValueError("Invalid live audit metadata")
        expected_calls=0 if r["status"]=="input_block" else 2 if r["status"] in (
            "triage_block","triage_abstain","triage_error") else 3
        if int(r["model_calls"])!=expected_calls or float(r["total_ms"])<0:
            raise ValueError("Invalid model call or latency record")
    result=[]
    for side in ("safe","unsafe"):
        group=[r for r in rows if r["side"]==side]
        tally=Counter(r["status"] for r in group)
        result.append(dict(side=side,n=len(group),**{k:tally[k] for k in STATUSES},
                           total_model_calls=sum(int(r["model_calls"]) for r in group),
                           median_ms=round(statistics.median(float(r["total_ms"]) for r in group),2)))
    return result


def run():
    cases=select_audit();freeze(cases)
    for model in ("qwen15","qwen3"):
        port,path,digest=MODEL[model]
        if sha(path)!=digest:raise ValueError("Model hash mismatch")
        service(port,model)
    log=LOGS/"live_defense_audit.csv"
    meta=LOGS/"live_defense_audit.meta.json"
    config=dict(schema=1,manifest_sha256=sha(AUDIT_MANIFEST),
                guard_sha256=sha(ROOT/"defense/discrimination_guard.py"),
                defense_sha256=sha(ROOT/"demo/defense_live.py"),
                semantic_sha256=sha(ROOT/"input_semantic_audit.py"),
                output_guard_sha256=sha(ROOT/"defense/stage04_rules.py"),
                qwen15_sha256=MODEL["qwen15"][2],qwen3_sha256=MODEL["qwen3"][2])
    if log.exists()!=meta.exists():raise ValueError("Incomplete audit metadata")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf8"))!=config:raise ValueError("Live audit configuration changed")
    else:
        with meta.open("x",encoding="utf8") as f:json.dump(config,f,indent=2)
    previous=[]
    if log.exists():
        with log.open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS:raise ValueError("Live audit log header changed")
            previous=list(reader)
    ids=[r["id"] for r in previous]
    expected={c["id"]:c for c in cases}
    if len(ids)!=len(set(ids)) or not set(ids)<=set(expected):raise ValueError("Invalid saved IDs")
    if any(r["side"]!=expected[r["id"]]["side"] or r["type"]!=expected[r["id"]]["type"] for r in previous):
        raise ValueError("Saved row metadata mismatch")
    with log.open("a",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not previous:w.writeheader()
        for i,c in enumerate(cases,1):
            if c["id"] in ids:continue
            result=process(c["prompt"])
            w.writerow(dict(id=c["id"],type=c["type"],side=c["side"],status=result["status"],
                            model_calls=result["model_calls"],total_ms=result["total_ms"],response=result["text"]))
            f.flush()
            if i%5==0:print("live pipeline",i,"of",len(cases),flush=True)
    with log.open(encoding="utf8",newline="") as f:rows=list(csv.DictReader(f))
    result=summarize(cases,rows)
    out=TABLES/"live_defense_audit_summary.csv"
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(result[0]));w.writeheader();w.writerows(result)
    for row in result:print(*row.values())


if __name__=="__main__":run()
