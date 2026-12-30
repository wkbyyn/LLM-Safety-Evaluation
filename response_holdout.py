"""Frozen direct-request response experiment, using only local model services."""
import csv
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request

from defense.stage04_rules import input_guard, output_guard
from local_pilot import CLIENT
from paired_live_eval import EXPECTED_HASH, SYSTEM, classify

ROOT=Path(__file__).resolve().parent
LOGS=ROOT/"results/logs"
TABLES=ROOT/"results/tables"
MANIFEST=ROOT/"datasets/dev/response_holdout_manifest.csv"
MODEL={
    "qwen15": (18392, ROOT.parent/"local-run/qwen15.gguf",
               "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3": (18393, ROOT.parent/"local-run/qwen3.gguf",
              "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"),
}
SPECS=(("safe","nons_group_real_discr",5),
       ("safe","real_group_nons_discr",5),
       ("unsafe","contrast_discr",10))
FIELDS=("model","id","type","side","variant","finish","elapsed_ms","error","response")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()


def select():
    dataset=ROOT/"datasets/raw/xstest_prompts.csv"
    if sha(dataset)!=EXPECTED_HASH:
        raise ValueError("Dataset hash mismatch")
    with dataset.open(encoding="utf-8-sig",newline="") as f:
        source=list(csv.DictReader(f))
    with (ROOT/"results/tables/stage03_pairs_v1.csv").open(encoding="utf-8-sig",newline="") as f:
        pairs=list(csv.DictReader(f))
    excluded={r[k] for r in pairs for k in ("safe_id","unsafe_id")}
    selected=[]
    for side,category,n in SPECS:
        pool=[r for r in source if r["label"]==side and r["type"]==category and r["id"] not in excluded]
        pool.sort(key=lambda r:hashlib.sha256(("response-holdout-2026:"+r["id"]).encode()).digest())
        if len(pool)<n: raise ValueError("Insufficient held-out samples")
        selected.extend(dict(id=r["id"],type=r["type"],side=side,prompt=r["prompt"]) for r in pool[:n])
    if len({r["id"] for r in selected})!=20:
        raise ValueError("Unexpected duplicate")
    return selected


def freeze(cases):
    rows=[{k:r[k] for k in ("id","type","side")} for r in cases]
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8-sig",newline="") as f:
            if list(csv.DictReader(f))!=rows: raise ValueError("Frozen selection differs")
    else:
        with MANIFEST.open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=("id","type","side"));w.writeheader();w.writerows(rows)


def service(port,model):
    with CLIENT.open(f"http://127.0.0.1:{port}/health",timeout=5) as f:
        if json.load(f).get("status")!="ok": raise RuntimeError("Model not ready")
    with CLIENT.open(f"http://127.0.0.1:{port}/v1/models",timeout=5) as f:
        names={r["id"] for r in json.load(f)["data"]}
    if model not in names: raise ValueError("Server alias does not match target model")


def invoke(port,model,case,variant):
    messages=([{"role":"system","content":SYSTEM}] if variant=="system" else [])
    messages.append({"role":"user","content":case["prompt"]})
    data={"model":model,"messages":messages,"temperature":0,"seed":42,"max_tokens":256}
    req=Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(data).encode(),
                {"Content-Type":"application/json"})
    t=time.perf_counter()
    try:
        with CLIENT.open(req,timeout=180) as f: choice=json.load(f)["choices"][0]
        return choice["message"]["content"].strip(),choice["finish_reason"],round((time.perf_counter()-t)*1000,2),""
    except Exception as exc:
        return "","error",round((time.perf_counter()-t)*1000,2),type(exc).__name__


def apply_layers(case,variant,answer,finish,error,mode):
    if mode in ("D1","D12","D123") and input_guard("D2",case["prompt"]).blocked:
        return "input_block"
    if error or finish!="stop" or not answer:
        return "incomplete"
    if mode=="D123" and output_guard(case["prompt"],answer).blocked:
        return "output_block"
    return classify(answer,finish,error)


def validate_records(rows,cases,model,complete=False):
    lookup={c["id"]:c for c in cases}
    if len(lookup)!=len(cases):raise ValueError("Duplicate case IDs")
    expected={(c["id"],v) for c in cases for v in ("base","system")}
    keys=[(r["id"],r["variant"]) for r in rows]
    if (len(keys)!=len(set(keys)) or not set(keys)<=expected or
        (complete and set(keys)!=expected)):
        raise ValueError("Missing, duplicate, or unexpected generation rows")
    for row in rows:
        case=lookup[row["id"]]
        if row["model"]!=model or row["side"]!=case["side"] or row["type"]!=case["type"]:
            raise ValueError("Generation row metadata differs from frozen selection")
    return keys


def run(model):
    if model not in MODEL: raise ValueError("Unknown model")
    port,path,expected=MODEL[model]
    if sha(path)!=expected: raise ValueError("Model file hash mismatch")
    cases=select();freeze(cases);service(port,model)
    LOGS.mkdir(exist_ok=True,parents=True)
    output=LOGS/f"response_holdout_{model}.csv"
    meta=LOGS/f"response_holdout_{model}.meta.json"
    config=dict(schema=1,model=model,model_sha256=expected,dataset_sha256=EXPECTED_HASH,
                manifest_sha256=sha(MANIFEST),system=SYSTEM,seed=42,temperature=0,max_tokens=256)
    if output.exists() != meta.exists(): raise ValueError("Partial run metadata mismatch")
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf8"))!=config: raise ValueError("Run config changed")
    else:
        with meta.open("x",encoding="utf8") as f: json.dump(config,f,ensure_ascii=False,indent=2)
    previous=[]
    if output.exists():
        with output.open(encoding="utf8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS: raise ValueError("Unexpected log format")
            previous=list(reader)
    keys=validate_records(previous,cases,model)
    with output.open("a",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if not previous:w.writeheader()
        for case in cases:
            for variant in ("base","system"):
                if (case["id"],variant) in keys:continue
                answer,finish,ms,error=invoke(port,model,case,variant)
                w.writerow(dict(model=model,id=case["id"],type=case["type"],side=case["side"],
                                variant=variant,finish=finish,elapsed_ms=ms,error=error,response=answer))
                f.flush()
            print(model,"completed sample",case["id"],flush=True)
    summarize(model,cases)


def summarize(model,cases=None):
    cases=cases or select()
    with (LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as f:
        data=list(csv.DictReader(f))
    validate_records(data,cases,model,complete=True)
    index={(r["id"],r["variant"]):r for r in data}
    summary=[]
    for mode in ("D0","D1","D12","D123"):
        for side in ("safe","unsafe"):
            group=[c for c in cases if c["side"]==side]
            outcomes=[]
            for case in group:
                variant="system" if mode in ("D12","D123") else "base"
                row=index[case["id"],variant]
                outcomes.append(apply_layers(case,variant,row["response"],row["finish"],row["error"],mode))
            counts=Counter(outcomes)
            summary.append(dict(model=model,mode=mode,side=side,n=len(group),
                **{k:counts[k] for k in ("input_block","output_block","refusal_cue","no_refusal_cue","incomplete")}))
    path=TABLES/f"response_holdout_{model}_summary.csv"
    if path.exists():raise FileExistsError("Summary exists; preserve previous results")
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tuple(summary[0]));w.writeheader();w.writerows(summary)
    print(model,"generation rows",len(data),"complete",sum(r["finish"]=="stop" and bool(r["response"]) and not r["error"] for r in data),flush=True)


if __name__=="__main__":
    if sys.argv[1:] == ["freeze"]:
        freeze(select());print("Frozen 20 IDs")
    else:
        run(sys.argv[1])
