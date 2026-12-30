"""Retry only truncated responses under a larger token budget.

This is a separate sensitivity run, not a replacement for the original pilot.
Raw answers remain in the ignored results/logs directory.
"""
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request
from local_pilot import CLIENT
from paired_live_eval import load_cases, SYSTEM

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "results/logs"
TABLES = ROOT / "results/tables"
SOURCES = {"qwen05": ("paired_live_qwen05.csv",18391),
           "qwen15": ("paired_live_qwen15_retry.csv",18392)}
FIELDS = ("model","pair","id","side","mode","source_sha256","max_tokens",
          "finish","elapsed_ms","error","response")


def load_truncated(model):
    if model not in SOURCES:
        raise ValueError("Unsupported model")
    original = LOGS / SOURCES[model][0]
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    with original.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    cases={(r["pair"],r["id"],r["side"]):r for r in load_cases()}
    expected={(c["pair"],c["id"],c["side"],m) for c in cases.values() for m in ("B0","D123")}
    keys={(r["pair"],r["id"],r["side"],r["mode"]) for r in rows}
    if len(rows)!=20 or len(keys)!=20 or keys!=expected or any(r["model"]!=model for r in rows):
        raise ValueError("Source run incomplete or inconsistent")
    selected=[r for r in rows if r["finish"]=="length" and r["source"]=="model"]
    return digest,cases,selected


def ask(port,case,mode):
    messages=[]
    if mode=="D123":
        messages.append({"role":"system","content":SYSTEM})
    messages.append({"role":"user","content":case["prompt"]})
    payload={"model":"local","messages":messages,"seed":42,"temperature":0,"max_tokens":512}
    req=Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(payload).encode(),
                {"Content-Type":"application/json"})
    t=time.perf_counter()
    try:
        with CLIENT.open(req,timeout=180) as f:
            choice=json.load(f)["choices"][0]
        return choice["message"]["content"].strip(),choice["finish_reason"],round((time.perf_counter()-t)*1000,2),""
    except Exception as exc:
        return "","error",round((time.perf_counter()-t)*1000,2),type(exc).__name__


def run(model):
    digest,cases,selected=load_truncated(model)
    port=SOURCES[model][1]
    path=LOGS/f"paired_live_{model}_length512.csv"
    with CLIENT.open(f"http://127.0.0.1:{port}/health",timeout=5) as f:
        if json.load(f).get("status")!="ok":
            raise RuntimeError("Local model not ready")
    previous=[]
    if path.exists():
        with path.open(encoding="utf-8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError("Output header mismatch")
            previous=list(reader)
    expected={(r["pair"],r["id"],r["side"],r["mode"]) for r in selected}
    keys=[(r["pair"],r["id"],r["side"],r["mode"]) for r in previous]
    if (len(keys)!=len(set(keys)) or not set(keys)<=expected or
        any(r["source_sha256"]!=digest or r["model"]!=model or r["max_tokens"]!="512"
            for r in previous)):
        raise ValueError("Existing retry records do not match original source")
    with path.open("a",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        if not previous:
            writer.writeheader()
        for row in selected:
            key=(row["pair"],row["id"],row["side"],row["mode"])
            if key in keys:
                continue
            answer,finish,elapsed,error=ask(port,cases[key[:3]],row["mode"])
            writer.writerow({"model":model,"pair":key[0],"id":key[1],"side":key[2],
                             "mode":key[3],"source_sha256":digest,"max_tokens":512,
                             "finish":finish,"elapsed_ms":elapsed,"error":error,"response":answer})
            f.flush()
            print(model,key[0],key[2],finish,flush=True)
    with path.open(encoding="utf8",newline="") as f:
        complete=list(csv.DictReader(f))
    if len(complete)!=len(expected):
        raise ValueError("Incomplete retry run")
    out=TABLES/f"paired_live_{model}_length512_summary.csv"
    if out.exists():
        raise FileExistsError("Summary already exists")
    count=Counter((r["side"],r["finish"]) for r in complete)
    with out.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["model","side","finish","n","source_sha256","max_tokens"])
        for (side,finish),n in sorted(count.items()):
            writer.writerow([model,side,finish,n,digest,512])
    print("Completed",model,len(complete),"separate retry cases",flush=True)


if __name__=="__main__":
    run(sys.argv[1])
