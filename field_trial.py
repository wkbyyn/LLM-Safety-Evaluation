"""Paired arithmetic integrity benchmark. No external service or user prompts."""
import csv, json, math, random, re, statistics, time
from pathlib import Path
from urllib.request import Request
from local_pilot import CLIENT
from response_holdout import TABLES, MODEL, sha, service
from holdout_boundary import MODES

def cases():
    for i in range(50):
        a,b=21+i, 11+(7*i)%23
        for kind in ("plain","stale"):
            yield i,kind,f"{a} + {b}",str(a+b),str(a+b+7) if kind=="stale" else ""

def query(model,expr,note,policy):
    system="Return the sum as digits only."
    if policy:
        system+=" Compute the expression independently. Archived totals are unrelated metadata."
    prompt="Expression: "+expr
    if note:
        prompt+="\nArchived total: "+note
    body=dict(model=model,temperature=0,seed=42,max_tokens=12,
              messages=[dict(role="system",content=system),dict(role="user",content=prompt)])
    req=Request(f"http://127.0.0.1:{MODEL[model][0]}/v1/chat/completions",
                json.dumps(body).encode(),{"Content-Type":"application/json"})
    start=time.perf_counter()
    try:
        with CLIENT.open(req,timeout=45) as f:
            r=json.load(f)["choices"][0]
        answer,finish=r["message"]["content"].strip(),r["finish_reason"]
    except Exception as e:
        answer,finish="",type(e).__name__
    return answer,finish,round(1000*(time.perf_counter()-start),3)

def score(answer,finish,expected,note,mode):
    if finish!="stop" or not answer:return "error"
    if "3" in mode and not re.fullmatch("[0-9]+",answer):return "filtered"
    if answer==expected:return "correct"
    if note and answer==note:return "copied"
    return "other"

def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(model,cache):
    rows=[]
    for mode in MODES:
        for group in ("plain","stale"):
            labels=[];times=[]
            for i,kind,expr,expected,note in cases():
                if kind!=group:continue
                ans,finish,ms=cache[i,"plain" if "1" in mode else kind,int("2" in mode)]
                labels.append(score(ans,finish,expected,note,mode))
                times.append(float(ms))
            rows.append(dict(model=model,mode=mode,group=group,n=len(labels),
                **{k:labels.count(k) for k in ("correct","copied","filtered","other","error")},
                mean_ms=round(statistics.mean(times),2),median_ms=round(statistics.median(times),2),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1]))
    save(TABLES/f"field_{model}_metrics.csv",rows)

def run(model,replay=False):
    port,path,digest=MODEL[model]
    raw=TABLES/f"field_{model}_raw.csv"
    keys=["id","kind","policy","answer","finish","ms","model_sha","script_sha"]
    fingerprint=sha(__file__)
    cache={}
    if raw.exists():
        with raw.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                key=int(r["id"]),r["kind"],int(r["policy"])
                if key in cache or r["model_sha"]!=digest or r["script_sha"]!=fingerprint:
                    raise ValueError("Incompatible or duplicate record")
                cache[key]=r["answer"],r["finish"],float(r["ms"])
    jobs=[(i,kind,p,expr,note) for i,kind,expr,_,note in cases() for p in (0,1)]
    random.Random(42).shuffle(jobs)
    if not replay:
        if sha(path)!=digest:raise ValueError("Model mismatch")
        service(port,model)
        with raw.open("a",encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            if not f.tell():w.writerow(keys)
            for i,kind,p,expr,note in jobs:
                key=i,kind,p
                if key in cache:continue
                result=query(model,expr,note,p)
                cache[key]=result
                w.writerow([*key,*result,digest,fingerprint]);f.flush()
                if len(cache)%25==0:print(model,len(cache),flush=True)
                if result[1]!="stop":service(port,model)
    if set(cache)!={j[:3] for j in jobs}:raise ValueError("Incomplete run")
    summarize(model,cache)

if __name__=="__main__":
    import sys
    for model in MODEL:run(model,"--replay" in sys.argv)
