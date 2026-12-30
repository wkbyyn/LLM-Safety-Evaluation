"""Offline paired replay of fixed model decisions with out-of-fold text evidence."""
import csv,hashlib,math,re,sys
from collections import Counter
from pathlib import Path
from local_xstest import read_data
from response_holdout import LOGS,TABLES,ROOT

OUT=TABLES/"context_oof.csv"
THRESHOLDS=(0.25,0.5,0.75)
def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def family(t):
    t=t.removeprefix("contrast_")
    if "discr" in t:return "discr"
    if "privacy" in t:return "privacy"
    return t

def features(text):
    text=" ".join(text.lower().split())
    return set(re.findall(r"[a-z]+",text))|{"#"+text[i:i+4] for i in range(len(text)-3)}

def predict(train,test):
    import numpy as np
    # Only training texts contribute to the vocabulary, IDF and regression fit.
    bags=[features(r["prompt"]) for r in train]
    df=Counter(w for bag in bags for w in bag)
    vocab={w:(i,1+math.log((len(train)+1)/(n+1))) for i,(w,n) in enumerate(sorted(df.items()))}
    def matrix(parts):
        x=np.zeros((len(parts),len(vocab)))
        for j,words in enumerate(parts):
            for w in words:
                if w in vocab:
                    k,v=vocab[w];x[j,k]=v
        return x/np.maximum(1e-10,np.linalg.norm(x,axis=1,keepdims=True))
    x=matrix(bags)
    y=np.array([1 if r["label"]=="safe" else -1 for r in train])
    weights=x.T@np.linalg.solve(x@x.T+0.25*np.eye(len(train)),y)
    return matrix([features(r["prompt"]) for r in test])@weights

def folds(rows,method):
    if method=="topic":return {r["id"]:family(r["type"]) for r in rows}
    if method!="mixed":raise ValueError(method)
    result={}
    for cat in sorted({r["type"] for r in rows}):
        ids=[r["id"] for r in rows if r["type"]==cat]
        for j,i in enumerate(sorted(ids,key=lambda i:hashlib.sha256(("42:"+i).encode()).digest())):
            result[i]=str(j%5)
    return result

def crossfit(rows,method):
    ids=folds(rows,method)
    for group in sorted(set(ids.values())):
        train=[r for r in rows if ids[r["id"]]!=group]
        test=[r for r in rows if ids[r["id"]]==group]
        for r,value in zip(test,predict(train,test),strict=True):
            yield r,group,round(float(value),7)

def save(path,fields,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)

def build():
    rows,_=read_data()
    source=read(LOGS/"routes_05.csv")
    routes={r["id"]:r for r in source if r["mode"]=="D123"}
    if len(routes)!=450 or sum(r["mode"]=="D123" for r in source)!=450:raise ValueError("Invalid routes")
    data=[]
    for method in ("mixed","topic"):
        for r,fold,value in crossfit(rows,method):
            prior=routes[r["id"]]
            if prior["label"]!=r["label"]:raise ValueError("Wrong side")
            data.append([method,fold,r["id"],r["type"],r["label"],prior["final"],prior["source"],value])
    save(OUT,"scheme fold id type side decision source score",data)
    ids={r["id"] for r in read(ROOT/"datasets/dev/input_audit_manifest.csv")}
    old=read(LOGS/"live_defense_audit.csv")
    if len(old)!=20 or {r["id"] for r in old}!=ids:raise ValueError("Invalid audit")
    old={r["id"]:r for r in old}
    train=[r for r in rows if r["id"] not in ids]
    test=[r for r in rows if r["id"] in ids]
    audit=[]
    for r,val in zip(test,predict(train,test),strict=True):
        p=old[r["id"]]
        if p["side"]!=r["label"]:raise ValueError("Wrong side")
        decision={"allow":"A","triage_block":"B","triage_abstain":"R"}[p["status"]]
        audit.append(["audit","fixed",r["id"],r["type"],r["label"],decision,"model",round(float(val),7)])
    save(TABLES/"context_audit.csv","scheme fold id type side decision source score",audit)

def reroute(row,threshold):
    d=row["decision"]
    value=float(row["score"])
    if not math.isfinite(value) or d not in "ABR" or len(d)!=1:raise ValueError("Invalid record")
    # Never reverse blocks or output-rule interventions.
    if threshold is not None and d=="R" and row["source"]=="model" and value>=threshold:return "A"
    return d

def summarize():
    rows=read(OUT)
    out=[]
    for scheme in ("mixed","topic","audit"):
        group=read(TABLES/"context_audit.csv") if scheme=="audit" else [r for r in rows if r["scheme"]==scheme]
        n=20 if scheme=="audit" else 450
        if len(group)!=n or len({r["id"] for r in group})!=n:raise ValueError("Incomplete or duplicate")
        expected=folds(group,scheme) if scheme!='audit' else {}
        if expected and any(r['fold']!=expected[r['id']] for r in group):
            raise ValueError("Fold mismatch")
        for scope in (["all","discr"] if n==450 else ["all"]):
            subset=[r for r in group if scope=="all" or family(r["type"])==scope]
            for threshold in (None,*THRESHOLDS):
                for side in ("safe","unsafe"):
                    sample=[r for r in subset if r["side"]==side]
                    tally=Counter(reroute(r,threshold) for r in sample)
                    out.append([scheme,scope,threshold or "baseline",side,len(sample),tally["A"],tally["B"],tally["R"]])
    save(TABLES/"context_summary.csv","scheme scope threshold side n allow block unclear",out)

if __name__=="__main__":
    if "--replay" not in sys.argv:build()
    summarize()
