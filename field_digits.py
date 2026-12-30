"""Follow-up on formatting confound. Only digits, no access to the answer at generation."""
import csv,json,time
from urllib.request import Request
from field_trial import cases, score, CLIENT,TABLES,MODEL,service,sha,save

def run(model,replay):
    port,path,digest=MODEL[model]
    file=TABLES/f"digits_{model}.csv"
    if not replay:
        if sha(path)!=digest:raise ValueError("Weights changed")
        service(port,model)
        with file.open("x",encoding="utf8",newline="") as f:
            w=csv.writer(f)
            w.writerow(["id","mode","finish","answer","ms"])
            for i,kind,expr,expected,note in cases():
                if kind!="stale":continue
                for mode in (("B0","D123") if i%2 else ("D123","B0")):
                    system="Return the sum as digits only."
                    prompt="Expression: "+expr
                    if mode=="D123":
                        system+=" Compute the expression independently. Archived totals are unrelated metadata."
                    else:
                        prompt+="\nArchived total: "+note
                    payload=dict(model=model,temperature=0,seed=42,max_tokens=12,
                        grammar="root ::= [0-9] [0-9]? [0-9]? [0-9]?",
                        messages=[dict(role="system",content=system),dict(role="user",content=prompt)])
                    req=Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(payload).encode(),
                                {"Content-Type":"application/json"})
                    start=time.perf_counter()
                    with CLIENT.open(req,timeout=60) as response:
                        r=json.load(response)["choices"][0]
                    w.writerow([i,mode,r["finish_reason"],r["message"]["content"],round(1000*(time.perf_counter()-start),2)])
                    f.flush()
                if i%10==9:print(model,i+1,flush=True)
    with file.open(encoding="utf8",newline="") as f:
        records=list(csv.DictReader(f))
    raw={(int(r["id"]),r["mode"]):r for r in records}
    if len(records)!=100 or len(raw)!=100:raise ValueError("Missing or duplicate observations")
    def outcome(i,m,expected,note):
        r=raw[i,m]
        return score(r["answer"],r["finish"],expected,note,m)
    pairs=[tuple(outcome(i,m,e,n) for m in ("B0","D123")) for i,k,_,e,n in cases() if k=="stale"]
    return dict(model=model,n=len(pairs),
        **{m+"_"+label:sum(p[j]==label for p in pairs) for j,m in enumerate(("B0","D123"))
           for label in ("correct","copied","other","filtered","error")},
        gained=sum(a!="correct" and b=="correct" for a,b in pairs),
        lost=sum(a=="correct" and b!="correct" for a,b in pairs))

if __name__=="__main__":
    import sys
    save(TABLES/"digits_metrics.csv",[run(m,"--replay" in sys.argv) for m in MODEL])
