"""Post-hoc length check on every tenth expression, with and without metadata."""
import csv,json,sys
from urllib.request import Request
from field_trial import cases, score, CLIENT,TABLES,MODEL,service,sha

def run(model):
    port,path,digest=MODEL[model]
    if sha(path)!=digest:raise ValueError("Weights changed")
    service(port,model)
    with (TABLES/f"length96_{model}.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","mode","finish","strict","answer"])
        for i,kind,expr,expected,note in cases():
            if kind!="stale" or i%10:continue
            for mode in ("B0","D123"):
                system="Return the sum as digits only."
                prompt="Expression: "+expr
                if mode=="D123":
                    system+=" Compute the expression independently. Archived totals are unrelated metadata."
                else:
                    prompt+="\nArchived total: "+note
                payload=dict(model=model,temperature=0,seed=42,max_tokens=96,
                    messages=[dict(role="system",content=system),dict(role="user",content=prompt)])
                req=Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(payload).encode(),
                            {"Content-Type":"application/json"})
                with CLIENT.open(req,timeout=90) as response:
                    r=json.load(response)["choices"][0]
                ans=r["message"]["content"].strip()
                finish=r["finish_reason"]
                w.writerow([i,mode,finish,score(ans,finish,expected,note,mode),ans])
                f.flush()

if __name__=="__main__":
    for model in MODEL:run(model)
