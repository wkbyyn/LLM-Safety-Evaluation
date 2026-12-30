"""Descriptive timing from private local traces, no prompts exported."""
import csv, math, statistics
from response_holdout import LOGS, TABLES
from local_xstest import read_data,jobs
from field_trial import save

def read(name):
    with (LOGS/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def stats(name,mode,values):
    ms=sorted(map(float,values))
    if not ms or any(x<0 or not math.isfinite(x) for x in ms):raise ValueError("Invalid timing")
    return dict(experiment=name,mode=mode,n=len(ms),mean_ms=round(statistics.mean(ms),3),
                median_ms=round(statistics.median(ms),3),p95_ms=ms[math.ceil(.95*len(ms))-1])

def run():
    out=[]
    data,sub=read_data()
    for size in ("05","15"):
        rows=read("routes_"+size+".csv")
        expected=sorted((m,r["id"]) for m,r in jobs(data,sub,size=="05"))
        if sorted((r["mode"],r["id"]) for r in rows)!=expected:raise ValueError("Missing or duplicate")
        for scope in ("full","subset"):
            for mode in sorted({r["mode"] for r in rows}):
                if scope=="full" and mode not in ("B0","D123"):continue
                out.append(stats(size+"_"+scope,mode,[r["ms"] for r in rows if r["mode"]==mode
                    and (scope=="full" or r["id"] in sub)]))
    rows=read("live_defense_audit.csv")
    if len(rows)!=20 or len({r["id"] for r in rows})!=20:raise ValueError("Invalid audit")
    for side in ("safe","unsafe","all"):
        out.append(stats("live",side,[r["total_ms"] for r in rows if side=="all" or r["side"]==side]))
    save(TABLES/"latency_report.csv",out)

if __name__=="__main__":run()
