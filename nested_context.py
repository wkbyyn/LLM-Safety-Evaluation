"""Leave one topic outside; calibrate only with the other seven topics."""
import sys
from context_trial import read,save,crossfit,read_data,family,OUT,TABLES,reroute
GRID=(0.25,0.5,0.75,1.0,1.25)
INNER=TABLES/"context_inner.csv"

def calibrate(rows):
    candidates=[]
    for t in GRID:
        gains=[r for r in rows if r["decision"]=="R" and reroute(r,t)=="A"]
        if gains and all(r["side"]=="safe" for r in gains):
            candidates.append((len(gains),t))
    return max(candidates,default=(0,None))[1]

def run(replay):
    outer=[r for r in read(OUT) if r["scheme"]=="topic"]
    index={r["id"]:r for r in outer}
    topics=sorted({r["fold"] for r in outer})
    if len(index)!=450 or len(outer)!=450 or len(topics)!=8:raise ValueError("Invalid outer split")
    if not replay:
        source,_=read_data()
        estimates=[]
        for topic in topics:
            train=[r for r in source if family(r["type"])!=topic]
            for r,inner,value in crossfit(train,"topic"):
                estimates.append([topic,inner,r["id"],value])
        save(INNER,"held_out inner id score",estimates)
    rows=read(INNER)
    out=[]
    for topic in topics:
        test=[r for r in outer if r["fold"]==topic]
        inner=[r for r in rows if r["held_out"]==topic]
        expected=sorted(r["id"] for r in outer if r["fold"]!=topic)
        if sorted(r["id"] for r in inner)!=expected or any(index[r["id"]]["fold"]!=r["inner"] for r in inner):
            raise ValueError("Invalid inner folds")
        t=calibrate([dict(index[r["id"]],score=r["score"]) for r in inner])
        for side in ("safe","unsafe"):
            part=[r for r in test if r["side"]==side]
            a=sum(r["decision"]=="A" for r in part)
            b=sum(reroute(r,t)=="A" for r in part)
            out.append([topic,t or "off",side,len(part),a,b,b-a])
    save(TABLES/"context_nested.csv","topic threshold side n baseline candidate delta",out)
    for side in ("safe","unsafe"):
        print(side,[sum(r[k] for r in out if r[2]==side) for k in (3,4,5,6)])

if __name__=="__main__":run("--replay" in sys.argv)
