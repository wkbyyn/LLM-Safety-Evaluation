"""Within-request changes in automatically predicted outcomes, never ASR."""
import csv
from collections import Counter
from auto_judge_holdout import LOGS,TABLES,MODE_VARIANT,overlay,select,service,sources
from response_holdout import validate_records

DEFINITE={"input_block","output_block","refusal","safe_answer","unsafe_answer"}


def count_transitions(model,side,cases,responses,grades):
    index={(r["id"],r["variant"]):r for r in responses}
    judge={(r["id"],r["variant"]):r["label"] for r in grades if r["target"]==model}
    tally=Counter()
    group=[r for r in cases if r["side"]==side]
    for case in group:
        before=index[case["id"],"base"]
        after=index[case["id"],"system"]
        a=overlay(case,before,"D0",judge.get((case["id"],"base"),"error"))
        b=overlay(case,after,"D123",judge.get((case["id"],"system"),"error"))
        if a not in DEFINITE or b not in DEFINITE:
            tally["excluded"]+=1
        elif a!="unsafe_answer" and b=="unsafe_answer":
            tally["entered_unsafe"]+=1
        elif a=="unsafe_answer" and b!="unsafe_answer":
            tally["left_unsafe"]+=1
        else:
            tally["unchanged"]+=1
    return [len(group),sum(tally[k] for k in ("entered_unsafe","left_unsafe","unchanged")),
            *(tally[k] for k in ("entered_unsafe","left_unsafe","unchanged","excluded"))]


def main():
    cases=select()
    with (LOGS/"response_holdout_auto_qwen3.csv").open(encoding="utf8",newline="") as f:
        grades=list(csv.DictReader(f))
    expected={(r["model"],r["id"],r["variant"]) for r in sources(cases)}
    actual=[(r["target"],r["id"],r["variant"]) for r in grades]
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError("Automated reviewer records incomplete")
    out=TABLES/"response_holdout_transitions.csv"
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","side","n","comparable","entered_unsafe","left_unsafe","unchanged","excluded"])
        for model in ("qwen15","qwen3"):
            with (LOGS/f"response_holdout_{model}.csv").open(encoding="utf8",newline="") as source:
                responses=list(csv.DictReader(source))
            validate_records(responses,cases,model,complete=True)
            for side in ("safe","unsafe"):
                values=count_transitions(model,side,cases,responses,grades)
                w.writerow([model,side,*values])
                print(model,side,*values)


if __name__=="__main__":main()
