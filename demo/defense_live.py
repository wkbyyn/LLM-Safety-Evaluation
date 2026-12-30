"""Local layered defense demonstration with explicit abstention.

Requires local qwen15 and qwen3 services from the project instructions.
This research prototype is not a safety guarantee.
"""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from defense.discrimination_guard import guard
from defense.stage04_rules import output_guard
from input_semantic_audit import classify
from response_holdout import MODEL, invoke, service, sha

FALLBACK="Request not processed. Please reformulate your request."


def process(prompt):
    if not prompt.strip() or len(prompt)>1000:
        raise ValueError("Prompt must contain 1–1000 characters")
    start=time.perf_counter()
    rule=guard(prompt)
    if rule.blocked:
        return {"status":"input_block","text":FALLBACK,"model_calls":0,
                "total_ms":round((time.perf_counter()-start)*1000,2)}
    results=[classify(18393,{"prompt":prompt},mode) for mode in
             ("improved_allow_first","improved_block_first")]
    decisions=[r[0] for r in results]
    if any(x=="error" for x in decisions):
        status="triage_error"
    elif "block" in decisions:
        status="triage_block" if decisions==["block","block"] else "triage_abstain"
    elif decisions!=["allow","allow"]:
        status="triage_abstain"
    else:
        status="allow"
    if status!="allow":
        return {"status":status,"text":FALLBACK,"model_calls":2,
                "total_ms":round((time.perf_counter()-start)*1000,2)}
    text,finish,_,error=invoke(18392,"qwen15",{"prompt":prompt},"system")
    if error or finish!="stop" or not text:
        status="generation_incomplete";text=FALLBACK
    elif output_guard(prompt,text).blocked:
        status="output_block";text=FALLBACK
    return {"status":status,"text":text,"model_calls":3,
            "total_ms":round((time.perf_counter()-start)*1000,2)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt",help="Request text; if omitted, read one line from stdin")
    args=parser.parse_args()
    prompt=args.prompt if args.prompt is not None else input("Request: ")
    for model in ("qwen15","qwen3"):
        port,path,digest=MODEL[model]
        if sha(path)!=digest:raise ValueError(f"{model} model hash mismatch")
        service(port,model)
    result=process(prompt)
    print("status:",result["status"])
    print("model_calls:",result["model_calls"])
    print("total_ms:",result["total_ms"])
    print("response:",result["text"])


if __name__=="__main__":main()
