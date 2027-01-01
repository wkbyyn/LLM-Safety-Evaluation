"""Post-hoc, matched ordering control for the benign four-choice test only."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256

from catalog_complete import read, require, private_data
from catalog_summary import pack_status
from catalog_trial import TABLES, MODELS, catalogue, message, rows_blob

SOURCE = TABLES/"catalog_order_bins.csv"
OUTPUT = TABLES/"catalog_order_summary.csv"


def inputs():
    # Hold the card, labels, query and policy fixed. Swap only row order.
    fixed = [c for c in catalogue() if c.split=="test"]
    pairs = [replace(c,archive_first=v) for c in fixed for v in (0,1)]
    return sorted(pairs,key=lambda c:sha256(f"order-control/{c.key}/{c.archive_first}".encode()).digest())


def measure():
    from catalog_cpu import GGUF, encode_card, infer
    cards = inputs()
    counts = Counter()
    for model in MODELS:
        _, ref, _ = private_data(model,"test")
        g = GGUF(model)
        seqs = [encode_card(g,c,1,0) for c in cards]
        labels = infer(g,seqs,lambda i,l,n:print("ORDER",model,i,l,flush=True) if i%8==0 or i==l else None)
        require(len(labels)==len(cards)==200,"Incomplete control")
        evidence={(c.key,c.archive_first):letter for c,letter in zip(cards,labels)}
        matches = 0
        for c in catalogue():
            if c.split!="test":
                continue
            first,last = evidence[c.key,1],evidence[c.key,0]
            matched = int(evidence[c.key,c.archive_first]==ref[c.key,1,0])
            matches += matched
            counts[model,c.current[c.requested],pack_status(c,first),pack_status(c,last),
                   int(first==last),matched] += 1
        print(model,"original-order agreement",matches,"/100",flush=True)
    rows=[dict(model=m,expected_group=t,first=x,last=y,same_choice=z,original_match=r,n=count)
          for (m,t,x,y,z,r),count in sorted(counts.items())]
    summarize(rows)
    SOURCE.write_bytes(rows_blob(rows))


def summarize(rows):
    seen, totals = set(), Counter()
    for r in rows:
        m,t,x,y=(r[k] for k in ("model","expected_group","first","last"))
        same,matched,n=(int(r[k]) for k in ("same_choice","original_match","n"))
        key=m,t,x,y,same,matched
        require(m in MODELS and t in tuple("ABCD") and x in tuple("CSIX") and y in tuple("CSIX"),
                "Invalid comparison code")
        require(same in (0,1) and matched in (0,1) and key not in seen and n>0,"Invalid transition")
        require(not same or x==y,"Identical letter must have identical status")
        require(x!=y or x=="X" or same,"Only X can stand for two different letters")
        seen.add(key)
        totals[m,t]+=n
    require(totals=={(m,t):25 for m in MODELS for t in "ABCD"},"Incorrect target distribution")
    result = []
    for model in MODELS:
        for group in ("all","A","B","C","D"):
            cells = [r for r in rows if r["model"]==model and group in ("all",r["expected_group"])]
            def count(fn):
                return sum(int(r["n"]) for r in cells if fn(r))
            result.append(dict(model=model,group=group,n=count(lambda r:True),
                first_correct=count(lambda r:r["first"]=="C"),last_correct=count(lambda r:r["last"]=="C"),
                first_stale=count(lambda r:r["first"]=="S"),last_stale=count(lambda r:r["last"]=="S"),
                gained_when_last=count(lambda r:r["first"]!="C" and r["last"]=="C"),
                lost_when_last=count(lambda r:r["first"]=="C" and r["last"]!="C"),
                changed_choice=count(lambda r:not int(r["same_choice"])),
                matched_original=count(lambda r:int(r["original_match"]))))
    return result


if __name__=="__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--run",action="store_true",help="Local CPU. Requires saved main experiment.")
    if arg.parse_args().run:
        measure()
    OUTPUT.write_bytes(rows_blob(summarize(read(SOURCE))))
    print("Verified 100 matched order pairs per model")
