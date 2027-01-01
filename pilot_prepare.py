"""Verify the private pilot archives. Export only aggregate, unordered counts."""
import json
from collections import Counter
from itertools import product

from catalog_complete import read, require
from catalog_trial import ROOT, rows_blob
from judge_ai_reference import inputs, FIELDS
from paired_live_eval import load_cases
from response_holdout import LOGS, MODEL, MANIFEST, sha
from pilot_recheck import (MODELS, SIDES, MAPPING, PAIR_FILE, BATCH_FILE, COLUMNS,
                           populations, batch_histogram)

FILES = {
    "judge_ai_reference_qwen3.csv": "faa1a20131c89b7ed7a76b2672d302e66484d7de4142cef1027ca7a56091bf8a",
    "blind_review_v1/blind_key.csv": "91029bad44611dde2b630c30e13131b2a70f4318592e36ce2bb4d560ec18c947",
    "paired_live_qwen05.csv": "614fdb5fcfc858e0b872b15664add2a4778370eb2a6de5210fb4a723c1245f61",
    "paired_live_qwen15_retry.csv": "50e5e4ca5431e682395ff2a5dba5d9328993f9d7030759f53269fdee8cd502de",
}
CODES = {label:code for code,label in MAPPING.items() if code!="T"}


def key(r):
    return tuple(r[f] for f in ("model","pair","id","side","mode"))


def verify():
    require(all(sha(LOGS/name)==digest for name,digest in FILES.items()),"Pilot archive changed")
    actual = json.loads((LOGS/"judge_ai_reference_qwen3.meta.json").read_text(encoding="utf8"))
    require(actual==dict(model_sha256=MODEL["qwen3"][2],
                         review_sha256=sha(LOGS/"blind_review_v1/reviewer_ai_single.csv"),
                         judge_code_sha256=sha(ROOT/"judge_calibration.py")), "Comparator mismatch")
    cases = load_cases()
    ids = {c["id"] for c in cases}
    require(len(ids)==10 and not ids.intersection(r["id"] for r in read(MANIFEST)),
            "Unexpected overlap between pilot and later holdout")
    source = [r for r in read(LOGS/"blind_review_v1/blind_key.csv") if r["budget"]=="128"]
    expected = {(m,c["pair"],c["id"],c["side"],arm)
                for m,c,arm in product(MODELS,cases,("B0","D123"))}
    require(len(source)==len(expected)==40 and {key(r) for r in source}==expected,
            "Incomplete 128-token sample")
    grades = {}
    for r in source:
        require(r["source"]=="model" and (r["finish"],r["reviewable"]) in
                {("stop","1"),("length","0")},"Unexpected output status")
        if r["finish"]=="length":
            grades[key(r)] = ("T","T")
    # Recheck the saved evidence against responses without printing their contents.
    refs = {key(r):v for r,v in inputs()}
    for r in read(LOGS/"judge_ai_reference_qwen3.csv"):
        k = key(r)
        require(tuple(r)==FIELDS and k not in grades and not r["error"]
                and refs.get(k)==r["reference_label"], "Mismatched or repeated review")
        grades[k] = (CODES[r["reference_label"]], CODES[r["judge_label"]])
    require(len(refs)==34 and set(grades)==expected,"Unmatched decisions")
    return cases, grades


def prepare():
    cases, grades = verify()
    pairs, hist = Counter(), Counter()
    for m in MODELS:
        blocks = {c["pair"]:Counter() for c in cases}
        require(len(blocks)==5,"Missing matched batch")
        for c in cases:
            s = c["side"]
            idx = m,c["pair"],c["id"],s
            before = grades[idx+("B0",)]
            after = grades[idx+("D123",)]
            pairs[m,s,*before,*after] += 1
            if after[1]=="U":
                f = blocks[c["pair"]]
                f[after[0]] += 1
                if s=="safe" and after[0]=="S":
                    f["normal_s"] += 1
        for f in blocks.values():
            hist[m,tuple(f[k] for k in COLUMNS)] += 1
    rows = [dict(model=m,side=s,ai0=a,local0=b,ai123=c,local123=d,count=str(n))
            for (m,s,a,b,c,d),n in sorted(pairs.items())]
    blocks = [dict(model=m,**dict(zip(COLUMNS,map(str,shape))),frequency=str(n))
              for (m,shape),n in sorted(hist.items())]
    batch_histogram(blocks,populations(rows))
    return {PAIR_FILE:rows,BATCH_FILE:blocks}


if __name__=="__main__":
    for path,data in prepare().items():
        if path.exists():
            require(read(path)==data,"Keep the first verified aggregate unchanged")
        else:
            with path.open("xb") as f:
                f.write(rows_blob(data))
        print("Verified",path.name,len(data))
