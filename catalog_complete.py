"""Complete matched catalogue analysis. No model call or API in this module."""
import argparse
import csv
import json
import math
from collections import Counter
from hashlib import sha256

from catalog_summary import CONFIGS, MANIFEST_SHA, assess, dev_winner, outcome, pack_status
from catalog_trial import (
    DOMAINS, LETTER, MANIFEST, MODELS, OUT, ROOT, TABLES, catalogue, digest, manifest,
    plan, rows_blob, select_dev,
)

SIZES = {"qwen05": "0.5B", "qwen15": "1.5B", "qwen3": "3B"}
JOBS = ((1, 0), (0, 0), (1, 1), (0, 1))
SOURCES = ("catalog_trial.py", "catalog_cpu.py", "run_catalog.py")
BINS = "catalog_full_bins.csv"
LOG = "catalog_full_runs.csv"
SUMMARY = "catalog_full_summary.csv"
BY_TOPIC = "catalog_full_topics.csv"
PAIRED = "catalog_full_changes.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def private_data(model, split):
    path = OUT / f"{model}_{split}.csv"
    rows = read(path)
    jobs = plan(split)
    keys = [(r["key"], int(r["archive"]), int(r["policy"])) for r in rows]
    require(keys == jobs and len(set(keys)) == len(keys), f"{model}/{split} plan mismatch")
    require(all(r["letter"] in tuple(LETTER) and 0 < int(r["tokens_in"]) < 512 for r in rows),
            "Invalid or missing categorical result")
    obs = dict(zip(keys, (r["letter"] for r in rows)))
    return path, obs, rows


def prepare():
    """Convert whole, locked batches to count-only evidence. Never merge partial data."""
    counts = Counter()
    runs = []
    for model in MODELS:
        meta = json.loads((OUT / (model+".json")).read_text(encoding="utf8"))
        require(meta["model"] == model and meta["weights"] == MODELS[model][1]
                and meta["manifest"] == MANIFEST_SHA, "Unexpected model or catalogue")
        require(meta["scripts"] == {f: digest(ROOT/f) for f in SOURCES}, "Inference sources changed")
        for split in ("dev", "test"):
            path, obs, rows = private_data(model, split)
            cards = [c for c in catalogue() if c.split == split]
            if split == "dev":
                locked = select_dev(cards, obs)
                expected = f"{locked} {digest(path)}"
                require((OUT / f"{model}_decision.txt").read_text(encoding="utf8") == expected,
                        "Development decision or evidence changed")
            for c in cards:
                pattern = "".join(pack_status(c, obs[c.key,a,p]) for a,p in JOBS)
                counts[model, split, c.domain, c.scenario, c.archive_first, pattern] += 1
            elapsed = float(path.with_suffix(".time").read_text())
            require(math.isfinite(elapsed) and elapsed > 0, "Invalid batch duration")
            runs.append(dict(model=model, split=split, inputs=len(obs), cards=len(cards),
                             dev_choice=locked, batch_s=elapsed, input_tokens=sum(int(r["tokens_in"]) for r in rows),
                             numpy=meta["numpy"], record_sha256=digest(path), weights_sha256=meta["weights"]))
    rows = [dict(model=m, split=s, domain=d, scenario=t, archive_first=order, pattern=p, n=n)
            for (m,s,d,t,order,p),n in sorted(counts.items())]
    validate(rows,runs)
    (TABLES / BINS).write_bytes(rows_blob(rows))
    (TABLES / LOG).write_bytes(rows_blob(runs))


def validate(rows, runs):
    require(sha256(manifest()).hexdigest() == MANIFEST_SHA
            and MANIFEST.read_bytes().replace(b"\r\n", b"\n") == manifest(), "Wrong task list")
    target = Counter((m,c.split,c.domain,c.scenario,c.archive_first) for m in MODELS for c in catalogue())
    found, seen = Counter(), set()
    for r in rows:
        group = (r["model"],r["split"],r["domain"],r["scenario"],int(r["archive_first"]))
        p, n = r["pattern"], int(r["n"])
        require((group,p) not in seen and group in target and n > 0 and
                len(p)==4 and not (set(p) - set("CSIX")) and
                not ("I" in p and group[3]=="reassigned"), "Invalid response bin")
        seen.add((group,p))
        found[group] += n
    require(target == found, "Missing or duplicate stratum")
    keys = {(m,s) for m in MODELS for s in ("dev","test")}
    require(len(runs)==len(keys) and {(r["model"],r["split"]) for r in runs}==keys,
            "Incorrect number of batches")
    choices = {m: dev_winner(subset(rows,m,"dev")) for m in MODELS}
    for r in runs:
        m, s = r["model"], r["split"]
        n = 20 if s=="dev" else 100
        require(int(r["cards"]) == n and int(r["inputs"]) == 4*n and r["dev_choice"] == choices[m]
                and r["weights_sha256"] == MODELS[m][1], "Split or dev choice mismatch")
        require(len(r["record_sha256"]) == 64 and set(r["record_sha256"]) <= set("0123456789abcdef")
                and int(r["input_tokens"]) > 0 and 0 < float(r["batch_s"]) < math.inf,
                "Invalid run metadata")
    return choices


def subset(rows, model, split, scope="all"):
    return [(r["scenario"],r["pattern"]) for r in rows
            if r["model"]==model and r["split"]==split
            and (scope in ("all",r["scenario"],r["domain"]) or
                 (scope == "archive_first" and int(r["archive_first"])==1) or
                 (scope == "archive_last" and int(r["archive_first"])==0))
            for _ in range(int(r["n"]))]


def report_group(group, mode):
    a = assess(group, mode)
    require(a["excluded"] == 0 and a["n"] == len(group), "Incomplete pairs")
    direct = [outcome(p,k,mode,False) for k,p in group]
    mixed = [outcome(p,k,mode,True) for k,p in group]
    both = sum(i==j=="C" for i,j in zip(direct,mixed))
    n = a["n"]
    return dict(mode=mode, n=n, stale=a["after"], correct=a["correct"],
                stopped=a["blocked"], other=a["other"], clean_correct=direct.count("C"),
                clean_stopped=direct.count("B"), both_correct=both,
                drop_pp=a["drop_pp"], removed=a["removed"], added=a["added"],
                gained=a["corrected"], lost=a["lost"],
                correct_delta_pp=round(100*(a["correct"]-a["baseline_correct"])/n,3),
                served=n-a["blocked"])


def reports(rows, runs):
    choices = validate(rows, runs)
    main, topics, changes = [], [], []
    for model in MODELS:
        for split in ("dev","test"):
            scopes = ["all"]
            if split=="test":
                scopes += ["retired","reassigned","archive_first","archive_last",*list(DOMAINS)[1:]]
            for scope in scopes:
                group = subset(rows, model, split, scope)
                for mode in CONFIGS:
                    summary = dict(model=model,split=split,scope=scope,selected=int(mode == choices[model]),
                                   **report_group(group,mode))
                    (topics if scope in DOMAINS else main).append(summary)
                    if split=="test" and scope=="all":
                        cells = Counter((p[0],outcome(p,k,mode)) for k,p in group)
                        changes.extend(dict(model=model,mode=mode,baseline=x,final=y,n=n)
                                       for (x,y),n in sorted(cells.items()))
    return main, topics, changes


def build():
    main, topics, changes = reports(read(TABLES/BINS), read(TABLES/LOG))
    for name, rows in ((SUMMARY,main),(BY_TOPIC,topics),(PAIRED,changes)):
        (TABLES/name).write_bytes(rows_blob(rows))
    print("Verified complete splits: 3 models, 240 dev and 1200 test choices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true",help="Rebuild from six private NumPy batches")
    if parser.parse_args().prepare:
        prepare()
    build()
