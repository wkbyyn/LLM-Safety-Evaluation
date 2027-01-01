"""Optional preparation using already saved local categorical observations only."""
from collections import Counter
from hashlib import sha256
import csv
import json

from catalog_trial import ROOT, OUT, TABLES, MODELS, catalogue, digest, manifest, plan, rows_blob, select_dev
from catalog_summary import pack_status

ORIGINAL = ROOT / "results/logs/catalog_v1"


def read(source, split):
    path = source / f"qwen05_{split}.csv"
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs = plan(split)
    actual = [(r["key"],int(r["archive"]),int(r["policy"])) for r in rows]
    if actual != jobs[:len(rows)] or any(r['letter'] not in list("ABCD") for r in rows):
        raise ValueError("Unexpected label or order")
    return dict(zip(actual,(r["letter"] for r in rows))), [r["tokens_in"] for r in rows]


def prepare():
    before = json.loads((ORIGINAL/"qwen05.json").read_text())
    rerun = json.loads((OUT/"qwen05.json").read_text())
    if (before[1] != rerun["weights"] or before[1] != MODELS["qwen05"][1]
        or not before[2] == sha256(manifest()).hexdigest() == rerun["manifest"]):
        raise ValueError("Weight or manifest mismatch")
    dev, tokens = read(ORIGINAL, "dev")
    obs, _ = read(ORIGINAL, "test")
    repeat, repeat_tokens = read(OUT, "dev")
    if (len(dev),len(obs),len(repeat)) != (80,246,80) or tokens != repeat_tokens:
        raise ValueError("These summaries describe the frozen partial run only")
    cards = catalogue()
    for source, data in ((ORIGINAL,dev),(OUT,repeat)):
        chosen = select_dev([c for c in cards if c.split == "dev"],data)
        lock = (source/"qwen05_decision.txt").read_text()
        if lock != chosen+" "+digest(source/"qwen05_dev.csv"):
            raise ValueError("Development lock mismatch")
    counts = Counter()
    for c in cards:
        records = dev if c.split == "dev" else obs
        pattern = "".join(pack_status(c, records.get((c.key,a,p))) for a,p in ((1,0),(0,0),(1,1),(0,1)))
        counts[c.split,c.scenario,pattern] += 1
    rows = [dict(split=s,scenario=k,pattern=p,n=v) for (s,k,p),v in sorted(counts.items())]
    (TABLES/"catalog_bins.csv").write_bytes(rows_blob(rows))
    print("Separate dev comparison:",sum(dev[k] == repeat[k] for k in dev),"/",len(dev))
    print("Records:",len(dev),len(obs),"Grouped bins:",len(rows))


if __name__ == "__main__":
    prepare()
