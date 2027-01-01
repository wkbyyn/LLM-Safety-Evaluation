"""Offline, file-only runner. Development locks precede the test set for each model."""
import csv
import json
from pathlib import Path
import sys
import time
from hashlib import sha256

from catalog_cpu import GGUF, encode_card, infer, np
from catalog_trial import ROOT, MANIFEST, MODELS, OUT, catalogue, digest, manifest, rows_blob, plan, select_dev

MANIFEST_SHA = "5e4b6104045b0869a10c2eee3a7c3fcdf1bf369a5e5ff4942b649558356388a6"


def write_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Preserve existing run and start in a clean copy: {path.name}")
        return
    with path.open("xb") as f:
        f.write(raw)


def run(name):
    OUT.mkdir(parents=True, exist_ok=True)
    cards = {c.key: c for c in catalogue()}
    if manifest() != MANIFEST.read_bytes().replace(b"\r\n", b"\n") or sha256(manifest()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Incorrect experiment manifest")
    meta = dict(model=name, weights=MODELS[name][1], numpy=np.__version__, manifest=MANIFEST_SHA,
                scripts={f: digest(ROOT/f) for f in ("catalog_cpu.py", "catalog_trial.py", "run_catalog.py")})
    write_once(OUT / (name+".json"), json.dumps(meta, sort_keys=True).encode())
    g = GGUF(name)
    for split in ("dev", "test"):
        path = OUT / f"{name}_{split}.csv"
        keys = plan(split)
        seqs = [encode_card(g, cards[key], a, p) for key, a, p in keys]
        if not path.exists():
            start = time.perf_counter()
            def report(layer, total, nodes):
                if layer == 1 or layer % 4 == 0 or layer == total:
                    print(name, split, layer, "/", total, "nodes", nodes, "seconds",
                          round(time.perf_counter()-start, 2), flush=True)
            answers = infer(g, seqs, report)
            elapsed = round(time.perf_counter()-start, 3)
            rows = [dict(key=k, archive=a, policy=p, letter=letter, tokens_in=len(ids))
                    for (k,a,p),letter,ids in zip(keys,answers,seqs)]
            write_once(path, rows_blob(rows))
            write_once(path.with_suffix(".time"), str(elapsed).encode())
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        if [(r["key"], int(r["archive"]), int(r["policy"])) for r in rows] != keys:
            raise ValueError("Missing or reordered observations")
        if any(r["letter"] not in list("ABCD") or int(r["tokens_in"]) != len(s)
               for r,s in zip(rows, seqs)):
            raise ValueError("Malformed response")
        if split == "dev":
            obs = {k: r["letter"] for k,r in zip(keys,rows)}
            chosen = select_dev([c for c in cards.values() if c.split == "dev"], obs)
            write_once(OUT / f"{name}_decision.txt", f"{chosen} {digest(path)}".encode())
            print(name, "dev locked", chosen, flush=True)
        print(name, split, "completed", len(rows), flush=True)


if __name__ == "__main__":
    for model in (sys.argv[1:] or MODELS):
        run(model)
