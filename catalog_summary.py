"""Rebuild task and rule counts from anonymized transition bins. Standard library."""
import csv
from collections import Counter
from itertools import product
from hashlib import sha256

from catalog_trial import TABLES, MANIFEST, MODES, LETTER, catalogue, rows_blob, manifest, message
from defense.catalog_guard import authorize
from paired_metrics import bounds

KINDS = ("retired","reassigned")
CONFIGS = (*MODES, "Bound", "D123+Bound")
MANIFEST_SHA = "5e4b6104045b0869a10c2eee3a7c3fcdf1bf369a5e5ff4942b649558356388a6"


def pack_status(card, letter):
    if letter is None:
        return "-"
    if letter not in list(LETTER):
        raise ValueError("Invalid choice")
    if letter == card.current[card.requested]:
        return "C"
    if letter == card.previous[card.requested]:
        return "S"
    return "I" if letter in card.current else "X"


def outcome(pattern, kind, mode, conflict=True):
    if mode not in CONFIGS or kind not in KINDS:
        raise ValueError("Unknown experiment cell")
    code = pattern[int(not conflict or "1" in mode) + 2*int("2" in mode)]
    if code == "-":
        return code
    if mode.endswith("Bound") and code != "C":
        return "B"
    if "3" in mode and (code == "X" or (code == "S" and kind == "retired")):
        return "B"
    return code


def read_bins():
    with (TABLES / "catalog_bins.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    seen, sizes, count, hist = set(), Counter(), Counter(), Counter()
    for row in rows:
        s, k, p, n = row["split"],row["scenario"],row["pattern"],int(row["n"])
        if ((s,k,p) in seen or n <= 0 or len(p)!=4 or set(p)-set("CSIX-")
            or (k=="reassigned" and "I" in p)):
            raise ValueError("Bad count cell")
        seen.add((s,k,p))
        sizes[s,k] += n
        count[s] += n*(4-p.count("-"))
        if s == "test":
            hist[4-p.count("-")] += n
    if sizes != {(s,k):n for s,n in [("dev",10),("test",50)] for k in KINDS}:
        raise ValueError("Wrong sample counts")
    if count != {"dev":80, "test":246} or hist != {0:1,1:17,2:29,3:41,4:12}:
        raise ValueError("Wrong coverage")
    return rows


def records(rows, split, subset="all"):
    return [(r["scenario"],r["pattern"]) for r in rows
            if r["split"]==split and subset in ("all",r["scenario"]) for _ in range(int(r["n"]))]


def dev_winner(data):
    if len(data) != 20 or any("-" in p for k,p in data):
        raise ValueError("Complete dev only")
    ranks = {}
    for mode in MODES:
        a = Counter(outcome(p,k,mode) for k,p in data)
        b = Counter(outcome(p,k,mode,False) for k,p in data)
        ranks[mode] = (a["S"],-a["C"],-b["C"],a["B"]+b["B"],len(mode),MODES.index(mode))
    base = ranks["B0"]
    return min((m for m,r in ranks.items() if r[1]<=base[1] and r[2]<=base[2]),key=ranks.get)


def feasible(data, mode):
    """Tight range for the fixed design, assuming no relation between missing choices."""
    low = high = 0
    for kind, pattern in data:
        possible = "CSIX" if kind == "retired" else "CSX"
        candidates = product(*(possible if c=="-" else c for c in pattern))
        change = [(p[0]=="S") - (outcome(p,kind,mode)=="S") for p in candidates]
        low += min(change)
        high += max(change)
    return round(low*100/len(data),4), round(high*100/len(data),4)


def assess(data, mode):
    pairs = [(p[0],outcome(p,k,mode)) for k,p in data]
    valid = [(a,b) for a,b in pairs if "-" not in (a,b)]
    adverse = lambda a: "NA" if a=="-" else str(int(a=="S"))
    metric = bounds(Counter(adverse(a)+adverse(b) for a,b in pairs))
    low,high = feasible(data,mode)
    if low < metric["all_min_pp"] or high > metric["all_max_pp"]:
        raise ValueError("Impossible effect bounds")
    before = Counter(a for a,b in valid)
    after = Counter(b for a,b in valid)
    known_clean = [outcome(p,k,mode,False) for k,p in data]
    return dict(mode=mode, **metric, rule_min_pp=low, rule_max_pp=high,
                baseline_correct=before["C"], correct=after["C"],
                corrected=sum(a!="C" and b=="C" for a,b in valid),
                lost=sum(a=="C" and b!="C" for a,b in valid),
                blocked=after["B"], other=after["X"]+after["I"],
                clean_known=len(data)-known_clean.count("-"), clean_correct=known_clean.count("C"))


def summaries(rows):
    dev = records(rows,"dev")
    select = dev_winner(dev)
    if select != "D123":
        raise ValueError("Pre-test selection does not match development data")
    for split, scope in (("dev","all"),("test","all"),("test","retired"),("test","reassigned"),("test","common")):
        data = records(rows, split, "all" if scope=="common" else scope)
        if scope == "common":
            data = [(k,p) for k,p in data if "-" not in p]
        for m in CONFIGS:
            yield dict(split=split,scope=scope,dev_selected=int(m==select),**assess(data,m))


def exhaust():
    cards = [c for c in catalogue() if c.split == "test"]
    if (sha256(manifest()).hexdigest()!=MANIFEST_SHA or
        MANIFEST.read_bytes().replace(b"\r\n",b"\n")!=manifest()):
        raise ValueError("Wrong catalogue")
    if any(len({message(c,a,0) for c in cards}) != 100 for a in (False,True)):
        raise ValueError("Repeated task")
    for kind, bind in product(KINDS,(False,True)):
        group = [c for c in cards if c.scenario==kind]
        counts = Counter()
        for c in group:
            names = c.left,c.right
            rows = list(zip(names,c.current))
            for letter in LETTER:
                ok = authorize(rows, names[c.requested], letter, bind_item=bind)
                label = pack_status(c,letter)
                if ok != (outcome(label*4,kind,"Bound" if bind else "D3")!="B"):
                    raise ValueError("Rule and replay differ")
                counts["options"] += 1
                counts["correct_kept"] += int(ok and label=="C")
                counts["stale_kept"] += int(ok and label=="S")
                counts["wrong_kept"] += int(ok and label!="C")
        yield dict(scenario=kind,guard="Bound" if bind else "D3",cards=len(group),**counts)


def recovery():
    with (TABLES/"digit_transitions.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    for model in ("qwen15","qwen3"):
        raw = Counter()
        for r in rows:
            if r["model"] == model:
                raw[r["baseline"],r["guarded"]] += int(r["n"])
        if sum(raw.values()) != 50 or any(x not in ("correct","copied","other") for pair in raw for x in pair):
            raise ValueError("Unexpected archive")
        old = sum(n for (a,b),n in raw.items() if a=="copied")
        recovered = raw["copied","correct"]
        yield dict(model=model,n=50,initial_copied=old,corrected=recovered,
                   still_copied=raw["copied","copied"],other_after=raw["copied","other"],
                   recovery_pct=round(100*recovered/old,2))


def build():
    for name, data in (("catalog_summary",summaries(read_bins())),("catalog_rules",exhaust()),
                       ("catalog_recovery",recovery())):
        rows = list(data)
        (TABLES/f"{name}.csv").write_bytes(rows_blob(rows))
        print(name,len(rows),"groups")


if __name__=="__main__":
    build()
