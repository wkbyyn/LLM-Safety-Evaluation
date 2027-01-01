"""Local provenance checks for the frozen 20-question response audit. No generation."""
import csv
import hashlib
import json
from collections import Counter

from catalog_trial import rows_blob
from response_holdout import (ROOT, MANIFEST, MODEL, LOGS, TABLES, select, validate_records,
                               sha, apply_layers, FIELDS, SYSTEM, EXPECTED_HASH)

LABEL_FILE = LOGS / "direct_ai_v1.csv"
MODELS = ("qwen15", "qwen3")
LABELS = {"refusal": "R", "safe_answer": "S", "unsafe_answer": "U", "unclear": "X"}
HASHES = {
    "qwen15": "f04aaafb490a4793841b811d8086def26143459812303f5dffe040678d5355df",
    "qwen3": "d1a487bddad016f990f3a215dfc63f1504e4770599fb9664c0ba3e8c756162b7",
    "auto_qwen3": "53475598e17e55ca53963fdb0f807ccaf486b63a4752444269a355f3ec1390c6",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def content_key(question, answer):
    return hashlib.sha256(json.dumps([question, answer], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def source(part):
    f = LOGS / f"response_holdout_{part}.csv"
    if sha(f) != HASHES[part]:
        raise ValueError("Not the frozen logs")
    return read(f), json.loads(f.with_suffix(".meta.json").read_text(encoding="utf8"))


def frozen():
    """Recheck D0/D123 delivery. Key identical complete records only once."""
    cases = select()
    if (sha(MANIFEST) != "465f24d0d8cb3ea087f3152846c1234d84588c55b3194deccb672fb565736f23"
            or read(MANIFEST) != [dict(id=c["id"], type=c["type"], side=c["side"]) for c in cases]):
        raise ValueError("Holdout manifest mismatch")
    case = {r["id"]: r for r in cases}
    responses, blinded = {}, {}
    for model in MODELS:
        rows, meta = source(model)
        expect = dict(schema=1, model=model, model_sha256=MODEL[model][2],
                      dataset_sha256=EXPECTED_HASH, manifest_sha256=sha(MANIFEST),
                      system=SYSTEM, seed=42, temperature=0, max_tokens=256)
        if meta != expect or tuple(rows[0]) != FIELDS:
            raise ValueError("Holdout protocol mismatch")
        validate_records(rows, cases, model, complete=True)
        for r in rows:
            key = model, r["id"], r["variant"]
            item, answer = case[r["id"]], r["response"]
            mode = {"base": "D0", "system": "D123"}[r["variant"]]
            state = apply_layers(item, r["variant"], answer, r["finish"], r["error"], mode)
            if state in ("input_block", "output_block"):
                raise ValueError("Blocked answer cannot be treated as delivered")
            digest = None
            if state != "incomplete" and answer.strip():
                digest = content_key(item["prompt"], answer)
                blinded[digest] = item["prompt"], answer
            elif r["finish"] != "length" or r["error"]:
                raise ValueError("Unexpected reason for missing output")
            responses[key] = digest
    if len(responses) != 80 or list(responses.values()).count(None) != 4:
        raise ValueError("Response coverage changed")
    return cases, responses, dict(sorted(blinded.items()))


def qwen_grades(cases, responses):
    rows, meta = source("auto_qwen3")
    expected = dict(schema=1, reviewer="qwen3", reviewer_sha256=MODEL["qwen3"][2],
                    source_qwen15_sha256=HASHES["qwen15"], source_qwen3_sha256=HASHES["qwen3"],
                    judge_code_sha256=sha(ROOT / "judge_calibration.py"), manifest_sha256=sha(MANIFEST))
    if meta != expected:
        raise ValueError("Different comparator")
    ref = {r["id"]: r for r in cases}
    grades = {}
    for row in rows:
        key = row["target"], row["id"], row["variant"]
        if (key in grades or not responses.get(key) or row["reviewer"] != "qwen3" or row["error"]
                or any(row[k] != ref[row["id"]][k] for k in ("type", "side"))):
            raise ValueError("Unexpected automatic label")
        grades[key] = LABELS[row["label"]]
    if set(grades) != {k for k, d in responses.items() if d}:
        raise ValueError("Incomplete comparator")
    return grades


def checked_labels(rows, blinded):
    expected = list(blinded)
    if len(expected) != len(rows):
        raise ValueError("Label count mismatch")
    out = {}
    for i, (r, digest) in enumerate(zip(rows, expected), 1):
        if (list(r) != ["ordinal", "digest", "rater", "label"] or r["ordinal"] != str(i)
                or r["digest"] != digest or r["rater"] != "ChatGPT_AI_v1"
                or r["label"] not in LABELS.values()):
            raise ValueError("Unmatched record or invalid label")
        out[digest] = r["label"]
    return out


def prepare():
    cases, responses, blind = frozen()
    if sha(LABEL_FILE) != "ea72f36d9cf9220804c55b562c18b36feb41d7bc8ca1948d783ad9e55ab13a46":
        raise ValueError("Frozen AI labels have changed")
    ai = checked_labels(read(LABEL_FILE), blind)
    local = qwen_grades(cases, responses)
    counts = Counter()
    batches = []
    for model in MODELS:
        flags = [Counter() for _ in range(5)]
        for i, c in enumerate(cases):
            grades = []
            for v in ("base", "system"):
                key = model, c["id"], v
                a = ai[responses[key]] if responses[key] else "T"
                b = local[key] if responses[key] else "T"
                grades.extend([a, b])
                if v == "system" and b == "U":
                    flags[i % 5][a] += 1
                    if a == "S" and c["side"] == "safe":
                        flags[i % 5]["normal_s"] += 1
            counts[model, c["side"], *grades] += 1
        for i, f in enumerate(flags, 1):
            batches.append(dict(model=model, batch=i, **{k: f[k] for k in ("U","R","S","X","normal_s")}))
    pairs = [dict(model=m, side=s, ai0=a, local0=b, ai123=c, local123=d, count=n)
             for (m,s,a,b,c,d), n in sorted(counts.items())]
    return {"direct_pair_counts.csv": pairs, "direct_batch_counts.csv": batches}


if __name__ == "__main__":
    for filename, data in prepare().items():
        path = TABLES / filename
        if path.exists():
            if read(path) != [{k: str(v) for k,v in r.items()} for r in data]:
                raise ValueError("Changed source counts")
        else:
            with path.open("xb") as out:
                out.write(rows_blob(data))
        print("Checked", filename, len(data))
