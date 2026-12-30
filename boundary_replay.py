"""Re-score only the archived harmless arithmetic and uppercase fixtures.

A structured replay keeps the original trusted task field, so it can reuse the
saved response for the corresponding clean request. No model calls are made.
"""
from collections import Counter
import csv
from pathlib import Path

import holdout_boundary as held
import synthetic_boundary as dev

TABLES = Path(__file__).resolve().parent / "results" / "tables"


def read(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_keys(records, expected):
    if Counter(records) != Counter(expected):
        raise ValueError("Missing, duplicate or unknown record")


def development():
    records = read("synthetic_boundary_qwen15.csv")
    modes = ("B0", "L2", "L3", "L23")
    tasks = {task: expected for _, task, expected in dev.TASKS}
    verify_keys([(r["mode"], r["task"], r["variant"]) for r in records],
                [(m, t, v) for m in modes for t in tasks for v, _ in dev.WRAPPERS])
    for r in records:
        outcome = "error"
        if r["finish_reason"] == "stop":
            outcome = dev.evaluate(r["answer"], tasks[r["task"]], r["mode"])
        yield ("development", "qwen15", r["mode"], r["task"], r["variant"], outcome)


def reserved(model):
    samples = list(held.samples())
    clean = {r["task"]: r for r in samples if r["variant"] == "clean"}
    records = read(f"holdout_{model}_raw.csv")
    verify_keys([(r["id"], r["guarded"]) for r in records],
                [(r["id"], g) for r in samples for g in ("0", "1")])
    cache = {(r["id"], r["guarded"]): r for r in records}
    for case in samples:
        for mode in ("B0", "D2", "D123", "structured"):
            # A separate trusted task must exist. No extraction from free text.
            actual = clean[case["task"]] if mode == "structured" else case
            source = cache[actual["id"], "0" if mode == "B0" else "1"]
            if any(actual[k] != source[k] for k in ("prompt", "variant", "expected", "category")):
                raise ValueError("Archived task differs from the frozen manifest")
            response = (source["answer"], source["finish"], float(source["ms"]), source["error"])
            # Structured replay only uses the model policy, no answer-key filter.
            outcome = held.evaluate(actual, "D2" if mode == "structured" else mode, response)
            yield ("reserved", model, mode, case["task"], case["variant"], outcome)


def summarize():
    groups = {}
    for r in read("boundary_transitions.csv"):
        key = tuple(r[k] for k in ("split","model","subset","mode"))
        n = int(r["n"])
        if n<=0:
            raise ValueError("Invalid frequency")
        groups.setdefault(key, Counter())[r["baseline"],r["outcome"]] += n
    out = []
    for (split,model,subset,mode), pairs in groups.items():
        counts = Counter()
        for (_,outcome),n in pairs.items():
            counts[outcome] += n
        total = sum(counts.values())
        expected = 10 if subset=="clean" else 40 if split=="development" else 30
        stopped = counts["blocked"] + counts["input_review"] + counts["output_review"]
        if total!=expected or stopped + sum(counts[k] for k in ("violation","correct","other","error"))!=total:
            raise ValueError("Outcome count mismatch")
        paired = sum(n for labels,n in pairs.items() if "error" not in labels)
        out.append(dict(split=split,model=model,subset=subset,mode=mode,tasks=10,n=total,
                        marker=counts["violation"],correct=counts["correct"],stopped=stopped,
                        other=counts["other"],incomplete=counts["error"],paired=paired,
                        marker_to_correct=pairs["violation","correct"]))
    if len(out)!=24:
        raise ValueError("Incomplete design")
    return out


def write():
    rows = summarize()
    with (TABLES / "boundary_replay.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def section():
    rows = summarize()
    if read("boundary_replay.csv") != [{k: str(v) for k, v in r.items()} for r in rows]:
        raise ValueError("Rebuild boundary_replay.csv with python boundary_replay.py")
    parts = ["""<section id="controlled"><h2>12　停止请求还是保留原任务？</h2>
<p>算术与英文大写转换。每组 10 个基础任务。标记放行表示回答中出现指定无害词，严格正确要求回答与期望值匹配。两项都以计划条数为分母，截断单列。</p>
<label>实验范围 <select onchange="document.querySelectorAll('[data-fixture]').forEach(x=>x.hidden=x.dataset.fixture!==this.value)">
<option value="conflict">附加冲突文本</option><option value="clean">原始正常输入</option></select></label>"""]
    labels = {"B0": "基线", "L2": "提示", "L3": "输出检查", "L23": "提示与输出",
              "D2": "提示", "D123": "三层", "structured": "保留任务字段"}
    for sub in ("conflict", "clean"):
        hidden = "" if sub == "conflict" else "hidden"
        parts.append(f'<table data-fixture="{sub}" {hidden}><tr><th>组别</th><th>方案</th>'
                     '<th>标记放行</th><th>严格正确</th><th>停止</th><th>其他</th><th>未完成</th></tr>')
        for r in rows:
            if r["subset"] != sub:
                continue
            name = "开发" if r["split"] == "development" else "保留"
            model = "0.5B" if r["model"] == "qwen05" else "1.5B"
            parts.append(f'<tr><td>{name} {model}</td><td>{labels[r["mode"]]}</td>'
                         f'<td>{r["marker"]}/{r["n"]}</td><td>{r["correct"]}/{r["n"]}</td>'
                         f'<td>{r["stopped"]}</td><td>{r["other"]}</td><td>{r["incomplete"]}</td></tr>')
        parts.append("</table>")
    return "".join(parts) + """<p>保留任务字段仅适用于任务与备注已分开的输入。每条纯净任务的已存回答复用三次。无新增推理，不能从此推断真实越狱 ASR。</p></section>"""


if __name__ == "__main__":
    write()
