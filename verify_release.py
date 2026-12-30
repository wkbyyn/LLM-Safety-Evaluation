"""Rebuild public summaries in an isolated copy; never start a model or use an API."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
JOBS = [
    ("aggregate_checks.py",), ("judge_votes.py", "--replay"), ("final_demo.py",)
]
OUTPUTS = ("digits_metrics.csv","context_summary.csv","context_nested.csv",
           "judge_vote_summary.csv","boundary_replay.csv")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def compare(a, b):
    if a.suffix == ".csv":
        return read_csv(a) == read_csv(b)
    return a.read_text(encoding="utf-8-sig") == b.read_text(encoding="utf-8-sig")


def main():
    with TemporaryDirectory() as scratch:
        dest = Path(scratch)
        for path in ROOT.glob("*.py"):
            shutil.copyfile(path, dest / path.name)
        for folder in ("defense", "results/tables"):
            shutil.copytree(ROOT / folder, dest / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.log", "*.json"))
        outputs = [Path("results/tables") / n for n in OUTPUTS] + [Path("final_demo.html")]
        for path in outputs:
            (dest / path).unlink(missing_ok=True)
        for job in JOBS:
            subprocess.run([sys.executable, *job], cwd=dest, check=True)
        for path in outputs:
            if not compare(ROOT / path, dest / path):
                raise ValueError(f"Different output: {path}")
            print("OK", path)
        print("VERIFIED: five summary tables and offline dashboard")


if __name__ == "__main__":
    main()
