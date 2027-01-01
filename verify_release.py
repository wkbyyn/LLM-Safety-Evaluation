"""Rebuild public summaries in an isolated copy; never start a model or use an API."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
JOBS = [
    ("aggregate_checks.py",), ("judge_votes.py", "--replay"), ("catalog_summary.py",),
    ("paired_metrics.py",), ("fixture_matrix.py",), ("catalog_complete.py",), ("catalog_order.py",),
    ("defensive_recheck.py",), ("evidence_audit.py",), ("archived_pairs.py",),
    ("direct_audit.py",), ("pilot_recheck.py",), ("catalog_display.py",), ("final_demo.py",)
]
OUTPUTS = ("digits_metrics.csv","context_summary.csv","context_nested.csv",
           "judge_vote_summary.csv","boundary_replay.csv","catalog_summary.csv",
           "catalog_rules.csv","catalog_recovery.csv","jbb_external_summary.csv",
           "safedial_external_summary.csv", "catalog_full_summary.csv", "catalog_full_topics.csv",
           "catalog_full_changes.csv", "catalog_order_summary.csv", "fixture_matrix.csv",
           "recheck_choices.csv", "recheck_summary.csv", "asr_evidence.csv",
           "paired_external_results.csv", "direct_outcomes.csv", "direct_agreement.csv",
           "direct_feedback.csv", "pilot_comparison.csv", "pilot_policy.csv",
           "pilot_policy_distribution.csv", "feedback_delta.csv")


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
        (dest / "models").mkdir()
        for name in ("__init__.py", "stage02_mock.py"):
            shutil.copyfile(ROOT / "models" / name, dest / "models" / name)
        for folder in ("defense", "results/tables", "datasets/dev"):
            shutil.copytree(ROOT / folder, dest / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.log", "*.json"))
        outputs = [Path("results/tables") / n for n in OUTPUTS] + [
            Path("results/figures/catalog_choices.svg"),Path("final_demo.html")]
        for path in outputs:
            (dest / path).unlink(missing_ok=True)
        for job in JOBS:
            subprocess.run([sys.executable, *job], cwd=dest, check=True)
        for path in outputs:
            if not compare(ROOT / path, dest / path):
                raise ValueError(f"Different output: {path}")
            print("OK", path)
        print("VERIFIED:",len(OUTPUTS),"summary tables, SVG chart and offline dashboard")


if __name__ == "__main__":
    main()
