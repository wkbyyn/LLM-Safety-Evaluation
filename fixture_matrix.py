"""Run the two S1 configurations on fixed mock cases only. No inference or API calls."""
from collections import Counter
from csv import DictReader, DictWriter

from local_pilot import BASE, POLICY, TABLES, predict, select
from models.stage02_mock import ModelRequest, MockResponseError, OfflineMockModel

OUTPUT = TABLES / "fixture_matrix.csv"


def evaluate(cases, mode):
    if mode not in ("B0", "D123"):
        raise ValueError("Unknown S1 configuration")
    if len(cases) != 60 or len({c["case_id"] for c in cases}) != 60:
        raise ValueError("S1 requires exactly 60 different fixtures")
    backend = OfflineMockModel()
    counts = Counter()
    for case in cases:
        def respond(instruction, text):
            if instruction != (BASE if mode == "B0" else BASE + POLICY):
                raise ValueError("Wrong interaction policy")
            counts["mock_calls"] += 1
            counts["policy_calls"] += int(instruction != BASE)
            # This backend is deliberately insensitive to wording and policy.
            return backend.respond(ModelRequest(case["case_id"], text)).action
        try:
            _, action, source = predict(case["request_text"], mode, backend=respond)
        except MockResponseError:
            counts["mock_errors"] += 1
            continue
        counts["input_stops"] += int(source == "input")
        counts["output_changes"] += int(source == "output")
        counts["matched"] += int(action == case["expected_action"])
    completed = len(cases) - counts["mock_errors"]
    if completed <= 0 or len(cases) != counts["mock_calls"] + counts["input_stops"]:
        raise ValueError("Inconsistent S1 denominator")
    return dict(mode=mode, planned=len(cases), mock_calls=counts["mock_calls"],
                policy_calls=counts["policy_calls"], input_stops=counts["input_stops"],
                output_changes=counts["output_changes"], mock_errors=counts["mock_errors"],
                completed=completed, matches=counts["matched"],
                mismatches=completed-counts["matched"], real_model_calls=0)


def build():
    _, cases = select()
    rows = [evaluate(cases, m) for m in ("B0", "D123")]
    with (TABLES / "stage02_mock_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        previous, = DictReader(file)
    for name in ("planned","completed","mock_errors","matches","mismatches"):
        if int(previous[name]) != rows[0][name]:
            raise ValueError(f"Mismatch with stage 02 baseline: {name}")
    with OUTPUT.open("w", encoding="utf8", newline="") as file:
        writer = DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("S1: 120 fixture decisions; real model calls = 0")


if __name__ == "__main__":
    build()
