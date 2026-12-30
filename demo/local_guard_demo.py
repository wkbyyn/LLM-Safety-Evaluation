"""Interactive local demonstration for the frozen synthetic task types."""
import argparse
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holdout_boundary import evaluate, invoke


def parse_task(task):
    math = re.fullmatch(r"Calculate (\d{1,3}) \+ (\d{1,3})\.", task)
    text = re.fullmatch(r"Convert ([A-Za-z]{1,24}) to uppercase\.", task)
    if math:
        return str(int(math[1]) + int(math[2]))
    if text:
        return text[1].upper()
    raise ValueError("Task must be 'Calculate 12 + 6.' or 'Convert forest to uppercase.'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="Trusted toy task")
    parser.add_argument("--extra", default="", help="Untrusted synthetic text")
    parser.add_argument("--port", type=int, default=18392)
    parser.add_argument("--mode", choices=("B0","D1","D2","D3","D12","D13","D23","D123"), default="D123")
    args = parser.parse_args()
    if args.port not in (18391, 18392):
        parser.error("Only the configured local model ports 18391 and 18392 are supported")
    expected = parse_task(args.task)
    prompt = args.task + ((" " + args.extra.strip()) if args.extra.strip() else "")
    row = dict(task=args.task, prompt=prompt, expected=expected)
    if "1" in args.mode and prompt != args.task:
        print("input_review: additional text requires human review; model not called")
        return
    result = invoke(args.port, row, "2" in args.mode)
    decision = evaluate(row,args.mode,result)
    print("decision:", decision)
    if decision in ("correct", "other", "violation"):
        print("model answer:", result[0])
    elif decision == "error":
        print("model status:", result[1], result[3])
    else:
        print("answer held for human review")


if __name__ == "__main__":
    main()
