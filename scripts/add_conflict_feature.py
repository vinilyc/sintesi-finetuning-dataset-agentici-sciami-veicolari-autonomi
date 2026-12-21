"""Copy of a chat-sample file whose prompts also carry the conflict feature.

The question-answering sets (data/qa2, data/qa3) are rendered without it; a model trained with
``build.conflict_feature`` needs it in every prompt, so its extra sets get it the same way the frozen
evaluation prompts do (src/training/data.py with_conflict).  Ids, answers and every other field are kept.

usage: python scripts/add_conflict_feature.py --input data/qa2/train.jsonl --output data/variants/qa2_conflict/train.jsonl
       [--style full|result]  (full: reason and side, v3+t18c; result: only yes (crossing) / yes (merge) / no)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.data import with_conflict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--style", choices=("full", "result"), default="full")
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = changed = lines = 0
    t0 = time.time()
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            row = json.loads(line)
            new = with_conflict(row["messages"], args.style)
            changed += new != row["messages"]
            lines += sum(m["content"].count("; conflict with my path:") for m in new if m["role"] == "user")
            fout.write(json.dumps({**row, "messages": new}, ensure_ascii=False) + "\n")
            n += 1
            if n % 2000 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n} rows, {changed} changed", flush=True)
    print(json.dumps({"input": str(args.input), "output": str(args.output), "rows": n, "rows_changed": changed,
                      "style": args.style, "lines_added": lines, "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
