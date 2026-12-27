"""Copy of a chat-sample file whose intersection prompts also say whether the vehicle ahead is moving.

One fixed line under the sensors, ``Vehicle ahead (<id>) moving: yes|no`` or ``Vehicle ahead: none``
(src/dataset/formats.py leader_line).  The user messages are rewritten from their text the same way the frozen
evaluation prompts are (src/training/data.py with_view, formats.add_leader_line): the result equals a build with
``build.leader_moving``.  Ids, assistant messages, meta and every other field are kept; lane merge and convoy prompts
are unchanged.

usage: python scripts/add_leader_line.py --input data/variants/processed_1.8.0_bal17_conflict/cot/train.jsonl
       --output data/variants/processed_1.8.0_bal17_conflict_leader/cot/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.data import with_view  # noqa: E402

_LINE = re.compile(r"^Vehicle ahead(?: \(\S+\) moving)?: (yes|no|none)$", re.M)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = changed = 0
    values: Counter = Counter()
    t0 = time.time()
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            new = with_view(row["messages"], leader_moving=True)
            if new != row["messages"]:
                changed += 1
                values.update(v for m in new if m["role"] == "user" for v in _LINE.findall(m["content"]))
            fout.write(json.dumps({**row, "messages": new}, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n} rows, {changed} changed", flush=True)
    print(json.dumps({"input": str(args.input), "output": str(args.output), "rows": n, "rows_changed": changed,
                      "vehicle_ahead_moving": dict(sorted(values.items())), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
