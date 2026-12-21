"""Copy of a chat-sample file whose intersection prompts carry the V2V cap.

At the intersection at most ``--cap`` crossing claims stay in full in the prompt, the others go into one summary
line (src/dataset/formats.py v2v_view).  The user messages are rewritten from their text the same way the frozen
evaluation prompts are (src/training/data.py with_view, formats.cap_v2v_text): the result equals a build with
``build.v2v_cap``.  Ids, assistant messages, meta and every other field are kept byte for byte; lane merge and
convoy prompts are unchanged.

The summary also counts the rows whose question or answer (text after the observation: the question of a QA
sample, the reasoning of a decision) names a vehicle whose crossing claim was printed in full and no longer is, and
that the new observation names nowhere else (sensors, other messages): ``named_in_summary`` (now only in the
summary line) and ``named_gone`` (no longer printed at all: stale, cleared, malformed or older claims, removed by
rule 1).  Those rows are capped like the others: the numbers say how many questions would have to be regenerated
(scripts/build_qa.py with ``v2v_cap``) to be fully consistent.

usage: python scripts/apply_v2v_cap.py --input data/variants/processed_1.8.0_bal17_conflict/cot/train.jsonl
       --output data/variants/processed_1.8.0_bal17_conflict_cap15/cot/train.jsonl --cap 15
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

from src.dataset.formats import V2V_SUMMARY_HEAD  # noqa: E402
from src.training.data import with_view  # noqa: E402

_CLAIM_SENDER = re.compile(r"^- (?:received [\d.]+ s ago: )?\[[^\]]+\] (\S+) -> \S+: \w+/crossing"
                           r"(?: in reply to \S+)? \{", re.M)
_VEHICLE_ID = re.compile(r"\b(?:(?:ag|bg)_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*|veh_\d+)\b")
_SUMMARY_PREFIX = V2V_SUMMARY_HEAD.split("(")[0]


def _named_lost(old: list[dict[str, str]], new: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    """Vehicles named after the observation whose full claim line is gone: (now only in the summary line, claim no
    longer shown at all).  A vehicle still in Sensors counts as lost: its origin and announced ETA are only in the claim."""
    user_old = next((m["content"] for m in old if m["role"] == "user"), "")
    user_new = next((m["content"] for m in new if m["role"] == "user"), "")
    head_old, _, tail = user_old.partition("\n\n")
    head_new = user_new.partition("\n\n")[0]
    named = set(_VEHICLE_ID.findall(tail + "\n" + "\n".join(m["content"] for m in old if m["role"] == "assistant")))
    lost = (named & set(_CLAIM_SENDER.findall(head_old))) - set(_CLAIM_SENDER.findall(head_new))
    lines = head_new.split("\n")
    summary = "\n".join(s for s in lines if s.startswith(_SUMMARY_PREFIX))
    in_summary = {v for v in lost if re.search(rf"(?:: |; ){re.escape(v)} \(", summary)}
    return in_summary, lost - in_summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cap", type=int, required=True, help="crossing claims in full in an intersection prompt")
    ap.add_argument("--summary", type=Path, help="also write the summary (JSON) to this file")
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("--output must differ from --input")
    if args.cap < 0:
        raise SystemExit("--cap must be >= 0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.input, "rb") as f:
        total = sum(1 for line in f if line.strip())
    n = changed = with_summary = omitted = 0
    named: Counter = Counter()
    t0 = time.time()
    with open(args.input, encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            new = with_view(row["messages"], False, args.cap)
            if new != row["messages"]:
                changed += 1
                lines = [s for m in new if m["role"] == "user" for s in m["content"].split("\n")
                         if s.startswith(_SUMMARY_PREFIX)]
                if lines:
                    with_summary += 1
                    omitted += sum(int(re.match(r".*?\((\d+) more than", s).group(1)) for s in lines)
                in_summary, gone = _named_lost(row["messages"], new)
                kind = row.get("type") or row.get("task") or "decision"  # question type, else decision
                named[f"{kind}_named_in_summary"] += bool(in_summary)
                named[f"{kind}_named_gone"] += bool(gone)
            fout.write(json.dumps({**row, "messages": new}, ensure_ascii=False) + "\n")
            n += 1
            if n % 5000 == 0 or n == total:
                el = time.time() - t0
                eta = el / n * (total - n)
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{total} rows, {changed} changed, {with_summary} with summary "
                      f"line, ETA {eta:.0f} s", flush=True)
    summary = {"input": str(args.input), "output": str(args.output), "cap": args.cap, "rows": n,
               "rows_changed": changed, "rows_with_summary": with_summary, "claims_in_summary": omitted,
               "rows_naming_a_hidden_vehicle": dict(sorted((k, v) for k, v in named.items() if v)),
               "seconds": round(time.time() - t0, 1)}
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
