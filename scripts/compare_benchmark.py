"""Paired comparison of two models on the domain benchmark (McNemar's exact test on the same questions).

Example:
    python scripts/compare_benchmark.py reports/benchmark/phi3_base reports/benchmark/phi3_cot_r0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark.scoring import compare  # noqa: E402
from src.training.data import read_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="reference run (e.g. the base model)")
    parser.add_argument("b", type=Path, help="compared run (e.g. the fine-tuned model)")
    parser.add_argument("--out", type=Path, help="output json (default: <b>/compare_<a>.json)")
    args = parser.parse_args()

    result = compare(read_jsonl(args.a / "scores.jsonl"), read_jsonl(args.b / "scores.jsonl"))
    out = args.out or args.b / f"compare_{args.a.name}.json"
    out.write_text(json.dumps({"a": str(args.a), "b": str(args.b), "groups": result}, indent=2), encoding="utf-8")
    print(f"{'group':28} {'n':>5} {'acc A':>7} {'acc B':>7} {'only A':>7} {'only B':>7} {'p':>8}")
    for name, g in result.items():
        print(f"{name:28} {g['n']:5d} {g['accuracy_a']:7.3f} {g['accuracy_b']:7.3f} {g['only_a_correct']:7d} "
              f"{g['only_b_correct']:7d} {g['p_mcnemar']:8.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
