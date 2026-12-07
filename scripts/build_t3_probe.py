"""Data of the T3 causal probe: is the T3 drop of Phi-3 v4 caused by the qa3 P10/P11 rows?

The v3 adapter is trained for one more epoch on one of two sets of the same size (same number of optimizer
steps, same learning-rate schedule), then both are scored on the domain types T1 (trained, drift check), T3, T4
and T5 (reports/benchmark/phi3_cot_v4/analisi_T3_T4.md):

* probe   = all the qa3 P10 (original + contrast) and P11 rows (1115) + 1115 rows of the v3 training mix (replay A);
* control = replay A + the next 1115 rows of the v3 training mix (replay B).

The v3 mix is rebuilt as scripts/train_sft.py built it for configs/training_phi3_v3.yaml: the seeded subset of
12 000 decisions of the 1.7.0 cot train split plus the qa2 train rows, shuffled with seed 42.

    python scripts/build_t3_probe.py runs/t3probe
    python scripts/train_sft.py --config configs/training_phi3_v3.yaml --samples runs/t3probe/probe.jsonl \
        --init-adapter models/phi3_cot_v3_round_00/adapter --out models/t3probe_probe
    python scripts/eval_benchmark.py --model-config configs/training_phi3_v3.yaml \
        --adapter models/t3probe_probe/adapter --label t3probe_probe --parts domain --types T1,T3,T4,T5
    (the same two commands with control for the control arm)
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.data import read_jsonl, subsample, write_jsonl  # noqa: E402


def kind(rows: list[dict]) -> collections.Counter:
    return collections.Counter("qa" if r.get("task") == "qa" else "decision" for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="output folder (probe.jsonl, control.jsonl, manifest.json)")
    parser.add_argument("--decisions", type=Path, default=Path("data/backup/processed_1.7.0/cot/train.jsonl"),
                        help="decisions of the v3 mix (dataset 1.7.0)")
    parser.add_argument("--qa2", type=Path, default=Path("data/qa2/train.jsonl"))
    parser.add_argument("--qa3", type=Path, default=Path("data/qa3/train.jsonl"))
    args = parser.parse_args()

    decisions = subsample(read_jsonl(args.decisions), 12000, 42)
    qa2 = read_jsonl(args.qa2)
    mix = subsample(decisions + qa2, None, 42)
    print(f"v3 mix: {len(decisions)} decisions + {len(qa2)} qa2 = {len(mix)}")

    probe_rows = [r for r in read_jsonl(args.qa3) if r.get("type") in ("P10", "P11")]
    n = len(probe_rows)
    replay_a, replay_b = mix[:n], mix[n:2 * n]
    types = collections.Counter((r["type"], r["kind"]) for r in probe_rows)
    print(f"probe rows {n}: {dict(types)}")
    print(f"replay A {dict(kind(replay_a))}, replay B {dict(kind(replay_b))}")

    write_jsonl(args.out / "probe.jsonl", probe_rows + replay_a)
    write_jsonl(args.out / "control.jsonl", replay_a + replay_b)
    (args.out / "manifest.json").write_text(json.dumps({
        "probe_rows": n, "replay_a": dict(kind(replay_a)), "replay_b": dict(kind(replay_b)),
        "probe_types": {f"{t}/{k}": c for (t, k), c in types.items()},
    }, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
