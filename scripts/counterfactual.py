"""Counterfactual evaluation of the states visited in closed-loop rollouts (CPU only).

Example: python scripts/counterfactual.py runs/self_improve_lane_merge/round_05/dagger_rollouts \\
    --out runs/counterfactual/round_05.jsonl --config configs/training_lane_merge.yaml --workers 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.config import load_training_config  # noqa: E402
from src.training.counterfactual import run, summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", type=Path, help="directory with the rollout episodes")
    parser.add_argument("--out", type=Path, required=True, help="results (JSONL, resumable)")
    parser.add_argument("--config", type=Path, default=Path("configs/training_lane_merge.yaml"))
    parser.add_argument("--workers", type=int, help="episodes in parallel (default: from the config)")
    parser.add_argument("--max-states", type=int, help="states per episode (default: from the config)")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    cf = cfg.loop.counterfactual
    update = {k: v for k, v in {"workers": args.workers, "max_states_per_episode": args.max_states}.items() if v}
    cf = cf.model_copy(update=update)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    entries = run(args.rollouts, args.out, cf, cfg.model.format, cfg.inference.shield,
                  cfg.loop.selection.speed_tolerance, seed=0)
    print(json.dumps(summary(entries), indent=2))


if __name__ == "__main__":
    main()
