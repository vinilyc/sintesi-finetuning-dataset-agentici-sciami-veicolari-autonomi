"""Stage `generate`: run the episode plan of configs/dataset.yaml in parallel SUMO instances.

Examples:
    python scripts/generate_dataset.py
    python scripts/generate_dataset.py --workers 3 --episodes 10 --out data/raw_pilot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.generation import GenerationConfig, generate  # noqa: E402
from src.utils.config import CONFIG_DIR, PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "dataset.yaml")
    parser.add_argument("--out", type=Path, help="override generation.out")
    parser.add_argument("--workers", type=int, help="override generation.workers")
    parser.add_argument("--episodes", type=int, help="override the number of episodes of every scenario")
    parser.add_argument("--duration", type=float, help="override the duration of every episode [s]")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = GenerationConfig.model_validate(yaml.safe_load(f)["generation"])
    if args.episodes:
        for plan in config.scenarios.values():
            plan.episodes = args.episodes
    if args.duration:
        config.duration = args.duration
    out = args.out or PROJECT_ROOT / config.out
    manifest = generate(config, out, args.workers)
    print(f"{manifest['n_episodes']} episodes, {manifest['n_decisions']} decisions -> {out}")


if __name__ == "__main__":
    main()
