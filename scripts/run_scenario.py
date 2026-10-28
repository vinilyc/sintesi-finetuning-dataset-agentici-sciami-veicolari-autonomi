"""Run one or more episodes of a swarm scenario and write the decision traces.

Examples:
    python scripts/run_scenario.py lane_merge --episodes 5
    python scripts/run_scenario.py adaptive_convoy --seed 3 --edge-case cut_in --gui
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulation.runner import EpisodeRunner  # noqa: E402
from src.simulation.scenarios import SCENARIOS, create_scenario, load_config  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", help=f"one of {sorted(SCENARIOS)} or a path to a YAML config")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    parser.add_argument("--edge-case", action="append", default=[], help="force an edge case (repeatable)")
    parser.add_argument("--duration", type=float, help="override simulation duration [s]")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--gui", action="store_true", help="run with sumo-gui")
    args = parser.parse_args()

    config = load_config(args.scenario)
    if args.duration:
        config.simulation.duration = args.duration
    for seed in range(args.seed, args.seed + args.episodes):
        scenario = create_scenario(config, seed, tuple(args.edge_case))
        result = EpisodeRunner(scenario, args.out, gui=args.gui).run()
        m = result.metadata.metrics
        print(
            f"{result.metadata.episode_id}: {m['n_decisions']} decisions, {m['n_agents']} agents, "
            f"collisions={m['collisions']}, teleports={m['teleports']}, "
            f"edge_cases={scenario.variant['edge_cases']}\n  scenario metrics: {m['scenario']}\n"
            f"  -> {result.trace_path}"
        )


if __name__ == "__main__":
    main()
