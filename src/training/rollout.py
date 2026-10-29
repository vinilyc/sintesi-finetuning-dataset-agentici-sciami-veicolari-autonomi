"""Closed-loop episodes driven by the learned model (or by the experts, for the baseline)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.dataset.generation import EpisodeSpec
from src.simulation.runner import DecisionController, EpisodeRunner
from src.simulation.scenarios import create_scenario, load_config

ROLLOUT_FILE = "rollout.json"


def run_rollouts(specs: list[EpisodeSpec], out_dir: Path, duration: float,
                 controller: DecisionController | None = None, label: str = "expert",
                 progress=print) -> list[dict[str, Any]]:
    """Run the episodes one after the other (one GPU); episodes already on disk are kept (resumable)."""
    out_dir = Path(out_dir)
    entries = []
    for i, spec in enumerate(specs, 1):
        marker = out_dir / spec.scenario / spec.episode_id / ROLLOUT_FILE
        if marker.exists():
            entries.append(json.loads(marker.read_text(encoding="utf-8")))
            continue
        config = load_config(spec.scenario)
        config.simulation.duration = duration
        scenario = create_scenario(config, spec.seed, spec.forced, spec.random_edge_cases)
        start = time.perf_counter()
        result = EpisodeRunner(scenario, out_dir, controller=controller).run()
        m = result.metadata.metrics
        entry = {
            **asdict(spec),
            "episode_id": spec.episode_id,
            "controller": label,
            "edge_cases": result.metadata.variant["edge_cases"],
            "n_decisions": result.metadata.n_decisions,
            "collisions_involving_agents": m["collisions_involving_agents"],
            "wall_time_s": round(time.perf_counter() - start, 1),
        }
        marker.write_text(json.dumps(entry, indent=2), encoding="utf-8")
        entries.append(entry)
        progress(f"[{i}/{len(specs)}] {spec.episode_id} ({spec.kind} {list(spec.forced)}) by {label}: "
                 f"{entry['n_decisions']} decisions, agent collisions {entry['collisions_involving_agents']}, "
                 f"{entry['wall_time_s']} s")
    return entries


def curriculum(scenarios: list[str], episodes: int, seed_start: int, nominal_share: float,
               failure_rates: dict[str, dict[str, float]], rng: random.Random, floor: float = 0.05) -> list[EpisodeSpec]:
    """Rollout plan of a round: some nominal episodes, the others force one edge case.

    The edge case is drawn with probability proportional to the failure rate of
    the model in that edge case (from the previous benchmark), plus a floor so
    that every edge case keeps being visited; with no history the draw is uniform.
    """
    specs = []
    for k, name in enumerate(scenarios):
        edge_cases = sorted(load_config(name).edge_cases)
        rates = failure_rates.get(name, {})
        weights = [rates.get(ec, 0.0) + floor for ec in edge_cases]
        for i in range(episodes):
            seed = seed_start + 1000 * k + i
            if rng.random() < nominal_share or not edge_cases:
                specs.append(EpisodeSpec(name, seed, "nominal"))
            else:
                specs.append(EpisodeSpec(name, seed, "isolated", (rng.choices(edge_cases, weights)[0],)))
    return specs
