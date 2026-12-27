"""Closed-loop episodes driven by the learned model (or by the experts, for the baseline)."""

from __future__ import annotations

import json
import multiprocessing
import random
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.dataset.generation import EpisodeSpec
from src.simulation import ports
from src.simulation.runner import DecisionController, EpisodeRunner
from src.simulation.scenarios import create_scenario, load_config
from src.training.config import InferenceSettings

ROLLOUT_FILE = "rollout.json"

MakeController = Callable[[], DecisionController]


@dataclass(frozen=True)
class ModelController:
    """Picklable recipe of the learned controller: every worker process loads its own copy of the model."""

    base: str
    adapter: str | None  # None: the base model alone
    inference: InferenceSettings
    fmt: str
    conflict: bool | str = False  # model.conflict_feature
    v2v_cap: int | None = None  # model.v2v_cap
    leader_moving: bool = False  # model.leader_moving

    def __call__(self) -> DecisionController:
        from src.training.controller import LearnedController
        from src.training.inference import DecisionModel

        model = DecisionModel(self.base, self.adapter, self.inference)
        return LearnedController(model.complete, self.fmt, self.inference.shield, self.conflict, self.v2v_cap,
                                 self.leader_moving)


def run_rollouts(specs: list[EpisodeSpec], out_dir: Path, duration: float,
                 make_controller: MakeController | None = None, label: str = "expert",
                 progress=print, workers: int = 1,
                 stop_at: dict[str, dict[str, float]] | None = None) -> list[dict[str, Any]]:
    """Run the episodes in ``workers`` processes; episodes already on disk are kept (resumable).

    ``stop_at``: episode id -> {KPI: limit}, the stop rule of :class:`src.simulation.runner.Episode`
    (a stopped episode is kept on disk like a finished one).

    Every worker builds its controller once (``None``: expert policies) and runs one
    episode at a time with its own SUMO, so an episode does not depend on how many run
    alongside it.  The GPU memory of the models belongs to the workers and is released
    when they exit, before the fine-tuning of the round.
    """
    out_dir = Path(out_dir)
    entries: dict[str, dict[str, Any]] = {}
    todo = []
    for spec in specs:
        marker = out_dir / spec.scenario / spec.episode_id / ROLLOUT_FILE
        if marker.exists():
            entries[spec.episode_id] = json.loads(marker.read_text(encoding="utf-8"))
        else:
            todo.append(spec)
    if todo:
        context = multiprocessing.get_context("spawn")  # CUDA cannot be shared with forked children
        with ProcessPoolExecutor(min(workers, len(todo)), mp_context=context, initializer=_init_worker,
                                 initargs=(make_controller, context.Value("i", 0))) as pool:
            futures = {pool.submit(_run_episode, spec, out_dir, duration, label,
                                   (stop_at or {}).get(spec.episode_id)): spec for spec in todo}
            try:
                for future in as_completed(futures):
                    spec, entry = futures[future], future.result()
                    entries[spec.episode_id] = entry
                    stopped = entry.get("stopped")
                    note = (f", STOPPED at sim {stopped['sim_time_s']} s ({stopped['kpi']} {stopped['value']} > "
                            f"{stopped['limit']})") if stopped else ""
                    progress(f"[{len(entries)}/{len(specs)}] {spec.episode_id} ({spec.kind} {list(spec.forced)}) "
                             f"by {label}: {entry['n_decisions']} decisions, agent collisions "
                             f"{entry['collisions_involving_agents']}, {entry['wall_time_s']} s{note}")
            except BaseException:
                pool.shutdown(cancel_futures=True)  # finished episodes are on disk: the next run resumes
                raise
    return [entries[spec.episode_id] for spec in specs]


_controller: DecisionController | None = None
PROGRESS_EVERY = 300.0  # s of wall clock between two progress lines of an episode (a learned one can take hours)


def _init_worker(make_controller: MakeController | None, port_slots) -> None:
    global _controller
    ports.worker_slot_initializer(port_slots)
    _controller = make_controller() if make_controller is not None else None


def _run_episode(spec: EpisodeSpec, out_dir: Path, duration: float, label: str,
                 stop_at: dict[str, float] | None = None) -> dict[str, Any]:
    config = load_config(spec.scenario)
    config.simulation.duration = duration
    scenario = create_scenario(config, spec.seed, spec.forced, spec.random_edge_cases)
    start = time.perf_counter()
    result = EpisodeRunner(scenario, out_dir, controller=_controller, until_finished=True,
                           progress_every=PROGRESS_EVERY, stop_at=stop_at).run()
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
    if m.get("stopped"):
        entry["stopped"] = m["stopped"]
    (out_dir / spec.scenario / spec.episode_id / ROLLOUT_FILE).write_text(json.dumps(entry, indent=2),
                                                                          encoding="utf-8")
    return entry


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
