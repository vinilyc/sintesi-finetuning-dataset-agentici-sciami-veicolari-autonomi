"""Large-scale generation of decision traces: episode planning and parallel execution.

The plan guarantees edge-case coverage instead of leaving it to chance: every
scenario gets nominal episodes (no edge case), isolated episodes (exactly one
edge case, for each of them) and randomly combined episodes (edge cases drawn
with the probabilities of the scenario YAML).
"""

from __future__ import annotations

import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.simulation import ports
from src.simulation.runner import EpisodeRunner
from src.simulation.scenarios import SCENARIOS, create_scenario, load_config

MANIFEST = "manifest.json"
GENERATION_FILE = "generation.json"


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScenarioPlan(_Config):
    episodes: int = Field(ge=1)
    seed_start: int = Field(ge=0)


class Coverage(_Config):
    nominal: int = Field(0, ge=0)
    isolated_per_edge_case: int = Field(0, ge=0)


class GenerationConfig(_Config):
    out: str = "data/raw"
    workers: int = Field(4, ge=1)
    duration: float | None = Field(None, gt=0)
    scenarios: dict[str, ScenarioPlan]
    coverage: Coverage = Coverage()


@dataclass(frozen=True)
class EpisodeSpec:
    scenario: str
    seed: int
    kind: str  # "nominal" | "isolated" | "random"
    forced: tuple[str, ...] = ()

    @property
    def random_edge_cases(self) -> bool:
        return self.kind == "random"

    @property
    def episode_id(self) -> str:
        return f"{self.scenario}_seed{self.seed:05d}"


def plan_episodes(config: GenerationConfig) -> list[EpisodeSpec]:
    """Deterministic list of episodes: nominal, then isolated edge cases, then random combinations."""
    specs: list[EpisodeSpec] = []
    for name, plan in config.scenarios.items():
        if name not in SCENARIOS:
            raise KeyError(f"unknown scenario {name!r}; available: {sorted(SCENARIOS)}")
        edge_cases = sorted(load_config(name).edge_cases)
        kinds: list[tuple[str, tuple[str, ...]]] = [("nominal", ())] * config.coverage.nominal
        for edge_case in edge_cases:
            kinds += [("isolated", (edge_case,))] * config.coverage.isolated_per_edge_case
        if len(kinds) > plan.episodes:
            raise ValueError(f"{name}: {len(kinds)} nominal/isolated episodes do not fit in {plan.episodes}")
        kinds += [("random", ())] * (plan.episodes - len(kinds))
        specs += [EpisodeSpec(name, plan.seed_start + i, kind, forced) for i, (kind, forced) in enumerate(kinds)]
    return specs


def run_episode(spec: EpisodeSpec, out_dir: str, duration: float | None = None) -> dict[str, Any]:
    """Run one episode (worker entry point, must stay importable at module level)."""
    start = time.perf_counter()
    config = load_config(spec.scenario)
    if duration is not None:
        config.simulation.duration = duration
    scenario = create_scenario(config, spec.seed, spec.forced, spec.random_edge_cases)
    result = EpisodeRunner(scenario, Path(out_dir)).run()
    m = result.metadata.metrics
    return {
        **asdict(spec),
        "episode_id": spec.episode_id,
        "edge_cases": result.metadata.variant["edge_cases"],
        "n_decisions": result.metadata.n_decisions,
        "n_agents": result.metadata.n_agents,
        "collisions_involving_agents": m["collisions_involving_agents"],
        "teleports": m["teleports"],
        "wall_time_s": round(time.perf_counter() - start, 2),
        "traces": str(result.trace_path.relative_to(out_dir)),
    }


def _done(spec: EpisodeSpec, out_dir: Path) -> dict[str, Any] | None:
    """Manifest entry of an episode already on disk with the same plan, else None (resumable runs)."""
    path = out_dir / spec.scenario / spec.episode_id / GENERATION_FILE
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8"))
    return entry if entry.get("kind") == spec.kind and tuple(entry.get("forced", ())) == spec.forced else None


def generate(config: GenerationConfig, out_dir: Path, workers: int | None = None,
             progress=print) -> dict[str, Any]:
    """Run the whole plan in parallel and write ``manifest.json``; returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = plan_episodes(config)
    entries: dict[str, dict[str, Any]] = {}
    todo = []
    for spec in specs:
        done = _done(spec, out_dir)
        if done is not None:
            entries[spec.episode_id] = done
        else:
            todo.append(spec)
    progress(f"{len(specs)} episodes planned, {len(entries)} already generated, {len(todo)} to run")
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers or config.workers, initializer=ports.worker_slot_initializer,
                             initargs=(multiprocessing.Value("i", 0),)) as pool:
        futures = {pool.submit(run_episode, s, str(out_dir), config.duration): s for s in todo}
        for i, future in enumerate(as_completed(futures), 1):
            entry = future.result()
            _write_entry(out_dir, entry)
            entries[entry["episode_id"]] = entry
            progress(f"[{i}/{len(todo)}] {entry['episode_id']} ({entry['kind']}): {entry['n_decisions']} decisions, "
                     f"edge cases {entry['edge_cases']}, {entry['wall_time_s']} s")
    ordered = [entries[s.episode_id] for s in specs]
    manifest = {
        "config": config.model_dump(mode="json"),
        "n_episodes": len(ordered),
        "n_decisions": sum(e["n_decisions"] for e in ordered),
        "episodes_per_kind": dict(Counter(f"{e['scenario']}/{e['kind']}" for e in ordered)),
        "wall_time_s": round(time.perf_counter() - start, 1),
        "episodes": ordered,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _write_entry(out_dir: Path, entry: dict[str, Any]) -> None:
    """Store the plan entry next to the traces so that the episode is recognised when resuming."""
    path = out_dir / entry["scenario"] / entry["episode_id"] / GENERATION_FILE
    path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
