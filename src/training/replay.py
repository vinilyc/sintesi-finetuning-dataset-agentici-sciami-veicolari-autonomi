"""Replay of a recorded episode: the same episode again, without the model, at the pace of the viewer.

A closed-loop episode is slow to watch live (the model takes seconds per decision), but it is
deterministic: the scenario follows from the seed and the recorded variant, the expert policies and
SUMO from the scenario, and the executed actions are in ``learner.jsonl``.  :func:`replay` rebuilds the
scenario from ``metadata.json``, feeds the recorded actions back with
:class:`~src.training.controller.ReplayController` and paces the simulation on the wall clock, so it
can be shown in sumo-gui or in CARLA (co-simulation) in real time or at any speed.  An episode of the
experts (no ``learner.jsonl``) is replayed by the experts themselves.

:func:`compare` checks that the replay is the recorded episode: same decision records, line by line.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.simulation.runner import Episode, EpisodeResult
from src.simulation.scenarios import ScenarioConfig, create_scenario
from src.simulation.scenarios.base import Scenario
from src.simulation.sumo_env import CoSimulation
from src.training.controller import LEARNER_FILE, ReplayController, read_learner

METADATA_FILE = "metadata.json"
TRACES_FILE = "traces.jsonl"


@dataclass
class Recording:
    """A recorded episode: its directory, metadata and, for a model episode, the executed decisions."""

    episode_dir: Path
    metadata: dict[str, Any]
    learner: list | None  # LearnerStep list; None: episode of the expert policies

    @classmethod
    def load(cls, episode_dir: Path) -> Recording:
        episode_dir = Path(episode_dir)
        meta_path = episode_dir / METADATA_FILE
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found: not an episode directory")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        learner_path = episode_dir / LEARNER_FILE
        return cls(episode_dir, metadata, read_learner(learner_path) if learner_path.exists() else None)

    @property
    def episode_id(self) -> str:
        return self.metadata["episode_id"]

    @property
    def driver(self) -> str:
        return "model" if self.learner is not None else "experts"

    def scenario(self, duration: float | None = None) -> Scenario:
        """The scenario of the episode: recorded config and seed, the recorded edge cases forced.

        The random draws of the edge cases happen whether or not they are random
        (``Scenario.__init__``), so forcing the recorded ones gives back the same variant.
        """
        config = ScenarioConfig.model_validate(self.metadata["config"])
        if duration is not None:
            config.simulation.duration = duration
        variant = self.metadata["variant"]
        scenario = create_scenario(config, self.metadata["seed"], tuple(variant["edge_cases"]),
                                   random_edge_cases=False)
        # compared as JSON, as it was recorded (tuples in the variant, e.g. the convoy's speed schedule, become lists)
        if json.loads(json.dumps(scenario.variant)) != variant:
            raise ValueError(f"the scenario of {self.episode_id} no longer gives the recorded variant "
                             f"(recorded {variant}, now {scenario.variant}): the scenario code changed")
        return scenario


@dataclass
class ReplayResult:
    result: EpisodeResult
    recording: Recording
    wall_time_s: float
    check: dict[str, Any] = field(default_factory=dict)


def replay(episode_dir: Path, out_dir: Path, *, gui: bool = False, cosim: CoSimulation | None = None,
           speed: float = 1.0, start_time: float = 0.0, until_finished: bool = True,
           progress=print) -> ReplayResult:
    """Run the recorded episode again into ``out_dir`` (``<out_dir>/<scenario>/<episode_id>/``).

    ``speed``: simulated seconds per wall-clock second (1 = real time); 0 runs as fast as possible.
    ``start_time``: simulated seconds run as fast as possible before the pacing starts (to jump to a scene).
    ``until_finished`` as in the closed-loop rollouts and in ``run_learned.py``, which both stop the episode
    when the scenario task is complete.
    """
    rec = Recording.load(episode_dir)
    scenario = rec.scenario()
    target = Path(out_dir) / scenario.name / rec.episode_id
    if target.resolve() == rec.episode_dir.resolve():
        raise ValueError(f"the replay would overwrite the recording {rec.episode_dir}: choose another --out")
    controller = ReplayController(rec.learner) if rec.learner is not None else None
    stopped = rec.metadata["metrics"].get("stopped")  # ended by the stop rule: stop the replay at the same instant
    stop_at = {stopped["kpi"]: stopped["limit"]} if stopped else None
    ep = Episode(scenario, out_dir, gui=gui, controller=controller, cosim=cosim, until_finished=until_finished,
                 stop_at=stop_at)
    step_length = ep.sim.step_length
    progress(f"replaying {rec.episode_id} ({rec.driver}, {rec.metadata['n_decisions']} decisions, "
             f"edge cases {rec.metadata['variant']['edge_cases']}) at {f'{speed}x' if speed else 'max speed'}")
    if start_time > 0:
        progress(f"fast forward to {start_time} s")
    ep.start()
    start = time.perf_counter()
    paced_from: tuple[float, int] | None = None  # (wall clock, step) where the pacing starts
    try:
        while ep.advance():
            if speed <= 0 or ep.step * step_length < start_time:
                continue
            if paced_from is None:
                paced_from = (time.perf_counter(), ep.step)
            lag = paced_from[0] + (ep.step - paced_from[1]) * step_length / speed - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
    except BaseException:
        ep.close()
        raise
    result = ep.finish()
    out = ReplayResult(result, rec, round(time.perf_counter() - start, 1))
    out.check = compare(rec.episode_dir, result.trace_path.parent)
    if controller is not None and not controller.complete_replay:
        out.check["identical"] = False
        out.check["note"] = (f"episode ended after {controller._next} of {len(rec.learner)} recorded decisions "
                             f"(was it recorded with until_finished={not until_finished}?)")
    return out


def _records(episode_dir: Path) -> list[dict[str, Any]]:
    with open(Path(episode_dir) / TRACES_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compare(recorded_dir: Path, replayed_dir: Path) -> dict[str, Any]:
    """Is the replay the recorded episode?  Same decisions, perceptions, actions, outcomes and metrics.

    The text of the expert reasoning is compared apart: it does not drive the vehicles, and it changes
    when the rationale templates are rewritten (dataset 1.7.0) after an episode was recorded.
    """
    a, b = _records(recorded_dir), _records(replayed_dir)
    behaviour = [{k: v for k, v in r.items() if k != "reasoning"} for r in a], \
                [{k: v for k, v in r.items() if k != "reasoning"} for r in b]
    first = next((i for i, (x, y) in enumerate(zip(*behaviour)) if x != y), None)
    if first is None and len(a) != len(b):
        first = min(len(a), len(b))
    ma = json.loads((Path(recorded_dir) / METADATA_FILE).read_text(encoding="utf-8"))["metrics"]
    mb = json.loads((Path(replayed_dir) / METADATA_FILE).read_text(encoding="utf-8"))["metrics"]
    return {
        "identical": first is None and ma == mb,
        "decisions": [len(a), len(b)],
        "first_difference": first,  # index of the first decision record that differs, None if none
        "metrics_equal": ma == mb,
        "reasoning_text_equal": [r.get("reasoning") for r in a] == [r.get("reasoning") for r in b],
    }
