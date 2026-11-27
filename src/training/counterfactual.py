"""Counterfactual relabeling: decision labels better than the expert's, found in simulation.

The expert labels say what the rule-based policy would do; a model trained on them can at
best match the expert.  Here a visited state is evaluated by simulating its alternatives:

1. the episode is replayed exactly up to the decision instant (same seed, same executed
   actions: the model answers logged in the rollout), then **forked** once per candidate
   (:meth:`Episode.fork`: a SUMO instance started from the saved state, RNGs included);
2. in each fork the agent executes the candidate for ``hold`` decisions, then every agent
   follows the expert policies for ``horizon`` seconds (one-step lookahead with the expert as
   base policy, as in the *rollout algorithm* of approximate policy iteration);
3. the cost of a candidate is the time loss of all the vehicles over the horizon (the
   ``time_loss_s`` KPI); a candidate is discarded if the fork has a collision, a teleport or a
   failed merge, or is less safe than the expert's option: more decisions at critical risk or with
   emergency braking, or more hard braking (any vehicle decelerating above ``HARD_BRAKING``);
4. the state is **relabeled** when the best candidate improves on the expert's option by more
   than a margin; the new label keeps the expert's messages (the protocol is unchanged).

With the same actions a fork reproduces the episode bit for bit, so the candidates differ
only by the decision under test (common random numbers).
"""

from __future__ import annotations

import json
import multiprocessing
import random
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.agents.base import VehicleAgent
from src.agents.policies.common import SPEED_BAND
from src.agents.schema import (
    LANE_CHANGE_OF,
    Action,
    DecisionStep,
    Maneuver,
    Option,
    RiskLevel,
)
from src.dataset.formats import decision_payload
from src.simulation import ports
from src.simulation.runner import Episode
from src.simulation.sumo_env import IMMEDIATE_MANEUVERS
from src.simulation.scenarios import create_scenario, load_config
from src.training.config import CounterfactualSettings
from src.training.controller import LEARNER_FILE, LearnedController, read_learner
from src.training.evaluation import compare, episode_paths
from src.training.rollout import ROLLOUT_FILE

RESULTS_FILE = "counterfactual.jsonl"
LONGITUDINAL = frozenset({Maneuver.ACCELERATE, Maneuver.DECELERATE, Maneuver.MAINTAIN_SPEED})
SPEED_VARIANT_MANEUVERS = LONGITUDINAL | {Maneuver.OPEN_GAP, Maneuver.FOLLOW}


# -- candidates --------------------------------------------------------------- #

@dataclass(frozen=True)
class Candidate:
    maneuver: Maneuver
    target_speed: float | None
    source: str  # expert | option | model | speed

    @property
    def key(self) -> tuple:
        """What SUMO executes (see ``SumoEnv.apply``): candidates with the same key are the same branch."""
        return (LANE_CHANGE_OF.get(self.maneuver, 0), None if self.target_speed is None else round(self.target_speed, 1),
                self.maneuver in IMMEDIATE_MANEUVERS, self.maneuver == Maneuver.EMERGENCY_BRAKE)

    def action(self, messages) -> Action:
        return Action(maneuver=self.maneuver, target_speed=self.target_speed,
                      lane_change=LANE_CHANGE_OF.get(self.maneuver, 0), messages=messages)


def _longitudinal(target: float, v: float) -> Maneuver:
    if target > v + SPEED_BAND:
        return Maneuver.ACCELERATE
    if target < v - SPEED_BAND:
        return Maneuver.DECELERATE
    return Maneuver.MAINTAIN_SPEED


def candidates(record: DecisionStep, model: dict[str, Any] | None, cfg: CounterfactualSettings) -> list[Candidate]:
    """Alternatives to the expert decision: its own feasible options, the model's decision and
    speed variants of the expert's choice.  The expert's choice comes first."""
    expert = Candidate(record.action.maneuver, record.action.target_speed, "expert")
    out = {expert.key: expert}

    def add(c: Candidate) -> None:
        if c.maneuver == Maneuver.EMERGENCY_BRAKE and expert.maneuver != Maneuver.EMERGENCY_BRAKE:
            return  # never proposed as an improvement
        out.setdefault(c.key, c)

    for o in record.reasoning.options:
        if o.feasible:
            add(Candidate(o.maneuver, o.target_speed, "option"))
    if model is not None:
        try:
            speed = model.get("target_speed")
            add(Candidate(Maneuver(model["maneuver"]), None if speed is None else max(0.0, float(speed)), "model"))
        except (KeyError, ValueError, TypeError):
            pass
    if expert.target_speed is not None and expert.maneuver in SPEED_VARIANT_MANEUVERS:
        v = record.perception.ego.speed
        cap = record.perception.road.speed_limit * 1.1
        for d in cfg.speed_deltas:
            target = round(min(cap, max(0.0, expert.target_speed + d)), 2)
            maneuver = _longitudinal(target, v) if expert.maneuver in LONGITUDINAL else expert.maneuver
            add(Candidate(maneuver, target, "speed"))
    return list(out.values())[: cfg.max_candidates]


# -- branches ----------------------------------------------------------------- #

HARD_BRAKING = 5.0  # [m/s^2] above the normal maximum deceleration of every vType (4.5): emergency braking


class HoldController:
    """Fork controller: one agent executes the candidate for ``hold`` decisions, the rest the experts.

    It also counts the safety events seen by the agents: critical risk or emergency braking."""

    def __init__(self, agent_id: str, candidate: Candidate, hold: int) -> None:
        self.agent_id, self.candidate, self.left = agent_id, candidate, hold
        self.safety_events = 0

    def start(self, episode_id: str) -> None: ...

    def finish(self, episode_dir: Path) -> None: ...

    def decide(self, batch: list[tuple[VehicleAgent, DecisionStep]]) -> list[Action]:
        actions = []
        for agent, record in batch:
            if record.reasoning.risk.level == RiskLevel.CRITICAL or record.action.maneuver == Maneuver.EMERGENCY_BRAKE:
                self.safety_events += 1
            if agent.id == self.agent_id and self.left > 0:
                actions.append(self.candidate.action(record.action.messages))
            else:
                actions.append(record.action)
        if any(a.id == self.agent_id for a, _ in batch):
            self.left -= 1
        return actions


@dataclass
class BranchOutcome:
    candidate: dict[str, Any]
    time_loss_s: float
    stopped_s: float
    safety_events: int
    hard_braking_s: float
    collisions: int
    teleports: int
    failed_merges: int
    simulated_s: float

    @property
    def valid(self) -> bool:
        return self.collisions == 0 and self.teleports == 0 and self.failed_merges == 0

    def safer_or_equal(self, other: BranchOutcome) -> bool:
        return self.safety_events <= other.safety_events and self.hard_braking_s <= other.hard_braking_s + 1e-9


def _flow(ep: Episode) -> list[float]:
    return list(ep.scenario._flow["all"])  # [vehicle-s, m, stopped s, time loss s]


def simulate(ep: Episode, cp, agent_id: str, candidate: Candidate, cfg: CounterfactualSettings,
             label: str) -> BranchOutcome:
    fork = ep.fork(cp, label)
    fork.until_finished = False  # measure every candidate over the same horizon
    controller = HoldController(agent_id, candidate, cfg.hold)
    fork.controller = controller
    flow0, stats0 = _flow(fork), fork.stats
    collisions0, teleports0 = len(stats0.collisions), len(stats0.teleports)
    failed0 = len(fork.scenario._failed)
    t0 = fork.env.time
    dt = fork.sim.step_length
    hard = 0.0
    try:
        for _ in range(round(cfg.horizon / dt)):
            running = fork.advance()
            hard += dt * sum(1 for s in fork.env.states.values() if s.accel < -HARD_BRAKING)
            if not running:
                break
    finally:
        fork.close()
    flow = _flow(fork)
    return BranchOutcome(
        candidate={"maneuver": candidate.maneuver.value, "target_speed": candidate.target_speed,
                   "source": candidate.source},
        time_loss_s=round(flow[3] - flow0[3], 3),
        stopped_s=round(flow[2] - flow0[2], 2),
        safety_events=controller.safety_events,
        hard_braking_s=round(hard, 2),
        collisions=len(fork.stats.collisions) - collisions0,
        teleports=len(fork.stats.teleports) - teleports0,
        failed_merges=len(fork.scenario._failed) - failed0,
        simulated_s=round(fork.env.time - t0, 2),
    )


def choose(outcomes: list[BranchOutcome], cfg: CounterfactualSettings) -> tuple[int | None, str]:
    """Index of the relabeling candidate (None: keep the expert label) and why."""
    base = outcomes[0]
    if not base.valid:
        return None, "expert option not valid in simulation"
    admissible = [i for i, o in enumerate(outcomes) if o.valid and o.safer_or_equal(base)]
    best = min(admissible, key=lambda i: (outcomes[i].time_loss_s, i))
    gain = base.time_loss_s - outcomes[best].time_loss_s
    if best == 0 or gain <= max(cfg.margin_abs, cfg.margin_rel * base.time_loss_s):
        return None, "expert option is the best" if best == 0 else f"gain {gain:.2f} s below the margin"
    return best, f"time loss {base.time_loss_s:.2f} -> {outcomes[best].time_loss_s:.2f} s"


def relabel(record: DecisionStep, c: Candidate, why: str) -> DecisionStep:
    """The record with the decision of ``c`` (the expert's messages are kept)."""
    options = [o for o in record.reasoning.options if o.maneuver != c.maneuver]
    top = max((o.utility for o in options if o.feasible), default=0.0)
    note = f"Counterfactual evaluation: {why}."
    options.append(Option(maneuver=c.maneuver, target_speed=c.target_speed, feasible=True,
                          utility=round(top + 1.0, 3), note=note))
    steps = list(record.reasoning.steps)
    if steps and steps[-1].kind.value == "decide":
        speed = "" if c.target_speed is None else f" with target speed {c.target_speed:.1f} m/s"
        steps[-1] = steps[-1].model_copy(update={"text": f"Decision: {c.maneuver.value}{speed}. {note}"})
    reasoning = record.reasoning.model_copy(update={"options": options, "decision": c.maneuver, "steps": steps,
                                                    "rationale": note})
    data = record.model_dump()
    data["reasoning"] = reasoning.model_dump()
    data["action"] = c.action(record.action.messages).model_dump()
    return DecisionStep.model_validate(data)


# -- states and episodes ------------------------------------------------------ #

INTERACTION_MANEUVERS = frozenset({Maneuver.OPEN_GAP, Maneuver.CHANGE_LANE_LEFT, Maneuver.CHANGE_LANE_RIGHT,
                                   Maneuver.STOP, Maneuver.YIELD})
SLOW = 8.0  # [m/s] an agent slower than this is in (or causing) a jam


def interaction(r: DecisionStep) -> bool:
    """A state where the decision affects other vehicles: merging on the acceleration lane, making
    room for a merger, a lane change or a stop among the options, or a slow vehicle."""
    return (bool(r.perception.road.extras.get("on_acceleration_lane"))
            or any(o.maneuver in INTERACTION_MANEUVERS for o in r.reasoning.options)
            or r.perception.ego.speed < SLOW)


def branch_states(records: list[DecisionStep], learner: list | None, cfg: CounterfactualSettings,
                  rng: random.Random, tolerance: float) -> list[int]:
    """Indices of the records to evaluate, up to ``max_states_per_episode`` by priority: interaction
    states where the model disagreed, the other interaction states, the other disagreements."""
    tiers: list[list[int]] = [[], [], []]
    for i, r in enumerate(records):
        step = learner[i] if learner else None
        disagrees = step is not None and not compare(decision_payload(r), step.decision, tolerance)["agrees"]
        if interaction(r):
            tiers[0 if disagrees else 1].append(i)
        elif disagrees:
            tiers[2].append(i)
    chosen: list[int] = []
    for tier in tiers:
        rng.shuffle(tier)
        chosen += tier[: max(0, cfg.max_states_per_episode - len(chosen))]
    return sorted(chosen)


class ReplayController(LearnedController):
    """Replays the answers logged in a rollout (``learner.jsonl``), so the episode is reproduced exactly."""

    def __init__(self, learner: list, fmt: str, shield: bool) -> None:
        super().__init__(lambda conversations: [], fmt, shield)
        self.answers = {(s.agent_id, s.step): s.answer for s in learner}

    def decide(self, batch):
        return [self._resolve(agent, record, self.answers[(agent.id, record.step)]) for agent, record in batch]


def _load_records(path: Path) -> list[DecisionStep]:
    with open(path / "traces.jsonl", encoding="utf-8") as f:
        return [DecisionStep.model_validate_json(line) for line in f if line.strip()]


def evaluate_episode(path: Path, cfg: CounterfactualSettings, fmt: str, shield: bool, tolerance: float,
                     seed: int) -> list[dict[str, Any]]:
    """Counterfactual evaluation of the chosen states of one rollout episode (CPU only)."""
    path = Path(path)
    spec = json.loads((path / ROLLOUT_FILE).read_text(encoding="utf-8"))
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    records = _load_records(path)
    learner = read_learner(path / LEARNER_FILE) if (path / LEARNER_FILE).exists() else None
    rng = random.Random(f"{seed}:{meta['episode_id']}")
    chosen = branch_states(records, learner, cfg, rng, tolerance)
    if not chosen:
        return []
    by_step: dict[int, list[int]] = defaultdict(list)
    for i in chosen:
        by_step[records[i].step].append(i)

    config = load_config(spec["scenario"])
    config.simulation.duration = meta["config"]["simulation"]["duration"]
    scenario = create_scenario(config, spec["seed"], tuple(spec["forced"]), spec["kind"] == "random")
    results = []
    with tempfile.TemporaryDirectory(prefix="cf_") as tmp:
        tmp = Path(tmp)
        controller = ReplayController(learner, fmt, shield) if learner else None
        ep = Episode(scenario, tmp, controller=controller, until_finished=True)
        ep.start()
        try:
            for step in sorted(by_step):
                while ep.step < step - 1 and ep.advance():
                    pass
                if ep.done or ep.step != step - 1:
                    break
                cp = ep.checkpoint(tmp / f"state_{step}.xml")
                for i in by_step[step]:
                    record = records[i]
                    model = learner[i].decision if learner else None
                    cands = candidates(record, model, cfg)
                    if len(cands) < 2:
                        continue
                    start = time.perf_counter()
                    outcomes = [simulate(ep, cp, record.agent.id, c, cfg, f"{ep.episode_id}#{step}#{k}")
                                for k, c in enumerate(cands)]
                    best, why = choose(outcomes, cfg)
                    entry = {"episode_id": record.episode_id, "agent_id": record.agent.id, "step": step,
                             "time": record.time, "role": record.agent.role.value,
                             "segment": record.perception.road.extras.get("segment"),
                             "model_agrees": None if not learner else compare(
                                 decision_payload(record), learner[i].decision, tolerance)["agrees"],
                             "outcomes": [asdict(o) for o in outcomes], "chosen": best, "reason": why,
                             "wall_time_s": round(time.perf_counter() - start, 2)}
                    if best is not None:
                        entry["record"] = json.loads(relabel(record, cands[best], why).model_dump_json())
                    results.append(entry)
                (tmp / f"state_{step}.xml").unlink(missing_ok=True)
            # the replay must still match the logged rollout, or the evaluated states were not the visited ones
            visited = ep.records[: len(records)]
            mismatch = next((r.step for r, v in zip(records, visited)
                             if (r.agent.id, r.step, r.action) != (v.agent.id, v.step, v.action)), None)
            if mismatch is not None:
                raise RuntimeError(f"{meta['episode_id']}: replay diverged from the rollout at step {mismatch}")
        finally:
            ep.close()
    return results


def run(rollout_dir: Path, out_file: Path, cfg: CounterfactualSettings, fmt: str, shield: bool,
        tolerance: float, seed: int, progress=print) -> list[dict[str, Any]]:
    """Counterfactual evaluation of every episode below ``rollout_dir`` (resumable, one process per episode)."""
    out_file = Path(out_file)
    done: dict[str, list[dict[str, Any]]] = defaultdict(list)
    finished: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry.get("episode_done"):
                finished.add(entry["episode_id"])
            else:
                done[entry["episode_id"]].append(entry)
    paths = [p for p in episode_paths(rollout_dir) if p.name not in finished]
    if paths:
        context = multiprocessing.get_context("spawn")  # the loop process may hold a CUDA context
        with ProcessPoolExecutor(min(cfg.workers, len(paths)), mp_context=context,
                                 initializer=ports.worker_slot_initializer, initargs=(context.Value("i", 0),)) as pool, \
                open(out_file, "a", encoding="utf-8") as f:
            futures = {pool.submit(evaluate_episode, p, cfg, fmt, shield, tolerance, seed): p for p in paths}
            for future in as_completed(futures):
                path = futures[future]
                try:
                    entries = future.result()
                except Exception as exc:  # noqa: BLE001 - one episode must not stop the others (rerun resumes it)
                    progress(f"counterfactual {path.name}: FAILED ({type(exc).__name__}: {exc})")
                    continue
                for e in entries:
                    f.write(json.dumps(e) + "\n")
                f.write(json.dumps({"episode_id": path.name, "episode_done": True}) + "\n")
                f.flush()
                done[path.name] = entries
                n = sum(e["chosen"] is not None for e in entries)
                progress(f"counterfactual {path.name}: {len(entries)} states, {n} relabeled")
    return [e for entries in done.values() for e in entries]


def relabeled(entries: list[dict[str, Any]]) -> dict[tuple[str, str, int], DecisionStep]:
    """(episode, agent, step) -> relabeled record."""
    return {(e["episode_id"], e["agent_id"], e["step"]): DecisionStep.model_validate(e["record"])
            for e in entries if e.get("record")}


def summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(entries)
    chosen = [e for e in entries if e["chosen"] is not None]
    gains = [e["outcomes"][0]["time_loss_s"] - e["outcomes"][e["chosen"]]["time_loss_s"] for e in chosen]
    sources = defaultdict(int)
    for e in chosen:
        sources[e["outcomes"][e["chosen"]]["candidate"]["source"]] += 1
    return {"states": n, "relabeled": len(chosen), "relabeled_rate": round(len(chosen) / n, 4) if n else None,
            "mean_gain_s": round(sum(gains) / len(gains), 3) if gains else None,
            "by_source": dict(sources),
            "model_right_when_disagreeing": sum(1 for e in chosen if e["model_agrees"] is False and
                                                e["outcomes"][e["chosen"]]["candidate"]["source"] == "model")}

