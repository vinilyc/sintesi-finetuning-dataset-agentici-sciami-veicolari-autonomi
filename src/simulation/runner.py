"""Episode runner: closes the PRA loop between the agents and SUMO and records the traces."""

from __future__ import annotations

import copy
import json
import random
import time
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from src.agents.base import VehicleAgent
from src.agents.schema import Action, DecisionStep, EpisodeMetadata, StepOutcome, V2VMessage
from src.simulation.metrics import EpisodeStats
from src.simulation.scenarios.base import Scenario, SimContext
from src.simulation.sensors import SensorModel
from src.simulation.sumo_env import CoSimulation, SumoEnv
from src.simulation.v2v import V2VChannel


class DecisionController(Protocol):
    """Replaces the actions of the expert policies, e.g. with those of a learned model.

    ``decide`` receives, for one decision instant, every agent with the record of
    its expert decision and returns the actions to execute, in the same order.
    The records stay the expert labels; their outcome is that of the executed action.
    """

    def start(self, episode_id: str) -> None: ...

    def decide(self, batch: list[tuple[VehicleAgent, DecisionStep]]) -> list[Action]: ...

    def finish(self, episode_dir: Path) -> None: ...


@dataclass
class EpisodeResult:
    metadata: EpisodeMetadata
    trace_path: Path
    metadata_path: Path


@dataclass
class _Pending:
    due_step: int
    record: int
    vehicle: str
    edge: str
    lane_index: int
    decision_time: float


@dataclass
class Checkpoint:
    """Saved state of an :class:`Episode` between two simulation steps (see :meth:`Episode.checkpoint`)."""

    sumo_state: Path
    python: dict[str, Any]
    n_records: int


# Scenario KPIs that never decrease during an episode (integrals over the steps): the only ones a stop rule may use,
# since a value above the limit at some instant is then a lower bound of the final value.
MONOTONE_KPIS = frozenset({"time_loss_s", "stopped_vehicle_time_s"})


class Episode:
    """One episode advanced a simulation step at a time; its state can be saved and forked.

    ``advance`` runs one SUMO step and, every decision interval, one PRA iteration of every
    agent (the ``controller``, if any, chooses the executed actions; it can be swapped between
    steps).  ``checkpoint`` saves the whole state (SUMO included) and ``fork`` continues it elsewhere, so that
    alternative futures can be simulated from the same instant (counterfactual branches,
    see :meth:`fork`).
    ``stop_at`` ({KPI: limit}) ends the episode as soon as a scenario KPI exceeds its limit (stop rule of
    the closed loop: e.g. a time loss far above the expert's).  The KPI must never decrease during an
    episode (the time losses are integrals), so the final value would exceed the limit too.  A stopped
    episode is finished and written like any other, with ``metrics["stopped"]`` in its metadata.
    Output layout: ``<output_dir>/<scenario>/<episode_id>/``.
    """

    def __init__(self, scenario: Scenario, output_dir: Path, gui: bool = False,
                 controller: DecisionController | None = None, cosim: CoSimulation | None = None,
                 until_finished: bool = False, stop_at: dict[str, float] | None = None) -> None:
        self.scenario = sc = scenario
        cfg = sc.config
        self.sim = sim = cfg.simulation
        self.until_finished = until_finished
        self.stop_at = dict(stop_at or {})
        if set(self.stop_at) - MONOTONE_KPIS:
            raise ValueError(f"stop_at KPIs {sorted(set(self.stop_at) - MONOTONE_KPIS)} may decrease during an "
                             f"episode; use one of {sorted(MONOTONE_KPIS)}")
        self.stopped: dict[str, Any] | None = None
        self.controller = controller
        self.episode_id = f"{sc.name}_seed{sc.seed:05d}"
        self.episode_dir = Path(output_dir) / sc.name / self.episode_id
        sumocfg = sc.build(self.episode_dir / "sumo")

        rng = random.Random(f"{sc.seed}:runtime")
        self.sensors = SensorModel(
            sc.perception.sensing_range,
            sc.perception.position_noise_std,
            sc.perception.speed_noise_std,
            sc.perception.dropout_prob,
            sc.perception.max_neighbors,
            rng,
        )
        com = sc.communication
        self.channel = V2VChannel(com.range, com.packet_loss, com.latency_steps, rng)
        self.env = SumoEnv(sumocfg, sim.step_length, sc.seed, sim.time_to_teleport, gui, label=self.episode_id,
                           cosim=cosim)

        self.decision_every = max(1, round(sim.decision_interval / sim.step_length))
        self.outcome_every = max(1, round(sim.outcome_horizon / sim.step_length))
        self.max_steps = round(sim.duration / sim.step_length)

        self.agents: dict[str, VehicleAgent] = {}
        self.inboxes: dict[str, list[V2VMessage]] = {}
        self.records: list[DecisionStep] = []
        self.pending: deque[_Pending] = deque()
        self.collided_at: dict[str, float] = {}
        self.stats = EpisodeStats()
        self.ctx = SimContext(env=self.env, channel=self.channel, agents=self.agents, step=0, time=0.0)
        self.step = 0
        self.done = False
        self.sumo_version = "unknown"

    # -- lifecycle ---------------------------------------------------------- #

    def start(self) -> None:
        if self.controller:
            self.controller.start(self.episode_id)
        self.env.start()
        self.sumo_version = self.env.sumo_version

    def close(self) -> None:
        self.env.close()

    @property
    def next_is_decision(self) -> bool:
        """The next :meth:`advance` includes a decision of the agents."""
        return (self.step + 1) % self.decision_every == 0

    def advance(self) -> bool:
        """One simulation step; False once the episode is over (then call :meth:`finish`)."""
        if self.done:
            return False
        env, sc, ctx, sim = self.env, self.scenario, self.ctx, self.sim
        self.step = step = self.step + 1
        env.step()
        ctx.step, ctx.time = step, env.time
        self.stats.update(env.time, env.departed, env.arrived, env.collisions, env.teleported)
        for a, b in env.collisions:
            self.collided_at.setdefault(a, env.time)
            self.collided_at.setdefault(b, env.time)

        for vid in env.departed:
            if sc.is_agent(vid):
                self.agents[vid] = sc.create_agent(vid, env)
                self.inboxes[vid] = []
                self.stats.agents.add(vid)
                env.configure_vehicle(vid, *sc.agent_modes(vid))
            else:
                sc.on_vehicle_departed(ctx, vid)
        for vid in [v for v in self.agents if v not in env.states]:
            self.agents.pop(vid)
            self.inboxes.pop(vid)

        sc.on_step(ctx)
        positions = {vid: (env.states[vid].x, env.states[vid].y) for vid in self.agents}
        for receiver, msgs in self.channel.deliver(step, positions).items():
            self.inboxes[receiver].extend(msgs)

        if step % self.decision_every == 0:
            self._decide(positions)

        while self.pending and self.pending[0].due_step <= step:
            self._resolve(self.pending.popleft())
        sc.collect(ctx)
        if env.time >= sim.duration or step >= self.max_steps or (step > 10 and env.pending_vehicles() == 0):
            self.done = True
        elif self.until_finished and sc.finished(ctx):
            self.done = True
        elif self.stop_at:
            self._check_stop()
        return not self.done

    def _check_stop(self) -> None:
        """End the episode at the first KPI above its ``stop_at`` limit (see the class docstring)."""
        metrics = self.scenario.metrics()
        for kpi, limit in self.stop_at.items():
            value = metrics.get(kpi)
            if value is not None and value > limit:
                self.stopped = {"kpi": kpi, "limit": limit, "value": value, "sim_time_s": round(self.env.time, 2),
                                "step": self.step}
                self.done = True
                return

    def _decide(self, positions: dict[str, tuple[float, float]]) -> None:
        env, sc, step = self.env, self.scenario, self.step
        batch: list[tuple[VehicleAgent, DecisionStep]] = []
        for vid in sorted(self.agents):
            agent = self.agents[vid]
            road = sc.road_context(env, vid)
            perception = self.sensors.perceive(env, vid, road, self.inboxes[vid], env.time)
            self.inboxes[vid] = []
            reasoning, action = agent.step(perception)
            batch.append((agent, DecisionStep(
                episode_id=self.episode_id,
                scenario=sc.name,
                step=step,
                time=round(env.time, 2),
                agent=agent.descriptor.model_copy(deep=True),
                perception=perception,
                reasoning=reasoning,
                action=action,
                belief=agent.belief,
            )))
        # SUMO states are read once per step, so all agents can decide before any actuation.
        executed = self.controller.decide(batch) if self.controller else [r.action for _, r in batch]
        for (agent, record), action in zip(batch, executed):
            vid = agent.id
            env.apply(vid, action, agent.profile.comfort_decel, self.sim.decision_interval)
            for msg in action.messages:
                self.channel.send(msg, step, positions[vid])
            self.records.append(record)
            self.pending.append(_Pending(step + self.outcome_every, len(self.records) - 1, vid,
                                         record.perception.ego.edge_id, record.perception.ego.lane_index,
                                         env.time))

    def _resolve(self, p: _Pending) -> None:
        state = self.env.states.get(p.vehicle)
        hit = self.collided_at.get(p.vehicle)
        self.records[p.record].outcome = StepOutcome(
            horizon=self.sim.outcome_horizon,
            speed=None if state is None else round(state.speed, 2),
            lane_changed=state is not None and state.road == p.edge and state.lane_index != p.lane_index,
            collided=hit is not None and hit >= p.decision_time,
            left_simulation=state is None,
        )

    def finish(self, write: bool = True) -> EpisodeResult | None:
        """Resolve the pending outcomes, close SUMO and (with ``write``) save traces and metadata."""
        while self.pending:
            self._resolve(self.pending.popleft())
        sim_time = self.env.time
        self.close()
        if not write:
            return None
        sc = self.scenario
        summary = self.stats.summary(self.records, self.channel.stats, sim_time)
        summary["scenario"] = sc.metrics()
        summary["events"] = self.ctx.events
        if self.stopped is not None:  # only then, so that the metadata of the other episodes do not change
            summary["stopped"] = self.stopped
        metadata = EpisodeMetadata(
            episode_id=self.episode_id,
            scenario=sc.name,
            seed=sc.seed,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            sumo_version=self.sumo_version,
            config=sc.config.model_dump(mode="json"),
            variant=sc.variant,
            n_agents=len(self.stats.agents),
            n_decisions=len(self.records),
            metrics=summary,
        )
        trace_path = self.episode_dir / "traces.jsonl"
        with open(trace_path, "w", encoding="utf-8") as f:
            for r in self.records:
                f.write(r.model_dump_json() + "\n")
        metadata_path = self.episode_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata.model_dump(mode="json"), indent=2), encoding="utf-8")
        if self.controller:
            self.controller.finish(self.episode_dir)
        return EpisodeResult(metadata, trace_path, metadata_path)

    # -- branching ---------------------------------------------------------- #

    _STATE = ("agents", "inboxes", "pending", "collided_at", "stats", "ctx", "channel", "sensors", "scenario",
              "step", "done", "stopped")

    def checkpoint(self, path: Path) -> Checkpoint:
        """Save the state between two steps: SUMO to ``path``, the Python side in memory.

        The records are append-only except for the outcomes of the pending ones, so only
        their number is kept (a fork copies those records and clears their outcomes).
        """
        self.env.save_state(Path(path))
        memo = {id(self.env): self.env}
        python = copy.deepcopy({name: getattr(self, name) for name in self._STATE}, memo)
        python["env"] = self.env.python_state()
        return Checkpoint(Path(path), python, len(self.records))

    def fork(self, cp: Checkpoint, label: str) -> Episode:
        """A new episode continuing from ``cp`` in its own SUMO instance (this one is not touched).

        Run with the same actions, a fork reproduces this episode exactly from the checkpoint
        on; it starts without a controller (expert policies) and is never written to disk.
        """
        branch = copy.copy(self)
        agent_modes = {vid: self.scenario.agent_modes(vid) for vid in cp.python["agents"]}
        branch.env = self.env.fork(cp.sumo_state, cp.python["env"], agent_modes, label)
        state = copy.deepcopy({k: v for k, v in cp.python.items() if k != "env"}, {id(self.env): branch.env})
        for name, value in state.items():
            setattr(branch, name, value)
        branch.controller = None
        branch.records = self.records[:cp.n_records]
        for p in branch.pending:  # the outcomes resolved later belong to this episode, not to the fork
            branch.records[p.record] = branch.records[p.record].model_copy(update={"outcome": None})
        return branch


class EpisodeRunner:
    """Runs one episode of a scenario and writes ``traces.jsonl`` + ``metadata.json``.

    Output layout: ``<output_dir>/<scenario>/<episode_id>/``.  With ``until_finished`` the episode
    ends as soon as the scenario task is complete (``Scenario.finished``), ``duration`` being a cap;
    with ``stop_at`` as soon as a KPI exceeds its limit (see :class:`Episode`).
    """

    def __init__(self, scenario: Scenario, output_dir: Path, gui: bool = False,
                 controller: DecisionController | None = None, cosim: CoSimulation | None = None,
                 until_finished: bool = False, progress_every: float | None = None,
                 stop_at: dict[str, float] | None = None) -> None:
        self.episode = Episode(scenario, output_dir, gui, controller, cosim, until_finished, stop_at)
        self.episode_id = self.episode.episode_id
        self.progress_every = progress_every

    def run(self) -> EpisodeResult:
        ep = self.episode
        ep.start()
        start = time.monotonic()
        next_report = start + self.progress_every if self.progress_every else float("inf")
        try:
            while ep.advance():
                if time.monotonic() >= next_report:
                    self._report(time.monotonic() - start)
                    next_report += self.progress_every
        except BaseException:
            ep.close()
            raise
        if ep.stopped is not None:
            s = ep.stopped
            self._log(f"[{datetime.now(timezone.utc):%H:%M:%S}Z] {ep.episode_id}: STOPPED at sim {s['sim_time_s']} s, "
                      f"{s['kpi']} {s['value']} > limit {s['limit']} ({len(ep.records)} decisions)")
        return ep.finish()

    def _report(self, elapsed: float) -> None:
        """Progress line of a long episode (the traces are written only at the end): printed and appended to
        ``progress.log`` in the episode directory."""
        ep = self.episode
        duration = ep.scenario.config.simulation.duration
        # at the pace so far; an upper bound when the episode ends as soon as the task is complete
        eta = f"{elapsed * (duration - ep.ctx.time) / ep.ctx.time / 3600:.2f} h" if ep.ctx.time > 0 else "-"
        line = (f"[{datetime.now(timezone.utc):%H:%M:%S}Z] {ep.episode_id}: wall {elapsed / 3600:.2f} h, "
                f"sim {ep.ctx.time:.1f}/{duration:.0f} s (ETA {eta}), "
                f"{len(ep.records)} decisions, {len(ep.agents)} agents on the road, "
                f"arrived {ep.stats.arrived}")
        steps = getattr(ep.controller, "steps", None)
        if steps:
            kinds = Counter(s.intervention or "none" for s in steps)
            line += ", learner " + " ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
        if ep.stop_at:
            values = ep.scenario.metrics()
            line += ", " + ", ".join(f"{k} {values.get(k)}/{v}" for k, v in ep.stop_at.items())
        self._log(line)

    def _log(self, line: str) -> None:
        print(line, flush=True)
        ep = self.episode
        ep.episode_dir.mkdir(parents=True, exist_ok=True)
        with open(ep.episode_dir / "progress.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
