"""Episode runner: closes the PRA loop between the agents and SUMO and records the traces."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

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


class EpisodeRunner:
    """Runs one episode of a scenario and writes ``traces.jsonl`` + ``metadata.json``.

    Output layout: ``<output_dir>/<scenario>/<episode_id>/``.  With ``until_finished`` the episode
    ends as soon as the scenario task is complete (``Scenario.finished``), ``duration`` being a cap.
    """

    def __init__(self, scenario: Scenario, output_dir: Path, gui: bool = False,
                 controller: DecisionController | None = None, cosim: CoSimulation | None = None,
                 until_finished: bool = False) -> None:
        self.scenario = scenario
        self.until_finished = until_finished
        self.output_dir = Path(output_dir)
        self.gui = gui
        self.controller = controller
        self.cosim = cosim
        self.episode_id = f"{scenario.name}_seed{scenario.seed:05d}"

    def run(self) -> EpisodeResult:
        sc, cfg = self.scenario, self.scenario.config
        sim = cfg.simulation
        episode_dir = self.output_dir / sc.name / self.episode_id
        sumocfg = sc.build(episode_dir / "sumo")

        rng = random.Random(f"{sc.seed}:runtime")
        sensors = SensorModel(
            sc.perception.sensing_range,
            sc.perception.position_noise_std,
            sc.perception.speed_noise_std,
            sc.perception.dropout_prob,
            sc.perception.max_neighbors,
            rng,
        )
        com = sc.communication
        channel = V2VChannel(com.range, com.packet_loss, com.latency_steps, rng)
        env = SumoEnv(sumocfg, sim.step_length, sc.seed, sim.time_to_teleport, self.gui, label=self.episode_id,
                      cosim=self.cosim)

        decision_every = max(1, round(sim.decision_interval / sim.step_length))
        outcome_every = max(1, round(sim.outcome_horizon / sim.step_length))
        max_steps = round(sim.duration / sim.step_length)

        agents: dict[str, VehicleAgent] = {}
        inboxes: dict[str, list[V2VMessage]] = {}
        records: list[DecisionStep] = []
        pending: deque[_Pending] = deque()
        collided_at: dict[str, float] = {}
        stats = EpisodeStats()
        ctx = SimContext(env=env, channel=channel, agents=agents, step=0, time=0.0)

        if self.controller:
            self.controller.start(self.episode_id)
        env.start()
        try:
            sumo_version = env.sumo_version
            for step in range(1, max_steps + 1):
                env.step()
                ctx.step, ctx.time = step, env.time
                stats.update(env.time, env.departed, env.arrived, env.collisions, env.teleported)
                for a, b in env.collisions:
                    collided_at.setdefault(a, env.time)
                    collided_at.setdefault(b, env.time)

                for vid in env.departed:
                    if sc.is_agent(vid):
                        agents[vid] = sc.create_agent(vid, env)
                        inboxes[vid] = []
                        stats.agents.add(vid)
                        env.configure_vehicle(vid, *sc.agent_modes(vid))
                    else:
                        sc.on_vehicle_departed(ctx, vid)
                for vid in [v for v in agents if v not in env.states]:
                    agents.pop(vid)
                    inboxes.pop(vid)

                sc.on_step(ctx)
                positions = {vid: (env.states[vid].x, env.states[vid].y) for vid in agents}
                for receiver, msgs in channel.deliver(step, positions).items():
                    inboxes[receiver].extend(msgs)

                if step % decision_every == 0:
                    batch: list[tuple[VehicleAgent, DecisionStep]] = []
                    for vid in sorted(agents):
                        agent = agents[vid]
                        road = sc.road_context(env, vid)
                        perception = sensors.perceive(env, vid, road, inboxes[vid], env.time)
                        inboxes[vid] = []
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
                        env.apply(vid, action, agent.profile.comfort_decel, sim.decision_interval)
                        for msg in action.messages:
                            channel.send(msg, step, positions[vid])
                        records.append(record)
                        pending.append(_Pending(step + outcome_every, len(records) - 1, vid,
                                                record.perception.ego.edge_id, record.perception.ego.lane_index,
                                                env.time))

                while pending and pending[0].due_step <= step:
                    self._resolve(pending.popleft(), records, env, collided_at, sim.outcome_horizon)
                sc.collect(ctx)
                if env.time >= sim.duration or (step > 10 and env.pending_vehicles() == 0):
                    break
                if self.until_finished and sc.finished(ctx):
                    break
            while pending:
                self._resolve(pending.popleft(), records, env, collided_at, sim.outcome_horizon)
            sim_time = env.time
        finally:
            env.close()

        summary = stats.summary(records, channel.stats, sim_time)
        summary["scenario"] = sc.metrics()
        summary["events"] = ctx.events
        metadata = EpisodeMetadata(
            episode_id=self.episode_id,
            scenario=sc.name,
            seed=sc.seed,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            sumo_version=sumo_version,
            config=cfg.model_dump(mode="json"),
            variant=sc.variant,
            n_agents=len(stats.agents),
            n_decisions=len(records),
            metrics=summary,
        )
        trace_path = episode_dir / "traces.jsonl"
        with open(trace_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(r.model_dump_json() + "\n")
        metadata_path = episode_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata.model_dump(mode="json"), indent=2), encoding="utf-8")
        if self.controller:
            self.controller.finish(episode_dir)
        return EpisodeResult(metadata, trace_path, metadata_path)

    @staticmethod
    def _resolve(p: _Pending, records: list[DecisionStep], env: SumoEnv,
                 collided_at: dict[str, float], horizon: float) -> None:
        state = env.states.get(p.vehicle)
        hit = collided_at.get(p.vehicle)
        records[p.record].outcome = StepOutcome(
            horizon=horizon,
            speed=None if state is None else round(state.speed, 2),
            lane_changed=state is not None and state.road == p.edge and state.lane_index != p.lane_index,
            collided=hit is not None and hit >= p.decision_time,
            left_simulation=state is None,
        )
