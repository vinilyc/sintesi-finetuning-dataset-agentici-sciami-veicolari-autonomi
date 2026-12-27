"""The learned model in the closed loop: a :class:`DecisionController` for the episode runner.

At every decision instant the expert policies still reason (their decisions are
the labels, as in DAgger), then the model receives the same prompt used for
training and its answer is executed instead of the expert action:

* an answer that cannot be parsed or violates the protocol is replaced by the
  expert action (intervention ``invalid``);
* with the shield on, a non-braking answer in a critical situation is replaced
  by the expert action (intervention ``safety``).

Every decision is logged in ``learner.jsonl``, aligned line by line with the
``traces.jsonl`` written by the runner.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from src.agents.base import VehicleAgent
from src.agents.schema import (
    LANE_CHANGE_OF,
    Action,
    DecisionStep,
    Maneuver,
    Performative,
    RiskLevel,
    Topic,
    V2VMessage,
)
from src.dataset.formats import parse_answer
from src.training.data import conversation

LEARNER_FILE = "learner.jsonl"
BRAKING = frozenset({Maneuver.EMERGENCY_BRAKE, Maneuver.STOP, Maneuver.DECELERATE, Maneuver.YIELD})

Complete = Callable[[list[list[dict[str, str]]]], list[str | None]]


class LearnerStep(BaseModel):
    """What the model answered for one decision and what was executed."""

    model_config = ConfigDict(extra="forbid")

    agent_id: str
    step: int
    time: float
    answer: str | None  # raw model output (None: prompt too long)
    decision: dict[str, Any] | None  # parsed decision, None if invalid
    error: str | None = None
    executed: Literal["learner", "expert"]
    intervention: Literal["invalid", "safety"] | None = None


def parse_decision(text: str | None, agent: VehicleAgent) -> tuple[dict[str, Any], Action]:
    """Model answer -> (decision dict, executable action with provisional message ids). Raises ValueError."""
    if text is None:
        raise ValueError("prompt longer than the context of the model")
    _, decision = parse_answer(text)
    maneuver = Maneuver(decision["maneuver"])
    speed = decision.get("target_speed")
    if speed is not None and (not isinstance(speed, (int, float)) or speed < 0):
        raise ValueError(f"invalid target_speed {speed!r}")
    raw_messages = decision.get("messages", [])
    if not isinstance(raw_messages, list):
        raise ValueError("messages must be a list")
    messages = []
    for i, m in enumerate(raw_messages):
        if not isinstance(m, dict):
            raise ValueError("every message must be an object")
        try:
            msg = V2VMessage(
                msg_id=f"{agent.id}#pending{i}",
                sender=agent.id,
                receiver=m.get("to"),
                performative=Performative(m.get("performative")),
                topic=Topic(m.get("topic")),
                timestamp=round(agent.now, 3),
                in_reply_to=m.get("in_reply_to"),
                content=m.get("content") or {},
            )
        except (ValueError, ValidationError) as exc:
            raise ValueError(f"invalid message: {exc}") from exc
        if msg.in_reply_to is not None:
            request = agent.memory.requests.get(msg.in_reply_to)
            if request is None:
                raise ValueError(f"reply to unknown request {msg.in_reply_to}")
            if msg.receiver != request.sender:
                raise ValueError(f"reply to {msg.in_reply_to} addressed to {msg.receiver}, not to its sender "
                                 f"{request.sender}")
        check_content(msg)
        messages.append(msg)
    action = Action(maneuver=maneuver, target_speed=None if speed is None else float(speed),
                    lane_change=LANE_CHANGE_OF.get(maneuver, 0), messages=messages)
    return decision, action


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ids(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def check_content(msg: V2VMessage) -> None:
    """Raise ValueError if the content of a model message lacks what the receiving expert policies read.

    The experts read some fields of the messages they receive directly (a follower the speed and position
    in the platoon state, a joiner the member list of the acceptance, a mainline vehicle the position of a
    merge beacon).  The experts always write them; a model may not, and a malformed message would make the
    receiver fail and end the episode.  Such an answer is invalid like any other protocol violation.
    Crossing claims are not checked here: their receivers discard the claims they cannot use
    (``well_formed_claim``).
    """
    c = msg.content
    topic, performative = msg.topic, msg.performative
    problem = None
    if topic == Topic.PLATOON and performative == Performative.INFORM:
        if not all(_number(c.get(k)) for k in ("speed", "x", "y")):
            problem = "a platoon state needs numeric speed, x and y"
        elif "accel" in c and not _number(c["accel"]):
            problem = "accel must be a number"
        elif "members" in c and not _ids(c["members"]):
            problem = "members must be a list of vehicle ids"
    elif topic == Topic.PLATOON_JOIN and performative == Performative.ACCEPT:
        if not _ids(c.get("members")) or msg.receiver not in c["members"] or c["members"].index(msg.receiver) == 0:
            problem = "an acceptance needs the member list with the joiner behind the leader"
    elif topic == Topic.HAZARD:
        bad = [k for k in ("speed", "recommended_speed", "obstacle_speed") if k in c and not _number(c[k])]
        if bad:
            problem = f"{', '.join(bad)} must be numbers"
    elif topic == Topic.STATE and c.get("intent") == "merge":
        if not all(_number(c.get(k)) for k in ("x", "speed")):
            problem = "a merge beacon needs numeric x and speed"
        elif c.get("distance_to_lane_end") is not None and not _number(c["distance_to_lane_end"]):
            problem = "distance_to_lane_end must be a number"
    if problem is not None:
        raise ValueError(f"invalid {performative.value}/{topic.value} content: {problem}")


def unsafe(expert: DecisionStep, action: Action) -> bool:
    """Critical situation (emergency brake or critical risk for the expert) and the model does not brake.

    An answer with the expert's own maneuver is not overridden: the expert itself may proceed under critical
    risk (e.g. a committed vehicle clearing the junction), and counting it would inflate the intervention rate.
    """
    critical = (expert.action.maneuver == Maneuver.EMERGENCY_BRAKE
                or expert.reasoning.risk.level == RiskLevel.CRITICAL)
    return critical and action.maneuver not in BRAKING and action.maneuver != expert.action.maneuver


class LearnedController:
    def __init__(self, complete: Complete, fmt: str = "instruct", shield: bool = True, conflict: bool | str = False,
                 v2v_cap: int | None = None, leader_moving: bool = False) -> None:
        self.complete = complete
        self.fmt = fmt
        self.conflict = conflict  # model.conflict_feature of the training config
        self.v2v_cap = v2v_cap  # model.v2v_cap of the training config
        self.leader_moving = leader_moving  # model.leader_moving of the training config
        self.shield = shield
        self.steps: list[LearnerStep] = []

    def start(self, episode_id: str) -> None:
        self.steps = []

    def decide(self, batch: list[tuple[VehicleAgent, DecisionStep]]) -> list[Action]:
        answers = self.complete([conversation(record, self.fmt, self.conflict, self.v2v_cap, self.leader_moving)
                                 for _, record in batch])
        return [self._resolve(agent, record, answer) for (agent, record), answer in zip(batch, answers)]

    def _resolve(self, agent: VehicleAgent, record: DecisionStep, answer: str | None) -> Action:
        log = dict(agent_id=agent.id, step=record.step, time=record.time, answer=answer)
        try:
            decision, action = parse_decision(answer, agent)
        except (ValueError, KeyError, ValidationError) as exc:
            self.steps.append(LearnerStep(**log, decision=None, error=str(exc)[:300], executed="expert",
                                          intervention="invalid"))
            return record.action
        if self.shield and unsafe(record, action):
            self.steps.append(LearnerStep(**log, decision=decision, executed="expert", intervention="safety"))
            return record.action
        self.steps.append(LearnerStep(**log, decision=decision, executed="learner"))
        return execute(agent, record, action)

    def finish(self, episode_dir: Path) -> None:
        with open(Path(episode_dir) / LEARNER_FILE, "w", encoding="utf-8") as f:
            for s in self.steps:
                f.write(s.model_dump_json() + "\n")


def execute(agent: VehicleAgent, record: DecisionStep, action: Action) -> Action:
    """The model's action replaces the expert's: its messages are sent instead of the expert's."""
    agent.retract(record.action)  # forget the expert's requests, send the model's with real ids
    agent.adopt(action)  # and the expert's decision-dependent state (e.g. an intersection commitment)
    for m in action.messages:
        agent.send(m.performative, m.topic, m.content, m.receiver, m.in_reply_to)
    action = action.model_copy(update={"messages": agent.flush_outbox()})
    agent.memory.facts["last_maneuver"] = action.maneuver
    return action


class ReplayDivergence(RuntimeError):
    """The replayed episode no longer matches the recorded one (code or SUMO changed since)."""


class ReplayController(LearnedController):
    """Executes again what was executed in a recorded episode, from its ``learner.jsonl``, without the model.

    SUMO and the agents are deterministic for a given seed, so the same answers applied at the same
    decisions reproduce the episode exactly; the recorded choice (model or expert, i.e. invalid answer
    or shield) is kept as it was, whatever the shield setting.  Raises :class:`ReplayDivergence` as soon
    as a decision does not line up with the recording.
    """

    def __init__(self, recorded: list[LearnerStep]) -> None:
        super().__init__(complete=lambda conversations: [None] * len(conversations))
        self.recorded = recorded
        self._next = 0

    def start(self, episode_id: str) -> None:
        super().start(episode_id)
        self._next = 0

    def decide(self, batch: list[tuple[VehicleAgent, DecisionStep]]) -> list[Action]:
        return [self._replay(agent, record) for agent, record in batch]

    def _replay(self, agent: VehicleAgent, record: DecisionStep) -> Action:
        if self._next >= len(self.recorded):
            raise ReplayDivergence(f"decision of {agent.id} at step {record.step} beyond the "
                                   f"{len(self.recorded)} recorded")
        rec = self.recorded[self._next]
        if (rec.agent_id, rec.step) != (agent.id, record.step):
            raise ReplayDivergence(f"decision {self._next}: recorded {rec.agent_id} at step {rec.step}, "
                                   f"replayed {agent.id} at step {record.step}")
        self._next += 1
        self.steps.append(rec)
        if rec.executed == "expert":
            return record.action
        try:
            _, action = parse_decision(rec.answer, agent)
        except (ValueError, KeyError, ValidationError) as exc:
            raise ReplayDivergence(f"decision {self._next - 1} executed by the model no longer parses: "
                                   f"{exc}") from exc
        return execute(agent, record, action)

    @property
    def complete_replay(self) -> bool:
        """Every recorded decision was replayed."""
        return self._next == len(self.recorded)


def read_learner(path: Path) -> list[LearnerStep]:
    with open(path, encoding="utf-8") as f:
        return [LearnerStep.model_validate(json.loads(line)) for line in f if line.strip()]
