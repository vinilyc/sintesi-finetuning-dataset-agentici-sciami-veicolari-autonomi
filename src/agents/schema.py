"""Formal data model of the vehicle agent: Perception -> Reasoning -> Action (PRA).

Every record of the synthetic dataset is a :class:`DecisionStep`, i.e. one
iteration of the PRA loop of one agent at one simulation instant.  The models
are intentionally strict (``extra="forbid"`` plus cross-field validators) so
that schema validation doubles as a first consistency check of the dataset.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.1.0"  # 1.1.0: belief state of the agent in every decision record


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# Agent identity
# --------------------------------------------------------------------------- #


class Role(str, Enum):
    MERGING = "merging"
    MAINLINE = "mainline"
    CROSSING = "crossing"
    PLATOON_LEADER = "platoon_leader"
    PLATOON_FOLLOWER = "platoon_follower"
    FREE_AGENT = "free_agent"


class DrivingStyle(str, Enum):
    CAUTIOUS = "cautious"
    NORMAL = "normal"
    ASSERTIVE = "assertive"


class AgentProfile(_Model):
    """Behavioural parameters of an agent (source of dataset diversity)."""

    style: DrivingStyle = DrivingStyle.NORMAL
    cooperative: bool = True
    time_headway: float = Field(1.2, gt=0, description="Desired time gap [s]")
    min_gap: float = Field(2.0, ge=0, description="Standstill gap [m]")
    comfort_decel: float = Field(2.5, gt=0, description="Comfortable deceleration [m/s^2]")
    emergency: bool = Field(False, description="Emergency vehicle with right of way")


class AgentDescriptor(_Model):
    id: str
    role: Role
    vehicle_type: str
    profile: AgentProfile


# --------------------------------------------------------------------------- #
# Perception
# --------------------------------------------------------------------------- #


class VehicleState(_Model):
    x: float
    y: float
    speed: float = Field(ge=0)
    acceleration: float
    heading: float = Field(description="Degrees, 0 = north, clockwise (SUMO convention)")
    edge_id: str
    lane_id: str
    lane_index: int = Field(ge=0)
    lane_position: float
    length: float = Field(gt=0)


class Relation(str, Enum):
    LEAD = "lead"
    FOLLOW = "follow"
    LEFT_LEAD = "left_lead"
    LEFT_FOLLOW = "left_follow"
    RIGHT_LEAD = "right_lead"
    RIGHT_FOLLOW = "right_follow"
    OTHER = "other"


LEADING_RELATIONS = frozenset({Relation.LEAD, Relation.LEFT_LEAD, Relation.RIGHT_LEAD})
LANE_RELATIONS = frozenset(set(Relation) - {Relation.OTHER})


class NeighborObservation(_Model):
    """A vehicle detected by the on-board sensors (possibly noisy)."""

    id: str
    relation: Relation
    x: float
    y: float
    speed: float = Field(ge=0)
    heading: float
    lane_id: str
    distance: float = Field(ge=0, description="Centre-to-centre distance [m]")
    gap: float | None = Field(None, description="Bumper-to-bumper gap along the lane [m]; negative on an "
                                                "adjacent lane when the vehicles overlap (alongside)")
    closing_speed: float = Field(description="> 0 when the two vehicles approach [m/s]")
    ttc: float | None = Field(None, ge=0, description="Time to collision [s]")


class RoadContext(_Model):
    num_lanes: int = Field(ge=1)
    speed_limit: float = Field(gt=0)
    distance_to_lane_end: float | None = None
    distance_to_junction: float | None = None
    in_junction: bool = False
    junction_center: tuple[float, float] | None = None
    route_remaining: list[str] = Field(default_factory=list)
    extras: dict[str, float | int | str | bool | list[str] | None] = Field(default_factory=dict)


class Performative(str, Enum):
    """Communicative act (FIPA-ACL inspired)."""

    INFORM = "inform"
    REQUEST = "request"
    ACCEPT = "accept"
    REJECT = "reject"
    WARN = "warn"


class Topic(str, Enum):
    STATE = "state"
    MERGE_GAP = "merge_gap"
    CROSSING = "crossing"
    PLATOON = "platoon"
    PLATOON_JOIN = "platoon_join"
    CUT_IN = "cut_in"
    HAZARD = "hazard"


class V2VMessage(_Model):
    msg_id: str
    sender: str
    receiver: str | None = Field(None, description="None = broadcast")
    performative: Performative
    topic: Topic
    timestamp: float
    in_reply_to: str | None = None
    content: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _replies_reference_a_request(self) -> V2VMessage:
        if self.performative in (Performative.ACCEPT, Performative.REJECT) and not self.in_reply_to:
            raise ValueError(f"{self.performative.value} message must set in_reply_to")
        return self


class Perception(_Model):
    timestamp: float
    ego: VehicleState
    neighbors: list[NeighborObservation] = Field(default_factory=list)
    road: RoadContext
    inbox: list[V2VMessage] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Reasoning
# --------------------------------------------------------------------------- #


class ReasoningKind(str, Enum):
    OBSERVE = "observe"
    ASSESS_RISK = "assess_risk"
    RECALL = "recall"
    INFER_INTENT = "infer_intent"
    COMMUNICATE = "communicate"
    CONSIDER_OPTIONS = "consider_options"
    DECIDE = "decide"


class ReasoningStep(_Model):
    kind: ReasoningKind
    text: str = Field(min_length=1)


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


RISK_ORDER = list(RiskLevel)


class RiskAssessment(_Model):
    level: RiskLevel = RiskLevel.NONE
    min_ttc: float | None = None
    min_gap: float | None = None
    factors: list[str] = Field(default_factory=list)


class Maneuver(str, Enum):
    MAINTAIN_SPEED = "maintain_speed"
    ACCELERATE = "accelerate"
    DECELERATE = "decelerate"
    EMERGENCY_BRAKE = "emergency_brake"
    STOP = "stop"
    CHANGE_LANE_LEFT = "change_lane_left"
    CHANGE_LANE_RIGHT = "change_lane_right"
    YIELD = "yield"
    PROCEED = "proceed"
    OPEN_GAP = "open_gap"
    FOLLOW = "follow"


# SUMO lane indices grow from right (0) to left.
LANE_CHANGE_OF = {Maneuver.CHANGE_LANE_LEFT: 1, Maneuver.CHANGE_LANE_RIGHT: -1}


class Option(_Model):
    maneuver: Maneuver
    target_speed: float | None = Field(None, ge=0)
    feasible: bool = True
    utility: float
    note: str = ""


class Reasoning(_Model):
    steps: list[ReasoningStep] = Field(min_length=1)
    risk: RiskAssessment
    options: list[Option] = Field(min_length=1)
    decision: Maneuver
    rationale: str
    confidence: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _decision_is_best_feasible_option(self) -> Reasoning:
        maneuvers = [o.maneuver for o in self.options]
        if len(maneuvers) != len(set(maneuvers)):
            raise ValueError("options must have distinct maneuvers")
        feasible = [o for o in self.options if o.feasible]
        if not feasible:
            raise ValueError("at least one option must be feasible")
        chosen = next((o for o in feasible if o.maneuver == self.decision), None)
        if chosen is None:
            raise ValueError(f"decision {self.decision.value} is not a feasible option")
        if any(o.utility > chosen.utility for o in feasible):
            raise ValueError("decision is not the feasible option with highest utility")
        return self

    def chosen_option(self) -> Option:
        return next(o for o in self.options if o.feasible and o.maneuver == self.decision)


# --------------------------------------------------------------------------- #
# Action
# --------------------------------------------------------------------------- #


class Action(_Model):
    maneuver: Maneuver
    target_speed: float | None = Field(None, ge=0, description="None = defer to driver model")
    lane_change: int = Field(0, ge=-1, le=1)
    messages: list[V2VMessage] = Field(default_factory=list)

    @model_validator(mode="after")
    def _lane_change_matches_maneuver(self) -> Action:
        expected = LANE_CHANGE_OF.get(self.maneuver, 0)
        if self.lane_change != expected:
            raise ValueError(
                f"maneuver {self.maneuver.value} requires lane_change={expected}, got {self.lane_change}"
            )
        return self


# --------------------------------------------------------------------------- #
# Dataset records
# --------------------------------------------------------------------------- #


class BeliefState(_Model):
    """What the agent knows at decision time beyond the current perception (its memory).

    The expert policies decide also on this state (commitments, waiting time, requests
    already sent, messages received earlier): a learned policy can imitate them only if
    it sees it too, so it is recorded with every decision and rendered in the prompt.
    """

    facts: dict[str, Any] = Field(default_factory=dict, description="policy state, JSON-safe (e.g. waiting_s)")
    sent: list[V2VMessage] = Field(default_factory=list, description="my messages of the last second")
    remembered: list[V2VMessage] = Field(
        default_factory=list, description="latest message per sender and topic still fresh, not in the current inbox")
    my_requests: list[V2VMessage] = Field(default_factory=list, description="my unicast requests still in memory")
    replies: list[V2VMessage] = Field(default_factory=list, description="replies received to those requests")


class StepOutcome(_Model):
    """What happened ``horizon`` seconds after the decision (filled by the runner)."""

    horizon: float = Field(gt=0)
    speed: float | None = None
    lane_changed: bool = False
    collided: bool = False
    left_simulation: bool = False


class DecisionStep(_Model):
    schema_version: str = SCHEMA_VERSION
    episode_id: str
    scenario: str
    step: int = Field(ge=0)
    time: float = Field(ge=0)
    agent: AgentDescriptor
    perception: Perception
    reasoning: Reasoning
    action: Action
    belief: BeliefState | None = None
    outcome: StepOutcome | None = None

    @model_validator(mode="after")
    def _action_implements_decision(self) -> DecisionStep:
        if self.action.maneuver != self.reasoning.decision:
            raise ValueError("action.maneuver must equal reasoning.decision")
        if self.perception.ego and self.agent.id in {n.id for n in self.perception.neighbors}:
            raise ValueError("ego vehicle cannot appear among its own neighbours")
        return self


class EpisodeMetadata(_Model):
    schema_version: str = SCHEMA_VERSION
    episode_id: str
    scenario: str
    seed: int
    created_at: str
    sumo_version: str
    config: dict[str, Any]
    variant: dict[str, Any]
    n_agents: int = Field(ge=0)
    n_decisions: int = Field(ge=0)
    metrics: dict[str, Any] = Field(default_factory=dict)
