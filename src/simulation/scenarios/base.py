"""Common scenario infrastructure: configuration models and the Scenario interface."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from src.agents.base import VehicleAgent
from src.agents.schema import AgentProfile, DrivingStyle, RoadContext
from src.simulation.sumo_env import LANE_CHANGE_MODE_TRACI_ONLY, SPEED_MODE_DEFAULT, SumoEnv

if TYPE_CHECKING:
    from src.simulation.v2v import V2VChannel

# A parameter is either fixed or sampled uniformly per episode from [low, high].
Sampled = float | tuple[float, float]


def sample(value: Sampled, rng: random.Random) -> float:
    if isinstance(value, (tuple, list)):
        return rng.uniform(value[0], value[1])
    return float(value)


def sample_int(value: Sampled, rng: random.Random) -> int:
    if isinstance(value, (tuple, list)):
        return rng.randint(int(value[0]), int(value[1]))
    return int(value)


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SimulationSettings(_Config):
    step_length: float = Field(0.1, gt=0)
    duration: float = Field(120.0, gt=0)
    decision_interval: float = Field(0.5, gt=0)
    outcome_horizon: float = Field(0.5, gt=0)
    time_to_teleport: float = 60.0


class PerceptionSettings(_Config):
    sensing_range: float = Field(80.0, gt=0)
    position_noise_std: float = Field(0.2, ge=0)
    speed_noise_std: float = Field(0.1, ge=0)
    dropout_prob: float = Field(0.0, ge=0, le=1)
    max_neighbors: int = Field(8, ge=1)


class CommunicationSettings(_Config):
    range: float = Field(250.0, gt=0)
    packet_loss: float = Field(0.02, ge=0, le=1)
    latency_steps: int = Field(1, ge=1)


class ProfileMix(_Config):
    """Probability of each driving style among the agents."""

    cautious: float = 0.25
    normal: float = 0.5
    assertive: float = 0.25


class ScenarioConfig(_Config):
    name: str
    description: str = ""
    simulation: SimulationSettings = SimulationSettings()
    perception: PerceptionSettings = PerceptionSettings()
    communication: CommunicationSettings = CommunicationSettings()
    profiles: ProfileMix = ProfileMix()
    edge_cases: dict[str, float] = Field(default_factory=dict, description="edge case -> activation probability")
    params: dict[str, Any] = Field(default_factory=dict)


STYLE_PARAMS = {
    DrivingStyle.CAUTIOUS: dict(time_headway=1.6, min_gap=3.0, comfort_decel=2.0),
    DrivingStyle.NORMAL: dict(time_headway=1.2, min_gap=2.0, comfort_decel=2.5),
    DrivingStyle.ASSERTIVE: dict(time_headway=0.8, min_gap=1.5, comfort_decel=3.0),
}


@dataclass
class SimContext:
    """Everything a scenario hook may need at runtime."""

    env: SumoEnv
    channel: V2VChannel
    agents: dict[str, VehicleAgent]
    step: int
    time: float
    events: list[dict] = field(default_factory=list)


class Scenario(ABC):
    """A parametric, randomisable swarm scenario.

    Concrete scenarios define the road network, the traffic demand, the roles
    of the agents, the scenario-specific road context and the scripted
    edge-case events.  All randomness derives from ``seed``.
    """

    name: ClassVar[str]
    Params: ClassVar[type[BaseModel]]
    AGENT_PREFIX: ClassVar[str] = "ag_"

    def __init__(self, config: ScenarioConfig, seed: int, force_edge_cases: tuple[str, ...] = (),
                 random_edge_cases: bool = True) -> None:
        """``random_edge_cases=False`` activates only the forced edge cases (nominal or isolated episodes)."""
        unknown = set(force_edge_cases) - set(config.edge_cases)
        if unknown:
            raise ValueError(f"unknown edge cases for {config.name}: {sorted(unknown)}")
        self.config = config
        self.seed = seed
        self.rng = random.Random(seed)
        self.params = self.Params.model_validate(config.params)
        # The draws happen in both modes so that the rest of the variant does not depend on the mode.
        drawn = {name: self.rng.random() < p for name, p in sorted(config.edge_cases.items())}
        self.edge_cases = {name: name in force_edge_cases or (random_edge_cases and on) for name, on in drawn.items()}
        self.perception = config.perception.model_copy()
        self.communication = config.communication.model_copy()
        self.variant: dict[str, Any] = {}
        self.sample_variant()
        self.variant["edge_cases"] = sorted(k for k, on in self.edge_cases.items() if on)

    def active(self, edge_case: str) -> bool:
        return self.edge_cases.get(edge_case, False)

    def vehicle_rng(self, vid: str) -> random.Random:
        """Per-vehicle RNG, independent of the order in which vehicles appear."""
        return random.Random(f"{self.seed}:{vid}")

    def sample_profile(self, rng: random.Random, **overrides) -> AgentProfile:
        mix = self.config.profiles
        style = rng.choices(
            [DrivingStyle.CAUTIOUS, DrivingStyle.NORMAL, DrivingStyle.ASSERTIVE],
            weights=[mix.cautious, mix.normal, mix.assertive],
        )[0]
        style = overrides.pop("style", style)
        values = {k: round(v * rng.uniform(0.9, 1.1), 2) for k, v in STYLE_PARAMS[style].items()}
        values.update(overrides)
        return AgentProfile(style=style, **values)

    def is_agent(self, vid: str) -> bool:
        return vid.startswith(self.AGENT_PREFIX)

    def agent_modes(self, vid: str) -> tuple[int, int]:
        """(speedMode, laneChangeMode) applied to an agent vehicle on departure."""
        return SPEED_MODE_DEFAULT, LANE_CHANGE_MODE_TRACI_ONLY

    # -- hooks ------------------------------------------------------------ #

    @abstractmethod
    def sample_variant(self) -> None:
        """Sample the concrete episode parameters into ``self.variant``."""

    @abstractmethod
    def build(self, workdir: Path) -> Path:
        """Write the SUMO files for this episode and return the ``.sumocfg`` path."""

    @abstractmethod
    def create_agent(self, vid: str, env: SumoEnv) -> VehicleAgent:
        """Instantiate the agent controlling vehicle ``vid``."""

    @abstractmethod
    def road_context(self, env: SumoEnv, vid: str) -> RoadContext:
        """Scenario-specific map knowledge of the agent."""

    def on_vehicle_departed(self, ctx: SimContext, vid: str) -> None:
        """Hook for non-agent vehicles (e.g. scripted background traffic)."""

    def on_step(self, ctx: SimContext) -> None:
        """Scripted events (edge cases); called every simulation step."""

    def collect(self, ctx: SimContext) -> None:
        """Accumulate scenario-specific metrics; called every simulation step."""

    def metrics(self) -> dict[str, Any]:
        return {}

    def finished(self, ctx: SimContext) -> bool:
        """The task of the episode is complete (e.g. every ramp vehicle merged): the runner may stop early."""
        return False
