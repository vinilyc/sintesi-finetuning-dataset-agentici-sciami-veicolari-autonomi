"""Swarm scenario registry."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.simulation.scenarios.base import Scenario, ScenarioConfig
from src.simulation.scenarios.convoy import AdaptiveConvoyScenario
from src.simulation.scenarios.intersection import UnsignalizedIntersectionScenario
from src.simulation.scenarios.lane_merge import LaneMergeScenario
from src.utils.config import CONFIG_DIR

SCENARIOS: dict[str, type[Scenario]] = {
    cls.name: cls for cls in (LaneMergeScenario, UnsignalizedIntersectionScenario, AdaptiveConvoyScenario)
}


def load_config(name_or_path: str | Path) -> ScenarioConfig:
    """Load a scenario config by registry name (``configs/scenarios/<name>.yaml``) or by path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / "scenarios" / f"{name_or_path}.yaml"
    with open(path, encoding="utf-8") as f:
        return ScenarioConfig.model_validate(yaml.safe_load(f))


def create_scenario(config: ScenarioConfig, seed: int, force_edge_cases: tuple[str, ...] = (),
                    random_edge_cases: bool = True) -> Scenario:
    if config.name not in SCENARIOS:
        raise KeyError(f"unknown scenario {config.name!r}; available: {sorted(SCENARIOS)}")
    return SCENARIOS[config.name](config, seed, force_edge_cases, random_edge_cases)


__all__ = ["SCENARIOS", "Scenario", "ScenarioConfig", "create_scenario", "load_config"]
