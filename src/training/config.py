"""Configuration of Phase 3 (``configs/training.yaml``): fine-tuning, inference, benchmark, self-improvement."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.dataset.formats import FORMATS
from src.dataset.generation import EpisodeSpec


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSettings(_Config):
    base: str
    format: str = Field("instruct", pattern="|".join(FORMATS))
    max_length: int = Field(3072, gt=0)


class LoraSettings(_Config):
    r: int = Field(16, gt=0)
    alpha: int = Field(32, gt=0)
    dropout: float = Field(0.05, ge=0, lt=1)
    target_modules: str | list[str] = "all-linear"


class SFTSettings(_Config):
    data: str = "data/processed"
    out: str = "models/round_00"
    epochs: float = Field(1.0, gt=0)
    max_samples: int | None = Field(None, gt=0)
    learning_rate: float = Field(2e-4, gt=0)
    batch_size: int = Field(4, gt=0)
    grad_accum: int = Field(4, gt=0)
    warmup_ratio: float = Field(0.03, ge=0, lt=1)
    seed: int = 42


class InferenceSettings(_Config):
    max_new_tokens: int = Field(192, gt=0)
    max_batch: int = Field(16, gt=0)
    cache_len: int = Field(4096, gt=0)
    shield: bool = True
    workers: int = Field(1, gt=0)   # closed-loop episodes in parallel, one model copy each (machine-dependent)


class EpisodeSet(_Config):
    seed_start: int = Field(ge=0)
    nominal: int = Field(0, ge=0)
    random: int = Field(0, ge=0)

    def specs(self, scenario: str) -> list[EpisodeSpec]:
        kinds = ["nominal"] * self.nominal + ["random"] * self.random
        return [EpisodeSpec(scenario, self.seed_start + i, kind) for i, kind in enumerate(kinds)]


class BenchmarkSettings(_Config):
    duration: float = Field(90.0, gt=0)
    open_loop_samples: int = Field(600, ge=0)
    scenarios: dict[str, EpisodeSet]

    def specs(self) -> list[EpisodeSpec]:
        return [spec for name, s in self.scenarios.items() for spec in s.specs(name)]


class RolloutSettings(_Config):
    duration: float = Field(90.0, gt=0)
    episodes_per_scenario: int = Field(3, ge=1)
    seed_start: int = Field(5000, ge=0)
    nominal_share: float = Field(0.2, ge=0, le=1)


class SelectionSettings(_Config):
    keep_agreeing: float = Field(0.1, ge=0, le=1)
    speed_tolerance: float = Field(1.0, ge=0)
    failure_window: float = Field(3.0, ge=0)
    failure_repeat: int = Field(3, ge=1)


class FinetuneSettings(_Config):
    epochs: float = Field(1.0, gt=0)
    learning_rate: float = Field(1e-4, gt=0)
    replay_samples: int = Field(4000, ge=0)


class GateSettings(_Config):
    max_collision_increase: int = Field(0, ge=0)
    max_task_failure_increase: int = Field(0, ge=0)  # e.g. ramp vehicles that never merged
    min_score_gain: float = 0.0


class LoopSettings(_Config):
    root: str = "runs/self_improve"
    rounds: int = Field(3, ge=0)
    rollout: RolloutSettings = RolloutSettings()
    selection: SelectionSettings = SelectionSettings()
    finetune: FinetuneSettings = FinetuneSettings()
    gate: GateSettings = GateSettings()


class TrainingConfig(_Config):
    version: str
    model: ModelSettings
    lora: LoraSettings = LoraSettings()
    sft: SFTSettings = SFTSettings()
    inference: InferenceSettings = InferenceSettings()
    benchmark: BenchmarkSettings
    loop: LoopSettings = LoopSettings()


def load_training_config(path: str | Path) -> TrainingConfig:
    with open(path, encoding="utf-8") as f:
        return TrainingConfig.model_validate(yaml.safe_load(f))
