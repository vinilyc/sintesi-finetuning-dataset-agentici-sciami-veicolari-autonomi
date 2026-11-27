"""Configuration of Phase 3 (``configs/training.yaml``): fine-tuning, inference, benchmark, self-improvement."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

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
    # Cap of the PyTorch allocator per process, as a share of the GPU memory (machine-dependent).  On Windows the
    # driver spills to system RAM instead of failing an allocation, so without a cap the cached blocks of prompts
    # of varying length are never released and the process ends up out of (virtual) memory.
    gpu_memory_fraction: float | None = Field(None, gt=0, le=1)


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
    """Promotion of a candidate over the incumbent on the benchmark.

    ``criterion: score`` asks for a higher score (agreement with the expert); ``time_loss`` for a
    lower traffic time loss with the agreement kept above ``min_agreement``: with counterfactual
    labels the model is meant to beat the expert, which the agreement alone would penalise.
    """

    criterion: Literal["score", "time_loss"] = "score"
    max_collision_increase: int = Field(0, ge=0)
    max_task_failure_increase: int = Field(0, ge=0)  # e.g. ramp vehicles that never merged
    min_score_gain: float = 0.0
    min_time_loss_gain: float = Field(0.0, ge=0)  # [s per episode] with criterion time_loss
    min_agreement: float = Field(0.9, ge=0, le=1)  # with criterion time_loss
    # with criterion time_loss: the paired gain (same benchmark seeds) must exceed min_time_loss_gain by
    # this many standard errors (1.645: one-sided 95 %; 0: any drop of the mean)
    significance_z: float = Field(0.0, ge=0)


class CounterfactualSettings(_Config):
    """Counterfactual relabeling of the rollout states (``src/training/counterfactual.py``)."""

    enabled: bool = False
    horizon: float = Field(20.0, gt=0)       # [s] simulated after the decision under test
    hold: int = Field(2, ge=1)               # decisions for which the candidate is executed
    speed_deltas: list[float] = [-3.0, 3.0]  # [m/s] variants of the expert's target speed
    max_candidates: int = Field(6, ge=2)
    max_states_per_episode: int = Field(40, ge=0)  # interaction states first (see branch_states)
    margin_abs: float = Field(0.5, ge=0)     # [s] time-loss gain required to relabel...
    margin_rel: float = Field(0.02, ge=0)    # ...and as a share of the expert's time loss
    repeat: int = Field(1, ge=1)             # copies of a relabeled sample in the round dataset
    workers: int = Field(4, gt=0)            # episodes evaluated in parallel (CPU: one SUMO per fork)


class LoopSettings(_Config):
    root: str = "runs/self_improve"
    init_adapter: str | None = None  # round 0 of the loop (default: the SFT adapter, sft.out)
    rounds: int = Field(3, ge=0)
    rollout: RolloutSettings = RolloutSettings()
    selection: SelectionSettings = SelectionSettings()
    finetune: FinetuneSettings = FinetuneSettings()
    gate: GateSettings = GateSettings()
    counterfactual: CounterfactualSettings = CounterfactualSettings()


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
