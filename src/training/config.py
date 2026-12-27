"""Configuration of the training (O5/O6, ``configs/training.yaml``): fine-tuning, inference, benchmark, self-improvement."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from src.dataset.formats import FORMATS
from src.dataset.generation import EpisodeSpec


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSettings(_Config):
    base: str
    format: str = Field("instruct", pattern="|".join(FORMATS))
    max_length: int = Field(3072, gt=0)
    quantization: Literal["none", "nf4"] = "none"  # nf4: QLoRA (4-bit frozen base, bf16 adapter)
    # the prompt also gets the geometry of every crossing claim (src/dataset/formats.py conflict_feature):
    # it must match the build.conflict_feature of the data the model was trained on (true = full, result = yes/no + kind)
    conflict_feature: bool | Literal["full", "result"] = False
    # at the intersection at most this many crossing claims in full in the prompt, the others in one summary line
    # (src/dataset/formats.py v2v_view): it must match the build.v2v_cap of the training data (None = no cap)
    v2v_cap: StrictInt | None = Field(None, ge=0)  # strict: a YAML 'true' must not become a cap of 1
    # at the intersection one line says whether the vehicle ahead is moving (src/dataset/formats.py leader_line):
    # it must match the build.leader_moving of the training data
    leader_moving: bool = False


class LoraSettings(_Config):
    r: int = Field(16, gt=0)
    alpha: int = Field(32, gt=0)
    dropout: float = Field(0.05, ge=0, lt=1)
    target_modules: str | list[str] = "all-linear"


class ExtraData(_Config):
    """Samples of another task mixed into the fine-tuning set (e.g. the question answering of dataset 1.7.0)."""
    path: str                                    # jsonl of chat samples, relative to the project root
    max_samples: int | None = Field(None, gt=0)  # seeded subset


class SFTSettings(_Config):
    data: str = "data/processed"
    out: str = "models/round_00"
    epochs: float = Field(1.0, gt=0)
    max_samples: int | None = Field(None, gt=0)
    # 1.8.0: the max_samples decisions keep up to this many rows of every rare moment (data.stratified_subsample)
    moment_quota: int | None = Field(None, gt=0)
    scenario_shares: dict[str, float] | None = None  # with moment_quota: mix of scenarios of the decisions
    moment_episode_share: float | None = Field(None, gt=0, le=1)  # with moment_quota: max share of one episode
    # with moment_quota: minimum rows per "scenario/state" (data.decision_states), e.g. the exit of the intersection
    state_floors: dict[str, int] | None = None
    learning_rate: float = Field(2e-4, gt=0)
    batch_size: int = Field(4, gt=0)
    grad_accum: int = Field(4, gt=0)
    warmup_ratio: float = Field(0.03, ge=0, lt=1)
    seed: int = 42
    save_steps: int | None = Field(None, gt=0)  # checkpoint every N steps; a rerun resumes from the last one
    extra: list[ExtraData] = Field(default_factory=list)  # mixed into the round-0 set (not into --samples runs)


class InferenceSettings(_Config):
    max_new_tokens: int = Field(192, gt=0)
    max_batch: int = Field(16, gt=0)
    cache_len: int = Field(4096, gt=0)
    shield: bool = True
    # nf4: 4-bit base with the adapter applied unmerged (as in QLoRA training); none: bf16 with the adapter merged
    quantization: Literal["none", "nf4"] = "none"
    cuda_graphs: bool = True  # record decoding steps in CUDA graphs (off: plain forward passes)
    # One static K/V cache of max_batch sequences instead of one per batch size (1, 2, 4, ...): for models without
    # grouped K/V heads (Phi-3-mini: ~1.6 GB per sequence at 4096 tokens) the caches of every size do not fit.
    single_bucket: bool = False
    workers: int = Field(1, gt=0)   # closed-loop episodes in parallel, one model copy each (machine-dependent)
    # Cap of the PyTorch allocator per process, as a share of the GPU memory (machine-dependent).  On Windows the
    # driver spills to system RAM instead of failing an allocation, so without a cap the cached blocks of prompts
    # of varying length are never released and the process ends up out of (virtual) memory.
    gpu_memory_fraction: float | None = Field(None, gt=0, le=1)


class EpisodeSet(_Config):
    """Seeds from ``seed_start``: the nominal episodes, then one episode per isolated edge case (only that one
    forced, e.g. ``emergency_vehicle``), then the random combinations."""
    seed_start: int = Field(ge=0)
    nominal: int = Field(0, ge=0)
    random: int = Field(0, ge=0)
    isolated: list[str] = Field(default_factory=list)

    def specs(self, scenario: str) -> list[EpisodeSpec]:
        kinds = ([("nominal", ())] * self.nominal + [("isolated", (e,)) for e in self.isolated]
                 + [("random", ())] * self.random)
        return [EpisodeSpec(scenario, self.seed_start + i, kind, forced) for i, (kind, forced) in enumerate(kinds)]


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
    # model that drives the DAgger rollouts of round r: the latest one (round r-1, even if the gate rejected
    # it) or the incumbent.  With "latest" a rejected model that jams keeps collecting from its own jams
    # (lane merge v3, round 3: trained on states of the rejected round 2, 4 benchmark episodes never cleared).
    collector: Literal["latest", "incumbent"] = "latest"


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
    ``kpi`` generalises ``time_loss`` to any scenario KPI of ``evaluation.KPIS`` (its direction,
    lower or higher is better, comes from there): e.g. the gap error of the platoon, which has no
    time loss to speak of.  ``time_loss`` is ``kpi`` with ``kpi: time_loss_s``.
    """

    criterion: Literal["score", "time_loss", "kpi"] = "score"
    kpi: str = "time_loss_s"  # with criterion kpi
    max_collision_increase: int = Field(0, ge=0)
    max_task_failure_increase: int = Field(0, ge=0)  # e.g. ramp vehicles that never merged
    min_score_gain: float = 0.0
    min_time_loss_gain: float = Field(0.0, ge=0)  # [s per episode] with criterion time_loss
    min_kpi_gain: float = Field(0.0, ge=0)  # [KPI unit per episode] with criterion kpi
    # with criterion time_loss/kpi; "round_0": the agreement of round 0 on the benchmark, fixed before any
    # candidate is seen (the loop may not end up imitating the expert less than the fine-tuned model)
    min_agreement: float | Literal["round_0"] = 0.9
    # with criterion time_loss/kpi: the paired gain (same benchmark seeds) must exceed the minimum gain by
    # this many standard errors (1.645: one-sided 95 %; 0: any drop of the mean)
    significance_z: float = Field(0.0, ge=0)
    # secondary KPIs (any criterion) that may not get significantly worse: KPI -> tolerated worsening per
    # episode.  Rejected when the paired worsening exceeds it by significance_z standard errors (a noisy
    # count such as the near misses would fail a strict "no increase" by chance half of the time).
    non_inferiority: dict[str, float] = {}

    @field_validator("min_agreement")
    @classmethod
    def _agreement_range(cls, v: float | str) -> float | str:
        if isinstance(v, float) and not 0 <= v <= 1:
            raise ValueError("min_agreement must be in [0, 1] or 'round_0'")
        return v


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
