"""Streaming access to the raw episodes (``data/raw/<scenario>/<episode_id>/``)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.agents.schema import DecisionStep, EpisodeMetadata
from src.dataset.generation import GENERATION_FILE


@dataclass
class Episode:
    path: Path
    metadata: EpisodeMetadata
    generation: dict[str, Any]
    records: list[DecisionStep] = field(default_factory=list)
    invalid: list[tuple[int, str]] = field(default_factory=list)  # (line number, error)
    n_lines: int = 0

    @property
    def episode_id(self) -> str:
        return self.metadata.episode_id

    @property
    def scenario(self) -> str:
        return self.metadata.scenario

    @property
    def kind(self) -> str:
        return self.generation.get("kind", "manual")

    @property
    def edge_cases(self) -> list[str]:
        return list(self.metadata.variant.get("edge_cases", []))


def episode_dirs(raw_dir: Path) -> list[Path]:
    """Every episode directory (one with a ``metadata.json``), in a deterministic order."""
    return sorted(p.parent for p in Path(raw_dir).glob("*/*/metadata.json"))


def load_episode(path: Path) -> Episode:
    """Load and validate one episode; invalid lines are reported, not raised."""
    metadata = EpisodeMetadata.model_validate(json.loads((path / "metadata.json").read_text(encoding="utf-8")))
    gen_path = path / GENERATION_FILE
    generation = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else {}
    episode = Episode(path, metadata, generation)
    trace = path / "traces.jsonl"
    if trace.exists():
        with open(trace, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                episode.n_lines += 1
                try:
                    episode.records.append(DecisionStep.model_validate_json(line))
                except ValidationError as exc:
                    episode.invalid.append((i, str(exc).splitlines()[0]))
    return episode


def iter_episodes(raw_dir: Path) -> Iterator[Episode]:
    for path in episode_dirs(raw_dir):
        yield load_episode(path)
