"""Fine-tuning samples: loading, prompt/completion conversion, mixing."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.agents.schema import DecisionStep
from src.dataset.formats import to_sample


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def subsample(rows: list[dict[str, Any]], n: int | None, seed: int) -> list[dict[str, Any]]:
    """Seeded random subset of ``n`` rows (all rows, shuffled, if ``n`` is None or larger)."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows if n is None else rows[:n]


def conversation(record: DecisionStep, fmt: str) -> list[dict[str, str]]:
    """System + user messages of a decision: the model input, identical to the training prompt."""
    return to_sample(record, fmt)["messages"][:2]


def prompt_completion(sample: dict[str, Any]) -> dict[str, Any]:
    """Chat sample -> TRL conversational prompt/completion (the loss covers the completion only)."""
    messages = sample["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}
