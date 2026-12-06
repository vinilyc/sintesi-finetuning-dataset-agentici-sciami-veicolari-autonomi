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


def stratified_subsample(rows: list[dict[str, Any]], n: int, seed: int, quota: int,
                         shares: dict[str, float] | None = None,
                         episode_share: float | None = None) -> list[dict[str, Any]]:
    """Seeded subset of ``n`` rows that keeps up to ``quota`` rows of every rare moment (dataset 1.8.0).

    A plain random subset keeps the proportions of the split, so a rule met in 0.2% of the decisions
    (yielding to an emergency vehicle, breaking a deadlock) stays at a few dozen examples.  Here every
    (scenario, moment) class other than ``routine`` (``meta.moment``, see src/dataset/moments.py) first gets
    up to ``quota`` of its rows, drawn at random; the rest of the ``n`` rows are drawn at random among all the
    others.  No row is repeated: a moment with fewer rows than ``quota`` is taken whole.

    With ``shares`` (scenario -> fraction of ``n``) the rest is drawn per scenario, so that the mix of
    scenarios stays the given one (e.g. that of an earlier model) while the rare moments get their quota.

    With ``episode_share`` no episode gives more than that fraction of a moment's quota: a rare moment met
    mostly in one episode (consecutive steps of the same vehicles) would otherwise fill its quota with
    near-duplicates of a single situation.
    """
    from src.dataset.moments import ROUTINE

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    taken: dict[tuple[str, str], int] = {}
    per_episode = max(1, int(quota * episode_share)) if episode_share else None
    from_episode: dict[tuple, int] = {}
    first: list[int] = []
    for i in order:
        meta = rows[i].get("meta", {})
        key = (meta.get("scenario"), meta.get("moment", ROUTINE))
        if key[1] != ROUTINE and taken.get(key, 0) < quota:
            if per_episode is not None:
                ek = (key, meta.get("episode_id"))
                if from_episode.get(ek, 0) >= per_episode:
                    continue
                from_episode[ek] = from_episode.get(ek, 0) + 1
            taken[key] = taken.get(key, 0) + 1
            first.append(i)
    if len(first) > n:
        raise ValueError(f"the moment quotas take {len(first)} rows, more than the {n} requested: lower the quota")
    chosen = set(first)
    if shares is None:
        rest = [i for i in order if i not in chosen][: n - len(first)]
    else:
        targets = {s: round(n * f) for s, f in shares.items()}
        targets[max(targets, key=targets.get)] += n - sum(targets.values())  # rounding: the sum is n
        have: dict[str, int] = {}
        for i in first:
            s = rows[i].get("meta", {}).get("scenario")
            have[s] = have.get(s, 0) + 1
        rest = []
        for i in order:
            s = rows[i].get("meta", {}).get("scenario")
            if i not in chosen and have.get(s, 0) < targets.get(s, 0):
                have[s] = have.get(s, 0) + 1
                rest.append(i)
    picked = first + rest
    random.Random(seed + 1).shuffle(picked)
    return [rows[i] for i in picked]


def conversation(record: DecisionStep, fmt: str) -> list[dict[str, str]]:
    """System + user messages of a decision: the model input, identical to the training prompt."""
    return to_sample(record, fmt)["messages"][:2]


def prompt_completion(sample: dict[str, Any]) -> dict[str, Any]:
    """Chat sample -> TRL conversational prompt/completion (the loss covers the completion only)."""
    messages = sample["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}
