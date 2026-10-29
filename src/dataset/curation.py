"""Curation of the raw traces: redundancy reduction, episode-level splits, class balancing."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, TypeVar

from src.agents.schema import DecisionStep, Performative

SPLITS = ("train", "val", "test")

_VEHICLE_ID = re.compile(r"\b(?:ag|bg)_[A-Za-z0-9_]+")
_MSG_ID = re.compile(r"\b[\w]+#\d+")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

T = TypeVar("T")


def template(text: str) -> str:
    """Text with vehicle ids, message ids and numbers masked: identifies the reasoning *pattern*."""
    return _NUMBER.sub("<n>", _VEHICLE_ID.sub("<id>", _MSG_ID.sub("<msg>", text)))


def _message_kinds(messages) -> tuple[str, ...]:
    return tuple(sorted({f"{m.performative.value}/{m.topic.value}" for m in messages}))


def signature(r: DecisionStep) -> tuple:
    """Two consecutive decisions of an agent with the same signature carry (almost) the same lesson."""
    return (
        r.agent.role.value,
        r.action.maneuver.value,
        r.reasoning.risk.level.value,
        template(r.reasoning.rationale),
        _message_kinds(r.perception.inbox),
        _message_kinds(r.action.messages),
    )


def is_salient(r: DecisionStep) -> bool:
    """Decisions that are never thinned out: negotiation replies, warnings, high risk."""
    if r.reasoning.risk.level.value in ("high", "critical"):
        return True
    return any(m.performative in (Performative.ACCEPT, Performative.REJECT, Performative.WARN)
               for m in (*r.perception.inbox, *r.action.messages))


def reduce_redundancy(records: Sequence[DecisionStep], keep_every: int) -> list[DecisionStep]:
    """Within each agent trajectory, keep one record every ``keep_every`` in a run of equal signatures.

    The first record of every run (i.e. every change of situation or decision) is always kept,
    as are salient records.  ``keep_every <= 1`` keeps everything.
    """
    if keep_every <= 1:
        return list(records)
    by_agent: dict[str, list[DecisionStep]] = defaultdict(list)
    for r in records:
        by_agent[r.agent.id].append(r)
    kept: list[DecisionStep] = []
    for trajectory in by_agent.values():
        trajectory.sort(key=lambda r: r.step)
        previous, run = None, 0
        for r in trajectory:
            sig = signature(r)
            run = run + 1 if sig == previous else 0
            previous = sig
            if run % keep_every == 0 or is_salient(r):
                kept.append(r)
    kept.sort(key=lambda r: (r.step, r.agent.id))
    return kept


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def assign_splits(episodes: Iterable[dict[str, Any]], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Episode -> split, stratified by (scenario, kind, forced edge cases).

    Splitting by episode (not by record) prevents near-identical consecutive
    decisions of the same episode from leaking between train and test.  Within
    each stratum the episodes are ordered by a seeded hash and the split sizes
    are obtained with the largest-remainder method.
    """
    total = sum(fractions[s] for s in SPLITS)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for e in episodes:
        strata[(e["scenario"], e.get("kind", "manual"), tuple(e.get("forced", ())))].append(e["episode_id"])
    assignment: dict[str, str] = {}
    for ids in strata.values():
        ids.sort(key=lambda i: _rank(seed, i))
        quotas = {s: len(ids) * fractions[s] / total for s in SPLITS}
        sizes = {s: int(q) for s, q in quotas.items()}
        for s in sorted(SPLITS, key=lambda s: (sizes[s] - quotas[s], SPLITS.index(s)))[: len(ids) - sum(sizes.values())]:
            sizes[s] += 1
        start = 0
        for s in SPLITS:
            for i in ids[start:start + sizes[s]]:
                assignment[i] = s
            start += sizes[s]
    return assignment


def balance(items: Sequence[T], key, max_per_class: int, seed: int) -> list[T]:
    """Down-sample every class above ``max_per_class`` (seeded); rarer classes are kept entirely."""
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[key(item)].append(i)
    keep: list[int] = []
    rng = random.Random(seed)
    for k in sorted(groups, key=str):
        idx = groups[k]
        keep += idx if len(idx) <= max_per_class else rng.sample(idx, max_per_class)
    return [items[i] for i in sorted(keep)]
