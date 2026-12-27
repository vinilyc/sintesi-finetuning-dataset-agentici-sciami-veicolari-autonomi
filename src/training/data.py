"""Fine-tuning samples: loading, prompt/completion conversion, mixing."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.agents.schema import DecisionStep
from src.dataset.formats import (add_conflict_feature, add_leader_line, cap_v2v_text, check_v2v_cap, conflict_style,
                                 to_sample)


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


BUSY_INBOX = 12  # messages in the V2V inbox from which an intersection state counts as "busy"


def decision_states(row: dict[str, Any]) -> set[str]:
    """States of a decision row used by the state floors of :func:`stratified_subsample` (v5).

    The road segment printed in the prompt (``segment=approach|junction|exit``), ``queue`` for an approach
    decision queued behind a vehicle of the same lane, and ``<segment>_busy`` when the inbox holds at least
    :data:`BUSY_INBOX` messages; ``moment:<name>`` for the moment of the row (meta.moment, v6).  The closed loop of v4 (seed 20000) stopped vehicles already on the exit when
    their inbox was full: the moment balancing of 1.8.0 had cut the routine exit rows (474 against 1026 in v3).
    """
    prompt = row["messages"][1]["content"] if len(row.get("messages", [])) > 1 else ""
    moment = row.get("meta", {}).get("moment")
    base = {f"moment:{moment}"} if moment else set()  # v6: a floor on a moment, beyond its quota
    m = re.search(r"segment=(\w+)", prompt)
    if m is None:
        return base
    seg = m.group(1)
    states = {seg} | base
    if seg == "approach" and "I am queued behind" in row["messages"][2]["content"]:
        states.add("queue")
    if row.get("meta", {}).get("n_messages_in", 0) >= BUSY_INBOX:
        states.add(f"{seg}_busy")
    return states


def stratified_subsample(rows: list[dict[str, Any]], n: int, seed: int, quota: int,
                         shares: dict[str, float] | None = None,
                         episode_share: float | None = None,
                         floors: dict[str, int] | None = None) -> list[dict[str, Any]]:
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

    With ``floors`` ("scenario/state" -> rows, see :func:`decision_states`), after the moment quotas the subset
    is topped up, in the given order, until it holds at least that many rows in each state (fewer if the split
    has fewer): the quotas of the rare moments must not crowd out the ordinary states the model meets at every
    step.  The floor rows count towards the scenario shares.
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
    if floors:
        states: dict[int, set[str]] = {}  # computed lazily: only the rows of the scenarios with a floor

        def in_state(i: int, scenario: str, state: str) -> bool:
            if rows[i].get("meta", {}).get("scenario") != scenario:
                return False
            if i not in states:
                states[i] = decision_states(rows[i])
            return state in states[i]

        picked_set = set(first)
        for spec, want in floors.items():
            scenario, state = spec.split("/", 1)
            have_state = sum(1 for i in first if in_state(i, scenario, state))
            for i in order:
                if have_state >= want:
                    break
                if i not in picked_set and in_state(i, scenario, state):
                    first.append(i)
                    picked_set.add(i)
                    have_state += 1
    if len(first) > n:
        raise ValueError(f"the moment quotas and state floors take {len(first)} rows, more than the {n} requested")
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
        over = {s: (h, targets.get(s, 0)) for s, h in have.items() if h > targets.get(s, 0)}
        if over:
            raise ValueError(f"the moment quotas and state floors exceed the scenario shares: {over}")
        rest = []
        for i in order:
            s = rows[i].get("meta", {}).get("scenario")
            if i not in chosen and have.get(s, 0) < targets.get(s, 0):
                have[s] = have.get(s, 0) + 1
                rest.append(i)
    picked = first + rest
    random.Random(seed + 1).shuffle(picked)
    return [rows[i] for i in picked]


def conversation(record: DecisionStep, fmt: str, conflict: bool | str = False,
                 v2v_cap: int | None = None, leader_moving: bool = False) -> list[dict[str, str]]:
    """System + user messages of a decision: the model input, identical to the training prompt."""
    return to_sample(record, fmt, conflict=conflict, v2v_cap=v2v_cap, leader_moving=leader_moving)["messages"][:2]


def with_conflict(messages: list[dict[str, str]], conflict: bool | str) -> list[dict[str, str]]:
    """Frozen evaluation prompts (rendered without it) for a model trained with ``conflict_feature``."""
    style = conflict_style(conflict)
    if style is None:
        return messages
    return [{**m, "content": add_conflict_feature(m["content"], style)} if m["role"] == "user" else m
            for m in messages]


def with_view(messages: list[dict[str, str]], conflict: bool | str = False,
              v2v_cap: int | None = None, leader_moving: bool = False) -> list[dict[str, str]]:
    """Frozen evaluation prompts (rendered without them) for a model trained with ``model.conflict_feature``,
    ``model.v2v_cap`` and ``model.leader_moving``: the conflict lines first, then the cap and the line of the vehicle
    ahead (src/dataset/formats.py cap_v2v_text, add_leader_line)."""
    messages = with_conflict(messages, conflict)
    if leader_moving:
        messages = [{**m, "content": add_leader_line(m["content"])} if m["role"] == "user" else m for m in messages]
    if check_v2v_cap(v2v_cap) is None:
        return messages
    return [{**m, "content": cap_v2v_text(m["content"], v2v_cap)} if m["role"] == "user" else m
            for m in messages]


def prompt_completion(sample: dict[str, Any]) -> dict[str, Any]:
    """Chat sample -> TRL conversational prompt/completion (the loss covers the completion only)."""
    messages = sample["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}
