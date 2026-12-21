"""Domain benchmark of spatial and temporal reasoning, built from the test episodes (O5).

Every question shows a scene of a test episode exactly as the decision model sees it in training
(:func:`render_prompt`) and, instead of the maneuver, asks one question with a single correct option.
The test episodes never enter training, and the scene is never one of the 16 000 training samples.

The correct option is computed by code from the same rounded values the prompt shows, so every
question can be checked by hand from its text.  Two blocks:

* ``context``: the answer follows from the scene alone (reading, comparing, simple kinematics);
* ``simulation``: the answer is what happened in the SUMO episode 3 s later (prediction).

Near-ties are left out (each type has a margin), and the options are balanced: answering always the same
option does not pay.  The model answers in the perception-reasoning-action Chain-of-Thought of the
training samples (``<reasoning>`` with typed steps), then ``<answer>{"answer": ...}</answer>``.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from src.agents.policies.merge import merge_urgency
from src.agents.schema import DecisionStep, NeighborObservation, Relation, Topic
from src.dataset.formats import SYSTEM_PROMPT, _safe_gap, render_prompt, v2v_view
from src.dataset.io import load_episode

VERSION = "1.0.0"

SYSTEM = SYSTEM_PROMPT.split(" Choose the next")[0] + " Answer the question about your current situation."
ANSWER_INSTRUCTION = (
    "Think step by step inside <reasoning>...</reasoning>, one line per step tagged with its kind "
    "(observe, assess_risk, recall, infer_intent, communicate, consider_options, decide), "
    "then give the answer inside <answer>{\"answer\": \"<one of the options>\"}</answer>."
)

ARMS = ("N", "E", "S", "W")  # clockwise; a vehicle entering from ARMS[i] has ARMS[i - 1] on its right
TIME_BINS = (5.0, 10.0, 20.0)
TIME_LABELS = ("less than 5 s", "5 to 10 s", "10 to 20 s", "more than 20 s")
COUNT_LABELS = ("0", "1", "2", "3 or more")


@dataclass(frozen=True)
class QuestionType:
    id: str
    dimension: str  # spatial | temporal
    block: str      # context | simulation
    title: str
    classes: tuple[str, ...]  # the answers to balance (for open options, e.g. vehicle ids: ("any",))


TYPES = {
    t.id: t for t in (
        QuestionType("S1", "spatial", "context", "nearest detected vehicle", ("any",)),
        QuestionType("S2", "spatial", "context", "side of another vehicle at the intersection",
                     ("right", "left", "opposite")),
        QuestionType("S3", "spatial", "context", "vehicles closer than their safe gap", COUNT_LABELS),
        QuestionType("S4", "spatial", "context", "room for a lane change", ("yes", "no")),
        QuestionType("T1", "temporal", "context", "gap below the safe gap in 3 s at constant speeds", ("yes", "no")),
        QuestionType("T2", "temporal", "context", "time to reach the junction or the lane end", TIME_LABELS),
        QuestionType("T3", "temporal", "context", "who reaches the intersection first", ("me", "other")),
        QuestionType("T4", "temporal", "simulation", "gap to the leader 3 s later", ("smaller", "larger")),
        QuestionType("T5", "temporal", "simulation", "entering the intersection within 3 s", ("yes", "no")),
    )
}


@dataclass
class Candidate:
    type: str
    question: str
    options: list[str]
    answer: str
    cls: str  # balancing class of the answer
    facts: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Values as the prompt shows them
# --------------------------------------------------------------------------- #

def _r(x: float, nd: int) -> float:
    return float(f"{x:.{nd}f}")


def _urgency(r: DecisionStep) -> float | None:
    road = r.perception.road
    return merge_urgency(road.distance_to_lane_end or 0.0) if road.extras.get("on_acceleration_lane") else None


def shown_gap(n: NeighborObservation) -> float | None:
    """Gap as printed: ``gap 12.3 m`` or ``alongside (overlap 1.2 m)`` (negative); None when only a distance."""
    if n.gap is None:
        return None
    return -_r(-n.gap, 1) if n.gap < 0 else _r(n.gap, 1)


def shown_safe(r: DecisionStep, n: NeighborObservation) -> float | None:
    safe = _safe_gap(n, r.perception.ego.speed, r.agent.profile, _urgency(r))
    return None if safe is None else _r(safe, 1)


def _time_label(t: float) -> str:
    return TIME_LABELS[sum(t >= b for b in TIME_BINS)]


def _messages(r: DecisionStep, v2v_cap: int | None = None) -> list:
    """Received messages (inbox, then memory); with ``v2v_cap`` those of the capped prompt (formats.v2v_view), so
    that a question never asks about a claim the prompt does not show in full."""
    r = v2v_view(r, v2v_cap)[0]
    return list(r.perception.inbox) + (list(r.belief.remembered) if r.belief is not None else [])


def _inbox(r: DecisionStep, v2v_cap: int | None = None) -> list:
    return list(v2v_view(r, v2v_cap)[0].perception.inbox)


# --------------------------------------------------------------------------- #
# Question generators: one record -> candidates (None when the type does not apply)
# --------------------------------------------------------------------------- #

def s1_nearest(r: DecisionStep, rng: random.Random, **_) -> Candidate | None:
    """Nearest vehicle by the printed gap (or centre distance); ambiguous within 6 m (a car length) are left out."""
    ns = r.perception.neighbors
    if len(ns) < 2 or any(n.gap is not None and n.gap < 0 for n in ns):
        return None
    measured = sorted(((shown_gap(n) if n.gap is not None else _r(n.distance, 1)), n.id) for n in ns)
    if measured[1][0] - measured[0][0] < 6.0:
        return None
    nearest = measured[0][1]
    others = [i for _, i in measured[1:]]
    options = sorted([nearest] + rng.sample(others, min(3, len(others))))
    return Candidate("S1", "Which vehicle detected by your sensors is nearest to you (smallest reported gap or "
                           "distance)?", options, nearest, "any",
                     {"measures": {i: m for m, i in measured}})


def s2_side(r: DecisionStep, rng: random.Random, v2v_cap: int | None = None, **_) -> Candidate | None:
    """Side of a vehicle that announced its arm over V2V, seen from ego's approach arm."""
    if r.scenario != "unsignalized_intersection":
        return None
    mine = r.perception.road.extras.get("origin")
    if mine not in ARMS:
        return None
    i = ARMS.index(mine)
    side = {ARMS[i - 1]: "right", ARMS[(i + 1) % 4]: "left", ARMS[(i + 2) % 4]: "opposite"}
    arms = {m.sender: m.content.get("origin") for m in _messages(r, v2v_cap)
            if m.topic == Topic.CROSSING and m.sender != r.agent.id and m.content.get("origin") in side}
    if not arms:
        return None
    sender = rng.choice(sorted(arms))
    answer = side[arms[sender]]
    return Candidate("S2", f"Seen from your approach, does {sender} come towards the intersection from your right, "
                           f"from your left or from the opposite arm?", ["right", "left", "opposite"], answer, answer,
                     {"my_origin": mine, "other_origin": arms[sender]})


def s3_count(r: DecisionStep, rng: random.Random, **_) -> Candidate | None:
    """Number of detected vehicles closer than the safe gap printed for them."""
    pairs = [(n.id, shown_gap(n), shown_safe(r, n)) for n in r.perception.neighbors]
    pairs = [(i, g, s) for i, g, s in pairs if g is not None and s is not None]
    if not pairs or any(abs(g - s) < 0.3 for _, g, s in pairs):
        return None
    k = sum(g < s for _, g, s in pairs)
    answer = COUNT_LABELS[min(k, 3)]
    return Candidate("S3", "How many of the detected vehicles are closer to you than the safe gap reported for them?",
                     list(COUNT_LABELS), answer, answer, {"gaps": {i: [g, s] for i, g, s in pairs}})


def s4_lane_change(r: DecisionStep, rng: random.Random, **_) -> Candidate | None:
    """Room in an adjacent lane: every detected leader/follower of that lane beyond its safe gap."""
    sides = []
    for side in ("left", "right"):
        rel = {Relation(f"{side}_lead"), Relation(f"{side}_follow")}
        pairs = [(n.id, shown_gap(n), shown_safe(r, n)) for n in r.perception.neighbors if n.relation in rel]
        pairs = [(i, g, s) for i, g, s in pairs if g is not None and s is not None]
        if pairs and all(abs(g - s) >= 0.3 for _, g, s in pairs):
            sides.append((side, pairs))
    if not sides:
        return None
    side, pairs = rng.choice(sides)
    answer = "yes" if all(g >= s for _, g, s in pairs) else "no"
    return Candidate("S4", f"Is there room to change to the {side} lane now, i.e. are the vehicles detected ahead of "
                           f"and behind you in that lane all farther than their safe gap?", ["yes", "no"], answer,
                     answer, {"side": side, "gaps": {i: [g, s] for i, g, s in pairs}})


def t1_constant_speed(r: DecisionStep, rng: random.Random, **_) -> Candidate | None:
    """Gap to the leader in 3 s if both keep their speeds: gap - 3 * closing, against the safe gap."""
    for n in r.perception.neighbors:
        if n.relation != Relation.LEAD:
            continue
        g, s, c = shown_gap(n), shown_safe(r, n), _r(n.closing_speed, 2)
        if g is None or g < 0 or s is None or abs(c) < 0.3:
            return None
        future = g - 3.0 * c
        if abs(future - s) < 0.5:
            return None
        answer = "yes" if future < s else "no"
        return Candidate("T1", f"If you and {n.id} keep your current speeds, will the gap to {n.id} be smaller than "
                               f"its safe gap 3 s from now?", ["yes", "no"], answer, answer,
                         {"gap": g, "safe": s, "closing": c, "gap_in_3s": round(future, 2)})
    return None


def t2_time_to_reach(r: DecisionStep, rng: random.Random, **_) -> Candidate | None:
    """Time to the junction (intersection) or to the end of the lane (on-ramp) at the current speed."""
    road, v = r.perception.road, _r(r.perception.ego.speed, 2)
    if v < 1.0 or road.in_junction:
        return None
    if road.distance_to_lane_end is not None:
        target, d = "the end of your lane", _r(road.distance_to_lane_end, 1)
    elif road.distance_to_junction is not None:
        target, d = "the junction", _r(road.distance_to_junction, 1)
    else:
        return None
    t = d / v
    if any(abs(t - b) < 0.3 for b in TIME_BINS):
        return None
    answer = _time_label(t)
    return Candidate("T2", f"At your current speed, how long will it take you to reach {target}?", list(TIME_LABELS),
                     answer, answer, {"distance": d, "speed": v, "time": round(t, 2)})


def t3_arrival_order(r: DecisionStep, rng: random.Random, v2v_cap: int | None = None, **_) -> Candidate | None:
    """Own time to the junction at the current speed against the ETA announced in a V2V crossing claim."""
    road, v = r.perception.road, _r(r.perception.ego.speed, 2)
    if r.scenario != "unsignalized_intersection" or road.in_junction or road.distance_to_junction is None or v < 1.0:
        return None
    mine = _r(road.distance_to_junction, 1) / v
    claims = {m.sender: m.content["eta"] for m in _inbox(r, v2v_cap) if m.topic == Topic.CROSSING
              and m.sender != r.agent.id and isinstance(m.content.get("eta"), (int, float))}
    claims = {s: e for s, e in claims.items() if abs(mine - e) >= 1.5}
    if not claims:
        return None
    sender = rng.choice(sorted(claims))
    first_me = mine < claims[sender]
    return Candidate("T3", f"Comparing your time to the junction at your current speed with the ETA that {sender} "
                           f"announced in its V2V crossing message, who reaches the intersection first?",
                     ["me", sender], "me" if first_me else sender, "me" if first_me else "other",
                     {"my_time": round(mine, 2), "other_eta": claims[sender]})


def t4_gap_trend(r: DecisionStep, rng: random.Random, future: Callable[[float], DecisionStep | None],
                 horizon: float, **_) -> Candidate | None:
    """Observed in the episode: is the gap to the current leader smaller or larger ``horizon`` s later?"""
    lead = next((n for n in r.perception.neighbors if n.relation == Relation.LEAD), None)
    if lead is None or lead.gap is None or lead.gap < 0:
        return None
    later = future(horizon)
    if later is None:
        return None
    same = next((n for n in later.perception.neighbors if n.id == lead.id and n.relation == Relation.LEAD), None)
    if same is None or same.gap is None or same.gap < 0:
        return None
    delta = same.gap - lead.gap
    if abs(delta) < 1.0:
        return None
    answer = "smaller" if delta < 0 else "larger"
    return Candidate("T4", f"Will the gap to {lead.id} be smaller or larger than now {horizon:.0f} s from now?",
                     ["smaller", "larger"], answer, answer,
                     {"gap": round(lead.gap, 2), "gap_later": round(same.gap, 2)})


def t5_junction_entry(r: DecisionStep, rng: random.Random, future: Callable[[float], DecisionStep | None],
                      horizon: float, **_) -> Candidate | None:
    """Observed in the episode: does ego enter the intersection within ``horizon`` s (approaching, <= 50 m)?"""
    road = r.perception.road
    if r.scenario != "unsignalized_intersection" or road.in_junction or road.distance_to_junction is None \
            or road.distance_to_junction > 50.0 or not r.perception.ego.edge_id.startswith("in_"):
        return None
    if future(horizon) is None:  # left the simulation or episode over: unknown
        return None
    steps = [future(k * 0.5) for k in range(1, int(horizon / 0.5) + 1)]
    entered = any(s is not None and (s.perception.road.in_junction or not s.perception.ego.edge_id.startswith("in_"))
                  for s in steps)
    answer = "yes" if entered else "no"
    return Candidate("T5", f"Will you enter the intersection within the next {horizon:.0f} s?", ["yes", "no"], answer,
                     answer, {"distance": _r(road.distance_to_junction, 1)})


GENERATORS = {"S1": s1_nearest, "S2": s2_side, "S3": s3_count, "S4": s4_lane_change, "T1": t1_constant_speed,
              "T2": t2_time_to_reach, "T3": t3_arrival_order, "T4": t4_gap_trend, "T5": t5_junction_entry}


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #

def messages(r: DecisionStep, c: Candidate, v2v_cap: int | None = None) -> list[dict[str, str]]:
    user = (f"{render_prompt(r, v2v_cap=v2v_cap)}\n\nQuestion: {c.question}\nOptions: " + ", ".join(c.options)
            + f"\n\n{ANSWER_INSTRUCTION}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def test_episodes(splits_file: Path) -> list[str]:
    episodes = json.loads(Path(splits_file).read_text(encoding="utf-8"))["episodes"]
    return sorted(e for e, info in episodes.items() if info["split"] == "test")


def candidates(records: list[DecisionStep], seed: int, horizon: float, types: Iterable[str] = GENERATORS,
               generators: dict[str, Callable[..., Candidate | None]] = GENERATORS, v2v_cap: int | None = None
               ) -> dict[str, list[tuple[DecisionStep, Candidate]]]:
    """Every applicable question (of ``types``) of every record of one episode, by type.

    ``generators`` may extend the benchmark's with training-only question types (src/dataset/qa.py): the
    benchmark types come first in it, so their questions (and random draws) are the same either way.
    ``v2v_cap``: the generators that read the received claims see those of the capped prompt; the pairs keep the
    whole record (render them with ``messages(r, c, v2v_cap)``)."""
    cap = {} if v2v_cap is None else {"v2v_cap": v2v_cap}
    types = set(types)
    index = {(r.agent.id, round(r.time * 10)): r for r in records}
    out: dict[str, list] = defaultdict(list)
    for r in records:
        rng = random.Random(f"{seed}/{r.episode_id}/{r.agent.id}/{r.step}")

        def future(dt: float, r: DecisionStep = r) -> DecisionStep | None:
            return index.get((r.agent.id, round((r.time + dt) * 10)))

        for tid, gen in generators.items():
            if tid not in types:
                continue
            c = gen(r, rng, future=future, horizon=horizon, **cap)
            if c is not None:
                out[tid].append((r, c))
    return out


def select(pool: list[tuple[DecisionStep, Candidate]], qtype: QuestionType, per_type: int, rng: random.Random,
           used: set, max_per_agent: int, fits: Callable[[list[dict[str, str]]], int | None],
           types: dict[str, QuestionType] = TYPES, v2v_cap: int | None = None) -> list[dict[str, Any]]:
    """Balanced sample of one type: equal share per answer class, spread round-robin over the episodes."""
    by_class: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r, c in pool:
        by_class[c.cls][r.episode_id].append((r, c))
    share = per_type // len(qtype.classes)
    chosen, per_agent = [], Counter()
    for cls in qtype.classes:
        episodes = by_class.get(cls, {})
        queues = {e: rng.sample(items, len(items)) for e, items in sorted(episodes.items())}
        order = rng.sample(sorted(queues), len(queues))
        taken = 0
        while taken < share and any(queues.values()):
            for e in order:
                if taken >= share:
                    break
                while queues[e]:
                    r, c = queues[e].pop()
                    key = (r.episode_id, r.agent.id, r.step)
                    if key in used or per_agent[(r.episode_id, r.agent.id)] >= max_per_agent:
                        continue
                    msgs = messages(r, c, v2v_cap)
                    tokens = fits(msgs)
                    if tokens is None:
                        continue
                    used.add(key)
                    per_agent[(r.episode_id, r.agent.id)] += 1
                    chosen.append(_record(r, c, msgs, tokens, types))
                    taken += 1
                    break
    return chosen


def _record(r: DecisionStep, c: Candidate, msgs: list[dict[str, str]], tokens: int,
            types: dict[str, QuestionType] = TYPES) -> dict[str, Any]:
    t = types[c.type]
    return {
        "type": c.type, "dimension": t.dimension, "block": t.block, "scenario": r.scenario,
        "episode_id": r.episode_id, "agent_id": r.agent.id, "step": r.step, "time": r.time,
        "question": c.question, "options": c.options, "answer": c.answer, "answer_class": c.cls,
        "facts": c.facts, "prompt_tokens": tokens, "messages": msgs,
    }


def build(raw_dir: Path, splits_file: Path, *, seed: int, per_type: int, horizon: float, max_per_agent: int,
          fits: Callable[[list[dict[str, str]]], int | None], types: Iterable[str] = TYPES,
          progress: Callable[[str], None] = print, v2v_cap: int | None = None
          ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Questions (records with ``messages``) and the manifest of the benchmark (``v2v_cap``: capped prompts)."""
    episodes = test_episodes(splits_file)
    pools: dict[str, list] = defaultdict(list)
    for i, eid in enumerate(episodes, 1):
        scenario = eid.rsplit("_seed", 1)[0]
        ep = load_episode(Path(raw_dir) / scenario / eid)
        for tid, items in candidates(ep.records, seed, horizon, v2v_cap=v2v_cap).items():
            pools[tid].extend(items)
        progress(f"[{i}/{len(episodes)}] {eid}: {len(ep.records)} records")
    rng, used, questions = random.Random(seed), set(), []
    for tid in types:
        picked = select(pools[tid], TYPES[tid], per_type, rng, used, max_per_agent, fits, v2v_cap=v2v_cap)
        for k, q in enumerate(picked, 1):
            q["id"] = f"{tid}-{k:03d}"
        questions += picked
        progress(f"{tid}: {len(picked)} questions from {len(pools[tid])} candidates")
    manifest = {
        "version": VERSION, "seed": seed, "per_type": per_type, "horizon_s": horizon, "max_per_agent": max_per_agent,
        "test_episodes": episodes, "questions": len(questions),
        "types": {tid: {"dimension": t.dimension, "block": t.block, "title": t.title} for tid, t in TYPES.items()},
        "candidates": {tid: len(pools[tid]) for tid in types},
        "counts": {tid: dict(Counter(q["answer_class"] for q in questions if q["type"] == tid)) for tid in types},
        "by_scenario": {tid: dict(Counter(q["scenario"] for q in questions if q["type"] == tid)) for tid in types},
    }
    if v2v_cap is not None:
        manifest["v2v_cap"] = v2v_cap
    return questions, manifest
