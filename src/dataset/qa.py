"""Question-answering samples for multi-task fine-tuning (dataset 1.7.0, O3/O5).

A model fine-tuned on driving decisions alone answers any question about a scene with a driving decision
(round 0 of Phi-3: "stop" as the answer to "which vehicle is nearest?").  These samples teach it to read the
request: the same scenes of the **train** episodes, a question instead of the maneuver, and an answer in the
perception-reasoning-action Chain-of-Thought whose steps show the computation on the printed values:

    [observe]          the values the question needs, as the prompt prints them
    [assess_risk]      the comparisons / arithmetic on them
    [decide]           the conclusion
    <answer>{"answer": ...}</answer>

Against memorisation:

* only some question types are trained (``TRAIN_TYPES``); the others of the domain benchmark stay unseen, so the
  benchmark tells a learned procedure (it transfers) from a learned answer format;
* the question wording is paraphrased and never the benchmark's, and the options are shuffled;
* counterfactual twins: the same scene with one printed value changed so that the answer flips (gap, distance),
  so the answer cannot be guessed from the kind of scene.

The benchmark questions come from the test episodes; these come from the train (and val) episodes only.

Version 2.0.0 (``qa2`` in configs/dataset.yaml, model v3) adds two things against the "random answers" of v2 on
the held-out types, where it either fell back to the driving reasoning or applied the procedure of another type:

* **primitives** (``PRIMITIVES``, training only, never benchmark questions): the elementary operations that the
  held-out types compose, each asked alone, e.g. "which arm is on your right when you come from E?" and "from
  which arm does ag_x come?" (S2 needs both), "in which lane is ag_x?" and "are these vehicles all beyond their
  safe gap?" (S4), "which of two announced ETAs is smaller?" (T3 with the time of T2), "is the gap shrinking?"
  (T4 with the projection of T1), "how far do I travel in 3 s with my acceleration?" (T5).  The held-out types
  stay out of training, so the benchmark measures whether the model *composes* what it learned;
* **the question first**: every answer opens with ``[observe] Asked: ...``, the criterion of the question in
  plain words, so the steps that follow depend on the question and not on the kind of scene.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from src.agents.schema import DecisionStep, NeighborObservation, Relation, Topic
from src.benchmark import questions as Q
from src.dataset.io import load_episode

VERSION = "1.0.0"  # without primitives and restatement; 2.0.0 with them (build(..., version=...))
MAX_TWIN_DISTANCE = 250.0  # [m] to the junction / lane end in a counterfactual twin (the approaches are shorter)
KEEP = 12  # candidates kept per episode, type and answer class (the train split has ~440 000 scenes)

# Trained types: one reading/comparison and one count (spatial), one kinematic prediction and one time estimate
# (temporal).  Held out: S2 (geometry of the arms), S4 (lane-change room), T3 (arrival order) and the simulation
# block (T4, T5), whose answers are not computable from the scene.
TRAIN_TYPES = ("S1", "S3", "T1", "T2")
COUNTERFACTUAL_TYPES = ("S3", "T1", "T2")

PARAPHRASES = {  # never the benchmark wording (questions.py)
    "S1": ("Among the vehicles your sensors detect, which one is closest to you?",
           "Which detected vehicle has the smallest gap or distance to you?",
           "Looking at the sensor readings, which vehicle is the nearest one?"),
    "S3": ("Count the detected vehicles whose gap is below the safe gap shown for them: how many are there?",
           "How many sensed vehicles are nearer to you than their safe gap?",
           "For how many of the detected vehicles is the reported gap smaller than the safe gap?"),
    "T1": ("Assuming you and {v} both hold your present speeds, will your gap to {v} be below its safe gap in 3 s?",
           "At constant speeds, is the gap to {v} going to be under its safe gap 3 seconds from now?",
           "If neither you nor {v} changes speed, will you be closer to {v} than its safe gap 3 s from now?"),
    "T2": ("How much time do you need to reach {t} if you keep your current speed?",
           "Keeping your present speed, when will you arrive at {t}?",
           "At constant speed, how many seconds until you reach {t}?"),
    # primitives (training only)
    "P1": ("You approach the intersection from arm {arm}. Which arm is {where}?",
           "Coming from arm {arm}, which arm of the intersection lies {where}?",
           "Which arm is {where} when you drive towards the intersection from {arm}?"),
    "P2": ("According to its V2V crossing message, from which arm does {v} approach the intersection?",
           "Which arm is {v} coming from, as announced in its crossing message?",
           "From its V2V crossing claim, what is the approach arm of {v}?"),
    "P3": ("Which of {a} and {b} announced the smaller ETA in its V2V crossing message?",
           "Between {a} and {b}, whose announced ETA to the intersection is shorter?",
           "Comparing the ETAs in the crossing messages of {a} and {b}, which one is earlier?"),
    "P4": ("In which lane is {v}: your lane, the lane on your left or the lane on your right?",
           "Is {v} in your lane, in the left lane or in the right lane?",
           "Which lane does {v} occupy, relative to your own?"),
    "P5": ("Is every one of these vehicles farther from you than its safe gap: {v}?",
           "Are all of the following vehicles beyond their safe gap: {v}?",
           "Considering only {v}, is each of them farther than its safe gap?"),
    "P6": ("If you keep your current acceleration, how far will you travel in the next 3 s?",
           "Holding your present acceleration, what distance do you cover in 3 seconds?",
           "How many metres will you drive in the next 3 s at your current acceleration?"),
    "P7": ("Right now, is the distance to {v} getting smaller, getting larger or staying about the same?",
           "Is the gap between you and {v} currently shrinking, growing or steady?",
           "At this moment, are you and {v} getting closer, moving apart or keeping the distance?"),
}

# --------------------------------------------------------------------------- #
# Primitives: the elementary operations of the held-out types, asked one at a time (training only)
# --------------------------------------------------------------------------- #

SIDES = ("right", "left", "opposite")
WHERE = {"right": "on your right", "left": "on your left", "opposite": "opposite you"}  # in the question
WHERE_ME = {"right": "on my right", "left": "on my left", "opposite": "opposite me"}  # in the reasoning
DIST_BINS = (10.0, 25.0, 50.0)
DIST_LABELS = ("less than 10 m", "10 to 25 m", "25 to 50 m", "more than 50 m")
TREND_LABELS = ("getting smaller", "getting larger", "about the same")
LANE_LABELS = ("my lane", "left lane", "right lane")
LANE_OF = {Relation.LEAD: "my lane", Relation.FOLLOW: "my lane", Relation.LEFT_LEAD: "left lane",
           Relation.LEFT_FOLLOW: "left lane", Relation.RIGHT_LEAD: "right lane", Relation.RIGHT_FOLLOW: "right lane"}
AHEAD = {Relation.LEAD, Relation.LEFT_LEAD, Relation.RIGHT_LEAD}

PRIMITIVES = {
    t.id: t for t in (
        Q.QuestionType("P1", "spatial", "primitive", "arm on a given side of my approach", SIDES),
        Q.QuestionType("P2", "spatial", "primitive", "approach arm announced by a vehicle", Q.ARMS),
        Q.QuestionType("P3", "temporal", "primitive", "smaller of two announced ETAs", ("any",)),
        Q.QuestionType("P4", "spatial", "primitive", "lane of a detected vehicle", LANE_LABELS),
        Q.QuestionType("P5", "spatial", "primitive", "listed vehicles all beyond their safe gap", ("yes", "no")),
        Q.QuestionType("P6", "temporal", "primitive", "distance travelled in 3 s at constant acceleration",
                       DIST_LABELS),
        Q.QuestionType("P7", "temporal", "primitive", "gap shrinking or growing now", TREND_LABELS),
    )
}
ALL_TYPES = {**Q.TYPES, **PRIMITIVES}


def side_map(mine: str) -> dict[str, str]:
    """Arm on each side of a vehicle approaching from ``mine`` (the geometry of questions.s2_side)."""
    i = Q.ARMS.index(mine)
    return {"right": Q.ARMS[i - 1], "left": Q.ARMS[(i + 1) % 4], "opposite": Q.ARMS[(i + 2) % 4]}


def _approaching_from(r: DecisionStep) -> str | None:
    mine = r.perception.road.extras.get("origin")
    return mine if r.scenario == "unsignalized_intersection" and mine in Q.ARMS else None


def p1_arm_side(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    mine = _approaching_from(r)
    if mine is None:
        return None
    side = rng.choice(SIDES)
    sides = side_map(mine)
    return Q.Candidate("P1", PARAPHRASES["P1"][0].format(arm=mine, where=WHERE[side]), sorted(sides.values()), sides[side],
                       side, {"my_origin": mine, "side": side, "sides": sides})


def p2_claim_origin(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    if r.scenario != "unsignalized_intersection":
        return None
    claims = {m.sender: m.content for m in Q._messages(r)
              if m.topic == Topic.CROSSING and m.sender != r.agent.id and m.content.get("origin") in Q.ARMS}
    if not claims:
        return None
    v = rng.choice(sorted(claims))
    o = claims[v]["origin"]
    return Q.Candidate("P2", PARAPHRASES["P2"][0].format(v=v), list(Q.ARMS), o, o,
                       {"vehicle": v, "origin": o, "destination": claims[v].get("destination")})


def p3_eta_order(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    if r.scenario != "unsignalized_intersection":
        return None
    etas = {m.sender: m.content["eta"] for m in r.perception.inbox
            if m.topic == Topic.CROSSING and m.sender != r.agent.id and isinstance(m.content.get("eta"), (int, float))}
    pairs = [(a, b) for a in sorted(etas) for b in sorted(etas) if a < b and abs(etas[a] - etas[b]) >= 0.5]
    if not pairs:
        return None
    a, b = rng.choice(pairs)
    first = a if etas[a] < etas[b] else b
    return Q.Candidate("P3", PARAPHRASES["P3"][0].format(a=a, b=b), [a, b], first, "any",
                       {"etas": {a: etas[a], b: etas[b]}})


def p4_lane_of(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    ns = [n for n in r.perception.neighbors if n.relation in LANE_OF]
    if not ns:
        return None
    n = rng.choice(ns)
    lane = LANE_OF[n.relation]
    return Q.Candidate("P4", PARAPHRASES["P4"][0].format(v=n.id), list(LANE_LABELS), lane, lane,
                       {"vehicle": n.id, "relation": n.relation.value, "ahead": n.relation in AHEAD})


def p5_all_beyond(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    pairs = [(n.id, Q.shown_gap(n), Q.shown_safe(r, n)) for n in r.perception.neighbors]
    pairs = [(i, g, s) for i, g, s in pairs if g is not None and s is not None]
    if not pairs or any(abs(g - s) < 0.3 for _, g, s in pairs):
        return None
    chosen = sorted(rng.sample(pairs, rng.randint(1, min(3, len(pairs)))))
    answer = "yes" if all(g >= s for _, g, s in chosen) else "no"
    return Q.Candidate("P5", PARAPHRASES["P5"][0].format(v=_names([i for i, _, _ in chosen])), ["yes", "no"], answer,
                       answer, {"gaps": {i: [g, s] for i, g, s in chosen}})


def travel(v: float, a: float, horizon: float = 3.0) -> tuple[float, float | None]:
    """Distance in ``horizon`` s at constant acceleration, and the time of the stop if braking stops the car first."""
    if a < 0 and v + a * horizon < 0:
        return v * v / (2 * -a), v / -a
    return v * horizon + 0.5 * a * horizon ** 2, None


def p6_travel(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    e = r.perception.ego
    v, a = Q._r(e.speed, 2), Q._r(e.acceleration, 2)
    d, stop = travel(v, a)
    if any(abs(d - b) < 1.0 for b in DIST_BINS):
        return None
    label = DIST_LABELS[sum(d >= b for b in DIST_BINS)]
    return Q.Candidate("P6", PARAPHRASES["P6"][0], list(DIST_LABELS), label, label,
                       {"speed": v, "accel": a, "distance": round(d, 1), "stop_time": None if stop is None else round(stop, 1)})


def p7_trend(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    ns = [n for n in r.perception.neighbors if n.closing_speed is not None]
    if not ns:
        return None
    n = rng.choice(ns)
    c = Q._r(n.closing_speed, 2)
    if c >= 0.3:
        label = "getting smaller"
    elif c <= -0.3:
        label = "getting larger"
    elif abs(c) <= 0.05:
        label = "about the same"
    else:
        return None
    return Q.Candidate("P7", PARAPHRASES["P7"][0].format(v=n.id), list(TREND_LABELS), label, label,
                       {"vehicle": n.id, "closing": c})


PRIMITIVE_GENERATORS = {"P1": p1_arm_side, "P2": p2_claim_origin, "P3": p3_eta_order, "P4": p4_lane_of,
                        "P5": p5_all_beyond, "P6": p6_travel, "P7": p7_trend}
ALL_GENERATORS = {**Q.GENERATORS, **PRIMITIVE_GENERATORS}  # benchmark types first: their draws are unchanged


def _names(ids: list[str]) -> str:
    return ids[0] if len(ids) == 1 else ", ".join(ids[:-1]) + " and " + ids[-1]


# --------------------------------------------------------------------------- #
# Reasoning of each trained type: the computation on the printed values
# --------------------------------------------------------------------------- #

def _lead(r: DecisionStep) -> NeighborObservation | None:
    return next((n for n in r.perception.neighbors if n.relation == Relation.LEAD), None)


def _signed(x: float) -> str:
    return f"({x:.2f})" if x < 0 else f"{x:.2f}"


def _gap_text(g: float) -> str:
    return f"alongside (gap {g:.1f} m)" if g < 0 else f"gap {g:.1f} m"


def asked(r: DecisionStep, c: Q.Candidate) -> str:
    """The criterion of the question in plain words (first step of every answer from version 2.0.0)."""
    f = c.facts
    return {
        "S1": "the nearest of the vehicles in the options, by gap or distance",
        "S3": "how many detected vehicles have a gap below their safe gap",
        "T1": f"whether the gap to {_lead(r).id if c.type == 'T1' else ''} will be below its safe gap in 3 s at "
              f"constant speeds",
        "T2": f"the time to reach {'the end of my lane' if 'lane' in c.question else 'the junction'} at my current "
              f"speed",
        "P1": f"the arm {WHERE_ME.get(f.get('side'))} when I approach from {f.get('my_origin')}",
        "P2": f"the arm {f.get('vehicle')} approaches from, as its crossing message says",
        "P3": "which of the two announced ETAs is smaller",
        "P4": f"the lane of {f.get('vehicle')} relative to mine",
        "P5": "whether every listed vehicle is farther than its safe gap (yes only if all of them are)",
        "P6": "the distance I travel in 3 s at my current acceleration",
        "P7": f"whether the distance to {f.get('vehicle')} is shrinking or growing right now",
    }[c.type]


def reasoning(r: DecisionStep, c: Q.Candidate, restate: bool = False) -> list[tuple[str, str]]:
    """Typed steps from the question's facts (the values as the prompt prints them) to its answer.

    ``restate`` (version 2.0.0) opens with ``[observe] Asked: ...``; primitives always do."""
    steps = _steps(r, c)
    if restate or c.type in PRIMITIVES:
        steps = [("observe", f"Asked: {asked(r, c)}.")] + steps
    return steps


def _steps(r: DecisionStep, c: Q.Candidate) -> list[tuple[str, str]]:
    f = c.facts
    if c.type in PRIMITIVES:
        return _primitive_steps(r, c)
    if c.type == "S1":
        ranked = sorted(c.options, key=lambda i: f["measures"][i])
        listed = "; ".join(f"{i} {f['measures'][i]:.1f} m" for i in c.options)
        chain = " < ".join(f"{f['measures'][i]:.1f} m ({i})" for i in ranked)
        return [("observe", f"Gap or distance of the vehicles in the options: {listed}."),
                ("assess_risk", f"Ordered from the nearest: {chain}."),
                ("decide", f"The smallest is {f['measures'][ranked[0]]:.1f} m: {ranked[0]} is the nearest.")]
    if c.type == "S3":
        steps = [("observe", f"{len(f['gaps'])} detected vehicle(s) with a gap and a safe gap.")]
        below = []
        for i, (g, s) in f["gaps"].items():
            if g < s:
                below.append(i)
            steps.append(("assess_risk", f"{i}: {_gap_text(g)} {'<' if g < s else '>='} safe {s:.1f} m"
                                         f"{', closer than safe' if g < s else ''}."))
        k = len(below)
        steps.append(("decide", f"{k} vehicle(s) below the safe gap" + (f" ({', '.join(below)})" if below else "")
                      + f": the answer is {c.answer}."))
        return steps
    if c.type == "T1":
        n = _lead(r)
        verdict = "below" if c.answer == "yes" else "not below"
        return [("observe", f"{n.id} ahead: gap {f['gap']:.1f} m, safe gap {f['safe']:.1f} m, closing at "
                            f"{f['closing']:.2f} m/s."),
                ("assess_risk", f"In 3 s at constant speeds: {f['gap']:.1f} - 3 x {_signed(f['closing'])} = "
                                f"{f['gap_in_3s']:.1f} m, {'<' if c.answer == 'yes' else '>='} safe gap "
                                f"{f['safe']:.1f} m."),
                ("decide", f"The gap will be {verdict} the safe gap: {c.answer}.")]
    if c.type == "T2":
        target = "the end of my lane" if "lane" in c.question else "the junction"
        return [("observe", f"{f['distance']:.1f} m to {target}, my speed {f['speed']:.2f} m/s."),
                ("assess_risk", f"Time = distance / speed = {f['distance']:.1f} / {f['speed']:.2f} = "
                                f"{f['time']:.1f} s."),
                ("decide", f"{f['time']:.1f} s falls in '{c.answer}'.")]
    raise ValueError(f"no reasoning template for {c.type}")


def _primitive_steps(r: DecisionStep, c: Q.Candidate) -> list[tuple[str, str]]:
    f = c.facts
    if c.type == "P1":
        s, mine = f["sides"], f["my_origin"]
        return [("observe", f"I approach from {mine} (Context: origin={mine})."),
                ("assess_risk", f"Arms in clockwise order: N, E, S, W. Coming from {mine}, my right is the arm before "
                                f"{mine} ({s['right']}), my left the arm after it ({s['left']}), the opposite arm is "
                                f"{s['opposite']}."),
                ("decide", f"{WHERE_ME[f['side']].capitalize()}: {c.answer}.")]
    if c.type == "P2":
        dest = f" towards {f['destination']}" if f.get("destination") else ""
        return [("observe", f"{f['vehicle']}'s crossing message: origin {f['origin']}{dest}."),
                ("decide", f"{f['vehicle']} approaches from {f['origin']}.")]
    if c.type == "P3":
        (a, x), (b, y) = f["etas"].items()
        lo, hi = (x, y) if x < y else (y, x)
        return [("observe", f"Announced ETAs: {a} {x:.2f} s, {b} {y:.2f} s."),
                ("assess_risk", f"{lo:.2f} s < {hi:.2f} s."),
                ("decide", f"{c.answer} announced the smaller ETA.")]
    if c.type == "P4":
        where = "ahead of me" if f["ahead"] else "behind me"
        return [("observe", f"Sensors: {f['vehicle']} [{f['relation']}]."),
                ("assess_risk", f"[{f['relation']}] means {where} in {_lane_words(c.answer)}."),
                ("decide", f"{f['vehicle']} is in {_lane_words(c.answer)}: {c.answer}.")]
    if c.type == "P5":
        steps = []
        for i, (g, s) in f["gaps"].items():
            steps.append(("assess_risk", f"{i}: {_gap_text(g)} {'>=' if g >= s else '<'} safe {s:.1f} m, "
                                         f"{'beyond its safe gap' if g >= s else 'closer than its safe gap'}."))
        verdict = "all of them are beyond their safe gap" if c.answer == "yes" else "not all of them are beyond"
        return steps + [("decide", f"{verdict.capitalize()}: {c.answer}.")]
    if c.type == "P6":
        v, a, d = f["speed"], f["accel"], f["distance"]
        obs = ("observe", f"My speed {v:.2f} m/s, acceleration {a:.2f} m/s^2.")
        if f["stop_time"] is not None:
            calc = (f"Braking at {a:.2f} m/s^2 I stop after {v:.2f} / {-a:.2f} = {f['stop_time']:.1f} s, before 3 s: "
                    f"distance = v^2 / (2 x {-a:.2f}) = {v:.2f}^2 / {2 * -a:.2f} = {d:.1f} m.")
        else:
            calc = f"Distance = v x 3 + 0.5 x a x 3^2 = {v:.2f} x 3 + 0.5 x {_signed(a)} x 9 = {d:.1f} m."
        return [obs, ("assess_risk", calc), ("decide", f"{d:.1f} m falls in '{c.answer}'.")]
    if c.type == "P7":
        cs = f["closing"]
        meaning = ("positive: we are getting closer" if cs > 0 else "negative: we are moving apart" if cs < 0
                   else "zero: the distance does not change")
        if c.answer == "about the same":
            meaning = "within 0.05 m/s of zero: the distance stays about the same"
        return [("observe", f"{f['vehicle']}: closing {cs:.2f} m/s."),
                ("assess_risk", f"Closing speed {cs:.2f} m/s is {meaning}."),
                ("decide", f"The distance to {f['vehicle']} is {c.answer}.")]
    raise ValueError(f"no reasoning template for {c.type}")


def _lane_words(lane: str) -> str:
    return {"my lane": "my lane", "left lane": "the lane on my left", "right lane": "the lane on my right"}[lane]


def answer_text(steps: list[tuple[str, str]], answer: str) -> str:
    body = "\n".join(f"[{k}] {t}" for k, t in steps)
    return f"<reasoning>\n{body}\n</reasoning>\n<answer>{json.dumps({'answer': answer})}</answer>"


# --------------------------------------------------------------------------- #
# Wording and counterfactual twins
# --------------------------------------------------------------------------- #

def _slots(r: DecisionStep, c: Q.Candidate) -> dict[str, str]:
    """Values of the placeholders of the paraphrases of ``c``'s type."""
    f = c.facts
    if c.type == "T1":
        return {"v": _lead(r).id}
    if c.type == "T2":
        return {"t": "the end of your lane" if "lane" in c.question else "the junction"}
    if c.type == "P1":
        return {"arm": f["my_origin"], "where": WHERE[f["side"]]}
    if c.type == "P3":
        a, b = f["etas"]
        return {"a": a, "b": b}
    if c.type == "P5":
        return {"v": _names(list(f["gaps"]))}
    if c.type in ("P2", "P4", "P7"):
        return {"v": f["vehicle"]}
    return {}


def reword(r: DecisionStep, c: Q.Candidate, rng: random.Random, restate: bool = False) -> Q.Candidate:
    """Paraphrased question, shuffled options, the reasoning in the facts (popped when the sample is written)."""
    question = rng.choice(PARAPHRASES[c.type]).format(**_slots(r, c))
    options = rng.sample(c.options, len(c.options))
    new = Q.Candidate(c.type, question, options, c.answer, c.cls, dict(c.facts))
    new.facts["reasoning"] = reasoning(r, new, restate)
    return new


def _with_neighbor(r: DecisionStep, n: NeighborObservation, gap: float) -> DecisionStep:
    """``r`` with the gap of ``n`` changed (distance and TTC follow)."""
    ttc = gap / n.closing_speed if n.closing_speed is not None and n.closing_speed > 0 and gap > 0 else None
    changed = n.model_copy(update={"gap": round(gap, 2), "ttc": None if ttc is None else round(ttc, 2),
                                   "distance": round(n.distance + gap - n.gap, 2)})
    neighbors = [changed if m.id == n.id else m for m in r.perception.neighbors]
    return r.model_copy(update={"perception": r.perception.model_copy(update={"neighbors": neighbors})})


def twin(r: DecisionStep, c: Q.Candidate, rng: random.Random) -> DecisionStep | None:
    """The scene with one printed value changed so that the answer of ``c`` changes (None if not possible)."""
    if c.type == "T1":
        n, f = _lead(r), c.facts
        edge = f["safe"] + 3 * f["closing"]  # gap now at which the gap in 3 s equals the safe gap
        gap = edge + rng.uniform(1.0, 10.0) if c.answer == "yes" else edge - rng.uniform(1.0, 8.0)
        return _with_neighbor(r, n, gap) if gap > 1.0 else None
    if c.type == "S3":
        n_id = rng.choice(sorted(c.facts["gaps"]))
        g, s = c.facts["gaps"][n_id]
        n = next(m for m in r.perception.neighbors if m.id == n_id)
        if g < 0:
            return None
        gap = s + rng.uniform(1.0, 10.0) if g < s else s - rng.uniform(0.5, min(8.0, s - 0.5))
        return _with_neighbor(r, n, gap) if gap > 0.3 else None
    if c.type == "T2":
        v = c.facts["speed"]
        bins = [(lo, min(hi, MAX_TWIN_DISTANCE / v)) for lo, hi in ((1.0, 4.5), (5.5, 9.5), (10.5, 19.5), (20.5, 40.0))]
        others = [b for b, label in zip(bins, Q.TIME_LABELS) if label != c.answer and b[1] > b[0]]
        if not others:
            return None
        d = round(rng.uniform(*rng.choice(others)) * v, 1)
        road = r.perception.road
        field = "distance_to_lane_end" if road.distance_to_lane_end is not None else "distance_to_junction"
        new_road = road.model_copy(update={field: d})
        return r.model_copy(update={"perception": r.perception.model_copy(update={"road": new_road})})
    return None


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #

def split_episodes(splits_file: Path, split: str) -> list[str]:
    episodes = json.loads(Path(splits_file).read_text(encoding="utf-8"))["episodes"]
    return sorted(e for e, info in episodes.items() if info["split"] == split)


def _sample(q: dict[str, Any], kind: str) -> dict[str, Any]:
    steps = q["facts"].pop("reasoning")
    return {"id": f"qa-{q['type']}-{q['episode_id']}-{q['agent_id']}-{q['step']}{'-cf' if kind == 'twin' else ''}",
            "task": "qa", "kind": kind, "type": q["type"], "scenario": q["scenario"], "episode_id": q["episode_id"],
            "answer": q["answer"], "messages": q["messages"] + [{"role": "assistant",
                                                               "content": answer_text(steps, q["answer"])}]}


def build(raw_dir: Path, splits_file: Path, split: str, *, seed: int, per_type: int, counterfactual_share: float,
          max_per_agent: int, fits: Callable[[list[dict[str, str]]], int | None],
          types: tuple[str, ...] = TRAIN_TYPES, per_primitive: int | None = None, restate: bool = False,
          version: str = VERSION, progress: Callable[[str], None] = print) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chat samples (system, user, assistant) of the trained question types for the episodes of ``split``.

    ``types``: benchmark types of TRAIN_TYPES and primitives (``per_primitive`` each, default ``per_type``);
    ``restate``: every answer opens with the criterion of the question.  The defaults give version 1.0.0."""
    held_out = set(Q.TYPES) - set(TRAIN_TYPES)
    if held_out & set(types) or not set(types) <= set(ALL_TYPES):
        raise ValueError(f"trainable types are {TRAIN_TYPES} and {tuple(PRIMITIVES)}, not {types}")
    episodes = split_episodes(splits_file, split)
    pools: dict[str, list] = defaultdict(list)
    for i, eid in enumerate(episodes, 1):
        ep = load_episode(Path(raw_dir) / eid.rsplit("_seed", 1)[0] / eid)
        keep = random.Random(f"{seed}/keep/{eid}")
        for tid, items in Q.candidates(ep.records, seed, 3.0, types, ALL_GENERATORS).items():
            by_class = defaultdict(list)
            for r, c in items:
                by_class[c.cls].append((r, c))
            for group in by_class.values():
                for r, c in keep.sample(group, min(KEEP, len(group))):
                    pools[tid].append((r, reword(r, c, random.Random(f"{seed}/word/{eid}/{r.agent.id}/{r.step}"),
                                                 restate)))
        if i % 25 == 0 or i == len(episodes):
            progress(f"[{i}/{len(episodes)}] episodes read")
    rng, used, samples = random.Random(seed), set(), []
    counts: dict[str, Counter] = {}
    for tid in types:
        n = per_type if tid in Q.TYPES or per_primitive is None else per_primitive
        picked = Q.select(pools[tid], ALL_TYPES[tid], n, rng, used, max_per_agent, fits, ALL_TYPES)
        records = {(r.episode_id, r.agent.id, r.step): (r, c) for r, c in pools[tid]}
        twins = []
        if tid in COUNTERFACTUAL_TYPES:
            for q in rng.sample(picked, round(counterfactual_share * len(picked))):
                r, c = records[(q["episode_id"], q["agent_id"], q["step"])]
                t = _twin_question(r, c, tid, seed, fits, restate)
                if t is not None:
                    twins.append(t)
        samples += [_sample(q, "original") for q in picked] + [_sample(q, "twin") for q in twins]
        counts[tid] = Counter(q["answer_class"] for q in picked + twins)
        progress(f"{tid}: {len(picked)} questions + {len(twins)} counterfactual twins from {len(pools[tid])} candidates")
    rng.shuffle(samples)
    trained = [t for t in types if t in Q.TYPES]
    manifest = {"version": version, "split": split, "seed": seed, "per_type": per_type,
                "counterfactual_share": counterfactual_share, "train_types": trained,
                "held_out_types": [t for t in Q.TYPES if t not in trained], "episodes": len(episodes),
                "samples": len(samples), "candidates": {t: len(pools[t]) for t in types},
                "kinds": dict(Counter(s["kind"] for s in samples)),
                "answers": {t: dict(c) for t, c in counts.items()}}
    if per_primitive is not None or restate:
        manifest.update({"primitives": [t for t in types if t in PRIMITIVES], "per_primitive": per_primitive,
                         "restate": restate})
    return samples, manifest


def _twin_question(r: DecisionStep, c: Q.Candidate, tid: str, seed: int,
                   fits: Callable[[list[dict[str, str]]], int | None], restate: bool = False) -> dict[str, Any] | None:
    """The question of ``c`` on the counterfactual scene, same wording and option order, flipped answer."""
    rng = random.Random(f"{seed}/twin/{r.episode_id}/{r.agent.id}/{r.step}")
    r2 = twin(r, c, rng)
    if r2 is None:
        return None
    raw = Q.GENERATORS[tid](r2, random.Random(0), future=lambda dt: None, horizon=3.0)
    if raw is None or raw.answer == c.answer:
        return None
    c2 = Q.Candidate(tid, c.question, [o for o in c.options], raw.answer, raw.cls, dict(raw.facts))
    if set(c2.options) != set(raw.options):
        return None
    c2.facts["reasoning"] = reasoning(r2, c2, restate)
    msgs = Q.messages(r2, c2)
    tokens = fits(msgs)
    if tokens is None:
        return None
    return Q._record(r2, c2, msgs, tokens)
