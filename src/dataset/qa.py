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

Version 3.0.0 (``qa3``, model v4) targets the two held-out types on which v3 stayed near chance (benchmark v3: S2
0.22, T5 0.53), with operations that v3 had never seen (see reports/quality/qa3):

* **P8**, the inverse of P1: given my arm and another arm, on which *side* is it (v3 answered S2 with the arm, P2);
* **P9**, the full composition behind S2: my arm from ``Context: origin=``, the other arm from the ``origin`` field
  of the crossing message, then the rotation; like S2 on any segment, with wordings anchored to "the arm you came
  in from"; balanced over the 12 configurations (my arm x side); a third of the scenes with neutral vehicle ids
  (``veh_NN``, row id suffix ``-nid``), because ``ag_N_7`` names the arm and the id would answer the question;
* **P10**, kinematic reachability: do I reach the end of my lane (the junction entry) within H s at my current
  acceleration, with the stop when braking; H = 2..5 s, balanced over answer x regime x horizon;
* **P11**, the actual entry into the intersection within H s, as observed in the episode, only where the
  printed fields determine it (``entry_evidence``: committed; queued behind a stopped vehicle; far short of the
  line; a conflicting claim with priority by the protocol; a free path inside the stopping distance): the other
  scenes are not determinable from the prompt and are left out, not labelled; each class spread over distance x
  kinematic margin, so that neither "near" nor "within reach" alone means "yes";
* **contrast pairs**: a share of the P9 (P11) scenes also asked as P2 (P10), so the same context gets two
  questions with different answers (an arm against a side; kinematic reach against the actual entry); first the
  scenes where the id does not name the arm (P9) and where the line is within reach but not entered (P11).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Callable

from src.agents.policies.common import MAX_DECEL
from src.agents.policies.intersection import (CLAIM_TTL, ETA_MARGIN, STARVATION_WAIT, Claim, has_priority,
                                              movements_conflict, well_formed_claim)
from src.agents.reasoning import name_list
from src.agents.schema import DecisionStep, NeighborObservation, Relation, Topic
from src.benchmark import questions as Q
from src.dataset.io import load_episode

VERSION = "1.0.0"  # without primitives and restatement; 2.0.0 with them, 3.0.0 with P8-P11, 4.0.0 with the P10/P11 distances named (build(..., version=...))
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
    # version 3.0.0 (training only): the answer is a side, a yes/no; never an arm unless the question asks for one
    "P8": ("You come from arm {arm}. Is arm {other} on your right, on your left or opposite you?",
           "Approaching from {arm}, on which side of you does arm {other} lie?",
           "Taking {arm} as your approach arm, where is arm {other} relative to you: right, left or opposite?",
           "Arm {other} of the intersection: is it to your right, to your left or straight across, when you drive "
           "in from {arm}?"),
    "P9": ("Taking the arm you came in from as reference, from which side does {v} come: right, left or opposite?",
           "{v} has announced its crossing. Seen from the arm you entered on, does it come from the right, from the "
           "left or from straight across?",
           "Relative to the arm you came from, is the arm of {v} on your right, on your left or opposite you?",
           "Which side of your entry arm does {v} come from, according to its crossing message?",
           "Combine the arm you came in from with the crossing message of {v}: on which side of you is its arm?"),
    "P10": ("Keeping your current acceleration (and staying at rest once you stop), will you reach {target} within "
            "{h} s?",
            "Purely from your speed and acceleration, can you get to {target} within the next {h} seconds?",
            "If your acceleration stays as it is, do you cover the distance to {target} in {h} s or less?",
            "Kinematically, is {target} within reach in {h} s at your present acceleration?"),
    "P11": ("Taking into account the crossing protocol and the traffic around you, will you actually be inside the "
            "intersection at some moment of the next {h} s?",
            "Within {h} seconds from now, will you have passed the end of your approach lane and got into the "
            "intersection?",
            "Given your commitment, the vehicles ahead of you and those with priority, do you get into the junction "
            "during the next {h} s?",
            "Will your car have moved into the junction area at any point in the coming {h} seconds?"),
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

# Version 3.0.0: balancing classes are configurations, not only answers (my arm x side; answer x kinematic regime;
# answer x the printed evidence that determines the entry)
CONFIGS = tuple(f"{m}-{s}" for m in Q.ARMS for s in SIDES)
REGIMES = ("accelerating", "constant", "braking", "stopping")  # stopping: braking to rest within the horizon
REACH_HORIZONS = (2.0, 3.0, 4.0, 5.0)
REACH_CLASSES = tuple(f"{a}-{g}-{h:g}" for a in ("yes", "no") for g in REGIMES for h in REACH_HORIZONS)  # the horizon
#   too: balanced on the answer alone, short horizons would mostly mean "no" and long ones "yes"
# P11: answer x the printed evidence; "-reach": kinematically the line is within reach, yet the vehicle does not
# enter (queued behind a stopped vehicle, or yielding) -- the cases where reachability and entry differ
ENTRY_SHARES = {"yes-committed": 0.28, "yes-free": 0.22, "no-far-short": 0.10, "no-queue": 0.08,
                "no-queue-reach": 0.07, "no-yield": 0.10, "no-yield-reach": 0.15}
ENTRY_HORIZONS = (2.0, 3.0)  # the rules of entry_evidence keep a precision >= 0.95 on train and val up to 3 s
REACH_MARGIN = 1.0           # [m] near-ties of the reachability are left out
FAR_SHORT = 10.0             # [m] short of the line at the current acceleration: does not enter
YIELD_MAX_MARGIN = 5.0       # [m] a yield is attributed only while reach - distance stays below this: beyond,
#   a vehicle that could overshoot the line by more may not stop (precision of the rule < 0.92, reports/quality/qa3)
MIN_GAP_S = 2.0             # [s] between two P11 scenes of the same vehicle (no near-duplicate pairs)
DISTANCE_BAND = 10.0         # [m] P11 spreads each class over bands of distance x margin reach - distance, so
MARGIN_BINS = (-10.0, -5.0, -1.0, 1.0, 2.0, 3.0, 5.0, 10.0)  # that neither "near" nor "reachable" means "yes"
MAX_REACH_DISTANCE = 60.0    # [m] to the end of the lane in a P10 question
NEUTRAL_ID_SHARE = 1 / 3     # of the P9 scenes (and their P2 contrast) shown with neutral vehicle ids
FROM_SIDE = {"right": "my right", "left": "my left", "opposite": "the arm opposite me"}
PRIMITIVES.update({
    t.id: t for t in (
        Q.QuestionType("P8", "spatial", "primitive", "side of a given arm from my approach (inverse of P1)", CONFIGS),
        Q.QuestionType("P9", "spatial", "primitive", "side of a vehicle from my arm and its crossing message",
                       CONFIGS),
        Q.QuestionType("P10", "temporal", "primitive", "end of the lane within reach in H s at the current "
                                                       "acceleration", REACH_CLASSES),
        Q.QuestionType("P11", "temporal", "primitive", "actual entry into the intersection within H s, determinable "
                                                       "cases", tuple(ENTRY_SHARES)),
    )
})
CONTRAST = {"P9": "P2", "P11": "P10"}  # the same scene asked both ways (version 3.0.0)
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


def p2_claim_origin(r: DecisionStep, rng: random.Random, v2v_cap: int | None = None, **_) -> Q.Candidate | None:
    if r.scenario != "unsignalized_intersection":
        return None
    claims = {m.sender: m.content for m in Q._messages(r, v2v_cap)
              if m.topic == Topic.CROSSING and m.sender != r.agent.id and m.content.get("origin") in Q.ARMS}
    if not claims:
        return None
    v = rng.choice(sorted(claims))
    o = claims[v]["origin"]
    return Q.Candidate("P2", PARAPHRASES["P2"][0].format(v=v), list(Q.ARMS), o, o,
                       {"vehicle": v, "origin": o, "destination": claims[v].get("destination")})


def p3_eta_order(r: DecisionStep, rng: random.Random, v2v_cap: int | None = None, **_) -> Q.Candidate | None:
    if r.scenario != "unsignalized_intersection":
        return None
    etas = {m.sender: m.content["eta"] for m in Q._inbox(r, v2v_cap)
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


def side_of(mine: str, other: str) -> str | None:
    """Side of arm ``other`` for a vehicle approaching from ``mine`` (inverse of side_map; None for the same arm)."""
    return next((s for s, arm in side_map(mine).items() if arm == other), None)


def _on_approach(r: DecisionStep) -> str | None:
    """My arm, only while I am still on it (approach lane): afterwards "on my right" would no longer be physical."""
    mine = _approaching_from(r)
    road = r.perception.road
    on_approach = road.extras.get("segment") == "approach" and r.perception.ego.edge_id.startswith("in_")
    return mine if mine and on_approach else None


def p8_side_of_arm(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    mine = _on_approach(r)
    if mine is None:
        return None
    side = rng.choice(SIDES)
    other = side_map(mine)[side]
    return Q.Candidate("P8", PARAPHRASES["P8"][0].format(arm=mine, other=other), list(SIDES), side, f"{mine}-{side}",
                       {"my_origin": mine, "other_arm": other, "side": side, "sides": side_map(mine)})


def latest_claims(r: DecisionStep, v2v_cap: int | None = None) -> dict[str, Any]:
    """The latest crossing message of every other sender, inbox and memory, as the prompt prints them
    (``v2v_cap``: as the capped prompt prints them in full)."""
    latest: dict[str, Any] = {}
    for m in Q._messages(r, v2v_cap):
        if m.topic == Topic.CROSSING and m.sender != r.agent.id and (
                m.sender not in latest or m.timestamp > latest[m.sender].timestamp):
            latest[m.sender] = m
    return latest


def p9_vehicle_side(r: DecisionStep, rng: random.Random, v2v_cap: int | None = None, **_) -> Q.Candidate | None:
    """S2's composition on a train scene: my arm (Context), its arm (crossing message), the rotation.

    Like S2, on any segment and for any sender of a crossing message: the reference is the arm I came from and
    the arm it came from, and the wordings say so ("the arm you came in from"), so they stay true after a turn."""
    mine = _approaching_from(r)
    if mine is None:
        return None
    arms = {s: m.content.get("origin") for s, m in latest_claims(r, v2v_cap).items()}
    arms = {s: o for s, o in arms.items() if o in Q.ARMS and o != mine}  # same arm: no side (queue), as in S2
    if not arms:
        return None
    v = rng.choice(sorted(arms))
    other, side = arms[v], side_of(mine, arms[v])
    return Q.Candidate("P9", PARAPHRASES["P9"][0].format(v=v), list(SIDES), side, f"{mine}-{side}",
                       {"my_origin": mine, "vehicle": v, "other_origin": other, "side": side, "sides": side_map(mine),
                        "segment": r.perception.road.extras.get("segment"),
                        "id_names_arm": re.match(rf"ag_(?:sync_)?{other}(?:_|$)", v) is not None})


_VEHICLE_ID = re.compile(r"\b(?:ag|bg)_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*\b")


def neutral_ids(r: DecisionStep, rng: random.Random) -> tuple[DecisionStep, dict[str, str]]:
    """``r`` with every vehicle id replaced by a neutral one (veh_<n>) everywhere: sensors, messages, memory.

    Ids are opaque labels for the protocol (only the last tie-break compares them, never used here), but in the
    simulation ``ag_N_7`` happens to name the arm: with neutral ids the arm can only come from the message."""
    text = r.model_dump_json()
    ids = sorted(set(_VEHICLE_ID.findall(text)))
    numbers = rng.sample(range(10, max(100, 10 + 2 * len(ids))), len(ids))
    mapping = {old: f"veh_{n}" for old, n in zip(ids, numbers)}
    renamed = _VEHICLE_ID.sub(lambda m: mapping[m.group(0)], text)
    return DecisionStep.model_validate_json(renamed), mapping


def _lane_target(r: DecisionStep) -> tuple[str, float] | None:
    """What P10 asks to reach and its distance as printed: the junction entry or the end of the merging lane."""
    road = r.perception.road
    if r.scenario == "unsignalized_intersection" and not road.in_junction and road.distance_to_junction is not None \
            and r.perception.ego.edge_id.startswith("in_"):
        return "the end of your approach lane (where the intersection begins)", Q._r(road.distance_to_junction, 1)
    if r.scenario == "lane_merge" and road.extras.get("on_acceleration_lane") and road.distance_to_lane_end is not None:
        return "the end of your lane", Q._r(road.distance_to_lane_end, 1)
    return None


def regime(a: float, stop: float | None) -> str:
    return "stopping" if stop is not None else "braking" if a <= -0.1 else "accelerating" if a >= 0.1 else "constant"


def shown(x: float, nd: int = 1) -> float:
    """``x`` rounded half up as printed in the reasoning (83.35 -> 83.4, not the binary-float 83.3)."""
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _kinematics(v: float, a: float, h: float) -> dict[str, Any] | None:
    """Distance in ``h`` s with the stop at rest, as printed; None for a car at rest that stays at rest, or a stop
    that the printed values would put at the horizon itself."""
    if v < 0.05 and a <= 0.0:
        return None
    reach, stop = travel(v, a, h)
    if stop is not None and shown(stop, 2) >= h:
        return None
    return {"speed": v, "accel": a, "horizon": h, "reach": shown(reach), "stop_time": None if stop is None else shown(stop, 2)}


def reach_candidate(r: DecisionStep, h: float) -> Q.Candidate | None:
    """P10 with horizon ``h``: distance covered at the current acceleration (stopping at rest) against the distance."""
    target = _lane_target(r)
    if target is None or target[1] > MAX_REACH_DISTANCE:
        return None
    e = r.perception.ego
    k = _kinematics(Q._r(e.speed, 2), Q._r(e.acceleration, 2), h)
    d = target[1]
    if k is None or abs(k["reach"] - d) < REACH_MARGIN:
        return None
    answer = "yes" if k["reach"] >= d else "no"
    return Q.Candidate("P10", PARAPHRASES["P10"][0].format(target=target[0], h=f"{h:g}"), ["yes", "no"], answer,
                       f"{answer}-{regime(k['accel'], k['stop_time'])}-{h:g}", {"target": target[0], "distance": d, **k})


def p10_reach(r: DecisionStep, rng: random.Random, **_) -> Q.Candidate | None:
    return reach_candidate(r, rng.choice(REACH_HORIZONS))


def _my_claim(r: DecisionStep) -> Any | None:
    sent = [m for m in r.belief.sent if m.topic == Topic.CROSSING and well_formed_claim(m.content)]
    return max(sent, key=lambda m: m.timestamp) if sent else None


def entry_evidence(r: DecisionStep, h: float) -> dict[str, Any] | None:
    """Whether the printed fields determine that ego enters the intersection within ``h`` s, and from what.

    All comparisons on the values as printed.  Rules in order, each with its precision against the observed entry
    (reports/quality/qa3):
    * committed (Memory committed=true) and reaching the line at the current acceleration: yes;
    * queued behind a vehicle stopped before the line: no;
    * more than FAR_SHORT m short of the line at the current acceleration: no;
    * moving, not committed, my last claim "approaching", nobody ahead before the line, and a fresh conflicting
      claim (not committed) that has priority over mine by the protocol (has_priority: emergency, waiting time,
      ETA more than ETA_MARGIN s earlier), and the line not overshot by YIELD_MAX_MARGIN m or more: no (yield);
    * free path: moving, not committed, nobody ahead before the line, no crossing vehicle sensed, no fresh
      conflicting claim with priority over mine, within my stopping distance (where the policy commits) and the
      line within reach: yes.
    None: not determinable from the prompt (it depends on what the others will do), so no training label."""
    road, e = r.perception.road, r.perception.ego
    d, v, a = Q._r(road.distance_to_junction, 1), Q._r(e.speed, 2), Q._r(e.acceleration, 2)
    k = _kinematics(v, a, h)
    if k is None:
        if not (v < 0.05 and a <= 0.0):
            return None
        k = {"speed": v, "accel": a, "horizon": h, "reach": 0.0, "stop_time": None, "at_rest": True}
    facts = r.belief.facts if r.belief is not None else {}
    base = {"distance": d, **k, "committed": bool(facts.get("committed"))}
    reach = k["reach"]
    if facts.get("committed"):
        return {**base, "rule": "committed", "prediction": "yes"} if reach >= d + REACH_MARGIN else None
    lead = next((n for n in r.perception.neighbors if n.relation == Relation.LEAD), None)
    lead_before = lead is not None and lead.gap is not None and Q.shown_gap(lead) < d
    if lead_before and Q.shown_gap(lead) >= 0 and Q._r(lead.speed, 2) < 0.5:
        return {**base, "rule": "queue", "prediction": "no", "lead": lead.id, "lead_gap": Q.shown_gap(lead),
                "lead_speed": Q._r(lead.speed, 2)}
    if reach <= d - FAR_SHORT:
        return {**base, "rule": "far-short", "prediction": "no"}
    if k["speed"] < 0.5 or r.belief is None or lead_before:
        return None
    mine = (road.extras.get("origin"), road.extras.get("destination"))
    claim = _my_claim(r)
    if claim is None or None in mine:
        return None
    me = Claim.from_message(claim)
    first, tie = [], False
    for s, m in sorted(latest_claims(r).items()):
        c = m.content
        if r.time - m.timestamp > CLAIM_TTL or c.get("status") == "cleared" or not well_formed_claim(c) \
                or not movements_conflict(mine, (c["origin"], c["destination"])):
            continue
        other = Claim.from_message(m)
        goes_first, why = has_priority(other, me, "mine")
        tie |= "tie broken by vehicle id" in why  # an arbitrary label, not a rule to learn: no free path
        if goes_first:
            first.append({"vehicle": s, "origin": c["origin"], "destination": c["destination"], "eta": c["eta"],
                          "committed": bool(c.get("committed")), "why": _priority_text(why, other, me)})
    blockers = [b for b in first if not b["committed"] and b["eta"] < me.eta - ETA_MARGIN]
    mine_text = {"my_eta": me.eta, "my_path": list(mine), "my_status": claim.content.get("status")}
    if blockers and claim.content.get("status") == "approaching" and reach < d + YIELD_MAX_MARGIN \
            and abs(reach - d) >= REACH_MARGIN:
        return {**base, **mine_text, "rule": "yield", "prediction": "no", "blockers": blockers[:3]}
    sensed = [n.id for n in r.perception.neighbors if n.relation == Relation.OTHER]
    stopping = shown(k["speed"] ** 2 / (2 * MAX_DECEL) + 2.0, 2)  # as printed: the comparison reads true
    if not first and not tie and not sensed and d < stopping and reach >= d + REACH_MARGIN:
        return {**base, **mine_text, "rule": "free", "prediction": "yes", "stopping": stopping}
    return None


def _priority_text(why: str, other: Claim, me: Claim) -> str:
    """has_priority's reason with the values as the prompt prints them (ETA 2 decimals, waiting 1 decimal) and
    the comparison written out, so that the numbers in the reasoning are those of the prompt."""
    if why.startswith("it arrives first"):
        return (f"it arrives first: its ETA {other.eta:.2f} s, mine {me.eta:.2f} s, {me.eta:.2f} - {other.eta:.2f} = "
                f"{shown(me.eta - other.eta, 2):.2f} s, more than {ETA_MARGIN:g} s")
    if why.startswith("it has been waiting longer"):
        return (f"we have both waited at least {STARVATION_WAIT:g} s and it has waited longer: {other.waited:.1f} s "
                f"against my {me.waited:.1f} s, more than {ETA_MARGIN:g} s apart")
    if why.startswith("it has been waiting for"):
        return (f"it has waited {other.waited:.1f} s, at least {STARVATION_WAIT:g} s, and I {me.waited:.1f} s "
                f"(anti-starvation rule)")
    return why  # emergency, committed: no number


def p11_entry(r: DecisionStep, rng: random.Random, future: Callable[[float], DecisionStep | None],
              v2v_cap: int | None = None, **_) -> Q.Candidate | None:
    """T5's question on a train scene, labelled by the observed entry, kept only where the prompt determines it."""
    h = rng.choice(ENTRY_HORIZONS)
    observed = Q.t5_junction_entry(r, rng, future=future, horizon=h)
    if observed is None:
        return None
    why = entry_evidence(r, h)
    if why is None or why["prediction"] != observed.answer:  # undetermined, or one of the rare exceptions
        return None
    if v2v_cap is not None and any(b["vehicle"] not in latest_claims(r, v2v_cap) for b in why.get("blockers", ())):
        return None  # the answer would name a vehicle whose claim the capped prompt does not show in full
    reachable = why["reach"] >= why["distance"] + REACH_MARGIN
    cls = f"{observed.answer}-{why['rule']}" + ("-reach" if observed.answer == "no" and reachable else "")
    if cls not in ENTRY_SHARES:  # e.g. far-short can never be within reach
        return None
    return Q.Candidate("P11", PARAPHRASES["P11"][0].format(h=f"{h:g}"), ["yes", "no"], observed.answer, cls, why)


PRIMITIVE_GENERATORS = {"P1": p1_arm_side, "P2": p2_claim_origin, "P3": p3_eta_order, "P4": p4_lane_of,
                        "P5": p5_all_beyond, "P6": p6_travel, "P7": p7_trend,
                        # version 3.0.0, after the others: the draws of P1-P7 are unchanged
                        "P8": p8_side_of_arm, "P9": p9_vehicle_side, "P10": p10_reach, "P11": p11_entry}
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
        "P8": f"the side (right, left or opposite) of arm {f.get('other_arm')} when I approach from "
              f"{f.get('my_origin')}: a side, not an arm",
        "P9": f"the side (right, left or opposite) from which {f.get('vehicle')} comes, seen from the arm I came in "
              f"from: a side, not its arm",
        "P10": f"whether at my current acceleration I reach {_my(f.get('target', ''))} within {f.get('horizon', 0):g} s: "
               f"reaching that point, not crossing anything",
        "P11": f"whether I will actually enter the intersection (pass the end of my approach lane) within "
               f"{f.get('horizon', 0):g} s, with the crossing protocol: entering it, not crossing it to the exit",
    }[c.type]


def _my(target: str) -> str:
    return target.replace("your", "my")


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
    if c.type == "P8":
        return [("observe", f"My arm {f['my_origin']}, the other arm {f['other_arm']} (both in the question)."),
                ("assess_risk", _rotation(f["my_origin"], f["sides"])),
                ("assess_risk", f"{f['other_arm']} is the arm {WHERE_ME[c.answer]}."),
                ("decide", f"Arm {f['other_arm']} is {WHERE_ME[c.answer]}: {c.answer}.")]
    if c.type == "P9":
        past = "" if f.get("segment") in (None, "approach") else " (I am past the line: the reference stays the arm I came from)"
        return [("observe", f"My arm: Context origin={f['my_origin']}{past}."),
                ("observe", f"{f['vehicle']}'s crossing message: origin {f['other_origin']} (the message field, not "
                            f"the id)."),
                ("assess_risk", _rotation(f["my_origin"], f["sides"])),
                ("assess_risk", f"{f['other_origin']} is the arm {WHERE_ME[c.answer]}."),
                ("decide", f"{f['vehicle']} comes from {FROM_SIDE[c.answer]}: {c.answer}.")]
    if c.type == "P10":
        d, reach = f["distance"], f["reach"]
        return [("observe", f"{d:.1f} m to {_my(f['target'])}, my speed {f['speed']:.2f} m/s, acceleration "
                            f"{f['accel']:.2f} m/s^2."),
                ("assess_risk", _travel_text(f)),
                ("assess_risk", f"{_cmp(reach, d, '>=' if reach >= d else '<', _my(f['target']))}: "
                                f"{'I get there' if reach >= d else 'I stop short of it'} within {f['horizon']:g} s."),
                ("decide", f"{'Within' if c.answer == 'yes' else 'Not within'} reach in {f['horizon']:g} s: {c.answer}.")]
    if c.type == "P11":
        return _entry_steps(f, c.answer)
    raise ValueError(f"no reasoning template for {c.type}")


def _rotation(mine: str, s: dict[str, str]) -> str:
    return (f"Arms in clockwise order: N, E, S, W. Coming from {mine}, my right is the arm before {mine} ({s['right']}), "
            f"my left the arm after it ({s['left']}), the opposite arm is {s['opposite']}.")


def _travel_text(f: dict[str, Any]) -> str:
    """Distance in the horizon at constant acceleration, or the stop when braking ends before it (P6 with H s)."""
    v, a, h, x = f["speed"], f["accel"], f["horizon"], f["reach"]
    if f.get("at_rest"):
        return f"I am at rest ({v:.2f} m/s) and not accelerating ({a:.2f} m/s^2): in {h:g} s I cover {x:.1f} m."
    if f["stop_time"] is not None:
        return (f"Braking at {a:.2f} m/s^2 I stop after {v:.2f} / {-a:.2f} = {f['stop_time']:.2f} s, before {h:g} s: "
                f"distance = v^2 / (2 x {-a:.2f}) = {v:.2f}^2 / {2 * -a:.2f} = {x:.1f} m.")
    return f"Distance in {h:g} s = v x {h:g} + 0.5 x a x {h:g}^2 = {v:.2f} x {h:g} + 0.5 x {_signed(a)} x {h * h:g} = {x:.1f} m."


# version 4.0.0: the P10/P11 comparisons name the two distances.  "40.0 m >= 25.0 m: I get there" (3.0.0) left
# implicit what was compared, and its reading order (the larger value wins) carried over to T3, where the smaller
# time wins (reports/benchmark/phi3_cot_v4/analisi_T3_T4.md); set by build() from the version
_NAMED_DISTANCES = False


def _cmp(reach: float, d: float, op: str, what: str) -> str:
    """The comparison of the distance I cover with the distance to ``what``; ``op`` is the one 3.0.0 printed."""
    if not _NAMED_DISTANCES:
        return f"{reach:.1f} m {op} {d:.1f} m"
    return (f"distance I cover {reach:.1f} m, distance to {what} {d:.1f} m: the distance I cover is "
            f"{'not shorter' if op == '>=' else 'shorter'}")


def _entry_steps(f: dict[str, Any], answer: str) -> list[tuple[str, str]]:
    d, reach, h = f["distance"], f["reach"], f["horizon"]
    obs = ("observe", f"{d:.1f} m to the end of my approach lane, my speed {f['speed']:.2f} m/s, acceleration "
                      f"{f['accel']:.2f} m/s^2; Memory: committed={'true' if f['committed'] else 'false'}.")
    calc = ("assess_risk", _travel_text(f))
    rule = f["rule"]
    if rule == "committed":
        return [obs, ("recall", "I am committed to crossing: a committed vehicle does not stop before the line."), calc,
                ("assess_risk", f"{_cmp(reach, d, '>=', 'the end of my lane')}: I reach the end of my lane within {h:g} s."),
                ("decide", f"I will enter the intersection within {h:g} s: {answer}.")]
    if rule == "queue":
        blocked = (f"{f['lead']} is stopped {f['lead_gap']:.1f} m ahead, before the line ({d:.1f} m): I am queued behind "
                   f"it and cannot pass it.")
        return [obs, ("observe", f"{f['lead']} [lead] gap {f['lead_gap']:.1f} m, speed {f['lead_speed']:.2f} m/s."), calc,
                ("assess_risk", (f"{_cmp(reach, d, '>=', 'the line')}: kinematically I could reach the line, but " + blocked[0].lower()
                                 + blocked[1:]) if reach >= d else blocked),
                ("decide", f"I will not enter the intersection within {h:g} s: {answer}.")]
    if rule == "far-short":
        return [obs, calc,
                ("assess_risk", f"{_cmp(reach, d, '<', 'the line')}: at my current acceleration I stay {d - reach:.1f} m short of "
                                f"the line, more than {FAR_SHORT:g} m."),
                ("decide", f"I cannot get to the intersection within {h:g} s: {answer}.")]
    if rule == "yield":
        mo, md = f["my_path"]
        who = [b["vehicle"] for b in f["blockers"]]
        lines = [obs, ("observe", f"Nobody ahead of me before the line. My last crossing claim: {mo}->{md}, ETA "
                                  f"{f['my_eta']:.2f} s, approaching.")]
        for b in f["blockers"]:
            lines.append(("infer_intent", f"{b['vehicle']} ({b['origin']}->{b['destination']}, not committed, ETA "
                                          f"{b['eta']:.2f} s) crosses my path and goes before me: {b['why']}."))
        lines.append(calc)
        lines.append(("assess_risk", (f"{_cmp(reach, d, '>=', 'the line')}: kinematically I could reach the line, but I am not "
                                      f"committed and must let {name_list(who)} cross first." if reach >= d else
                                      f"{_cmp(reach, d, '<', 'the line')}: I do not reach the line, and I must let "
                                      f"{name_list(who)} cross first.")))
        lines.append(("decide", f"I yield: I will not enter the intersection within {h:g} s: {answer}."))
        return lines
    if rule == "free":
        mo, md = f["my_path"]
        return [obs, ("observe", f"Nobody ahead of me before the line, no crossing vehicle sensed. My last crossing "
                                 f"claim: {mo}->{md}, ETA {f['my_eta']:.2f} s."),
                ("infer_intent", "No fresh crossing claim on a conflicting path has priority over mine."),
                ("recall", f"I am {d:.1f} m from the line, within my stopping distance ({f['speed']:.2f}^2 / (2 x "
                           f"{MAX_DECEL:g}) + 2 = {f['stopping']:.2f} m) with a free path: I commit and do not stop."),
                calc,
                ("assess_risk", f"{_cmp(reach, d, '>=', 'the end of my lane')}: I reach the end of my lane within {h:g} s."),
                ("decide", f"I will enter the intersection within {h:g} s: {answer}.")]
    raise ValueError(f"no entry rule {rule}")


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
    if c.type in ("P2", "P4", "P7", "P9"):
        return {"v": f["vehicle"]}
    if c.type == "P8":
        return {"arm": f["my_origin"], "other": f["other_arm"]}
    if c.type == "P10":
        return {"target": f["target"], "h": f"{f['horizon']:g}"}
    if c.type == "P11":
        return {"h": f"{f['horizon']:g}"}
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


SUFFIX = {"original": "", "twin": "-cf", "contrast": "-ct"}
V3_TYPES = ("P8", "P9", "P10", "P11")  # drawn after the others with their own random streams


def _sample(q: dict[str, Any], kind: str) -> dict[str, Any]:
    steps = q["facts"].pop("reasoning")
    return {"id": f"qa-{q['type']}-{q['episode_id']}-{q['agent_id']}-{q['step']}{q.get('id_suffix', '')}{SUFFIX[kind]}",
            "task": "qa", "kind": kind, "type": q["type"], "scenario": q["scenario"], "episode_id": q["episode_id"],
            "answer": q["answer"], "messages": q["messages"] + [{"role": "assistant",
                                                               "content": answer_text(steps, q["answer"])}]}


def build(raw_dir: Path, splits_file: Path, split: str, *, seed: int, per_type: int, counterfactual_share: float,
          max_per_agent: int, fits: Callable[[list[dict[str, str]]], int | None],
          types: tuple[str, ...] = TRAIN_TYPES, per_primitive: int | None = None, restate: bool = False,
          counts: dict[str, int] | None = None, contrast_share: float = 0.0,
          version: str = VERSION, progress: Callable[[str], None] = print,
          v2v_cap: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chat samples (system, user, assistant) of the trained question types for the episodes of ``split``.

    ``types``: benchmark types of TRAIN_TYPES and primitives (``per_primitive`` each, default ``per_type``);
    ``restate``: every answer opens with the criterion of the question.  The defaults give version 1.0.0.
    Version 3.0.0: ``counts`` per type of V3_TYPES, ``contrast_share`` of the P9/P11 scenes also asked as
    P2/P10.  The V3 types come last and draw from their own random streams, so the samples of the other types
    are those of version 2.0.0, byte for byte (only their order in the file changes).
    ``v2v_cap``: prompts with the V2V cap (formats.v2v_view), questions only on the claims they show in full."""
    global _NAMED_DISTANCES
    _NAMED_DISTANCES = tuple(int(x) for x in version.split(".")) >= (4, 0, 0)
    held_out = set(Q.TYPES) - set(TRAIN_TYPES)
    if held_out & set(types) or not set(types) <= set(ALL_TYPES):
        raise ValueError(f"trainable types are {TRAIN_TYPES} and {tuple(PRIMITIVES)}, not {types}")
    v3 = [t for t in types if t in V3_TYPES]
    if v3 and list(types[-len(v3):]) != v3:
        raise ValueError(f"the version 3.0.0 types {V3_TYPES} must come last in types")
    episodes = split_episodes(splits_file, split)
    pools: dict[str, list] = defaultdict(list)
    for i, eid in enumerate(episodes, 1):
        ep = load_episode(Path(raw_dir) / eid.rsplit("_seed", 1)[0] / eid)
        keep, keep3 = random.Random(f"{seed}/keep/{eid}"), random.Random(f"{seed}/keep3/{eid}")
        found = Q.candidates(ep.records, seed, 3.0, types, ALL_GENERATORS, v2v_cap)
        # the earlier types in the order 2.0.0 met them, then the V3 types: the draws of keep are those of 2.0.0
        for tid in [t for t in found if t not in V3_TYPES] + [t for t in V3_TYPES if t in found]:
            by_class = defaultdict(list)
            for r, c in found[tid]:
                by_class[c.cls].append((r, c))
            stream = keep3 if tid in V3_TYPES else keep
            for cls in (sorted(by_class) if tid in V3_TYPES else list(by_class)):
                group = by_class[cls]
                for r, c in stream.sample(group, min(KEEP, len(group))):
                    pools[tid].append((r, reword(r, c, random.Random(f"{seed}/word/{eid}/{r.agent.id}/{r.step}"),
                                                 restate)))
        if i % 25 == 0 or i == len(episodes):
            progress(f"[{i}/{len(episodes)}] episodes read")
    rng, used, samples = random.Random(seed), set(), []
    rng3 = random.Random(f"{seed}/v3")
    answer_counts: dict[str, Counter] = {}
    for tid in types:
        records = {(r.episode_id, r.agent.id, r.step): (r, c) for r, c in pools[tid]}
        twins, contrasts = [], []
        if tid in V3_TYPES:
            n = (counts or {}).get(tid, per_primitive or per_type)
            if tid == "P11":  # unequal shares; the cap of questions per vehicle holds across the classes
                picked, per_agent = [], Counter()
                steps: dict[tuple, list[int]] = defaultdict(list)  # scenes of one vehicle at least MIN_GAP apart
                for cls, share in ENTRY_SHARES.items():
                    sub = [(r, c) for r, c in pools[tid] if c.cls == cls
                           and per_agent[(r.episode_id, r.agent.id)] < max_per_agent
                           and all(abs(r.time - t) >= MIN_GAP_S for t in steps[(r.episode_id, r.agent.id)])]
                    got = _spread_by_distance(sub, cls, round(n * share), rng3, used, fits, v2v_cap)
                    for q in got:
                        per_agent[(q["episode_id"], q["agent_id"])] += 1
                        steps[(q["episode_id"], q["agent_id"])].append(q["time"])
                    picked += got
            else:
                picked = Q.select(pools[tid], ALL_TYPES[tid], n, rng3, used, max_per_agent, fits, ALL_TYPES, v2v_cap)
            if tid == "P9":  # a share of the scenes with neutral ids: the arm only from the message field
                picked = [_neutral_question(records[(q["episode_id"], q["agent_id"], q["step"])], q, seed, fits,
                                            restate, v2v_cap)
                          if rng3.random() < NEUTRAL_ID_SHARE else q for q in picked]
            if tid in CONTRAST and contrast_share:
                k = round(contrast_share * len(picked))
                # first the scenes where the two questions teach the most: entry no but reach yes (P11), an id
                # that does not name the arm, so that the P2 answer cannot be read off the id (P9)
                first = ((lambda q: q["answer_class"].endswith("-reach")) if tid == "P11"
                         else (lambda q: not q["facts"].get("id_names_arm")))
                diverging = [q for q in picked if first(q)]
                rest = [q for q in picked if not first(q)]
                for q in diverging[:k] + rng3.sample(rest, max(0, k - len(diverging))):
                    r, c = q.pop("_scene", None) or records[(q["episode_id"], q["agent_id"], q["step"])]
                    t = _contrast_question(r, c, seed, fits, restate, v2v_cap)
                    if t is not None:
                        t["id_suffix"] = q.get("id_suffix", "")
                        t["agent_id"] = q["agent_id"]
                        contrasts.append(t)
            for q in picked:
                q.pop("_scene", None)
        else:
            n = per_type if tid in Q.TYPES or per_primitive is None else per_primitive
            picked = Q.select(pools[tid], ALL_TYPES[tid], n, rng, used, max_per_agent, fits, ALL_TYPES, v2v_cap)
            if tid in COUNTERFACTUAL_TYPES:
                for q in rng.sample(picked, round(counterfactual_share * len(picked))):
                    r, c = records[(q["episode_id"], q["agent_id"], q["step"])]
                    t = _twin_question(r, c, tid, seed, fits, restate, v2v_cap)
                    if t is not None:
                        twins.append(t)
        samples += ([_sample(q, "original") for q in picked] + [_sample(q, "twin") for q in twins]
                    + [_sample(q, "contrast") for q in contrasts])
        answer_counts[tid] = Counter(q["answer_class"] for q in picked + twins)
        for q in contrasts:
            answer_counts.setdefault(q["type"] + "-contrast", Counter())[q["answer_class"]] += 1
        progress(f"{tid}: {len(picked)} questions + {len(twins)} counterfactual twins + {len(contrasts)} contrasts "
                 f"from {len(pools[tid])} candidates")
    rng.shuffle(samples)
    trained = [t for t in types if t in Q.TYPES]
    manifest = {"version": version, "split": split, "seed": seed, "per_type": per_type,
                "counterfactual_share": counterfactual_share, "train_types": trained,
                "held_out_types": [t for t in Q.TYPES if t not in trained], "episodes": len(episodes),
                "samples": len(samples), "candidates": {t: len(pools[t]) for t in types},
                "kinds": dict(Counter(s["kind"] for s in samples)),
                "answers": {t: dict(c) for t, c in answer_counts.items()}}
    if per_primitive is not None or restate:
        manifest.update({"primitives": [t for t in types if t in PRIMITIVES], "per_primitive": per_primitive,
                         "restate": restate})
    if v3:
        manifest.update({"counts": counts, "contrast_share": contrast_share,
                         # benchmark types still never asked verbatim, but whose procedure is now trained
                         "procedure_trained": {"S2": ["P8", "P9"], "T5": ["P10", "P11"]},
                         "held_out_untrained": [t for t in Q.TYPES if t not in trained and t not in ("S2", "T5")]})
    if v2v_cap is not None:
        manifest["v2v_cap"] = v2v_cap
    return samples, manifest


def _spread_by_distance(sub: list[tuple[DecisionStep, Q.Candidate]], cls: str, n: int, rng: random.Random,
                        used: set, fits: Callable[[list[dict[str, str]]], int | None],
                        v2v_cap: int | None = None) -> list[dict[str, Any]]:
    """``n`` P11 questions of class ``cls`` spread as evenly as the pool allows over bands of distance x margin.

    Without it each class keeps the distances and margins where it is most frequent (yes near the line and well
    within reach, no far from it or just short) and one number would predict the answer: equal quotas per band
    (water-filling: a band with fewer candidates gives its share to the others), then a top-up from the whole
    class if a band falls short."""
    bands: dict[tuple[int, int], list] = defaultdict(list)
    for r, c in sub:
        margin = c.facts["reach"] - c.facts["distance"]
        bands[(int(c.facts["distance"] // DISTANCE_BAND), sum(margin >= b for b in MARGIN_BINS))].append((r, c))
    quota, left, open_ = {}, n, sorted(bands)
    while left > 0 and open_:
        level = max(1, left // len(open_))
        for b in list(open_):
            take = min(level, len(bands[b]) - quota.get(b, 0), left)
            quota[b] = quota.get(b, 0) + take
            left -= take
            if quota[b] >= len(bands[b]):
                open_.remove(b)
            if left == 0:
                break
    one = Q.QuestionType("P11", "temporal", "primitive", cls, (cls,))
    got, taken = [], set()  # one question per vehicle and class, across the bands too
    for b in sorted(quota):
        band = [(r, c) for r, c in bands[b] if (r.episode_id, r.agent.id) not in taken]
        new = Q.select(band, one, quota[b], rng, used, 1, fits, ALL_TYPES, v2v_cap)
        taken.update((q["episode_id"], q["agent_id"]) for q in new)
        got += new
    if len(got) < n:
        rest = [(r, c) for r, c in sub if (r.episode_id, r.agent.id) not in taken]
        got += Q.select(rest, one, n - len(got), rng, used, 1, fits, ALL_TYPES, v2v_cap)
    return got


def _neutral_question(scene: tuple[DecisionStep, Q.Candidate], q: dict[str, Any], seed: int,
                      fits: Callable[[list[dict[str, str]]], int | None], restate: bool,
                      v2v_cap: int | None = None) -> dict[str, Any]:
    """The P9 question ``q`` on its scene with neutral vehicle ids (id suffix -nid); ``q`` itself if it does not fit
    (or if, with ``v2v_cap``, the new ids leave its vehicle out of the claims in full: the id is a tie-break)."""
    r, c = scene
    rng = random.Random(f"{seed}/nid/{r.episode_id}/{r.agent.id}/{r.step}")
    r2, mapping = neutral_ids(r, rng)
    if v2v_cap is not None and mapping[c.facts["vehicle"]] not in latest_claims(r2, v2v_cap):
        return q
    f = {**c.facts, "vehicle": mapping[c.facts["vehicle"]], "id_names_arm": False}
    f.pop("reasoning", None)
    c2 = reword(r2, Q.Candidate("P9", c.question, list(c.options), c.answer, c.cls, f),
                random.Random(f"{seed}/word/{r.episode_id}/{r.agent.id}/{r.step}"), restate)
    c2.options = list(c.options)
    c2.facts["reasoning"] = reasoning(r2, c2, restate)
    msgs = Q.messages(r2, c2, v2v_cap)
    tokens = fits(msgs)
    if tokens is None:
        return q
    out = Q._record(r2, c2, msgs, tokens, ALL_TYPES)
    out.update({"agent_id": r.agent.id, "id_suffix": "-nid", "_scene": (r2, c2)})
    return out


def _contrast_question(r: DecisionStep, c: Q.Candidate, seed: int,
                       fits: Callable[[list[dict[str, str]]], int | None], restate: bool,
                       v2v_cap: int | None = None) -> dict[str, Any] | None:
    """The scene of a P9 (P11) question asked as P2 (P10): same context, a different question and answer."""
    f = c.facts
    if c.type == "P9":
        claim = latest_claims(r)[f["vehicle"]].content
        o = f["other_origin"]
        c2 = Q.Candidate("P2", PARAPHRASES["P2"][0].format(v=f["vehicle"]), list(Q.ARMS), o, o,
                         {"vehicle": f["vehicle"], "origin": o, "destination": claim.get("destination")})
    elif c.type == "P11":
        c2 = reach_candidate(r, f["horizon"])
        if c2 is None:
            return None
    else:
        return None
    c2 = reword(r, c2, random.Random(f"{seed}/contrast/{r.episode_id}/{r.agent.id}/{r.step}"), restate)
    msgs = Q.messages(r, c2, v2v_cap)
    tokens = fits(msgs)
    if tokens is None:
        return None
    return Q._record(r, c2, msgs, tokens, ALL_TYPES)


def _twin_question(r: DecisionStep, c: Q.Candidate, tid: str, seed: int,
                   fits: Callable[[list[dict[str, str]]], int | None], restate: bool = False,
                   v2v_cap: int | None = None) -> dict[str, Any] | None:
    """The question of ``c`` on the counterfactual scene, same wording and option order, flipped answer."""
    rng = random.Random(f"{seed}/twin/{r.episode_id}/{r.agent.id}/{r.step}")
    r2 = twin(r, c, rng)
    if r2 is None:
        return None
    raw = Q.GENERATORS[tid](r2, random.Random(0), future=lambda dt: None, horizon=3.0,
                            **({} if v2v_cap is None else {"v2v_cap": v2v_cap}))
    if raw is None or raw.answer == c.answer:
        return None
    c2 = Q.Candidate(tid, c.question, [o for o in c.options], raw.answer, raw.cls, dict(raw.facts))
    if set(c2.options) != set(raw.options):
        return None
    c2.facts["reasoning"] = reasoning(r2, c2, restate)
    msgs = Q.messages(r2, c2, v2v_cap)
    tokens = fits(msgs)
    if tokens is None:
        return None
    return Q._record(r2, c2, msgs, tokens)
