"""Dataset 1.7.0: reasoning traces with explicit computations and question-answering samples."""

from __future__ import annotations

import random

import pytest

from src.agents.reasoning import name_list, ttc_band
from src.agents.schema import Relation
from src.benchmark import questions as Q
from src.dataset import qa
from tests.conftest import ego_state, neighbor
from tests.test_benchmark import ask, scene


def test_name_list_caps_long_lists():
    assert name_list(["a"]) == "a"
    assert name_list(["a", "b"]) == "a and b"
    assert name_list(["a", "b", "a", "c"]) == "a, b and c"  # duplicates dropped
    assert name_list([f"v{i}" for i in range(8)]) == "v0, v1, v2 and 5 others"


@pytest.mark.parametrize("ttc,band", [(1.0, "below 1.5 s"), (2.0, "between 1.5 and 3 s"), (6.0, "between 5 and 8 s"),
                                      (9.0, "above 8 s")])
def test_ttc_band(ttc, band):
    assert ttc_band(ttc) == band


def test_reasoning_shows_the_computation():
    r = scene([neighbor("ag_a", Relation.LEAD, 40.0, 15.0)])  # ego 20 m/s: closing 5 m/s
    c = ask(Q.t1_constant_speed, r)
    text = qa.answer_text(qa.reasoning(r, c), c.answer)
    assert "40.0 - 3 x 5.00 = 25.0 m" in text and text.endswith(f'<answer>{{"answer": "{c.answer}"}}</answer>')
    kinds = [line.split("]")[0][1:] for line in text.splitlines() if line.startswith("[")]
    assert kinds[0] == "observe" and kinds[-1] == "decide"


def test_reword_never_uses_the_benchmark_wording():
    r = scene([neighbor("ag_a", Relation.LEAD, 12.0, 20.0), neighbor("ag_b", Relation.FOLLOW, 30.0, 20.0)])
    c = ask(Q.s1_nearest, r)
    for seed in range(10):
        w = qa.reword(r, c, random.Random(seed))
        assert w.question != c.question and w.question in qa.PARAPHRASES["S1"]
        assert sorted(w.options) == sorted(c.options) and w.answer == c.answer and w.facts["reasoning"]


@pytest.mark.parametrize("gen,build", [
    (Q.t1_constant_speed, lambda: scene([neighbor("ag_a", Relation.LEAD, 40.0, 15.0)])),
    (Q.s3_count, lambda: scene([neighbor("ag_a", Relation.LEAD, 2.0, 20.0), neighbor("ag_b", Relation.FOLLOW, 80.0, 20.0)])),
    (Q.t2_time_to_reach, lambda: scene(ego=ego_state(speed=10.0), distance_to_junction=75.0)),
])
def test_counterfactual_twin_flips_the_answer(gen, build):
    r = build()
    c = ask(gen, r)
    flipped = 0
    for seed in range(20):
        r2 = qa.twin(r, c, random.Random(seed))
        if r2 is None:
            continue
        c2 = ask(gen, r2)
        if c2 is not None:
            assert c2.answer != c.answer  # one value changed, beyond the margin of the type
            flipped += 1
    assert flipped >= 10


def test_twin_keeps_ttc_consistent_with_the_new_gap():
    r = scene([neighbor("ag_a", Relation.LEAD, 40.0, 15.0)])
    r2 = qa._with_neighbor(r, r.perception.neighbors[0], 20.0)
    n = r2.perception.neighbors[0]
    assert n.gap == 20.0 and n.ttc == pytest.approx(20.0 / n.closing_speed, abs=0.01)


def test_trained_and_held_out_types_are_disjoint():
    assert set(qa.TRAIN_TYPES) <= set(Q.TYPES) and set(qa.COUNTERFACTUAL_TYPES) <= set(qa.TRAIN_TYPES)
    assert {"S2", "S4", "T3", "T4", "T5"}.isdisjoint(qa.TRAIN_TYPES)


def test_benchmark_reports_trained_and_held_out_types():
    from src.benchmark.scoring import QA_TRAIN_TYPES, groups
    assert tuple(QA_TRAIN_TYPES) == qa.TRAIN_TYPES
    rows = [{"type": t, "dimension": "d", "block": "b", "scenario": "s"} for t in ("S1", "S2", "T2", "T5")]
    g = groups(rows)
    assert [r["type"] for r in g["training:trained"]] == ["S1", "T2"]
    assert [r["type"] for r in g["training:held_out"]] == ["S2", "T5"]


# --------------------------------------------------------------------------- version 2.0.0: primitives


def _claim(sender, origin, eta, destination="N"):
    from src.agents.schema import Performative, Topic
    from tests.conftest import message
    return message(sender, Performative.REQUEST, Topic.CROSSING, {"origin": origin, "destination": destination, "eta": eta})


@pytest.mark.parametrize("mine", ["N", "E", "S", "W"])
def test_side_map_agrees_with_the_benchmark_geometry(mine):
    """Composing P2 (origin of a vehicle) with P1 (arm on each side) gives the S2 answer."""
    for other in set(Q.ARMS) - {mine}:
        r = scene(inbox=[_claim("ag_x", other, 4.0)], scenario="unsignalized_intersection", extras={"origin": mine})
        side = ask(Q.s2_side, r).answer
        assert qa.side_map(mine)[side] == other


def test_p1_reasoning_spells_out_the_clockwise_rule():
    r = scene(scenario="unsignalized_intersection", extras={"origin": "E"})
    c = qa.reword(r, ask(qa.p1_arm_side, r), random.Random(1), restate=True)
    text = qa.answer_text(c.facts["reasoning"], c.answer)
    assert "my right is the arm before E (N), my left the arm after it (S), the opposite arm is W" in text
    assert text.splitlines()[1].startswith("[observe] Asked: the arm ")
    assert c.answer == qa.side_map("E")[c.facts["side"]] and c.answer in c.options and len(c.options) == 3


def test_p2_and_p3_read_the_crossing_messages():
    inbox = [_claim("ag_a", "W", 2.0), _claim("ag_b", "S", 5.5)]
    r = scene(inbox=inbox, scenario="unsignalized_intersection", extras={"origin": "N"})
    c2 = ask(qa.p2_claim_origin, r)
    assert c2.answer == {"ag_a": "W", "ag_b": "S"}[c2.facts["vehicle"]]
    c3 = ask(qa.p3_eta_order, r)
    assert c3.answer == "ag_a" and set(c3.options) == {"ag_a", "ag_b"}
    close = scene(inbox=[_claim("ag_a", "W", 2.0), _claim("ag_b", "S", 2.3)], scenario="unsignalized_intersection")
    assert ask(qa.p3_eta_order, close) is None  # within the 0.5 s margin


@pytest.mark.parametrize("rel,lane,ahead", [(Relation.LEFT_FOLLOW, "left lane", False), (Relation.RIGHT_LEAD, "right lane", True),
                                            (Relation.LEAD, "my lane", True)])
def test_p4_lane_from_the_relation(rel, lane, ahead):
    r = scene([neighbor("ag_a", rel, 30.0, 20.0)])
    c = ask(qa.p4_lane_of, r)
    assert c.answer == lane and c.facts["ahead"] is ahead
    assert ("ahead of me" if ahead else "behind me") in qa.answer_text(qa.reasoning(r, c), c.answer)


def test_p5_says_yes_only_when_all_are_beyond():
    far = [neighbor("ag_a", Relation.LEFT_LEAD, 80.0, 20.0), neighbor("ag_b", Relation.LEFT_FOLLOW, 90.0, 20.0)]
    one_close = far + [neighbor("ag_c", Relation.LEAD, 1.0, 20.0)]
    for seed in range(20):
        c = qa.p5_all_beyond(scene(far), random.Random(seed))
        assert c.answer == "yes"
        c = qa.p5_all_beyond(scene(one_close), random.Random(seed))
        assert c.answer == ("no" if "ag_c" in c.facts["gaps"] else "yes")
        assert "yes only if all" in qa.asked(scene(far), c)


@pytest.mark.parametrize("v,a,expected,stop", [(10.0, 0.0, 30.0, None), (10.0, 2.0, 39.0, None), (6.0, -3.0, 6.0, 2.0),
                                               (0.0, 0.0, 0.0, None)])
def test_travel_in_3_s_with_acceleration(v, a, expected, stop):
    d, t = qa.travel(v, a)
    assert d == pytest.approx(expected) and (t == pytest.approx(stop) if stop else t is None)


def test_p6_stopped_vehicle_does_not_move():
    r = scene(ego=ego_state(speed=0.0, acceleration=0.0))
    c = ask(qa.p6_travel, r)
    assert c.answer == "less than 10 m" and c.facts["distance"] == 0.0


def test_p7_trend_from_the_closing_speed():
    assert ask(qa.p7_trend, scene([neighbor("ag_a", Relation.LEAD, 30.0, 15.0)])).answer == "getting smaller"
    assert ask(qa.p7_trend, scene([neighbor("ag_a", Relation.LEAD, 30.0, 25.0)])).answer == "getting larger"
    assert ask(qa.p7_trend, scene([neighbor("ag_a", Relation.LEAD, 30.0, 20.0)])).answer == "about the same"
    assert ask(qa.p7_trend, scene([neighbor("ag_a", Relation.LEAD, 30.0, 19.85)])) is None  # between the bands


def test_primitives_are_not_benchmark_questions():
    assert set(qa.PRIMITIVES).isdisjoint(Q.TYPES) and set(qa.PRIMITIVE_GENERATORS) == set(qa.PRIMITIVES)
    for tid, texts in qa.PARAPHRASES.items():
        for t in texts:
            assert all(t != c for c in ("Seen from your approach", "Is there room to change", "Will you enter"))
    assert list(qa.ALL_GENERATORS)[:len(Q.GENERATORS)] == list(Q.GENERATORS)  # benchmark draws unchanged


def test_build_refuses_held_out_types():
    with pytest.raises(ValueError):
        qa.build(None, None, "train", seed=0, per_type=1, counterfactual_share=0, max_per_agent=1, fits=len,
                 types=("S1", "S2"))


def test_restate_adds_only_the_question_line():
    r = scene([neighbor("ag_a", Relation.LEAD, 40.0, 15.0)])
    c = ask(Q.t1_constant_speed, r)
    plain, restated = qa.reasoning(r, c), qa.reasoning(r, c, restate=True)
    assert restated[1:] == plain and restated[0] == ("observe", "Asked: whether the gap to ag_a will be below its "
                                                     "safe gap in 3 s at constant speeds.")
