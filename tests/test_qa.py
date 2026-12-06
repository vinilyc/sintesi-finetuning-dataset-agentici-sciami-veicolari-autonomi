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


# --------------------------------------------------------------------------- version 3.0.0: S2/T5 operations


def _intersection(mine="E", inbox=(), ego=None, distance=20.0, facts=None, sent=(), neighbors=(), time=10.0):
    from src.agents.schema import BeliefState
    r = scene(neighbors, inbox=inbox, scenario="unsignalized_intersection", ego=ego or ego_state(edge=f"in_{mine}"),
              time=time, distance_to_junction=distance, extras={"origin": mine, "destination": "W" if mine != "W" else "E"})
    belief = BeliefState(facts={"committed": False, "waiting_s": 0.0, **(facts or {})}, sent=list(sent))
    return r.model_copy(update={"belief": belief})


@pytest.mark.parametrize("mine", ["N", "E", "S", "W"])
def test_side_of_inverts_side_map_and_matches_s2(mine):
    for side, arm in qa.side_map(mine).items():
        assert qa.side_of(mine, arm) == side
        r = _approach(mine, [_claim("ag_x", arm, 4.0)])
        assert ask(Q.s2_side, r).answer == side == ask(qa.p9_vehicle_side, r).answer
    assert qa.side_of(mine, mine) is None


def _approach(mine, inbox=(), segment="approach"):
    edge = {"approach": f"in_{mine}", "exit": "out_N"}[segment]
    return scene(inbox=inbox, scenario="unsignalized_intersection", ego=ego_state(edge=edge),
                 extras={"origin": mine, "segment": segment})


def test_p9_on_any_segment_anchored_to_the_arm_i_came_from():
    """Like S2, P9 holds past the line: the reference is the arm I came from (Context origin=), not my heading.
    P8, with both arms in the question and no message, stays on the approach lane."""
    r = _approach("E", [_claim("ag_x", "N", 4.0)], segment="exit")
    c = ask(qa.p9_vehicle_side, r)
    assert c.answer == ask(Q.s2_side, r).answer == "right" and c.facts["segment"] == "exit"
    text = qa.answer_text(qa.reasoning(r, c, restate=True), c.answer)
    assert "the reference stays the arm I came from" in text and "seen from the arm I came in from" in text
    assert all("came" in t or "entered" in t or "entry arm" in t for t in qa.PARAPHRASES["P9"])
    assert ask(qa.p8_side_of_arm, r) is None


def test_p8_answers_a_side_never_an_arm():
    r = _approach("E")
    for seed in range(12):
        c = qa.reword(r, qa.p8_side_of_arm(r, random.Random(seed)), random.Random(seed), restate=True)
        assert c.answer in qa.SIDES and set(c.options) == set(qa.SIDES)
        assert qa.side_map("E")[c.answer] == c.facts["other_arm"] and c.cls == f"E-{c.answer}"
        text = qa.answer_text(c.facts["reasoning"], c.answer)
        assert "a side, not an arm" in text and text.endswith(f'{{"answer": "{c.answer}"}}</answer>')


def test_p9_reads_the_message_field_not_the_id():
    """ag_sync_*/ag_emergency* ids do not name the arm: the side comes from the origin of the claim."""
    r = _approach("E", [_claim("ag_emergency_0", "N", 3.0), _claim("ag_E_2", "E", 3.0)])
    c = ask(qa.p9_vehicle_side, r)  # the same-arm vehicle ag_E_2 has no side: never asked
    assert c.facts["vehicle"] == "ag_emergency_0" and c.answer == "right" and not c.facts["id_names_arm"]
    text = qa.answer_text(qa.reasoning(r, c, restate=True), c.answer)
    assert "origin N (the message field, not the id)" in text and "Context origin=E" in text


def test_p9_contrast_asks_the_arm_on_the_same_scene():
    r = _approach("E", [_claim("ag_N_7", "N", 3.0)])
    c = qa.reword(r, ask(qa.p9_vehicle_side, r), random.Random(0), restate=True)
    t = qa._contrast_question(r, c, 7, lambda m: 10, True)
    assert t["type"] == "P2" and t["answer"] == "N" and c.answer == "right"
    assert t["messages"][1]["content"].split("Question:")[0] == Q.messages(r, c)[1]["content"].split("Question:")[0]


@pytest.mark.parametrize("v,a,d,h,answer,regime", [
    (10.0, 0.0, 25.0, 3.0, "yes", "constant"), (10.0, 0.0, 35.0, 3.0, "no", "constant"),
    (2.0, 2.0, 12.0, 3.0, "yes", "accelerating"), (2.0, 2.0, 30.0, 5.0, "yes", "accelerating"),
    (8.0, -4.0, 9.0, 3.0, "no", "stopping"), (8.0, -1.0, 12.5, 2.0, "yes", "braking")])
def test_p10_reach_with_horizon_and_stop(v, a, d, h, answer, regime):
    r = _intersection(ego=ego_state(speed=v, acceleration=a, edge="in_E"), distance=d)
    c = qa.reach_candidate(r, h)
    assert c.answer == answer and c.cls == f"{answer}-{regime}-{h:g}"
    reach, stop = qa.travel(v, a, h)
    assert c.facts["reach"] == qa.shown(reach) and (stop is None) == (c.facts["stop_time"] is None)
    text = qa.answer_text(qa.reasoning(r, c, restate=True), c.answer)
    assert f"within {h:g} s" in text and "not crossing anything" in text


def test_p10_leaves_out_near_ties_rest_and_stops_at_the_horizon():
    r = _intersection(ego=ego_state(speed=10.0, acceleration=0.0, edge="in_E"), distance=30.4)
    assert qa.reach_candidate(r, 3.0) is None
    rest = _intersection(ego=ego_state(speed=0.0, acceleration=0.0, edge="in_E"), distance=5.0)
    assert qa.reach_candidate(rest, 3.0) is None  # at rest and staying so: no computation to learn
    edge = _intersection(ego=ego_state(speed=5.99, acceleration=-2.0, edge="in_E"), distance=20.0)
    assert qa.reach_candidate(edge, 3.0) is None  # stops at 2.995 s, printed 3.00: "before 3 s" would read false


def test_shown_rounds_half_up_as_printed():
    assert qa.shown(83.35) == 83.4 and qa.shown(0.125, 2) == 0.13 and qa.shown(-1.25) == -1.3


def test_entry_evidence_rules():
    from src.agents.schema import Performative, Topic
    from tests.conftest import message
    fast = ego_state(speed=10.0, acceleration=0.0, edge="in_E")
    # committed and reaching the line: yes
    assert qa.entry_evidence(_intersection(ego=fast, distance=20.0, facts={"committed": True}), 3.0)["rule"] == "committed"
    # committed but short of the line: not determinable
    assert qa.entry_evidence(_intersection(ego=fast, distance=40.0, facts={"committed": True}), 3.0) is None
    # queued behind a stopped vehicle before the line: no
    q = _intersection(ego=fast, distance=20.0, neighbors=[neighbor("ag_E_1", Relation.LEAD, 6.0, 0.0, ego_speed=10.0)])
    assert qa.entry_evidence(q, 3.0)["prediction"] == "no"
    # far short: no
    assert qa.entry_evidence(_intersection(ego=ego_state(speed=2.0, acceleration=0.0, edge="in_E"), distance=30.0),
                             3.0)["rule"] == "far-short"
    # a conflicting claim with priority (ETA more than 1 s before my last claim, still approaching): yield
    mine = message("ag_1", Performative.REQUEST, Topic.CROSSING,
                   {"origin": "E", "destination": "W", "eta": 3.0, "committed": False, "emergency": False,
                    "speed": 10.0, "waited": 0.0, "status": "approaching"}, t=9.5)
    other = message("ag_N_3", Performative.REQUEST, Topic.CROSSING,
                    {"origin": "N", "destination": "S", "eta": 1.0, "committed": False, "emergency": False,
                     "speed": 8.0, "waited": 0.0}, t=9.9)
    y = qa.entry_evidence(_intersection(ego=fast, distance=29.0, inbox=[other], sent=[mine]), 3.0)
    assert y["rule"] == "yield" and y["blockers"][0]["vehicle"] == "ag_N_3" and "arrives first" in y["blockers"][0]["why"]
    assert "its ETA 1.00 s, mine 3.00 s, 3.00 - 1.00 = 2.00 s, more than 1 s" in y["blockers"][0]["why"]
    # within reach by 4 m: still a yield; by 5 m or more the vehicle may not stop: not determinable
    assert qa.entry_evidence(_intersection(ego=fast, distance=26.0, inbox=[other], sent=[mine]), 3.0)["rule"] == "yield"
    assert qa.entry_evidence(_intersection(ego=fast, distance=25.0, inbox=[other], sent=[mine]), 3.0) is None
    # anti-starvation: the waiting time as printed (1 decimal), never re-rounded
    hungry = other.model_copy(update={"content": {**other.content, "waited": 6.5}})
    y = qa.entry_evidence(_intersection(ego=fast, distance=29.0, inbox=[hungry], sent=[mine]), 3.0)
    assert y["blockers"][0]["why"] == "it has waited 6.5 s, at least 5 s, and I 0.0 s (anti-starvation rule)"
    # the same blocker, but my claim says I am already waiting at the line: no yield label (not attributable)
    waiting = mine.model_copy(update={"content": {**mine.content, "status": "waiting"}})
    assert qa.entry_evidence(_intersection(ego=fast, distance=29.0, inbox=[other], sent=[waiting]), 3.0) is None
    # a later ETA, but waiting for 6 s (anti-starvation): priority by the protocol, not by the ETA
    starving = other.model_copy(update={"content": {**other.content, "eta": 5.0, "waited": 6.0}})
    assert qa.entry_evidence(_intersection(ego=fast, distance=29.0, inbox=[starving], sent=[mine]), 3.0) is None
    # the same claim, not conflicting (same exit not shared, parallel path): not determinable
    par = message("ag_W_3", Performative.REQUEST, Topic.CROSSING,
                  {"origin": "W", "destination": "E", "eta": 1.0, "committed": False, "emergency": False,
                   "speed": 8.0, "waited": 0.0}, t=9.9)
    assert qa.entry_evidence(_intersection(ego=fast, distance=29.0, inbox=[par], sent=[mine]), 3.0) is None


def test_entry_evidence_free_path_inside_the_stopping_distance():
    """Not committed yet, but nobody ahead or with priority and within the stopping distance: the policy commits."""
    from src.agents.schema import Performative, Topic
    from tests.conftest import message
    fast = ego_state(speed=10.0, acceleration=0.0, edge="in_E")
    mine = message("ag_1", Performative.REQUEST, Topic.CROSSING,
                   {"origin": "E", "destination": "W", "eta": 1.0, "committed": False, "emergency": False,
                    "speed": 10.0, "waited": 0.0, "status": "approaching"}, t=9.5)
    f = qa.entry_evidence(_intersection(ego=fast, distance=10.0, sent=[mine]), 3.0)
    assert f["rule"] == "free" and f["prediction"] == "yes" and f["stopping"] == qa.shown(100 / 9 + 2, 2) == 13.11
    text = qa.answer_text(qa._entry_steps(f, "yes"), "yes")
    assert "10.00^2 / (2 x 4.5) + 2 = 13.11 m" in text
    # beyond the stopping distance the policy may still stop: not determinable
    assert qa.entry_evidence(_intersection(ego=fast, distance=20.0, sent=[mine]), 3.0) is None
    # a crossing vehicle sensed: not determinable
    near = neighbor("ag_N_4", Relation.OTHER, 15.0, 8.0, ego_speed=10.0)
    assert qa.entry_evidence(_intersection(ego=fast, distance=10.0, sent=[mine], neighbors=[near]), 3.0) is None


def test_neutral_ids_rename_every_vehicle_consistently():
    r = _approach("E", [_claim("ag_N_7", "N", 3.0), _claim("ag_sync_S", "S", 4.0)])
    r2, mapping = qa.neutral_ids(r, random.Random(0))
    text = r2.model_dump_json()
    assert "ag_" not in text and set(mapping) >= {"ag_N_7", "ag_sync_S", r.agent.id}
    assert len(set(mapping.values())) == len(mapping) and all(v.startswith("veh_") for v in mapping.values())
    c = ask(qa.p9_vehicle_side, r2)
    assert c.answer == qa.side_of("E", qa.latest_claims(r2)[c.facts["vehicle"]].content["origin"])
    assert not c.facts["id_names_arm"]

def test_p11_keeps_only_the_determined_and_observed_label():
    fast = ego_state(speed=10.0, acceleration=0.0, edge="in_E")
    r = _intersection(ego=fast, distance=20.0, facts={"committed": True})
    inside = r.model_copy(update={"perception": r.perception.model_copy(update={
        "road": r.perception.road.model_copy(update={"in_junction": True})})})
    c = ask(qa.p11_entry, r, future=lambda dt: inside)
    assert c.answer == "yes" and c.cls == "yes-committed"
    text = qa.answer_text(qa.reasoning(r, c, restate=True), c.answer)
    assert "entering it, not crossing it to the exit" in text and "committed=true" in text
    # observed "no" against the rule's "yes": a rare exception, left out
    assert ask(qa.p11_entry, r, future=lambda dt: r) is None


def test_new_wordings_are_not_the_benchmark_ones():
    bench = {"S2": "Seen from your approach, does", "T5": "Will you enter the intersection within the next"}
    for tid in qa.V3_TYPES:
        for t in qa.PARAPHRASES[tid]:
            assert not any(b in t for b in bench.values())
    assert list(qa.PRIMITIVE_GENERATORS)[-4:] == list(qa.V3_TYPES)  # drawn after P1-P7
