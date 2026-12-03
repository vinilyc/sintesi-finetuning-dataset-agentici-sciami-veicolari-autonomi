"""Domain benchmark of spatial/temporal reasoning: question generators, answer parsing, scoring."""

from __future__ import annotations

import random

import pytest

from src.agents.schema import Performative, Relation, Topic
from src.benchmark import questions as Q
from src.benchmark.scoring import compare, fidelity, mcnemar_exact, parse, score, wilson
from tests.conftest import ego_state, message, neighbor, perception
from tests.test_dataset import record


def scene(neighbors=(), inbox=(), scenario="adaptive_convoy", ego=None, time=10.0, step=100, agent="ag_1", **road):
    r = record(step=step, agent=agent)
    p = perception(ego or ego_state(speed=20.0), neighbors=neighbors, inbox=inbox, now=time, **road)
    return r.model_copy(update={"scenario": scenario, "perception": p, "time": time, "step": step})


def ask(gen, r, future=lambda dt: None):
    return gen(r, random.Random(0), future=future, horizon=3.0)


# --------------------------------------------------------------------------- generators


def test_s1_nearest_needs_a_clear_margin():
    clear = scene([neighbor("ag_a", Relation.LEAD, 12.0, 20.0), neighbor("ag_b", Relation.FOLLOW, 30.0, 20.0)])
    c = ask(Q.s1_nearest, clear)
    assert c.answer == "ag_a" and set(c.options) == {"ag_a", "ag_b"}
    tie = scene([neighbor("ag_a", Relation.LEAD, 12.0, 20.0), neighbor("ag_b", Relation.FOLLOW, 15.0, 20.0)])
    assert ask(Q.s1_nearest, tie) is None


@pytest.mark.parametrize("mine,other,side", [("N", "W", "right"), ("N", "E", "left"), ("N", "S", "opposite"),
                                             ("W", "S", "right"), ("E", "N", "right"), ("S", "E", "right")])
def test_s2_side_follows_the_right_before_left_geometry(mine, other, side):
    claim = message("ag_x", Performative.REQUEST, Topic.CROSSING, {"origin": other, "eta": 4.0})
    r = scene(inbox=[claim], scenario="unsignalized_intersection", extras={"origin": mine})
    assert ask(Q.s2_side, r).answer == side


def test_s2_side_matches_the_policy_table():
    from src.agents.policies.intersection import RIGHT_OF
    for mine, right in RIGHT_OF.items():
        claim = message("ag_x", Performative.REQUEST, Topic.CROSSING, {"origin": right})
        r = scene(inbox=[claim], scenario="unsignalized_intersection", extras={"origin": mine})
        assert ask(Q.s2_side, r).answer == "right"


def test_s3_counts_the_printed_values():
    # ego 20 m/s, lead 20 m/s: the safe gap printed is safe_gap(20, 20, profile)
    near = neighbor("ag_a", Relation.LEAD, 2.0, 20.0)
    far = neighbor("ag_b", Relation.FOLLOW, 80.0, 20.0)
    c = ask(Q.s3_count, scene([near, far]))
    assert c.answer == "1"
    gap, safe = c.facts["gaps"]["ag_a"]
    assert gap == 2.0 and safe > gap


def test_s4_lane_change_room():
    ok = scene([neighbor("ag_l", Relation.LEFT_LEAD, 80.0, 20.0), neighbor("ag_f", Relation.LEFT_FOLLOW, 80.0, 20.0)])
    assert ask(Q.s4_lane_change, ok).answer == "yes"
    blocked = scene([neighbor("ag_l", Relation.LEFT_LEAD, 80.0, 20.0), neighbor("ag_f", Relation.LEFT_FOLLOW, 1.0, 20.0)])
    assert ask(Q.s4_lane_change, blocked).answer == "no"
    assert ask(Q.s4_lane_change, scene([neighbor("ag_a", Relation.LEAD, 30.0, 20.0)])) is None


def test_t1_constant_speed_kinematics():
    # gap 40, closing 5 m/s -> 25 m in 3 s; the safe gap at 20 m/s is above 25 m only if the profile says so
    lead = neighbor("ag_a", Relation.LEAD, 40.0, 15.0)
    c = ask(Q.t1_constant_speed, scene([lead]))
    assert c.facts["gap_in_3s"] == pytest.approx(40.0 - 3 * 5.0)
    assert c.answer == ("yes" if 25.0 < c.facts["safe"] else "no")
    assert ask(Q.t1_constant_speed, scene([neighbor("ag_a", Relation.LEAD, 40.0, 20.0)])) is None  # not closing


def test_t2_time_bins_and_margin():
    r = scene(ego=ego_state(speed=10.0), distance_to_junction=75.0)  # 7.5 s
    assert ask(Q.t2_time_to_reach, r).answer == "5 to 10 s"
    r = scene(ego=ego_state(speed=10.0), distance_to_lane_end=30.0, distance_to_junction=500.0)  # lane end first
    c = ask(Q.t2_time_to_reach, r)
    assert c.answer == "less than 5 s" and "end of your lane" in c.question
    assert ask(Q.t2_time_to_reach, scene(ego=ego_state(speed=10.0), distance_to_junction=100.5)) is None  # ~10 s


def test_t3_arrival_order():
    claim = message("ag_x", Performative.REQUEST, Topic.CROSSING, {"origin": "W", "eta": 9.0})
    r = scene(inbox=[claim], scenario="unsignalized_intersection", ego=ego_state(speed=10.0),
              distance_to_junction=30.0, extras={"origin": "N"})
    c = ask(Q.t3_arrival_order, r)
    assert c.answer == "me" and c.options == ["me", "ag_x"] and c.cls == "me"
    late = scene(inbox=[claim], scenario="unsignalized_intersection", ego=ego_state(speed=5.0),
                 distance_to_junction=80.0, extras={"origin": "N"})
    assert ask(Q.t3_arrival_order, late).answer == "ag_x"


def test_t4_and_t5_read_the_future_of_the_episode():
    now = scene([neighbor("ag_a", Relation.LEAD, 20.0, 15.0)])
    later = scene([neighbor("ag_a", Relation.LEAD, 12.0, 15.0)], time=13.0, step=130)
    c = ask(Q.t4_gap_trend, now, future=lambda dt: later if dt == 3.0 else None)
    assert c.answer == "smaller"
    assert ask(Q.t4_gap_trend, now) is None  # no future record: unknown

    approach = scene(scenario="unsignalized_intersection", ego=ego_state(speed=8.0, edge="in_N"),
                     distance_to_junction=20.0, extras={"origin": "N"})
    inside = scene(scenario="unsignalized_intersection", ego=ego_state(edge=":C_0"), in_junction=True)
    still = scene(scenario="unsignalized_intersection", ego=ego_state(edge="in_N"), distance_to_junction=5.0)
    assert ask(Q.t5_junction_entry, approach, future=lambda dt: inside if dt >= 2.0 else still).answer == "yes"
    assert ask(Q.t5_junction_entry, approach, future=lambda dt: still).answer == "no"


def test_messages_keep_the_training_scene():
    from src.dataset.formats import render_prompt
    r = scene([neighbor("ag_a", Relation.LEAD, 12.0, 20.0), neighbor("ag_b", Relation.FOLLOW, 30.0, 20.0)])
    c = ask(Q.s1_nearest, r)
    system, user = Q.messages(r, c)
    assert user["content"].startswith(render_prompt(r)) and c.question in user["content"]
    assert "<answer>" in user["content"] and system["role"] == "system"


def test_selection_is_balanced_and_unique():
    pool = []
    for k in range(40):
        r = scene(step=k, agent=f"ag_{k}", time=k)
        cls = "yes" if k % 4 else "no"  # 30 yes, 10 no
        pool.append((r, Q.Candidate("S4", "q", ["yes", "no"], cls, cls)))
    picked = Q.select(pool, Q.TYPES["S4"], 16, random.Random(0), set(), 2, lambda m: 10)
    assert [q["answer"] for q in picked].count("no") == 8 and len(picked) == 16
    assert len({(q["agent_id"], q["step"]) for q in picked}) == 16


# --------------------------------------------------------------------------- scoring

OPTIONS = ["yes", "no"]
GOOD = ("<reasoning>\n[observe] The gap to ag_a is 12.0 m, safe 9.9 m.\n[assess_risk] No risk.\n"
        "[decide] The gap is larger than the safe gap.\n</reasoning>\n<answer>{\"answer\": \"no\"}</answer>")


def test_parse_well_formed_answer():
    p = parse(GOOD, OPTIONS)
    assert p["answer"] == "no" and p["answer_source"] == "answer" and p["structure_ok"]
    assert [k for k, _ in p["steps"]] == ["observe", "assess_risk", "decide"]


def test_parse_fallbacks_and_failures():
    in_decision = GOOD.replace("<answer>", "<decision>").replace("</answer>", "</decision>")
    p = parse(in_decision, OPTIONS)
    assert p["answer"] == "no" and p["answer_source"] == "decision" and not p["structure_ok"]
    assert parse('the answer is {"answer": "YES"}', OPTIONS)["answer"] == "yes"
    assert parse('<answer>{"answer": "maybe"}</answer>', OPTIONS)["answer"] is None
    assert parse(None, OPTIONS)["answer_source"] == "too_long"
    unordered = GOOD.replace("[observe]", "[decide]", 1)
    assert not parse(unordered, OPTIONS)["structure_ok"]


def test_parse_other_step_spellings():
    # as written by the untrained Phi-3: right structure, not the trained [kind] syntax
    loose = GOOD.replace("[observe]", "- observe:").replace("[assess_risk]", "**assess_risk**:") \
        .replace("[decide]", "decide:")
    p = parse(loose, OPTIONS)
    assert [k for k, _ in p["steps"]] == ["observe", "assess_risk", "decide"]
    assert p["structure_ok"] and not p["format_exact"] and p["loose_steps"] == 3
    assert parse(GOOD, OPTIONS)["format_exact"]
    assert parse(GOOD.replace("[assess_risk] No risk.", "No risk."), OPTIONS)["untyped_lines"] == 1


def test_fidelity_checks_numbers_and_vehicles():
    scene_text = "Ego: speed 25.92 m/s\n- ag_a [lead] gap 12.0 m (safe 9.9 m)"
    steps = [("observe", "I drive at 25.9 m/s (93 km/h); ag_a is 12.0 m ahead, ag_z 40 m behind."),
             ("decide", "ignored 123.4")]
    f = fidelity(steps, scene_text)
    assert f["numbers"] == 4 and f["numbers_grounded"] == 3  # 25.9, 93 km/h, 12.0 grounded; 40 is not
    assert f["vehicles_unknown"] == ["ag_z"]


def test_score_and_statistics():
    q = {"id": "S3-001", "type": "S3", "dimension": "spatial", "block": "context", "scenario": "lane_merge",
         "options": OPTIONS, "answer": "no", "messages": [{}, {"content": "gap 12.0 m (safe 9.9 m) ag_a"}]}
    row = score(q, GOOD)
    assert row["correct"] and row["parsed"] and row["numbers_grounded"] == 2
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(0, 5) == pytest.approx(0.0625)
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and wilson(0, 0) is None
    wrong = dict(row, correct=False)
    out = compare([wrong], [row])
    assert out["all"]["only_b_correct"] == 1 and out["all"]["accuracy_b"] == 1.0
