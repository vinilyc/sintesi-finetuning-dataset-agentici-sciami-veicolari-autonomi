"""Conflict and side of every crossing claim in the prompt (formats.conflict_feature)."""

from __future__ import annotations

import itertools

import pytest

from src.agents.policies.intersection import ARMS, RIGHT_OF, movements_conflict
from src.agents.schema import BeliefState, Performative, Topic
from src.dataset.formats import add_conflict_feature, conflict_feature, render_prompt, to_sample
from src.training.data import conversation, with_conflict
from tests.conftest import message
from tests.test_benchmark import scene


def claim(sender, origin, destination, t=9.9, **extra):
    return message(sender, Performative.REQUEST, Topic.CROSSING,
                   {"origin": origin, "destination": destination, "eta": 1.0, "committed": False, **extra}, t=t,
                   msg_id=f"{sender}#{int(t * 10)}")


def crossing_scene(inbox=(), remembered=(), me=("E", "W"), agent="ag_E_3"):
    r = scene(inbox=list(inbox), scenario="unsignalized_intersection", agent=agent,
              extras={"origin": me[0], "destination": me[1], "segment": "approach"})
    return r.model_copy(update={"belief": BeliefState(facts={"waiting_s": 0.0}, remembered=list(remembered))})


def test_the_jam_of_seed_21002():
    # ag_E_3 (E->W) and ag_S_2 (S->W) at the line of seed 21002: each wrote that the other goes first
    assert conflict_feature(("E", "W"), {"origin": "S", "destination": "W"}) == \
        "; conflict with my path: yes (merges: also exits to W); it comes from my left"
    assert conflict_feature(("S", "W"), {"origin": "E", "destination": "W"}) == \
        "; conflict with my path: yes (merges: also exits to W); it comes from my right"


def test_reasons_sides_and_own_arm():
    assert conflict_feature(("E", "W"), {"origin": "E", "destination": "S"}) == \
        "; conflict with my path: no (my own arm E: lane order)"
    assert conflict_feature(("E", "W"), {"origin": "W", "destination": "E"}).endswith(
        "; it comes from the opposite arm")
    crossing = conflict_feature(("E", "W"), {"origin": "N", "destination": "S"})
    assert crossing.startswith("; conflict with my path: yes (crosses: my ") and "it comes from my right" in crossing
    assert conflict_feature(("E", "W"), {"origin": "N"}) == ""  # no movement in the claim


def test_conflict_and_side_match_the_expert_for_every_movement_pair():
    moves = [(o, d) for o, d in itertools.product(ARMS, ARMS) if o != d]
    for me, other in itertools.product(moves, moves):
        text = conflict_feature(me, {"origin": other[0], "destination": other[1]})
        assert text.startswith(f"; conflict with my path: {'yes' if movements_conflict(me, other) else 'no'} (")
        if other[0] == me[0]:
            assert "it comes from" not in text
        elif RIGHT_OF[me[0]] == other[0]:
            assert text.endswith("it comes from my right")
        elif RIGHT_OF[other[0]] == me[0]:
            assert text.endswith("it comes from my left")
        else:
            assert text.endswith("it comes from the opposite arm")


def test_off_by_default_and_only_on_claims_of_others():
    r = crossing_scene(inbox=[claim("ag_S_2", "S", "W"), claim("ag_E_3", "E", "W", t=9.4),
                              message("ag_N_1", Performative.INFORM, Topic.CROSSING, {"status": "cleared"})],
                       remembered=[claim("ag_N_2", "N", "S", t=9.0)])
    plain, on = render_prompt(r), render_prompt(r, conflict=True)
    assert "conflict with my path" not in plain
    assert plain == render_prompt(r, False) and to_sample(r, "cot")["messages"][1]["content"].startswith(plain)
    added = [line for line in on.split("\n") if "conflict with my path" in line]
    assert len(added) == 2  # ag_S_2 in the inbox, ag_N_2 in memory: not my own claim, not a claim without movement
    assert added[0].startswith("- [ag_S_2#99] ag_S_2") and added[1].startswith("- received 1.0 s ago: [ag_N_2#90]")
    # the same lines and nothing else: removing them gives the plain prompt back
    assert on.replace(added[0], added[0].split("; conflict")[0]).replace(
        added[1], added[1].split("; conflict")[0]) == plain


@pytest.mark.parametrize("me", [("E", "W"), ("S", "W"), ("N", "E"), ("W", "S")])
def test_text_version_equals_the_record_version(me):
    inbox = [claim(f"ag_{o}_{i}", o, d, t=9.9 - i / 10) for i, (o, d) in
             enumerate([("S", "W"), ("N", "S"), ("W", "E"), (me[0], "N" if me[1] != "N" else "S")])]
    r = crossing_scene(inbox=inbox, remembered=[claim("ag_X_9", "N", "W", t=8.5, waited=3.0)], me=me)
    for fmt in ("cot", "instruct"):
        plain, on = conversation(r, fmt), conversation(r, fmt, conflict=True)
        assert with_conflict(plain, True) == on and with_conflict(plain, False) == plain
    assert add_conflict_feature(render_prompt(r)) == render_prompt(r, conflict=True)


def test_text_version_leaves_other_scenarios_alone():
    r = scene(inbox=[claim("ag_S_2", "S", "W")])  # convoy: no movement of mine in the context
    assert add_conflict_feature(render_prompt(r)) == render_prompt(r) == render_prompt(r, conflict=True)


# -- style "result": only the result, one fixed line per claim ------------------------------ #

def test_result_style_is_only_yes_no_and_kind():
    assert conflict_feature(("E", "W"), {"origin": "S", "destination": "W"}, "result") == \
        "; conflict with my path: yes (merge)"
    assert conflict_feature(("E", "W"), {"origin": "N", "destination": "S"}, "result") == \
        "; conflict with my path: yes (crossing)"
    assert conflict_feature(("E", "W"), {"origin": "W", "destination": "E"}, "result") == \
        "; conflict with my path: no"
    assert conflict_feature(("E", "W"), {"origin": "E", "destination": "S"}, "result") == \
        "; conflict with my path: no"  # my own arm
    assert conflict_feature(("E", "W"), {"origin": "N"}, "result") == ""


def test_result_style_matches_the_expert_for_every_movement_pair():
    moves = [(o, d) for o, d in itertools.product(ARMS, ARMS) if o != d]
    for me, other in itertools.product(moves, moves):
        text = conflict_feature(me, {"origin": other[0], "destination": other[1]}, "result")
        if not movements_conflict(me, other):
            assert text == "; conflict with my path: no"
        elif other[1] == me[1] and other[0] != me[0]:
            assert text == "; conflict with my path: yes (merge)"
        else:
            assert text == "; conflict with my path: yes (crossing)"
        assert "my right" not in text and "my left" not in text and "opposite" not in text  # no side, no reason


@pytest.mark.parametrize("me", [("E", "W"), ("S", "W"), ("N", "E"), ("W", "S")])
def test_result_style_text_version_equals_the_record_version(me):
    inbox = [claim(f"ag_{o}_{i}", o, d, t=9.9 - i / 10) for i, (o, d) in
             enumerate([("S", "W"), ("N", "S"), ("W", "E"), (me[0], "N" if me[1] != "N" else "S")])]
    r = crossing_scene(inbox=inbox, remembered=[claim("ag_X_9", "N", "W", t=8.5, waited=3.0)], me=me)
    for fmt in ("cot", "instruct"):
        plain, on = conversation(r, fmt), conversation(r, fmt, conflict="result")
        assert with_conflict(plain, "result") == on != conversation(r, fmt, conflict=True)
    on = render_prompt(r, conflict="result")
    assert add_conflict_feature(render_prompt(r), "result") == on
    added = [line for line in on.split("\n") if "conflict with my path" in line]
    others = [m for m in inbox + list(r.belief.remembered) if m.sender != r.agent.id]
    assert len(added) == len(others)  # every claim of another vehicle (inbox and memory), none of mine
    assert all(line.split("; conflict with my path: ")[1] in ("yes (crossing)", "yes (merge)", "no") for line in added)


def test_conflict_option_values():
    from src.dataset.formats import conflict_style
    assert conflict_style(False) is None and conflict_style(None) is None
    assert conflict_style(True) == "full" and conflict_style("full") == "full" and conflict_style("result") == "result"
    with pytest.raises(ValueError):
        conflict_style("side")
    from src.training.config import ModelSettings
    assert ModelSettings(base="b", conflict_feature="result").conflict_feature == "result"
    assert ModelSettings(base="b", conflict_feature=True).conflict_feature is True
    with pytest.raises(ValueError):
        ModelSettings(base="b", conflict_feature="side")
