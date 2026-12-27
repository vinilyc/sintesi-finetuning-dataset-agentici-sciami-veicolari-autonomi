"""Whether the vehicle ahead is moving, one computed line in the intersection prompt (formats.leader_line)."""

from __future__ import annotations

import pytest

from src.agents.policies.intersection import STOPPED_SPEED
from src.agents.schema import Relation
from src.dataset.formats import add_leader_line, leader_line, render_prompt, to_sample
from src.training.config import ModelSettings
from src.training.controller import LearnedController
from src.training.data import conversation, with_view
from tests.conftest import neighbor
from tests.test_benchmark import scene
from tests.test_v2v_cap import claim, junction


def queue(*neighbors, **kwargs):
    r = junction(**kwargs)
    return r.model_copy(update={"perception": r.perception.model_copy(update={"neighbors": list(neighbors)})})


def added(r):
    """The line added by the option; everything else of the prompt must be unchanged."""
    plain, on = render_prompt(r).split("\n"), render_prompt(r, leader_moving=True).split("\n")
    i = next(i for i, s in enumerate(on) if s.startswith("Vehicle ahead"))
    assert on[:i] + on[i + 1:] == plain and on[i + 1].startswith("V2V inbox:")
    return on[i]


def test_only_the_result_with_the_threshold_of_the_queue_rule():
    assert STOPPED_SPEED == 0.5
    assert leader_line(("ag_E_3", 2.49)) == "Vehicle ahead (ag_E_3) moving: yes"
    assert leader_line(("ag_E_3", 0.5)) == "Vehicle ahead (ag_E_3) moving: yes"
    assert leader_line(("ag_E_3", 0.49)) == "Vehicle ahead (ag_E_3) moving: no"
    assert leader_line(None) == "Vehicle ahead: none"


@pytest.mark.parametrize("speed", [0.0, 0.49, 0.5, 0.51, 7.0])
@pytest.mark.parametrize("gap", [-1.2, 0.0, 7.9, 30.0, None])
def test_text_version_equals_the_record_version(speed, gap):
    lead = neighbor("ag_E_3", Relation.LEAD, gap=5.0, speed=speed).model_copy(update={"gap": gap})
    r = queue(lead, neighbor("ag_N_0", Relation.OTHER, gap=None, speed=3.0), inbox=[claim("ag_S_2", "S", "W")],
              remembered=[claim("ag_N_2", "N", "S", age=1.0)])
    assert added(r) == f"Vehicle ahead (ag_E_3) moving: {'yes' if speed >= 0.5 else 'no'}"
    for style in (False, "full", "result"):
        for cap in (None, 0, 15):
            on = render_prompt(r, style, cap, True)
            assert add_leader_line(render_prompt(r, style, cap)) == on == add_leader_line(on)
            for fmt in ("cot", "instruct"):
                want = conversation(r, fmt, style, cap, True)
                assert with_view(conversation(r, fmt), style, cap, True) == want
                # the views can also be added one at a time, in the other order
                assert with_view(with_view(conversation(r, fmt), leader_moving=True), style, cap) == want


def test_no_vehicle_ahead():
    assert added(queue()) == "Vehicle ahead: none"
    r = queue(neighbor("ag_N_0", Relation.OTHER, gap=None, speed=3.0), neighbor("ag_E_9", Relation.FOLLOW, gap=5.0, speed=3.0))
    assert added(r) == "Vehicle ahead: none"
    assert add_leader_line(render_prompt(r)) == render_prompt(r, leader_moving=True)


def test_nearest_vehicle_ahead_as_the_expert():
    r = queue(neighbor("ag_E_1", Relation.LEAD, gap=20.0, speed=5.0),
              neighbor("ag_E_3", Relation.LEAD, gap=6.0, speed=0.0))
    assert added(r) == "Vehicle ahead (ag_E_3) moving: no"
    assert add_leader_line(render_prompt(r)) == render_prompt(r, leader_moving=True)


def test_off_by_default_and_only_at_the_intersection():
    r = queue(neighbor("ag_E_3", Relation.LEAD, gap=6.0, speed=0.0))
    assert "Vehicle ahead" not in render_prompt(r) and "Vehicle ahead" not in str(to_sample(r, "cot")["messages"])
    assert to_sample(r, "cot", leader_moving=True)["messages"][2] == to_sample(r, "cot")["messages"][2]
    assert ModelSettings(base="b").leader_moving is False
    for scenario in ("lane_merge", "adaptive_convoy"):
        other = scene(scenario=scenario)
        assert render_prompt(other, leader_moving=True) == render_prompt(other) == add_leader_line(render_prompt(other))


def test_the_controller_shows_the_line_to_the_model():
    seen = []
    controller = LearnedController(lambda convs: seen.extend(convs) or [None] * len(convs), "cot", leader_moving=True)
    r = queue(neighbor("ag_E_3", Relation.LEAD, gap=6.0, speed=0.0))
    controller._resolve = lambda agent, record, answer: None
    controller.decide([(None, r)])
    assert seen == [conversation(r, "cot", leader_moving=True)]
    assert "\nVehicle ahead (ag_E_3) moving: no\n" in seen[0][1]["content"]
