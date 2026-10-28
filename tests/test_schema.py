"""The data model enforces the consistency invariants of the dataset."""

import json

import pytest
from pydantic import ValidationError

from src.agents.reasoning import ReasoningBuilder
from src.agents.schema import (
    Action,
    DecisionStep,
    Maneuver,
    Option,
    Performative,
    Reasoning,
    ReasoningKind,
    ReasoningStep,
    RiskAssessment,
    Role,
    Topic,
    V2VMessage,
)
from tests.conftest import descriptor, ego_state, perception


def _reasoning(decision=Maneuver.MAINTAIN_SPEED, options=None):
    options = options or [Option(maneuver=Maneuver.MAINTAIN_SPEED, target_speed=20, utility=5)]
    return Reasoning(steps=[ReasoningStep(kind=ReasoningKind.OBSERVE, text="x")], risk=RiskAssessment(),
                     options=options, decision=decision, rationale="r", confidence=0.9)


def _step(**overrides):
    fields = dict(episode_id="ep", scenario="s", step=1, time=0.1, agent=descriptor("ag_0", Role.MAINLINE),
                  perception=perception(ego_state()), reasoning=_reasoning(),
                  action=Action(maneuver=Maneuver.MAINTAIN_SPEED, target_speed=20))
    fields.update(overrides)
    return DecisionStep(**fields)


def test_valid_step_roundtrips_through_json():
    step = _step()
    assert DecisionStep.model_validate_json(step.model_dump_json()) == step


def test_decision_must_be_a_feasible_option():
    with pytest.raises(ValidationError, match="not a feasible option"):
        _reasoning(decision=Maneuver.STOP)
    infeasible = [Option(maneuver=Maneuver.STOP, utility=9, feasible=False),
                  Option(maneuver=Maneuver.MAINTAIN_SPEED, utility=1)]
    with pytest.raises(ValidationError, match="not a feasible option"):
        _reasoning(decision=Maneuver.STOP, options=infeasible)


def test_decision_must_have_the_highest_utility():
    options = [Option(maneuver=Maneuver.STOP, utility=9), Option(maneuver=Maneuver.MAINTAIN_SPEED, utility=1)]
    with pytest.raises(ValidationError, match="highest utility"):
        _reasoning(decision=Maneuver.MAINTAIN_SPEED, options=options)


def test_options_must_be_distinct():
    options = [Option(maneuver=Maneuver.STOP, utility=1), Option(maneuver=Maneuver.STOP, utility=2)]
    with pytest.raises(ValidationError, match="distinct"):
        _reasoning(decision=Maneuver.STOP, options=options)


def test_lane_change_must_match_maneuver():
    Action(maneuver=Maneuver.CHANGE_LANE_LEFT, lane_change=1)
    Action(maneuver=Maneuver.CHANGE_LANE_RIGHT, lane_change=-1)
    with pytest.raises(ValidationError):
        Action(maneuver=Maneuver.CHANGE_LANE_LEFT, lane_change=0)
    with pytest.raises(ValidationError):
        Action(maneuver=Maneuver.DECELERATE, lane_change=1)


def test_action_must_implement_the_decision():
    with pytest.raises(ValidationError, match="must equal"):
        _step(action=Action(maneuver=Maneuver.STOP, target_speed=0))


def test_replies_need_a_reference():
    with pytest.raises(ValidationError, match="in_reply_to"):
        V2VMessage(msg_id="a#1", sender="a", performative=Performative.ACCEPT, topic=Topic.MERGE_GAP, timestamp=0)


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        Action(maneuver=Maneuver.STOP, unexpected=1)


def test_json_schema_is_exportable():
    schema = DecisionStep.model_json_schema()
    assert {"perception", "reasoning", "action"} <= set(schema["properties"])
    json.dumps(schema)


def test_builder_output_always_validates():
    rb = ReasoningBuilder()
    rb.observe("o")
    rb.option(Maneuver.STOP, 0, 3)
    rb.option(Maneuver.PROCEED, 10, 8, feasible=False)
    rb.option(Maneuver.YIELD, 5, 6)
    rb.option(Maneuver.YIELD, 4, 2)  # a worse duplicate is ignored
    r = rb.decide()
    assert r.decision == Maneuver.YIELD
    assert r.chosen_option().target_speed == 5
    assert [s.kind for s in r.steps][-2:] == [ReasoningKind.CONSIDER_OPTIONS, ReasoningKind.DECIDE]
    assert 0.5 <= r.confidence <= 1.0
