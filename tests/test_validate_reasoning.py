"""The patterns of scripts/validate_reasoning.py match the texts the policies write (no silent zero counts)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from src.agents.policies import IntersectionAgent
from src.agents.schema import Maneuver, Role
from tests.conftest import descriptor
from tests.test_policies import _approach, _claim_msg

spec = importlib.util.spec_from_file_location("validate_reasoning", Path(__file__).resolve().parents[1] / "scripts" / "validate_reasoning.py")
vr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vr)


def test_patterns_match_the_intersection_texts(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg("ag_E_0", "E", "W", 0.5, committed=True), _claim_msg("ag_S_0", "S", "E", 0.5),
              _claim_msg("ag_W_9", "W", "S", 9.0)]
    reasoning, action = agent.step(_approach(25.0, claims, v=12.0))
    texts = [s.text for s in reasoning.steps]
    assert reasoning.decision == Maneuver.YIELD
    assert any(vr.PATH.search(t) for t in texts)
    assert any(vr.FREE_ITEM.search(t) for t in texts if vr.NOT_CONFLICTING.search(t))
    found = [m for t in texts for m in vr.INFER.finditer(t)]
    assert {m[1] for m in found} == {"ag_E_0", "ag_W_9"}
    y = next(vr.YIELD.search(t) for t in texts if vr.YIELD.search(t))
    assert float(y[6]) == round(action.target_speed, 1)


def test_follow_pattern_matches_car_following(rng):
    from tests.conftest import neighbor
    from src.agents.schema import Relation
    agent = IntersectionAgent(descriptor("ag_N_1", Role.CROSSING), rng, "N", "S")
    lead = neighbor("ag_N_0", Relation.LEAD, 30.0, 0.0, ego_speed=10.0).model_copy(update={"lane_id": "in_N_0"})
    reasoning, _ = agent.step(_approach(120.0, neighbors=[lead], v=10.0))
    assert any(vr.FOLLOW.search(s.text) for s in reasoning.steps)


def test_group_pattern_matches_the_grouped_sentences(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg(f"ag_E_{i}", "E", "W", 8.0 + i) for i in range(5)] + [_claim_msg("ag_W_9", "W", "E", 9.5)]
    agent.step(_approach(20.0, claims, v=12.0))
    p = _approach(8.0, v=12.0)
    p.timestamp += 0.5
    reasoning, _ = agent.step(p)
    ids = [i[1] for s in reasoning.steps for g in [vr.GROUP.search(s.text)] if g for i in vr.GROUP_ITEM.finditer(g[1])]
    assert ids == ["ag_E_1", "ag_W_9", "ag_E_2"]
    single = "I also go before ag_W_9 (ETA 9.5s), conflicting with my path: it arrives more than 1s after me."
    assert [i[1] for i in vr.GROUP_ITEM.finditer(vr.GROUP.search(single)[1])] == ["ag_W_9"]
