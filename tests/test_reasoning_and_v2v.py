import random

from src.agents.reasoning import assess_risk, risk_from_ttc
from src.agents.schema import Performative, Relation, RiskLevel, Topic
from src.simulation.v2v import V2VChannel
from tests.conftest import ego_state, message, neighbor, perception


def test_risk_levels_follow_ttc_thresholds():
    assert risk_from_ttc(None) == RiskLevel.NONE
    assert risk_from_ttc(1.0) == RiskLevel.CRITICAL
    assert risk_from_ttc(2.0) == RiskLevel.HIGH
    assert risk_from_ttc(4.0) == RiskLevel.MEDIUM
    assert risk_from_ttc(7.0) == RiskLevel.LOW
    assert risk_from_ttc(20.0) == RiskLevel.NONE


def test_assess_risk_reports_the_critical_vehicle():
    p = perception(ego_state(speed=20), [neighbor("a", Relation.LEAD, 10.0, 10.0)])
    risk = assess_risk(p)
    assert risk.level == RiskLevel.CRITICAL and risk.min_ttc == 1.0
    assert "a" in risk.factors[0]


def _channel(**kw):
    defaults = dict(comm_range=100.0, packet_loss=0.0, latency_steps=1, rng=random.Random(0))
    defaults.update(kw)
    return V2VChannel(**defaults)


def test_broadcast_respects_range_and_excludes_sender():
    ch = _channel()
    ch.send(message("a", Performative.INFORM, Topic.STATE), step=0, position=(0, 0))
    out = ch.deliver(1, {"a": (0, 0), "b": (50, 0), "c": (500, 0)})
    assert set(out) == {"b"}
    assert ch.stats["out_of_range"] == 1


def test_latency_delays_delivery():
    ch = _channel(latency_steps=3)
    ch.send(message("a", Performative.INFORM, Topic.STATE), step=0, position=(0, 0))
    assert ch.deliver(2, {"b": (1, 0)}) == {}
    assert "b" in ch.deliver(3, {"b": (1, 0)})


def test_unicast_and_total_loss():
    ch = _channel()
    ch.send(message("a", Performative.REQUEST, Topic.MERGE_GAP, receiver="c"), step=0, position=(0, 0))
    assert set(ch.deliver(1, {"b": (1, 0), "c": (2, 0)})) == {"c"}
    lossy = _channel(packet_loss=1.0)
    lossy.send(message("a", Performative.INFORM, Topic.STATE), step=0, position=(0, 0))
    assert lossy.deliver(1, {"b": (1, 0)}) == {} and lossy.stats["lost"] == 1
