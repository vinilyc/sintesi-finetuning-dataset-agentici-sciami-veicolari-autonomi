"""Unit tests of the expert policies on hand-crafted perceptions."""

import pytest

from src.agents.policies import ConvoyAgent, IntersectionAgent, MergeAgent
from src.agents.policies.intersection import (
    ARMS,
    Claim,
    earliest_arrival,
    has_priority,
    movements_conflict,
    path_relation,
    side_map,
)
from src.agents.schema import Maneuver, Performative, Relation, Role, Topic
from src.dataset.moments import moment_of_text
from tests.conftest import descriptor, ego_state, message, neighbor, perception


def _sent(action, performative, topic):
    return [m for m in action.messages if m.performative == performative and m.topic == topic]


# --------------------------------------------------------------------------- lane merge


def _merge_perception(d_end, lf_gap, lf_speed=25.0, v=15.0, inbox=()):
    neighbors = [neighbor("main_1", Relation.LEFT_FOLLOW, lf_gap, lf_speed, ego_speed=v)] if lf_gap is not None else []
    return perception(ego_state(speed=v, edge="accel"), neighbors, inbox, num_lanes=3, speed_limit=27.8,
                      distance_to_lane_end=d_end, extras={"segment": "accel", "on_acceleration_lane": True})


def test_merger_without_gap_near_lane_end_requests_and_stops(rng):
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    reasoning, action = agent.step(_merge_perception(d_end=20.0, lf_gap=4.0))
    assert reasoning.decision == Maneuver.STOP
    assert not next(o for o in reasoning.options if o.maneuver == Maneuver.CHANGE_LANE_LEFT).feasible
    [request] = _sent(action, Performative.REQUEST, Topic.MERGE_GAP)
    assert request.receiver == "main_1"


def test_merger_with_free_target_lane_merges(rng):
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    reasoning, action = agent.step(_merge_perception(d_end=100.0, lf_gap=None))
    assert reasoning.decision == Maneuver.CHANGE_LANE_LEFT and action.lane_change == 1


def test_merger_does_not_spam_requests(rng):
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    _, first = agent.step(_merge_perception(d_end=120.0, lf_gap=4.0))
    p = _merge_perception(d_end=115.0, lf_gap=4.0)
    p.timestamp += 0.5
    _, second = agent.step(p)
    assert len(_sent(first, Performative.REQUEST, Topic.MERGE_GAP)) == 1
    assert not _sent(second, Performative.REQUEST, Topic.MERGE_GAP)


def test_merger_matches_the_target_lane_speed(rng):
    """On the acceleration lane a slow merger speeds up to the target lane instead of crawling to its end."""
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    p = _merge_perception(d_end=150.0, lf_gap=None, v=19.0)
    p.neighbors = [neighbor("main_2", Relation.LEFT_LEAD, 4.0, 26.0, ego_speed=19.0)]
    reasoning, action = agent.step(p)
    assert reasoning.decision == Maneuver.ACCELERATE and action.target_speed > 21.0


def test_merger_beacons_its_intention_periodically(rng):
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    beacons = []
    for k in range(5):
        p = _merge_perception(d_end=150.0 - 10 * k, lf_gap=None)
        p.timestamp = 10.0 + 0.5 * k
        _, action = agent.step(p)
        beacons += [m for m in _sent(action, Performative.INFORM, Topic.STATE) if m.content["intent"] == "merge"]
    assert [m.timestamp for m in beacons] == [10.0, 11.0, 12.0]
    assert {"x", "speed", "segment", "distance_to_lane_end"} <= set(beacons[0].content)


def _beacon(x, speed=24.0, segment="accel", d_end=100.0, t=9.9):
    return message("ramp_0", Performative.INFORM, Topic.STATE, t=t,
                   content={"intent": "merge", "segment": segment, "x": x, "speed": speed,
                            "distance_to_lane_end": d_end})


def _right_lane_perception(inbox, neighbors=(), v=26.0):
    return perception(ego_state(speed=v, lane_index=1, edge="accel"), neighbors, inbox, num_lanes=3,
                      speed_limit=27.8, extras={"segment": "accel", "on_acceleration_lane": False})


def test_mainline_moves_left_for_an_announced_merger(rng):
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    reasoning, action = agent.step(_right_lane_perception([_beacon(x=40.0)]))
    assert reasoning.decision == Maneuver.CHANGE_LANE_LEFT and action.lane_change == 1


def test_mainline_follows_a_merger_as_virtual_leader(rng):
    """With the left lane busy, a merger projected 15 m ahead makes the vehicle open the gap at once."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    busy = neighbor("main_9", Relation.LEFT_FOLLOW, 2.0, 26.0, ego_speed=26.0)
    reasoning, _ = agent.step(_right_lane_perception([_beacon(x=19.0)], [busy]))  # 0.1 s old: x = 21.4
    assert reasoning.decision == Maneuver.OPEN_GAP
    assert reasoning.chosen_option().target_speed < 24.0
    assert any("as if it were in front of me" in o.note for o in reasoning.options)


@pytest.mark.parametrize("gap, waits", [(10.0, True), (1.7, False)])
def test_mainline_stops_behind_a_stuck_merger_only_if_it_can_let_it_in(rng, gap, waits):
    """A stopped merger 10 m ahead is let in; 1.7 m ahead it cannot get in (deadlock): drive on."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    stuck = neighbor("ramp_0", Relation.RIGHT_LEAD, gap, 0.0, ego_speed=8.0)
    busy = neighbor("main_9", Relation.LEFT_FOLLOW, 2.0, 26.0, ego_speed=8.0)
    reasoning, _ = agent.step(_right_lane_perception([], [stuck, busy], v=8.0))
    assert (reasoning.decision == Maneuver.OPEN_GAP) is waits
    assert any("Stop behind ramp_0" in o.note for o in reasoning.options) is waits


def test_mainline_gives_up_a_promise_it_can_no_longer_keep(rng):
    """Promised to yield, but stopped alongside the merger: braking cannot open its gap any more."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    agent.step(_mainline_perception([request]))
    p = _mainline_perception([])
    p.timestamp += 0.5
    p.neighbors = [neighbor("ramp_0", Relation.RIGHT_LEAD, -1.0, 0.0, ego_speed=0.5)]
    reasoning, _ = agent.step(p)
    assert reasoning.decision != Maneuver.OPEN_GAP
    assert "yielding_to" not in agent.memory.facts
    assert any("cannot get in" in s.text for s in reasoning.steps)


def test_mainline_rejects_a_merger_that_is_not_ahead(rng):
    """Zipper rule: a merger alongside or behind merges behind me, so I do not slow down for it."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    p = _mainline_perception([request])
    p.neighbors = [neighbor("ramp_0", Relation.RIGHT_FOLLOW, 2.0, 20.0, ego_speed=22.0)]
    _, action = agent.step(p)
    [reply] = [m for m in action.messages if m.topic == Topic.MERGE_GAP]
    assert reply.performative == Performative.REJECT and reply.content["reason"] == "alongside"


def _mainline_perception(inbox, lane_index=1, num_lanes=2):
    merger = neighbor("ramp_0", Relation.RIGHT_LEAD, 3.0, 15.0)
    return perception(ego_state(speed=22.0, lane_index=lane_index, edge="accel"), [merger], inbox,
                      num_lanes=num_lanes, speed_limit=27.8, extras={"segment": "accel"})


@pytest.mark.parametrize("cooperative, expected", [(True, Performative.ACCEPT), (False, Performative.REJECT)])
def test_mainline_answers_merge_requests(rng, cooperative, expected):
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE, cooperative=cooperative), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    reasoning, action = agent.step(_mainline_perception([request]))
    [reply] = [m for m in action.messages if m.topic == Topic.MERGE_GAP]
    assert reply.performative == expected and reply.in_reply_to == request.msg_id
    if cooperative:
        assert reasoning.decision == Maneuver.OPEN_GAP
        assert reasoning.chosen_option().target_speed < 22.0


# --------------------------------------------------------------------------- intersection


@pytest.mark.parametrize(
    "a, b, conflict",
    [
        (("N", "S"), ("E", "W"), True),  # crossing straights
        (("N", "S"), ("S", "N"), False),  # opposite straights
        (("N", "E"), ("S", "N"), True),  # left turn vs oncoming straight
        (("N", "W"), ("S", "E"), False),  # two right turns
        (("N", "W"), ("E", "W"), True),  # merging into the same exit
        (("N", "S"), ("N", "E"), False),  # same approach: car following
    ],
)
def test_movement_conflicts(a, b, conflict):
    assert movements_conflict(a, b) is conflict
    assert movements_conflict(b, a) is conflict


def test_path_relation_agrees_with_movements_conflict():
    """The side rule written in the reasoning decides exactly as the geometry used by the policy."""
    moves = [(o, d) for o in ARMS for d in ARMS if o != d]
    for a in moves:
        for b in moves:
            assert path_relation(a, b)[0] == movements_conflict(a, b), (a, b)


def test_side_map_and_relation_texts():
    assert side_map(("N", "S")) == "left exit N, arm E, entry S; right arm W"
    assert side_map(("N", "W")).endswith("right nothing")  # a right turn crosses nobody
    assert path_relation(("N", "S"), ("S", "E"))[1] == "S and E both on my left"
    assert path_relation(("N", "S"), ("W", "E"))[1] == "crosses: W on my right, E on my left"
    assert path_relation(("N", "W"), ("E", "W"))[1] == "merges: also exits to W"


def test_yield_speed_is_computed_in_the_reasoning(rng):
    """Yielding, the target speed is the speed from which the vehicle still stops 1 m before the line."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, action = agent.step(_approach(25.0, [_claim_msg("ag_E_0", "E", "W", 0.5, committed=True)], v=12.0))
    assert reasoning.decision == Maneuver.YIELD
    line = next(s.text for s in reasoning.steps if s.text.startswith("Yield speed"))
    assert f"= {action.target_speed:.1f} m/s (now 12.0 m/s)" in line
    assert action.target_speed < 12.0
    assert any("ag_E_0 (E->W, ETA 0.5s, committed; crosses: E on my left, W on my right) goes before me"
               in s.text for s in reasoning.steps)


def test_non_conflicting_claims_are_listed_with_the_reason(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, _ = agent.step(_approach(40.0, [_claim_msg("ag_S_0", "S", "E", 0.5)]))
    assert any(s.text == "Not conflicting: ag_S_0 (S and E both on my left)."
               for s in reasoning.steps)


def test_my_priority_over_many_vehicles_is_written_once_per_rule(rng):
    """Beyond the first, the vehicles I go before for the same rule share one sentence (shorter answers)."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg(f"ag_E_{i}", "E", "W", 8.0 + i) for i in range(5)]
    reasoning, _ = agent.step(_approach(20.0, claims, v=12.0))
    texts = [s.text for s in reasoning.steps]
    assert sum(t.startswith("I go before") for t in texts) == 1
    assert any(t.startswith("I also go before ag_E_1 (ETA 9.0s), ag_E_2 (ETA 10.0s), ag_E_3 (ETA 11.0s), 1 more, "
                            "all conflicting with my path: each arrives more than 1s after me") for t in texts)


def test_vehicles_before_me_beyond_the_first_are_grouped_by_rule(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg(f"ag_E_{i}", "E", "W", 0.5 + i, committed=True) for i in range(4)]
    reasoning, _ = agent.step(_approach(40.0, claims))
    texts = [s.text for s in reasoning.steps]
    assert reasoning.decision == Maneuver.YIELD
    assert sum("goes before me" in t for t in texts) == 1
    assert any(t.startswith("Also before me: ag_E_1 (ETA 1.5s), ag_E_2 (ETA 2.5s), ag_E_3 (ETA 3.5s), all conflicting "
                            "with my path: "
                            "each is already committed to crossing") for t in texts)
    assert "ag_E_3" in reasoning.rationale or any("ag_E_3" in t for t in texts)


def test_missing_claims_are_grouped_and_the_v2v_loss_said_once(rng):
    """Claims not refreshed since my last decision: one full line, the rest grouped, one V2V-loss sentence."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg(f"ag_E_{i}", "E", "W", 8.0 + i) for i in range(5)] + [_claim_msg("ag_W_9", "W", "E", 9.5)]
    agent.step(_approach(20.0, claims, v=12.0))
    p = _approach(8.0, v=12.0)  # inside the commit zone, no fresh claim
    p.timestamp += 0.5
    reasoning, _ = agent.step(p)
    texts = [s.text for s in reasoning.steps]
    assert reasoning.decision == Maneuver.YIELD
    assert sum(t.startswith("I should go before") for t in texts) == 1
    assert any(t.startswith("I should also go before ag_E_1 (ETA 9.0s), ag_W_9 (ETA 9.5s), ag_E_2 (ETA 10.0s), "
                            "2 more, all conflicting with my path: each arrives more than 1s after me") for t in texts)
    assert sum("V2V loss" in t for t in texts) == 1
    assert "The latest claims of ag_E_0, ag_E_1, ag_W_9 and 3 others are missing (V2V loss)" in "\n".join(texts)
    assert moment_of_text("unsignalized_intersection", "\n".join(texts)) == "ix_claim_missing"


def test_a_single_deferred_vehicle_gets_the_short_sentence(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    claims = [_claim_msg("ag_E_0", "E", "W", 8.0), _claim_msg("ag_W_9", "W", "E", 9.5)]
    reasoning, _ = agent.step(_approach(20.0, claims, v=12.0))
    texts = [s.text for s in reasoning.steps]
    assert "I also go before ag_W_9 (ETA 9.5s), conflicting with my path: it arrives more than 1s after me." in texts


def test_priority_rules():
    me = Claim("ag_b", "N", "S", eta=3.0)
    assert has_priority(Claim("ag_x", "E", "W", eta=9.0, committed=True), me)[0]
    assert has_priority(Claim("ag_x", "E", "W", eta=9.0, emergency=True), me)[0]
    assert has_priority(Claim("ag_x", "E", "W", eta=9.0, waited=6.0), me)[0]
    assert has_priority(Claim("ag_x", "E", "W", eta=1.0), me)[0]
    assert not has_priority(Claim("ag_x", "E", "W", eta=6.0), me)[0]
    assert has_priority(Claim("ag_x", "W", "E", eta=3.2), me)[0]  # W is on the right of N
    assert not has_priority(Claim("ag_x", "E", "W", eta=3.2), me)[0]
    for other in (Claim("ag_x", "E", "W", eta=3.1), Claim("ag_x", "W", "E", eta=3.1)):
        assert has_priority(other, me)[0] != has_priority(me, other)[0]  # antisymmetric


def test_earliest_arrival():
    assert earliest_arrival(0.0, 5.0, 14.0) == 0.0
    assert earliest_arrival(140.0, 14.0, 14.0) == pytest.approx(10.0)
    assert earliest_arrival(4.0, 0.0, 14.0) == pytest.approx(2.0)


def _approach(d, inbox=(), neighbors=(), v=10.0):
    return perception(ego_state(speed=v, heading=180.0, edge="in_N"), neighbors, inbox, num_lanes=1,
                      speed_limit=13.89, distance_to_junction=d, junction_center=(0.0, 0.0),
                      extras={"segment": "approach", "junction_radius": 10.0})


def _claim_msg(sender, origin, dest, eta, committed=False):
    content = dict(status="approaching", origin=origin, destination=dest, eta=eta, committed=committed,
                   emergency=False, speed=10.0, waited=0.0)
    return message(sender, Performative.REQUEST, Topic.CROSSING, content)


def test_agent_yields_to_committed_conflicting_vehicle(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, action = agent.step(_approach(40.0, [_claim_msg("ag_E_0", "E", "W", 0.5, committed=True)]))
    assert reasoning.decision == Maneuver.YIELD
    assert _sent(action, Performative.REQUEST, Topic.CROSSING)[0].content["committed"] is False


def test_agent_ignores_non_conflicting_claims(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, _ = agent.step(_approach(40.0, [_claim_msg("ag_S_0", "S", "N", 0.5, committed=True)]))
    assert reasoning.decision == Maneuver.PROCEED


def test_agent_discards_malformed_claims(rng):
    """A fine-tuned model may send a claim with an origin that is not an arm (round 0: 0.0): the receiver ignores it."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    bad = [_claim_msg("ag_E_0", 0.0, "W", 0.5, committed=True), _claim_msg("ag_W_0", "W", "E", "soon")]
    reasoning, _ = agent.step(_approach(40.0, bad))
    assert reasoning.decision == Maneuver.PROCEED
    assert any("Active crossing claims: 0" in s.text for s in reasoning.steps)


def _executed(agent, record_action, maneuver, committed, status="approaching"):
    """A controller executing another action than the expert's (closed loop), with one crossing claim."""
    from src.training.controller import execute
    from src.agents.schema import Action
    content = dict(status=status, origin=agent.origin, destination=agent.destination, eta=1.0,
                   committed=committed, emergency=False, speed=10.0, waited=0.0)
    model = Action(maneuver=maneuver, target_speed=0.0,
                   messages=[message(agent.id, Performative.REQUEST, Topic.CROSSING, content)])
    record = type("R", (), {"action": record_action})()
    return execute(agent, record, model)


def test_expert_commitment_does_not_leak_when_the_model_stops(rng):
    """The expert commits (label) but the model's stop is executed: the memory must not show a commitment."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, expert_action = agent.step(_approach(8.0, v=10.0))
    assert reasoning.decision == Maneuver.PROCEED and agent.memory.facts.get("committed")
    _executed(agent, expert_action, Maneuver.STOP, committed=False)
    assert not agent.memory.facts.get("committed") and "committed_at" not in agent.memory.facts
    assert agent.belief_facts(_approach(8.0, v=10.0))["committed"] is False
    assert all(not c.committed for c in agent._sent_claims.values())


def test_model_commitment_is_kept(rng):
    """The model commits itself where the expert yields: the memory shows the model's commitment."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    reasoning, expert_action = agent.step(_approach(40.0, [_claim_msg("ag_E_0", "E", "W", 0.5, committed=True)]))
    assert reasoning.decision == Maneuver.YIELD and not agent.memory.facts.get("committed")
    _executed(agent, expert_action, Maneuver.PROCEED, committed=True, status="committed")
    assert agent.memory.facts["committed"] is True and agent.memory.facts["committed_at"] == agent.now
    assert agent._sent_claims[round(agent.now, 2)].committed


def test_expert_execution_is_unchanged(rng):
    """Without a controller nothing is adopted: the expert keeps its own commitment."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    agent.step(_approach(8.0, v=10.0))
    assert agent.memory.facts["committed"] is True


def test_queued_vehicle_follows_its_leader(rng):
    agent = IntersectionAgent(descriptor("ag_N_1", Role.CROSSING), rng, "N", "S")
    lead = neighbor("ag_N_0", Relation.LEAD, 4.0, 0.0, ego_speed=0.5).model_copy(update={"lane_id": "in_N_0"})
    reasoning, _ = agent.step(_approach(12.0, neighbors=[lead], v=0.5))
    assert reasoning.decision == Maneuver.STOP
    assert any("queued" in s.text for s in reasoning.steps)


def test_vehicle_crossing_ahead_is_not_a_queue(rng):
    """A leader inside the junction (another lane) must not make the agent skip the negotiation."""
    agent = IntersectionAgent(descriptor("ag_N_1", Role.CROSSING), rng, "N", "E")
    crossing = neighbor("ag_W_0", Relation.LEAD, 3.0, 6.0, ego_speed=5.0).model_copy(update={"lane_id": ":C_4_0"})
    claim = _claim_msg("ag_W_0", "W", "E", 0.0, committed=True)
    reasoning, _ = agent.step(_approach(4.0, [claim], neighbors=[crossing], v=5.0))
    assert not any("queued" in s.text for s in reasoning.steps)
    assert reasoning.decision in (Maneuver.YIELD, Maneuver.STOP)


def test_agent_does_not_commit_on_a_stale_claim(rng):
    """Within stopping distance, a missing fresh claim of a conflicting vehicle blocks the commitment."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    old = _claim_msg("ag_E_0", "E", "W", 3.0).model_copy(update={"timestamp": 9.4})
    agent.step(_approach(30.0, [old], v=10.0).model_copy(update={"timestamp": 9.5}))
    reasoning, action = agent.step(_approach(8.0, v=10.0))  # t=10.0: no new claim from ag_E_0 since 9.4
    assert reasoning.decision != Maneuver.PROCEED
    assert _sent(action, Performative.REQUEST, Topic.CROSSING)[0].content["committed"] is False
    assert any("missing" in s.text for s in reasoning.steps)


def test_agent_yields_to_unannounced_vehicle_on_its_right(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    # legacy vehicle on the W arm (right of N), 20 m from the centre, heading east towards it
    legacy = neighbor("bg_W_0", Relation.OTHER, None, 10.0, x=-20.0, y=-1.5, heading=90.0, distance=30.0)
    reasoning, _ = agent.step(_approach(20.0, neighbors=[legacy]))
    assert reasoning.decision == Maneuver.YIELD


# --------------------------------------------------------------------------- convoy

MEMBERS = ["ag_pl_0", "ag_pl_1", "ag_pl_2"]


def _follower(rng, vid="ag_pl_1"):
    return ConvoyAgent(descriptor(vid, Role.PLATOON_FOLLOWER, time_headway=0.6), rng, "P0", "ag_pl_0", MEMBERS)


def _pred_state(sender="ag_pl_0", accel=0.0):
    return message(sender, Performative.INFORM, Topic.PLATOON,
                   {"platoon_id": "P0", "speed": 25.0, "accel": accel, "x": 0, "y": 0, "members": MEMBERS})


def _convoy_perception(lead, inbox, v=25.0):
    return perception(ego_state(speed=v), [lead], inbox, speed_limit=33.3, extras={"platoon_id": "P0"})


def test_follower_uses_cacc_with_fresh_v2v(rng):
    agent = _follower(rng)
    reasoning, action = agent.step(_convoy_perception(neighbor("ag_pl_0", Relation.LEAD, 17.0, 25.0, 25.0),
                                                      [_pred_state()]))
    assert reasoning.decision == Maneuver.FOLLOW
    assert any("CACC" in s.text for s in reasoning.steps)
    assert _sent(action, Performative.INFORM, Topic.PLATOON)


def test_follower_falls_back_to_acc_without_v2v(rng):
    reasoning, _ = _follower(rng).step(_convoy_perception(neighbor("ag_pl_0", Relation.LEAD, 17.0, 25.0, 25.0), []))
    assert any("ACC, headway 1.20s" in s.text for s in reasoning.steps)


def test_follower_opens_gap_on_cut_in(rng):
    agent = _follower(rng, "ag_pl_2")
    intruder = neighbor("bg_cutin_0", Relation.LEAD, 8.0, 25.0, 25.0)
    reasoning, action = agent.step(_convoy_perception(intruder, [_pred_state("ag_pl_1")]))
    assert reasoning.decision == Maneuver.OPEN_GAP
    assert _sent(action, Performative.INFORM, Topic.CUT_IN)[0].content["intruder"] == "bg_cutin_0"


def test_follower_brakes_on_v2v_hazard_warning(rng):
    warn = message("ag_pl_0", Performative.WARN, Topic.HAZARD, {"reason": "slow_vehicle_ahead", "recommended_speed": 8.0},
                   msg_id="ag_pl_0#2")
    reasoning, _ = _follower(rng).step(
        _convoy_perception(neighbor("ag_pl_0", Relation.LEAD, 17.0, 25.0, 25.0), [_pred_state(), warn]))
    assert reasoning.decision == Maneuver.DECELERATE
    assert reasoning.chosen_option().target_speed == 8.0


@pytest.mark.parametrize("max_size, expected", [(8, Performative.ACCEPT), (3, Performative.REJECT)])
def test_leader_handles_join_requests(rng, max_size, expected):
    leader = ConvoyAgent(descriptor("ag_pl_0", Role.PLATOON_LEADER, time_headway=0.6), rng, "P0", "ag_pl_0",
                         MEMBERS, max_size=max_size)
    request = message("ag_join_0", Performative.REQUEST, Topic.PLATOON_JOIN, receiver="ag_pl_0")
    p = perception(ego_state(speed=25.0), [], [request], speed_limit=33.3, extras={"scheduled_speed": 25.0})
    _, action = leader.step(p)
    [reply] = [m for m in action.messages if m.topic == Topic.PLATOON_JOIN]
    assert reply.performative == expected
    assert ("ag_join_0" in leader.members) is (expected == Performative.ACCEPT)


# --------------------------------------------------------------------------- closed loop: model actions adopted


def _execute(agent, expert_action, maneuver, messages=()):
    """A controller executing another action than the expert's (closed loop)."""
    from src.agents.schema import Action
    from src.training.controller import execute
    record = type("R", (), {"action": expert_action})()
    return execute(agent, record, Action(maneuver=maneuver, target_speed=20.0, messages=list(messages)))


def test_silent_merger_beacons_again_at_the_next_step(rng):
    """The expert beacons (label) but the model sends nothing: the beacon timer must not advance."""
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    _, expert_action = agent.step(_merge_perception(d_end=150.0, lf_gap=None))
    assert _sent(expert_action, Performative.INFORM, Topic.STATE)
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED)
    assert "intent_at" not in agent.memory.facts and not agent.belief_facts(
        _merge_perception(d_end=150.0, lf_gap=None))["intent_sent"]
    p = _merge_perception(d_end=145.0, lf_gap=None)
    p.timestamp += 0.5
    _, second = agent.step(p)
    assert _sent(second, Performative.INFORM, Topic.STATE)


def test_model_beacon_resets_the_timer(rng):
    agent = MergeAgent(descriptor("ramp_0", Role.MERGING), rng)
    _, expert_action = agent.step(_merge_perception(d_end=150.0, lf_gap=None))
    beacon = message("ramp_0", Performative.INFORM, Topic.STATE, {"intent": "merge", "x": 0.0, "speed": 15.0},
                     t=agent.now, msg_id="ramp_0#pending0")
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED, [beacon])
    assert agent.memory.facts["intent_at"] == agent.now and agent.memory.facts["intent_sent"] is True


def test_unanswered_merge_request_stays_pending_and_no_promise_leaks(rng):
    """The expert accepts (label) but the model sends no reply: no promise, the request is still to answer."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    _, expert_action = agent.step(_mainline_perception([request]))
    assert agent.memory.facts["yielding_to"][0] == "ramp_0"
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED)
    assert "yielding_to" not in agent.memory.facts
    assert request.msg_id not in agent.memory.facts["answered"]
    p = _mainline_perception([])
    p.timestamp += 0.5
    _, second = agent.step(p)  # the expert answers it now
    [reply] = [m for m in second.messages if m.topic == Topic.MERGE_GAP]
    assert reply.in_reply_to == request.msg_id


def test_model_acceptance_is_a_promise(rng):
    """The non-cooperative expert rejects (label) but the model accepts: the model's promise is kept."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE, cooperative=False), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    _, expert_action = agent.step(_mainline_perception([request]))
    accept = message("main_1", Performative.ACCEPT, Topic.MERGE_GAP, {"plan": "open_gap"}, receiver="ramp_0",
                     in_reply_to=request.msg_id, t=agent.now, msg_id="main_1#pending0")
    _execute(agent, expert_action, Maneuver.OPEN_GAP, [accept])
    assert agent.memory.facts["yielding_to"][0] == "ramp_0"
    assert request.msg_id in agent.memory.facts["answered"]


def test_silent_follower_notifies_the_cut_in_later(rng):
    agent = _follower(rng, "ag_pl_2")
    intruder = neighbor("bg_cutin_0", Relation.LEAD, 8.0, 25.0, 25.0)
    _, expert_action = agent.step(_convoy_perception(intruder, [_pred_state("ag_pl_1")]))
    assert _sent(expert_action, Performative.INFORM, Topic.CUT_IN)
    _execute(agent, expert_action, Maneuver.OPEN_GAP)
    assert "bg_cutin_0" not in agent.memory.facts["cut_in_notified"]
    p = _convoy_perception(intruder, [_pred_state("ag_pl_1")])
    p.timestamp += 0.5
    _, second = agent.step(p)
    assert _sent(second, Performative.INFORM, Topic.CUT_IN)


def test_leader_does_not_admit_a_joiner_the_model_did_not_accept(rng):
    leader = ConvoyAgent(descriptor("ag_pl_0", Role.PLATOON_LEADER, time_headway=0.6), rng, "P0", "ag_pl_0",
                         list(MEMBERS))
    request = message("ag_join_0", Performative.REQUEST, Topic.PLATOON_JOIN, receiver="ag_pl_0")
    p = perception(ego_state(speed=25.0), [], [request], speed_limit=33.3, extras={"scheduled_speed": 25.0})
    _, expert_action = leader.step(p)
    assert "ag_join_0" in leader.members
    _execute(leader, expert_action, Maneuver.MAINTAIN_SPEED)
    assert leader.members == MEMBERS and request.msg_id not in leader.memory.facts["answered"]


def test_leader_admits_a_joiner_the_model_accepted(rng):
    leader = ConvoyAgent(descriptor("ag_pl_0", Role.PLATOON_LEADER, time_headway=0.6), rng, "P0", "ag_pl_0",
                         list(MEMBERS), max_size=3)
    request = message("ag_join_0", Performative.REQUEST, Topic.PLATOON_JOIN, receiver="ag_pl_0")
    p = perception(ego_state(speed=25.0), [], [request], speed_limit=33.3, extras={"scheduled_speed": 25.0})
    _, expert_action = leader.step(p)  # full: the expert rejects
    accept = message("ag_pl_0", Performative.ACCEPT, Topic.PLATOON_JOIN,
                     {"platoon_id": "P0", "tail": MEMBERS[-1], "members": MEMBERS + ["ag_join_0"]},
                     receiver="ag_join_0", in_reply_to=request.msg_id, t=leader.now, msg_id="ag_pl_0#pending0")
    _execute(leader, expert_action, Maneuver.MAINTAIN_SPEED, [accept])
    assert leader.members == MEMBERS + ["ag_join_0"] and request.msg_id in leader.memory.facts["answered"]


@pytest.mark.parametrize("make", ["merger", "mainline", "follower", "leader"])
def test_executing_the_expert_action_changes_nothing(rng, make):
    """Executing exactly the expert's action through the controller leaves the expert's state as it was."""
    import copy
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    join = message("ag_join_0", Performative.REQUEST, Topic.PLATOON_JOIN, receiver="ag_pl_0")
    agent, p = {
        "merger": (MergeAgent(descriptor("ramp_0", Role.MERGING), rng), _merge_perception(d_end=150.0, lf_gap=4.0)),
        "mainline": (MergeAgent(descriptor("main_1", Role.MAINLINE), rng), _mainline_perception([request])),
        "follower": (_follower(rng, "ag_pl_2"),
                     _convoy_perception(neighbor("bg_cutin_0", Relation.LEAD, 8.0, 25.0, 25.0), [_pred_state("ag_pl_1")])),
        "leader": (ConvoyAgent(descriptor("ag_pl_0", Role.PLATOON_LEADER, time_headway=0.6), rng, "P0", "ag_pl_0",
                               list(MEMBERS)),
                   perception(ego_state(speed=25.0), [], [join], speed_limit=33.3, extras={"scheduled_speed": 25.0})),
    }[make]
    _, expert_action = agent.step(p)
    expected = copy.deepcopy(agent.memory.facts)
    _execute(agent, expert_action, expert_action.maneuver, expert_action.messages)
    facts = {k: v for k, v in agent.memory.facts.items() if k != "last_maneuver"}
    assert facts == {k: v for k, v in expected.items() if k != "last_maneuver"}


def _mainline_at(inbox, neighbors, now=10.0):
    return perception(ego_state(speed=22.0, lane_index=1, edge="accel"), neighbors, inbox, now=now,
                      num_lanes=2, speed_limit=27.8, extras={"segment": "accel"})


@pytest.mark.parametrize("where", ["merged_in_front", "out_of_sight"])
def test_model_acceptance_does_not_revive_a_promise_the_expert_dropped(rng, where):
    """The request arrives when the merger has already merged or is not seen: the expert accepts and drops the
    promise in the same step (perception).  Executing the same acceptance must not bring the promise back."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    request = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1")
    seen = [neighbor("ramp_0", Relation.LEAD, 6.0, 22.0, ego_speed=22.0)] if where == "merged_in_front" else []
    _, expert_action = agent.step(_mainline_at([request], seen))
    assert _sent(expert_action, Performative.ACCEPT, Topic.MERGE_GAP) and "yielding_to" not in agent.memory.facts
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED, expert_action.messages)
    assert "yielding_to" not in agent.memory.facts and request.msg_id in agent.memory.facts["answered"]


def test_silent_model_does_not_restore_an_expired_promise(rng):
    """An old promise expires while the expert accepts a new request in the same step (overwriting it before its
    expiry check).  The model stays silent: the expired promise must not come back."""
    agent = MergeAgent(descriptor("main_1", Role.MAINLINE), rng)
    first = message("ramp_1", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1", t=9.9, msg_id="ramp_1#1")
    near = [neighbor("ramp_1", Relation.RIGHT_LEAD, 3.0, 15.0, ego_speed=22.0)]
    agent.step(_mainline_at([first], near, now=10.0))
    assert agent.memory.facts["yielding_to"][0] == "ramp_1"
    second = message("ramp_0", Performative.REQUEST, Topic.MERGE_GAP, receiver="main_1", t=18.4, msg_id="ramp_0#1")
    both = near + [neighbor("ramp_0", Relation.RIGHT_LEAD, 20.0, 15.0, ego_speed=22.0)]
    _, expert_action = agent.step(_mainline_at([second], both, now=18.5))
    assert agent.memory.facts["yielding_to"][0] == "ramp_0"
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED)
    assert "yielding_to" not in agent.memory.facts


def _exit(now=10.0):
    return perception(ego_state(speed=10.0, heading=180.0, edge="out_S"), [], [], now=now, num_lanes=1,
                      speed_limit=13.89, junction_center=(0.0, 0.0), extras={"segment": "exit", "junction_radius": 10.0})


def test_silent_model_releases_the_claim_at_the_next_step(rng):
    """The expert releases its crossing claim once (label) but the model sends nothing: the claim is not cleared,
    and the expert labels the release again at the next step."""
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    _, expert_action = agent.step(_exit())
    assert [m.content["status"] for m in expert_action.messages if m.topic == Topic.CROSSING] == ["cleared"]
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED)
    assert "cleared" not in agent.memory.facts and agent.belief_facts(_exit())["cleared"] is False
    _, second = agent.step(_exit(10.5))
    assert [m.content["status"] for m in second.messages if m.topic == Topic.CROSSING] == ["cleared"]


def test_model_release_clears_the_claim(rng):
    agent = IntersectionAgent(descriptor("ag_N_0", Role.CROSSING), rng, "N", "S")
    _, expert_action = agent.step(_exit())
    _execute(agent, expert_action, Maneuver.MAINTAIN_SPEED, expert_action.messages)
    assert agent.memory.facts["cleared"] is True
    _, second = agent.step(_exit(10.5))
    assert not [m for m in second.messages if m.topic == Topic.CROSSING]
