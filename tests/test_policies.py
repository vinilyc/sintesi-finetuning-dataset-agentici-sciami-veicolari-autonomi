"""Unit tests of the expert policies on hand-crafted perceptions."""

import pytest

from src.agents.policies import ConvoyAgent, IntersectionAgent, MergeAgent
from src.agents.policies.intersection import Claim, earliest_arrival, has_priority, movements_conflict
from src.agents.schema import Maneuver, Performative, Relation, Role, Topic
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
