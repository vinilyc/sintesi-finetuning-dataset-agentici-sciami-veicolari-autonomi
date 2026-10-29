"""Expert policy for the cooperative lane-merge (highway on-ramp) scenario.

Protocol: a merging vehicle that cannot find a safe gap sends a unicast
``REQUEST/merge_gap`` to its prospective follower in the target lane, which
answers ``ACCEPT`` (and then opens a gap or moves left) or ``REJECT``.
"""

from __future__ import annotations

from src.agents.base import VehicleAgent
from src.agents.policies.common import (
    base_facts,
    car_following_options,
    cruise_speed,
    describe_ego,
    describe_neighbor,
    emergency_option,
    gap_of,
    nearest,
    safe_gap,
    stop_speed,
)
from src.agents.reasoning import ReasoningBuilder, assess_risk
from src.agents.schema import (
    DrivingStyle,
    Maneuver,
    Perception,
    Performative,
    Reasoning,
    Relation,
    RiskLevel,
    Role,
    Topic,
)

GAP_ACCEPTANCE = {DrivingStyle.CAUTIOUS: 1.2, DrivingStyle.NORMAL: 1.0, DrivingStyle.ASSERTIVE: 0.75}
REQUEST_RETRY = 3.0  # [s] before re-sending an unanswered or rejected request
YIELD_DURATION = 8.0  # [s] a mainline vehicle keeps its promise to a merger


class MergeAgent(VehicleAgent):
    def belief_facts(self, p: Perception) -> dict:
        facts = self.memory.facts
        yielding = facts.get("yielding_to")
        return {
            **super().belief_facts(p),
            **base_facts(self, p),
            "intent_sent": bool(facts.get("intent_sent", False)),
            "yielding_to": None if yielding is None else {"vehicle": yielding[0],
                                                          "remaining_s": round(yielding[1] - self.now, 1)},
        }

    def reason(self, p: Perception) -> Reasoning:
        rb = ReasoningBuilder()
        segment = p.road.extras.get("segment", "road")
        rb.observe(describe_ego(p, f"on the {segment} segment"))
        rb.assess(assess_risk(p))
        cruise = cruise_speed(p, self.profile)
        emergency_option(p, rb, self)

        if self.descriptor.role == Role.MERGING:
            if p.road.extras.get("on_acceleration_lane"):
                self._merge(p, rb, cruise)
                return rb.decide()
            if segment == "ramp":
                self._approach(p, rb, cruise)
                return rb.decide()
            if segment in ("accel", "main_out"):
                self.descriptor.role = Role.MAINLINE
                rb.recall("My merge is complete: from now on I drive as a mainline vehicle.")
        self._mainline(p, rb, cruise)
        return rb.decide()

    # -- merging vehicle -------------------------------------------------- #

    def _approach(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        d_end = p.road.distance_to_lane_end
        if d_end is not None:
            rb.observe(f"The on-ramp joins the main road; my lane ends in {d_end:.0f} m.")
        if not self.memory.facts.get("intent_sent"):
            self.memory.facts["intent_sent"] = True
            self.send(Performative.INFORM, Topic.STATE, {"intent": "merge", "distance_to_lane_end": d_end})
            rb.communicate("Announcing my intention to merge to the connected vehicles around me.")
        car_following_options(p, rb, self.profile, cruise)

    def _merge(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        v = p.ego.speed
        d_end = p.road.distance_to_lane_end or 0.0
        ll = nearest(p, Relation.LEFT_LEAD)
        lf = nearest(p, Relation.LEFT_FOLLOW)
        rb.observe(
            f"I am on the acceleration lane, which ends in {d_end:.0f} m. In the target lane: "
            f"{describe_neighbor(ll, 'leader')}; {describe_neighbor(lf, 'follower')}."
        )

        factor = GAP_ACCEPTANCE[self.profile.style]
        need_lead = safe_gap(v, ll.speed, self.profile) * factor if ll else 0.0
        need_follow = safe_gap(lf.speed, v, self.profile) * factor if lf else 0.0
        lead_ok = ll is None or gap_of(ll) >= need_lead
        follow_ok = lf is None or gap_of(lf) >= need_follow
        gap_ok = lead_ok and follow_ok
        d_crit = v**2 / (2 * self.profile.comfort_decel) + 15.0
        urgency = max(0.0, 1.0 - d_end / 150.0)
        if d_end < d_crit:
            rb.escalate(RiskLevel.HIGH, f"the acceleration lane ends in {d_end:.0f} m, close to my stopping distance")

        request = self.memory.last_request_to(lf.id, Topic.MERGE_GAP) if lf else None
        reply = self.memory.reply_to(request)
        accepted = reply is not None and reply.performative == Performative.ACCEPT
        rejected = reply is not None and reply.performative == Performative.REJECT
        if reply is not None:
            verb = "accepted" if accepted else "rejected"
            rb.recall(f"{lf.id} {verb} my merge request at t={reply.timestamp:.1f}s ({reply.content}).")
        elif request is not None:
            rb.recall(f"I asked {lf.id} for a gap at t={request.timestamp:.1f}s and I am waiting for an answer.")

        if lf is not None and not follow_ok:
            last = reply or request
            if last is None or (not accepted and self.now - last.timestamp > REQUEST_RETRY):
                self.send(
                    Performative.REQUEST,
                    Topic.MERGE_GAP,
                    {"distance_to_lane_end": round(d_end, 1), "speed": round(v, 2)},
                    receiver=lf.id,
                )
                rb.communicate(f"Asking {lf.id} to open a gap so that I can merge in front of it.")

        if gap_ok:
            note = "The gap in the target lane is safe"
            if ll:
                note += f" (front {gap_of(ll):.1f} m >= {need_lead:.1f} m"
            if lf:
                note += f"{', ' if ll else ' ('}rear {gap_of(lf):.1f} m >= {need_follow:.1f} m"
            note += ")" if ll or lf else ""
            note += ": merge now."
        else:
            note = "The gap in the target lane is too small to merge safely."
        merge_speed = max(v, min(cruise, ll.speed)) if ll else max(v, cruise)
        rb.option(Maneuver.CHANGE_LANE_LEFT, merge_speed, 10 + 8 * urgency, feasible=gap_ok, note=note)

        if accepted and not gap_ok:
            rb.infer(f"{lf.id} is opening a gap for me; I keep pace with it until the gap is large enough.")
            rb.option(
                Maneuver.MAINTAIN_SPEED,
                min(cruise, lf.speed + 0.5),
                7,
                note=f"Keep pace with {lf.id} while it opens the gap.",
            )
        if not lead_ok:
            if ll.speed - 1.5 < v:
                rb.option(Maneuver.DECELERATE, max(0.0, ll.speed - 1.5), 6,
                          note=f"Drop behind {ll.id} to line up with the gap behind it.")
            else:
                rb.option(Maneuver.MAINTAIN_SPEED, v, 6,
                          note=f"{ll.id} is faster than me: keep my speed and let the gap behind it grow.")
        if rejected and not follow_ok:
            rb.infer(f"{lf.id} will not yield: I must let it pass and merge behind it.")
            rb.option(Maneuver.DECELERATE, max(0.0, min(v - 0.5, lf.speed - 2.0)), 6.5,
                      note=f"Let {lf.id} pass and merge behind it.")
        room_ahead = ll is None or gap_of(ll) > need_lead + 10.0
        overtake_speed = min(cruise, lf.speed + 3.0) if lf else cruise
        if lead_ok and not follow_ok and room_ahead and d_end > d_crit and overtake_speed > v + 0.5:
            bonus = 2.0 if self.profile.style == DrivingStyle.ASSERTIVE else 0.0
            rb.option(
                Maneuver.ACCELERATE,
                overtake_speed,
                5 + bonus,
                note=f"There is room ahead: speed up to merge in front of {lf.id}.",
            )
        rb.option(
            Maneuver.STOP,
            stop_speed(d_end, self.profile.comfort_decel, margin=5.0),
            1 + (10 if d_end < d_crit else 0),
            note=f"Prepare to stop before the end of the acceleration lane ({d_end:.0f} m left).",
        )
        rb.option(Maneuver.MAINTAIN_SPEED, min(cruise, v), 2, note="Keep searching for a gap.")

    # -- mainline vehicle ------------------------------------------------- #

    def _left_lane_free(self, p: Perception) -> bool:
        if p.ego.lane_index + 1 >= p.road.num_lanes:
            return False
        v = p.ego.speed
        ll = nearest(p, Relation.LEFT_LEAD)
        lf = nearest(p, Relation.LEFT_FOLLOW)
        return (ll is None or gap_of(ll) >= safe_gap(v, ll.speed, self.profile)) and (
            lf is None or gap_of(lf) >= safe_gap(lf.speed, v, self.profile)
        )

    def _mainline(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        v = p.ego.speed
        lead = nearest(p, Relation.LEAD)
        rb.observe(f"Ahead of me: {describe_neighbor(lead, 'leader')}.")
        left_free = self._left_lane_free(p)
        answered: set[str] = self.memory.facts.setdefault("answered", set())

        for req in sorted(self.memory.requests.values(), key=lambda m: m.timestamp):
            if req.topic != Topic.MERGE_GAP or req.msg_id in answered:
                continue
            answered.add(req.msg_id)
            if not self.profile.cooperative:
                self.send(Performative.REJECT, Topic.MERGE_GAP, {"reason": "not_cooperating"}, req.sender, req.msg_id)
                rb.communicate(f"{req.sender} asked me to open a gap; I decline and keep my speed.")
                continue
            rear = nearest(p, Relation.FOLLOW)
            rear_ok = rear is None or gap_of(rear) >= 0.8 * safe_gap(rear.speed, max(0.0, v - 3.0), self.profile)
            if left_free or rear_ok:
                plan = "change_lane_left" if left_free else "open_gap"
                self.send(Performative.ACCEPT, Topic.MERGE_GAP, {"plan": plan}, req.sender, req.msg_id)
                self.memory.facts["yielding_to"] = (req.sender, self.now + YIELD_DURATION)
                rb.communicate(f"{req.sender} requested a gap to merge: I accept and will {plan.replace('_', ' ')}.")
            else:
                self.send(
                    Performative.REJECT, Topic.MERGE_GAP, {"reason": "vehicle_behind_too_close"}, req.sender, req.msg_id
                )
                rb.communicate(
                    f"{req.sender} requested a gap, but {rear.id} is only {gap_of(rear):.1f} m behind me: "
                    "slowing down would be unsafe, so I reject."
                )

        yielding = self.memory.facts.get("yielding_to")
        if yielding is not None:
            merger_id, until = yielding
            merger = next((n for n in p.neighbors if n.id == merger_id), None)
            if self.now > until or merger is None or merger.relation in (Relation.LEAD, Relation.FOLLOW):
                self.memory.facts.pop("yielding_to")
                rb.recall(f"My commitment to {merger_id} is over (it merged or left my surroundings).")
            else:
                rb.recall(f"I promised {merger_id} to let it merge.")
                rb.infer(f"{merger_id} is still waiting on the acceleration lane ({merger.relation.value}).")
                if left_free:
                    rb.option(
                        Maneuver.CHANGE_LANE_LEFT, cruise, 8, note=f"Move to the left lane to free space for {merger_id}."
                    )
                rb.option(
                    Maneuver.OPEN_GAP,
                    max(0.0, min(v, merger.speed) - 2.0),
                    7,
                    note=f"Slow down slightly to open a gap in front of me for {merger_id}.",
                )
        car_following_options(p, rb, self.profile, cruise)
