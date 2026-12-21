"""Expert policy for the cooperative lane-merge (highway on-ramp) scenario.

Protocol (3.0):

* a merging vehicle beacons its intention (``INFORM/state`` with position and speed)
  until it has merged, every ``INTENT_PERIOD`` on the ramp and more often on the
  acceleration lane;
* on the acceleration lane it matches the speed of the target lane, lines up with a
  gap and merges when both the front and the rear gap fit (a shortened headway, shorter
  still as the lane runs out); when the gap is too small it sends a unicast
  ``REQUEST/merge_gap`` to its prospective follower, which answers ``ACCEPT`` (and then
  opens a gap or moves left) or ``REJECT`` (also when the merger is not ahead of it:
  zipper rule, the vehicle in front goes first);
* connected cooperative mainline vehicles on the right lane use the beacons to make
  room before they are asked: they move left when the left lane is free (courtesy lane
  change), follow a merger projected onto their lane as a virtual leader (the gap opens
  gradually) and stop behind a merger stuck at the end of the acceleration lane;
* a vehicle already closer than ``PASS_GAP`` to a stopped merger (or alongside it) can no
  longer let it in, even if it promised to: it drives on and the vehicle behind it lets the
  merger in (3.0: waiting there deadlocked both and blocked the lane).
"""

from __future__ import annotations

from src.agents.base import VehicleAgent
from src.agents.policies.common import (
    GAP_CLOSING_TIME,
    MAX_DECEL,
    SPEED_BAND,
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
    Action,
    AgentProfile,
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
MERGE_HEADWAY = 0.6  # share of the time headway accepted when merging (the new follower then restores it)
REQUEST_RETRY = 3.0  # [s] before re-sending an unanswered or rejected request
REQUEST_WAIT = 1.5  # [s] a merger waits for an answer before giving up on the gap (legacy vehicles never answer)
URGENCY_DISTANCE = 150.0  # [m] from the end of the acceleration lane at which the urgency to merge starts growing
URGENT_HEADWAY = 0.6  # share of the merge headway given up at the very end of the acceleration lane
YIELD_DURATION = 8.0  # [s] a mainline vehicle keeps its promise to a merger
YIELD_GAP = (5.0, 1.0)  # gap [m] + headway [s] x merger speed that a yielding vehicle leaves in front of itself
YIELD_TIME = 2.0  # [s] over which a yielding vehicle corrects its position behind the merger
STOPPED_MERGER = 3.0  # [m/s] a merger slower than this near the end of the acceleration lane is let in (zipper)
STUCK_DISTANCE = 30.0  # [m] from the end of the acceleration lane
INTENT_PERIOD = 1.5  # [s] between two merge-intent beacons of a merging vehicle on the ramp...
INTENT_PERIOD_ACCEL = 1.0  # [s] ...and on the acceleration lane, where the mainline vehicles track it
INTENT_TTL = 2.0  # [s] a merge-intent beacon is acted upon (= what the agent memory recalls)
COURTESY_AHEAD = 150.0  # [m] a mainline vehicle makes room for mergers up to this far ahead of it...
COURTESY_BEHIND = 10.0  # [m] ...or this far behind it
ALIGN_TIME = 3.0  # [s] over which a merger corrects its position with respect to the chosen gap
MAX_ALIGN = 3.0  # [m/s] largest speed difference used to line up with a gap
DROP_BACK = 5.0  # [m/s] largest speed difference used to drop back behind a target-lane vehicle
STOP_DECEL = 4.5  # [m/s^2] braking still accepted to stop before the end of the acceleration lane
STOP_MARGIN = 5.0  # [m] before the end of the acceleration lane
PASS_GAP = 4.0  # [m] a mainline vehicle closer than this to a stopped merger cannot let it in: it drives on


def merge_urgency(distance_to_lane_end: float) -> float:
    """0 far from the end of the acceleration lane, 1 at its end."""
    return max(0.0, 1.0 - distance_to_lane_end / URGENCY_DISTANCE)


def merge_gap(v_follower: float, v_leader: float, profile: AgentProfile, urgency: float = 0.0) -> float:
    """Smallest gap a merger accepts in the target lane: a shortened headway, shorter still as the
    acceleration lane runs out, plus the braking margin."""
    braking = max(0.0, (v_follower**2 - v_leader**2) / (2 * MAX_DECEL))
    headway = MERGE_HEADWAY * (1.0 - URGENT_HEADWAY * urgency) * GAP_ACCEPTANCE[profile.style] * profile.time_headway
    return profile.min_gap + headway * v_follower + braking


def follow_target(v: float, gap: float, lead_speed: float, profile: AgentProfile, cruise: float) -> float:
    """Car-following target speed behind a leader (as in ``car_following_options``)."""
    safe = safe_gap(v, lead_speed, profile)
    if gap < safe:
        return max(0.0, min(cruise, lead_speed - 0.5))
    return min(cruise, lead_speed + (gap - safe) / GAP_CLOSING_TIME)


def _longitudinal(target: float, v: float) -> Maneuver:
    if target > v + SPEED_BAND:
        return Maneuver.ACCELERATE
    if target < v - SPEED_BAND:
        return Maneuver.DECELERATE
    return Maneuver.MAINTAIN_SPEED


class MergeAgent(VehicleAgent):
    def belief_facts(self, p: Perception) -> dict:
        facts = self.memory.facts
        yielding = facts.get("yielding_to")
        return {
            **super().belief_facts(p),
            **base_facts(self, p),
            "intent_sent": bool(facts.get("intent_sent", False)),
            "beacon_age_s": None if facts.get("intent_at") is None else round(self.now - facts["intent_at"], 1),
            "yielding_to": None if yielding is None else {"vehicle": yielding[0],
                                                          "remaining_s": round(yielding[1] - self.now, 1)},
        }

    def reason(self, p: Perception) -> Reasoning:
        facts = self.memory.facts
        # the decision-dependent state before the expert decides, for adopt()
        self._before = (facts.get("intent_sent"), facts.get("intent_at"), set(facts.get("answered", ())),
                        facts.get("yielding_to"))
        self._promised = None  # merger the expert promises a gap to at this step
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

    def adopt(self, action: Action) -> None:
        """The executed action replaced the expert's: beacon, answered requests and promise follow its messages.

        The expert reasons as if its own messages were sent: a beacon resets the beacon timer, a reply marks
        the request as answered and an acceptance promises a gap.  Without this a model that stays silent
        would never beacon again (the timer says it just did), would leave requests unanswered for good and
        would show a promise it never made.  The changes driven by perception (a promise that is over, the
        end of the merge) are kept.
        """
        before = getattr(self, "_before", None)
        if before is None:  # adopt without a decision of the expert in this step: nothing to undo
            return
        facts = self.memory.facts
        intent_sent, intent_at, answered, yielding = before
        if any(m.topic == Topic.STATE and m.content.get("intent") == "merge" for m in action.messages):
            facts["intent_sent"], facts["intent_at"] = True, self.now
        else:
            for key, value in (("intent_sent", intent_sent), ("intent_at", intent_at)):
                if value is None:
                    facts.pop(key, None)
                else:
                    facts[key] = value
        replies = self.replies(action, Topic.MERGE_GAP)
        if "answered" in facts or answered or replies:
            facts["answered"] = answered | set(replies)
        accepted = [sender for sender, perf in replies.values() if perf == Performative.ACCEPT]
        post = facts.get("yielding_to")  # after the expert's reasoning
        if accepted:
            sender = accepted[-1]
            # the expert accepted the same request and dropped the promise in this step (the merger had already
            # merged or left): that is perception, keep it
            if not (sender == self._promised and (post is None or post[0] != sender)):
                facts["yielding_to"] = (sender, self.now + YIELD_DURATION)
        elif self._promised is not None:  # the expert's promise of this step was not made
            if yielding is None or yielding[1] < self.now:  # no promise before, or one the expert would drop now
                facts.pop("yielding_to", None)
            else:
                facts["yielding_to"] = yielding

    # -- merging vehicle -------------------------------------------------- #

    def _approach(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        d_end = p.road.distance_to_lane_end
        if d_end is not None:
            rb.observe(f"The on-ramp joins the main road; my lane ends in {d_end:.0f} m.")
        self._beacon(p, rb, d_end)
        car_following_options(p, rb, self.profile, cruise)

    def _beacon(self, p: Perception, rb: ReasoningBuilder, d_end: float | None) -> None:
        """Announce the intention to merge, again every INTENT_PERIOD (beacons can be lost)."""
        last = self.memory.facts.get("intent_at")
        period = INTENT_PERIOD_ACCEL if p.road.extras.get("on_acceleration_lane") else INTENT_PERIOD
        if last is not None and self.now - last < period - 1e-6:
            return
        self.memory.facts["intent_sent"] = True
        self.memory.facts["intent_at"] = self.now
        self.send(Performative.INFORM, Topic.STATE, {
            "intent": "merge", "segment": p.road.extras.get("segment"),
            "distance_to_lane_end": None if d_end is None else round(d_end, 1),
            "speed": round(p.ego.speed, 2), "x": round(p.ego.x, 1)})
        rb.communicate("Announcing my intention to merge to the connected vehicles around me.")

    def _merge(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        v = p.ego.speed
        d_end = p.road.distance_to_lane_end or 0.0
        ll = nearest(p, Relation.LEFT_LEAD)
        lf = nearest(p, Relation.LEFT_FOLLOW)
        rb.observe(
            f"I am on the acceleration lane, which ends in {d_end:.0f} m. In the target lane: "
            f"{describe_neighbor(ll, 'leader')}; {describe_neighbor(lf, 'follower')}."
        )
        self._beacon(p, rb, d_end)

        urgency = merge_urgency(d_end)
        need_lead = merge_gap(v, ll.speed, self.profile, urgency) if ll else 0.0
        need_follow = merge_gap(lf.speed, v, self.profile, urgency) if lf else 0.0
        lead_ok = ll is None or gap_of(ll) >= need_lead
        follow_ok = lf is None or gap_of(lf) >= need_follow
        gap_ok = lead_ok and follow_ok
        # the space between the two target-lane vehicles fits me only if both margins fit in it
        usable = ll is None or lf is None or gap_of(ll) + gap_of(lf) >= need_lead + need_follow
        d_crit = v**2 / (2 * self.profile.comfort_decel) + 15.0
        if d_end < d_crit:
            rb.escalate(RiskLevel.HIGH, f"the acceleration lane ends in {d_end:.0f} m, less than my stopping distance "
                                        f"plus 15 m ({v:.1f}^2 / (2 x {self.profile.comfort_decel:g}) + 15 = "
                                        f"{d_crit:.0f} m)")

        request = self.memory.last_request_to(lf.id, Topic.MERGE_GAP) if lf else None
        reply = self.memory.reply_to(request)
        accepted = reply is not None and reply.performative == Performative.ACCEPT
        rejected = reply is not None and reply.performative == Performative.REJECT
        if reply is not None:
            verb = "accepted" if accepted else "rejected"
            rb.recall(f"{lf.id} {verb} my merge request at t={reply.timestamp:.1f}s ({reply.content}).")
        elif request is not None:
            rb.recall(f"I asked {lf.id} for a gap at t={request.timestamp:.1f}s and I am waiting for an answer.")
        waiting = request is not None and reply is None and self.now - request.timestamp <= REQUEST_WAIT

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
                waiting = True

        if gap_ok:
            note = "The gap in the target lane is safe"
            if ll:
                note += f" (front {gap_of(ll):.1f} m >= {need_lead:.1f} m"
            if lf:
                note += f"{', ' if ll else ' ('}rear {gap_of(lf):.1f} m >= {need_follow:.1f} m"
            note += ")" if ll or lf else ""
            note += ": merge now."
        else:
            short = ([f"front {gap_of(ll):.1f} m < {need_lead:.1f} m"] if not lead_ok else []) +                 ([f"rear {gap_of(lf):.1f} m < {need_follow:.1f} m"] if not follow_ok else [])
            note = f"The gap in the target lane is too small to merge safely ({', '.join(short)})."
        merge_speed = max(v, min(cruise, ll.speed)) if ll else max(v, cruise)
        rb.option(Maneuver.CHANGE_LANE_LEFT, merge_speed, 10 + 8 * urgency, feasible=gap_ok, note=note)

        # Speed matching: drive with the target lane and line up with a gap in it.
        flow = min(cruise, ll.speed) if ll else cruise
        ahead = lf.speed + min(MAX_ALIGN, (need_follow - gap_of(lf)) / ALIGN_TIME + 0.5) if lf else cruise
        reachable = ahead <= cruise + 0.5 or accepted  # I can outpace the follower, or it drops back for me
        if ll is None:
            ahead = max(ahead, cruise)  # free road in front of the gap: overtake the follower at full speed
        else:
            ahead = min(max(ahead, flow), ll.speed + (gap_of(ll) - need_lead) / ALIGN_TIME)
        if gap_ok:
            target, why = flow, "Match the speed of the target lane."
        elif not lead_ok and (usable or accepted or waiting):
            target = ll.speed - min(DROP_BACK, (need_lead - gap_of(ll)) / ALIGN_TIME + 0.5)
            why = f"Drop back behind {ll.id} to line up with the gap behind it."
        elif lead_ok and usable and reachable:
            target, why = min(ahead, cruise), f"Speed up to line up ahead of {lf.id}, where the gap is large enough."
        elif accepted:
            rb.infer(f"{lf.id} is opening a gap for me; I keep pace with the target lane until it is large enough.")
            target, why = flow, f"Keep pace with the target lane while {lf.id} opens the gap."
        elif waiting:
            target, why = flow, f"Keep pace with the target lane while I wait for the answer of {lf.id}."
        else:
            if rejected:
                rb.infer(f"{lf.id} will not yield: I must let it pass and merge behind it.")
            elif request is not None:
                rb.infer(f"{lf.id} did not answer: I let it pass and merge behind it.")
            target = lf.speed - DROP_BACK
            why = f"The gap in front of {lf.id} is too small: let it pass and merge behind it."
        target = max(0.0, min(target, cruise))
        cap = stop_speed(d_end, STOP_DECEL, margin=STOP_MARGIN)
        if cap < target and cap < v:
            rb.option(Maneuver.STOP, cap, 6,
                      note=f"Prepare to stop before the end of the acceleration lane ({d_end:.0f} m left).")
        else:
            target = min(target, cap)
            rb.option(_longitudinal(target, v), target, 6, note=why)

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

    @staticmethod
    def _right_lane(p: Perception) -> bool:
        """On the lane the ramp vehicles merge into, before the end of the acceleration lane."""
        segment = p.road.extras.get("segment")
        return (segment == "main_in" and p.ego.lane_index == 0) or (segment == "accel" and p.ego.lane_index == 1)

    def _beacons(self) -> list[tuple[str, dict, float]]:
        """Fresh merge beacons: (sender, content, position x extrapolated to now)."""
        out = []
        for sender, msg in sorted(self.memory.fresh(Topic.STATE, self.now, INTENT_TTL).items()):
            c = msg.content
            if c.get("intent") == "merge" and c.get("x") is not None and c.get("speed") is not None:
                out.append((sender, c, c["x"] + c["speed"] * (self.now - msg.timestamp)))
        return out

    def _merger_ahead(self, p: Perception) -> str | None:
        """A merging vehicle that announced its intention recently, ahead of me or alongside."""
        for sender, _, x in self._beacons():
            if -COURTESY_BEHIND <= x - p.ego.x <= COURTESY_AHEAD:
                return sender
        return None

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
            requester = next((n for n in p.neighbors if n.id == req.sender), None)
            beside = requester is not None and requester.relation in (Relation.RIGHT_LEAD, Relation.RIGHT_FOLLOW)
            if not left_free and beside and not self._ahead_of_me(requester):
                self.send(Performative.REJECT, Topic.MERGE_GAP, {"reason": "alongside"}, req.sender, req.msg_id)
                rb.communicate(f"{req.sender} asked me for a gap, but it is not ahead of me: I keep my speed "
                               "and it can merge behind me.")
                continue
            if left_free or rear_ok:
                plan = "change_lane_left" if left_free else "open_gap"
                self.send(Performative.ACCEPT, Topic.MERGE_GAP, {"plan": plan}, req.sender, req.msg_id)
                self.memory.facts["yielding_to"] = (req.sender, self.now + YIELD_DURATION)
                self._promised = req.sender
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
        if yielding is None and self.profile.cooperative and left_free and self._right_lane(p):
            merger = self._merger_ahead(p)
            if merger is not None:
                rb.infer(f"{merger} is about to merge into my lane.")
                rb.option(Maneuver.CHANGE_LANE_LEFT, cruise, 8,
                          note=f"The left lane is free: move left to leave room to {merger}.")
        if yielding is not None:
            merger_id, until = yielding
            merger = next((n for n in p.neighbors if n.id == merger_id), None)
            passed = merger is not None and (
                (merger.relation == Relation.RIGHT_FOLLOW and gap_of(merger) > 0)
                or (merger.relation == Relation.RIGHT_LEAD and self._too_close(gap_of(merger), merger.speed)))
            if self.now > until or merger is None or merger.relation in (Relation.LEAD, Relation.FOLLOW):
                self.memory.facts.pop("yielding_to")
                rb.recall(f"My commitment to {merger_id} is over (it merged or left my surroundings).")
            elif passed:
                self.memory.facts.pop("yielding_to")
                where = "already passed it" if merger.relation == Relation.RIGHT_FOLLOW else \
                    "stopped too close to it, and it cannot get in"
                rb.recall(f"I promised {merger_id} to let it merge, but I have {where}: "
                          "the vehicles behind me will let it in.")
            else:
                rb.recall(f"I promised {merger_id} to let it merge.")
                rb.infer(f"{merger_id} is still waiting on the acceleration lane ({merger.relation.value}).")
                if left_free:
                    rb.option(
                        Maneuver.CHANGE_LANE_LEFT, cruise, 8, note=f"Move to the left lane to free space for {merger_id}."
                    )
                rb.option(
                    Maneuver.OPEN_GAP,
                    self._yield_speed(v, merger),
                    7,
                    note=f"Slow down to open a gap in front of me for {merger_id}.",
                )
        if yielding is None and self.profile.cooperative and self._right_lane(p):
            self._virtual_leader(p, rb, cruise)
        if yielding is None and self.profile.cooperative and not left_free and self._right_lane(p):
            stuck = self._stuck_merger(p)
            if stuck is not None:
                merger_id, ahead = stuck
                target = min(v, stop_speed(ahead, self.profile.comfort_decel, margin=YIELD_GAP[0]))
                if target < cruise - SPEED_BAND:
                    rb.infer(f"{merger_id} is stuck at the end of the acceleration lane, {ahead:.1f} m ahead of me.")
                    rb.option(Maneuver.OPEN_GAP, target, 7, note=f"Stop behind {merger_id} and let it in.")
        car_following_options(p, rb, self.profile, cruise)

    def _virtual_leader(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        """Cooperative gap creation: follow the nearest merger on the acceleration lane projected onto my lane.

        A merger between me and my leader is treated as if it were already in front of me, so that the
        gap it needs opens gradually, before it reaches the point where it must merge.
        """
        v = p.ego.speed
        lead = nearest(p, Relation.LEAD)
        lead_gap = gap_of(lead) if lead is not None else float("inf")
        best = None  # the nearest merger in front of me (beyond my leader too: then the line says why I ignore it)
        for sender, c, x in self._beacons():
            speed = c["speed"]
            if c.get("segment") != "accel":
                continue
            gap = x - p.ego.x - p.ego.length
            if self._too_close(gap, speed):
                continue
            if 0 < gap and (best is None or gap < best[1]):
                best = (sender, gap, speed)
        if best is None:
            return
        merger, gap, speed = best
        # 1.9.0: the comparisons of the rule are written also when it does not open a gap; the reasoning used to
        # mention a merger only when it did, and the models opened a gap for any merger on the acceleration lane
        if gap >= lead_gap:
            rb.infer(f"{merger} on the acceleration lane is {gap:.1f} m ahead, beyond my leader {lead.id} "
                     f"({lead_gap:.1f} m): it merges in front of my leader, no gap to open.")
            return
        safe = safe_gap(v, speed, self.profile)
        if gap < safe:  # open the gap within a few seconds, not by drifting back slowly
            target = max(0.0, speed - min(MAX_ALIGN, (safe - gap) / ALIGN_TIME + 0.5))
        else:
            target = follow_target(v, gap, speed, self.profile, cruise)
        own = cruise if lead is None else follow_target(v, gap_of(lead), lead.speed, self.profile, cruise)
        mine = min(own, cruise)
        if target < mine - 0.5:
            rb.infer(f"{merger} is merging {gap:.1f} m ahead of me (projected on my lane, {speed:.1f} m/s): "
                     f"following it gives {target:.1f} m/s, more than 0.5 m/s below my own target {mine:.1f} m/s.")
            rb.option(Maneuver.OPEN_GAP, target, 7.2, note=f"Follow {merger} as if it were in front of me, "
                                                           "so that its gap opens before it merges.")
        else:
            rb.infer(f"{merger} on the acceleration lane is {gap:.1f} m ahead ({speed:.1f} m/s): following it gives "
                     f"{target:.1f} m/s, not more than 0.5 m/s below my own target {mine:.1f} m/s: no gap to open.")

    def _stuck_merger(self, p: Perception) -> tuple[str, float] | None:
        """The nearest merger stopped at the end of the acceleration lane ahead of me, and its distance [m].

        Seen by the sensors (on the acceleration lane, at my right) or known from its merge beacons.
        """
        found = [(n.id, gap_of(n)) for n in p.neighbors
                 if n.relation == Relation.RIGHT_LEAD and n.speed < STOPPED_MERGER and gap_of(n) > 0
                 and p.road.extras.get("segment") == "accel"]
        for sender, c, x in self._beacons():
            d_end = c.get("distance_to_lane_end")
            if d_end is not None and d_end < STUCK_DISTANCE and c["speed"] < STOPPED_MERGER \
                    and x - p.ego.x - p.ego.length > 0:
                found.append((sender, x - p.ego.x - p.ego.length))
        found = [f for f in found if not self._too_close(f[1], 0.0)]
        return min(found, key=lambda t: t[1], default=None)

    @staticmethod
    def _too_close(gap: float, merger_speed: float) -> bool:
        """A stopped merger this close in front of me cannot get in (the simulator refuses the lane change):
        better to drive on and let the vehicle behind me let it in than to block the lane waiting for it."""
        return merger_speed < STOPPED_MERGER and gap < PASS_GAP

    @staticmethod
    def _ahead_of_me(n) -> bool:
        return n.relation == Relation.RIGHT_LEAD and gap_of(n) > 0

    @staticmethod
    def _yield_speed(v: float, merger) -> float:
        """Speed that brings me YIELD_GAP behind the merger (signed gap: positive if it is ahead of me)."""
        g = gap_of(merger) if merger.relation == Relation.RIGHT_LEAD else -gap_of(merger) - 5.0
        wanted = YIELD_GAP[0] + YIELD_GAP[1] * merger.speed
        target = merger.speed + (g - wanted) / YIELD_TIME
        if merger.speed >= STOPPED_MERGER:
            target = max(target, merger.speed - MAX_ALIGN)  # a moving merger also adapts: no hard braking
        return max(0.0, min(v, target))
