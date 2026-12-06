"""Expert policy for the adaptive convoy (platooning) scenario.

The leader tracks a mission speed profile and broadcasts ``INFORM/platoon``
state (members, speed, acceleration).  Followers run a CACC gap controller
using the predecessor's V2V acceleration, falling back to sensor-only ACC
with a larger headway when V2V data is stale or a non-member cuts in.  The
leader warns the convoy of hazards (``WARN/hazard``) and admits new members
through ``REQUEST/platoon_join``.
"""

from __future__ import annotations

import math

from src.agents.base import VehicleAgent
from src.agents.policies.common import (
    MAX_DECEL,
    base_facts,
    car_following_options,
    cruise_speed,
    describe_ego,
    emergency_option,
    gap_of,
    nearest,
    safe_gap,
)
from src.agents.reasoning import ReasoningBuilder, assess_risk
from src.agents.schema import (
    Action,
    AgentDescriptor,
    Maneuver,
    Perception,
    Performative,
    Reasoning,
    Relation,
    RiskLevel,
    Role,
    Topic,
)

K_GAP = 0.25  # CACC gain on the gap error [1/s^2]
K_SPEED = 0.7  # CACC gain on the relative speed [1/s]
MAX_ACCEL = 2.0  # [m/s^2]
STATE_TTL = 1.0  # [s] V2V predecessor data older than this is stale
REQUEST_RETRY = 3.0  # [s]
LEADER_LIMIT_MARGIN = 1.0  # [m/s] the leader stays below the limit to leave followers control authority


class ConvoyAgent(VehicleAgent):
    def __init__(
        self,
        descriptor: AgentDescriptor,
        rng,
        platoon_id: str,
        leader_id: str,
        members: list[str] | None = None,
        cacc_headway: float = 0.6,
        acc_headway: float = 1.2,
        max_size: int = 8,
    ) -> None:
        super().__init__(descriptor, rng)
        self.platoon_id = platoon_id
        self.leader_id = leader_id
        self.cacc_headway = cacc_headway
        self.acc_headway = acc_headway
        self.max_size = max_size
        self.memory.facts["members"] = list(members or [])

    def belief_facts(self, p: Perception) -> dict:
        return {
            **super().belief_facts(p),
            **base_facts(self, p),
            "platoon_id": self.platoon_id,
            "leader": self.leader_id,
            "members": list(self.members),
            "cut_in_notified": sorted(self.memory.facts.get("cut_in_notified", ())),
        }

    @property
    def members(self) -> list[str]:
        return self.memory.facts["members"]

    def reason(self, p: Perception) -> Reasoning:
        facts = self.memory.facts
        # the decision-dependent state before the expert decides, for adopt()
        self._before = (set(facts.get("cut_in_notified", ())), set(facts.get("answered", ())))
        self._admitted: list[str] = []  # joiners the expert accepts into the platoon at this step (leader)
        rb = ReasoningBuilder()
        role = self.descriptor.role
        if role == Role.PLATOON_LEADER:
            rb.observe(describe_ego(p, f"as leader of platoon {self.platoon_id} ({len(self.members)} vehicles)"))
        elif role == Role.PLATOON_FOLLOWER:
            self._sync_members()
            rb.observe(describe_ego(p, f"as member of platoon {self.platoon_id}"))
        else:
            rb.observe(describe_ego(p, f"next to platoon {self.platoon_id}, which I want to join"))
        rb.assess(assess_risk(p))
        emergency = emergency_option(p, rb, self)

        if role == Role.PLATOON_LEADER:
            self._lead(p, rb, emergency)
        elif role == Role.PLATOON_FOLLOWER and self.id in self.members:
            self._follow(p, rb, emergency)
        else:
            self._join(p, rb)
        return rb.decide()

    def adopt(self, action: Action) -> None:
        """The executed action replaced the expert's: cut-in notices, answered join requests and members follow it.

        The expert reasons as if its own messages were sent: a cut-in notice marks the intruder as notified
        and the leader's acceptance makes the joiner a member.  Without this a model that stays silent would
        never notify the cut-in, and its leader would count as members vehicles it never accepted.  The
        member lists synchronised from received messages (followers, joiner) are perception and are kept.
        """
        before = getattr(self, "_before", None)
        if before is None:  # adopt without a decision of the expert in this step: nothing to undo
            return
        facts = self.memory.facts
        notified, answered = before
        notified = notified | {m.content.get("intruder") for m in action.messages
                               if m.topic == Topic.CUT_IN and m.performative == Performative.INFORM
                               and isinstance(m.content.get("intruder"), str)}
        if notified or "cut_in_notified" in facts:
            facts["cut_in_notified"] = notified
        replies = self.replies(action, Topic.PLATOON_JOIN)
        if "answered" in facts or answered or replies:
            facts["answered"] = answered | set(replies)
        if self.descriptor.role != Role.PLATOON_LEADER:
            return
        accepted = [sender for sender, perf in replies.values() if perf == Performative.ACCEPT]
        members = [m for m in self.members if m not in self._admitted or m in accepted]
        members += [s for s in accepted if s not in members]
        facts["members"] = members

    # ------------------------------------------------------------------ #

    def _state(self, p: Perception, **extra) -> None:
        content = {
            "platoon_id": self.platoon_id,
            "speed": round(p.ego.speed, 2),
            "accel": round(p.ego.acceleration, 2),
            "x": round(p.ego.x, 1),
            "y": round(p.ego.y, 1),
        }
        content.update(extra)
        self.send(Performative.INFORM, Topic.PLATOON, content)

    def _sync_members(self) -> None:
        state = self.memory.fresh(Topic.PLATOON, self.now, 5.0).get(self.leader_id)
        if state is not None and "members" in state.content:
            self.memory.facts["members"] = list(state.content["members"])

    def _lead(self, p: Perception, rb: ReasoningBuilder, emergency: bool) -> None:
        limit = p.road.speed_limit
        scheduled = float(p.road.extras.get("scheduled_speed", limit))
        reference = min(scheduled, limit - LEADER_LIMIT_MARGIN)
        rb.observe(
            f"The mission plan asks for {scheduled:.1f} m/s and the speed limit is {limit:.1f} m/s: "
            f"my reference speed is {reference:.1f} m/s"
            + (", slightly below the limit so that followers can still close their gaps." if scheduled > reference else ".")
        )

        answered: set[str] = self.memory.facts.setdefault("answered", set())
        for req in sorted(self.memory.requests.values(), key=lambda m: m.timestamp):
            if req.topic != Topic.PLATOON_JOIN or req.msg_id in answered:
                continue
            answered.add(req.msg_id)
            if req.sender in self.members:
                continue
            if len(self.members) < self.max_size:
                tail = self.members[-1]
                self.members.append(req.sender)
                self._admitted.append(req.sender)
                self.send(Performative.ACCEPT, Topic.PLATOON_JOIN,
                          {"platoon_id": self.platoon_id, "tail": tail, "members": list(self.members)},
                          req.sender, req.msg_id)
                rb.communicate(f"{req.sender} asked to join: I accept it behind {tail}, the current tail.")
            else:
                self.send(Performative.REJECT, Topic.PLATOON_JOIN, {"reason": "platoon_full"}, req.sender, req.msg_id)
                rb.communicate(f"{req.sender} asked to join, but the platoon already has {self.max_size} vehicles.")

        lead = nearest(p, Relation.LEAD)
        if not emergency and lead is not None and lead.ttc is not None and lead.ttc < 5.0 and lead.closing_speed > 2.0:
            rb.escalate(RiskLevel.HIGH, f"{lead.id} ahead is much slower (closing at {lead.closing_speed:.1f} m/s, "
                                        f"more than 2 m/s, TTC {lead.ttc:.1f}s, below 5 s)")
            recommended = max(0.0, lead.speed - 1.0)
            rb.option(Maneuver.DECELERATE, recommended, 8,
                      note=f"Brake early for the slow vehicle {lead.id} and protect the whole platoon.")
            self.send(Performative.WARN, Topic.HAZARD,
                      {"reason": "slow_vehicle_ahead", "obstacle_speed": round(lead.speed, 2),
                       "recommended_speed": round(recommended, 2)})
            rb.communicate("Warning the platoon about the slowdown so that followers brake in advance.")
        car_following_options(p, rb, self.profile, reference)
        self._state(p, members=list(self.members), reference_speed=round(reference, 2))

    def _follow(self, p: Perception, rb: ReasoningBuilder, emergency: bool) -> None:
        v = p.ego.speed
        idx = self.members.index(self.id)
        pred_id = self.members[idx - 1]
        pred = self.memory.fresh(Topic.PLATOON, self.now, STATE_TTL).get(pred_id)
        lead = nearest(p, Relation.LEAD)
        rb.observe(f"I am vehicle #{idx} of {len(self.members)}; my predecessor in the platoon is {pred_id}.")

        warnings = [
            m for m in self.memory.fresh(Topic.HAZARD, self.now, 1.5).values()
            if m.sender in self.members and m.sender != self.id
        ]
        if warnings and not emergency:
            w = max(warnings, key=lambda m: m.timestamp)
            rb.recall(f"{w.sender} warned the platoon at t={w.timestamp:.1f}s ({w.content.get('reason')}).")
            rb.escalate(RiskLevel.HIGH, "a hazard ahead was reported over V2V")
            recommended = float(w.content.get("recommended_speed", max(0.0, v - 3.0)))
            rb.option(Maneuver.DECELERATE, min(v, recommended), 9,
                      note="Brake in advance on the V2V warning, before the slowdown reaches me through sensors.")

        cut_in = lead is not None and lead.id != pred_id and lead.id not in self.members
        if cut_in:
            rb.escalate(RiskLevel.MEDIUM, f"{lead.id}, which is not a platoon member, cut in between me and {pred_id}")
            notified: set[str] = self.memory.facts.setdefault("cut_in_notified", set())
            if lead.id not in notified:
                notified.add(lead.id)
                self.send(Performative.INFORM, Topic.CUT_IN, {"intruder": lead.id, "position": idx})
                rb.communicate(f"Informing the platoon that {lead.id} cut in ahead of me.")
        if pred is None:
            rb.escalate(RiskLevel.LOW, f"no fresh V2V data from {pred_id}: falling back to sensor-only ACC")

        if lead is None:
            if pred is not None:
                target = min(p.road.speed_limit, float(pred.content["speed"]) + 2.0)
                rb.observe(f"No vehicle sensed ahead; {pred_id} reports {pred.content['speed']:.1f} m/s over V2V.")
                rb.option(Maneuver.ACCELERATE, target, 6, note=f"Close up to {pred_id}.")
            car_following_options(p, rb, self.profile, cruise_speed(p, self.profile))
            self._state(p, index=idx)
            return

        if cut_in:
            headway, mode = self.acc_headway * 1.25, "ACC"
        elif pred is not None:
            headway, mode = self.cacc_headway, "CACC"
        else:
            headway, mode = self.acc_headway, "ACC"
        gap = gap_of(lead)
        desired = self.profile.min_gap + headway * v
        a_pred = float(pred.content.get("accel", 0.0)) if mode == "CACC" else 0.0
        raw = K_GAP * (gap - desired) + K_SPEED * (lead.speed - v) + a_pred
        accel = max(-MAX_DECEL, min(MAX_ACCEL, raw))
        target = max(0.0, min(p.road.speed_limit, v + accel))
        rb.observe(
            f"Gap to {lead.id}: {gap:.1f} m, desired {self.profile.min_gap:g} + {headway:.2f} x {v:.1f} = "
            f"{desired:.1f} m ({mode}, headway {headway:.2f}s); relative speed {lead.speed - v:+.1f} m/s."
        )
        clipped = "" if accel == raw else f", limited to {accel:+.2f}"
        rb.check(f"{mode} law: a = {K_GAP:g} x ({gap:.1f} - {desired:.1f}) + {K_SPEED:g} x ({lead.speed - v:+.1f})"
                 f"{f' {chr(43) if a_pred >= 0 else chr(45)} {abs(a_pred):.2f} (its acceleration)' if mode == 'CACC' else ''}"
                 f" = {raw:+.2f} m/s^2{clipped}; "
                 f"target speed {v:.1f} {chr(43) if accel >= 0 else chr(45)} {abs(accel):.2f} x 1 s = {target:.1f} m/s.")
        if gap < safe_gap(v, lead.speed, self.profile) * 0.5:
            rb.escalate(RiskLevel.HIGH, f"gap to {lead.id} is less than half of the safe gap")
        if cut_in and min(target, lead.speed) < v:
            rb.option(Maneuver.OPEN_GAP, min(target, lead.speed), 8,
                      note=f"Open a safe ACC gap behind the intruding vehicle {lead.id}.")
        elif cut_in:
            rb.option(Maneuver.FOLLOW, target, 8,
                      note=f"{lead.id} is pulling away: follow it with a sensor-only ACC headway.")
        else:
            rb.option(Maneuver.FOLLOW, target, 7,
                      note=f"{mode} gap control: commanded acceleration {accel:+.2f} m/s^2.")
        self._state(p, index=idx, gap=round(gap, 2))

    def _join(self, p: Perception, rb: ReasoningBuilder) -> None:
        v = p.ego.speed
        request = self.memory.last_request_to(self.leader_id, Topic.PLATOON_JOIN)
        reply = self.memory.reply_to(request)
        states = self.memory.fresh(Topic.PLATOON, self.now, STATE_TTL)
        leader_state = states.get(self.leader_id)
        platoon_speed = float(leader_state.content["speed"]) if leader_state else cruise_speed(p, self.profile)

        if reply is None:
            if request is None or self.now - request.timestamp > REQUEST_RETRY:
                self.send(Performative.REQUEST, Topic.PLATOON_JOIN, {"speed": round(v, 2)}, receiver=self.leader_id)
                rb.communicate(f"Asking the platoon leader {self.leader_id} for permission to join.")
            else:
                rb.recall(f"I asked {self.leader_id} to join at t={request.timestamp:.1f}s; waiting for the answer.")
            rb.option(Maneuver.MAINTAIN_SPEED, platoon_speed, 5, note="Keep pace with the platoon while waiting.")
            car_following_options(p, rb, self.profile, platoon_speed, base=4.0)
            return
        if reply.performative == Performative.REJECT:
            rb.recall(f"{self.leader_id} rejected my join request ({reply.content.get('reason')}): I drive alone.")
            car_following_options(p, rb, self.profile, cruise_speed(p, self.profile))
            return

        if leader_state is not None and self.id in leader_state.content.get("members", ()):
            self.memory.facts["members"] = list(leader_state.content["members"])
        elif self.id not in self.members:
            # the freshest leader state may predate the acceptance (sent before it, or the newer one was lost):
            # the member list of the ACCEPT already has me
            self.memory.facts["members"] = list(reply.content["members"])
        tail_id = self.members[self.members.index(self.id) - 1]
        rb.recall(f"{self.leader_id} accepted me: I must take position behind {tail_id}.")

        right_lead = nearest(p, Relation.RIGHT_LEAD)
        right_follow = nearest(p, Relation.RIGHT_FOLLOW)
        if p.ego.lane_index == 0 and nearest(p, Relation.LEAD) and nearest(p, Relation.LEAD).id == tail_id:
            self.descriptor.role = Role.PLATOON_FOLLOWER
            rb.recall(f"I am now right behind {tail_id}: I join the platoon as follower.")
            self._state(p, index=self.members.index(self.id), joined=True)
            self._follow(p, rb, emergency=False)
            return

        tail_state = states.get(tail_id)
        if tail_state is None:
            rb.observe(f"I have no fresh position for {tail_id}.")
            rb.option(Maneuver.MAINTAIN_SPEED, platoon_speed, 5, note="Keep the platoon speed until the tail reports.")
            return
        h = math.radians(p.ego.heading)
        ahead = (tail_state.content["x"] - p.ego.x) * math.sin(h) + (tail_state.content["y"] - p.ego.y) * math.cos(h)
        tail_speed = float(tail_state.content["speed"])
        gap = ahead - p.ego.length
        needed = safe_gap(v, tail_speed, self.profile)
        rb.observe(f"{tail_id} is {ahead:+.1f} m ahead of me along the road at {tail_speed:.1f} m/s.")

        if gap < needed:
            rb.option(Maneuver.DECELERATE, max(0.0, min(v - 0.5, tail_speed - 3.0)), 6,
                      note=f"Fall back: my gap behind {tail_id} ({gap:.1f} m) is below the safe gap of {needed:.1f} m.")
        elif gap > needed + 25.0:
            rb.option(Maneuver.ACCELERATE, max(v + 1.0, min(p.road.speed_limit, tail_speed + 3.0)), 6,
                      note=f"Catch up with {tail_id} ({gap:.1f} m ahead, more than the safe gap {needed:.1f} m + 25 m) "
                           "before moving into the platoon lane.")
        else:
            follow_ok = right_follow is None or gap_of(right_follow) >= safe_gap(right_follow.speed, v, self.profile)
            lead_ok = right_lead is None or right_lead.id == tail_id or gap_of(right_lead) >= needed
            rb.option(Maneuver.CHANGE_LANE_RIGHT, tail_speed, 8, feasible=follow_ok and lead_ok and p.ego.lane_index > 0,
                      note=f"I am lined up behind {tail_id}: move into the platoon lane.")
            rb.option(Maneuver.MAINTAIN_SPEED, tail_speed, 5,
                      note="Hold position next to the platoon until the lane change is safe.")
