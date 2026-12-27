"""Expert policy for the unsignalized four-way intersection scenario.

Protocol: inside the coordination zone every connected vehicle broadcasts a
``REQUEST/crossing`` claim (movement, ETA, committed, emergency, waiting time)
at each decision.  Each agent computes locally which conflicting claims have
priority over its own (committed > emergency > long waiting > earlier ETA >
right-hand rule > id) and yields to them.  Every claim received is compared with the agent's own claim
broadcast at the same instant, so that both sides of a conflict evaluate the same data and the
antisymmetric priority rule grants the right of way to exactly one of them; an agent never commits
to crossing while the latest claim of a conflicting vehicle is missing (V2V loss).  Vehicles that do not
communicate are handled through sensors
using the right-before-left rule.  On exit a ``INFORM/crossing`` with status
``cleared`` releases the claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
    stop_speed,
)
from src.agents.reasoning import MAX_NAMES, ReasoningBuilder, assess_risk, name_list
from src.agents.schema import (
    Action,
    AgentDescriptor,
    Maneuver,
    NeighborObservation,
    Perception,
    Performative,
    Reasoning,
    Relation,
    RiskLevel,
    Topic,
    V2VMessage,
)

ARMS = ("N", "E", "S", "W")
RIGHT_OF = {"N": "W", "E": "N", "S": "E", "W": "S"}  # arm on the right of a vehicle entering from key
# Lane end-points around the junction, clockwise, for right-hand traffic.
_IN = {"N": 0, "E": 2, "S": 4, "W": 6}
_OUT = {"N": 1, "E": 3, "S": 5, "W": 7}
ETA_MARGIN = 1.0  # [s] ETAs closer than this are a tie
CLAIM_TTL = 1.5  # [s]
STARVATION_WAIT = 5.0  # [s] vehicles stopped longer than this gain priority
FULL_LINES = 1  # conflicting claims of each kind written in full before grouping by rule (answer length)
DEADLOCK_WAIT = 8.0  # [s]
LEGACY_RANGE = 50.0  # [m] from the junction centre
CLAIM_HISTORY = 6  # own past claims kept to match the epoch of the received ones
STOPPED_SPEED = 0.5  # [m/s] a vehicle ahead slower than this is stopped (queue rule, and the prompt line of formats)
START_ACCEL = 2.0  # [m/s^2] used to estimate the earliest arrival time


def earliest_arrival(distance: float, speed: float, cruise: float, accel: float = START_ACCEL) -> float:
    """Earliest time to cover ``distance`` accelerating from ``speed`` up to ``cruise``."""
    if distance <= 0:
        return 0.0
    if speed >= cruise:
        return distance / max(speed, 0.1)
    t_acc = (cruise - speed) / accel
    d_acc = (speed + cruise) / 2 * t_acc
    if distance <= d_acc:
        return (-speed + math.sqrt(speed**2 + 2 * accel * distance)) / accel
    return t_acc + (distance - d_acc) / cruise


def turn_of(origin: str, destination: str) -> str:
    diff = (ARMS.index(destination) - ARMS.index(origin)) % 4
    return {0: "u-turn", 1: "left", 2: "straight", 3: "right"}[diff]


def _on_arc(p: int, q: int, x: int) -> bool:
    """True if ``x`` lies strictly on the clockwise arc from ``p`` to ``q``."""
    return 0 < (x - p) % 8 < (q - p) % 8


def movements_conflict(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """Whether two movements (origin, destination) have intersecting paths.

    Each path is the chord between its entry lane and its exit lane on a
    circle around the junction: two paths cross iff their chords intersect,
    and they merge iff they share the exit.  Vehicles from the same arm are
    queued and handled by car following.
    """
    if a[0] == b[0]:
        return False
    if a[1] == b[1]:
        return True
    p, q = _IN[a[0]], _OUT[a[1]]
    return _on_arc(p, q, _IN[b[0]]) != _on_arc(p, q, _OUT[b[1]])


def side_of(me: tuple[str, str], point: int) -> str:
    """Side of my path (the chord from my entry to my exit) on which an end-point lies, as seen by the driver.

    End-points run clockwise N-in, N-out, E-in, ..., W-out; with right-hand traffic the clockwise arc from my
    entry to my exit is on my left (from N to S, heading south: the arm E)."""
    return "left" if _on_arc(_IN[me[0]], _OUT[me[1]], point) else "right"


def side_map(me: tuple[str, str]) -> str:
    """The end-points on each side of my path, by arm (both lanes of an arm on one side: the arm)."""
    sides: dict[str, list[str]] = {"left": [], "right": []}
    for arm in ARMS:
        ends = [(k, pt) for k, pt in (("entry", _IN[arm]), ("exit", _OUT[arm]))
                if pt not in (_IN[me[0]], _OUT[me[1]])]
        where = {k: side_of(me, pt) for k, pt in ends}
        if len(ends) == 2 and where["entry"] == where["exit"]:
            sides[where["entry"]].append(f"arm {arm}")
        else:
            for k, _ in ends:
                sides[where[k]].append(f"{k} {arm}")
    left = ", ".join(sides["left"]) or "nothing"
    right = ", ".join(sides["right"]) or "nothing"
    return f"left {left}; right {right}"


def path_relation(me: tuple[str, str], other: tuple[str, str]) -> tuple[bool, str]:
    """Whether ``other`` conflicts with my path, and why in terms of the sides of my path (= movements_conflict)."""
    if other[0] == me[0]:
        return False, f"my own arm {me[0]}: lane order"
    if other[1] == me[1]:
        return True, f"merges: also exits to {me[1]}"
    a, b = side_of(me, _IN[other[0]]), side_of(me, _OUT[other[1]])
    if a == b:
        return False, f"{other[0]} and {other[1]} both on my {a}"
    # 1.9.0: the two arms and their sides, like the not-conflicting case (it was "crosses: my left to my right",
    # which v5 wrote also for paths with both ends on one side)
    return True, f"crosses: {other[0]} on my {a}, {other[1]} on my {b}"


# my priority over several vehicles for the same rule: one sentence for all of them
# (key of the full sentence, text for several vehicles, text for one)
_RULE_GROUPS = (
    ("I am already committed", "I am already committed", "I am already committed"),
    ("I am an emergency vehicle", "I am an emergency vehicle", "I am an emergency vehicle"),
    ("(anti-starvation rule)", f"I have been waiting for at least {STARVATION_WAIT:g}s and none of them has",
     f"I have been waiting for at least {STARVATION_WAIT:g}s and it has not"),
    ("I have been waiting longer", "I have been waiting longer than each of them",
     "I have been waiting longer than it"),
    ("I arrive first", f"each arrives more than {ETA_MARGIN:g}s after me",
     f"it arrives more than {ETA_MARGIN:g}s after me"),
)
_THEIR_GROUPS = (  # the same for the vehicles that go before me
    ("it is already committed to crossing", "each is already committed to crossing",
     "it is already committed to crossing"),
    ("(anti-starvation rule)", f"each has been waiting for at least {STARVATION_WAIT:g}s and I have not",
     f"it has been waiting for at least {STARVATION_WAIT:g}s and I have not"),
    ("it has been waiting longer", "each has been waiting longer than me", "it has been waiting longer than me"),
    ("it arrives first", f"each arrives more than {ETA_MARGIN:g}s before me",
     f"it arrives more than {ETA_MARGIN:g}s before me"),
)


def _number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def well_formed_claim(content: dict) -> bool:
    """Whether a received crossing claim can be used: arms of this junction and numeric ETA, speed, waiting time.

    The experts always send well-formed claims; a fine-tuned model may not (round 0 at the intersection sent an
    origin 0.0).  A receiver discards what it cannot interpret instead of failing, as a V2V stack would discard a
    corrupted message; only claims that could not be evaluated anyway are dropped, so expert-only episodes and
    the episodes that ran before this check are unchanged."""
    return (content.get("origin") in _IN and content.get("destination") in _OUT
            and all(_number(content.get(k)) for k in ("eta", "speed")) and "committed" in content
            and "emergency" in content and _number(content.get("waited", 0.0))
            and (content.get("committed_at") is None or _number(content["committed_at"])))


def arm_of(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


@dataclass
class Claim:
    vehicle: str
    origin: str
    destination: str
    eta: float
    committed: bool = False
    emergency: bool = False
    speed: float = 0.0
    waited: float = 0.0
    committed_at: float | None = None

    @classmethod
    def from_message(cls, m: V2VMessage) -> Claim:
        c = m.content
        return cls(m.sender, c["origin"], c["destination"], c["eta"], c["committed"], c["emergency"], c["speed"],
                   c.get("waited", 0.0), c.get("committed_at"))

    @property
    def movement(self) -> tuple[str, str]:
        return self.origin, self.destination

    def describe(self, relation: str | None = None) -> str:
        tags = [f"{self.origin}->{self.destination}", f"ETA {self.eta:.1f}s"]
        if self.committed:
            tags.append("committed")
        if self.emergency:
            tags.append("emergency")
        if self.waited >= STARVATION_WAIT:
            tags.append(f"waiting {self.waited:.0f}s")
        rel = f"; {relation}" if relation else ""
        return f"{self.vehicle} ({', '.join(tags)}{rel})"


def has_priority(other: Claim, me: Claim, mine: str = "mine") -> tuple[bool, str]:
    """Whether ``other`` goes before ``me``, and why (with the values compared, so that the rule can be checked).

    ``mine`` names my ETA in the explanation (my claim of the same instant may differ from the current one).
    """
    if other.committed != me.committed:
        return other.committed, "it is already committed to crossing" if other.committed else "I am already committed"
    if other.committed and other.committed_at is not None and me.committed_at is not None             and other.committed_at != me.committed_at:
        first = other.committed_at < me.committed_at
        when = f"t={other.committed_at:.1f}s against my t={me.committed_at:.1f}s"
        return first, f"it committed before me ({when})" if first else f"I committed first ({when})"
    if other.emergency != me.emergency:
        return other.emergency, "it is an emergency vehicle" if other.emergency else "I am an emergency vehicle"
    o_starving, m_starving = other.waited >= STARVATION_WAIT, me.waited >= STARVATION_WAIT
    if o_starving != m_starving:
        if o_starving:
            return True, (f"it has been waiting for {other.waited:.0f}s, at least {STARVATION_WAIT:g}s, and I for "
                          f"{me.waited:.0f}s (anti-starvation rule)")
        return False, (f"I have been waiting for {me.waited:.0f}s, at least {STARVATION_WAIT:g}s, and it for "
                       f"{other.waited:.0f}s (anti-starvation rule)")
    if o_starving and abs(other.waited - me.waited) > ETA_MARGIN:
        first = other.waited > me.waited
        waits = f"{other.waited:.0f}s against my {me.waited:.0f}s"
        return first, f"it has been waiting longer ({waits})" if first else f"I have been waiting longer ({waits})"
    etas = f"its ETA {other.eta:.1f}s, {mine} {me.eta:.1f}s"
    if abs(other.eta - me.eta) > ETA_MARGIN:
        first = other.eta < me.eta
        return first, (f"it arrives first ({etas}: more than {ETA_MARGIN:g}s earlier)" if first
                       else f"I arrive first ({etas}: more than {ETA_MARGIN:g}s later)")
    together = f"we arrive together ({etas}: within {ETA_MARGIN:g}s)"
    if RIGHT_OF[me.origin] == other.origin:
        return True, f"{together} and it comes from {other.origin}, on my right (I come from {me.origin})"
    if RIGHT_OF[other.origin] == me.origin:
        return False, f"{together} and I come from {me.origin}, on its right (it comes from {other.origin})"
    first = other.vehicle < me.vehicle
    return first, f"{together}, neither is on the right of the other: tie broken by vehicle id"


class IntersectionAgent(VehicleAgent):
    def __init__(
        self,
        descriptor: AgentDescriptor,
        rng,
        origin: str,
        destination: str,
        coordination_zone: float = 80.0,
    ) -> None:
        super().__init__(descriptor, rng)
        self.origin = origin
        self.destination = destination
        self.zone = coordination_zone
        self._sent_claims: dict[float, Claim] = {}  # broadcast time -> own claim
        self._last_decision: float | None = None
        # commitment and release before the current reasoning: (committed, committed_at, cleared)
        self._before: tuple[bool, float | None, bool] = (False, None, False)

    def belief_facts(self, p: Perception) -> dict:
        facts = self.memory.facts
        since = facts.get("waiting_since")
        released = self.memory.fresh(Topic.CROSSING, self.now, 10.0)
        return {
            **super().belief_facts(p),
            **base_facts(self, p),
            "waiting_s": 0.0 if since is None else round(self.now - since, 1),
            "committed": bool(facts.get("committed", False)),
            "committed_at": facts.get("committed_at"),
            "cleared": bool(facts.get("cleared", False)),
            "released_by": sorted(s for s, m in released.items() if m.content.get("status") == "cleared"),
        }

    @property
    def movement(self) -> tuple[str, str]:
        return self.origin, self.destination

    def adopt(self, action: Action) -> None:
        """The executed action replaced the expert's: commitment, release and own-claim history follow its messages.

        Without this, a commitment decided by the expert (the label) would stay in memory while the
        vehicle executed, say, a stop, and the next prompt would show ``committed=True`` for a
        commitment that never happened.  Likewise the release: the expert marks the claim as cleared
        when it labels the release once, so a model that did not send it would never be asked again
        and the other vehicles would only see the claim expire.
        """
        facts = self.memory.facts
        was, was_at, was_cleared = self._before
        released = any(m.topic == Topic.CROSSING and m.content.get("status") == "cleared" for m in action.messages)
        if released or was_cleared:
            facts["cleared"] = True
        else:
            facts.pop("cleared", None)
        self._sent_claims.pop(round(self.now, 2), None)  # the claim the expert would have broadcast now
        claims = [m.content for m in action.messages
                  if m.topic == Topic.CROSSING and m.content.get("status") != "cleared"]
        last = claims[-1] if claims else None
        claimed = bool(last is not None and last.get("committed"))
        # as in _negotiate: the commitment is a fact of the coordination zone, the junction claim is not one
        committed = was if last is None or last.get("status") == "crossing" else claimed
        if committed:
            facts["committed"] = True
        else:
            facts.pop("committed", None)
        # as in _claim: the time of the first committed claim broadcast
        if committed or claimed:
            facts["committed_at"] = was_at if was_at is not None else round(self.now, 2)
        elif was_at is not None:
            facts["committed_at"] = was_at
        else:
            facts.pop("committed_at", None)
        if last is not None and well_formed_claim(last):
            c = last
            self._sent_claims[round(self.now, 2)] = Claim(
                self.id, self.origin, self.destination, float(c["eta"]), bool(c["committed"]),
                self.profile.emergency, float(c["speed"]), float(c.get("waited", 0.0) or 0.0),
                facts.get("committed_at") if c["committed"] else None)

    def reason(self, p: Perception) -> Reasoning:
        facts = self.memory.facts
        self._before = (bool(facts.get("committed", False)), facts.get("committed_at"), bool(facts.get("cleared", False)))
        rb = ReasoningBuilder()
        segment = p.road.extras.get("segment", "approach")
        turn = turn_of(self.origin, self.destination)
        role = "an emergency vehicle " if self.profile.emergency else ""
        rb.observe(describe_ego(p, f"as {role}coming from arm {self.origin} and turning {turn} towards {self.destination}"))
        rb.assess(assess_risk(p))
        cruise = cruise_speed(p, self.profile)
        emergency_option(p, rb, self)

        if segment == "exit":
            self._exit(p, rb, cruise)
        elif segment == "junction":
            rb.observe("I am inside the intersection conflict area.")
            self._claim(p, 0.0, committed=True, status="crossing")
            rb.option(Maneuver.PROCEED, cruise, 10, note="Never stop inside the intersection: clear it.")
            self.memory.facts.pop("waiting_since", None)
        elif p.road.distance_to_junction is not None and p.road.distance_to_junction > self.zone:
            rb.observe(f"The intersection is {p.road.distance_to_junction:.0f} m ahead, outside the coordination zone.")
            car_following_options(p, rb, self.profile, cruise)
        else:
            self._negotiate(p, rb, cruise)
        self._last_decision = self.now
        return rb.decide()

    # ------------------------------------------------------------------ #

    def _claim(self, p: Perception, eta: float, committed: bool, status: str, waited: float = 0.0) -> None:
        committed_at = self.memory.facts.setdefault("committed_at", round(self.now, 2)) if committed else None
        if status != "cleared":
            self._sent_claims[round(self.now, 2)] = Claim(self.id, self.origin, self.destination, round(eta, 2),
                                                          committed, self.profile.emergency, round(p.ego.speed, 2),
                                                          round(waited, 1), committed_at)
            for t in sorted(self._sent_claims)[:-CLAIM_HISTORY]:
                del self._sent_claims[t]
        self.send(
            Performative.REQUEST if status != "cleared" else Performative.INFORM,
            Topic.CROSSING,
            {
                "status": status,
                "origin": self.origin,
                "destination": self.destination,
                "eta": round(eta, 2),
                "committed": committed,
                "emergency": self.profile.emergency,
                "speed": round(p.ego.speed, 2),
                "waited": round(waited, 1),
                **({"committed_at": committed_at} if committed else {}),
            },
        )

    def _exit(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        if not self.memory.facts.get("cleared"):
            self.memory.facts["cleared"] = True
            self._claim(p, 0.0, committed=False, status="cleared")
            rb.communicate("I have left the intersection: releasing my crossing claim.")
        car_following_options(p, rb, self.profile, cruise)

    def _unannounced(
        self, p: Perception, known: set[str]
    ) -> list[tuple[NeighborObservation, str, float, bool]]:
        """Sensed vehicles near the junction that are not covered by a V2V claim."""
        cx, cy = p.road.junction_center or (0.0, 0.0)
        jr = float(p.road.extras.get("junction_radius", 10.0))
        found = []
        for n in p.neighbors:
            if n.id in known:
                continue
            dx, dy = n.x - cx, n.y - cy
            dc = math.hypot(dx, dy)
            h = math.radians(n.heading)
            approaching = -(dx * math.sin(h) + dy * math.cos(h)) > 0
            inside = dc < jr
            if not inside and (dc > LEGACY_RANGE or not approaching):
                continue
            arm = arm_of(dx, dy)
            if arm == self.origin and not inside:
                continue
            eta = max(0.0, dc - jr) / max(n.speed, 1.0)
            found.append((n, arm, eta, inside))
        return found

    def _negotiate(self, p: Perception, rb: ReasoningBuilder, cruise: float) -> None:
        v = p.ego.speed
        d = p.road.distance_to_junction or 0.0
        facts = self.memory.facts
        if v < 0.5:
            facts.setdefault("waiting_since", self.now)
        else:
            facts.pop("waiting_since", None)
        waited = self.now - facts.get("waiting_since", self.now)
        me = Claim(self.id, self.origin, self.destination, earliest_arrival(d, v, cruise),
                   facts.get("committed", False), self.profile.emergency, v, waited)

        lead = nearest(p, Relation.LEAD)
        # queued only behind a vehicle on my own approach lane (a crossing vehicle ahead is a conflict, not a queue)
        if lead is not None and lead.lane_id == p.ego.lane_id and gap_of(lead) < d and not me.committed:
            rb.observe(f"I am queued behind {lead.id}, {gap_of(lead):.1f} m ahead, which reaches the junction first.")
            self._claim(p, me.eta, committed=False, status="queued", waited=waited)
            car_following_options(p, rb, self.profile, cruise)
            if lead.speed < STOPPED_SPEED and gap_of(lead) < 8.0:
                rb.option(Maneuver.STOP, 0.0, 8, note=f"Wait in the queue behind the stopped {lead.id} "
                                                       f"({gap_of(lead):.1f} m ahead, less than 8 m).")
            return

        crossing = self.memory.fresh(Topic.CROSSING, self.now, CLAIM_TTL)
        crossing = {s: m for s, m in crossing.items()
                    if m.content.get("status") != "cleared" and well_formed_claim(m.content)}
        claims = {s: Claim.from_message(m) for s, m in crossing.items()}
        released = {
            s for s, m in self.memory.fresh(Topic.CROSSING, self.now, 10.0).items()
            if m.content.get("status") == "cleared"
        }
        conflicting = [c for c in claims.values() if movements_conflict(me.movement, c.movement)]
        rb.observe(
            f"I am in the coordination zone, {d:.0f} m from the stop line (ETA {me.eta:.1f}s at {v:.1f} m/s, "
            f"accelerating up to {cruise:.1f} m/s). "
            f"Active crossing claims: {len(claims)}, of which {len(conflicting)} conflict with my path."
        )
        if claims:
            # which claims conflict, and why: the sides of my path (the model cannot see movements_conflict)
            rb.observe(f"My path {self.origin}->{self.destination}: {side_map(me.movement)}. A path from one side "
                       f"to the other, or also exiting to {self.destination}, conflicts with mine.")
            crossing_ids = {c.vehicle for c in conflicting}
            free = sorted((c for c in claims.values() if c.vehicle not in crossing_ids and c.origin != self.origin),
                          key=lambda c: (c.eta, c.vehicle))
            own = sum(c.origin == self.origin for c in claims.values())
            parts = [f"{c.vehicle} ({path_relation(me.movement, c.movement)[1]})" for c in free[:MAX_NAMES]]
            if len(free) > MAX_NAMES:
                parts.append(f"{len(free) - MAX_NAMES} more")
            if own:
                parts.append(f"{own} from my own arm {self.origin} (lane order)")
            if parts:
                rb.observe(f"Not conflicting: {', '.join(parts)}.")

        blockers: list[str] = []
        stopped_blockers = True
        claim_blockers: list[str] = []
        commit_zone = d < v**2 / (2 * MAX_DECEL) + 2.0
        # conflicting claims that go before me / that I go before / that I should go before but whose latest
        # claim is missing: the first FULL_LINES of each kind are written in full, the others grouped by rule, one
        # sentence per rule (shorter answers in dense traffic; entries (None, why) are written, (claim, why)
        # deferred).  The V2V loss is said once, after them.
        lists: dict[str, list[tuple[Claim | None, str]]] = {"before": [], "after": [], "stale": []}
        full = {"before": "{c} goes before me: {why}.", "after": "I go before {c}: {why}.",
                "stale": "I should go before {c}: {why}."}
        stale_ids: list[str] = []
        for c in sorted(conflicting, key=lambda c: c.eta):
            sent = crossing[c.vehicle].timestamp
            # same-epoch comparison: my claim broadcast when this one was sent (if any)
            mine = self._sent_claims.get(round(sent, 2), me)
            first, why = has_priority(c, mine, "mine" if mine is me else f"mine at t={sent:.1f}s")
            stale = self._last_decision is not None and sent < self._last_decision - 1e-3
            kind = "before" if first else "after"
            if not first and stale and commit_zone and not me.committed:
                first, kind = True, "stale"
                stale_ids.append(c.vehicle)
            groups = _THEIR_GROUPS if kind == "before" else _RULE_GROUPS
            written = [w for w in lists[kind] if w[0] is None]
            if len(written) < FULL_LINES or not any(key in why for key, _, _ in groups):
                rb.infer(full[kind].format(c=c.describe(path_relation(me.movement, c.movement)[1]), why=why))
                lists[kind].append((None, why))
            else:
                lists[kind].append((c, why))
            if first:
                blockers.append(c.vehicle)
                claim_blockers.append(c.vehicle)
                stopped_blockers &= c.speed < 0.5 and not c.committed

        lead_ins = {"before": "Also before me:", "after": "I also go before", "stale": "I should also go before"}
        for kind, deferred in lists.items():
            later = [(c, why) for c, why in deferred if c is not None]
            for key, several, one in _THEIR_GROUPS if kind == "before" else _RULE_GROUPS:
                group = [c for c, why in later if key in why]
                if not group:
                    continue
                names = [f"{c.vehicle} (ETA {c.eta:.1f}s)" for c in group[:MAX_NAMES]]
                if len(group) > MAX_NAMES:
                    names.append(f"{len(group) - MAX_NAMES} more")
                if len(group) == 1:
                    rb.infer(f"{lead_ins[kind]} {names[0]}, conflicting with my path: {one}.")
                else:
                    rb.infer(f"{lead_ins[kind]} {', '.join(names)}, all conflicting with my path: {several}.")
        if stale_ids:
            many = len(stale_ids) > 1
            rb.infer(f"The latest claim{'s' if many else ''} of {name_list(stale_ids)} {'are' if many else 'is'} "
                     "missing (V2V loss): I wait for fresh information before committing.")

        for n, arm, eta, inside in self._unannounced(p, set(claims) | released):
            if inside:
                rb.infer(f"{n.id} is inside the intersection without announcing its path: I wait until it is clear.")
            elif RIGHT_OF[arm] == self.origin and eta > 1.5:
                rb.infer(f"{n.id} approaches from {arm} without V2V (ETA {eta:.1f}s, more than 1.5s); I come from "
                         f"{self.origin}, on its right, so it must yield to me.")
                continue
            elif me.waited >= STARVATION_WAIT and eta > 1.5:
                rb.infer(f"{n.id} approaches from {arm} without V2V (ETA {eta:.1f}s), but I have been waiting for "
                         f"{me.waited:.0f}s and it can still stop: I assert my turn.")
                continue
            else:
                rb.infer(f"{n.id} approaches from {arm} without V2V (ETA {eta:.1f}s): I conservatively yield to it.")
            blockers.append(n.id)
            stopped_blockers &= n.speed < 0.5 and not inside

        if blockers and me.committed:
            rb.escalate(RiskLevel.HIGH, f"I can no longer stop safely but {name_list(blockers)} may still cross")
        elif blockers:
            rb.escalate(RiskLevel.MEDIUM, f"{len(blockers)} vehicle(s) with priority on a conflicting path")

        # Deadlock resolution (last resort): everybody is waiting for somebody else.
        deadlock = (
            bool(blockers) and stopped_blockers and waited >= DEADLOCK_WAIT
            and all(self.id < b for b in claim_blockers)
        )
        if deadlock:
            rb.infer(f"All vehicles I yield to have been stopped for {waited:.0f}s: this is a deadlock, "
                     "and as the lowest id among them I take the initiative.")

        clear = not blockers or me.committed or deadlock
        if clear and commit_zone and not me.committed:
            facts["committed"] = me.committed = True
            stopping = v**2 / (2 * MAX_DECEL) + 2.0
            rb.recall(f"I am {d:.0f} m from the line, within my stopping distance ({v:.1f}^2 / (2 x {MAX_DECEL:g}) "
                      f"+ 2 = {stopping:.1f} m), with a free path: I commit to crossing.")
        self._claim(p, me.eta, committed=me.committed, status="committed" if me.committed else "approaching",
                    waited=waited)
        rb.communicate("Broadcasting my crossing claim (movement, ETA, commitment) to the other vehicles.")

        target = cruise
        if lead is not None and gap_of(lead) < safe_gap(v, lead.speed, self.profile):
            target = min(cruise, lead.speed)
        note = "No conflicting vehicle has priority: cross the intersection."
        if deadlock:
            note = "Break the deadlock by crossing first."
        elif blockers and me.committed:
            note = "Already committed: clear the intersection as fast as possible."
        rb.option(Maneuver.PROCEED, target, 9, feasible=clear, note=note)
        who = name_list(blockers) if blockers else "conflicting traffic"
        decel = self.profile.comfort_decel
        ready = round(stop_speed(d, decel, margin=1.0), 2)  # as the option rounds its target: same digits
        yield_target = round(min(cruise, ready), 2)
        if not clear and not (blockers and d < 6.0):
            # yielding: the target is computed, not my current speed (the speed from which I stop 1 m before
            # the line)
            rb.check(f"Yield speed: sqrt(2 x {decel:g} x ({d:.2f} - 1)) = {ready:.1f} m/s stops me 1 m before the "
                     f"line; target = min({cruise:.1f}, {ready:.1f}) = {yield_target:.1f} m/s (now {v:.1f} m/s).")
        rb.option(
            Maneuver.YIELD,
            yield_target,
            6,
            note=f"Approach ready to stop at the line and let {who} cross first.",
        )
        if blockers and d < 6.0:
            verb = "has" if len(set(blockers)) == 1 else "have"
            rb.option(Maneuver.STOP, 0.0, 7, note=f"Wait at the stop line until {who} {verb} crossed.")
