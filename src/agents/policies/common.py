"""Building blocks shared by the scenario-specific expert policies."""

from __future__ import annotations

import math

from src.agents.reasoning import ReasoningBuilder
from src.agents.schema import (
    AgentProfile,
    DrivingStyle,
    Maneuver,
    NeighborObservation,
    Perception,
    Performative,
    Relation,
    RiskLevel,
    Topic,
)

STYLE_SPEED_FACTOR = {DrivingStyle.CAUTIOUS: 0.92, DrivingStyle.NORMAL: 1.0, DrivingStyle.ASSERTIVE: 1.05}
MAX_DECEL = 4.5  # [m/s^2] physical braking capability assumed by the policies
EMERGENCY_TTC = 1.5  # [s]
GAP_CLOSING_TIME = 4.0  # [s] time over which a surplus gap behind a slower leader is closed
SPEED_BAND = 1.0  # [m/s] deviation from the target speed tolerated before accelerating/decelerating


def nearest(perception: Perception, relation: Relation) -> NeighborObservation | None:
    found = [n for n in perception.neighbors if n.relation == relation]
    return min(found, key=lambda n: n.gap if n.gap is not None else n.distance, default=None)


def base_facts(agent, p: Perception) -> dict:
    """Belief facts shared by the policies: desired speed and requests addressed to me already answered."""
    answered = agent.memory.facts.get("answered", ())
    return {"desired_speed": round(cruise_speed(p, agent.profile), 2),
            "answered_requests": sorted(i for i in answered if i in agent.memory.requests)}


def gap_of(n: NeighborObservation) -> float:
    return n.gap if n.gap is not None else n.distance


def safe_gap(v_follower: float, v_leader: float, profile: AgentProfile) -> float:
    """Minimum safe gap: standstill + time headway + kinematic braking margin."""
    braking = max(0.0, (v_follower**2 - v_leader**2) / (2 * MAX_DECEL))
    return profile.min_gap + profile.time_headway * v_follower + braking


def stop_speed(distance: float, decel: float, margin: float = 1.0) -> float:
    """Speed from which the vehicle can still stop ``margin`` metres before ``distance``."""
    return math.sqrt(2 * decel * max(distance - margin, 0.0))


def cruise_speed(perception: Perception, profile: AgentProfile) -> float:
    return perception.road.speed_limit * STYLE_SPEED_FACTOR[profile.style]


def describe_ego(p: Perception, where: str) -> str:
    e = p.ego
    return (
        f"I am driving at {e.speed:.1f} m/s ({e.speed * 3.6:.0f} km/h) {where}, "
        f"lane {e.lane_index} of {p.road.num_lanes}; speed limit {p.road.speed_limit:.1f} m/s."
    )


def describe_neighbor(n: NeighborObservation | None, label: str) -> str:
    if n is None:
        return f"no {label}"
    if n.gap is not None and n.gap < 0:
        return f"{label} {n.id} alongside me moving {n.speed:.1f} m/s"
    return f"{label} {n.id} at {gap_of(n):.1f} m moving {n.speed:.1f} m/s"


def compare(a: float, b: float) -> str:
    """``<`` or ``>=`` between two values as printed with one decimal (``just below``/``just above`` on a tie)."""
    if f"{a:.1f}" == f"{b:.1f}":
        return "just below" if a < b else "just above"
    return "<" if a < b else ">="


def gap_check(n: NeighborObservation, gap: float, safe: float, what: str = "safe gap") -> str:
    """``Gap to X: 23.8 m >= safe gap 16.0 m``: the comparison behind a car-following or gap decision."""
    return f"Gap to {n.id}: {gap:.1f} m {compare(gap, safe)} {what} {safe:.1f} m"


def emergency_option(p: Perception, rb: ReasoningBuilder, agent) -> bool:
    """Add an EMERGENCY_BRAKE option if a leader is on an imminent collision course.

    Returns True when the emergency branch has been triggered.
    """
    lead = nearest(p, Relation.LEAD)
    if lead is None or lead.ttc is None or lead.ttc >= EMERGENCY_TTC:
        return False
    rb.escalate(RiskLevel.CRITICAL, f"imminent collision with {lead.id} (TTC {lead.ttc:.1f}s)")
    rb.option(Maneuver.EMERGENCY_BRAKE, 0.0, 100.0, note=f"Brake hard to avoid hitting {lead.id}.")
    agent.send(Performative.WARN, Topic.HAZARD, {"reason": "emergency_brake", "speed": round(p.ego.speed, 2)})
    rb.communicate("Broadcasting a hazard warning so that vehicles behind can react early.")
    return True


def car_following_options(
    p: Perception, rb: ReasoningBuilder, profile: AgentProfile, cruise: float, base: float = 5.0
) -> None:
    """Register the longitudinal options of plain car following towards ``cruise``."""
    v = p.ego.speed
    lead = nearest(p, Relation.LEAD)
    safe = None if lead is None else safe_gap(v, lead.speed, profile)
    if lead is not None:
        rb.check(gap_check(lead, gap_of(lead), safe) + ".")
    if lead is not None and gap_of(lead) < safe:
        target = max(0.0, min(cruise, lead.speed - 0.5))
        if target < v:
            how = f"{lead.speed:.1f} - 0.5 = {target:.1f} m/s" if target < cruise else                 f"{target:.1f} m/s, my desired speed"
            rb.option(Maneuver.DECELERATE, target, base + 2,
                      note=f"The gap to {lead.id} is below my safe gap: slow down to {how}.")
        else:
            rb.option(Maneuver.MAINTAIN_SPEED, min(v, cruise), base + 2,
                      note=f"Gap to {lead.id} is short but it is faster than me ({lead.speed:.1f} vs {v:.1f} m/s): "
                           "keep my speed and let it grow.")
        return
    # Behind a slower leader the surplus gap is closed gradually: the leader caps the target speed.
    target = cruise if lead is None else min(cruise, lead.speed + (gap_of(lead) - safe) / GAP_CLOSING_TIME)
    if target < cruise:
        rb.check(f"Following {lead.id}: target speed = its speed + (gap - safe gap) / {GAP_CLOSING_TIME:g} s = "
                 f"{lead.speed:.1f} + ({gap_of(lead):.1f} - {safe:.1f}) / {GAP_CLOSING_TIME:g} = {target:.1f} m/s, "
                 f"below my desired speed {cruise:.1f} m/s.")
        up = f"Speed up to {target:.1f} m/s to close up on {lead.id} towards my safe gap."
        down = f"Slow down to {target:.1f} m/s, the speed that keeps my safe gap to {lead.id}."
        keep = f"Follow {lead.id} at a steady speed."
    else:
        if lead is None:
            rb.check(f"No leader ahead: target speed = my desired speed {cruise:.1f} m/s.")
        else:
            free = lead.speed + (gap_of(lead) - safe) / GAP_CLOSING_TIME
            rb.check(f"{lead.id} does not limit me: {lead.speed:.1f} + ({gap_of(lead):.1f} - {safe:.1f}) / "
                     f"{GAP_CLOSING_TIME:g} = {free:.1f} m/s >= my desired speed {cruise:.1f} m/s, the target.")
        up = f"{'Free road ahead' if lead is None else 'Enough room ahead'}: accelerate to my desired speed "              f"{cruise:.1f} m/s."
        down = f"Above my desired speed: slow down to {cruise:.1f} m/s."
        keep = "Keep the current speed in lane."
    if abs(v - target) > SPEED_BAND:
        rb.check(f"My speed {v:.1f} m/s is {abs(v - target):.1f} m/s {'below' if v < target else 'above'} the "
                 f"target {target:.1f} m/s (more than the {SPEED_BAND:g} m/s band).")
    else:
        rb.check(f"My speed {v:.1f} m/s is within {SPEED_BAND:g} m/s of the target {target:.1f} m/s.")
    if v < target - SPEED_BAND:
        rb.option(Maneuver.ACCELERATE, target, base + 1, note=up)
    elif v > target + SPEED_BAND:
        rb.option(Maneuver.DECELERATE, target, base + 1, note=down)
    rb.option(Maneuver.MAINTAIN_SPEED, target, base, note=keep)
