"""Helpers to build structured, self-consistent reasoning traces."""

from __future__ import annotations

import math

from src.agents.schema import (
    LANE_RELATIONS,
    RISK_ORDER,
    Maneuver,
    NeighborObservation,
    Option,
    Perception,
    Reasoning,
    ReasoningKind,
    ReasoningStep,
    RiskAssessment,
    RiskLevel,
)

# TTC thresholds [s] -> risk level (first match wins)
TTC_THRESHOLDS = (
    (1.5, RiskLevel.CRITICAL),
    (3.0, RiskLevel.HIGH),
    (5.0, RiskLevel.MEDIUM),
    (8.0, RiskLevel.LOW),
)


MAX_NAMES = 3  # vehicle ids written in one reasoning sentence; the others are counted


def name_list(ids: list[str], limit: int = MAX_NAMES) -> str:
    """``a, b, c and 4 others``: long id lists in a reasoning step make a model loop while it writes them."""
    ids = list(dict.fromkeys(ids))
    if len(ids) <= limit:
        return ", ".join(ids[:-1]) + (" and " if len(ids) > 1 else "") + ids[-1] if ids else ""
    rest = len(ids) - limit
    return ", ".join(ids[:limit]) + f" and {rest} other{'s' if rest > 1 else ''}"


def ttc_band(ttc: float) -> str:
    """The TTC interval that sets the risk level, written out so that the level follows from the number."""
    low = 0.0
    for threshold, _ in TTC_THRESHOLDS:
        if ttc < threshold:
            return f"below {threshold:g} s" if low == 0.0 else f"between {low:g} and {threshold:g} s"
        low = threshold
    return f"above {low:g} s"


def risk_from_ttc(ttc: float | None) -> RiskLevel:
    if ttc is None:
        return RiskLevel.NONE
    for threshold, level in TTC_THRESHOLDS:
        if ttc < threshold:
            return level
    return RiskLevel.NONE


def max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if RISK_ORDER.index(a) >= RISK_ORDER.index(b) else b


def assess_risk(perception: Perception) -> RiskAssessment:
    """Generic risk assessment from time-to-collision and gaps of nearby vehicles."""
    critical: NeighborObservation | None = None
    for n in perception.neighbors:
        if n.ttc is not None and (critical is None or n.ttc < critical.ttc):
            critical = n
    lane_neighbors = [n for n in perception.neighbors if n.gap is not None and n.relation in LANE_RELATIONS]
    closest = min(lane_neighbors, key=lambda n: n.gap, default=None)
    risk = RiskAssessment(
        level=risk_from_ttc(critical.ttc if critical else None),
        min_ttc=round(critical.ttc, 2) if critical else None,
        # a negative gap on an adjacent lane means "alongside": the gap is then zero
        min_gap=round(max(closest.gap, 0.0), 2) if closest else None,
    )
    if critical is not None and risk.level != RiskLevel.NONE:
        risk.factors.append(
            f"TTC {critical.ttc:.1f}s with {critical.id} ({critical.relation.value}, "
            f"closing at {critical.closing_speed:.1f} m/s), {ttc_band(critical.ttc)}"
        )
    if risk.min_gap is not None and risk.min_gap < 3.0:
        risk.level = max_risk(risk.level, RiskLevel.MEDIUM)
        if closest.gap < 0:
            side = "left" if closest.relation.value.startswith("left") else "right"
            risk.factors.append(f"{closest.id} is alongside me in the {side} lane")
        else:
            risk.factors.append(f"very small gap of {risk.min_gap:.1f} m to {closest.id} (below 3 m)")
    return risk


class ReasoningBuilder:
    """Accumulates reasoning steps and scored options, then picks the decision.

    The decision is always the feasible option with the highest utility, so the
    trace is consistent by construction (and checked again by the schema).
    """

    def __init__(self) -> None:
        self.steps: list[ReasoningStep] = []
        self.options: dict[Maneuver, Option] = {}
        self.risk = RiskAssessment()

    def _add(self, kind: ReasoningKind, text: str) -> None:
        self.steps.append(ReasoningStep(kind=kind, text=text))

    def observe(self, text: str) -> None:
        self._add(ReasoningKind.OBSERVE, text)

    def recall(self, text: str) -> None:
        self._add(ReasoningKind.RECALL, text)

    def infer(self, text: str) -> None:
        self._add(ReasoningKind.INFER_INTENT, text)

    def communicate(self, text: str) -> None:
        self._add(ReasoningKind.COMMUNICATE, text)

    def check(self, text: str) -> None:
        """A comparison or a computation on the perceived values (an ``assess_risk`` step)."""
        self._add(ReasoningKind.ASSESS_RISK, text)

    def assess(self, risk: RiskAssessment) -> None:
        self.risk = risk
        if risk.factors:
            text = f"Risk is {risk.level.value}: " + "; ".join(risk.factors) + "."
        else:
            text = f"Risk is {risk.level.value}: no conflicting vehicle on a collision course."
        self._add(ReasoningKind.ASSESS_RISK, text)

    def escalate(self, level: RiskLevel, factor: str) -> None:
        """Raise the risk level because of a scenario-specific factor."""
        self.risk.factors.append(factor)
        new_level = max_risk(self.risk.level, level)
        self._add(ReasoningKind.ASSESS_RISK, f"{factor[0].upper()}{factor[1:]}; risk is {new_level.value}.")
        self.risk.level = new_level

    def option(
        self,
        maneuver: Maneuver,
        target_speed: float | None,
        utility: float,
        feasible: bool = True,
        note: str = "",
    ) -> None:
        """Register an option; re-registering a maneuver keeps the best variant."""
        speed = None if target_speed is None else round(max(0.0, target_speed), 2)
        new = Option(maneuver=maneuver, target_speed=speed, feasible=feasible, utility=round(utility, 2), note=note)
        old = self.options.get(maneuver)
        if old is None or (new.feasible, new.utility) > (old.feasible, old.utility):
            self.options[maneuver] = new

    def decide(self) -> Reasoning:
        options = list(self.options.values())
        feasible = sorted((o for o in options if o.feasible), key=lambda o: o.utility, reverse=True)
        if not feasible:
            raise RuntimeError("policy produced no feasible option")
        best = feasible[0]
        # The utilities are rule priorities, not values computed from the scene: the trace lists the options in
        # priority order (the first feasible one is chosen) without the numbers, which a model could only memorise.
        ranked = sorted(options, key=lambda o: o.utility, reverse=True)
        summary = ", ".join(f"{o.maneuver.value}{'' if o.feasible else ' (not feasible)'}" for o in ranked)
        self._add(ReasoningKind.CONSIDER_OPTIONS, f"Options in order of priority: {summary}.")
        speed = "" if best.target_speed is None else f" with target speed {best.target_speed:.1f} m/s"
        self._add(ReasoningKind.DECIDE, f"Decision: {best.maneuver.value}{speed}. {best.note}".strip())
        if len(feasible) == 1:
            confidence = 0.95
        else:
            margin = best.utility - feasible[1].utility
            confidence = 0.5 + 0.45 * (1.0 - math.exp(-margin / 2.0))
        return Reasoning(
            steps=self.steps,
            risk=self.risk,
            options=options,
            decision=best.maneuver,
            rationale=best.note or best.maneuver.value,
            confidence=round(confidence, 3),
        )
