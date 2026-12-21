"""The *moment* of a decision: which rule of the expert policy the decision applies (dataset 1.8.0).

Edge cases are labelled per episode, but most decisions of an "emergency_vehicle" episode never meet the
emergency vehicle: the episode label says little about what a decision teaches.  The moment is read from
the expert's own reasoning, which states the rule it applies with fixed phrases of the policy code
(``src/agents/policies``); the first matching phrase of :data:`MOMENTS`, ordered from the rarest and most
critical rule to the most common, names the moment.  Decisions that match none are ``routine``.

Used to keep the rare moments when the train split is balanced (``build``) and to guarantee each of them a
quota in the decision subset of a fine-tuning run (``src.training.data.stratified_subsample``).
``tests/test_moments.py`` checks that every phrase still occurs in the policy code.
"""

from __future__ import annotations

from collections.abc import Iterable

from src.agents.schema import DecisionStep

ROUTINE = "routine"

# (moment, scenario or None for any, phrases: all must occur in the reasoning text)
MOMENTS: tuple[tuple[str, str | None, tuple[str, ...]], ...] = (
    # any scenario
    ("emergency_brake", None, ("Brake hard to avoid hitting",)),
    # intersection
    ("ix_deadlock", "unsignalized_intersection", ("this is a deadlock",)),
    ("ix_emergency_ego", "unsignalized_intersection", ("as an emergency vehicle", "I am in the coordination zone")),
    ("ix_emergency_yield", "unsignalized_intersection", ("goes before me: it is an emergency vehicle",)),
    ("ix_cannot_stop", "unsignalized_intersection", ("I can no longer stop safely",)),
    ("ix_claim_missing", "unsignalized_intersection", ("(V2V loss): I wait for fresh information",)),
    ("ix_unannounced_inside", "unsignalized_intersection", ("inside the intersection without announcing",)),
    ("ix_legacy", "unsignalized_intersection", ("without V2V",)),
    ("ix_waiting", "unsignalized_intersection", ("(anti-starvation rule)",)),
    ("ix_waiting", "unsignalized_intersection", ("been waiting longer",)),
    ("ix_waiting", "unsignalized_intersection", ("been waiting for at least",)),  # grouped rule
    ("ix_arrive_together", "unsignalized_intersection", ("we arrive together",)),
    ("ix_commit", "unsignalized_intersection", ("I commit to crossing",)),
    ("ix_priority_conflict", "unsignalized_intersection", ("goes before me",)),
    ("ix_go_first", "unsignalized_intersection", ("I go before",)),
    ("ix_queue_stop", "unsignalized_intersection", ("Wait in the queue behind the stopped",)),
    ("ix_queue", "unsignalized_intersection", ("I am queued behind",)),
    ("ix_zone_free", "unsignalized_intersection", ("I am in the coordination zone",)),
    # lane merge
    ("lm_refused", "lane_merge", ("will not yield",)),
    ("lm_no_answer", "lane_merge", ("did not answer",)),
    ("lm_declined", "lane_merge", ("I decline",)),
    ("lm_stuck_merger", "lane_merge", ("is stuck at the end of the acceleration lane",)),
    ("lm_accepted", "lane_merge", ("I accept and will",)),
    ("lm_gap_request", "lane_merge", ("to open a gap so that I can merge",)),
    ("lm_promise", "lane_merge", ("I promised",)),
    ("lm_lane_end", "lane_merge", ("acceleration lane ends in",)),
    ("lm_merger_ahead", "lane_merge", ("is merging",)),
    ("lm_no_gap", "lane_merge", ("no gap to open",)),  # 1.9.0: a merger ahead for which the rule opens no gap
    # convoy
    ("cv_cut_in", "adaptive_convoy", ("cut in between",)),
    ("cv_hard_slowdown", "adaptive_convoy", ("much slower (closing",)),
    ("cv_v2v_lost", "adaptive_convoy", ("o fresh V2V data",)),
    ("cv_join", "adaptive_convoy", ("for permission to join",)),
    ("cv_join", "adaptive_convoy", ("asked to join",)),
    ("cv_join", "adaptive_convoy", ("accepted me: I must take position",)),
    ("cv_half_gap", "adaptive_convoy", ("less than half of the safe gap",)),
    ("cv_warned", "adaptive_convoy", ("warned the platoon",)),
)


def moment_of_text(scenario: str, text: str) -> str:
    """Moment of a decision from its scenario and the text of its reasoning."""
    for name, where, phrases in MOMENTS:
        if (where is None or where == scenario) and all(p in text for p in phrases):
            return name
    return ROUTINE


def moment_of(record: DecisionStep) -> str:
    return moment_of_text(record.scenario, "\n".join(s.text for s in record.reasoning.steps))


def names() -> list[str]:
    return list(dict.fromkeys([ROUTINE, *(m for m, _, _ in MOMENTS)]))


def phrases() -> Iterable[str]:
    for _, _, ps in MOMENTS:
        yield from ps
