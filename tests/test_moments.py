"""Moments of a decision (dataset 1.8.0) and the stratified decision subset of a fine-tuning run."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.dataset.moments import MOMENTS, ROUTINE, moment_of_text, phrases
from src.training.data import decision_states, stratified_subsample, subsample

POLICY_CODE = "".join(p.read_text(encoding="utf-8") for p in (Path(__file__).resolve().parents[1] / "src" / "agents").rglob("*.py"))
# phrases assembled at runtime from two pieces of the code
COMPOSED = {
    "as an emergency vehicle": ('role = "an emergency vehicle "', 'f"as {role}coming'),
    "goes before me: it is an emergency vehicle": ("goes before me: {why}", '"it is an emergency vehicle"'),
}


@pytest.mark.parametrize("phrase", sorted(set(phrases())))
def test_every_phrase_is_written_by_a_policy(phrase):
    """A reworded template must be updated here too, or its moment silently becomes 'routine'."""
    pieces = COMPOSED.get(phrase, (phrase,))
    assert all(p in POLICY_CODE for p in pieces), phrase


def test_first_matching_moment_wins():
    ix = "unsignalized_intersection"
    text = ("I am in the coordination zone, 20 m from the stop line.\n"
            "ag_emergency_0 (N->S, ETA 2.0s, emergency) (from my right to my left, so our paths cross) "
            "goes before me: it is an emergency vehicle.")
    assert moment_of_text(ix, text) == "ix_emergency_yield"
    assert moment_of_text(ix, "I am in the coordination zone, 30 m.") == "ix_zone_free"
    assert moment_of_text("lane_merge", "I am in the coordination zone") == ROUTINE  # scenario-specific
    assert moment_of_text("adaptive_convoy", "Brake hard to avoid hitting ag_1.") == "emergency_brake"


def _rows():
    rows = []
    for i in range(1000):
        moment = "ix_deadlock" if i < 5 else "ix_emergency_yield" if i < 50 else ROUTINE
        rows.append({"id": str(i), "meta": {"scenario": "unsignalized_intersection", "moment": moment}})
    return rows


def test_stratified_subsample_keeps_the_rare_moments():
    rows = _rows()
    sub = stratified_subsample(rows, 100, seed=42, quota=20)
    counts = Counter(r["meta"]["moment"] for r in sub)
    assert len(sub) == 100 and len({r["id"] for r in sub}) == 100
    assert counts["ix_deadlock"] == 5 and counts["ix_emergency_yield"] >= 20
    plain = Counter(r["meta"]["moment"] for r in subsample(rows, 100, 42))
    assert plain["ix_deadlock"] + plain["ix_emergency_yield"] < 20  # the plain draw keeps the proportions
    assert stratified_subsample(rows, 100, seed=42, quota=20) == sub  # seeded


def test_stratified_subsample_caps_the_share_of_one_episode():
    rows = _rows()
    for i, r in enumerate(rows):
        r["meta"]["episode_id"] = "ep_big" if i < 40 else f"ep_{i % 7}"
    sub = stratified_subsample(rows, 100, seed=42, quota=20, episode_share=0.25)
    rare = [r for r in sub if r["meta"]["moment"] == "ix_emergency_yield"
            and r["meta"]["episode_id"] == "ep_big" and int(r["id"]) < 50]
    from_big = Counter(r["meta"]["episode_id"] for r in sub if r["meta"]["moment"] != ROUTINE)
    assert len(sub) == 100
    assert from_big["ep_big"] <= 5 + 5  # 5 per moment (20 x 0.25), two moments
    assert len(rare) <= 5


def test_stratified_subsample_rejects_quotas_above_n():
    with pytest.raises(ValueError):
        stratified_subsample(_rows(), 10, seed=1, quota=20)


def test_routine_is_not_a_rule_moment():
    names = [m for m, _, _ in MOMENTS]
    assert ROUTINE not in names


def _ix_row(i: int, segment: str, inbox: int = 0, queued: bool = False, moment: str = ROUTINE) -> dict:
    answer = "[observe] I am queued behind ag_S_1, 5.0 m ahead." if queued else "[decide] Decision: accelerate."
    return {"id": str(i),
            "meta": {"scenario": "unsignalized_intersection", "moment": moment, "n_messages_in": inbox},
            "messages": [{"role": "system", "content": ""},
                         {"role": "user", "content": f"Context: origin=S, segment={segment}, turn=straight"},
                         {"role": "assistant", "content": answer}]}


def test_decision_states():
    r = f"moment:{ROUTINE}"
    assert decision_states(_ix_row(0, "exit")) == {"exit", r}
    assert decision_states(_ix_row(0, "exit", inbox=12)) == {"exit", "exit_busy", r}
    assert decision_states(_ix_row(0, "approach", queued=True)) == {"approach", "queue", r}
    assert "moment:ix_deadlock" in decision_states(_ix_row(0, "approach", moment="ix_deadlock"))
    assert decision_states({"meta": {}, "messages": [{"content": ""}, {"content": "no context"}]}) == set()


def test_stratified_subsample_state_floors():
    rows = [_ix_row(i, "approach", moment="ix_deadlock" if i < 300 else ROUTINE) for i in range(900)]
    rows += [_ix_row(900 + i, "exit", inbox=12 if i < 10 else 0) for i in range(100)]
    floors = {"unsignalized_intersection/exit_busy": 8, "unsignalized_intersection/exit": 30}
    sub = stratified_subsample(rows, 100, seed=3, quota=60, floors=floors)
    states = Counter(s for r in sub for s in decision_states(r))
    assert len(sub) == 100 and len({r["id"] for r in sub}) == 100
    assert states["exit_busy"] >= 8 and states["exit"] >= 30
    assert Counter(r["meta"]["moment"] for r in sub)["ix_deadlock"] == 60  # the quota is untouched
    plain = Counter(s for r in stratified_subsample(rows, 100, seed=3, quota=60) for s in decision_states(r))
    assert plain["exit"] < 30  # without floors the quota crowds the exit rows out
    with pytest.raises(ValueError):  # floors beyond a scenario share
        stratified_subsample(rows, 100, seed=3, quota=60, floors=floors,
                             shares={"unsignalized_intersection": 0.5, "lane_merge": 0.5})


def test_stratified_subsample_moment_floor():
    """A floor on a moment (v6: the lane-merge rows where the virtual-leader rule opens no gap) beyond its quota."""
    rows = [_ix_row(i, "approach", moment="ix_deadlock" if i < 200 else ROUTINE) for i in range(1000)]
    sub = stratified_subsample(rows, 100, seed=3, quota=20,
                               floors={"unsignalized_intersection/moment:ix_deadlock": 50})
    assert len(sub) == 100 and Counter(r["meta"]["moment"] for r in sub)["ix_deadlock"] >= 50
