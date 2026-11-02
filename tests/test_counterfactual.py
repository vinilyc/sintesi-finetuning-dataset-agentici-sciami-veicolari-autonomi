"""Counterfactual branches: exact forks of an episode and the relabeling rule."""

from __future__ import annotations

import pytest

from src.agents.schema import Maneuver
from src.simulation.runner import Episode, EpisodeRunner
from src.simulation.scenarios import create_scenario, load_config
from src.training.config import CounterfactualSettings
from src.training.counterfactual import BranchOutcome, Candidate, candidates, choose, relabel, simulate


def _scenario(seed: int = 9001):
    config = load_config("lane_merge")
    config.simulation.duration = 60.0
    return create_scenario(config, seed, ("dense_traffic",))


def _dumps(records):
    return [r.model_dump_json() for r in records]


@pytest.mark.sumo
def test_stepwise_episode_matches_runner(tmp_path):
    a = EpisodeRunner(_scenario(), tmp_path / "a").run()
    ep = Episode(_scenario(), tmp_path / "b")
    ep.start()
    while ep.advance():
        pass
    b = ep.finish()
    assert a.trace_path.read_text(encoding="utf-8") == b.trace_path.read_text(encoding="utf-8")


@pytest.mark.sumo
@pytest.mark.parametrize("branch_step", [300, 333])  # at a decision instant and between two
def test_fork_reproduces_the_episode(tmp_path, branch_step):
    """Legacy drivers are stochastic (sigma > 0) and the sensors noisy: the fork must restore all the RNGs."""
    ep = Episode(_scenario(), tmp_path)
    ep.start()
    while ep.step < branch_step:
        ep.advance()
    fork = ep.fork(ep.checkpoint(tmp_path / "state.xml"), "fork")
    for _ in range(150):
        ep.advance()
        fork.advance()
        assert fork.env.states == ep.env.states
    assert _dumps(fork.records) == _dumps(ep.records)
    assert fork.scenario.metrics() == ep.scenario.metrics()
    fork.close()
    ep.finish(write=False)


@pytest.mark.sumo
def test_branch_of_the_expert_choice_matches_the_episode(tmp_path):
    cfg = CounterfactualSettings(horizon=5.0)
    ep = Episode(_scenario(), tmp_path)
    ep.start()
    while ep.step < 299:
        ep.advance()
    cp = ep.checkpoint(tmp_path / "state.xml")
    loss0 = ep.scenario._flow["all"][3]
    for _ in range(50):
        ep.advance()
    record = next(r for r in ep.records if r.step == 300)
    expert = Candidate(record.action.maneuver, record.action.target_speed, "expert")
    out = simulate(ep, cp, record.agent.id, expert, cfg, "branch")
    assert out.valid and out.simulated_s == pytest.approx(5.0)
    assert out.time_loss_s == pytest.approx(ep.scenario._flow["all"][3] - loss0, abs=1e-3)
    ep.finish(write=False)


def _outcome(loss, safety=0, hard=0.0, collisions=0):
    return BranchOutcome({"maneuver": "x", "target_speed": None, "source": "s"}, loss, 0.0, safety, hard,
                         collisions, 0, 0, 20.0)


def test_choose_requires_a_gain_above_the_margin():
    cfg = CounterfactualSettings(margin_abs=0.5, margin_rel=0.02)
    assert choose([_outcome(10.0), _outcome(9.7)], cfg)[0] is None  # 0.3 s < margin
    assert choose([_outcome(10.0), _outcome(9.0), _outcome(9.2)], cfg)[0] == 1
    assert choose([_outcome(100.0), _outcome(98.5)], cfg)[0] is None  # 1.5 s < 2 % of 100 s


def test_choose_never_trades_safety_for_fluidity():
    cfg = CounterfactualSettings()
    assert choose([_outcome(10.0), _outcome(5.0, collisions=1)], cfg)[0] is None
    assert choose([_outcome(10.0), _outcome(5.0, safety=1)], cfg)[0] is None
    assert choose([_outcome(10.0), _outcome(5.0, hard=0.1)], cfg)[0] is None
    assert choose([_outcome(10.0, collisions=1), _outcome(5.0)], cfg)[0] is None  # expert branch itself unsafe


@pytest.mark.sumo
def test_candidates_and_relabel(tmp_path):
    ep = Episode(_scenario(), tmp_path)
    ep.start()
    while ep.step < 400:
        ep.advance()
    ep.finish(write=False)
    cfg = CounterfactualSettings(speed_deltas=[-3.0, 3.0])
    record = next(r for r in reversed(ep.records) if r.action.target_speed is not None)
    model = {"maneuver": "decelerate", "target_speed": 1.0}
    cands = candidates(record, model, cfg)
    assert cands[0].source == "expert" and cands[0].maneuver == record.action.maneuver
    assert len({c.key for c in cands}) == len(cands)
    assert any(c.source == "model" for c in cands)
    assert all(c.maneuver != Maneuver.EMERGENCY_BRAKE for c in cands[1:])
    alt = next(c for c in cands if c.source == "model")
    new = relabel(record, alt, "test")
    assert new.action.maneuver == alt.maneuver and new.action.target_speed == alt.target_speed
    assert new.reasoning.decision == alt.maneuver
    assert new.action.messages == record.action.messages
    assert new.perception == record.perception


# -- gate on the time loss -------------------------------------------------- #

def _bench(time_loss, agreement=0.95, collisions=0, failures=0, score=0.9):
    return {"closed_loop": {"overall": {"agent_collisions": collisions, "task_failures": failures, "score": score,
                                        "agreement": agreement, "time_loss_s": time_loss}}}


def test_time_loss_gate():
    from src.training.config import load_training_config
    from src.training.loop import gate
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_lane_merge_cf.yaml")
    assert cfg.loop.gate.criterion == "time_loss" and cfg.loop.counterfactual.enabled
    incumbent = _bench(100.0)
    assert gate(_bench(95.0, score=0.5), incumbent, cfg)[0]  # less agreement with the expert is fine...
    assert not gate(_bench(95.0, agreement=0.85), incumbent, cfg)[0]  # ...down to min_agreement
    assert not gate(_bench(100.0), incumbent, cfg)[0]
    assert not gate(_bench(90.0, collisions=1), incumbent, cfg)[0]
    assert not gate(_bench(90.0, failures=1), incumbent, cfg)[0]
    assert not gate(_bench(None), incumbent, cfg)[0]
