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

def _bench(losses, agreement=0.95, collisions=0, failures=0, score=0.9):
    """A benchmark result with the given time loss per episode (same episode ids across calls)."""
    per = {f"ep{i:02d}": {"time_loss_s": x} for i, x in enumerate(losses)} if losses is not None else {}
    mean = sum(losses) / len(losses) if losses else None
    return {"closed_loop": {
        "overall": {"agent_collisions": collisions, "task_failures": failures, "score": score,
                    "agreement": agreement, "time_loss_s": mean},
        "scenarios": {"lane_merge": {"per_episode": per}}}}


INCUMBENT = [60.0, 20.0, 150.0, 40.0, 90.0, 30.0, 70.0, 100.0]


def test_time_loss_gate():
    from src.training.config import load_training_config
    from src.training.loop import gate
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_lane_merge_cf.yaml")
    assert cfg.loop.gate.criterion == "time_loss" and cfg.loop.counterfactual.enabled
    assert cfg.loop.gate.significance_z == pytest.approx(1.645)
    incumbent = _bench(INCUMBENT)
    better = [x - 5.0 + (0.5 if i % 2 else -0.5) for i, x in enumerate(INCUMBENT)]  # -5 s in every episode
    assert gate(_bench(better, score=0.5), incumbent, cfg)[0]  # less agreement with the expert is fine...
    assert not gate(_bench(better, agreement=0.85), incumbent, cfg)[0]  # ...down to min_agreement
    assert not gate(_bench(INCUMBENT), incumbent, cfg)[0]
    assert not gate(_bench(better, collisions=1), incumbent, cfg)[0]
    assert not gate(_bench(better, failures=1), incumbent, cfg)[0]
    assert not gate(_bench(None), incumbent, cfg)[0]


def test_time_loss_gate_wants_a_significant_gain():
    """A lower mean that comes from a single episode is not enough (round 1 of the 12-episode loop)."""
    from src.training.config import load_training_config
    from src.training.loop import gate
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_lane_merge_cf.yaml")
    one_episode = list(INCUMBENT)
    one_episode[2] -= 100.0  # the mean drops by 12.5 s, all of it in one jam episode
    one_episode[0] += 10.0
    ok, reason = gate(_bench(one_episode), _bench(INCUMBENT), cfg)
    assert not ok and "no significant gain" in reason
    cfg.loop.gate.significance_z = 0.0  # the old rule: any drop of the mean
    assert gate(_bench(one_episode), _bench(INCUMBENT), cfg)[0]


@pytest.mark.parametrize("df, expected", [(1, 12.7062), (2, 4.3027), (3, 3.1824), (4, 2.7764), (5, 2.5706),
                                          (11, 2.2010), (30, 2.0423), (99, 1.9842), (1000, 1.9623)])
def test_t_critical_matches_the_tables(df, expected):
    from src.training.evaluation import t_critical

    assert t_critical(df) == pytest.approx(expected, abs=1e-4)


def test_paired_difference():
    from src.training.evaluation import paired_difference

    a, b = _bench([10.0, 20.0, 30.0, 40.0])["closed_loop"], _bench([12.0, 21.0, 33.0, 40.0])["closed_loop"]
    d = paired_difference(a, b)
    assert d["episodes"] == 4 and d["mean"] == pytest.approx(-1.5) and d["median"] == pytest.approx(-1.5)
    assert d["lower"] == 3 and d["higher"] == 0
    assert d["sd"] == pytest.approx(1.291, abs=1e-3) and d["se"] == pytest.approx(0.6455, abs=1e-3)
    assert d["ci_low"] == pytest.approx(-1.5 - 3.1824 * 0.6455, abs=1e-3)  # t with 3 degrees of freedom, not 1.96
    assert d["ci_high"] == pytest.approx(-1.5 + 3.1824 * 0.6455, abs=1e-3)
    assert paired_difference(a, _bench([1.0])["closed_loop"]) is None  # one shared episode only


def test_final_report():
    from src.training.final_eval import _paired, report

    results = {name: {"scenarios": {"lane_merge": {"per_episode": {
        f"ep{i}": {"time_loss_s": x + shift, "stopped_vehicle_time_s": 1.0, "forced_stops_on_accel_lane": 0.0,
                   "mean_speed_ms": 25.0, "merge_completion_rate": 1.0} for i, x in enumerate(INCUMBENT)}}}}
        for name, shift in (("expert", 10.0), ("round_00", 0.0))}
    paired = _paired(results)
    tl = next(d for d in paired if d["kpi"] == "time_loss_s")
    assert (tl["candidate"], tl["reference"], tl["mean"]) == ("round_00", "expert", -10.0)
    summary = {"episodes": {"seed_start": 20000, "nominal": 2, "random": 6}, "scenarios": ["lane_merge"],
               "results": {n: {"agent_collisions": 0, "task_failures": 0, "agreement": None,
                               "scenarios": {"lane_merge": {"kpi": {"time_loss_s": 1.0}, "kpi_median": {}}}}
                           for n in results},
               "paired": paired}
    text = report(summary)
    assert "| round_00 | expert | time_loss_s | -10.00" in text and "8 / 0" in text


def test_final_eval_on_a_subset_of_the_scenarios(tmp_path, monkeypatch):
    from src.training import final_eval
    from src.training.config import EpisodeSet, load_training_config
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_phi3.yaml")
    seen = []

    def fake_benchmark(run_cfg, adapter, out_dir, progress):
        seen.append(sorted(run_cfg.benchmark.scenarios))
        return {"closed_loop": {"overall": {"agent_collisions": 0, "task_failures": 0, "agreement": None},
                                "scenarios": {}}}

    monkeypatch.setattr(final_eval, "benchmark", fake_benchmark)
    summary = final_eval.evaluate(cfg, {"expert": None}, EpisodeSet(seed_start=20000, nominal=1, random=0), tmp_path,
                                  progress=lambda m: None, only=["lane_merge"])
    assert seen == [["lane_merge"]] and summary["scenarios"] == ["lane_merge"]
    with pytest.raises(ValueError, match="not in the config"):
        final_eval.evaluate(cfg, {"expert": None}, EpisodeSet(seed_start=20000, nominal=1, random=0), tmp_path, only=["nowhere"])


def test_episode_set_with_isolated_edge_cases():
    from src.training.config import EpisodeSet

    specs = EpisodeSet(seed_start=20000, nominal=1, isolated=["emergency_vehicle", "heavy_traffic"],
                       random=1).specs("unsignalized_intersection")
    assert [(s.seed, s.kind, s.forced) for s in specs] == [
        (20000, "nominal", ()), (20001, "isolated", ("emergency_vehicle",)),
        (20002, "isolated", ("heavy_traffic",)), (20003, "random", ())]
    assert not specs[1].random_edge_cases and specs[3].random_edge_cases


def test_final_report_per_scenario_and_per_episode():
    from src.training.final_eval import report

    def model(collisions, failures, time_loss):
        per = {f"ep{i}": {"edge_cases": [e] if e else [], "agent_collisions": collisions, "task_failures": failures,
                          "time_loss_s": time_loss + i} for i, e in enumerate(("", "emergency_vehicle"))}
        return {"agent_collisions": 99, "task_failures": 99, "agreement": 0.5,
                "scenarios": {"unsignalized_intersection": {
                    "kpi": {"time_loss_s": time_loss}, "kpi_median": {}, "agent_collisions": collisions,
                    "task_failures": failures, "agreement": 0.7, "per_episode": per}}}

    summary = {"episodes": {"seed_start": 20000, "nominal": 1, "random": 0, "isolated": ["emergency_vehicle"]},
               "scenarios": ["unsignalized_intersection"],
               "results": {"expert": model(0, 0, 300.0), "r0": model(0, 5, 1500.0)}, "paired": []}
    text = report(summary)
    assert "+ 1 with one edge case (emergency_vehicle)" in text
    assert "| r0 | 0 | 5 | 0.700 |" in text and "99" not in text  # the scenario's values, not the overall ones
    assert "| ep1 | emergency_vehicle | r0 | 0 | 5 |" in text


# -- gate on any scenario KPI ----------------------------------------------- #

def _kpi_bench(values, kpi, agreement=0.9, collisions=0, failures=0, scenario="adaptive_convoy", **others):
    per = {f"ep{i:02d}": {kpi: x, **{k: v[i] for k, v in others.items()}} for i, x in enumerate(values)}
    return {"closed_loop": {
        "overall": {"agent_collisions": collisions, "task_failures": failures, "score": 0.9,
                    "agreement": agreement, "time_loss_s": None},
        "scenarios": {scenario: {"per_episode": per}}}}


def _convoy_cfg(**gate):
    from src.training.config import load_training_config
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_adaptive_convoy.yaml")
    for k, v in gate.items():
        setattr(cfg.loop.gate, k, v)
    return cfg


GAPS = [3.0, 1.0, 8.0, 4.5, 2.0, 6.0, 0.5, 5.0]  # gap_error_rms_m per episode of the incumbent
MIN_GAPS = [14.0, 15.0, 12.0, 14.5, 15.0, 13.0, 15.0, 14.0]


def test_kpi_gate_on_the_platoon_gap_error():
    from src.training.loop import gate

    cfg = _convoy_cfg(min_agreement=0.8)
    assert cfg.loop.gate.criterion == "kpi" and cfg.loop.gate.kpi == "gap_error_rms_m"
    incumbent = _kpi_bench(GAPS, "gap_error_rms_m", min_intra_platoon_gap_m=MIN_GAPS)
    better = [x - 0.5 + (0.1 if i % 2 else -0.1) for i, x in enumerate(GAPS)]
    ok, reason = gate(_kpi_bench(better, "gap_error_rms_m", min_intra_platoon_gap_m=MIN_GAPS), incumbent, cfg)
    assert ok and "gap_error_rms_m" in reason and "lower in 8/8" in reason
    worse = [x + 0.5 for x in GAPS]  # lower is better: a larger error is no gain
    assert not gate(_kpi_bench(worse, "gap_error_rms_m", min_intra_platoon_gap_m=MIN_GAPS), incumbent, cfg)[0]
    assert not gate(_kpi_bench(better, "gap_error_rms_m", agreement=0.7, min_intra_platoon_gap_m=MIN_GAPS),
                    incumbent, cfg)[0]
    assert not gate(_kpi_bench(better, "gap_error_rms_m", failures=1, min_intra_platoon_gap_m=MIN_GAPS),
                    incumbent, cfg)[0]


def test_non_inferiority_rejects_a_significant_worsening_only():
    from src.training.loop import gate

    cfg = _convoy_cfg(min_agreement=0.8)
    incumbent = _kpi_bench(GAPS, "gap_error_rms_m", min_intra_platoon_gap_m=MIN_GAPS)
    better = [x - 0.5 for x in GAPS]
    tighter = [x - 2.0 + (0.2 if i % 2 else -0.2) for i, x in enumerate(MIN_GAPS)]  # higher is better: worse
    ok, reason = gate(_kpi_bench(better, "gap_error_rms_m", min_intra_platoon_gap_m=tighter), incumbent, cfg)
    assert not ok and "min_intra_platoon_gap_m significantly worse" in reason
    noisy = [x + (0.6 if i % 2 else -0.6) for i, x in enumerate(MIN_GAPS)]  # mean unchanged, only noise
    assert gate(_kpi_bench(better, "gap_error_rms_m", min_intra_platoon_gap_m=noisy), incumbent, cfg)[0]


def test_agreement_floor_from_round_0():
    import pytest as _pytest

    from src.training.loop import gate

    cfg = _convoy_cfg()
    assert cfg.loop.gate.min_agreement == "round_0"
    incumbent = _kpi_bench(GAPS, "gap_error_rms_m", min_intra_platoon_gap_m=MIN_GAPS)
    cand = _kpi_bench([x - 0.5 for x in GAPS], "gap_error_rms_m", agreement=0.86, min_intra_platoon_gap_m=MIN_GAPS)
    assert gate(cand, incumbent, cfg, agreement_floor=0.85)[0]
    assert not gate(cand, incumbent, cfg, agreement_floor=0.87)[0]
    with _pytest.raises(ValueError):
        gate(cand, incumbent, cfg)


def test_intersection_gate_uses_the_time_loss_and_the_near_misses():
    from src.training.config import load_training_config
    from src.training.loop import gate
    from src.utils.config import CONFIG_DIR

    cfg = load_training_config(CONFIG_DIR / "training_unsignalized_intersection.yaml")
    g = cfg.loop.gate
    assert g.criterion == "kpi" and g.kpi == "time_loss_s" and set(g.non_inferiority) == {"near_misses"}
    misses = [2, 3, 1, 4, 2, 0, 5, 3]
    kw = dict(scenario="unsignalized_intersection")
    incumbent = _kpi_bench(INCUMBENT, "time_loss_s", near_misses=misses, **kw)
    better = [x - 5.0 + (0.5 if i % 2 else -0.5) for i, x in enumerate(INCUMBENT)]
    assert gate(_kpi_bench(better, "time_loss_s", near_misses=misses, **kw), incumbent, cfg, 0.8)[0]
    riskier = [m + 2 for m in misses]
    assert not gate(_kpi_bench(better, "time_loss_s", near_misses=riskier, **kw), incumbent, cfg, 0.8)[0]
