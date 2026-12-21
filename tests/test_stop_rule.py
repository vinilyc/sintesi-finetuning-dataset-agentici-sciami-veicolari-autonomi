"""Stop rule of the closed loop: an episode ends once a KPI exceeds its limit and is kept with its logs."""

from __future__ import annotations

import json

import pytest

from src.simulation.runner import Episode, EpisodeRunner
from src.simulation.scenarios import create_scenario, load_config
from src.training.config import EpisodeSet, load_training_config
from src.training.controller import LEARNER_FILE, LearnedController, read_learner
from src.training.final_eval import STOP_RULE_FILE, evaluate, report, stop_limits
from src.training.replay import replay
from src.utils.config import CONFIG_DIR

STOP = json.dumps({"maneuver": "stop", "target_speed": 0.0, "messages": []})


def _run(out, stop_at=None, duration=40.0):
    """Intersection, seed 7: a "model" that always stops, so the time loss grows quickly."""
    config = load_config("unsignalized_intersection")
    config.simulation.duration = duration
    scenario = create_scenario(config, 7, (), random_edge_cases=False)
    controller = LearnedController(lambda conversations: [STOP for _ in conversations], shield=True)
    return EpisodeRunner(scenario, out, controller=controller, until_finished=True, stop_at=stop_at).run()


@pytest.mark.sumo
def test_stopped_episode_is_written_and_equals_the_full_one_up_to_the_stop(tmp_path):
    full = _run(tmp_path / "full")
    assert "stopped" not in full.metadata.metrics
    final_loss = full.metadata.metrics["scenario"]["time_loss_s"]
    limit = round(final_loss / 4, 1)
    assert limit > 0

    stopped = _run(tmp_path / "stopped", {"time_loss_s": limit})
    s = stopped.metadata.metrics["stopped"]
    assert s["kpi"] == "time_loss_s" and s["limit"] == limit and s["value"] > limit
    assert stopped.metadata.metrics["scenario"]["time_loss_s"] == s["value"]
    assert s["sim_time_s"] < 40.0

    # Partial logs kept: traces, learner decisions and progress, aligned with each other.
    episode_dir = stopped.trace_path.parent
    traces = stopped.trace_path.read_text(encoding="utf-8").splitlines()
    learner = read_learner(episode_dir / LEARNER_FILE)
    assert 0 < len(traces) == len(learner) == stopped.metadata.n_decisions < full.metadata.n_decisions
    assert "STOPPED" in (episode_dir / "progress.log").read_text(encoding="utf-8")
    saved = json.loads((episode_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["stopped"] == s

    # The rule only ends the episode: until then it is the same episode, record by record (outcomes apart:
    # those of the last decisions are resolved at the stop instead of after their horizon).
    full_traces = full.trace_path.read_text(encoding="utf-8").splitlines()
    for a, b in zip(traces, full_traces):
        ra, rb = json.loads(a), json.loads(b)
        ra.pop("outcome"), rb.pop("outcome")
        assert ra == rb

    # A stopped episode can be replayed (sumo-gui, CARLA): the replay stops at the same instant.
    out = replay(episode_dir, tmp_path / "replayed", speed=0, progress=lambda *_: None)
    assert out.check["identical"], out.check
    assert out.result.metadata.metrics["stopped"] == s


@pytest.mark.sumo
def test_limit_never_reached_changes_nothing(tmp_path):
    plain = _run(tmp_path / "plain", duration=20.0)
    loose = _run(tmp_path / "loose", {"time_loss_s": 1e9}, duration=20.0)
    assert "stopped" not in loose.metadata.metrics
    assert plain.trace_path.read_bytes() == loose.trace_path.read_bytes()
    assert (plain.trace_path.parent / LEARNER_FILE).read_bytes() == (loose.trace_path.parent / LEARNER_FILE).read_bytes()


def test_only_kpis_that_never_decrease():
    config = load_config("unsignalized_intersection")
    scenario = create_scenario(config, 7, (), random_edge_cases=False)
    with pytest.raises(ValueError, match="may decrease"):
        Episode(scenario, "unused", stop_at={"mean_delay_s": 10.0})


def _expert(per_episode, scenario="unsignalized_intersection"):
    return {"scenarios": {scenario: {"per_episode": per_episode}}}


def test_stop_limits_from_the_experts():
    expert = _expert({"unsignalized_intersection_seed21000": {"time_loss_s": 300.0},
                      "unsignalized_intersection_seed21001": {"time_loss_s": 0.0},
                      "unsignalized_intersection_seed21002": {"time_loss_s": None}})
    messages = []
    limits = stop_limits(expert, 5, "time_loss_s", messages.append)
    assert limits == {"unsignalized_intersection_seed21000": {"time_loss_s": 1500.0}}
    assert sum("no limit" in m for m in messages) == 2
    # a higher-is-better KPI never stops an episode
    assert stop_limits(_expert({"x": {"mean_speed_ms": 25.0}}, "lane_merge"), 5, "mean_speed_ms",
                       lambda _: None) == {}


def test_evaluate_checks_the_rule_before_running(tmp_path):
    cfg = load_training_config(CONFIG_DIR / "training_phi3_v3.yaml")
    episodes = EpisodeSet(seed_start=21000, nominal=1, random=0)
    only = ["unsignalized_intersection"]
    with pytest.raises(ValueError, match="experts as the first model"):
        evaluate(cfg, {"v3": "models/x"}, episodes, tmp_path, only=only, stop_factor=5)
    with pytest.raises(ValueError, match="> 1"):
        evaluate(cfg, {"expert": None}, episodes, tmp_path, only=only, stop_factor=1)
    with pytest.raises(ValueError, match="may decrease"):
        evaluate(cfg, {"expert": None}, episodes, tmp_path, only=only, stop_factor=5, stop_kpi="mean_delay_s")

    # the cached model episodes of an --out must have been run with the same rule
    (tmp_path / STOP_RULE_FILE).write_text(json.dumps({"factor": 5, "kpi": "time_loss_s"}), encoding="utf-8")
    models = {"expert": None, "v3": "models/x"}
    with pytest.raises(ValueError, match="was run with stop rule"):
        evaluate(cfg, models, episodes, tmp_path, only=only, stop_factor=10)
    with pytest.raises(ValueError, match="was run with stop rule"):
        evaluate(cfg, models, episodes, tmp_path, only=only)
    other = tmp_path / "other"
    (other / "v3" / "rollouts").mkdir(parents=True)
    with pytest.raises(ValueError, match="without the stop rule"):
        evaluate(cfg, models, episodes, other, only=only, stop_factor=5)


def test_report_marks_the_stopped_episodes():
    stopped = {"kpi": "time_loss_s", "limit": 1500.0, "value": 1500.4, "sim_time_s": 98.5, "step": 985}
    per = {"unsignalized_intersection_seed21000": {"edge_cases": [], "agent_collisions": 0, "task_failures": 3,
                                                   "time_loss_s": 1500.4, "stopped": stopped},
           "unsignalized_intersection_seed21001": {"edge_cases": ["simultaneous_arrival"], "agent_collisions": 0,
                                                   "task_failures": 0, "time_loss_s": 200.0}}
    scen = {"kpi": {"time_loss_s": 850.2}, "kpi_median": {"time_loss_s": 850.2}, "agent_collisions": 0,
            "task_failures": 3, "agreement": 0.8, "per_episode": per}
    summary = {"episodes": {"seed_start": 21000, "nominal": 1, "random": 0, "isolated": ["simultaneous_arrival"]},
               "scenarios": ["unsignalized_intersection"], "results": {"v3": {"scenarios":
                                                                             {"unsignalized_intersection": scen}}},
               "paired": [], "stop_rule": {"factor": 5, "kpi": "time_loss_s", "limits": {}}}
    text = report(summary)
    assert "Stop rule: a model episode stops when time_loss_s exceeds 5 x" in text
    assert "Only its time_loss_s is a lower bound" in text
    assert "- v3, unsignalized_intersection_seed21000: time_loss_s 1500.4 > 1500.0 at 98.5 s simulated" in text
    assert "| unsignalized_intersection_seed21000 | - | v3 | 0 | 3 | >= 1500.40 |" in text
    assert "| unsignalized_intersection_seed21001 | simultaneous_arrival | v3 | 0 | 0 | 200.00 |" in text
