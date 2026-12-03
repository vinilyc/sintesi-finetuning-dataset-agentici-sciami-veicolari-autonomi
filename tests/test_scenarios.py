"""Integration tests: every scenario runs end-to-end in SUMO and yields valid, consistent traces."""

import json

import pytest

from src.agents.schema import DecisionStep, EpisodeMetadata, Maneuver
from src.simulation.runner import EpisodeRunner
from src.simulation.scenarios import SCENARIOS, create_scenario, load_config

pytestmark = pytest.mark.sumo

SPEED_TOLERANCE = 0.5  # [m/s]


def _run(name, tmp_path, seed=7, duration=90.0, all_edge_cases=True):
    config = load_config(name)
    config.simulation.duration = duration
    forced = tuple(config.edge_cases) if all_edge_cases else ()
    scenario = create_scenario(config, seed, forced)
    return scenario, EpisodeRunner(scenario, tmp_path).run()


def _records(result):
    with open(result.trace_path, encoding="utf-8") as f:
        return [DecisionStep.model_validate_json(line) for line in f]


@pytest.fixture(scope="module", params=sorted(SCENARIOS))
def episode(request, tmp_path_factory):
    scenario, result = _run(request.param, tmp_path_factory.mktemp(request.param))
    return scenario, result, _records(result)


def test_configs_cover_the_registry():
    for name in SCENARIOS:
        assert load_config(name).name == name


def test_episode_produces_valid_traces(episode):
    scenario, result, records = episode
    meta = EpisodeMetadata.model_validate(json.loads(result.metadata_path.read_text(encoding="utf-8")))
    assert records and meta.n_decisions == len(records)
    assert meta.variant["edge_cases"] == sorted(scenario.config.edge_cases)
    assert all(scenario.is_agent(r.agent.id) for r in records)
    assert all(r.outcome is not None for r in records)


def test_agents_do_not_collide(episode):
    _, result, records = episode
    assert result.metadata.metrics["collisions_involving_agents"] == 0
    assert not any(r.outcome.collided for r in records)


def test_longitudinal_semantics_are_consistent(episode):
    """'decelerate' never targets a higher speed, 'accelerate' never a lower one."""
    _, _, records = episode
    for r in records:
        v, target = r.perception.ego.speed, r.action.target_speed
        if r.action.maneuver in (Maneuver.DECELERATE, Maneuver.OPEN_GAP, Maneuver.EMERGENCY_BRAKE):
            assert target <= v + SPEED_TOLERANCE, (r.agent.id, r.time, r.action)
        if r.action.maneuver == Maneuver.ACCELERATE:
            assert target >= v - SPEED_TOLERANCE, (r.agent.id, r.time, r.action)


def test_agents_communicate(episode):
    _, result, records = episode
    assert result.metadata.metrics["messages"]["delivered"] > 0
    assert any(r.perception.inbox for r in records)


def test_maneuvers_are_diverse(episode):
    _, _, records = episode
    assert len({r.action.maneuver for r in records}) >= 3


def test_same_seed_reproduces_the_episode(tmp_path):
    _, a = _run("lane_merge", tmp_path / "a", seed=3, duration=30.0, all_edge_cases=False)
    _, b = _run("lane_merge", tmp_path / "b", seed=3, duration=30.0, all_edge_cases=False)
    key = lambda r: (r.time, r.agent.id, r.action.maneuver, r.action.target_speed)  # noqa: E731
    assert [key(r) for r in _records(a)] == [key(r) for r in _records(b)]


def test_scenario_specific_metrics(episode):
    scenario, result, _ = episode
    metrics = result.metadata.metrics["scenario"]
    if scenario.name == "lane_merge":
        assert metrics["merges_completed"] > 0
    elif scenario.name == "unsignalized_intersection":
        assert metrics["throughput"] > 0
    else:
        assert metrics["cut_in_performed"] and metrics["joined_at_s"] is not None
        assert any(e["event"] == "hard_brake" for e in result.metadata.metrics["events"])


def test_lane_merge_runs_until_every_ramp_vehicle_has_merged(tmp_path):
    """Ramp traffic arrives for 90 s: a 90 s episode leaves some vehicles on the ramp, the episode run
    ``until_finished`` (cap 180 s) ends once all of them have merged, before the cap."""
    config = load_config("lane_merge")
    config.simulation.duration = 180.0
    result = EpisodeRunner(create_scenario(config, 9001, ("dense_traffic",)), tmp_path, until_finished=True).run()
    metrics, sim_time = result.metadata.metrics["scenario"], result.metadata.metrics["sim_time_s"]
    assert metrics["merges_pending"] == 0 and metrics["merges_failed"] == 0
    assert metrics["merge_completion_rate"] == 1.0 and metrics["merges_completed"] == metrics["ramp_vehicles"]
    assert 90.0 < sim_time < 180.0


def test_scenario_reports_the_kpis_and_task_failures_of_the_benchmark(episode):
    """The gate and the final evaluation read these metrics: every scenario must report them."""
    from src.training.evaluation import KPIS, TASK_FAILURES

    scenario, result, _ = episode
    metrics = result.metadata.metrics["scenario"]
    for key in (*KPIS[scenario.name], *TASK_FAILURES[scenario.name]):
        assert key in metrics, key
    for key in TASK_FAILURES[scenario.name]:
        assert isinstance(metrics[key], int) and metrics[key] >= 0
    if scenario.name == "adaptive_convoy":
        assert metrics["join_failed"] == 0  # joined_at_s is set (test_scenario_specific_metrics)


def test_intersection_runs_until_the_network_is_empty(tmp_path):
    """Traffic arrives for 90 s: with a 180 s cap the episode ends once every vehicle has left the junction,
    so the time loss and the delays count all of them and no agent is left unfinished."""
    config = load_config("unsignalized_intersection")
    config.simulation.duration = 180.0
    result = EpisodeRunner(create_scenario(config, 9200, ()), tmp_path, until_finished=True).run()
    m = result.metadata.metrics
    assert 90.0 < m["sim_time_s"] < 180.0
    assert m["vehicles_departed"] == m["vehicles_arrived"]
    assert m["scenario"]["agents_unfinished"] == 0 and m["scenario"]["agents_teleported"] == 0
    assert m["scenario"]["throughput"] == m["vehicles_arrived"] and m["scenario"]["time_loss_s"] > 0


def test_joiner_keeps_its_acceptance_over_a_stale_leader_state(tmp_path):
    """Benchmark seed 9320 (join_request): the freshest leader state the joiner held predated its acceptance and
    lacked it, and the expert crashed looking itself up in that member list."""
    from src.dataset.generation import EpisodeSpec

    spec = EpisodeSpec("adaptive_convoy", 9320, "random")
    config = load_config(spec.scenario)
    config.simulation.duration = 120.0
    scenario = create_scenario(config, spec.seed, spec.forced, spec.random_edge_cases)
    assert "join_request" in scenario.variant["edge_cases"]
    metrics = EpisodeRunner(scenario, tmp_path, until_finished=True).run().metadata.metrics["scenario"]
    assert metrics["joined_at_s"] is not None and metrics["join_failed"] == 0
