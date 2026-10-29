"""Unit tests of the Phase 2 dataset pipeline: formats, curation, splits, quality metrics, plan."""

import json

import pytest

from src.agents.reasoning import ReasoningBuilder
from src.agents.schema import (
    Action,
    DecisionStep,
    EpisodeMetadata,
    Maneuver,
    Performative,
    Relation,
    RiskAssessment,
    Role,
    StepOutcome,
    Topic,
)
from src.dataset.curation import assign_splits, balance, reduce_redundancy, template
from src.dataset.formats import FORMATS, parse_answer, render_prompt, to_sample
from src.dataset.generation import Coverage, GenerationConfig, ScenarioPlan, plan_episodes
from src.dataset.io import Episode
from src.dataset.quality import QualityAccumulator, evaluate, normalized_entropy, outcome_agrees
from src.simulation.scenarios import create_scenario, load_config
from tests.conftest import descriptor, ego_state, message, neighbor, perception


def record(maneuver=Maneuver.MAINTAIN_SPEED, speed=20.0, target=20.0, out_speed=20.0, step=10, agent="ag_1",
           inbox=(), messages=(), note="Keep the current speed in lane.", lane_changed=False, episode="ep_seed00001",
           neighbors=()) -> DecisionStep:
    rb = ReasoningBuilder()
    rb.observe(f"I am driving at {speed:.1f} m/s.")
    rb.assess(RiskAssessment())
    rb.option(maneuver, target, 6.0, note=note)
    if maneuver != Maneuver.MAINTAIN_SPEED:
        rb.option(Maneuver.MAINTAIN_SPEED, speed, 5.0, note="Keep the current speed in lane.")
    reasoning = rb.decide()
    lane_change = {Maneuver.CHANGE_LANE_LEFT: 1, Maneuver.CHANGE_LANE_RIGHT: -1}.get(maneuver, 0)
    return DecisionStep(
        episode_id=episode, scenario="lane_merge", step=step, time=step / 10, agent=descriptor(agent, Role.MAINLINE),
        perception=perception(ego_state(speed=speed), neighbors=neighbors, inbox=inbox, now=step / 10),
        reasoning=reasoning, action=Action(maneuver=maneuver, target_speed=target, lane_change=lane_change,
                                           messages=list(messages)),
        outcome=StepOutcome(horizon=0.5, speed=out_speed, lane_changed=lane_changed),
    )


def episode_of(records, episode_id="ep_seed00001", edge_cases=()) -> Episode:
    meta = EpisodeMetadata(episode_id=episode_id, scenario="lane_merge", seed=1, created_at="now", sumo_version="x",
                           config={}, variant={"edge_cases": list(edge_cases)}, n_agents=1,
                           n_decisions=len(records), metrics={"collisions_involving_agents": 0, "teleports": 0})
    return Episode(path=None, metadata=meta, generation={"kind": "random"}, records=list(records),
                   n_lines=len(records))


# --------------------------------------------------------------------------- formats


@pytest.mark.parametrize("fmt", FORMATS)
def test_answer_round_trips_to_the_decision(fmt):
    request = message("ag_2", Performative.REQUEST, Topic.MERGE_GAP, {"gap": 12.0}, receiver="ag_1", msg_id="ag_2#4")
    reply = message("ag_1", Performative.ACCEPT, Topic.MERGE_GAP, {"plan": "open_gap"}, receiver="ag_2",
                    in_reply_to="ag_2#4", msg_id="ag_1#7")
    r = record(Maneuver.OPEN_GAP, speed=20.0, target=17.0, out_speed=19.0, inbox=[request], messages=[reply],
               note="Open a gap for ag_2.")
    sample = to_sample(r, fmt, {"split": "train"})
    assert [m["role"] for m in sample["messages"]] == ["system", "user", "assistant"]
    steps, decision = parse_answer(sample["messages"][2]["content"])
    assert decision["maneuver"] == "open_gap" and decision["target_speed"] == 17.0
    assert decision["messages"] == [{"to": "ag_2", "performative": "accept", "topic": "merge_gap",
                                     "in_reply_to": "ag_2#4", "content": {"plan": "open_gap"}}]
    if fmt == "cot":
        assert [k for k, _ in steps] == [s.kind.value for s in r.reasoning.steps]
    assert sample["meta"]["split"] == "train" and sample["meta"]["n_messages_in"] == 1


def test_prompt_contains_only_decision_time_knowledge():
    r = record(Maneuver.ACCELERATE, speed=15.0, target=20.0, out_speed=16.0,
               neighbors=[neighbor("ag_9", Relation.LEFT_LEAD, -2.5, 20.0)])
    prompt = render_prompt(r)
    assert "utility" not in prompt.lower() and "outcome" not in prompt.lower()
    assert "accelerate" not in prompt.split("Sensors:")[1]  # the decision never leaks into the observation
    assert "alongside (overlap 2.5 m)" in prompt


def test_malformed_answers_are_rejected():
    for text in ("not json", '{"maneuver": "fly"}', "<decision>[1, 2]</decision>"):
        with pytest.raises(ValueError):
            parse_answer(text)


# --------------------------------------------------------------------------- curation


def test_redundancy_reduction_keeps_changes_and_one_every_n():
    records = [record(step=s) for s in range(0, 100, 5)]  # 20 identical decisions
    records.insert(10, record(Maneuver.DECELERATE, speed=20.0, target=15.0, out_speed=19.0, step=47,
                              note="Above the desired speed: slow down."))
    kept = reduce_redundancy(records, keep_every=6)
    steps = [r.step for r in kept]
    assert 47 in steps                        # change of decision
    assert steps[0] == 0 and 50 in steps      # start of each run
    assert len(kept) < len(records) / 2
    assert reduce_redundancy(records, keep_every=1) == records


def test_salient_records_are_never_dropped():
    warn = message("ag_2", Performative.WARN, Topic.HAZARD, {"reason": "emergency_brake"})
    records = [record(step=s, inbox=[warn]) for s in range(0, 60, 5)]
    assert len(reduce_redundancy(records, keep_every=6)) == len(records)


def test_template_masks_ids_and_numbers():
    assert template("Gap to ag_main_3 (12.5 m) is ok, msg ag_main_3#12") == "Gap to <id> (<n> m) is ok, msg <msg>"


def test_splits_are_by_episode_deterministic_and_stratified():
    episodes = [{"episode_id": f"s_seed{i:05d}", "scenario": "s", "kind": "isolated", "forced": [f"e{i % 2}"]}
                for i in range(20)]
    a = assign_splits(episodes, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=1)
    assert a == assign_splits(list(reversed(episodes)), {"train": 0.8, "val": 0.1, "test": 0.1}, seed=1)
    assert set(a) == {e["episode_id"] for e in episodes}
    for stratum in ("e0", "e1"):
        splits = [a[e["episode_id"]] for e in episodes if e["forced"] == [stratum]]
        assert splits.count("train") == 8 and splits.count("val") == 1 and splits.count("test") == 1
    assert a != assign_splits(episodes, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=2)


def test_balance_caps_majority_classes_only():
    items = ["a"] * 50 + ["b"] * 5
    out = balance(items, key=lambda x: x, max_per_class=10, seed=0)
    assert out.count("a") == 10 and out.count("b") == 5
    assert out == balance(items, key=lambda x: x, max_per_class=10, seed=0)


# --------------------------------------------------------------------------- quality


@pytest.mark.parametrize("maneuver,speed,target,out,expected", [
    (Maneuver.ACCELERATE, 10.0, 14.0, 11.0, True),
    (Maneuver.ACCELERATE, 10.0, 14.0, 9.5, False),
    (Maneuver.DECELERATE, 10.0, 6.0, 9.0, True),
    (Maneuver.DECELERATE, 10.0, 6.0, 10.5, False),
    (Maneuver.MAINTAIN_SPEED, 10.0, 10.0, 10.4, True),
    (Maneuver.MAINTAIN_SPEED, 10.0, 10.0, 12.0, False),
])
def test_outcome_agreement(maneuver, speed, target, out, expected):
    assert outcome_agrees(record(maneuver, speed=speed, target=target, out_speed=out)) is expected


def test_lane_change_agreement_uses_the_observed_lane_change():
    assert outcome_agrees(record(Maneuver.CHANGE_LANE_LEFT, lane_changed=True)) is True
    assert outcome_agrees(record(Maneuver.CHANGE_LANE_LEFT, lane_changed=False)) is False


def test_accumulator_detects_protocol_and_outcome_violations():
    request = message("ag_2", Performative.REQUEST, Topic.MERGE_GAP, receiver="ag_1", msg_id="ag_2#1")
    good_reply = message("ag_1", Performative.ACCEPT, Topic.MERGE_GAP, receiver="ag_2", in_reply_to="ag_2#1",
                         msg_id="ag_1#1")
    bad_reply = message("ag_1", Performative.REJECT, Topic.MERGE_GAP, receiver="ag_2", in_reply_to="ag_9#9",
                        msg_id="ag_1#2")
    records = [
        record(agent="ag_2", step=5, messages=[request]),
        record(step=10, messages=[good_reply]),
        record(step=15, messages=[bad_reply]),
        record(Maneuver.ACCELERATE, speed=10.0, target=14.0, out_speed=9.0, step=20),
    ]
    acc = QualityAccumulator({"lane_merge": ["maintain_speed", "accelerate", "stop"]}, {"lane_merge": ["x", "y"]})
    acc.add(episode_of(records, edge_cases=["x"]))
    m = acc.metrics()["per_scenario"]["lane_merge"]
    assert m["consistency"]["protocol_reply_validity_rate"] == 0.5
    assert m["consistency"]["outcome_agreement_by_maneuver"]["accelerate"] == 0.0
    assert m["completeness"]["maneuver_coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["completeness"]["missing_maneuvers"] == ["stop"]
    assert m["completeness"]["edge_case_coverage_min"] == 0


def test_evaluate_expands_wildcards_and_fails_missing_metrics():
    metrics = {"a": {"x": {"rate": 0.9}, "y": {"rate": 1.0}}, "n": 3}
    results = evaluate(metrics, {"a.*.rate": {"min": 0.95}, "n": {"max": 2}, "missing.metric": {"min": 0}})
    by_metric = {r["metric"]: r["passed"] for r in results}
    assert by_metric == {"a.x.rate": False, "a.y.rate": True, "n": False, "missing.metric": False}


def test_normalized_entropy():
    assert normalized_entropy({"a": 5, "b": 5}) == 1.0
    assert normalized_entropy({"a": 9, "b": 1}) < 0.5
    assert normalized_entropy({"a": 3}) == 0.0


# --------------------------------------------------------------------------- generation plan


def test_plan_guarantees_nominal_and_isolated_coverage():
    config = GenerationConfig(scenarios={"lane_merge": ScenarioPlan(episodes=20, seed_start=100)},
                              coverage=Coverage(nominal=3, isolated_per_edge_case=2))
    specs = plan_episodes(config)
    edge_cases = sorted(load_config("lane_merge").edge_cases)
    assert len(specs) == 20 and len({s.seed for s in specs}) == 20
    assert sum(s.kind == "nominal" for s in specs) == 3
    for e in edge_cases:
        assert sum(s.forced == (e,) for s in specs) == 2
    assert sum(s.kind == "random" for s in specs) == 20 - 3 - 2 * len(edge_cases)


def test_plan_rejects_too_few_episodes():
    config = GenerationConfig(scenarios={"lane_merge": ScenarioPlan(episodes=3, seed_start=0)},
                              coverage=Coverage(nominal=2, isolated_per_edge_case=1))
    with pytest.raises(ValueError):
        plan_episodes(config)


def test_nominal_mode_activates_only_forced_edge_cases():
    config = load_config("lane_merge")
    config.edge_cases = {k: 1.0 for k in config.edge_cases}  # would always fire in random mode
    assert create_scenario(config, 5, (), random_edge_cases=False).variant["edge_cases"] == []
    isolated = create_scenario(config, 5, ("comm_loss",), random_edge_cases=False)
    assert isolated.variant["edge_cases"] == ["comm_loss"]
    assert len(create_scenario(config, 5).variant["edge_cases"]) == len(config.edge_cases)


def test_samples_are_json_serialisable():
    json.dumps(to_sample(record(), "cot"))
