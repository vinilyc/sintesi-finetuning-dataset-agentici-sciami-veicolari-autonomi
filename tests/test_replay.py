"""Replay of a recorded episode: the recorded model actions give back the same episode without the model."""

from __future__ import annotations

import itertools
import json

import pytest

from src.simulation.runner import EpisodeRunner
from src.simulation.scenarios import create_scenario, load_config
from src.training.controller import LEARNER_FILE, LearnedController, LearnerStep, ReplayDivergence, read_learner
from src.training.replay import Recording, compare, replay

# A "model" whose answers mix valid decisions, an invalid one (expert fallback) and non-braking ones
# (shield in critical situations): every path of the controller ends up in the recording.
ANSWERS = [
    {"maneuver": "decelerate", "target_speed": 8.0, "messages": []},
    "not an answer",
    {"maneuver": "maintain_speed", "target_speed": None, "messages": []},
    {"maneuver": "accelerate", "target_speed": 22.0, "messages": []},
]


def _fake_model():
    answers = itertools.cycle(json.dumps(a) if isinstance(a, dict) else a for a in ANSWERS)
    return lambda conversations: [next(answers) for _ in conversations]


def _record(tmp_path, edge_cases=("dense_traffic",)):
    config = load_config("lane_merge")
    config.simulation.duration = 20.0
    scenario = create_scenario(config, 9001, edge_cases, random_edge_cases=False)
    controller = LearnedController(_fake_model(), shield=True)
    return EpisodeRunner(scenario, tmp_path / "recorded", controller=controller, until_finished=True).run()


@pytest.mark.sumo
def test_replay_reproduces_the_model_episode(tmp_path):
    recorded = _record(tmp_path)
    steps = read_learner(recorded.trace_path.parent / LEARNER_FILE)
    assert {s.executed for s in steps} == {"learner", "expert"}
    assert {s.intervention for s in steps} >= {None, "invalid"}

    out = replay(recorded.trace_path.parent, tmp_path / "replayed", speed=0, progress=lambda *_: None)
    assert out.check["identical"] and out.check["reasoning_text_equal"], out.check
    replayed_dir = out.result.trace_path.parent
    assert recorded.trace_path.read_text(encoding="utf-8") == out.result.trace_path.read_text(encoding="utf-8")
    assert (recorded.trace_path.parent / LEARNER_FILE).read_text(encoding="utf-8") == \
        (replayed_dir / LEARNER_FILE).read_text(encoding="utf-8")


@pytest.mark.sumo
def test_replay_refuses_to_overwrite_and_detects_divergence(tmp_path):
    recorded = _record(tmp_path)
    episode_dir = recorded.trace_path.parent
    with pytest.raises(ValueError, match="overwrite"):
        replay(episode_dir, tmp_path / "recorded", speed=0, progress=lambda *_: None)

    learner = episode_dir / LEARNER_FILE
    steps = read_learner(learner)
    steps[5] = LearnerStep(**{**steps[5].model_dump(), "agent_id": "ag_nobody"})
    learner.write_text("".join(s.model_dump_json() + "\n" for s in steps), encoding="utf-8")
    with pytest.raises(ReplayDivergence, match="decision 5"):
        replay(episode_dir, tmp_path / "replayed", speed=0, progress=lambda *_: None)


@pytest.mark.sumo
def test_compare_finds_the_first_different_decision(tmp_path):
    recorded = _record(tmp_path)
    a = recorded.trace_path.parent
    b = tmp_path / "copy"
    b.mkdir()
    (b / "metadata.json").write_text((a / "metadata.json").read_text(encoding="utf-8"), encoding="utf-8")
    lines = recorded.trace_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[3])
    record["action"]["maneuver"] = "stop"
    lines[3] = json.dumps(record)
    (b / "traces.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    check = compare(a, b)
    assert not check["identical"] and check["first_difference"] == 3 and check["metrics_equal"]


@pytest.mark.sumo
def test_recording_gives_back_the_variant(tmp_path):
    recorded = _record(tmp_path, edge_cases=())
    rec = Recording.load(recorded.trace_path.parent)
    assert rec.driver == "model"
    assert rec.scenario().variant == recorded.metadata.variant.copy()


@pytest.mark.parametrize("edge_cases", [(), ("speed_limit_drop",), ("join_request",)])
def test_convoy_recording_gives_back_its_variant(edge_cases):
    """The convoy variant holds tuples (speed schedule) that the JSON metadata turns into lists: still the same."""
    config = load_config("adaptive_convoy")
    scenario = create_scenario(config, 20000, edge_cases, random_edge_cases=False)
    metadata = {"episode_id": "e", "seed": 20000, "config": json.loads(config.model_dump_json()),
                "variant": json.loads(json.dumps(scenario.variant))}
    rec = Recording(None, metadata, None)
    assert json.loads(json.dumps(rec.scenario().variant)) == metadata["variant"]
