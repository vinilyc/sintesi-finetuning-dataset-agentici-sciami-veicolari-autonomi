"""Parallel closed-loop rollouts: an episode does not depend on how many run alongside it."""

from __future__ import annotations

import pytest

from src.dataset.generation import EpisodeSpec
from src.training.rollout import ROLLOUT_FILE, run_rollouts

pytestmark = pytest.mark.sumo

SPECS = [EpisodeSpec("lane_merge", 7, "nominal"), EpisodeSpec("unsignalized_intersection", 7, "nominal"),
         EpisodeSpec("adaptive_convoy", 7, "isolated", ("cut_in",))]


def _traces(root, spec):
    return (root / spec.scenario / spec.episode_id / "traces.jsonl").read_bytes()


def test_parallel_rollouts_equal_sequential_and_resume(tmp_path):
    serial = run_rollouts(SPECS, tmp_path / "serial", 20.0, workers=1, progress=lambda _: None)
    parallel = run_rollouts(SPECS, tmp_path / "parallel", 20.0, workers=3, progress=lambda _: None)
    assert [e["episode_id"] for e in parallel] == [s.episode_id for s in SPECS]  # plan order, not completion
    for spec, a, b in zip(SPECS, serial, parallel):
        assert a["n_decisions"] == b["n_decisions"] > 0
        assert _traces(tmp_path / "serial", spec) == _traces(tmp_path / "parallel", spec)

    # Resumable: a removed episode is the only one run again.
    (tmp_path / "parallel" / SPECS[1].scenario / SPECS[1].episode_id / ROLLOUT_FILE).unlink()
    messages = []
    run_rollouts(SPECS, tmp_path / "parallel", 20.0, workers=3, progress=messages.append)
    assert len(messages) == 1 and SPECS[1].episode_id in messages[0]
