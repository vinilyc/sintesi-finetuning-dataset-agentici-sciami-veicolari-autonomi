"""End-to-end test of the dataset pipeline on a tiny plan: generate -> build -> quality metrics."""

import json

import pytest

from src.dataset.build import Balance, BuildConfig, Redundancy, build
from src.dataset.curation import SPLITS
from src.dataset.formats import FORMATS, parse_answer
from src.dataset.generation import Coverage, GenerationConfig, ScenarioPlan, generate
from src.dataset.io import iter_episodes
from src.dataset.quality import QualityAccumulator, processed_metrics

pytestmark = pytest.mark.sumo


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    config = GenerationConfig(
        workers=3, duration=25.0, coverage=Coverage(nominal=1, isolated_per_edge_case=0),
        scenarios={name: ScenarioPlan(episodes=4, seed_start=s) for name, s in
                   (("lane_merge", 10), ("unsignalized_intersection", 20), ("adaptive_convoy", 30))},
    )
    manifest = generate(config, root / "raw", progress=lambda *_: None)
    stats = build(BuildConfig(raw="raw", out="processed", splits="splits", split={"train": 1, "val": 1, "test": 1},
                              redundancy=Redundancy(keep_every=4), balance=Balance(max_per_class=50)),
                  root, progress=lambda *_: None)
    return root, config, manifest, stats


def test_generation_follows_the_plan(pipeline):
    root, config, manifest, _ = pipeline
    assert manifest["n_episodes"] == 12
    kinds = [e["kind"] for e in manifest["episodes"]]
    assert kinds.count("nominal") == 3
    assert all(e["edge_cases"] == [] for e in manifest["episodes"] if e["kind"] == "nominal")
    assert all(e["collisions_involving_agents"] == 0 for e in manifest["episodes"])
    # resuming does not regenerate anything
    again = generate(config, root / "raw", progress=lambda *_: None)
    assert [e["wall_time_s"] for e in again["episodes"]] == [e["wall_time_s"] for e in manifest["episodes"]]


def test_build_writes_aligned_formats_without_leakage(pipeline):
    root, _, _, stats = pipeline
    assignment = json.loads((root / "splits" / "episodes.json").read_text(encoding="utf-8"))["episodes"]
    assert set(assignment) and {v["split"] for v in assignment.values()} == set(SPLITS)
    ids = {}
    for fmt in FORMATS:
        for split in SPLITS:
            with open(root / "processed" / fmt / f"{split}.jsonl", encoding="utf-8") as f:
                samples = [json.loads(line) for line in f]
            ids[(fmt, split)] = [s["id"] for s in samples]
            for s in samples:
                assert assignment[s["meta"]["episode_id"]]["split"] == split
                assert parse_answer(s["messages"][2]["content"])[1]["maneuver"] == s["meta"]["maneuver"]
    for split in SPLITS:
        assert ids[("instruct", split)] == ids[("cot", split)]
    assert stats["totals"]["after_redundancy"] < stats["totals"]["raw_records"]


def test_quality_metrics_on_generated_data(pipeline):
    root, *_ = pipeline
    acc = QualityAccumulator()
    for ep in iter_episodes(root / "raw"):
        acc.add(ep)
    m = acc.metrics()["overall"]
    assert m["completeness"]["schema_valid_rate"] == 1.0
    assert m["consistency"]["best_option_rate"] == 1.0
    assert m["consistency"]["collision_free_rate"] == 1.0
    assert m["consistency"]["longitudinal_outcome_agreement_rate"] >= 0.95
    p = processed_metrics(root / "processed", "cot")
    assert p["leakage_episodes"] == 0 and p["answer_parse_rate"] == 1.0
