"""scripts/expert_share.py counts who executed each closed-loop decision and why."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "expert_share", Path(__file__).resolve().parents[1] / "scripts" / "expert_share.py")
es = importlib.util.module_from_spec(spec)
spec.loader.exec_module(es)

DONE = '<reasoning>x</reasoning>\n<decision>{"maneuver": "stop", "target_speed": 0.0, "messages": []}</decision>'


def _step(answer, executed="learner", intervention=None):
    return {"agent_id": "ag_N_0", "step": 5, "time": 0.5, "answer": answer, "decision": None if intervention == "invalid"
            else {"maneuver": "stop"}, "error": None, "executed": executed, "intervention": intervention}


def _episode(root: Path, scenario: str, episode: str, steps: list[dict], time_loss: float) -> None:
    folder = root / "rollouts" / scenario / episode
    folder.mkdir(parents=True)
    (folder / "learner.jsonl").write_text("".join(json.dumps(s) + "\n" for s in steps), encoding="utf-8")
    (folder / "metadata.json").write_text(json.dumps({"metrics": {"scenario": {"time_loss_s": time_loss}}}),
                                          encoding="utf-8")


def test_counts_by_executor_and_reason(tmp_path, monkeypatch):
    steps = [_step(DONE), _step(DONE), _step(DONE, "expert", "safety"),
             _step(None, "expert", "invalid"),  # prompt too long
             _step("<reasoning>loop loop loop", "expert", "invalid")]  # cut answer
    _episode(tmp_path / "v3", "unsignalized_intersection", "unsignalized_intersection_seed20000", steps, 126.6)
    out = tmp_path / "report" / "share"
    monkeypatch.setattr(sys, "argv", ["expert_share.py", "--run", f"v3={tmp_path / 'v3'}", "--out", str(out)])
    assert es.main() == 0
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    ep = data["episodes"][0]
    assert (ep["decisions"], ep["model"], ep["expert"]) == (5, 2, 3)
    assert (ep["shield"], ep["too_long"], ep["invalid"], ep["unclosed"]) == (1, 1, 1, 1)
    assert ep["kpi_value"] == 126.6
    total = data["totals"][0]
    assert total["episode"] == "1 episodes" and total["expert"] == 3
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "| v3 | unsignalized_intersection | 1 episodes | 5 | 40.00 % | 60.00 % | 1 / 1 / 1 | 1 | - |" in md


def test_stopped_episodes_scenario_filter_and_instruct_answers(tmp_path, monkeypatch):
    stopped = {"kpi": "time_loss_s", "limit": 1500.0, "value": 1500.4, "sim_time_s": 98.5, "step": 985}
    _episode(tmp_path / "m", "unsignalized_intersection", "unsignalized_intersection_seed21000", [_step(DONE)], 1500.4)
    meta = tmp_path / "m" / "rollouts" / "unsignalized_intersection" / "unsignalized_intersection_seed21000" / "metadata.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    data["metrics"]["stopped"] = stopped  # where the runner writes it
    meta.write_text(json.dumps(data), encoding="utf-8")
    bare = '{"maneuver": "stop", "target_speed": 0.0, "messages": []}'  # instruct format: no tags, not "unclosed"
    _episode(tmp_path / "m", "lane_merge", "lane_merge_seed21000", [_step(bare)], 30.0)
    out = tmp_path / "share"
    monkeypatch.setattr(sys, "argv", ["expert_share.py", "--run", f"m={tmp_path / 'm'}@unsignalized_intersection",
                                      "--run", f"lm={tmp_path / 'm'}@lane_merge", "--out", str(out)])
    assert es.main() == 0
    data = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    by_run = {e["run"]: e for e in data["episodes"]}
    assert set(by_run) == {"m", "lm"} and by_run["m"]["scenario"] == "unsignalized_intersection"
    assert by_run["m"]["stopped"] == stopped and by_run["lm"]["unclosed"] == 0
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "time_loss_s 1500.4 (stopped at 98.5 s: time_loss_s >= 1500.4)" in md
