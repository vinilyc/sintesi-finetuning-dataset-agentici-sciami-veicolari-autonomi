"""Closed-loop self-improvement of the decision model (DAgger with a simulation verifier).

Round 0 is the model fine-tuned on the Phase 2 dataset.  Every round r >= 1:

1. **rollout**: the incumbent model drives the agents in new episodes (unseen
   seeds); the edge cases are drawn by failure rate (curriculum);
2. **verification and selection**: every visited state carries the expert label
   (computed on the state the *model* produced) and the simulated outcome.  Kept:
   the states where the model disagreed or needed an intervention, the states
   preceding an agent collision (repeated), a small share of the agreeing ones;
3. **fine-tuning**: from the incumbent adapter, on the selected samples of all
   rounds so far (dataset aggregation) plus a replay of the original train split;
4. **gate**: the candidate replaces the incumbent only if its benchmark score
   improves and agent collisions do not increase.

The state of the loop is ``rounds.json`` in the loop root: an interrupted run resumes.
"""

from __future__ import annotations

import gc
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.dataset.formats import to_sample
from src.training.config import TrainingConfig
from src.training.controller import LearnedController
from src.training.data import read_jsonl, subsample, write_jsonl
from src.training.evaluation import (
    closed_loop_metrics,
    episode_paths,
    episode_rows,
    kpi_comparison,
    open_loop_metrics,
)
from src.training.inference import DecisionModel
from src.training.rollout import curriculum, run_rollouts
from src.training.sft import ADAPTER
from src.utils.config import PROJECT_ROOT

STATE_FILE = "rounds.json"
BENCHMARK_FILE = "benchmark.json"
SELECTED_FILE = "selected.jsonl"


# -- selection ---------------------------------------------------------------- #

def select(rollout_dir: Path, cfg: TrainingConfig, round_index: int, rng: random.Random) -> tuple[list[dict], dict]:
    """Training samples (expert labels) from the states visited by the model in the rollouts."""
    sel = cfg.loop.selection
    samples, counts = [], {"failure": 0, "disagree": 0, "agree": 0, "agree_skipped": 0}
    for path in episode_paths(rollout_dir):
        episode, rows = episode_rows(path, sel.speed_tolerance)
        crashes: dict[str, list[float]] = {}
        for c in episode.metadata.metrics["collision_events"]:
            for vid in (c["collider"], c["victim"]):
                crashes.setdefault(vid, []).append(c["time"])
        for record, step, agreement in rows:
            if step is None:
                continue
            failure = any(t - sel.failure_window <= record.time <= t for t in crashes.get(record.agent.id, []))
            if failure:
                kind, repeat = "failure", sel.failure_repeat
            elif not agreement["agrees"] or step.intervention is not None:
                kind, repeat = "disagree", 1
            elif rng.random() < sel.keep_agreeing:
                kind, repeat = "agree", 1
            else:
                counts["agree_skipped"] += 1
                continue
            counts[kind] += 1
            sample = to_sample(record, cfg.model.format, {"source": f"round_{round_index:02d}", "selection": kind,
                                                          "intervention": step.intervention})
            samples += [sample] * repeat
    return samples, counts


# -- benchmark ---------------------------------------------------------------- #

def benchmark(cfg: TrainingConfig, adapter: Path | None, out_dir: Path, progress=print,
              model: DecisionModel | None = None) -> dict[str, Any]:
    """Closed loop on the fixed benchmark episodes + open loop on a fixed subset of the test split.

    ``adapter=None`` runs the expert policies (baseline, closed loop only).
    """
    out_dir = Path(out_dir)
    cached = out_dir / BENCHMARK_FILE
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    b = cfg.benchmark
    if adapter is None:
        run_rollouts(b.specs(), out_dir / "rollouts", b.duration, None, "expert", progress)
        result = {"model": "expert", "closed_loop": _expert_closed_loop(out_dir / "rollouts")}
    else:
        own = model is None
        model = model or DecisionModel(cfg.model.base, adapter, cfg.inference)
        controller = LearnedController(model.complete, cfg.model.format, cfg.inference.shield)
        run_rollouts(b.specs(), out_dir / "rollouts", b.duration, controller, str(adapter), progress)
        test = PROJECT_ROOT / cfg.sft.data / cfg.model.format / "test.jsonl"
        samples = subsample(read_jsonl(test), b.open_loop_samples, seed=0)
        answers = model.complete([s["messages"][:2] for s in samples])
        result = {"model": str(adapter), "closed_loop": closed_loop_metrics(out_dir / "rollouts"),
                  "open_loop": open_loop_metrics(samples, answers)}
        if own:
            model.close()
    cached.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _expert_closed_loop(rollout_dir: Path) -> dict[str, Any]:
    """KPIs and safety of the experts on the benchmark episodes (agreement metrics do not apply)."""
    m = closed_loop_metrics(rollout_dir)
    return {"overall": {k: m["overall"][k] for k in ("episodes", "decisions", "agent_collisions", "teleports")},
            "scenarios": {name: {k: s[k] for k in ("episodes", "decisions", "agent_collisions", "teleports", "kpi")}
                          for name, s in m["scenarios"].items()}}


def gate(candidate: dict[str, Any], incumbent: dict[str, Any], cfg: TrainingConfig) -> tuple[bool, str]:
    c, i = candidate["closed_loop"]["overall"], incumbent["closed_loop"]["overall"]
    g = cfg.loop.gate
    if c["agent_collisions"] > i["agent_collisions"] + g.max_collision_increase:
        return False, f"agent collisions {c['agent_collisions']} > {i['agent_collisions']}"
    if c["score"] is None or c["score"] <= i["score"] + g.min_score_gain:
        return False, f"score {c['score']} does not improve on {i['score']}"
    return True, f"score {i['score']} -> {c['score']}, agent collisions {i['agent_collisions']} -> {c['agent_collisions']}"


# -- loop --------------------------------------------------------------------- #

def _load_state(root: Path) -> dict[str, Any]:
    path = root / STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"rounds": []}


def _save_state(root: Path, state: dict[str, Any]) -> None:
    (root / STATE_FILE).write_text(json.dumps(state, indent=2), encoding="utf-8")


def _finetune(cfg: TrainingConfig, samples_path: Path, init_adapter: Path, out_dir: Path, config_path: Path) -> None:
    """Fine-tuning in a child process: the GPU memory of inference and training never coexists."""
    f = cfg.loop.finetune
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "train_sft.py"), "--config", str(config_path),
           "--samples", str(samples_path), "--init-adapter", str(init_adapter), "--out", str(out_dir),
           "--epochs", str(f.epochs), "--lr", str(f.learning_rate)]
    with open(out_dir / "train.log", "w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)


def run(cfg: TrainingConfig, config_path: Path, progress=print) -> dict[str, Any]:
    root = PROJECT_ROOT / cfg.loop.root
    root.mkdir(parents=True, exist_ok=True)
    state = _load_state(root)
    if not state["rounds"]:
        adapter = PROJECT_ROOT / cfg.sft.out / ADAPTER
        if not adapter.exists():
            raise FileNotFoundError(f"round 0 adapter not found: {adapter} (run scripts/train_sft.py first)")
        expert = benchmark(cfg, None, root / "expert", progress)
        result = benchmark(cfg, adapter, root / "round_00", progress)
        state = {"expert": _summary(expert), "incumbent": 0, "rounds": [
            {"round": 0, "adapter": str(adapter), "benchmark": _summary(result), "promoted": True,
             "reason": "fine-tuned on the Phase 2 dataset"}]}
        _save_state(root, state)
        progress(f"round 0: score {state['rounds'][0]['benchmark']['score']}")

    expert = json.loads((root / "expert" / BENCHMARK_FILE).read_text(encoding="utf-8"))
    for r in range(len(state["rounds"]), cfg.loop.rounds + 1):
        rdir = root / f"round_{r:02d}"
        rdir.mkdir(exist_ok=True)
        incumbent = state["rounds"][state["incumbent"]]
        inc_dir = root / f"round_{state['incumbent']:02d}"
        inc_bench = json.loads((inc_dir / BENCHMARK_FILE).read_text(encoding="utf-8"))
        rng = random.Random(f"loop:{r}")

        # 1. rollouts of the incumbent, curriculum from its latest failure rates
        failure_rates = inc_bench["closed_loop"]["failure_rates"]
        previous = root / f"round_{r - 1:02d}" / "rollouts"
        if r > 1 and previous.exists() and any(previous.glob("*/*/learner.jsonl")):
            failure_rates = closed_loop_metrics(previous)["failure_rates"]
        ro = cfg.loop.rollout
        specs = curriculum(list(cfg.benchmark.scenarios), ro.episodes_per_scenario, ro.seed_start + 100 * r,
                           ro.nominal_share, failure_rates, rng)
        model = DecisionModel(cfg.model.base, Path(incumbent["adapter"]), cfg.inference)
        controller = LearnedController(model.complete, cfg.model.format, cfg.inference.shield)
        run_rollouts(specs, rdir / "rollouts", ro.duration, controller, incumbent["adapter"], progress)
        model.close()
        del model, controller
        gc.collect()

        # 2. selection + aggregation with the previous rounds and replay of the original data
        selected, counts = select(rdir / "rollouts", cfg, r, rng)
        write_jsonl(rdir / SELECTED_FILE, selected)
        aggregated = [s for k in range(1, r + 1) for s in read_jsonl(root / f"round_{k:02d}" / SELECTED_FILE)]
        train = PROJECT_ROOT / cfg.sft.data / cfg.model.format / "train.jsonl"
        replay = subsample(read_jsonl(train), cfg.loop.finetune.replay_samples, seed=r)
        dataset = subsample(aggregated + replay, None, seed=r)
        write_jsonl(rdir / "train.jsonl", dataset)
        progress(f"round {r}: selected {counts}, training on {len(dataset)} samples "
                 f"({len(aggregated)} aggregated + {len(replay)} replay)")

        # 3. fine-tuning from the incumbent, 4. benchmark and gate
        _finetune(cfg, rdir / "train.jsonl", Path(incumbent["adapter"]), rdir, config_path)
        result = benchmark(cfg, rdir / ADAPTER, rdir, progress)
        promoted, reason = gate(result, inc_bench, cfg)
        state["rounds"].append({"round": r, "adapter": str(rdir / ADAPTER), "parent": state["incumbent"],
                                "selected": counts, "train_samples": len(dataset),
                                "benchmark": _summary(result), "promoted": promoted, "reason": reason})
        if promoted:
            state["incumbent"] = r
        _save_state(root, state)
        progress(f"round {r}: {'promoted' if promoted else 'rejected'} ({reason})")

    final = json.loads((root / f"round_{state['incumbent']:02d}" / BENCHMARK_FILE).read_text(encoding="utf-8"))
    state["kpi_vs_expert"] = kpi_comparison(final["closed_loop"], expert["closed_loop"])
    _save_state(root, state)
    return state


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    out = dict(result["closed_loop"]["overall"])
    if "open_loop" in result:
        out["open_loop"] = result["open_loop"]["overall"]
    return out
