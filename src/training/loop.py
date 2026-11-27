"""Closed-loop self-improvement of the decision model (DAgger with a simulation verifier).

Round 0 is the model fine-tuned on the Phase 2 dataset.  Every round r >= 1:

1. **rollout**: the model of the previous round drives the agents in new episodes
   (unseen seeds); the edge cases are drawn by its failure rates on the benchmark
   (curriculum).  As in DAgger it is the latest model, even if the gate rejected it:
   the states where a rejected candidate goes wrong (e.g. stuck on the acceleration
   lane) are exactly the ones the next fine-tuning needs, and the incumbent rarely visits them;
2. **verification and selection**: every visited state carries the expert label
   (computed on the state the *model* produced) and the simulated outcome.  Optionally
   (``loop.counterfactual``) the contested states are evaluated in simulation and relabeled
   where an alternative decision is more fluid and not less safe (``counterfactual.py``).  Kept:
   the states where the model disagreed or needed an intervention, the relabeled ones, the states
   preceding an agent collision (repeated), a small share of the agreeing ones;
3. **fine-tuning**: from the incumbent adapter, on the selected samples of all
   rounds so far (dataset aggregation) plus a replay of the original train split;
4. **gate**: the candidate replaces the incumbent only if its benchmark score improves
   (``gate.criterion: time_loss``: its time loss drops significantly, episode by episode on
   the same seeds) and neither agent collisions nor task failures increase.

The state of the loop is ``rounds.json`` in the loop root: an interrupted run resumes.  In a round
directory ``dagger_rollouts`` holds the episodes of step 1 and ``rollouts`` the benchmark of the
candidate: the benchmark metrics are computed on the latter only.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.agents.schema import DecisionStep
from src.dataset.formats import to_sample
from src.training import counterfactual
from src.training.config import TrainingConfig
from src.training.data import read_jsonl, subsample, write_jsonl
from src.training.evaluation import (
    closed_loop_metrics,
    episode_paths,
    episode_rows,
    kpi_comparison,
    open_loop_metrics,
    paired_difference,
)
from src.training.inference import DecisionModel
from src.training.rollout import ModelController, curriculum, run_rollouts
from src.training.sft import ADAPTER
from src.utils.config import PROJECT_ROOT

STATE_FILE = "rounds.json"
BENCHMARK_FILE = "benchmark.json"
SELECTED_FILE = "selected.jsonl"
DAGGER_ROLLOUTS = "dagger_rollouts"  # episodes driven by the incumbent to collect states (step 1)


# -- selection ---------------------------------------------------------------- #

def select(rollout_dir: Path, cfg: TrainingConfig, round_index: int, rng: random.Random,
           relabels: dict[tuple[str, str, int], DecisionStep] | None = None) -> tuple[list[dict], dict]:
    """Training samples from the states visited by the model in the rollouts.

    The label is the expert's, or the counterfactual one where the simulation found a better
    decision (``relabels``, keyed by episode, agent and step).
    """
    sel = cfg.loop.selection
    relabels = relabels or {}
    samples, counts = [], {"failure": 0, "counterfactual": 0, "disagree": 0, "agree": 0, "agree_skipped": 0}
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
            relabeled = relabels.get((record.episode_id, record.agent.id, record.step))
            if failure:
                kind, repeat = "failure", sel.failure_repeat
            elif relabeled is not None:
                kind, repeat, record = "counterfactual", cfg.loop.counterfactual.repeat, relabeled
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
    workers = cfg.inference.workers
    if adapter is None:
        run_rollouts(b.specs(), out_dir / "rollouts", b.duration, None, "expert", progress, workers)
        result = {"model": "expert", "closed_loop": _expert_closed_loop(out_dir / "rollouts")}
    else:
        make_controller = ModelController(cfg.model.base, str(adapter), cfg.inference, cfg.model.format)
        run_rollouts(b.specs(), out_dir / "rollouts", b.duration, make_controller, str(adapter), progress, workers)
        own = model is None
        model = model or DecisionModel(cfg.model.base, adapter, cfg.inference)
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
    keys = ("episodes", "decisions", "agent_collisions", "teleports", "task_failures")
    return {"overall": {k: m["overall"][k] for k in keys},
            "scenarios": {name: {k: s[k] for k in (*keys, "kpi", "kpi_median", "per_episode")}
                          for name, s in m["scenarios"].items()}}


def gate(candidate: dict[str, Any], incumbent: dict[str, Any], cfg: TrainingConfig) -> tuple[bool, str]:
    c, i = candidate["closed_loop"]["overall"], incumbent["closed_loop"]["overall"]
    g = cfg.loop.gate
    if c["agent_collisions"] > i["agent_collisions"] + g.max_collision_increase:
        return False, f"agent collisions {c['agent_collisions']} > {i['agent_collisions']}"
    if c.get("task_failures", 0) > i.get("task_failures", 0) + g.max_task_failure_increase:
        return False, f"task failures {c['task_failures']} > {i.get('task_failures', 0)}"
    if g.criterion == "time_loss":
        if c["agreement"] is None or c["agreement"] < g.min_agreement:
            return False, f"agreement {c['agreement']} below {g.min_agreement}"
        d = paired_difference(candidate["closed_loop"], incumbent["closed_loop"], "time_loss_s",
                              g.significance_z)
        if d is None:
            return False, "time loss per episode not measured on both benchmarks"
        change = (f"time loss {i['time_loss_s']} -> {c['time_loss_s']} s (paired {d['mean']:+.2f} "
                  f"+- {d['se']:.2f} s, lower in {d['lower']}/{d['episodes']} episodes)")
        # one-sided bound: the gain must exceed min_time_loss_gain by significance_z standard errors
        if d["mean"] + g.significance_z * d["se"] >= -g.min_time_loss_gain:
            return False, f"{change}: no significant gain (z {g.significance_z})"
        return True, f"{change}, agreement {c['agreement']}, agent collisions {i['agent_collisions']} -> " \
                     f"{c['agent_collisions']}"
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
        adapter = PROJECT_ROOT / (cfg.loop.init_adapter or Path(cfg.sft.out) / ADAPTER)
        if not adapter.exists():
            raise FileNotFoundError(f"round 0 adapter not found: {adapter} (run scripts/train_sft.py first)")
        expert = benchmark(cfg, None, root / "expert", progress)
        result = benchmark(cfg, adapter, root / "round_00", progress)
        state = {"expert": _summary(expert), "incumbent": 0, "rounds": [
            {"round": 0, "adapter": str(adapter), "benchmark": _summary(result), "promoted": True,
             "reason": "initial adapter" if cfg.loop.init_adapter else "fine-tuned on the Phase 2 dataset"}]}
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

        # 1. rollouts of the latest model, curriculum from its failure rates on the benchmark
        collector = state["rounds"][-1]
        collector_bench = json.loads((root / f"round_{r - 1:02d}" / BENCHMARK_FILE).read_text(encoding="utf-8"))
        ro = cfg.loop.rollout
        specs = curriculum(list(cfg.benchmark.scenarios), ro.episodes_per_scenario, ro.seed_start + 100 * r,
                           ro.nominal_share, collector_bench["closed_loop"]["failure_rates"], rng)
        make_controller = ModelController(cfg.model.base, collector["adapter"], cfg.inference, cfg.model.format)
        run_rollouts(specs, rdir / DAGGER_ROLLOUTS, ro.duration, make_controller, collector["adapter"], progress,
                     cfg.inference.workers)

        # 2. counterfactual relabeling (optional), selection, aggregation with the previous rounds
        #    and replay of the original data
        relabels, cf_summary = {}, None
        if cfg.loop.counterfactual.enabled:
            entries = counterfactual.run(rdir / DAGGER_ROLLOUTS, rdir / counterfactual.RESULTS_FILE,
                                         cfg.loop.counterfactual, cfg.model.format, cfg.inference.shield,
                                         cfg.loop.selection.speed_tolerance, seed=r, progress=progress)
            relabels, cf_summary = counterfactual.relabeled(entries), counterfactual.summary(entries)
            progress(f"round {r}: counterfactual {cf_summary}")
        selected, counts = select(rdir / DAGGER_ROLLOUTS, cfg, r, rng, relabels)
        write_jsonl(rdir / SELECTED_FILE, selected)
        aggregated = [s for k in range(1, r + 1) for s in read_jsonl(root / f"round_{k:02d}" / SELECTED_FILE)]
        train = PROJECT_ROOT / cfg.sft.data / cfg.model.format / "train.jsonl"
        replay = subsample(read_jsonl(train), cfg.loop.finetune.replay_samples, seed=r)
        dataset = subsample(aggregated + replay, None, seed=r)
        write_jsonl(rdir / "train.jsonl", dataset)
        progress(f"round {r}: selected {counts}, training on {len(dataset)} samples "
                 f"({len(aggregated)} aggregated + {len(replay)} replay)")

        # 3. fine-tuning from the incumbent, 4. benchmark and gate
        if not (rdir / ADAPTER / "adapter_model.safetensors").exists():  # resumed after the fine-tuning
            _finetune(cfg, rdir / "train.jsonl", Path(incumbent["adapter"]), rdir, config_path)
        result = benchmark(cfg, rdir / ADAPTER, rdir, progress)
        promoted, reason = gate(result, inc_bench, cfg)
        state["rounds"].append({"round": r, "adapter": str(rdir / ADAPTER), "parent": state["incumbent"],
                                "collector": collector["round"],
                                "selected": counts, "counterfactual": cf_summary, "train_samples": len(dataset),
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
