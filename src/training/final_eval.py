"""Final evaluation: several models (and the experts) on a large set of unseen seeds.

The benchmark of the loop is small (it runs every round) and decides only promotions; the
numbers of the thesis come from here.  Every model drives the same episodes, so the scenario
KPIs are compared episode by episode (``paired_difference``): the mean difference with its 95 %
interval (Student's t), the median difference and in how many episodes each model does better.

Stop rule (``stop_factor``): the experts run first; then every model episode stops as soon as its
``stop_kpi`` (a time loss, which only grows) exceeds ``stop_factor`` times the experts' value on the same
seed.  A stopped episode is kept, with its partial logs, as a result: its KPIs are lower bounds and the
reports mark it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.simulation.runner import MONOTONE_KPIS
from src.training.config import EpisodeSet, TrainingConfig
from src.training.evaluation import KPIS, paired_difference
from src.training.loop import benchmark

SUMMARY_FILE = "final.json"
STOP_RULE_FILE = "stop_rule.json"  # the stop rule the cached model episodes of an --out were run with
REPORT_FILE = "final.md"


def evaluate(cfg: TrainingConfig, models: dict[str, Path | str | None], episodes: EpisodeSet, out_dir: Path,
             progress=print, only: list[str] | None = None, stop_factor: float | None = None,
             stop_kpi: str = "time_loss_s") -> dict[str, Any]:
    """``models``: name -> adapter (``None``: the experts, ``BASE_MODEL``: the base model alone).

    ``only``: a subset of the scenarios of the config (e.g. the base model on the lane merge alone); use an
    ``out_dir`` of its own, since the per-model results are cached there.  Resumable (finished episodes are kept).
    ``stop_factor``: the stop rule of the module docstring; the experts must be the first model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unknown = set(only or ()) - set(cfg.benchmark.scenarios)
    if unknown:
        raise ValueError(f"scenarios {sorted(unknown)} not in the config ({sorted(cfg.benchmark.scenarios)})")
    if stop_factor is not None:
        if stop_factor <= 1:
            raise ValueError(f"stop_factor must be > 1, got {stop_factor}")
        if not models or next(iter(models.values())) is not None:
            raise ValueError("the stop rule needs the experts as the first model (--model expert first)")
        if stop_kpi not in MONOTONE_KPIS:
            raise ValueError(f"stop KPI {stop_kpi} may decrease during an episode; use one of {sorted(MONOTONE_KPIS)}")
    _check_stop_rule(out_dir, models, None if stop_factor is None else {"factor": stop_factor, "kpi": stop_kpi})
    scenarios = {name: episodes for name in cfg.benchmark.scenarios if not only or name in only}
    # closed loop only: the open loop of the models is in the loop benchmark and in scripts/eval_benchmark.py
    run_cfg = cfg.model_copy(update={"benchmark": cfg.benchmark.model_copy(
        update={"scenarios": scenarios, "open_loop_samples": 0})})
    results: dict[str, dict[str, Any]] = {}
    limits: dict[str, dict[str, float]] | None = None
    for name, adapter in models.items():
        progress(f"final evaluation: {name} ({adapter or 'expert policies'})")
        stop = {"stop_at": limits} if adapter is not None and limits else {}  # without the rule: the call as before
        results[name] = benchmark(run_cfg, adapter, out_dir / name, progress, **stop)["closed_loop"]
        if stop_factor is not None and limits is None:  # the experts, first
            limits = stop_limits(results[name], stop_factor, stop_kpi, progress)
    summary = {"episodes": episodes.model_dump(), "scenarios": list(scenarios),
               "models": {n: str(a) if a else "expert" for n, a in models.items()},
               "results": {n: _model_summary(r) for n, r in results.items()},
               "paired": _paired(results)}
    if stop_factor is not None:
        summary["stop_rule"] = {"factor": stop_factor, "kpi": stop_kpi, "limits": limits}
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / REPORT_FILE).write_text(report(summary), encoding="utf-8")
    return summary


def _check_stop_rule(out_dir: Path, models: dict[str, Path | str | None], rule: dict[str, Any] | None) -> None:
    """The cached model episodes of ``out_dir`` must have been run with the same stop rule (or none)."""
    path = out_dir / STOP_RULE_FILE
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if saved is None and rule is not None and any(
            adapter is not None and (out_dir / name / "rollouts").exists() for name, adapter in models.items()):
        raise ValueError(f"{out_dir} has model episodes run without the stop rule: use another --out")
    if saved != rule and (saved is not None):
        raise ValueError(f"{out_dir} was run with stop rule {saved}, not {rule}: use another --out")
    if rule is not None:
        path.write_text(json.dumps(rule), encoding="utf-8")


def stop_limits(expert: dict[str, Any], factor: float, kpi: str, progress=print) -> dict[str, dict[str, float]]:
    """Episode id -> {kpi: factor x the experts' value}, for the scenarios where ``kpi`` is lower-is-better.

    An episode where the experts' value is missing or zero gets no limit (a limit of 0 would stop it at once)."""
    limits: dict[str, dict[str, float]] = {}
    for scenario, s in expert["scenarios"].items():
        if KPIS.get(scenario, {}).get(kpi) is not False:
            progress(f"stop rule: {kpi} is not a lower-is-better KPI of {scenario}, no limit there")
            continue
        for ep_id, e in sorted(s.get("per_episode", {}).items()):
            value = e.get(kpi)
            if value is None or value <= 0:
                progress(f"stop rule: {ep_id} has no limit (experts' {kpi} = {value})")
                continue
            limits[ep_id] = {kpi: round(factor * value, 1)}
            progress(f"stop rule: {ep_id} stops when {kpi} > {limits[ep_id][kpi]} ({factor} x {value})")
    return limits


def _model_summary(closed_loop: dict[str, Any]) -> dict[str, Any]:
    o = closed_loop["overall"]
    out = {k: o.get(k) for k in ("episodes", "agent_collisions", "teleports", "task_failures", "agreement", "score")}
    out["scenarios"] = {name: {"kpi": s["kpi"], "kpi_median": s["kpi_median"],
                               **{k: s.get(k) for k in ("agent_collisions", "task_failures", "agreement", "decisions")},
                               "per_episode": s.get("per_episode", {})}
                        for name, s in closed_loop["scenarios"].items()}
    return out


def _paired(results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every later model against every earlier one (list order: e.g. expert, round 0, incumbent)."""
    names, out = list(results), []
    for j, cand in enumerate(names):
        for ref in names[:j]:
            for scenario in results[cand]["scenarios"]:
                one = {n: {"scenarios": {scenario: results[n]["scenarios"][scenario]}} for n in (cand, ref)}
                for kpi in KPIS.get(scenario, {}):
                    d = paired_difference(one[cand], one[ref], kpi)
                    if d is not None:
                        out.append({"candidate": cand, "reference": ref, "scenario": scenario,
                                    "higher_is_better": KPIS[scenario][kpi], **d})
    return out


def _fmt(x: Any, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def report(summary: dict[str, Any]) -> str:
    ep = summary["episodes"]
    isolated = ep.get("isolated") or []
    iso = f" + {len(isolated)} with one edge case ({', '.join(isolated)})" if isolated else ""
    lines = [f"# Final evaluation ({ep['nominal']} nominal{iso} + {ep['random']} random episodes per scenario, "
             f"seeds from {ep['seed_start']})", ""]
    rule = summary.get("stop_rule")
    if rule:
        lines += [f"Stop rule: a model episode stops when {rule['kpi']} exceeds {rule['factor']} x the experts' "
                  f"value on the same seed; its partial logs are kept.  Only its {rule['kpi']} is a lower bound "
                  "(marked >=); its other KPIs and task failures are the values at the stop (agents still on the "
                  "road count as unfinished).", ""]
    for scenario in summary["scenarios"]:
        kpis = list(KPIS.get(scenario, {}))
        lines += [f"## {scenario}", "", "Mean (median) per episode.", "",
                  "| model | agent collisions | task failures | agreement | " + " | ".join(kpis) + " |",
                  "|---" * (4 + len(kpis)) + "|"]
        for name, r in summary["results"].items():
            s = r["scenarios"].get(scenario)
            if s is None:
                continue
            cells = [f"{_fmt(s['kpi'].get(k))} ({_fmt(s['kpi_median'].get(k))})" for k in kpis]
            own = {k: s.get(k, r.get(k)) for k in ("agent_collisions", "task_failures", "agreement")}  # per scenario
            lines.append(f"| {name} | {own['agent_collisions']} | {own['task_failures']} | "
                         f"{_fmt(own['agreement'], 3)} | " + " | ".join(cells) + " |")
        lines += _stopped_lines(summary, scenario)
        lines += _episode_table(summary, scenario, kpis)
        lines += ["", "Paired differences (candidate - reference, same seeds): mean [95 % t interval], median, "
                  "episodes where the candidate is better / worse.", "",
                  "| candidate | reference | KPI | mean [95 %] | median | better / worse |", "|---" * 6 + "|"]
        for d in summary["paired"]:
            if d["scenario"] != scenario:
                continue
            better, worse = (d["higher"], d["lower"]) if d["higher_is_better"] else (d["lower"], d["higher"])
            lines.append(f"| {d['candidate']} | {d['reference']} | {d['kpi']} | {d['mean']:+.2f} "
                         f"[{d['ci_low']:+.2f}, {d['ci_high']:+.2f}] | {d['median']:+.2f} | {better} / {worse} |")
        lines.append("")
    return "\n".join(lines)


def _stopped_lines(summary: dict[str, Any], scenario: str) -> list[str]:
    """The episodes ended by the stop rule (their KPIs, in the means above too, are lower bounds)."""
    rows = [(name, ep_id, e["stopped"]) for name, r in summary["results"].items()
            for ep_id, e in sorted(r["scenarios"].get(scenario, {}).get("per_episode", {}).items())
            if e.get("stopped")]
    if not rows:
        return []
    return ["", "Stopped by the stop rule: the means and the paired differences above include the values at the "
            "stop.  The stop KPI is a lower bound of what the full episode would give; the other KPIs are values "
            "at the stop, not bounds, and a paired difference between two stopped episodes says nothing:", ""] + [
        f"- {name}, {ep_id}: {s['kpi']} {s['value']} > {s['limit']} at {s['sim_time_s']} s simulated"
        for name, ep_id, s in rows]


def _episode_table(summary: dict[str, Any], scenario: str, kpis: list[str]) -> list[str]:
    """Every episode with its edge cases, model by model (when the scenario has more than one episode)."""
    rows = [(name, ep_id, e) for name, r in summary["results"].items()
            for ep_id, e in sorted(r["scenarios"].get(scenario, {}).get("per_episode", {}).items())]
    if len({ep_id for _, ep_id, _ in rows}) < 2:
        return []
    lines = ["", "Per episode.", "", "| episode | edge cases | model | agent collisions | task failures | "
             + " | ".join(kpis) + " |", "|---" * (5 + len(kpis)) + "|"]
    for name, ep_id, e in sorted(rows, key=lambda x: (x[1], list(summary["results"]).index(x[0]))):
        stop = (e.get("stopped") or {}).get("kpi")
        lines.append(f"| {ep_id} | {', '.join(e.get('edge_cases') or []) or '-'} | {name} | "
                     f"{e.get('agent_collisions')} | {e.get('task_failures')} | "
                     + " | ".join((">= " if k == stop else "") + _fmt(e.get(k)) for k in kpis) + " |")
    return lines
