"""Final evaluation: several models (and the experts) on a large set of unseen seeds.

The benchmark of the loop is small (it runs every round) and decides only promotions; the
numbers of the thesis come from here.  Every model drives the same episodes, so the scenario
KPIs are compared episode by episode (``paired_difference``): the mean difference with its 95 %
interval, the median difference and in how many episodes each model does better.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.training.config import EpisodeSet, TrainingConfig
from src.training.evaluation import KPIS, paired_difference
from src.training.loop import benchmark

SUMMARY_FILE = "final.json"
REPORT_FILE = "final.md"


def evaluate(cfg: TrainingConfig, models: dict[str, Path | None], episodes: EpisodeSet, out_dir: Path,
             progress=print) -> dict[str, Any]:
    """``models``: name -> adapter (``None``: the experts).  Resumable (finished episodes are kept)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = {name: episodes for name in cfg.benchmark.scenarios}
    run_cfg = cfg.model_copy(update={"benchmark": cfg.benchmark.model_copy(update={"scenarios": scenarios})})
    results = {}
    for name, adapter in models.items():
        progress(f"final evaluation: {name} ({adapter or 'expert policies'})")
        results[name] = benchmark(run_cfg, adapter, out_dir / name, progress)["closed_loop"]
    summary = {"episodes": episodes.model_dump(), "scenarios": list(scenarios),
               "models": {n: str(a) if a else "expert" for n, a in models.items()},
               "results": {n: _model_summary(r) for n, r in results.items()},
               "paired": _paired(results)}
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / REPORT_FILE).write_text(report(summary), encoding="utf-8")
    return summary


def _model_summary(closed_loop: dict[str, Any]) -> dict[str, Any]:
    o = closed_loop["overall"]
    out = {k: o.get(k) for k in ("episodes", "agent_collisions", "teleports", "task_failures", "agreement", "score")}
    out["scenarios"] = {name: {"kpi": s["kpi"], "kpi_median": s["kpi_median"]}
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
    lines = [f"# Final evaluation ({ep['nominal']} nominal + {ep['random']} random episodes per scenario, "
             f"seeds from {ep['seed_start']})", ""]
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
            lines.append(f"| {name} | {r['agent_collisions']} | {r['task_failures']} | {_fmt(r['agreement'], 3)} | "
                         + " | ".join(cells) + " |")
        lines += ["", "Paired differences (candidate - reference, same seeds): mean [95 % interval], median, "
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
