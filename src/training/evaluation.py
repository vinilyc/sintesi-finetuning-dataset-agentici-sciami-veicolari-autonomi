"""Evaluation of the decision model: closed loop (simulation) and open loop (test split).

Closed loop, on episodes driven by the model, per decision:

* ``valid``: the answer is a well-formed decision that respects the V2V protocol;
* ``agrees``: same maneuver as the expert label of the visited state and, when both
  give one, target speed within the tolerance (DAgger-style agreement);
* ``messages_agree``: same multiset of (performative, topic, receiver) as the expert;
* ``intervention``: the expert action had to be executed (invalid answer or shield).

The benchmark **score** is the share of decisions that the model got right *and*
executed (no intervention), averaged over scenarios with equal weight; safety
(agent collisions), task failures (e.g. ramp vehicles that never merged) and the
task KPIs of each scenario are reported next to it.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.agents.schema import DecisionStep
from src.dataset.formats import decision_payload, parse_answer
from src.dataset.io import load_episode
from src.training.controller import LEARNER_FILE, LearnerStep, read_learner

# Scenario KPIs reported by the benchmark: name -> True if higher is better
KPIS = {
    "lane_merge": {"merge_completion_rate": True, "forced_stops_on_accel_lane": False, "mean_speed_ms": True,
                   "stopped_vehicle_time_s": False, "time_loss_s": False},
    "unsignalized_intersection": {"time_loss_s": False, "mean_delay_s": False, "mean_agent_delay_s": False,
                                  "near_misses": False},
    "adaptive_convoy": {"gap_error_rms_m": False, "min_intra_platoon_gap_m": True},
}


# Scenario metrics counting agents that did not complete their task: scenario -> metric names
TASK_FAILURES = {
    "lane_merge": ("merges_failed", "merges_pending"),
    "unsignalized_intersection": ("agents_unfinished", "agents_teleported"),  # never crossed, or teleported
    "adaptive_convoy": ("join_failed",),  # the vehicle asking to join never became a follower
}


def higher_is_better(kpi: str) -> bool:
    """Direction of a scenario KPI (the same in every scenario that reports it)."""
    for kpis in KPIS.values():
        if kpi in kpis:
            return kpis[kpi]
    raise KeyError(f"unknown KPI {kpi!r}: not in evaluation.KPIS")


def _signature(messages: list[dict[str, Any]]) -> Counter:
    return Counter((m.get("performative"), m.get("topic"), m.get("to")) for m in messages)


def compare(expert: dict[str, Any], decision: dict[str, Any] | None, tolerance: float) -> dict[str, bool]:
    """Agreement of a model decision with the expert decision (both as decision payloads)."""
    if decision is None:
        return {"maneuver": False, "agrees": False, "messages": False}
    same = decision.get("maneuver") == expert["maneuver"]
    a, b = decision.get("target_speed"), expert["target_speed"]
    numeric = isinstance(a, (int, float)) and not isinstance(a, bool)  # e.g. "27.78 m/s" is not a valid speed
    speed_ok = (a is None) == (b is None) and (a is None or (numeric and abs(float(a) - b) <= tolerance))
    messages = decision.get("messages") if isinstance(decision.get("messages"), list) else []
    messages_ok = _signature([m for m in messages if isinstance(m, dict)]) == _signature(expert["messages"])
    return {"maneuver": same, "agrees": same and speed_ok, "messages": messages_ok}


def episode_rows(path: Path, tolerance: float) -> tuple[Any, list[tuple[DecisionStep, LearnerStep | None, dict]]]:
    """(episode, [(expert record, model step or None, agreement)]) of a rollout directory."""
    episode = load_episode(path)
    learner_path = path / LEARNER_FILE
    steps: list[LearnerStep | None] = read_learner(learner_path) if learner_path.exists() else [None] * len(
        episode.records)
    if len(steps) != len(episode.records):
        raise ValueError(f"{path}: {len(steps)} model steps for {len(episode.records)} records")
    rows = []
    for record, step in zip(episode.records, steps):
        agreement = compare(decision_payload(record), step.decision, tolerance) if step else {}
        rows.append((record, step, agreement))
    return episode, rows


def episode_paths(root: Path) -> list[Path]:
    """Episode directories below ``root`` (or ``root`` itself if it is one)."""
    return sorted(p.parent for p in Path(root).rglob("metadata.json"))


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return round(sum(xs) / len(xs), 4) if xs else None


def _median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not xs:
        return None
    mid = len(xs) // 2
    return round(xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2, 4)


def closed_loop_metrics(rollout_dir: Path, tolerance: float = 1.0) -> dict[str, Any]:
    """Metrics of all the rollout episodes below ``rollout_dir``, per scenario and overall.

    Besides the means, every scenario keeps its KPIs per episode (``per_episode``): two models
    run on the same seeds are compared episode by episode (``paired_difference``).  An episode ended by
    the stop rule carries ``stopped`` there, and its KPIs count in the means as they were when it stopped.
    """
    per: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(list))
    per_episode: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    by_edge_case: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for path in episode_paths(rollout_dir):
        episode, rows = episode_rows(path, tolerance)
        s = per[episode.scenario]
        m = episode.metadata.metrics
        s["episodes"].append(episode.episode_id)
        s["collisions"].append(m["collisions_involving_agents"])
        s["teleports"].append(m["teleports"])
        failures = sum(m["scenario"].get(k, 0) for k in TASK_FAILURES.get(episode.scenario, ()))
        s["task_failures"].append(failures)
        per_episode[episode.scenario][episode.episode_id] = {
            "edge_cases": list(episode.edge_cases or []), "agent_collisions": m["collisions_involving_agents"],
            "task_failures": failures, **{kpi: m["scenario"].get(kpi) for kpi in KPIS.get(episode.scenario, {})}}
        if m.get("stopped"):  # ended by the stop rule (runner.Episode, stop_at): its KPIs are lower bounds
            per_episode[episode.scenario][episode.episode_id]["stopped"] = m["stopped"]
        for kpi in KPIS.get(episode.scenario, {}):
            s[f"kpi:{kpi}"].append(m["scenario"].get(kpi))
        for record, step, agreement in rows:
            s["decisions"].append(1)
            if step is None:
                continue
            s["valid"].append(step.decision is not None)
            s["executed"].append(step.executed == "learner")
            s["invalid"].append(step.intervention == "invalid")
            s["safety"].append(step.intervention == "safety")
            s["maneuver"].append(agreement["maneuver"])
            s["agrees"].append(agreement["agrees"])
            s["messages"].append(agreement["messages"])
            correct = agreement["agrees"] and step.executed == "learner"
            s["correct"].append(correct)
            for ec in episode.edge_cases or ["none"]:
                by_edge_case[episode.scenario][ec][0] += 1 - correct
                by_edge_case[episode.scenario][ec][1] += 1
    scenarios = {}
    for name, s in sorted(per.items()):
        n = len(s["valid"])
        scenarios[name] = {
            "episodes": len(s["episodes"]),
            "decisions": len(s["decisions"]),
            "valid_rate": _rate(sum(s["valid"]), n),
            "executed_rate": _rate(sum(s["executed"]), n),
            "intervention_invalid_rate": _rate(sum(s["invalid"]), n),
            "intervention_safety_rate": _rate(sum(s["safety"]), n),
            "maneuver_agreement": _rate(sum(s["maneuver"]), n),
            "agreement": _rate(sum(s["agrees"]), n),
            "message_agreement": _rate(sum(s["messages"]), n),
            "score": _rate(sum(s["correct"]), n),
            "agent_collisions": sum(s["collisions"]),
            "teleports": sum(s["teleports"]),
            "task_failures": sum(s["task_failures"]),
            "kpi": {k[4:]: _mean(v) for k, v in s.items() if k.startswith("kpi:")},
            "kpi_median": {k[4:]: _median(v) for k, v in s.items() if k.startswith("kpi:")},
            "per_episode": dict(sorted(per_episode[name].items())),
        }
    failure_rates = {name: {ec: round(f / t, 4) for ec, (f, t) in ecs.items() if t}
                     for name, ecs in by_edge_case.items()}
    scores = [s["score"] for s in scenarios.values() if s["score"] is not None]
    overall = {
        "episodes": sum(s["episodes"] for s in scenarios.values()),
        "decisions": sum(s["decisions"] for s in scenarios.values()),
        "agent_collisions": sum(s["agent_collisions"] for s in scenarios.values()),
        "teleports": sum(s["teleports"] for s in scenarios.values()),
        "task_failures": sum(s["task_failures"] for s in scenarios.values()),
        "score": round(sum(scores) / len(scores), 4) if scores else None,
    }
    for key in ("valid_rate", "executed_rate", "maneuver_agreement", "agreement", "message_agreement"):
        overall[key] = _mean([s[key] for s in scenarios.values()])
    overall["time_loss_s"] = _mean([s["kpi"].get("time_loss_s") for s in scenarios.values()])  # per episode
    return {"overall": overall, "scenarios": scenarios, "failure_rates": failure_rates}


def t_critical(df: int, level: float = 0.95) -> float:
    """Two-sided critical value of Student's t with ``df`` degrees of freedom (4.303 for 2, 1.96 for many).

    P(|T| < t) has a closed form for an integer ``df`` (Abramowitz and Stegun 26.7.3-4); it is inverted by bisection.
    """
    if df < 1:
        raise ValueError(f"df must be at least 1, not {df}")

    def inside(t: float) -> float:
        theta = math.atan(t / math.sqrt(df))
        cos2 = math.cos(theta) ** 2
        term = total = 1.0 if df % 2 == 0 else math.cos(theta)
        for k in range(2 + df % 2, df - 1, 2):
            term *= cos2 * (k - 1) / k
            total += term
        if df % 2 == 0:
            return math.sin(theta) * total
        return 2 / math.pi * (theta + (math.sin(theta) * total if df > 1 else 0.0))

    low, high = 0.0, 1.0
    while inside(high) < level:
        high *= 2
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if inside(mid) < level else (low, mid)
    return (low + high) / 2


def paired_difference(candidate: dict[str, Any], reference: dict[str, Any],
                      kpi: str = "time_loss_s") -> dict[str, Any] | None:
    """Episode-by-episode difference ``candidate - reference`` of a KPI on the episodes the two
    closed-loop results share (same seeds, hence the same traffic).

    Pairing removes the spread between episodes (a jam episode is long for every model): what
    is left is the spread of the differences, from which the standard error of their mean.
    ``ci_low`` and ``ci_high`` are the 95 % interval of the mean with Student's t: the episodes are few.
    Returns ``None`` with fewer than two shared episodes.
    """
    diffs = []
    for name, s in candidate["scenarios"].items():
        ref = reference["scenarios"].get(name, {}).get("per_episode", {})
        for episode_id, values in s.get("per_episode", {}).items():
            a, b = values.get(kpi), ref.get(episode_id, {}).get(kpi)
            if a is not None and b is not None:
                diffs.append(a - b)
    n = len(diffs)
    if n < 2:
        return None
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    half = t_critical(n - 1) * se
    return {"kpi": kpi, "episodes": n, "mean": round(mean, 4), "median": _median(diffs), "sd": round(sd, 4),
            "se": round(se, 4), "ci_low": round(mean - half, 4), "ci_high": round(mean + half, 4),
            "lower": sum(d < 0 for d in diffs), "higher": sum(d > 0 for d in diffs)}


def kpi_comparison(model: dict[str, Any], expert: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Scenario KPIs of the model next to those of the experts on the same episodes."""
    out = {}
    for name, kpis in KPIS.items():
        if name not in model["scenarios"] or name not in expert["scenarios"]:
            continue
        out[name] = {}
        for kpi, higher in kpis.items():
            a, b = model["scenarios"][name]["kpi"].get(kpi), expert["scenarios"][name]["kpi"].get(kpi)
            out[name][kpi] = {"model": a, "expert": b, "higher_is_better": higher}
    return out


def open_loop_metrics(samples: list[dict[str, Any]], answers: list[str | None],
                      tolerance: float = 1.0) -> dict[str, Any]:
    """Model answers to test samples vs the reference answers (no simulation)."""
    per: dict[str, Counter] = defaultdict(Counter)
    confusion: dict[str, Counter] = defaultdict(Counter)
    speed_errors: list[float] = []
    for sample, answer in zip(samples, answers):
        scenario = sample["meta"]["scenario"]
        _, expert = parse_answer(sample["messages"][-1]["content"])
        try:
            _, decision = parse_answer(answer) if answer is not None else (None, None)
        except ValueError:
            decision = None
        c = per[scenario]
        c["n"] += 1
        agreement = compare(expert, decision, tolerance)
        c["parsed"] += decision is not None
        c["maneuver"] += agreement["maneuver"]
        c["agrees"] += agreement["agrees"]
        c["messages"] += agreement["messages"]
        confusion[expert["maneuver"]][decision["maneuver"] if decision else "invalid"] += 1
        if agreement["maneuver"] and expert["target_speed"] is not None and isinstance(
                decision.get("target_speed"), (int, float)):
            speed_errors.append(abs(decision["target_speed"] - expert["target_speed"]))
    scenarios = {name: {"samples": c["n"], "parse_rate": _rate(c["parsed"], c["n"]),
                        "maneuver_accuracy": _rate(c["maneuver"], c["n"]), "agreement": _rate(c["agrees"], c["n"]),
                        "message_agreement": _rate(c["messages"], c["n"])} for name, c in sorted(per.items())}
    total = sum((c for c in per.values()), Counter())
    recalls = [confusion[m][m] / sum(confusion[m].values()) for m in confusion]
    return {
        "overall": {
            "samples": total["n"],
            "parse_rate": _rate(total["parsed"], total["n"]),
            "maneuver_accuracy": _rate(total["maneuver"], total["n"]),
            "maneuver_balanced_accuracy": _mean(recalls),
            "agreement": _rate(total["agrees"], total["n"]),
            "message_agreement": _rate(total["messages"], total["n"]),
            "target_speed_mae": _mean(speed_errors),
        },
        "scenarios": scenarios,
        "confusion": {m: dict(c) for m, c in sorted(confusion.items())},
    }
