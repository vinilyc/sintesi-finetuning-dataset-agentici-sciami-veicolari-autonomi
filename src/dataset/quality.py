"""Dataset quality metrics (objective O4) and quality gates.

Five families of metrics, computed per scenario and overall:

* completeness - schema validity, required parts of each record, edge-case and maneuver coverage;
* consistency  - internal (decision/options/action/risk/text) and external (decision vs observed
  outcome, V2V protocol) coherence;
* balance      - distribution of maneuvers, risk levels, roles and styles (entropy, imbalance ratio);
* realism      - physical plausibility (speeds, accelerations, headways, TTC) and traffic KPIs;
* diversity    - reasoning patterns and lexical variety.

Raw traces are processed one episode at a time (streaming); the processed
splits are read from the JSONL samples.  :func:`evaluate` turns the metrics
into pass/fail checks according to ``configs/quality.yaml``.
"""

from __future__ import annotations

import fnmatch
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.reasoning import risk_from_ttc
from src.agents.schema import RISK_ORDER, DecisionStep, Maneuver, Performative, ReasoningKind, Relation
from src.dataset.curation import SPLITS, template
from src.dataset.formats import parse_answer
from src.dataset.io import Episode

SPEED_TOLERANCE = 0.5      # [m/s] for the semantic check of target speeds
OUTCOME_EPS = 0.05         # [m/s] minimum speed change counted as "the vehicle reacted"
MAINTAIN_BAND = 1.0        # [m/s] maintain_speed: allowed speed change over the horizon
SPEED_LIMIT_FACTOR = 1.1   # speeds up to 10% above the limit are plausible
ACCEL_RANGE = (-9.5, 3.0)  # [m/s^2] emergency braking ... strong acceleration
UNSAFE_HEADWAY = 0.5       # [s]
CRITICAL_TTC = 1.5         # [s]
GAP_NOISE_TOLERANCE = 1.0  # [m] sensor noise on gaps (3 sigma of the default noise is 0.6 m)
CORE_STEPS = frozenset({ReasoningKind.OBSERVE, ReasoningKind.ASSESS_RISK, ReasoningKind.CONSIDER_OPTIONS,
                        ReasoningKind.DECIDE})
SLOWING = frozenset({Maneuver.DECELERATE, Maneuver.STOP, Maneuver.YIELD, Maneuver.OPEN_GAP,
                     Maneuver.EMERGENCY_BRAKE})
LANE_CHANGES = frozenset({Maneuver.CHANGE_LANE_LEFT, Maneuver.CHANGE_LANE_RIGHT})


def _rate(num: float, den: float) -> float | None:
    return None if den == 0 else round(num / den, 6)


def normalized_entropy(counts: dict[str, int]) -> float | None:
    """Shannon entropy / log(K): 1 = perfectly balanced over the K observed classes."""
    values = [c for c in counts.values() if c > 0]
    if len(values) < 2:
        return 0.0 if values else None
    total = sum(values)
    h = -sum(c / total * math.log(c / total) for c in values)
    return round(h / math.log(len(values)), 4)


def imbalance_ratio(counts: dict[str, int]) -> float | None:
    values = [c for c in counts.values() if c > 0]
    return round(max(values) / min(values), 2) if values else None


def _percentiles(values: list[float], qs=(5, 50, 95)) -> dict[str, float] | None:
    if not values:
        return None
    return {f"p{q}": round(float(np.percentile(values, q)), 3) for q in qs}


def outcome_agrees(r: DecisionStep) -> bool | None:
    """Did the vehicle do what was decided within the outcome horizon? None = not checkable."""
    o = r.outcome
    if o is None or o.left_simulation or o.speed is None:
        return None
    v, out, target, m = r.perception.ego.speed, o.speed, r.action.target_speed, r.action.maneuver
    if m in LANE_CHANGES:
        return o.lane_changed
    if m == Maneuver.ACCELERATE:
        return out > v + OUTCOME_EPS or (target is not None and out >= target - 0.1)
    if m in SLOWING:
        return out < v - OUTCOME_EPS or v < 0.1 or (target is not None and out <= target + 0.1)
    if m == Maneuver.MAINTAIN_SPEED:
        return abs(out - v) < MAINTAIN_BAND
    return None  # follow / proceed: continuous controllers, no single expected direction


def _best_option_ok(r: DecisionStep) -> bool:
    feasible = [o for o in r.reasoning.options if o.feasible]
    chosen = [o for o in feasible if o.maneuver == r.reasoning.decision]
    return bool(chosen) and all(o.utility <= chosen[0].utility for o in feasible)


def _longitudinal_ok(r: DecisionStep) -> bool:
    v, target, m = r.perception.ego.speed, r.action.target_speed, r.action.maneuver
    if target is None:
        return True
    if m in (Maneuver.DECELERATE, Maneuver.OPEN_GAP, Maneuver.EMERGENCY_BRAKE):
        return target <= v + SPEED_TOLERANCE
    if m == Maneuver.ACCELERATE:
        return target >= v - SPEED_TOLERANCE
    return True


def _risk_ok(r: DecisionStep) -> bool:
    risk = r.reasoning.risk
    return RISK_ORDER.index(risk.level) >= RISK_ORDER.index(risk_from_ttc(risk.min_ttc))


def _decide_text_ok(r: DecisionStep) -> bool:
    decide = [s.text for s in r.reasoning.steps if s.kind == ReasoningKind.DECIDE]
    return bool(decide) and r.reasoning.decision.value in decide[-1]


class _Stats:
    """Counters of one group of records (a scenario or the whole dataset)."""

    def __init__(self) -> None:
        self.c: Counter = Counter()
        self.dist: dict[str, Counter] = defaultdict(Counter)
        self.agreement: dict[str, Counter] = defaultdict(Counter)
        self.headways: list[float] = []
        self.speeds: list[float] = []
        self.ttcs: list[float] = []
        self.rationale_templates: set[str] = set()
        self.reasoning_templates: set[str] = set()
        self.edge_case_episodes: Counter = Counter()
        self.kpis: dict[str, list[float]] = defaultdict(list)

    def add_episode(self, ep: Episode) -> None:
        c = self.c
        c["episodes"] += 1
        c["lines"] += ep.n_lines
        c["records"] += len(ep.records)
        c["metadata_consistent"] += ep.metadata.n_decisions == ep.n_lines
        c["episodes_with_agent_collisions"] += ep.metadata.metrics.get("collisions_involving_agents", 0) > 0
        c["teleports"] += ep.metadata.metrics.get("teleports", 0)
        for name in ep.edge_cases:
            self.edge_case_episodes[name] += 1
        if not ep.edge_cases:
            self.edge_case_episodes["<none>"] += 1
        self.dist["episode_kind"][ep.kind] += 1
        for k, v in ep.metadata.metrics.get("scenario", {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.kpis[k].append(float(v))

        requests = {}  # msg_id -> sender of every request sent in the episode
        for r in ep.records:
            for m in r.action.messages:
                if m.performative == Performative.REQUEST:
                    requests[m.msg_id] = m.sender
        for r in ep.records:
            self._add_record(r, requests)

    def _add_record(self, r: DecisionStep, requests: dict[str, str]) -> None:
        c, p = self.c, r.perception
        m = r.action.maneuver
        self.dist["maneuver"][m.value] += 1
        self.dist["risk"][r.reasoning.risk.level.value] += 1
        self.dist["role"][r.agent.role.value] += 1
        self.dist["style"][r.agent.profile.style.value] += 1
        c["outcome_present"] += r.outcome is not None
        c["core_steps"] += CORE_STEPS <= {s.kind for s in r.reasoning.steps}
        c["best_option"] += _best_option_ok(r)
        c["longitudinal_ok"] += _longitudinal_ok(r)
        c["risk_ok"] += _risk_ok(r)
        c["decide_text_ok"] += _decide_text_ok(r)
        c["no_collision"] += not (r.outcome and r.outcome.collided)
        c["with_inbox"] += bool(p.inbox)
        c["with_messages_out"] += bool(r.action.messages)

        agrees = outcome_agrees(r)
        if agrees is not None:
            self.agreement[m.value]["n"] += 1
            self.agreement[m.value]["ok"] += agrees

        for msg in r.action.messages:
            c["messages_out"] += 1
            c["sender_ok"] += msg.sender == r.agent.id
            if msg.performative in (Performative.ACCEPT, Performative.REJECT):
                c["replies"] += 1
                c["replies_ok"] += requests.get(msg.in_reply_to) is not None and \
                    msg.receiver == requests[msg.in_reply_to]

        e = p.ego
        c["speed_ok"] += e.speed <= p.road.speed_limit * SPEED_LIMIT_FACTOR
        c["accel_ok"] += ACCEL_RANGE[0] <= e.acceleration <= ACCEL_RANGE[1]
        if r.outcome is not None and r.outcome.speed is not None:
            c["implied_accel_n"] += 1
            implied = (r.outcome.speed - e.speed) / r.outcome.horizon
            c["implied_accel_ok"] += ACCEL_RANGE[0] <= implied <= ACCEL_RANGE[1]
        self.speeds.append(e.speed / p.road.speed_limit)
        lead = min((n for n in p.neighbors if n.relation == Relation.LEAD and n.gap is not None),
                   key=lambda n: n.gap, default=None)
        if lead is not None and e.speed > 5.0:
            c["headway_n"] += 1
            headway = max(lead.gap, 0.0) / e.speed
            c["unsafe_headway"] += headway < UNSAFE_HEADWAY
            self.headways.append(headway)
        # On adjacent lanes a negative gap is a legitimate longitudinal overlap (vehicle alongside).
        c["negative_lane_gaps"] += sum(1 for n in p.neighbors if n.relation in (Relation.LEAD, Relation.FOLLOW)
                                       and n.gap is not None and n.gap < -GAP_NOISE_TOLERANCE)
        if r.reasoning.risk.min_ttc is not None:
            self.ttcs.append(r.reasoning.risk.min_ttc)
            c["critical_ttc"] += r.reasoning.risk.min_ttc < CRITICAL_TTC

        self.rationale_templates.add(template(r.reasoning.rationale))
        self.reasoning_templates.add(template(" | ".join(s.text for s in r.reasoning.steps)))

    def metrics(self, expected_maneuvers: list[str] | None, expected_edge_cases: list[str] | None) -> dict:
        c = self.c
        n = c["records"]
        agreement = {k: _rate(v["ok"], v["n"]) for k, v in sorted(self.agreement.items())}
        agree_ok = sum(v["ok"] for v in self.agreement.values())
        agree_n = sum(v["n"] for v in self.agreement.values())
        lane_changes = [self.agreement[m.value] for m in LANE_CHANGES]
        longitudinal = [v for k, v in self.agreement.items() if k not in {m.value for m in LANE_CHANGES}]
        maneuvers = dict(sorted(self.dist["maneuver"].items()))
        out: dict[str, Any] = {
            "completeness": {
                "n_episodes": c["episodes"],
                "n_records": n,
                "schema_valid_rate": _rate(n, c["lines"]),
                "metadata_consistency_rate": _rate(c["metadata_consistent"], c["episodes"]),
                "outcome_coverage": _rate(c["outcome_present"], n),
                "reasoning_core_steps_rate": _rate(c["core_steps"], n),
                "edge_case_episodes": dict(sorted(self.edge_case_episodes.items())),
                "maneuvers_present": sorted(maneuvers),
                "communication_rate": _rate(c["with_inbox"], n),
                "messages_out_rate": _rate(c["with_messages_out"], n),
            },
            "consistency": {
                "best_option_rate": _rate(c["best_option"], n),
                "longitudinal_semantics_rate": _rate(c["longitudinal_ok"], n),
                "risk_ttc_consistency_rate": _rate(c["risk_ok"], n),
                "decide_text_rate": _rate(c["decide_text_ok"], n),
                "outcome_agreement_rate": _rate(agree_ok, agree_n),
                "longitudinal_outcome_agreement_rate": _rate(sum(v["ok"] for v in longitudinal),
                                                             sum(v["n"] for v in longitudinal)),
                "lane_change_outcome_agreement_rate": _rate(sum(v["ok"] for v in lane_changes),
                                                            sum(v["n"] for v in lane_changes)),
                "outcome_agreement_by_maneuver": agreement,
                "sender_consistency_rate": _rate(c["sender_ok"], c["messages_out"]),
                "protocol_reply_validity_rate": _rate(c["replies_ok"], c["replies"]),
                "n_replies": c["replies"],
                "collision_free_rate": _rate(c["no_collision"], n),
                "episodes_with_agent_collisions": c["episodes_with_agent_collisions"],
                "teleports": c["teleports"],
            },
            "balance": {
                "maneuver_distribution": maneuvers,
                "maneuver_entropy": normalized_entropy(maneuvers),
                "maneuver_imbalance_ratio": imbalance_ratio(maneuvers),
                "risk_distribution": {k.value: self.dist["risk"].get(k.value, 0) for k in RISK_ORDER},
                "role_distribution": dict(sorted(self.dist["role"].items())),
                "style_distribution": dict(sorted(self.dist["style"].items())),
                "episode_kind_distribution": dict(sorted(self.dist["episode_kind"].items())),
            },
            "realism": {
                "speed_within_limit_rate": _rate(c["speed_ok"], n),
                "accel_plausible_rate": _rate(c["accel_ok"], n),
                "implied_accel_plausible_rate": _rate(c["implied_accel_ok"], c["implied_accel_n"]),
                "negative_lane_gaps": c["negative_lane_gaps"],
                "speed_over_limit_percentiles": _percentiles(self.speeds),
                "time_headway_percentiles_s": _percentiles(self.headways),
                "unsafe_headway_rate": _rate(c["unsafe_headway"], c["headway_n"]),
                "min_ttc_percentiles_s": _percentiles(self.ttcs),
                "critical_ttc_rate": _rate(c["critical_ttc"], n),
                "scenario_kpis_mean": {k: round(float(np.mean(v)), 3) for k, v in sorted(self.kpis.items())},
            },
            "diversity": {
                "rationale_templates": len(self.rationale_templates),
                "reasoning_templates": len(self.reasoning_templates),
                "reasoning_template_ratio": _rate(len(self.reasoning_templates), n),
                "edge_case_combinations": None,  # filled by QualityAccumulator
            },
        }
        if expected_maneuvers is not None:
            present = set(maneuvers)
            out["completeness"]["maneuver_coverage"] = _rate(len(present & set(expected_maneuvers)),
                                                             len(expected_maneuvers))
            out["completeness"]["missing_maneuvers"] = sorted(set(expected_maneuvers) - present)
        if expected_edge_cases is not None:
            counts = [self.edge_case_episodes.get(e, 0) for e in expected_edge_cases]
            out["completeness"]["edge_case_coverage_min"] = min(counts) if counts else None
        return out

    # raw lists kept for the figures
    def series(self) -> dict[str, list[float]]:
        return {"headway": self.headways, "speed_ratio": self.speeds, "ttc": self.ttcs}


class QualityAccumulator:
    """Streaming quality metrics over the raw episodes."""

    def __init__(self, expected_maneuvers: dict[str, list[str]] | None = None,
                 expected_edge_cases: dict[str, list[str]] | None = None) -> None:
        self.overall = _Stats()
        self.per_scenario: dict[str, _Stats] = defaultdict(_Stats)
        self.combinations: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        self.invalid: list[dict[str, Any]] = []
        self.expected_maneuvers = expected_maneuvers or {}
        self.expected_edge_cases = expected_edge_cases or {}

    def add(self, ep: Episode) -> None:
        self.overall.add_episode(ep)
        self.per_scenario[ep.scenario].add_episode(ep)
        self.combinations[ep.scenario].add(tuple(ep.edge_cases))
        self.invalid += [{"episode_id": ep.episode_id, "line": i, "error": e} for i, e in ep.invalid[:5]]

    def metrics(self) -> dict[str, Any]:
        per = {}
        for name, stats in sorted(self.per_scenario.items()):
            per[name] = stats.metrics(self.expected_maneuvers.get(name), self.expected_edge_cases.get(name))
            per[name]["diversity"]["edge_case_combinations"] = len(self.combinations[name])
        overall = self.overall.metrics(None, None)
        overall["diversity"]["edge_case_combinations"] = sum(len(v) for v in self.combinations.values())
        return {"overall": overall, "per_scenario": per, "invalid_examples": self.invalid[:20]}


# --------------------------------------------------------------------------- #
# Processed splits
# --------------------------------------------------------------------------- #


def read_samples(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _distinct_n(texts: list[str], n: int) -> float | None:
    total, grams = 0, set()
    for t in texts:
        tokens = t.split()
        for i in range(len(tokens) - n + 1):
            grams.add(tuple(tokens[i:i + n]))
            total += 1
    return _rate(len(grams), total)


def processed_metrics(processed_dir: Path, fmt: str = "cot", diversity_sample: int = 20000,
                      seed: int = 0) -> dict[str, Any]:
    """Balance, leakage, format and diversity metrics of the curated splits of one format."""
    splits = {s: read_samples(processed_dir / fmt / f"{s}.jsonl") for s in SPLITS
              if (processed_dir / fmt / f"{s}.jsonl").exists()}
    out: dict[str, Any] = {"format": fmt, "splits": {}}
    episodes = {s: {x["meta"]["episode_id"] for x in samples} for s, samples in splits.items()}
    prompts = {s: {x["messages"][1]["content"] for x in samples} for s, samples in splits.items()}
    parse_ok = parse_n = 0
    lengths: list[int] = []
    for s, samples in splits.items():
        maneuvers = Counter(x["meta"]["maneuver"] for x in samples)
        by_scenario = defaultdict(Counter)
        for x in samples:
            by_scenario[x["meta"]["scenario"]][x["meta"]["maneuver"]] += 1
        out["splits"][s] = {
            "n_samples": len(samples),
            "n_episodes": len(episodes[s]),
            "samples_per_scenario": dict(sorted(Counter(x["meta"]["scenario"] for x in samples).items())),
            "maneuver_distribution": dict(sorted(maneuvers.items())),
            "maneuver_entropy": normalized_entropy(maneuvers),
            "imbalance_ratio": imbalance_ratio(maneuvers),
            "scenario_maneuver_entropy": {k: normalized_entropy(v) for k, v in sorted(by_scenario.items())},
            "per_scenario_maneuvers": {k: dict(sorted(v.items())) for k, v in sorted(by_scenario.items())},
            "risk_distribution": dict(sorted(Counter(x["meta"]["risk"] for x in samples).items())),
            "duplicate_prompt_rate": _rate(len(samples) - len(prompts[s]), len(samples)),
        }
        for x in samples:
            parse_n += 1
            try:
                _, decision = parse_answer(x["messages"][2]["content"])
                parse_ok += decision["maneuver"] == x["meta"]["maneuver"]
            except ValueError:
                pass
            lengths.append(sum(len(m["content"]) for m in x["messages"]))
    pairs = [(a, b) for i, a in enumerate(splits) for b in list(splits)[i + 1:]]
    out["leakage_episodes"] = sum(len(episodes[a] & episodes[b]) for a, b in pairs)
    if "train" in prompts and "test" in prompts and prompts["test"]:
        out["train_test_prompt_overlap"] = _rate(len(prompts["train"] & prompts["test"]), len(prompts["test"]))
    out["answer_parse_rate"] = _rate(parse_ok, parse_n)
    # ~4 characters per token for English text with numbers: a cheap, tokenizer-independent estimate
    tokens = [n / 4 for n in lengths]
    out["sample_tokens_estimate"] = _percentiles(tokens, (50, 95, 100))
    train = splits.get("train", [])
    if train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train), size=min(diversity_sample, len(train)), replace=False)
        answers = [train[i]["messages"][2]["content"] for i in idx]
        out["diversity"] = {
            "distinct_1": _distinct_n(answers, 1),
            "distinct_2": _distinct_n(answers, 2),
            "answer_templates": len({template(a) for a in answers}),
            "sample_size": len(answers),
        }
    return out


# --------------------------------------------------------------------------- #
# Quality gates
# --------------------------------------------------------------------------- #


def _lookup(tree: Any, pattern: str) -> list[tuple[str, Any]]:
    """Values addressed by a dotted path where ``*`` matches any key at that level."""
    found = [("", tree)]
    for part in pattern.split("."):
        nxt = []
        for prefix, node in found:
            if not isinstance(node, dict):
                continue
            for key in node:
                if fnmatch.fnmatchcase(str(key), part):
                    nxt.append((f"{prefix}.{key}" if prefix else str(key), node[key]))
        found = nxt
    return found


def evaluate(metrics: dict[str, Any], checks: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """Apply ``{path: {min|max: value}}`` thresholds; a missing metric fails the check."""
    results = []
    for pattern, bounds in checks.items():
        matches = _lookup(metrics, pattern) or [(pattern, None)]
        for path, value in matches:
            passed = value is not None
            if passed and "min" in bounds:
                passed = value >= bounds["min"]
            if passed and "max" in bounds:
                passed = value <= bounds["max"]
            results.append({"metric": path, "value": value, **bounds, "passed": bool(passed)})
    return results
