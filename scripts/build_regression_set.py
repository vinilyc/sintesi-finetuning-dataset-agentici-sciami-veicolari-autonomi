"""Regression prompts from the failures of a model in a closed-loop episode (v4 at the intersection, 2026-12-09).

The prompts are rebuilt exactly as the model saw them (``conversation`` of the expert's record of that step), with
the expert's decision as reference and, per group, the symptom to look for in an answer:

* ``exit_busy``: on the exit segment with a busy inbox (>= 12 messages), the model held where the expert went on
  and believed it was in the coordination zone; symptom: "coordination zone" in the answer;
* ``yield_nonconflict``: in the coordination zone the model held for vehicles whose real path does not cross its
  own (movements of the V2V claims, ``movements_conflict``); symptom: one of them named as going before me;
* ``queue_false_gap``: queued behind a stopped leader at 8 m or more, the model stopped writing "less than 8 m";
  symptom: that phrase;
* ``zone_hold`` (control): in the zone the expert held for a really conflicting vehicle and the model agreed; a fix
  that teaches "always go" fails here.

Lane merge (``classify_merge``): ``lm_open_gap`` (a mainline vehicle opens a gap where the expert keeps its pace),
``lm_merger_stops`` (a merger stops where the expert merges) and ``lm_gap_ok`` (control: the expert opens a gap too).

usage: python scripts/build_regression_set.py --episode <rollout episode dir> --out <jsonl> [--per-group 60]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.policies.intersection import movements_conflict  # noqa: E402
from src.agents.schema import DecisionStep  # noqa: E402
from src.training.data import BUSY_INBOX, conversation, write_jsonl  # noqa: E402

GO = {"accelerate", "proceed", "maintain_speed"}
HOLD = {"stop", "yield", "decelerate"}
ID = r"((?:ag|bg|lg|em)_[A-Za-z0-9]+_\d+)"
QUEUE_STOP = re.compile(r"Wait in the queue behind the stopped (\S+) \(([\d.]+) m ahead, less than 8 m\)")


def yielded_to(answer: str) -> set[str]:
    """Vehicles the answer lets go first."""
    out: set[str] = set()
    for line in answer.splitlines():
        if "goes before me" in line:
            out |= set(re.findall(ID + r" \(", line)[:1])
        elif "Also before me:" in line or "yield to it" in line:
            out |= set(re.findall(ID, line))
    return out


def claim_moves(trace: dict) -> dict[str, tuple[str, str]]:
    moves = {}
    for m in trace["perception"].get("inbox") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, dict) and c.get("origin") and c.get("destination"):
            moves[m.get("sender")] = (c["origin"], c["destination"])
    return moves


def classify_merge(trace: dict, learner: dict) -> tuple[str, dict] | None:
    """Lane merge (v4, dense traffic): mainline vehicles opening a gap for mergers the expert does not wait for
    (a merger beyond the leader, or one whose pace does not slow me), mergers stopping instead of merging."""
    role = trace["agent"]["role"]
    expert, model = trace["action"]["maneuver"], learner["decision"]["maneuver"]
    if role == "mainline" and expert in ("accelerate", "maintain_speed") and model == "open_gap":
        return "lm_open_gap", {"kind": "maneuver", "maneuver": "open_gap"}
    if role == "merging" and expert == "change_lane_left" and model == "stop":
        return "lm_merger_stops", {"kind": "maneuver", "maneuver": "stop"}
    if role == "mainline" and expert == "open_gap" and model == "open_gap":
        return "lm_gap_ok", {"kind": "none"}
    return None


def classify(trace: dict, learner: dict) -> tuple[str, dict] | None:
    """Group of a decision and the symptom to check, or None."""
    if not learner.get("decision"):
        return None
    if trace["scenario"] == "lane_merge":
        return classify_merge(trace, learner)
    answer = learner["answer"]
    extras = trace["perception"]["road"]["extras"]
    seg = extras.get("segment")
    expert, model = trace["action"]["maneuver"], learner["decision"]["maneuver"]
    inbox = len(trace["perception"].get("inbox") or [])
    if seg == "exit" and inbox >= BUSY_INBOX and expert in GO and model in HOLD and "coordination zone" in answer:
        return "exit_busy", {"kind": "phrase", "phrase": "coordination zone"}
    if seg != "approach":
        return None
    q = QUEUE_STOP.search(answer)
    if q and float(q.group(2)) >= 8.0 and expert in GO and model in HOLD:
        return "queue_false_gap", {"kind": "phrase", "phrase": "less than 8 m"}
    if "coordination zone" not in answer:
        return None
    me = (extras["origin"], extras["destination"])
    moves = claim_moves(trace)
    named = yielded_to(answer)
    real = {v: movements_conflict(me, moves[v]) for v in named if v in moves}
    if expert in GO and model in HOLD and real and not any(real.values()):
        return "yield_nonconflict", {"kind": "yields_to", "ids": sorted(real)}
    expert_text = "\n".join(s["text"] for s in trace["reasoning"]["steps"])
    if expert in HOLD and model in HOLD and real and all(real.values()) and "goes before me" in expert_text:
        return "zone_hold", {"kind": "none"}
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episode", type=Path, required=True, action="append")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=60)
    ap.add_argument("--format", default="cot")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    candidates: dict[str, list[dict]] = {}
    for ep in args.episode:
        learner = {(r["agent_id"], r["step"]): r for r in map(json.loads, open(ep / "learner.jsonl"))}
        for line in open(ep / "traces.jsonl"):
            trace = json.loads(line)
            key = (trace["agent"]["id"], trace["step"])
            if key not in learner:
                continue
            found = classify(trace, learner[key])
            if found is None:
                continue
            group, symptom = found
            record = DecisionStep.model_validate(trace)
            candidates.setdefault(group, []).append({
                "id": f"{trace['episode_id']}/{key[0]}/{key[1]}",
                "group": group,
                "time": trace["time"],
                "inbox": len(trace["perception"].get("inbox") or []),
                "messages": conversation(record, args.format),
                "expert_maneuver": trace["action"]["maneuver"],
                "source_maneuver": learner[key]["decision"]["maneuver"],
                "symptom": symptom,
            })
    rng = random.Random(args.seed)
    rows = []
    for group in sorted(candidates):
        pool = candidates[group]
        rows += sorted(rng.sample(pool, min(args.per_group, len(pool))), key=lambda r: r["id"])
        print(f"{group}: {len(pool)} candidates, {min(args.per_group, len(pool))} kept")
    write_jsonl(args.out, rows)
    print(f"{len(rows)} prompts -> {args.out}", dict(Counter(r["group"] for r in rows)))


if __name__ == "__main__":
    main()
