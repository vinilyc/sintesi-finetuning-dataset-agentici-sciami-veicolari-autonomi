"""Answer the regression prompts of scripts/build_regression_set.py with a model and score them per group.

Per group: holds where the expert goes on (the failure of the source model), maneuver class agreement with the
expert (go / hold), the symptom rate and invalid answers.  For the controls (``zone_hold``, ``lm_gap_ok``) a hold is correct.
Greedy decoding as in the closed loop.  Writes responses.jsonl and summary.json in --out.

usage: python scripts/eval_regression.py --prompts runs/regression_v4_intersection/prompts.jsonl \
           --adapter models/phi3_cot_v3_round_00/adapter --out runs/regression_v4_intersection/phi3_cot_v3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.formats import parse_answer  # noqa: E402
from src.training.config import load_training_config  # noqa: E402
from src.training.data import read_jsonl, with_view, write_jsonl  # noqa: E402

GO = {"accelerate", "proceed", "maintain_speed", "change_lane_left"}
HOLD = {"stop", "yield", "decelerate", "open_gap"}  # open_gap: slowing down for a merger
ID = r"((?:ag|bg|lg|em)_[A-Za-z0-9]+_\d+)"


def yielded_to(answer: str) -> set[str]:
    out: set[str] = set()
    for line in answer.splitlines():
        if "goes before me" in line:
            out |= set(re.findall(ID + r" \(", line)[:1])
        elif "Also before me:" in line or "yield to it" in line:
            out |= set(re.findall(ID, line))
    return out


def score(row: dict, answer: str | None) -> dict:
    out = {"id": row["id"], "group": row["group"], "expert": row["expert_maneuver"], "maneuver": None,
           "valid": False, "symptom": False}
    if answer is None:
        return out
    try:
        _, decision = parse_answer(answer)
        out["maneuver"] = decision["maneuver"]
        out["valid"] = True
    except Exception:  # noqa: BLE001 - any unparsable answer is invalid
        pass
    s = row["symptom"]
    if s["kind"] == "phrase":
        out["symptom"] = s["phrase"] in answer
    elif s["kind"] == "maneuver":
        out["symptom"] = out["maneuver"] == s["maneuver"]
    elif s["kind"] == "yields_to":
        out["symptom"] = bool(yielded_to(answer) & set(s["ids"]))
    return out


def summarize(scores: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in scores:
        groups[s["group"]].append(s)
    out = {}
    for g, xs in sorted(groups.items()):
        n = len(xs)
        valid = [x for x in xs if x["valid"]]
        same_class = sum((x["maneuver"] in GO) == (x["expert"] in GO) for x in valid)
        wrong_hold = sum(x["expert"] in GO and x["maneuver"] in HOLD for x in valid)
        out[g] = {"n": n, "invalid": n - len(valid), "class_agreement": round(same_class / n, 3),
                  "wrong_hold": wrong_hold, "symptom": sum(x["symptom"] for x in xs)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/training_phi3_v4.yaml"))
    ap.add_argument("--max-batch", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=24, help="prompts per progress line / partial save")
    args = ap.parse_args()
    cfg = load_training_config(args.config)
    if args.max_batch:
        cfg.inference.max_batch = args.max_batch
    rows = read_jsonl(args.prompts)
    from src.training.inference import DecisionModel
    model = DecisionModel(cfg.model.base, args.adapter, cfg.inference)
    args.out.mkdir(parents=True, exist_ok=True)
    # answers are appended in chunks to a partial file, with a progress line per chunk: a long run can be followed
    # (tail the log or count the lines) and resumes from the partial file after a crash
    partial = args.out / "responses.partial.jsonl"
    done = {r["id"]: r["answer"] for r in read_jsonl(partial)} if partial.exists() else {}
    todo = [r for r in rows if r["id"] not in done]
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(done)}/{len(rows)} already answered, {len(todo)} to go", flush=True)
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start:start + args.chunk]
        out = model.complete([with_view(r["messages"], cfg.model.conflict_feature, cfg.model.v2v_cap,
                                        cfg.model.leader_moving) for r in chunk])
        with partial.open("a", encoding="utf-8") as f:
            for r, a in zip(chunk, out):
                done[r["id"]] = a
                f.write(json.dumps({"id": r["id"], "group": r["group"], "answer": a}) + "\n")
        n = start + len(chunk)
        eta = (time.time() - t0) / n * (len(todo) - n)
        print(f"[{time.strftime('%H:%M:%S')}] {len(done)}/{len(rows)} answered, "
              f"{sum(a is None for a in out)} prompts too long in this chunk, eta {eta / 60:.0f} min", flush=True)
    answers = [done[r["id"]] for r in rows]
    write_jsonl(args.out / "responses.jsonl", [{"id": r["id"], "group": r["group"], "answer": a}
                                               for r, a in zip(rows, answers)])
    scores = [score(r, a) for r, a in zip(rows, answers)]
    write_jsonl(args.out / "scores.jsonl", scores)
    summary = {"prompts": str(args.prompts), "adapter": str(args.adapter), "groups": summarize(scores)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    partial.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
