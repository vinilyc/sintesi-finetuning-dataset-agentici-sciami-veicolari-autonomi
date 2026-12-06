"""Systematic checks of a question-answering dataset against its previous version (qa 3.0.0 against 2.0.0).

Every label of the version 3.0.0 types (P8-P11 and the contrast P2/P10) is recomputed from the **rendered prompt
text** with code that does not use src/dataset/qa.py: the sides from the printed heading and the arm bearings,
the distances with an independent integration of the motion, the entry rules from the printed Memory, sensors
and crossing messages.  The observed entry of P11 is recomputed from the raw episode (data/raw).

Checks: format of every row, qa2 rows unchanged in qa3, episode split (train/val only, none of the benchmark),
duplicates and near duplicates, wording against the benchmark, distributions old vs new, spatial and kinematic
recomputation, consistency of reasoning and answer, and (with --determinability) how many T5-like scenes of
each split the printed fields determine.

Example:
    python scripts/validate_qa.py --new data/qa3 --old data/backup/qa2_2.0.0 --determinability --out reports/quality/qa3/validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

KINDS = ("observe", "assess_risk", "recall", "infer_intent", "communicate", "consider_options", "decide")
BODY = re.compile(r"^<reasoning>\n((?:\[(?:" + "|".join(KINDS) + r")\] [^\n]+\n)+)</reasoning>\n<answer>(\{.*\})</answer>$")
BEARING = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}  # where each arm lies, seen from the junction centre
SIDES = ("right", "left", "opposite")
ARMS = ("N", "E", "S", "W")
V3 = ("P8", "P9", "P10", "P11")
BENCH_WORDING = {"S2": "Seen from your approach, does {v} come towards the intersection from your right, from your "
                       "left or from the opposite arm?",
                 "T5": "Will you enter the intersection within the next 3 s?"}


# --------------------------------------------------------------------------- #
# Reading the rendered prompt
# --------------------------------------------------------------------------- #

def user_text(row: dict[str, Any]) -> str:
    return row["messages"][1]["content"]


def question_of(text: str) -> str:
    return re.search(r"\nQuestion: ([^\n]*)", text).group(1)


def options_of(text: str) -> list[str]:
    return re.search(r"\nOptions: ([^\n]*)", text).group(1).split(", ")


def scene_of(text: str) -> str:
    return text.split("\n\nQuestion:")[0]


def num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return None if m is None or m.group(1) == "n/a" else float(m.group(1))


def context(text: str) -> dict[str, str]:
    m = re.search(r"\nContext: ([^\n]*)", text)
    return dict(kv.split("=", 1) for kv in m.group(1).split(", ")) if m else {}


def crossing_messages(text: str) -> list[dict[str, Any]]:
    """Crossing messages of the inbox (age 0) and of the memory (printed age), with their sender and content."""
    out = []
    section = "other"
    for line in text.split("\n"):
        if line.startswith("V2V inbox"):
            section = "inbox"
        elif line.startswith("Memory:"):
            section = "memory"
        m = re.match(r"- (?:(sent|received) ([\d.]+) s ago: )?\[[^\]]+\] (\S+) -> \S+: (\w+)/crossing (\{.*\})$", line)
        if m and section in ("inbox", "memory"):
            way, age, sender = m.group(1), float(m.group(2) or 0.0), m.group(3)
            out.append({"sender": sender, "age": age, "own": way == "sent", "content": json.loads(m.group(5))})
    return out


def lead_of(text: str) -> dict[str, Any] | None:
    m = re.search(r"\n- (\S+) \[lead\] (?:gap (-?[\d.]+) m|alongside \(overlap ([\d.]+) m\)|distance [\d.]+ m)"
                  r"[^\n]*?, speed ([\d.]+|n/a) m/s", text)
    if not m:
        return None
    gap = float(m.group(2)) if m.group(2) is not None else -float(m.group(3)) if m.group(3) is not None else None
    return {"id": m.group(1), "gap": gap, "speed": float(m.group(4))}


# --------------------------------------------------------------------------- #
# Independent recomputations
# --------------------------------------------------------------------------- #

def side_by_bearing(heading: float, other_arm: str) -> str | None:
    """Where a vehicle coming from ``other_arm`` appears to a driver heading ``heading`` deg (0 north, clockwise)."""
    rel = (BEARING[other_arm] - heading) % 360.0
    for target, side in ((90.0, "right"), (270.0, "left"), (0.0, "opposite")):
        if min(abs(rel - target), 360 - abs(rel - target)) < 20.0:
            return side
    return None


def distance_travelled(v: float, a: float, h: float, dt: float = 1e-3) -> float:
    """Step-by-step integration of the motion at constant acceleration; a braking vehicle stays at rest."""
    x, t = 0.0, 0.0
    while t < h - 1e-12:
        step = min(dt, h - t)
        if a < 0 and v + a * step <= 0:  # comes to rest within this step
            return x + v * v / (-2 * a)
        x += v * step + 0.5 * a * step * step
        v, t = v + a * step, t + step
    return x


def conflict(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """Paths as chords of the junction circle (entry lane, exit lane, clockwise, right-hand traffic)."""
    if a[0] == b[0]:
        return False
    if a[1] == b[1]:
        return True
    pos_in, pos_out = {"N": 0, "E": 2, "S": 4, "W": 6}, {"N": 1, "E": 3, "S": 5, "W": 7}

    def between(p, q, x):
        return 0 < (x - p) % 8 < (q - p) % 8
    p, q = pos_in[a[0]], pos_out[a[1]]
    return between(p, q, pos_in[b[0]]) != between(p, q, pos_out[b[1]])


def horizon_of(question: str) -> float:
    return float(re.search(r"(\d+(?:\.\d+)?) (?:s\b|seconds)", question).group(1))


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

def check_format(row: dict[str, Any], restate: bool) -> list[str]:
    errs = []
    if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"]:
        errs.append("roles")
    body = BODY.match(row["messages"][2]["content"])
    if body is None:
        return errs + ["assistant format"]
    answer = json.loads(body.group(2)).get("answer")
    if answer != row["answer"]:
        errs.append("answer field differs from the row")
    if answer not in options_of(user_text(row)):
        errs.append("answer not among the options")
    steps = body.group(1).splitlines()
    if restate and not steps[0].startswith("[observe] Asked: "):
        errs.append("no restated question")
    if not steps[-1].startswith("[decide]"):
        errs.append("last step is not decide")
    return errs


def check_spatial(row: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    text, errs = user_text(row), []
    q, ctx = question_of(text), context(text)
    heading = num(r"heading (-?[\d.]+) deg, position", text)
    mine = ctx.get("origin")
    info = {"my_origin": mine}
    expected_heading = (BEARING[mine] + 180.0) % 360.0  # the direction of travel on the arm I came from
    info["segment"] = ctx.get("segment")
    on_approach = ctx.get("segment") == "approach"
    if row["type"] == "P8" and not on_approach:
        errs.append(f"P8 asked on segment {ctx.get('segment')}")
    if on_approach and (heading is None
                        or min(abs(heading - expected_heading), 360 - abs(heading - expected_heading)) > 20.0):
        errs.append(f"ego heading {heading} not that of a vehicle coming from {mine}")
    if not on_approach and "the reference stays the arm I came from" not in row["messages"][2]["content"]:
        errs.append("past the line without saying that the reference is the arm I came from")
    if row["type"] == "P8":
        arms = set(re.findall(r"(?<![\w])([NESW])(?![\w])", q))
        if mine not in arms or len(arms) != 2:
            errs.append(f"P8 question arms {sorted(arms)} do not contain Context origin={mine} and one other arm")
        other = next(iter(arms - {mine}), None)
        info["other"] = other
    else:  # P9: the latest crossing message of the vehicle named in the question
        v = next(s for s in {m["sender"] for m in crossing_messages(text)} if re.search(rf"\b{re.escape(s)}\b", q))
        msgs = [m for m in crossing_messages(text) if m["sender"] == v and not m["own"]]
        origins = {m["content"].get("origin") for m in msgs}
        if len(origins) != 1:
            errs.append(f"{v} announces origins {origins}")
        other = origins.pop() if origins else None
        info.update({"other": other, "vehicle": v,
                     "id_names_arm": re.match(rf"ag_(?:sync_)?{other}(?:_|$)", v) is not None})
        if row["id"].removesuffix("-ct").endswith("-nid") and re.search(r"\b(?:ag|bg)_", text):
            errs.append("neutral-id scene still prints a simulation id")
    if other is None or other == mine:
        return errs + ["no other arm / same arm"], info
    side = side_by_bearing(expected_heading, other)
    info["side"] = side
    if row["answer"] != side:
        errs.append(f"answer {row['answer']} but geometry gives {side} ({mine} -> {other})")
    if row["answer"] in ARMS:
        errs.append("a side question answered with an arm")
    reasoning = row["messages"][2]["content"]
    if f" {other} is the arm on my {side}" not in reasoning and not (side == "opposite" and f"{other} is the arm opposite me" in reasoning):
        errs.append("reasoning does not state the arm on the side")
    return errs, info


def check_reach(row: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    text, errs = user_text(row), []
    q = question_of(text)
    v = num(r"Ego: speed ([\d.]+) m/s", text)
    a = num(r"acceleration (-?[\d.]+) m/s\^2", text)
    lane_end = "end of your lane" in q and "approach" not in q
    d = num(r"distance to lane end ([\d.]+|n/a)", text) if lane_end else num(r"distance to junction ([\d.]+|n/a)", text)
    h = horizon_of(q)
    s = distance_travelled(v, a, h)
    info = {"v": v, "a": a, "d": d, "h": h, "s": round(s, 2), "regime": None}
    if d is None:
        return errs + ["no distance printed"], info
    stops = a < 0 and v + a * h < 0
    info["regime"] = "stopping" if stops else "braking" if a <= -0.1 else "accelerating" if a >= 0.1 else "constant"
    if abs(s - d) < 1.0 - 0.06:
        errs.append(f"near tie {s:.2f} vs {d}")
    if row["answer"] != ("yes" if s >= d else "no"):
        errs.append(f"answer {row['answer']} but {s:.2f} m vs {d} m")
    reasoning = row["messages"][2]["content"]
    shown = [float(x) for x in re.findall(r"= (-?[\d.]+) m\.", reasoning)]
    if not shown or abs(shown[-1] - s) > 0.06:
        errs.append(f"reasoning distance {shown[-1] if shown else None} vs {s:.2f}")
    if stops and "I stop after" not in reasoning:
        errs.append("braking to rest without the stop")
    if not stops and "I stop after" in reasoning:
        errs.append("stop computed for a vehicle that does not stop")
    return errs, info


RIGHT = {"N": "W", "E": "N", "S": "E", "W": "S"}  # the arm on the right of one entering from the key


def goes_first(o: dict[str, Any], me: dict[str, Any]) -> bool | None:
    """Whether the claim ``o`` precedes mine by the protocol of the thesis (committed, emergency, waiting >= 5 s,
    ETA more than 1 s earlier, right-hand rule); None for a tie that only the vehicle ids would break."""
    if bool(o.get("committed")) != bool(me.get("committed")):
        return bool(o.get("committed"))
    if bool(o.get("emergency")) != bool(me.get("emergency")):
        return bool(o.get("emergency"))
    ow, mw = float(o.get("waited") or 0.0), float(me.get("waited") or 0.0)
    if (ow >= 5.0) != (mw >= 5.0):
        return ow >= 5.0
    if ow >= 5.0 and abs(ow - mw) > 1.0:
        return ow > mw
    if abs(o["eta"] - me["eta"]) > 1.0:
        return o["eta"] < me["eta"]
    if RIGHT[me["origin"]] == o["origin"]:
        return True
    if RIGHT[o["origin"]] == me["origin"]:
        return False
    return None


def entry_rule_from_text(text: str, h: float) -> tuple[str, str] | None:
    v = num(r"Ego: speed ([\d.]+) m/s", text)
    a = num(r"acceleration (-?[\d.]+) m/s\^2", text)
    d = num(r"distance to junction ([\d.]+|n/a)", text)
    s = round(distance_travelled(v, a, h), 1)
    committed = "committed=true" in text.split("Memory:")[-1]
    if committed:
        return ("committed", "yes") if s >= d + 1.0 else None
    lead = lead_of(text)
    lead_before = lead is not None and lead["gap"] is not None and lead["gap"] < d
    if lead_before and lead["gap"] >= 0 and lead["speed"] < 0.5:
        return "queue", "no"
    if s <= d - 10.0:
        return "far-short", "no"
    if v < 0.5 or lead_before:
        return None
    ctx = context(text)
    mine = (ctx.get("origin"), ctx.get("destination"))
    msgs = crossing_messages(text)
    own = [m for m in msgs if m["own"] and isinstance(m["content"].get("eta"), (int, float))
           and m["content"].get("origin") in ARMS]
    if not own or None in mine:
        return None
    me = min(own, key=lambda m: m["age"])["content"]
    latest: dict[str, dict] = {}
    for m in msgs:
        if not m["own"] and (m["sender"] not in latest or m["age"] < latest[m["sender"]]["age"]):
            latest[m["sender"]] = m
    first, blockers, tie = 0, 0, False
    for m in latest.values():
        c = m["content"]
        if m["age"] > 1.5 or c.get("status") == "cleared" or c.get("origin") not in ARMS \
                or c.get("destination") not in ARMS or not isinstance(c.get("eta"), (int, float)) \
                or not conflict(mine, (c["origin"], c["destination"])):
            continue
        g = goes_first(c, me)
        tie |= g is None  # decided only by the ids: no free path
        if g:
            first += 1
            blockers += not c.get("committed") and c["eta"] < me["eta"] - 1.0
    if blockers and me.get("status") == "approaching" and s < d + 5.0 and abs(s - d) >= 1.0:
        return "yield", "no"
    sensed = re.search(r"\n- \S+ \[other\]", text) is not None
    if not first and not tie and not sensed and d < round(v * v / 9.0 + 2.0 + 1e-9, 2) and s >= d + 1.0:
        return "free", "yes"
    return None


def check_entry(row: dict[str, Any], raw: Path | None, cache: dict) -> tuple[list[str], dict[str, Any]]:
    text, errs = user_text(row), []
    q = question_of(text)
    h = horizon_of(q)
    rule = entry_rule_from_text(text, h)
    info = {"h": h, "rule": rule and rule[0]}
    if rule is None:
        errs.append("not determined by the printed fields")
    elif rule[1] != row["answer"]:
        errs.append(f"rule {rule} against the label {row['answer']}")
    asked = re.search(r"\[observe\] Asked: ([^\n]*)", row["messages"][2]["content"]).group(1)
    if "enter the intersection" not in asked or "not crossing it" not in asked:
        errs.append("restated question does not say entering")
    if raw is not None:  # the observed label, from the episode
        from src.benchmark import questions as Q
        from src.dataset.io import load_episode
        agent = re.search(r"\nAgent: (\S+),", text).group(1)
        t = num(r"\nTime: ([\d.]+) s", text)
        eid = row["episode_id"]
        if eid not in cache:
            cache.clear()
            ep = load_episode(raw / eid.rsplit("_seed", 1)[0] / eid)
            cache[eid] = {(x.agent.id, round(x.time * 10)): x for x in ep.records}
        index = cache[eid]
        r = index.get((agent, round(t * 10)))
        if r is None:
            errs.append("scene not found in the raw episode")
        else:
            c = Q.t5_junction_entry(r, None, future=lambda dt: index.get((agent, round((t + dt) * 10))), horizon=h)
            if c is None or c.answer != row["answer"]:
                errs.append(f"observed entry {c and c.answer} differs from the label {row['answer']}")
    return errs, info


# --------------------------------------------------------------------------- #

def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def digest(x: Any) -> str:
    return hashlib.md5(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def jaccard(a: str, b: str) -> float:
    x, y = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return len(x & y) / max(1, len(x | y))


def validate(new_dir: Path, old_dir: Path, raw: Path | None, splits: Path, benchmark: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {"new": str(new_dir), "old": str(old_dir)}
    episodes = json.loads(splits.read_text(encoding="utf-8"))["episodes"]
    bench = load(benchmark) if benchmark and benchmark.exists() else []
    bench_scenes = {(q["episode_id"], q["agent_id"], q["step"]) for q in bench}
    cue_tables: dict[str, dict] = {}  # the single-cue predictors fitted on train, scored on val
    for split in ("train", "val"):
        new, old = load(new_dir / f"{split}.jsonl"), load(old_dir / f"{split}.jsonl")
        res: dict[str, Any] = {"rows_old": len(old), "rows_new": len(new)}
        by_id_new = {r["id"]: r for r in new}
        res["unique_ids"] = len(by_id_new) == len(new)
        old_ids = {r["id"] for r in old}
        res["old_rows_kept_identical"] = sum(digest(r) == digest(by_id_new.get(r["id"])) for r in old)
        res["old_rows_missing_or_changed"] = [r["id"] for r in old if digest(r) != digest(by_id_new.get(r["id"]))][:20]
        added = [r for r in new if r["id"] not in old_ids]
        res["rows_added"] = len(added)
        res["rows_removed"] = len(old_ids - set(by_id_new))
        # split and contamination
        res["episodes_not_in_split"] = sorted({r["episode_id"] for r in new if episodes[r["episode_id"]]["split"] != split})
        res["test_episodes_used"] = sorted({r["episode_id"] for r in new if episodes[r["episode_id"]]["split"] == "test"})
        res["benchmark_scenes_reused"] = 0  # the scene ids are in the row id: qa-<type>-<episode>-<agent>-<step>
        for r in added:
            m = re.match(r"qa-\w+?-(.+_seed\d+)-(.+)-(\d+)(?:-nid)?(?:-c[ft])?$", r["id"])
            if m and (m.group(1), m.group(2), int(m.group(3))) in bench_scenes:
                res["benchmark_scenes_reused"] += 1
        # format of every row
        fmt = Counter()
        for r in new:
            for e in check_format(r, restate=True):
                fmt[(r["type"], e)] += 1
        res["format_errors"] = {f"{t}: {e}": n for (t, e), n in fmt.items()}
        # duplicates
        full = Counter(digest(r["messages"]) for r in new)
        qa_pairs = Counter(digest([user_text(r), r["answer"]]) for r in new)
        shape = Counter(re.sub(r"\d+(\.\d+)?", "#", user_text(r)) + r["answer"] for r in added)
        scene_type = Counter((r["type"], scene_of(user_text(r))) for r in new)
        res["duplicates"] = {"identical_rows": sum(n - 1 for n in full.values() if n > 1),
                             "identical_prompt_and_answer": sum(n - 1 for n in qa_pairs.values() if n > 1),
                             "added_same_text_up_to_numbers": sum(n - 1 for n in shape.values() if n > 1),
                             "same_scene_same_type": sum(n - 1 for n in scene_type.values() if n > 1),
                             "same_scene_contrast_pairs": sum(1 for r in new if r["kind"] == "contrast")}
        # near duplicates: same type, agent and episode within 3 s
        near = 0
        seen: dict[tuple, list[int]] = defaultdict(list)
        for r in added:
            m = re.match(r"qa-(\w+?)-(.+_seed\d+)-(.+)-(\d+)", r["id"])
            key = (m.group(1), m.group(2), m.group(3))
            st = int(m.group(4))
            near += any(abs(st - s0) <= 6 for s0 in seen[key])
            seen[key].append(st)
        res["duplicates"]["added_same_agent_type_within_3s"] = near
        # wording against the benchmark
        sims = [max(jaccard(question_of(user_text(r)), w) for w in BENCH_WORDING.values()) for r in added]
        res["benchmark_wording"] = {"identical": sum(question_of(user_text(r)) in BENCH_WORDING.values() for r in added),
                                    "max_jaccard": round(max(sims), 3) if sims else None,
                                    "jaccard_over_0.6": sum(s > 0.6 for s in sims)}
        # recomputation of the new types
        errors, dist = Counter(), defaultdict(Counter)
        examples: dict[str, list] = defaultdict(list)
        cache: dict = {}
        for r in added:
            t = r["type"] + ("-contrast" if r["kind"] == "contrast" else "")
            if r["type"] in ("P8", "P9"):
                errs, info = check_spatial(r)
                dist[t + " config"][f"{info['my_origin']}-{info.get('side')}"] += 1
                if r["type"] == "P9":
                    dist["P9 id names the arm"][str(info.get("id_names_arm"))] += 1
            elif r["type"] == "P2":
                text = user_text(r)
                v = next(s for s in {m["sender"] for m in crossing_messages(text)}
                         if re.search(rf"\b{re.escape(s)}\b", question_of(text)))
                origins = {m["content"]["origin"] for m in crossing_messages(text) if m["sender"] == v}
                errs = [] if origins == {r["answer"]} else [f"P2 contrast answer {r['answer']} vs {origins}"]
                twin_id = r["id"].replace("qa-P2-", "qa-P9-").removesuffix("-ct")
                twin = by_id_new.get(twin_id)
                if twin is None or scene_of(user_text(twin)) != scene_of(text):
                    errs.append("contrast without its P9 scene")
                elif twin["answer"] == r["answer"]:
                    errs.append("contrast with the same answer")
            elif r["type"] == "P10":
                errs, info = check_reach(r)
                dist[t + " regime"][f"{r['answer']}-{info['regime']}"] += 1
                dist[t + " horizon"][f"{info['h']:g} s"] += 1
                dist[t + " scenario"][r["scenario"]] += 1
                if r["kind"] == "contrast":
                    twin = by_id_new.get(r["id"].replace("qa-P10-", "qa-P11-").removesuffix("-ct"))
                    if twin is None or scene_of(user_text(twin)) != scene_of(user_text(r)):
                        errs.append("contrast without its P11 scene")
                    else:
                        dist["P10/P11 contrast: reach vs entry"][f"reach {r['answer']} / entry {twin['answer']}"] += 1
            elif r["type"] == "P11":
                errs, info = check_entry(r, raw, cache)
                dist[t + " rule"][f"{r['answer']}-{info['rule']}"] += 1
                dist[t + " horizon"][f"{info['h']:g} s"] += 1
            else:
                errs = [f"unexpected added type {r['type']}"]
            dist[t + " answer"][r["answer"]] += 1
            dist[t + " wording"][" ".join(re.sub(r"\b(?:ag|bg|veh)_\w+", "<id>", question_of(user_text(r))).split()[:4])] += 1
            for e in errs:
                key = f"{t}: {re.sub(r'[-\d.]+', '#', e)}"
                errors[key] += 1
                if len(examples[key]) < 3:
                    examples[key].append({"id": r["id"], "error": e})
        originals = [r for r in added if r["kind"] == "original"]
        res["shortcuts"] = shortcuts(originals, fitted=cue_tables if split == "val" else None,
                                     tables=cue_tables if split == "train" else None)
        res["recomputation_errors"] = dict(errors)
        res["recomputation_examples"] = dict(examples)
        res["distributions_added"] = {k: dict(sorted(v.items())) for k, v in sorted(dist.items())}
        res["types_old"] = dict(sorted(Counter(r["type"] for r in old).items()))
        res["types_new"] = dict(sorted(Counter(r["type"] for r in new).items()))
        res["kinds_new"] = dict(Counter(r["kind"] for r in new))
        res["answers_old"] = {t: dict(Counter(r["answer"] for r in old if r["type"] == t)) for t in sorted(res["types_old"])
                              if t not in ("S1", "P3")}
        out[split] = res
    return out


def majority_table(pairs: list[tuple[Any, str]]) -> dict[Any, Counter]:
    by: dict[Any, Counter] = defaultdict(Counter)
    for cue, answer in pairs:
        by[cue][answer] += 1
    return by


def majority_accuracy(pairs: list[tuple[Any, str]], fitted: dict[Any, Counter] | None = None) -> float | None:
    """Accuracy of the best predictor that sees only the cue: the majority answer of each cue value, fitted on
    ``pairs`` themselves or (``fitted``, from train) on other rows, so that a small split does not overfit."""
    if not pairs:
        return None
    table = fitted if fitted is not None else majority_table(pairs)
    overall = Counter(a for c in table.values() for a in c.elements()).most_common(1)[0][0]
    hits = sum((table[c].most_common(1)[0][0] if c in table and table[c] else overall) == a for c, a in pairs)
    return round(hits / len(pairs), 3)


def best_threshold(pairs: list[tuple[float, str]]) -> tuple[float, bool]:
    """The threshold t and direction of the rule "yes iff x >= t" (or "x < t") most accurate on ``pairs``."""
    xs = sorted({x for x, _ in pairs})
    cuts = [xs[0] - 1.0] + [(a + b) / 2 for a, b in zip(xs, xs[1:])] + [xs[-1] + 1.0]
    best = (-1.0, 0.0, True)
    for t in cuts:
        for up in (True, False):
            acc = sum(((x >= t) == up) == (a == "yes") for x, a in pairs)
            if acc > best[0]:
                best = (acc, t, up)
    return best[1], best[2]


def threshold_accuracy(pairs: list[tuple[float, str]], rule: tuple[float, bool]) -> float:
    t, up = rule
    return round(sum(((x >= t) == up) == (a == "yes") for x, a in pairs) / len(pairs), 3)


def shortcuts(rows: list[dict[str, Any]], fitted: dict[str, dict] | None = None,
              tables: dict[str, dict] | None = None) -> dict[str, Any]:
    """How far a single surface cue predicts the answer of the new questions (flag above 0.75; chance 0.5 for
    yes/no, 1/3 for the sides).  A cue that predicts the answer would let the model skip the procedure."""
    cues: dict[str, list] = defaultdict(list)
    for r in rows:
        t, q, a = r["type"], question_of(user_text(r)), r["answer"]
        if t in ("P10", "P11"):
            cues[f"{t}: horizon"].append((horizon_of(q), a))
            cues[f"{t}: wording"].append((q.split(" ")[0] + " " + q.split(" ")[1], a))
            cues[f"{t}: speed bucket"].append((int(num(r"Ego: speed ([\d.]+) m/s", user_text(r)) // 3), a))
            cues[f"{t}: distance bucket"].append((int((num(r"distance to junction ([\d.]+|n/a)", user_text(r))
                                                     or num(r"distance to lane end ([\d.]+|n/a)", user_text(r)) or 0) // 5), a))
        if t == "P11":
            cues["P11: Memory committed"].append(("committed=true" in user_text(r).split("Memory:")[-1], a))
        if t in ("P10", "P11"):  # continuous cues: the best threshold, the way a model could use them
            v = num(r"Ego: speed ([\d.]+) m/s", user_text(r))
            acc = num(r"acceleration (-?[\d.]+) m/s\^2", user_text(r))
            d = (num(r"distance to junction ([\d.]+|n/a)", user_text(r)) if t == "P11" or "approach" in q
                 else num(r"distance to lane end ([\d.]+|n/a)", user_text(r)))
            h = horizon_of(q)
            margin_key = (f"{t}: kinematic margin reach - d (threshold)" if t == "P11" else
                          f"{t}: kinematic margin reach - d (threshold, the answer by definition)")
            cues[margin_key].append((distance_travelled(v, acc, h) - d, a))
            if t == "P11":  # where the policy commits: inside the stopping distance
                cues["P11: within the stopping distance d < v^2/9 + 2"].append((d < v * v / 9.0 + 2.0, a))
            cues[f"{t}: distance (threshold)"].append((d, a))
            cues[f"{t}: d / (v x H) (threshold)"].append((d / max(v * h, 0.01), a))
        if t in ("P8", "P9"):
            cues[f"{t}: my arm"].append((context(user_text(r)).get("origin"), a))
            cues[f"{t}: wording"].append((q.split(" ")[0] + " " + q.split(" ")[1], a))
        if t == "P9":
            v = next(s for s in {m["sender"] for m in crossing_messages(user_text(r))} if re.search(rf"\b{re.escape(s)}\b", q))
            m = re.match(r"ag_(?:sync_)?([NESW])(?:_|$)", v)
            mine = context(user_text(r)).get("origin")
            guess = None
            if m and mine in BEARING and m.group(1) != mine:
                guess = side_by_bearing((BEARING[mine] + 180.0) % 360.0, m.group(1))
            cues["P9: side read from the id (no message)"].append((guess, a))
            cues["P9: id names the arm"].append((m is not None, "named" if m else "neutral"))
    out = {}
    for k, pairs in sorted(cues.items()):
        if k == "P9: id names the arm":
            out["P9: share of ids naming the arm"] = round(sum(p[0] for p in pairs) / len(pairs), 3)
            continue
        if "(threshold" in k:
            rule = (fitted or {}).get(k) or best_threshold(pairs)
            if tables is not None:
                tables[k] = rule
            out[k] = threshold_accuracy(pairs, rule)
            continue
        if k == "P9: side read from the id (no message)":
            out[k] = round(sum(g == a for g, a in pairs) / len(pairs), 3)  # a fixed rule, not a fitted majority
            continue
        if tables is not None:
            tables[k] = majority_table(pairs)
        out[k] = majority_accuracy(pairs, (fitted or {}).get(k))
    return out


def determinability(raw: Path, splits: Path) -> dict[str, Any]:
    """How many T5-like scenes (approaching, <= 50 m) each rule determines, and its precision, per split/horizon."""
    from src.benchmark import questions as Q
    from src.dataset.io import load_episode
    from src.dataset.qa import entry_evidence, split_episodes
    out = {}
    for split in ("train", "val", "test"):
        eps = [e for e in split_episodes(splits, split) if "intersection" in e]
        for h in (2.0, 3.0):
            stats = defaultdict(Counter)
            for eid in eps:
                ep = load_episode(raw / eid.rsplit("_seed", 1)[0] / eid)
                for r, c in Q.candidates(ep.records, 7, h, {"T5"}).get("T5", []):
                    why = entry_evidence(r, h)
                    rule = why["rule"] if why else "undetermined"
                    stats[rule][("ok" if why and why["prediction"] == c.answer else "wrong" if why else c.answer)] += 1
            total = sum(sum(c.values()) for c in stats.values())
            out[f"{split} {h:g} s"] = {
                "scenes": total,
                "rules": {k: {"n": sum(c.values()), "share": round(sum(c.values()) / total, 3),
                              **({"precision": round(c["ok"] / (c["ok"] + c["wrong"]), 4)} if k != "undetermined" else
                                 {"observed_yes": c["yes"], "observed_no": c["no"]})}
                          for k, c in sorted(stats.items())}}
    return out


def benchmark_t5(raw: Path, benchmark: Path) -> dict[str, Any]:
    """On the 150 T5 questions of the benchmark: how many the rules decide (and how well), and the accuracy of
    "the rule where it decides, the kinematics elsewhere" (reach >= d, or with a 2 m margin)."""
    from src.benchmark import questions as Q
    from src.dataset.io import load_episode
    from src.dataset.qa import entry_evidence, travel
    qs = [q for q in load(benchmark) if q["type"] == "T5"]
    rules, kin, kin2, n_und = Counter(), 0, 0, 0
    cache: dict[str, dict] = {}
    for q in qs:
        eid = q["episode_id"]
        if eid not in cache:
            ep = load_episode(raw / eid.rsplit("_seed", 1)[0] / eid)
            cache[eid] = {(x.agent.id, x.step): x for x in ep.records}
        r = cache[eid][(q["agent_id"], q["step"])]
        why = entry_evidence(r, 3.0)
        if why is not None:
            rules[(why["rule"], why["prediction"] == q["answer"])] += 1
            continue
        n_und += 1
        e, d = r.perception.ego, Q._r(r.perception.road.distance_to_junction, 1)
        reach, _ = travel(Q._r(e.speed, 2), Q._r(e.acceleration, 2), 3.0)
        kin += ("yes" if reach >= d else "no") == q["answer"]
        kin2 += ("yes" if reach >= d + 2.0 else "no") == q["answer"]
    right = sum(n for (_, ok), n in rules.items() if ok)
    return {"questions": len(qs), "decided_by_rules": sum(rules.values()), "rules_correct": right,
            "by_rule": {f"{k} {'ok' if ok else 'wrong'}": n for (k, ok), n in sorted(rules.items())},
            "undetermined": n_und, "kinematics_correct_on_undetermined": kin,
            "kinematics_2m_correct_on_undetermined": kin2,
            "rules_then_kinematics": round((right + kin) / len(qs), 3),
            "rules_then_kinematics_2m": round((right + kin2) / len(qs), 3)}


def to_markdown(res: dict[str, Any]) -> str:
    """Summary of the checks (Italian, as the reports of reports/quality)."""
    lines = [f"# Risultati dei controlli: {res['new']} contro {res['old']}", "",
             "Generato da `scripts/validate_qa.py`: ogni etichetta delle righe nuove ricalcolata dal testo del prompt, "
             "con codice indipendente da `src/dataset/qa.py`.", ""]
    for split in ("train", "val"):
        r = res[split]
        d = r["duplicates"]
        lines += [f"## {split}", "", "| controllo | esito |", "|---|---|",
                  f"| righe | {r['rows_old']} -> {r['rows_new']} (+{r['rows_added']}, rimosse {r['rows_removed']}) |",
                  f"| righe di qa2 identiche byte per byte | {r['old_rows_kept_identical']}/{r['rows_old']} |",
                  f"| id univoci | {'sì' if r['unique_ids'] else 'NO'} |",
                  f"| episodi fuori dallo split / di test | {len(r['episodes_not_in_split'])} / {len(r['test_episodes_used'])} |",
                  f"| scene del benchmark riusate | {r['benchmark_scenes_reused']} |",
                  f"| errori di formato (tutte le righe) | {sum(r['format_errors'].values())} |",
                  f"| errori nel ricalcolo delle righe nuove | {sum(r['recomputation_errors'].values())} |",
                  f"| righe identiche / prompt e risposta identici | {d['identical_rows']} / {d['identical_prompt_and_answer']} |",
                  f"| righe nuove uguali a meno dei numeri | {d['added_same_text_up_to_numbers']} |",
                  f"| righe nuove dello stesso veicolo e tipo entro 3 s | {d['added_same_agent_type_within_3s']} |",
                  f"| coppie di contrasto (stessa scena, domanda diversa) | {d['same_scene_contrast_pairs']} |",
                  f"| domande uguali al benchmark / Jaccard massimo con S2-T5 | {r['benchmark_wording']['identical']} / "
                  f"{r['benchmark_wording']['max_jaccard']} |", ""]
        lines += ["Scorciatoie (accuratezza del miglior predittore che vede un solo indizio, " +
                  ("adattato su train e misurato su val" if split == "val" else "adattato e misurato su train") +
                  "; caso 0,5 per sì/no, 0,33 per i lati; segnalato oltre 0,75):", ""]
        lines += [f"- {k}: {v}" + (" **ALTO**" if isinstance(v, float) and v > 0.75 and "share" not in k
                                   and "by definition" not in k else "")
                  for k, v in r["shortcuts"].items()] + [""]
        if r["recomputation_errors"]:
            lines += ["Errori:", ""] + [f"- {k}: {v}" for k, v in r["recomputation_errors"].items()] + [""]
        lines += ["Tipi (prima -> dopo): " + ", ".join(f"{t} {r['types_old'].get(t, 0)} -> {n}"
                                                       for t, n in r["types_new"].items()), "",
                  "Distribuzioni delle righe aggiunte:", ""]
        lines += [f"- **{k}**: " + ", ".join(f"{a} {n}" for a, n in v.items()) for k, v in r["distributions_added"].items()]
        lines.append("")
    if "t5_determinability" in res:
        lines += ["## T5: scene determinate dai campi del prompt (tutte le scene candidate)", "",
                  "| split, orizzonte | scene | regola | quota | precisione / esito osservato |", "|---|---|---|---|---|"]
        for k, v in res["t5_determinability"].items():
            for rule, x in v["rules"].items():
                val = x.get("precision", f"sì {x.get('observed_yes')}, no {x.get('observed_no')}")
                lines.append(f"| {k} | {v['scenes']} | {rule} | {x['share']} | {val} |")
        lines.append("")
    if "benchmark_t5" in res:
        b = res["benchmark_t5"]
        lines += ["## T5 del benchmark: regole e cinematica (solo analisi, il benchmark non è modificato)", "",
                  f"- domande {b['questions']}; decise dalle regole {b['decided_by_rules']}, giuste "
                  f"{b['rules_correct']} ({', '.join(f'{k} {n}' for k, n in b['by_rule'].items())})",
                  f"- indeterminate {b['undetermined']}: la cinematica (raggiungo la linea) ne indovina "
                  f"{b['kinematics_correct_on_undetermined']}, con 2 m di margine "
                  f"{b['kinematics_2m_correct_on_undetermined']}",
                  f"- regole dove decidono, cinematica altrove: {b['rules_then_kinematics']} "
                  f"(con margine di 2 m: {b['rules_then_kinematics_2m']})", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--new", type=Path, default=Path("data/qa3"))
    p.add_argument("--old", type=Path, default=Path("data/backup/qa2_2.0.0"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"), help="raw episodes, for the observed entry of P11")
    p.add_argument("--splits", type=Path, default=Path("data/splits/episodes.json"))
    p.add_argument("--benchmark", type=Path, default=Path("data/benchmarks/domain/questions.jsonl"))
    p.add_argument("--determinability", action="store_true", help="also the T5 rules on train/val/test (slow)")
    p.add_argument("--out", type=Path, default=Path("reports/quality/qa3/validation.json"))
    args = p.parse_args()
    res = validate(args.new, args.old, args.raw if args.raw.exists() else None, args.splits, args.benchmark)
    if args.determinability:
        res["t5_determinability"] = determinability(args.raw, args.splits)
        if args.benchmark.exists():
            res["benchmark_t5"] = benchmark_t5(args.raw, args.benchmark)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    args.out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8")
    bad = 0
    for split in ("train", "val"):
        r = res[split]
        bad += (len(r["old_rows_missing_or_changed"]) + len(r["episodes_not_in_split"]) + len(r["test_episodes_used"])
                + r["benchmark_scenes_reused"] + sum(r["format_errors"].values()) + sum(r["recomputation_errors"].values())
                + r["duplicates"]["identical_rows"] + r["benchmark_wording"]["identical"] + (not r["unique_ids"]))
        print(f"{split}: {r['rows_old']} -> {r['rows_new']} rows (+{r['rows_added']}, -{r['rows_removed']}), "
              f"old rows identical {r['old_rows_kept_identical']}/{r['rows_old']}, format errors "
              f"{sum(r['format_errors'].values())}, recomputation errors {sum(r['recomputation_errors'].values())}, "
              f"duplicates {r['duplicates']}")
    print(f"-> {args.out}; {'OK' if bad == 0 else f'{bad} problems'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
