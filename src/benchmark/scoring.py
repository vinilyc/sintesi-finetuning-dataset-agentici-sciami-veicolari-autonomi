"""Scoring of Chain-of-Thought answers in the perception-reasoning-action scheme.

For every answer three things are measured:

* **correctness**: the option inside ``<answer>{"answer": ...}</answer>`` against the correct one;
* **structure**: the reasoning is a list of typed steps that opens with perception (``observe``/``recall``),
  closes with the action (``decide``) and is followed by the answer block;
* **perception fidelity**: the numbers cited in the perception steps must appear in the scene (same
  value up to the rounding the model used, or converted to km/h), and the vehicles cited must exist.
  It measures grounding (no hallucinated facts), not the correctness of the computations.

Models are compared on the same questions with McNemar's exact test (paired), accuracies are given
with Wilson 95% intervals.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Iterable

PERCEPTION = frozenset({"observe", "recall"})
REASONING = frozenset({"assess_risk", "infer_intent", "communicate", "consider_options"})
ACTION = "decide"
KINDS = PERCEPTION | REASONING | {ACTION}

_BLOCK = re.compile(r"<(reasoning|answer|decision)>\s*(.*?)\s*</\1>", re.S)
_STEP = re.compile(r"^\[(\w+)\]\s*(.+)$")  # the trained syntax: [observe] text
# Other spellings of a typed step (untrained models): "observe: text", "- observe: text", "**observe**: text"
_LOOSE_STEP = re.compile(r"^(?:[-*]\s*|\d+[.)]\s*)?(?:\*\*)?\[?(\w+)\]?(?:\*\*)?\s*[:\-]\s*(.+)$")
_LOOSE_ANSWER = re.compile(r"\{\s*\"answer\"\s*:\s*\"([^\"]*)\"\s*\}")
VEHICLE_ID = re.compile(r"\b(?:ag|bg)_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*")  # agents (ag_) and background (bg_)
_MSG_ID = re.compile(r"#\d+")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _answer_json(raw: str) -> str | None:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(value, dict) and isinstance(value.get("answer"), (str, int, float)):
        return str(value["answer"])
    return None


def parse(text: str | None, options: list[str]) -> dict[str, Any]:
    """Answer, steps and structure of one response.

    ``answer`` is the option given (canonical spelling) or None; ``answer_source`` tells where it was found:
    ``answer`` (the requested block), ``decision`` (the training block) or ``loose`` (a bare JSON).
    """
    out: dict[str, Any] = {"answer": None, "answer_source": None, "raw_answer": None, "steps": [],
                           "untyped_lines": 0, "loose_steps": 0, "structure_ok": False, "format_exact": False}
    if text is None:
        out["answer_source"] = "too_long"
        return out
    blocks: dict[str, str] = {}
    for tag, body in _BLOCK.findall(text):
        blocks.setdefault(tag, body)
    raw, source = None, None
    for tag in ("answer", "decision"):
        if tag in blocks and (raw := _answer_json(blocks[tag])) is not None:
            source = tag
            break
    if raw is None and (m := _LOOSE_ANSWER.findall(text)):
        raw, source = m[-1], "loose"
    out["raw_answer"], out["answer_source"] = raw, source
    if raw is not None:
        canon = {o.strip().lower(): o for o in options}
        out["answer"] = canon.get(raw.strip().lower())
    for line in blocks.get("reasoning", "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _STEP.match(line)
        if m and m.group(1) in KINDS:
            out["steps"].append((m.group(1), m.group(2)))
            continue
        m = _LOOSE_STEP.match(line)
        if m and m.group(1).lower() in KINDS:
            out["steps"].append((m.group(1).lower(), m.group(2)))
            out["loose_steps"] += 1
        else:
            out["untyped_lines"] += 1
    kinds = [k for k, _ in out["steps"]]
    # structure: perception first, action last, every line a typed step, answer in its block
    out["structure_ok"] = bool(kinds) and out["untyped_lines"] == 0 and kinds[0] in PERCEPTION \
        and kinds[-1] == ACTION and source == "answer"
    out["format_exact"] = out["structure_ok"] and out["loose_steps"] == 0  # also the trained [kind] syntax
    return out


def _numbers(text: str) -> list[str]:
    return _NUMBER.findall(_MSG_ID.sub(" ", VEHICLE_ID.sub(" ", text)))


def _matches(cited: str, scene: list[float]) -> bool:
    x = float(cited)
    decimals = len(cited.split(".")[1]) if "." in cited else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    return any(abs(x - y) <= tol + 0.005 or abs(x - 3.6 * y) <= tol + 0.05 for y in scene)


def fidelity(steps: list[tuple[str, str]], scene: str) -> dict[str, Any]:
    """Grounding of the perception steps in the scene (the user prompt, question and options included)."""
    perceived = " ".join(text for kind, text in steps if kind in PERCEPTION)
    scene_numbers = [float(n) for n in _numbers(scene)]
    cited = _numbers(perceived)
    ids = set(VEHICLE_ID.findall(perceived))
    known = set(VEHICLE_ID.findall(scene))
    return {
        "numbers": len(cited),
        "numbers_grounded": sum(_matches(c, scene_numbers) for c in cited),
        "vehicles": len(ids),
        "vehicles_unknown": sorted(ids - known),
    }


def score(question: dict[str, Any], text: str | None) -> dict[str, Any]:
    p = parse(text, question["options"])
    fid = fidelity(p["steps"], question["messages"][-1]["content"])
    return {
        "id": question["id"], "type": question["type"], "dimension": question["dimension"],
        "block": question["block"], "scenario": question["scenario"],
        "answer": p["answer"], "raw_answer": p["raw_answer"], "answer_source": p["answer_source"],
        "correct": p["answer"] == question["answer"], "parsed": p["answer"] is not None,
        "structure_ok": p["structure_ok"], "format_exact": p["format_exact"], "steps": len(p["steps"]),
        "perception_steps": sum(k in PERCEPTION for k, _ in p["steps"]), **fid,
    }


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(centre - half, 4), round(centre + half, 4)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value: b, c = discordant pairs (only A right, only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    cited = sum(r["numbers"] for r in rows)
    return {
        "n": n,
        "accuracy": round(k / n, 4) if n else None,
        "ci95": wilson(k, n),
        "parse_rate": round(sum(r["parsed"] for r in rows) / n, 4) if n else None,
        "structure_rate": round(sum(r["structure_ok"] for r in rows) / n, 4) if n else None,
        "format_exact_rate": round(sum(r["format_exact"] for r in rows) / n, 4) if n else None,
        "perception_fidelity": round(sum(r["numbers_grounded"] for r in rows) / cited, 4) if cited else None,
        "unknown_vehicle_rate": round(sum(bool(r["vehicles_unknown"]) for r in rows) / n, 4) if n else None,
    }


# Question types with question-answering samples in the multi-task fine-tuning (dataset 1.7.0, src/dataset/qa.py):
# ``training:trained`` / ``training:held_out`` separate a learned procedure (it transfers to the held-out types)
# from a learned answer format.  The same split is reported for every model, also those trained without them.
QA_TRAIN_TYPES = ("S1", "S3", "T1", "T2")


def groups(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list] = defaultdict(list)
    for r in rows:
        out["all"].append(r)
        for key in ("type", "dimension", "block", "scenario"):
            out[f"{key}:{r[key]}"].append(r)
        out[f"training:{'trained' if r['type'] in QA_TRAIN_TYPES else 'held_out'}"].append(r)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {name: _group(rs) for name, rs in sorted(groups(rows).items())}


def compare(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired comparison of model B against model A on the questions both answered (same ids)."""
    by_id = {r["id"]: r for r in a}
    pairs = [(by_id[r["id"]], r) for r in b if r["id"] in by_id]
    out = {}
    for name, rs in sorted(groups(rb for _, rb in pairs).items()):
        ids = {r["id"] for r in rs}
        sel = [(x, y) for x, y in pairs if y["id"] in ids]
        only_a = sum(x["correct"] and not y["correct"] for x, y in sel)
        only_b = sum(y["correct"] and not x["correct"] for x, y in sel)
        n = len(sel)
        out[name] = {
            "n": n, "accuracy_a": round(sum(x["correct"] for x, _ in sel) / n, 4),
            "accuracy_b": round(sum(y["correct"] for _, y in sel) / n, 4),
            "only_a_correct": only_a, "only_b_correct": only_b, "p_mcnemar": round(mcnemar_exact(only_a, only_b), 5),
        }
    return out
