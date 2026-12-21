"""Checks of a new reasoning version of the dataset (now 1.8.0 -> 1.9.0): same decisions, correct new texts.

1. identity: every record of the new raw traces equals the old one except the text of the reasoning steps
   (perception, belief, options, decision, action, outcome, metadata);
2. conflicts: at the intersection, every claim named in a reasoning line is said to conflict (or not) with my
   path exactly as ``movements_conflict`` decides, from the movements of the claims in the record's inbox/memory
   text; the side map of my path matches ``side_map``;
3. arithmetic: the yield speed line (sqrt(2 x b x (d - 1)), min with the desired speed) and the car-following
   line (target = min(F, desired)) recomputed from the printed values; the action of a yield equals the printed
   target;
4. moments and lengths: moments of the train split and of the decision subset of a training config, answer and
   conversation lengths in tokens, answers that would be cut at inference per moment (optional, with --tokenizer).

Writes ``<out>/validation.md`` and ``<out>/validation.json``; exit code 1 if a check of 1-3 fails.

    python scripts/validate_reasoning.py --old data/backup/raw_1.8.0 --new data/raw --processed data/processed \
        --config configs/training_phi3_v6.yaml --baseline data/backup/processed_1.7.0 \
        --tokenizer microsoft/Phi-3-mini-4k-instruct --out reports/quality/dataset_1_9
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.policies.intersection import _IN, _OUT, movements_conflict, side_map, side_of  # noqa: E402
from src.dataset.moments import ROUTINE  # noqa: E402

MOVE = r"([NESW])->([NESW])"
PATH = re.compile(rf"My path {MOVE}: (left .*?; right .*?)\. A path from one side")
NOT_CONFLICTING = re.compile(r"Not conflicting: (.*)\.$")
FREE_ITEM = re.compile(r"((?:ag|bg)_\w+) \(([NESW]) and ([NESW]) both on my (left|right)\)")
INFER = re.compile(rf"((?:ag|bg)_\w+) \({MOVE}, ETA [^;)]*; (crosses: ([NESW]) on my (left|right), ([NESW]) on my "
                   rf"(left|right)|merges: also exits to ([NESW]))\)")
GROUP = re.compile(r"(?:I also go before|I should also go before|Also before me:) (.*?), (?:all )?conflicting "
                   r"with my path")
GROUP_ITEM = re.compile(r"((?:ag|bg)_\w+) \(ETA ")
YIELD = re.compile(r"Yield speed: sqrt\(2 x ([\d.]+) x \(([\d.]+) - 1\)\) = ([\d.]+) m/s stops me 1 m before the "
                   r"line; target = min\(([\d.]+), ([\d.]+)\) = ([\d.]+) m/s \(now ([\d.]+) m/s\)")
FOLLOW = re.compile(r"Following (\S+): its speed \+ \(gap - safe gap\) / ([\d.]+) s = ([\d.]+) \+ \(([\d.]+) - "
                    r"([\d.]+)\) / [\d.]+ = (-?[\d.]+) m/s; target = min\((-?[\d.]+), my desired speed ([\d.]+)\) = "
                    r"(-?[\d.]+) m/s")


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol + 1e-9


def lines_of(record: dict) -> list[str]:
    return [s["text"] for s in record["reasoning"]["steps"]]


def claims_of(record: dict) -> dict[str, tuple[str, str]]:
    """Movements announced in the crossing claims the agent knows (inbox and remembered messages)."""
    found = {}
    msgs = list(record["perception"].get("inbox", [])) + list((record.get("belief") or {}).get("remembered", []))
    for m in msgs:
        c = m.get("content") or {}
        if m.get("topic") == "crossing" and c.get("origin") and c.get("destination"):
            found[m["sender"]] = (c["origin"], c["destination"])
    return found


def check_identity(old: Path, new: Path, report: dict) -> None:
    c = Counter()
    fields = Counter()
    for ep in sorted(old.glob("*/*/traces.jsonl")):
        other = new / ep.relative_to(old)
        if not other.exists():
            c["missing_episodes"] += 1
            continue
        la, lb = ep.read_text(encoding="utf-8").splitlines(), other.read_text(encoding="utf-8").splitlines()
        if len(la) != len(lb):
            c["length_mismatch"] += 1
            continue
        for x, y in zip(la, lb):
            ra, rb = json.loads(x), json.loads(y)
            c["records"] += 1
            if ra["reasoning"].pop("steps") != rb["reasoning"].pop("steps"):
                c["reasoning_text_changed"] += 1
            for k in ra:
                if ra[k] != rb.get(k):
                    fields[k] += 1
        ma = json.loads((ep.parent / "metadata.json").read_text(encoding="utf-8"))
        mb = json.loads((other.parent / "metadata.json").read_text(encoding="utf-8"))
        ma.pop("created_at", None)
        mb.pop("created_at", None)
        if ma != mb:
            c["metadata_changed"] += 1
    report["identity"] = {**c, "other_fields_changed": dict(fields),
                          "ok": not fields and not c["metadata_changed"] and not c["missing_episodes"]
                          and not c["length_mismatch"] and c["records"] > 0}


def check_texts(new: Path, report: dict) -> None:
    c = Counter()
    errors: list[str] = []

    def bad(kind: str, where: str, text: str) -> None:
        c[f"error_{kind}"] += 1
        if len(errors) < 20:
            errors.append(f"{kind} {where}: {text[:240]}")

    for ep in sorted(new.glob("*/*/traces.jsonl")):
        for n, line in enumerate(ep.read_text(encoding="utf-8").splitlines()):
            r = json.loads(line)
            where = f"{ep.parent.name}#{n}"
            texts = lines_of(r)
            joined = "\n".join(texts)
            for f in FOLLOW.finditer(joined):
                c["follow_lines"] += 1
                lead_v, gap, safe, free = float(f[3]), float(f[4]), float(f[5]), float(f[6])
                if not close(free, lead_v + (gap - safe) / float(f[2]), 0.1) or float(f[7]) != free:
                    bad("follow_formula", where, f[0])
                if not close(float(f[9]), min(free, float(f[8])), 0.051):
                    bad("follow_min", where, f[0])
            if r["scenario"] != "unsignalized_intersection":
                continue
            agent = r["agent"]["id"]
            me = None
            known = claims_of(r)
            for t in texts:
                m = PATH.search(t)
                if m:
                    c["side_maps"] += 1
                    me = (m[1], m[2])
                    if m[3] != side_map(me):
                        bad("side_map", where, t)
            if me is None:
                continue
            for t in texts:
                fm = NOT_CONFLICTING.search(t)
                if fm:
                    for item in FREE_ITEM.finditer(fm[1]):
                        c["free_claims"] += 1
                        mv = known.get(item[1])
                        if mv is None:
                            c["free_claims_unverifiable"] += 1
                        elif mv != (item[2], item[3]) or movements_conflict(me, mv):
                            bad("free_claim", where, t)
                for item in INFER.finditer(t):
                    c["conflicting_claims"] += 1
                    mv = (item[2], item[3])
                    if not movements_conflict(me, mv):
                        bad("conflict_claim", where, t)
                    if item[4].startswith("merges") and mv[1] != me[1]:
                        bad("merge_claim", where, t)
                    if item[4].startswith("crosses") and (
                            (item[5], item[7]) != mv or item[6] != side_of(me, _IN[mv[0]])
                            or item[8] != side_of(me, _OUT[mv[1]])):
                        bad("cross_sides", where, t)
                    if known.get(item[1]) not in (None, mv):
                        bad("claim_movement", where, t)
                g = GROUP.search(t)
                if g:
                    for item in GROUP_ITEM.finditer(g[1]):
                        c["grouped_claims"] += 1
                        mv = known.get(item[1])
                        if mv is None:
                            c["grouped_claims_unverifiable"] += 1
                        elif not movements_conflict(me, mv):
                            bad("grouped_claim", where, t)
                y = YIELD.search(t)
                if y:
                    c["yield_lines"] += 1
                    b, d, ready, cruise, ready2, target, now = map(float, y.groups())
                    if not close(ready, math.sqrt(2 * b * max(d - 1, 0.0)), 0.06) or ready2 != ready:
                        bad("yield_formula", where, t)
                    if not close(target, min(cruise, ready), 0.051):
                        bad("yield_min", where, t)
                    if r["action"]["maneuver"] == "yield":
                        c["yield_decisions_with_line"] += 1
                        if not close(r["action"]["target_speed"], target, 0.051):
                            bad("yield_action", where, t)
                    if not close(now, r["perception"]["ego"]["speed"], 0.051):
                        bad("yield_now", where, t)
            if r["action"]["maneuver"] == "yield" and "Yield speed:" not in joined \
                    and "I am in the coordination zone" in joined:
                c["zone_yields_without_line"] += 1
            if agent in known:
                c["own_claim_in_inbox"] += 1
    errs = {k: v for k, v in c.items() if k.startswith("error_")}
    report["texts"] = {"counts": dict(c), "errors": errors, "ok": not errs}


def check_moments(processed: Path, config: Path | None, baseline: Path | None, tokenizer: str | None,
                  report: dict) -> None:
    from src.training.config import load_training_config
    from src.training.data import read_jsonl, stratified_subsample, subsample

    rows = read_jsonl(processed / "cot" / "train.jsonl")
    out: dict = {"train_rows": len(rows),
                 "train_moments": dict(Counter(f"{r['meta']['scenario']}/{r['meta'].get('moment', ROUTINE)}"
                                               for r in rows).most_common())}
    subsets = {}
    if config is not None:
        cfg = load_training_config(config)
        sft = cfg.sft
        sub = (stratified_subsample(rows, sft.max_samples, sft.seed, sft.moment_quota, sft.scenario_shares,
                                    sft.moment_episode_share, sft.state_floors)
               if sft.moment_quota else subsample(rows, sft.max_samples, sft.seed))
        subsets["new"] = sub
    if baseline is not None:
        old = read_jsonl(baseline / "cot" / "train.jsonl")
        from src.dataset.moments import moment_of_text
        old_sub = subsample(old, 12000, 42)
        for r in old_sub:  # the moment of a 1.7.0 row, from its answer (same phrases)
            r["meta"]["moment"] = moment_of_text(r["meta"]["scenario"], r["messages"][2]["content"])
        subsets["baseline"] = old_sub
    for name, sub in subsets.items():
        out[f"{name}_subset"] = {
            "rows": len(sub),
            "scenarios": dict(Counter(r["meta"]["scenario"] for r in sub)),
            "moments": {f"{s}/{m}": n for (s, m), n in sorted(Counter(
                (r["meta"]["scenario"], r["meta"].get("moment", ROUTINE)) for r in sub).items())},
        }
    if tokenizer and subsets:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer)
        for name, sub in subsets.items():
            lengths = [len(tok(r["messages"][2]["content"])["input_ids"]) for r in sub]
            ans = sorted(lengths)
            tot = sorted(len(tok.apply_chat_template(r["messages"], tokenize=True, return_dict=False)) for r in sub)
            q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
            # cut at inference: answer over max_new_tokens (1024) with a prompt that fits (cache 4096 - 1024)
            cut: Counter = Counter()
            for r, a in zip(sub, lengths):
                if a > 1024 and len(tok.apply_chat_template(r["messages"][:2], tokenize=True,
                                                            add_generation_prompt=True)) <= 3072:
                    cut[f"{r['meta']['scenario']}/{r['meta'].get('moment', ROUTINE)}"] += 1
            out[f"{name}_subset"]["tokens"] = {
                "answer_p50": q(ans, 0.5), "answer_p95": q(ans, 0.95), "answer_p99": q(ans, 0.99),
                "answer_max": ans[-1], "answers_over_1024": sum(a > 1024 for a in ans),
                "conversation_p50": q(tot, 0.5), "conversation_max": tot[-1],
                "conversations_over_4096": sum(t > 4096 for t in tot),
                "cut_at_inference": sum(cut.values()), "cut_at_inference_by_moment": dict(sorted(cut.items()))}
    report["moments"] = out


def markdown(report: dict) -> str:
    idt, txt = report["identity"], report["texts"]
    md = ["# Validazione del ragionamento 1.9.0", "",
          f"Esito: **{'OK' if idt['ok'] and txt['ok'] else 'ERRORI'}**", "",
          "## 1. Stesse decisioni", "",
          f"- record confrontati: {idt.get('records', 0)}; testo del ragionamento cambiato in "
          f"{idt.get('reasoning_text_changed', 0)}",
          f"- altri campi diversi: {idt['other_fields_changed'] or 'nessuno'}; metadati diversi: "
          f"{idt.get('metadata_changed', 0)}", "",
          "## 2-3. Testi nuovi ricalcolati", ""]
    md += [f"- {k}: {v}" for k, v in sorted(txt["counts"].items())]
    if txt["errors"]:
        md += ["", "Errori (primi 20):", ""] + [f"- `{e}`" for e in txt["errors"]]
    mo = report.get("moments")
    if mo:
        md += ["", "## 4. Momenti e lunghezze", "", f"Righe di train: {mo['train_rows']}", ""]
        for name in ("baseline_subset", "new_subset"):
            if name in mo:
                s = mo[name]
                md += [f"### {name}", "", f"- scenari: {s['scenarios']}"]
                if "tokens" in s:
                    md.append(f"- token: {s['tokens']}")
                md += ["", "| scenario/momento | righe |", "|---|---:|"]
                md += [f"| {k} | {v} |" for k, v in s["moments"].items()]
                md.append("")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--processed", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--baseline", type=Path, help="processed dir of the previous version (12 000 of v2/v3)")
    ap.add_argument("--tokenizer")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report: dict = {}
    check_identity(args.old, args.new, report)
    check_texts(args.new, report)
    if args.processed:
        check_moments(args.processed, args.config, args.baseline, args.tokenizer, report)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "validation.md").write_text(markdown(report), encoding="utf-8")
    ok = report["identity"]["ok"] and report["texts"]["ok"]
    print(markdown(report)[:3000])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
