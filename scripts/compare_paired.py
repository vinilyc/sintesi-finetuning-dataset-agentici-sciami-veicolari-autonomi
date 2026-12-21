"""Paired comparison of two models on the frozen evaluation prompts, only where both prompts fit the cache.

A model trained with the conflict feature sees longer prompts (src/dataset/formats.py conflict_feature): a
prompt that no longer fits is answered by nobody and scored as wrong, so on the full sets the new model would
lose accuracy for the length alone.  Every comparison here keeps only the items both models answered
(answer not None) and reports how many were dropped.  McNemar exact test on the discordant pairs.

usage: python scripts/compare_paired.py --a phi3_cot_v3 --b phi3_cot_v3_t18c [--out runs/compare_v3_t18c.json]
  benchmark answers from reports/benchmark/<label>, regression answers from
  runs/regression_v4_intersection/<label>, references from data/benchmarks and the regression prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_regression import score as regression_score, summarize as regression_summary  # noqa: E402
from src.dataset.formats import parse_answer  # noqa: E402
from src.training.data import read_jsonl  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def answers(path: Path, key: str = "text") -> dict[str, str | None]:
    return {r["id"]: r[key] for r in read_jsonl(path)}


def maneuver(text: str | None) -> str | None:
    try:
        return parse_answer(text)[1]["maneuver"]
    except Exception:  # noqa: BLE001 - unparsable = wrong
        return None


def paired(groups: dict[str, list[tuple[bool, bool]]]) -> dict[str, dict]:
    out = {}
    for g, xs in groups.items():
        only_a = sum(a and not b for a, b in xs)
        only_b = sum(b and not a for a, b in xs)
        out[g] = {"n": len(xs), "acc_a": round(sum(a for a, _ in xs) / len(xs), 3),
                  "acc_b": round(sum(b for _, b in xs) / len(xs), 3), "only_a": only_a, "only_b": only_b,
                  "p": round(mcnemar(only_a, only_b), 4)}
    return out


def fit_ids(a: dict, b: dict) -> tuple[list[str], dict[str, int]]:
    ids = sorted(set(a) & set(b))
    keep = [i for i in ids if a[i] is not None and b[i] is not None]
    return keep, {"items": len(ids), "too_long_a": sum(a[i] is None for i in ids),
                  "too_long_b": sum(b[i] is None for i in ids), "compared": len(keep)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference label")
    ap.add_argument("--b", required=True, help="candidate label")
    ap.add_argument("--bench", type=Path, default=PROJECT_ROOT / "reports" / "benchmark")
    ap.add_argument("--regression", type=Path, default=PROJECT_ROOT / "runs" / "regression_v4_intersection")
    ap.add_argument("--action-samples", type=Path,
                    default=PROJECT_ROOT / "data" / "benchmarks" / "action" / "samples.jsonl")
    ap.add_argument("--exclude-domain", type=Path,
                    help="JSON with 'ids': domain questions left out of every group but 'all incl. excluded' (e.g. "
                         "questions about a claim the V2V cap removes from the prompt)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result: dict = {"a": args.a, "b": args.b}

    # action benchmark: maneuver accuracy against the frozen samples
    A, B = (answers(args.bench / x / "action_responses.jsonl") for x in (args.a, args.b))
    ids, counts = fit_ids(A, B)
    samples = {s["id"]: s for s in read_jsonl(args.action_samples)}
    groups: dict[str, list] = defaultdict(list)
    for i in ids:
        ref = maneuver(samples[i]["messages"][-1]["content"])
        pair = (maneuver(A[i]) == ref, maneuver(B[i]) == ref)
        groups["all"].append(pair)
        groups[i.split("_seed")[0]].append(pair)
    result["action"] = {**counts, "groups": paired(groups)}

    # domain benchmark: correct per question, per type and dimension
    A, B = (answers(args.bench / x / "responses.jsonl") for x in (args.a, args.b))
    ids, counts = fit_ids(A, B)
    sa, sb = ({r["id"]: r for r in read_jsonl(args.bench / x / "scores.jsonl")} for x in (args.a, args.b))
    excluded = set(json.loads(args.exclude_domain.read_text(encoding="utf-8"))["ids"]) if args.exclude_domain else set()
    groups = defaultdict(list)
    for i in ids:
        pair = (bool(sa[i]["correct"]), bool(sb[i]["correct"]))
        if excluded:
            groups["all incl. excluded"].append(pair)
            if i in excluded:
                continue
        groups["all"].append(pair)
        groups[sa[i]["dimension"]].append(pair)
        groups[sa[i]["type"]].append(pair)
        if sa[i]["type"] != "S2":  # S2 asks the side of a claim, which the conflict feature prints
            groups["all but S2"].append(pair)
    result["domain"] = {**counts, "excluded": len(excluded & set(ids)), "groups": paired(groups)}

    # intersection regression prompts: the scores of scripts/eval_regression.py on the common fitting prompts
    A, B = (answers(args.regression / x / "responses.jsonl", "answer") for x in (args.a, args.b))
    ids, counts = fit_ids(A, B)
    prompts = {r["id"]: r for r in read_jsonl(args.regression / "prompts.jsonl")}
    result["regression"] = {**counts, **{k: regression_summary([regression_score(prompts[i], ans[i]) for i in ids])
                                         for k, ans in (("a", A), ("b", B))}}

    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    for part in ("action", "domain"):
        r = result[part]
        print(f"\n{part}: {r['items']} items, too long A {r['too_long_a']}, B {r['too_long_b']}, compared {r['compared']}"
              + (f", excluded {r['excluded']}" if r.get("excluded") else ""))
        print(f"  {'group':28} {'n':>5} {'acc A':>6} {'acc B':>6} {'only A':>6} {'only B':>6} {'p':>7}")
        for g, s in r["groups"].items():
            print(f"  {g:28} {s['n']:>5} {s['acc_a']:6.3f} {s['acc_b']:6.3f} {s['only_a']:>6} {s['only_b']:>6} {s['p']:7.4f}")
    r = result["regression"]
    print(f"\nregression: {r['items']} prompts, too long A {r['too_long_a']}, B {r['too_long_b']}, compared {r['compared']}")
    for g in r["a"]:
        print(f"  {g:20} A {r['a'][g]}\n  {'':20} B {r['b'][g]}")


if __name__ == "__main__":
    main()
