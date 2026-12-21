"""Share of closed-loop decisions driven by the expert instead of the model, per run, scenario and episode.

In the closed loop every decision of every agent goes through the learned controller
(src/training/controller.py), which logs it in ``learner.jsonl``.  When the answer cannot be used the expert action is
executed instead.  This happens for:

* an invalid answer (``intervention: invalid``), split into a prompt too long for the cache (``answer`` None)
  and an unreadable answer;
* the safety shield (``intervention: safety``): a non-braking answer in a critical situation.

If this share is high, the KPIs of the episode do not measure the model.  Chain-of-thought answers without a closing
``</decision>`` (cut at max_new_tokens or degenerate) are counted too, whether they were executed or not.  Episodes
ended by the stop rule (final_eval --stop-factor) are marked: their KPI is the value at the stop.

usage: python scripts/expert_share.py --out reports/closed_loop/expert_share \
           --run "v3 (harness corretto)=runs/ws_20261211/runs/phi3_closed_loop_intersection/phi3_cot_v3" ...
Each --run is LABEL=DIR, where DIR is a model folder of final_eval (with rollouts/<scenario>/<episode>/learner.jsonl);
LABEL=DIR@SCENARIO keeps only one scenario of that folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.controller import LEARNER_FILE, LearnerStep, read_learner  # noqa: E402

KPI = {"unsignalized_intersection": "time_loss_s", "lane_merge": "time_loss_s", "adaptive_convoy": "gap_error_rms_m"}


def count(steps: list[LearnerStep]) -> dict[str, int]:
    """Decisions by who executed them and why."""
    return {
        "decisions": len(steps),
        "model": sum(s.executed == "learner" for s in steps),
        "expert": sum(s.executed == "expert" for s in steps),
        "too_long": sum(s.intervention == "invalid" and s.answer is None for s in steps),
        "invalid": sum(s.intervention == "invalid" and s.answer is not None for s in steps),
        "shield": sum(s.intervention == "safety" for s in steps),
        # cot answers (<reasoning>...<decision>...</decision>) left open; bare-JSON instruct answers have no tags
        "unclosed": sum(s.answer is not None and "<reasoning>" in s.answer and "</decision>" not in s.answer
                        for s in steps),
    }


def add(total: dict[str, int], part: dict[str, int]) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0) + value


def episodes(model_dir: Path, scenario: str = "*") -> list[tuple[str, str, Path]]:
    """(scenario, episode, folder) of every episode with a learner.jsonl."""
    return sorted((p.parent.parent.name, p.parent.name, p.parent)
                  for p in (model_dir / "rollouts").glob(f"{scenario}/*/{LEARNER_FILE}"))


def scan(label: str, model_dir: Path, only: str = "*") -> list[dict]:
    rows = []
    for scenario, episode, folder in episodes(model_dir, only):
        c = count(read_learner(folder / LEARNER_FILE))
        meta_path = folder / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        kpi = KPI.get(scenario)
        rows.append({"run": label, "scenario": scenario, "episode": episode, **c,
                     "kpi": kpi, "kpi_value": meta.get("metrics", {}).get("scenario", {}).get(kpi),
                     "stopped": meta.get("metrics", {}).get("stopped")})
    return rows


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f} %" if whole else "-"


def table(rows: list[dict]) -> list[str]:
    lines = ["| run | scenario | episode | decisions | model | expert | of which: invalid / prompt too long / shield "
             "| without </decision> | KPI |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        kpi = f"{r['kpi']} {r['kpi_value']}" if r.get("kpi_value") is not None else "-"
        if r.get("stopped"):
            s = r["stopped"]
            kpi += f" (stopped at {s['sim_time_s']} s: {s['kpi']} >= {s['value']})"
        lines.append(f"| {r['run']} | {r['scenario']} | {r['episode']} | {r['decisions']} | "
                     f"{pct(r['model'], r['decisions'])} | {pct(r['expert'], r['decisions'])} | "
                     f"{r['invalid']} / {r['too_long']} / {r['shield']} | {r['unclosed']} | {kpi} |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--out", type=Path, required=True, help="output path without extension (.md and .json)")
    args = parser.parse_args()

    episode_rows, total_rows = [], []
    for spec in args.run:
        label, _, folder = spec.partition("=")
        folder, _, only = folder.partition("@")
        model_dir = Path(folder)
        if not (model_dir / "rollouts").is_dir():
            parser.error(f"{model_dir}: no rollouts folder")
        rows = scan(label, model_dir, only or "*")
        if not rows:
            parser.error(f"{model_dir}: no {LEARNER_FILE}")
        episode_rows += rows
        for scenario in sorted({r["scenario"] for r in rows}):
            total: dict[str, int] = {}
            for r in rows:
                if r["scenario"] == scenario:
                    add(total, {k: r[k] for k in ("decisions", "model", "expert", "too_long", "invalid",
                                                  "shield", "unclosed")})
            n = sum(r["scenario"] == scenario for r in rows)
            total_rows.append({"run": label, "scenario": scenario, "episode": f"{n} episodes", **total,
                               "kpi": None, "kpi_value": None, "source": str(model_dir)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(
        json.dumps({"totals": total_rows, "episodes": episode_rows}, indent=2), encoding="utf-8")
    md = ["# Decisions driven by the expert in the closed loop", "",
          "Source: `learner.jsonl` of every episode (scripts/expert_share.py).",
          "Expert = the model's answer was replaced by the expert action: invalid answer, prompt too long for the "
          "cache, or safety shield.", "",
          "## Per run and scenario", "", *table(total_rows), "", "## Per episode", "", *table(episode_rows), ""]
    args.out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(table(total_rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
