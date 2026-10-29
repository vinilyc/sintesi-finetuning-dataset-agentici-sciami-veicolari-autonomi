"""Stage `validate`: quality metrics, quality gates and report of the dataset (objective O4).

Writes <report>/metrics.json, <report>/report.md and <report>/figures/*.png.
Exits with status 1 when a quality gate fails (use --no-fail to only report).

Examples:
    python scripts/validate_dataset.py
    python scripts/validate_dataset.py --raw data/raw_pilot --processed data/processed_pilot --report reports/pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.formats import FORMATS  # noqa: E402
from src.dataset.io import iter_episodes  # noqa: E402
from src.dataset.quality import QualityAccumulator, evaluate, processed_metrics  # noqa: E402
from src.dataset.report import make_figures, render_markdown  # noqa: E402
from src.simulation.scenarios import SCENARIOS, load_config  # noqa: E402
from src.utils.config import CONFIG_DIR, PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "quality.yaml")
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--processed", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "quality")
    parser.add_argument("--no-fail", action="store_true", help="always exit 0")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        qcfg = yaml.safe_load(f)
    expected_edge_cases = {name: sorted(load_config(name).edge_cases) for name in SCENARIOS}
    acc = QualityAccumulator(qcfg.get("expected_maneuvers"), expected_edge_cases)
    for i, episode in enumerate(iter_episodes(args.raw), 1):
        acc.add(episode)
        if i % 50 == 0:
            print(f"[{i}] episodes analysed")

    formats = [f for f in FORMATS if (args.processed / f).exists()]
    by_format = {f: processed_metrics(args.processed, f, seed=qcfg.get("seed", 0)) for f in formats}
    primary = qcfg.get("primary_format", "cot")
    metrics = {
        "raw": acc.metrics(),
        "processed": by_format.get(primary) or next(iter(by_format.values()), {}),
        "processed_by_format": {f: {k: m[k] for k in ("answer_parse_rate", "leakage_episodes")}
                                for f, m in by_format.items()},
    }
    checks = evaluate(metrics, qcfg["checks"])
    metrics["checks"] = {"passed": all(c["passed"] for c in checks), "n_passed": sum(c["passed"] for c in checks),
                         "n_checks": len(checks)}

    args.report.mkdir(parents=True, exist_ok=True)
    series = {name: stats.series() for name, stats in acc.per_scenario.items()}
    threshold = qcfg["checks"].get("raw.overall.consistency.outcome_agreement_rate", {}).get("min")
    figures = make_figures(metrics, series, args.report / "figures", threshold)
    stats_path = args.processed / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else \
        {"per_scenario": {}, "config": {"formats": formats, "split": {}, "seed": None, "balance": {}}}
    (args.report / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.report / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (args.report / "report.md").write_text(render_markdown(metrics, checks, figures, stats), encoding="utf-8")

    failed = [c for c in checks if not c["passed"]]
    print(f"{len(checks) - len(failed)}/{len(checks)} quality checks passed -> {args.report / 'report.md'}")
    for c in failed:
        bounds = ", ".join(f"{k}={c[k]}" for k in ("min", "max") if k in c)
        print(f"  FAILED {c['metric']} = {c['value']} ({bounds})")
    if failed and not args.no_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
