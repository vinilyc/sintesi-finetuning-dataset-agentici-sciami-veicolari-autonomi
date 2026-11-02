"""Self-improvement report: Markdown + figures from ``rounds.json`` and the benchmarks of every round."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.dataset.report import MUTED, SERIES, TEXT_SECONDARY, _label, _style  # noqa: E402
from src.training.loop import BENCHMARK_FILE  # noqa: E402


def _benchmarks(root: Path, state: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads((root / f"round_{r['round']:02d}" / BENCHMARK_FILE).read_text(encoding="utf-8"))
            for r in state["rounds"]]


def fig_rounds(state: dict[str, Any], path: Path) -> None:
    """Benchmark score and agreement per round; rejected candidates are hollow markers."""
    rounds = [r["round"] for r in state["rounds"]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (key, label) in enumerate((("score", "score (corretto ed eseguito)"),
                                      ("agreement", "accordo con l'esperto"),
                                      ("valid_rate", "risposte valide"))):
        ys = [100 * (r["benchmark"].get(key) or 0) for r in state["rounds"]]
        ax.plot(rounds, ys, color=SERIES[i], linewidth=2, label=label)
        for x, y, r in zip(rounds, ys, state["rounds"]):
            ax.plot(x, y, "o", markersize=8, color=SERIES[i],
                    markerfacecolor=SERIES[i] if r["promoted"] else "white", markeredgewidth=2)
    ax.set_xticks(rounds, [f"round {r}" for r in rounds])
    ax.set_ylabel("% delle decisioni (benchmark)")
    ax.set_title("Auto-miglioramento: benchmark in closed loop", loc="left")
    ax.legend(loc="lower right")
    ax.text(0.0, -0.22, "marcatore vuoto = candidato respinto dal gate", transform=ax.transAxes, fontsize=8,
            color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_scenarios(first: dict[str, Any], last: dict[str, Any], labels: tuple[str, str], path: Path) -> None:
    """Score per scenario: round 0 vs final incumbent."""
    names = list(first["closed_loop"]["scenarios"])
    y = np.arange(len(names))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7, 0.9 + 0.8 * len(names)))
    for i, (bench, label) in enumerate(((first, labels[0]), (last, labels[1]))):
        vals = [100 * (bench["closed_loop"]["scenarios"][n]["score"] or 0) for n in names]
        ax.barh(y + (h / 2 if i == 0 else -h / 2), vals, height=h, color=SERIES[i], label=label)
        for yy, v in zip(y + (h / 2 if i == 0 else -h / 2), vals):
            ax.text(v + 1, yy, f"{v:.1f}", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(y, [_label(n) for n in names])
    ax.set_xlim(0, 105)
    ax.set_xlabel("score (%)")
    ax.set_title("Score per scenario", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1f}"


def _relabeled(cf: dict[str, Any] | None) -> str:
    return "—" if not cf else f"{cf['relabeled']}/{cf['states']}"


def render_markdown(state: dict[str, Any], benchmarks: list[dict[str, Any]], expert: dict[str, Any]) -> str:
    inc = state["incumbent"]
    lines = [
        "# Report di training: fine-tuning e auto-miglioramento",
        "",
        "> Generato da `scripts/self_improve.py` (stage DVC `self_improve`). Benchmark: episodi fissi in closed loop "
        "mai usati per l'addestramento + campione fisso del test split (open loop).",
        "",
        f"Modello in uso (*incumbent*): **round {inc}** — `{state['rounds'][inc]['adapter']}`.",
        "",
        "## Round",
        "",
        "| Round | Score | Accordo (manovra) | Accordo completo | Tempo perso (s/episodio) | Valide | "
        "Interventi shield | Collisioni agenti | Accuratezza open loop | Rietichettati (controfattuale) | "
        "Campioni di training | Esito |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r, bench in zip(state["rounds"], benchmarks):
        b = r["benchmark"]
        safety = [s["intervention_safety_rate"] or 0 for s in bench["closed_loop"]["scenarios"].values()]
        ol = b.get("open_loop", {})
        lines.append(
            f"| {r['round']} | {_pct(b['score'])} | {_pct(b['maneuver_agreement'])} | {_pct(b['agreement'])} | "
            f"{_num(b.get('time_loss_s'))} | {_pct(b['valid_rate'])} | "
            f"{_pct(sum(safety) / len(safety) if safety else None)} | {b['agent_collisions']} | "
            f"{_pct(ol.get('maneuver_accuracy'))} | {_relabeled(r.get('counterfactual'))} | "
            f"{r.get('train_samples', '—')} | "
            f"{'promosso' if r['promoted'] else 'respinto'}: {r['reason']} |")
    lines += ["", "![Round](figures/rounds.png)", "", "## Per scenario (incumbent)", "",
              "| Scenario | Decisioni | Score | Accordo | Accordo messaggi | Interventi (invalid / safety) | "
              "Collisioni agenti |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, s in benchmarks[inc]["closed_loop"]["scenarios"].items():
        lines.append(f"| {_label(name)} | {s['decisions']} | {_pct(s['score'])} | {_pct(s['agreement'])} | "
                     f"{_pct(s['message_agreement'])} | {_pct(s['intervention_invalid_rate'])} / "
                     f"{_pct(s['intervention_safety_rate'])} | {s['agent_collisions']} |")
    lines += ["", "![Scenari](figures/scenarios.png)", "", "## KPI di scenario: modello vs policy esperte", "",
              "Stessi episodi del benchmark guidati dalle policy esperte (riferimento).", "",
              "| Scenario | KPI | Modello | Esperto | Meglio se |", "| --- | --- | --- | --- | --- |"]
    for name, kpis in state.get("kpi_vs_expert", {}).items():
        for kpi, v in kpis.items():
            lines.append(f"| {_label(name)} | `{kpi}` | {v['model']} | {v['expert']} | "
                         f"{'più alto' if v['higher_is_better'] else 'più basso'} |")
    e = expert["closed_loop"]["overall"]
    lines += ["", f"Policy esperte sul benchmark: {e['decisions']} decisioni, {e['agent_collisions']} collisioni "
              f"tra agenti, {e['teleports']} teleport.", ""]
    confusion = benchmarks[inc].get("open_loop", {}).get("confusion", {})
    if confusion:
        lines += ["## Open loop: manovra di riferimento → manovra del modello (incumbent)", "",
                  "| Riferimento | Corrette | Errori più frequenti |", "| --- | --- | --- |"]
        for ref, row in confusion.items():
            total = sum(row.values())
            wrong = sorted(((k, v) for k, v in row.items() if k != ref), key=lambda kv: -kv[1])[:3]
            lines.append(f"| `{ref}` | {row.get(ref, 0)}/{total} | "
                         f"{', '.join(f'`{k}` ({v})' for k, v in wrong) or '—'} |")
    return "\n".join(lines) + "\n"


def write_report(root: Path, out_dir: Path) -> dict[str, Any]:
    """Write ``report.md``, ``metrics.json`` and figures; returns the metrics."""
    state = json.loads((root / "rounds.json").read_text(encoding="utf-8"))
    benchmarks = _benchmarks(root, state)
    expert = json.loads((root / "expert" / BENCHMARK_FILE).read_text(encoding="utf-8"))
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _style()
    fig_rounds(state, figures / "rounds.png")
    inc = state["incumbent"]
    fig_scenarios(benchmarks[0], benchmarks[inc], ("round 0", f"incumbent (round {inc})"), figures / "scenarios.png")
    (out_dir / "report.md").write_text(render_markdown(state, benchmarks, expert), encoding="utf-8")
    metrics = {"incumbent": inc, "rounds": {str(r["round"]): r["benchmark"] for r in state["rounds"]},
               "kpi_vs_expert": state.get("kpi_vs_expert", {})}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
