"""Quality report: Markdown document + static figures (matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference data-viz palette (validated: adjacent CVD dE >= 9.2 for the first three slots).
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

SCENARIO_LABELS = {
    "lane_merge": "Fusione di corsie",
    "unsignalized_intersection": "Incrocio senza semaforo",
    "adaptive_convoy": "Convoglio adattivo",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 8, "font.size": 9, "text.color": TEXT,
    })


def _scenarios(metrics: dict) -> list[str]:
    return list(metrics["raw"]["per_scenario"])


def _label(name: str) -> str:
    return SCENARIO_LABELS.get(name, name)


def fig_maneuvers(metrics: dict, path: Path) -> None:
    """Share of each maneuver per scenario: raw traces vs curated train split (small multiples)."""
    scenarios = _scenarios(metrics)
    train = metrics["processed"]["splits"].get("train", {})
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.2 * len(scenarios), 4.2), squeeze=False)
    for ax, name in zip(axes[0], scenarios):
        raw = metrics["raw"]["per_scenario"][name]["balance"]["maneuver_distribution"]
        cur = train.get("per_scenario_maneuvers", {}).get(name, {})
        labels = sorted(raw, key=lambda k: raw[k])
        y = np.arange(len(labels))
        raw_total, cur_total = sum(raw.values()) or 1, sum(cur.values()) or 1
        h = 0.36
        ax.barh(y + h / 2, [100 * raw[k] / raw_total for k in labels], height=h, color=SERIES[0], label="tracce grezze")
        ax.barh(y - h / 2, [100 * cur.get(k, 0) / cur_total for k in labels], height=h, color=SERIES[1],
                label="train curato")
        ax.set_yticks(y, labels)
        ax.set_xlabel("quota delle decisioni (%)")
        ax.set_title(_label(name), loc="left")
        ax.grid(axis="y", visible=False)
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_risk(metrics: dict, path: Path) -> None:
    scenarios = _scenarios(metrics)
    levels = ["none", "low", "medium", "high", "critical"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(levels))
    w = 0.8 / len(scenarios)
    for i, name in enumerate(scenarios):
        dist = metrics["raw"]["per_scenario"][name]["balance"]["risk_distribution"]
        total = sum(dist.values()) or 1
        ax.bar(x + (i - (len(scenarios) - 1) / 2) * w, [100 * dist.get(k, 0) / total for k in levels],
               width=w * 0.92, color=SERIES[i % len(SERIES)], label=_label(name))
    ax.set_xticks(x, levels)
    ax.set_yscale("log")
    ax.set_ylabel("quota delle decisioni (%, scala log)")
    ax.set_title("Livello di rischio valutato dagli agenti", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_headway(series: dict[str, dict[str, list[float]]], path: Path) -> None:
    scenarios = [s for s in series if series[s]["headway"]]
    if not scenarios:
        return
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.2 * len(scenarios), 3.2), squeeze=False, sharey=True)
    bins = np.linspace(0, 6, 49)
    for i, (ax, name) in enumerate(zip(axes[0], scenarios)):
        values = np.clip(series[name]["headway"], 0, 6)
        ax.hist(values, bins=bins, color=SERIES[i % len(SERIES)], rwidth=0.85,
                weights=np.full(len(values), 100 / len(values)))
        ax.axvline(0.5, color=TEXT_SECONDARY, linewidth=1)
        ax.text(0.45, ax.get_ylim()[1] * 0.92, "0.5 s", color=TEXT_SECONDARY, fontsize=8, ha="right")
        ax.set_title(_label(name), loc="left")
        ax.set_xlabel("time headway dal leader (s)")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("quota delle decisioni (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_agreement(metrics: dict, path: Path, threshold: float | None) -> None:
    rates = metrics["raw"]["overall"]["consistency"]["outcome_agreement_by_maneuver"]
    labels = sorted(rates, key=lambda k: rates[k] or 0)
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(labels) + 1.2))
    values = [100 * (rates[k] or 0) for k in labels]
    ax.barh(labels, values, height=0.55, color=SERIES[0])
    for y, v in enumerate(values):
        ax.text(min(v, 100) + 0.4, y, f"{v:.1f}%", va="center", fontsize=8, color=TEXT_SECONDARY)
    lo = max(0.0, min(values) - 5)
    ax.set_xlim(lo, 104)
    ax.set_xticks([t for t in ax.get_xticks() if lo <= t <= 100])
    ax.spines["bottom"].set_bounds(lo, 100)
    if threshold is not None:
        ax.axvline(100 * threshold, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("decisioni confermate dall'esito osservato (%)")
    ax.set_title("Accordo decisione-esito per manovra", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_edge_cases(metrics: dict, path: Path) -> None:
    scenarios = _scenarios(metrics)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.2 * len(scenarios), 3.2), squeeze=False)
    for i, (ax, name) in enumerate(zip(axes[0], scenarios)):
        counts = metrics["raw"]["per_scenario"][name]["completeness"]["edge_case_episodes"]
        labels = sorted(counts, key=lambda k: counts[k])
        ax.barh(labels, [counts[k] for k in labels], height=0.55, color=SERIES[i % len(SERIES)])
        for y, k in enumerate(labels):
            ax.text(counts[k] + 0.5, y, str(counts[k]), va="center", fontsize=8, color=TEXT_SECONDARY)
        ax.set_title(_label(name), loc="left")
        ax.set_xlabel("episodi in cui è attivo")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_figures(metrics: dict, series: dict, out: Path, agreement_threshold: float | None) -> list[str]:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    jobs = {
        "maneuvers.png": lambda p: fig_maneuvers(metrics, p),
        "risk.png": lambda p: fig_risk(metrics, p),
        "headway.png": lambda p: fig_headway(series, p),
        "outcome_agreement.png": lambda p: fig_agreement(metrics, p, agreement_threshold),
        "edge_cases.png": lambda p: fig_edge_cases(metrics, p),
    }
    for name, job in jobs.items():
        job(out / name)
    return [n for n in jobs if (out / n).exists()]


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def _fmt(v: Any) -> str:
    if v is None:
        return "n/d"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _family_table(metrics: dict, family: str, keys: list[str]) -> str:
    scenarios = _scenarios(metrics)
    header = ["metrica", *[_label(s) for s in scenarios], "totale"]
    rows = []
    for k in keys:
        row = [f"`{k}`"]
        for s in scenarios:
            row.append(metrics["raw"]["per_scenario"][s][family].get(k))
        row.append(metrics["raw"]["overall"][family].get(k))
        rows.append(row)
    return _table(header, rows)


def render_markdown(metrics: dict, checks: list[dict], figures: list[str], stats: dict) -> str:
    raw = metrics["raw"]
    proc = metrics["processed"]
    passed = sum(c["passed"] for c in checks)
    failed = [c for c in checks if not c["passed"]]
    scenarios = _scenarios(metrics)
    out = [
        "# Report di qualità del dataset",
        "",
        "> Generato da `scripts/validate_dataset.py` (stage DVC `validate`). Non modificare a mano.",
        "",
        f"**Esito: {'SUPERATO' if not failed else 'NON SUPERATO'}** — {passed}/{len(checks)} controlli superati.",
        "",
        "## 1. Composizione",
        "",
        _table(
            ["scenario", "episodi", "decisioni grezze", "dopo riduzione ridondanza", "train", "val", "test"],
            [[_label(s), v.get("episodes"), v.get("raw_records"), v.get("after_redundancy"), v.get("train_samples"),
              v.get("val_samples"), v.get("test_samples")] for s, v in stats["per_scenario"].items()],
        ),
        "",
        f"Formati: {', '.join(f'`{f}`' for f in stats['config']['formats'])}; split per episodio "
        f"{stats['config']['split']} (seed {stats['config']['seed']}); bilanciamento del train a "
        f"{stats['config']['balance']['max_per_class']} campioni per (scenario, manovra"
        f"{', momento' if stats['config']['balance'].get('by_moment') else ''}).",
        "",
        "## 2. Controlli (quality gate)",
        "",
        _table(["controllo", "valore", "soglia", "esito"],
               [[f"`{c['metric']}`", c["value"],
                 " ".join(f"{k} {c[k]}" for k in ("min", "max") if k in c), "ok" if c["passed"] else "**FALLITO**"]
                for c in checks]),
        "",
        "## 3. Completezza",
        "",
        _family_table(metrics, "completeness", ["n_episodes", "n_records", "schema_valid_rate",
                                                "metadata_consistency_rate", "outcome_coverage",
                                                "reasoning_core_steps_rate", "maneuver_coverage",
                                                "edge_case_coverage_min", "communication_rate", "messages_out_rate"]),
        "",
    ]
    for s in scenarios:
        missing = raw["per_scenario"][s]["completeness"].get("missing_maneuvers")
        if missing:
            out.append(f"- {_label(s)}: manovre attese mancanti {missing}")
    if "edge_cases.png" in figures:
        out += ["![Copertura degli edge case](figures/edge_cases.png)", ""]
    out += [
        "## 4. Consistenza",
        "",
        _family_table(metrics, "consistency", ["best_option_rate", "longitudinal_semantics_rate",
                                               "risk_ttc_consistency_rate", "decide_text_rate",
                                               "outcome_agreement_rate", "longitudinal_outcome_agreement_rate",
                                               "lane_change_outcome_agreement_rate", "sender_consistency_rate",
                                               "protocol_reply_validity_rate", "n_replies", "collision_free_rate",
                                               "episodes_with_agent_collisions", "teleports"]),
        "",
        "L'accordo decisione-esito confronta la manovra decisa con quanto osservato dopo l'orizzonte "
        "(0.5 s): `accelerate` deve aumentare la velocità, le manovre di rallentamento ridurla, "
        "`maintain_speed` mantenerla entro 1 m/s, un cambio di corsia deve avvenire. `follow` e `proceed` sono "
        "controlli continui e non vengono valutati.",
        "",
    ]
    if "outcome_agreement.png" in figures:
        out += ["![Accordo decisione-esito](figures/outcome_agreement.png)", ""]
    out += [
        "## 5. Bilanciamento",
        "",
        _family_table(metrics, "balance", ["maneuver_entropy", "maneuver_imbalance_ratio"]),
        "",
        _table(["split", "campioni", "episodi", "entropia manovre", "imbalance ratio", "prompt duplicati"],
               [[s, v["n_samples"], v["n_episodes"], v["maneuver_entropy"], v["imbalance_ratio"],
                 v["duplicate_prompt_rate"]] for s, v in proc["splits"].items()]),
        "",
        "L'entropia è normalizzata sulle classi osservate (1 = perfettamente bilanciato); l'imbalance ratio è il "
        "rapporto tra la classe più e meno frequente.",
        "",
    ]
    if "maneuvers.png" in figures:
        out += ["![Distribuzione delle manovre](figures/maneuvers.png)", ""]
    if "risk.png" in figures:
        out += ["![Distribuzione del rischio](figures/risk.png)", ""]
    out += [
        "## 6. Realismo",
        "",
        _family_table(metrics, "realism", ["speed_within_limit_rate", "accel_plausible_rate",
                                           "implied_accel_plausible_rate", "negative_lane_gaps", "unsafe_headway_rate",
                                           "critical_ttc_rate"]),
        "",
        _table(["scenario", "headway p5 / p50 / p95 (s)", "TTC minimo p5 / p50 (s)", "KPI di scenario (media)"],
               [[_label(s),
                 " / ".join(_fmt(v) for v in (raw["per_scenario"][s]["realism"]["time_headway_percentiles_s"]
                                              or {}).values()),
                 " / ".join(_fmt(v) for v in list((raw["per_scenario"][s]["realism"]["min_ttc_percentiles_s"]
                                                   or {}).values())[:2]),
                 ", ".join(f"{k}={_fmt(v)}" for k, v in raw["per_scenario"][s]["realism"]["scenario_kpis_mean"].items())]
                for s in scenarios]),
        "",
    ]
    if "headway.png" in figures:
        out += ["![Distribuzione del time headway](figures/headway.png)", ""]
    div = proc.get("diversity", {})
    out += [
        "## 7. Diversità",
        "",
        _family_table(metrics, "diversity", ["rationale_templates", "reasoning_templates",
                                             "reasoning_template_ratio", "edge_case_combinations"]),
        "",
        f"Sul train ({proc['format']}, campione di {_fmt(div.get('sample_size'))} risposte): distinct-1 "
        f"{_fmt(div.get('distinct_1'))}, distinct-2 {_fmt(div.get('distinct_2'))}, "
        f"{_fmt(div.get('answer_templates'))} template di risposta distinti (numeri e identificativi mascherati).",
        "",
        "## 8. Formato e separazione degli split",
        "",
        _table(["metrica", "valore"], [
            ["episodi condivisi tra split", proc.get("leakage_episodes")],
            ["prompt del test presenti nel train", proc.get("train_test_prompt_overlap")],
            ["risposte riconvertibili nella decisione", proc.get("answer_parse_rate")],
            ["token stimati per campione p50 / p95 / max",
             " / ".join(_fmt(v) for v in (proc.get("sample_tokens_estimate") or {}).values())],
        ]),
        "",
    ]
    if raw.get("invalid_examples"):
        out += ["## Record non validi (esempi)", "",
                _table(["episodio", "riga", "errore"],
                       [[e["episode_id"], e["line"], e["error"]] for e in raw["invalid_examples"]]), ""]
    return "\n".join(out)
