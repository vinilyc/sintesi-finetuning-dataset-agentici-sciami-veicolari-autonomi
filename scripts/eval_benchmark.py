"""Answer the spatial/temporal domain benchmark with a model and score it (O5).

Two parts, both in the Chain-of-Thought perception-reasoning-action format:

* ``domain``: the questions of data/benchmarks/domain (S1-S4 spatial, T1-T5 temporal);
* ``action``: the maneuver on the fixed test samples of the open-loop evaluation (category A).

The answers are appended to ``responses.jsonl`` every ``evaluation.chunk`` questions, so an interrupted
run (e.g. out of memory on the shared GPU) resumes where it stopped; an empty file ``STOP`` in the output
folder ends the run cleanly after the current chunk (exit code 3).  Output in
``evaluation.out/<label>``: responses, per-question scores, ``summary.json``.

Examples:
    python scripts/eval_benchmark.py --model-config configs/training_phi3.yaml --label phi3_base
    python scripts/eval_benchmark.py --model-config configs/training_phi3.yaml \\
        --adapter models/phi3_cot_round_00/adapter --label phi3_cot_r0
    python scripts/eval_benchmark.py --model-config configs/training_phi3.yaml --label smoke --limit 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark.scoring import score, summarize  # noqa: E402
from src.training.config import load_training_config  # noqa: E402
from src.training.data import read_jsonl, subsample, with_view  # noqa: E402
from src.training.evaluation import open_loop_metrics  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def _done(path: Path) -> dict[str, str | None]:
    return {r["id"]: r["text"] for r in read_jsonl(path)} if path.exists() else {}


STOP = "STOP"  # a file with this name in the output folder stops the run after the current chunk


def answer_all(model, items: list[tuple[str, list[dict[str, str]]]], path: Path, chunk: int) -> dict[str, str | None]:
    """Answers by id, reusing those already in ``path`` and appending the new ones chunk by chunk."""
    done = _done(path)
    todo = [(i, m) for i, m in items if i not in done]
    start = time.perf_counter()
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for k in range(0, len(todo), chunk):
            if (path.parent / STOP).exists():
                print(f"stop file found: {len(done)} answers kept in {path}", flush=True)
                raise SystemExit(3)
            part = todo[k:k + chunk]
            for (i, _), text in zip(part, model.complete([m for _, m in part])):
                done[i] = text
                f.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")
            f.flush()
            rate = (time.perf_counter() - start) / (k + len(part))
            print(f"  {path.name}: {k + len(part)}/{len(todo)} new answers ({rate:.2f} s/answer)", flush=True)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "benchmark.yaml")
    parser.add_argument("--model-config", type=Path, required=True, help="training config: base model, inference")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter (default: the base model alone)")
    parser.add_argument("--label", required=True, help="output folder name")
    parser.add_argument("--parts", default="domain,action")
    parser.add_argument("--limit", type=int, help="first N questions/samples only (smoke test)")
    parser.add_argument("--types", help="domain question types only, comma separated (e.g. the held-out types "
                        "S2,S4,T3,T4,T5 to compare two variants of one model on a subset)")
    parser.add_argument("--max-batch", type=int, help="override inference.max_batch: the static KV cache takes "
                        "~1.6 GB per sequence for Phi-3-mini at 4096 tokens (8 -> ~13 GB)")
    parser.add_argument("--gpu-memory-fraction", type=float, help="override inference.gpu_memory_fraction (Windows: "
                        "caps the allocator so the driver does not spill to system RAM)")
    args = parser.parse_args()

    bench = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ev, dom = bench["evaluation"], bench["domain"]
    cfg = load_training_config(args.model_config)
    if args.max_batch:
        cfg.inference.max_batch = args.max_batch
    if args.gpu_memory_fraction:
        cfg.inference.gpu_memory_fraction = args.gpu_memory_fraction
    out = PROJECT_ROOT / ev["out"] / args.label
    out.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))

    from src.training.inference import DecisionModel
    model = DecisionModel(cfg.model.base, args.adapter, cfg.inference)  # single_bucket: see training_phi3.yaml
    summary = {"label": args.label, "base": cfg.model.base, "adapter": None if args.adapter is None else str(args.adapter),
               "quantization": cfg.inference.quantization, "max_new_tokens": cfg.inference.max_new_tokens,
               "cache_len": cfg.inference.cache_len}
    if "domain" in parts:
        questions = read_jsonl(PROJECT_ROOT / dom["out"] / "questions.jsonl")
        if args.types:
            questions = [q for q in questions if q["type"] in args.types.split(",")]
        questions = questions[:args.limit]
        manifest = json.loads((PROJECT_ROOT / dom["out"] / "manifest.json").read_text(encoding="utf-8"))
        answers = answer_all(model, [(q["id"], with_view(q["messages"], cfg.model.conflict_feature, cfg.model.v2v_cap, cfg.model.leader_moving)) for q in questions], out / "responses.jsonl", ev["chunk"])
        rows = [score(q, answers[q["id"]]) for q in questions]
        with open(out / "scores.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary["domain"] = {"benchmark_version": manifest["version"], "types": args.types or "all",
                             "questions": len(questions),
                             "too_long": sum(answers[q["id"]] is None for q in questions), "groups": summarize(rows)}
        print(f"domain accuracy {summary['domain']['groups']['all']['accuracy']}")
    if "action" in parts:
        if ev.get("action_file"):  # frozen samples: the same scenes for every model and dataset version
            samples = read_jsonl(PROJECT_ROOT / ev["action_file"])[:args.limit]
        else:
            test = PROJECT_ROOT / cfg.sft.data / cfg.model.format / "test.jsonl"
            samples = subsample(read_jsonl(test), ev["action_samples"], seed=0)[:args.limit]
        items = [(s["id"], with_view(s["messages"][:2], cfg.model.conflict_feature, cfg.model.v2v_cap, cfg.model.leader_moving)) for s in samples]
        answers = answer_all(model, items, out / "action_responses.jsonl", ev["chunk"])
        texts = [answers[i] for i, _ in items]
        fit = [(s, t) for s, t in zip(samples, texts) if t is not None]
        summary["action"] = {"format": cfg.model.format, "too_long": len(samples) - len(fit),
                             "open_loop": open_loop_metrics(samples, texts),  # too long = invalid answer
                             "open_loop_fitting": open_loop_metrics([s for s, _ in fit], [t for _, t in fit])}
        print(f"action maneuver accuracy {summary['action']['open_loop']['overall']['maneuver_accuracy']}")
    model.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
