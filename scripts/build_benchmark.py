"""Build the domain benchmark of spatial/temporal reasoning from the test episodes (O5).

Writes ``questions.jsonl`` (one question per line, with the chat ``messages`` to send to the model)
and ``manifest.json`` (counts, seed, candidates per type) in ``domain.out`` of configs/benchmark.yaml.

Example:
    python scripts/build_benchmark.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark.questions import build  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "benchmark.yaml")
    parser.add_argument("--out", type=Path, help="output directory (default: domain.out)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["domain"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"])

    def fits(messages: list[dict[str, str]]) -> int | None:
        n = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False))
        return n if n <= cfg["max_prompt_tokens"] else None

    questions, manifest = build(PROJECT_ROOT / cfg["raw"], PROJECT_ROOT / cfg["splits"], seed=cfg["seed"],
                                per_type=cfg["per_type"], horizon=cfg["horizon"],
                                max_per_agent=cfg["max_per_agent"], fits=fits, v2v_cap=cfg.get("v2v_cap"))
    manifest.update({"tokenizer": cfg["tokenizer"], "max_prompt_tokens": cfg["max_prompt_tokens"]})
    out = args.out or PROJECT_ROOT / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "questions.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(questions)} questions -> {out}")
    for tid, counts in manifest["counts"].items():
        print(f"  {tid}: {counts}  {manifest['by_scenario'][tid]}")


if __name__ == "__main__":
    main()
