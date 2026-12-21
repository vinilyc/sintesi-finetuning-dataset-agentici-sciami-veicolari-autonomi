"""Stage `qa`: question-answering samples of the train and val episodes for multi-task fine-tuning (O3/O5).

Writes ``train.jsonl``, ``val.jsonl`` (chat samples: system, user, assistant in the Chain-of-Thought
perception-reasoning-action format) and ``manifest.json`` in ``qa.out`` of configs/dataset.yaml.
See src/dataset/qa.py for the trained and held-out question types and the counterfactual twins.

Example:
    python scripts/build_qa.py
    python scripts/build_qa.py --splits val --per-type 20 --out data/qa_pilot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.qa import build  # noqa: E402
from src.utils.config import CONFIG_DIR, PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "dataset.yaml")
    parser.add_argument("--section", default="qa", help="section of the config: qa (version 1.0.0, model v2), qa2 "
                        "(2.0.0 with primitives and the restated question, model v3) or qa3 (3.0.0 with P8-P11 and "
                        "contrast pairs for S2/T5, model v4)")
    parser.add_argument("--out", type=Path, help="override <section>.out")
    parser.add_argument("--splits", default="train,val")
    parser.add_argument("--per-type", type=int, help="override qa.per_type (val gets a tenth)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    qa, build_cfg = cfg[args.section], cfg["build"]
    extra = {k: qa[k] for k in ("per_primitive", "restate", "version", "counts", "contrast_share", "v2v_cap") if k in qa}
    if "types" in qa:
        extra["types"] = tuple(qa["types"])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(qa["tokenizer"])

    def fits(messages: list[dict[str, str]]) -> int | None:
        n = len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False))
        return n if n <= qa["max_prompt_tokens"] else None

    out = args.out or PROJECT_ROOT / qa["out"]
    out.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for split in args.splits.split(","):
        per_type = args.per_type or qa["per_type"]
        kw = dict(extra)
        if split != "train":
            per_type = max(4, per_type // 10)
            if kw.get("per_primitive"):
                kw["per_primitive"] = max(4, kw["per_primitive"] // 10)
            if kw.get("counts"):
                kw["counts"] = {t: max(4, n // 10) for t, n in kw["counts"].items()}
        samples, manifest = build(PROJECT_ROOT / build_cfg["raw"], PROJECT_ROOT / build_cfg["splits"] / "episodes.json",
                                  split, seed=qa["seed"], per_type=per_type,
                                  counterfactual_share=qa["counterfactual_share"], max_per_agent=qa["max_per_agent"],
                                  fits=fits, **kw)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        manifests[split] = manifest
        print(f"{split}: {len(samples)} samples -> {out / f'{split}.jsonl'}")
    (out / "manifest.json").write_text(json.dumps({"tokenizer": qa["tokenizer"],
                                                   "max_prompt_tokens": qa["max_prompt_tokens"], **manifests},
                                                  indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
