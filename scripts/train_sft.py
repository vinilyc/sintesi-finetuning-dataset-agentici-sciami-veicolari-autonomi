"""Supervised fine-tuning of the decision model (LoRA).

Round 0 (default): train split of the synthetic dataset, settings in ``sft`` of the config.
Self-improvement rounds call it with ``--samples`` (round dataset) and ``--init-adapter`` (incumbent).

Examples:
    python scripts/train_sft.py
    python scripts/train_sft.py --max-samples 200 --out runs/smoke/round_00
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.config import load_training_config  # noqa: E402
from src.training.data import read_jsonl, stratified_subsample, subsample  # noqa: E402
from src.training.sft import train  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--samples", type=Path, help="chat samples (jsonl); default: train split of sft.data")
    parser.add_argument("--init-adapter", type=Path, help="continue training this adapter")
    parser.add_argument("--out", type=Path, help="output directory (default: sft.out)")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    sft = cfg.sft
    path = args.samples or PROJECT_ROOT / sft.data / cfg.model.format / "train.jsonl"
    limit = args.max_samples or (None if args.samples else sft.max_samples)  # sft.max_samples is for round 0
    if sft.moment_quota and limit and not args.samples:
        samples = stratified_subsample(read_jsonl(path), limit, sft.seed, sft.moment_quota,
                                       sft.scenario_shares, sft.moment_episode_share, sft.state_floors)
    else:
        samples = subsample(read_jsonl(path), limit, sft.seed)
    print(f"{len(samples)} samples from {path}")
    if not args.samples and sft.extra:
        for extra in sft.extra:
            more = subsample(read_jsonl(PROJECT_ROOT / extra.path), extra.max_samples, sft.seed)
            print(f"+ {len(more)} samples from {extra.path}")
            samples += more
        samples = subsample(samples, None, sft.seed)  # one shuffled mix
    out = args.out or PROJECT_ROOT / sft.out
    print(f"{len(samples)} samples -> {out}")
    summary = train(samples, out, cfg.model, cfg.lora, epochs=args.epochs or sft.epochs,
                    learning_rate=args.lr or sft.learning_rate, batch_size=sft.batch_size, grad_accum=sft.grad_accum,
                    warmup_ratio=sft.warmup_ratio, seed=sft.seed, init_adapter=args.init_adapter,
                    save_steps=sft.save_steps)
    print(f"done: {summary['steps']} steps, loss {summary['train_loss']}, {summary['wall_time_s']} s, "
          f"{summary['dropped_too_long']} samples dropped (too long)")


if __name__ == "__main__":
    main()
