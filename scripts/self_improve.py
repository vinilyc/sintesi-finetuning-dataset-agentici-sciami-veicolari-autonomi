"""Closed-loop self-improvement of the decision model (rounds 1..loop.rounds of configs/training.yaml).

Needs the round 0 adapter (scripts/train_sft.py). Resumable: completed rounds are kept.

Examples:
    python scripts/self_improve.py
    python scripts/self_improve.py --rounds 1
    python scripts/self_improve.py --workers 3     # episodes in parallel (one model copy each on the GPU)
    python scripts/self_improve.py --max-batch 8 --gpu-memory-fraction 0.8   # 8 GB GPU on Windows
    python scripts/self_improve.py --config configs/training_adaptive_convoy.yaml \\
        --report-dir reports/training/adaptive_convoy   # one scenario, report kept apart
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training import loop  # noqa: E402
from src.training.config import load_training_config  # noqa: E402
from src.training.report import write_report  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--rounds", type=int, help="override loop.rounds")
    parser.add_argument("--workers", type=int, help="override inference.workers (results do not depend on it)")
    parser.add_argument("--max-batch", type=int, help="override inference.max_batch (GPU memory of the decoder)")
    parser.add_argument("--gpu-memory-fraction", type=float,
                        help="override inference.gpu_memory_fraction (cap of the allocator per process)")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports" / "training",
                        help="where report.md, metrics.json and the figures are written (default: the DVC "
                             "output reports/training; use another folder for loops outside DVC)")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.rounds is not None:
        cfg.loop.rounds = args.rounds
    if args.workers is not None:
        cfg.inference.workers = args.workers
    if args.max_batch is not None:
        cfg.inference.max_batch = args.max_batch
    if args.gpu_memory_fraction is not None:
        cfg.inference.gpu_memory_fraction = args.gpu_memory_fraction
    state = loop.run(cfg, args.config, progress=lambda msg: print(msg, flush=True))
    for r in state["rounds"]:
        b = r["benchmark"]
        print(f"round {r['round']}: score {b['score']}, agreement {b['agreement']}, "
              f"agent collisions {b['agent_collisions']}, {'promoted' if r['promoted'] else 'rejected'}")
    print(f"incumbent: round {state['incumbent']}")
    report = args.report_dir if args.report_dir.is_absolute() else PROJECT_ROOT / args.report_dir
    write_report(PROJECT_ROOT / cfg.loop.root, report)
    print(f"report: {report / 'report.md'}")


if __name__ == "__main__":
    main()
