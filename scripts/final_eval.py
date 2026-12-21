"""Final evaluation of models (and the experts) on a large set of unseen seeds, compared episode by episode.

Example (lane merge, 100 episodes, seeds 20000-20099):
    python scripts/final_eval.py --config configs/training_lane_merge_cf.yaml --out runs/final_lane_merge \\
        --model expert --model round_00=runs/self_improve_lane_merge/round_05/adapter \\
        --model round_01=runs/self_improve_lane_merge_cf/round_01/adapter --workers 6
Phi-3 fine-tuned against Phi-3 alone (RTX 3070: one episode at a time, 2 sequences per batch):
    python scripts/final_eval.py --config configs/training_phi3.yaml --out runs/phi3_closed_loop         --model expert --model phi3_base=base --model phi3_cot_r0=models/phi3_cot_round_00/adapter         --nominal 1 --random 0 --workers 1 --max-batch 2 --gpu-memory-fraction 0.9

Stop rule (--stop-factor 5): the experts (first --model) run first; a model episode stops as soon as its time loss
exceeds 5 x the experts' on the same seed, and is kept with its partial logs (KPIs as lower bounds).

Resumable: finished episodes are kept.  Writes final.json and final.md in --out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.config import EpisodeSet, load_training_config  # noqa: E402
from src.training.final_eval import REPORT_FILE, evaluate  # noqa: E402
from src.training.loop import BASE_MODEL  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def _model(text: str) -> tuple[str, Path | str | None]:
    if text == "expert":
        return "expert", None
    name, sep, path = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected expert or NAME=ADAPTER, got {text!r}")
    if path == BASE_MODEL:
        return name, BASE_MODEL
    adapter = Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path
    if not (adapter / "adapter_config.json").exists():
        raise argparse.ArgumentTypeError(f"no adapter in {adapter}")
    return name, adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=_model, action="append", required=True,
                        help="expert, NAME=ADAPTER or NAME=base (the base model alone); repeatable, later models "
                        "are compared with earlier ones")
    parser.add_argument("--seed-start", type=int, default=20000, help="unused by dataset, loop and benchmark")
    parser.add_argument("--nominal", type=int, default=25)
    parser.add_argument("--random", type=int, default=75)
    parser.add_argument("--isolated", action="append", default=[], metavar="EDGE_CASE",
                        help="one more episode with only this edge case forced (repeatable), after the nominal ones")
    parser.add_argument("--workers", type=int, help="override inference.workers")
    parser.add_argument("--max-batch", type=int, help="override inference.max_batch (GPU memory of the decoder)")
    parser.add_argument("--gpu-memory-fraction", type=float, help="override inference.gpu_memory_fraction")
    parser.add_argument("--scenario", action="append", help="only these scenarios of the config (repeatable); "
                        "use an --out of its own")
    parser.add_argument("--stop-factor", type=float,
                        help="stop a model episode when --stop-kpi exceeds this factor x the experts' value on the "
                        "same seed (the experts must be the first --model)")
    parser.add_argument("--stop-kpi", default="time_loss_s", help="KPI of the stop rule (default time_loss_s)")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.workers is not None:
        cfg.inference.workers = args.workers
    if args.max_batch is not None:
        cfg.inference.max_batch = args.max_batch
    if args.gpu_memory_fraction is not None:
        cfg.inference.gpu_memory_fraction = args.gpu_memory_fraction
    episodes = EpisodeSet(seed_start=args.seed_start, nominal=args.nominal, random=args.random,
                          isolated=args.isolated)
    out = args.out if args.out.is_absolute() else PROJECT_ROOT / args.out
    evaluate(cfg, dict(args.model), episodes, out, progress=lambda msg: print(msg, flush=True), only=args.scenario,
             stop_factor=args.stop_factor, stop_kpi=args.stop_kpi)
    print((out / REPORT_FILE).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
