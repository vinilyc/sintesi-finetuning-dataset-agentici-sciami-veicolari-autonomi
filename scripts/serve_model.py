"""Serve the decision model over HTTP on the GPU server, for episodes that run elsewhere (see src/training/service.py).

Bind it to the Tailscale address of the server (private network), never to a public interface: there is no
authentication.  The simulation machine (e.g. the PC with sumo-gui) then runs
``scripts/run_learned.py ... --model-remote http://<server address>:<port>``.

Example (server, its VPN address <server>):
    python scripts/serve_model.py --config configs/training_phi3.yaml \\
        --adapter models/phi3_cot_round_00/adapter --host <server> --port 8900
and on the PC:
    python scripts/run_learned.py lane_merge --gui --config configs/training_phi3.yaml \\
        --model-remote http://<server>:8900
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.config import load_training_config  # noqa: E402
from src.training.service import ModelServer  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="training config: base model, inference")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter (default: the base model alone)")
    parser.add_argument("--host", required=True, help="address to bind: the private (Tailscale) one")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--max-batch", type=int, help="override inference.max_batch (GPU memory)")
    parser.add_argument("--gpu-memory-fraction", type=float, help="override inference.gpu_memory_fraction")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.max_batch:
        cfg.inference.max_batch = args.max_batch
    if args.gpu_memory_fraction:
        cfg.inference.gpu_memory_fraction = args.gpu_memory_fraction
    adapter = args.adapter if args.adapter is None or args.adapter.is_absolute() else PROJECT_ROOT / args.adapter

    from src.training.inference import DecisionModel
    model = DecisionModel(cfg.model.base, adapter, cfg.inference)
    info = {"base": cfg.model.base, "adapter": None if adapter is None else str(args.adapter),
            "format": cfg.model.format, "quantization": cfg.inference.quantization,
            "max_new_tokens": cfg.inference.max_new_tokens, "max_batch": cfg.inference.max_batch}
    server = ModelServer(model.complete, args.host, args.port, info, log=lambda m: print(m, flush=True))
    print(f"serving {info['adapter'] or info['base']} on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        model.close()


if __name__ == "__main__":
    main()
