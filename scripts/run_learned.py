"""Demo: the fine-tuned model drives the agents of a scenario, optionally in sumo-gui or in CARLA (3D).

The expert policies still compute their decision at every step (for the comparison
printed at the end and as fallback), but the executed actions are the model's.

Examples:
    python scripts/run_learned.py lane_merge --gui
    python scripts/run_learned.py unsignalized_intersection --seed 9201 --edge-case comm_loss --gui
    python scripts/run_learned.py adaptive_convoy --adapter runs/self_improve/round_02/adapter
    python scripts/run_learned.py lane_merge --carla            # CarlaUE4.exe must be running
    python scripts/run_learned.py lane_merge --carla --expert   # the expert policies, for comparison
    # model served by the GPU server (scripts/serve_model.py), sumo-gui on this machine:
    python scripts/run_learned.py lane_merge --gui --config configs/training_phi3_v2.yaml --model-remote http://<server>:8900
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulation.runner import EpisodeRunner  # noqa: E402
from src.simulation.scenarios import SCENARIOS, create_scenario, load_config  # noqa: E402
from src.training.config import load_training_config  # noqa: E402
from src.training.controller import LearnedController  # noqa: E402
from src.training.evaluation import closed_loop_metrics  # noqa: E402
from src.training.inference import DecisionModel  # noqa: E402
from src.training.loop import STATE_FILE  # noqa: E402
from src.training.sft import ADAPTER  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def default_adapter(cfg) -> Path:
    """Incumbent of the self-improvement loop if any, else the round 0 adapter.

    The path is rebuilt from the round number: the state file holds absolute paths of the
    machine that ran the loop.
    """
    root = PROJECT_ROOT / cfg.loop.root
    state = root / STATE_FILE
    if state.exists():
        incumbent = json.loads(state.read_text(encoding="utf-8"))["incumbent"]
        if incumbent > 0:
            return root / f"round_{incumbent:02d}" / ADAPTER
    return PROJECT_ROOT / cfg.sft.out / ADAPTER


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", help=f"one of {sorted(SCENARIOS)}")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter (default: incumbent model)")
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--edge-case", action="append", default=[], help="force an edge case (repeatable)")
    parser.add_argument("--duration", type=float, default=180.0,
                        help="cap [s]: the episode ends when the scenario task is complete (lane merge: all merged)")
    parser.add_argument("--no-shield", action="store_true", help="never override the model")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs" / "demo")
    parser.add_argument("--gui", action="store_true", help="run with sumo-gui")
    parser.add_argument("--carla", action="store_true", help="mirror the episode in CARLA (server already running)")
    parser.add_argument("--carla-port", type=int, default=2000)
    parser.add_argument("--expert", action="store_true", help="run the expert policies instead of the model")
    parser.add_argument("--model-remote", metavar="URL",
                        help="use the model served at URL (scripts/serve_model.py on the GPU server) instead of "
                             "loading one here; --adapter is then the server's")
    parser.add_argument("--max-batch", type=int, help="override inference.max_batch (GPU memory of the decoder: "
                                                       "1 on the 8 GB RTX 3070 next to CARLA)")
    parser.add_argument("--gpu-memory-fraction", type=float, help="override inference.gpu_memory_fraction")
    args = parser.parse_args()

    cfg = load_training_config(args.config)
    if args.max_batch is not None:
        cfg.inference.max_batch = args.max_batch
    if args.gpu_memory_fraction is not None:
        cfg.inference.gpu_memory_fraction = args.gpu_memory_fraction
    model = controller = cosim = None
    if not args.expert and args.model_remote:
        from src.training.service import RemoteModel

        model = RemoteModel(args.model_remote)
        if model.info.get("format") != cfg.model.format:
            raise SystemExit(f"the server answers in format {model.info.get('format')!r}, the config says "
                             f"{cfg.model.format!r}")
        print(f"using {model.name}", flush=True)
        controller = LearnedController(model.complete, cfg.model.format,
                                       cfg.inference.shield and not args.no_shield, cfg.model.conflict_feature,
                                       cfg.model.v2v_cap, cfg.model.leader_moving)
    elif not args.expert:
        adapter = args.adapter or default_adapter(cfg)
        print(f"loading {adapter} ...", flush=True)
        model = DecisionModel(cfg.model.base, adapter, cfg.inference)
        controller = LearnedController(model.complete, cfg.model.format,
                                       cfg.inference.shield and not args.no_shield, cfg.model.conflict_feature,
                                       cfg.model.v2v_cap, cfg.model.leader_moving)
    if args.carla:
        from src.simulation.cosim import CAMERA, CarlaCoSimulation

        args.out.mkdir(parents=True, exist_ok=True)
        cosim = CarlaCoSimulation(carla_port=args.carla_port, log=args.out / "carla_bridge.log",
                                  **CAMERA.get(args.scenario, {}))

    config = load_config(args.scenario)
    config.simulation.duration = args.duration
    scenario = create_scenario(config, args.seed, tuple(args.edge_case), random_edge_cases=not args.edge_case)
    result = EpisodeRunner(scenario, args.out, gui=args.gui, controller=controller, cosim=cosim,
                           until_finished=True).run()
    if model is not None:
        model.close()
    if args.expert:
        m = result.metadata.metrics
        print(f"{result.metadata.episode_id} (experts): agent collisions {m['collisions_involving_agents']}, "
              f"KPIs {m['scenario']}\n  -> {result.trace_path.parent}")
        return

    m = closed_loop_metrics(result.trace_path.parent)["scenarios"][args.scenario]
    print(f"{result.metadata.episode_id}, edge cases {scenario.variant['edge_cases']}\n"
          f"  decisions {m['decisions']}, executed by the model {m['executed_rate']}, "
          f"interventions invalid {m['intervention_invalid_rate']} / safety {m['intervention_safety_rate']}\n"
          f"  agreement with the expert: maneuver {m['maneuver_agreement']}, full {m['agreement']}, "
          f"messages {m['message_agreement']}\n"
          f"  agent collisions {m['agent_collisions']}, teleports {m['teleports']}, KPIs {m['kpi']}\n"
          f"  -> {result.trace_path.parent}")


if __name__ == "__main__":
    main()
