"""Replay a recorded episode (closed-loop rollout or demo) in sumo-gui or in CARLA, without the model.

The episode is rebuilt from its ``metadata.json`` (scenario config, seed, variant) and the actions the
model executed are fed back from its ``learner.jsonl``: SUMO and the expert policies are deterministic,
so it is the same episode, at real-time speed instead of the seconds per decision of the model, and
no GPU is needed.  An episode of the expert policies (no ``learner.jsonl``) is replayed by the experts.
At the end the replay is checked against the recording (same decisions, perceptions, actions, metrics).

Examples:
    # in CARLA (CarlaUE4.exe must be running), real time
    python scripts/replay_episode.py runs/phi3_closed_loop_lane_merge/phi3_cot_r0/rollouts/lane_merge/lane_merge_seed20000 --carla
    # in sumo-gui at half speed
    python scripts/replay_episode.py <episode dir> --gui --speed 0.5
    # a merge negotiation: jump to 20 s, then real time, camera on the merging vehicle
    python scripts/replay_episode.py runs/self_improve_lane_merge_v3/round_01/rollouts/lane_merge/lane_merge_seed09136 --carla --start 20 --follow ag_ramp_1
    # check only that the episode is reproduced, as fast as possible
    python scripts/replay_episode.py <episode dir> --speed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.replay import Recording, replay  # noqa: E402
from src.utils.config import PROJECT_ROOT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode", type=Path, help="episode directory (metadata.json, traces.jsonl[, learner.jsonl])")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs" / "replay",
                        help="where the replayed episode is written (never over the recording)")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="simulated seconds per second: 1 real time, 0.5 slow motion, 0 as fast as possible")
    parser.add_argument("--gui", action="store_true", help="run with sumo-gui")
    parser.add_argument("--carla", action="store_true", help="mirror the episode in CARLA (server already running)")
    parser.add_argument("--carla-port", type=int, default=2000)
    parser.add_argument("--follow", metavar="VEHICLE",
                        help="CARLA camera chases this vehicle (id or id prefix; default: per scenario)")
    parser.add_argument("--start", type=float, default=0.0, metavar="SECONDS",
                        help="run the first SECONDS simulated seconds as fast as possible, then at --speed")
    parser.add_argument("--full-duration", action="store_true",
                        help="do not stop when the scenario task is complete (for episodes recorded that way)")
    args = parser.parse_args()

    rec = Recording.load(args.episode)
    cosim = None
    if args.carla:
        from src.simulation.cosim import CAMERA, CarlaCoSimulation

        args.out.mkdir(parents=True, exist_ok=True)
        camera = {"follow": args.follow} if args.follow else CAMERA.get(rec.metadata["scenario"], {})
        cosim = CarlaCoSimulation(carla_port=args.carla_port, log=args.out / "carla_bridge.log", **camera)
    out = replay(args.episode, args.out, gui=args.gui, cosim=cosim, speed=args.speed, start_time=args.start,
                 until_finished=not args.full_duration)
    check = out.check
    print(f"{rec.episode_id}: {out.result.metadata.n_decisions} decisions in {out.wall_time_s} s "
          f"(simulated {out.result.metadata.metrics['sim_time_s']} s)\n"
          f"  same episode as the recording: {'yes' if check['identical'] else 'NO'} {json.dumps(check)}\n"
          f"  -> {out.result.trace_path.parent}")
    if not check["identical"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
