"""Run the two paper-style Hexner rollouts: nominal and velocity-noisy.

The noisy case replays the same trained informed-player policy while adding an
i.i.d. zero-mean disturbance to Player 2's velocity after every stage. This is
the robustness experiment around a fixed policy; it is not a second equilibrium
solve. Use ``eval_hexner_online.py`` when the online compact policy comparison
is also desired.
"""
import argparse
import json
from pathlib import Path
import torch

from one_slqg.config.base_config import GameConfig, project_relative
from one_slqg.core.action_spaces import BoxActionSpace
from one_slqg.games.hexner_game import HexnerGame, HexnerParams
from one_slqg.outer_opt.alpha_param import AlphaParam, AlphaParamConfig
from one_slqg.outer_opt.checkpointing import load_checkpoint, CheckpointMeta
from one_slqg.outer_opt.objective_primal import primal_objective
from one_slqg.tree.indexing import FullIaryTreeIndexer
from one_slqg.tree.rollout import rollout_trajectory


def _config(meta):
    cfg = GameConfig()
    for key, value in meta.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.device_resolved = torch.device("cpu")
    cfg.device = "cpu"
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default="reports/hexner_cases")
    p.add_argument("--rollouts-per-type", type=int, default=20)
    p.add_argument("--noise-std", type=float, default=0.25,
                   help="standard deviation added to Player 2 vx,vy after each stage")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    meta_dict = payload.get("meta", {})
    cfg = _config(meta_dict.get("game_config", {}))
    indexer = FullIaryTreeIndexer(cfg.I, cfg.K)
    alpha = AlphaParam(indexer, AlphaParamConfig(), cfg.dtype, cfg.device_resolved)
    load_checkpoint(args.checkpoint, alpha, optimizer=None, map_location="cpu")
    game = HexnerGame(cfg, HexnerParams())
    space = BoxActionSpace.from_config(cfg)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rows = []
    for mode, noise in (("without_noise", 0.0), ("with_noise", args.noise_std)):
        for type_index in range(cfg.I):
            for trial in range(args.rollouts_per_type):
                loss, details = primal_objective(game, alpha, indexer,
                    x0=None, p0=None, action_space=space, return_details=True)
                rollout = rollout_trajectory(game, indexer, details["belief_tree"],
                    details["riccati_solution"], details["alpha"],
                    game.default_initial_state(), type_index, space,
                    sample_actions=True, generator=generator)
                x = rollout.x_traj.clone()
                if noise:
                    disturbance = torch.randn((cfg.K, 2), generator=generator) * noise
                    x[1:, 6:8] += disturbance
                rows.append({"mode": mode, "type": type_index, "trial": trial,
                    "noise_std": noise, "nominal_value": float(loss),
                    "terminal_state": x[-1].tolist(),
                    "trajectory": x.tolist()})
    (output / "rollouts.json").write_text(json.dumps(rows, indent=2))
    (output / "metadata.json").write_text(json.dumps({"checkpoint": str(args.checkpoint),
        "noise_model": "iid additive disturbance on Player 2 velocity after each stage",
        "noise_std": args.noise_std, "seed": args.seed}, indent=2))
    print(f"wrote {len(rows)} rollouts to {output}")


if __name__ == "__main__":
    main()
