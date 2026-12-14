"""Neural split recovery on the manuscript's four-move LQ stress test.

This training test conditions on a prescribed continuation target. No
action, split, typewise guarantee or analytical value is used for fitting.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oslqg_bench.lq.dual_actor import DualActor, branch_loss
from oslqg_bench.lq.dual_scalar import backward


def shift_game():
    A = np.eye(8, k=-2)
    B1, B2 = np.eye(8)[:2]
    Q = np.zeros((2, 8, 8))
    t = np.array([-1.0, 1.0])
    Q[:, 5, 5] = 3
    Q[:, 2, 5] = Q[:, 5, 2] = -2 * t
    q = t[:, None] * np.array([0, 2, 0, 0, 0, 1, 1, 0])
    return SimpleNamespace(
        A=A,
        B1=B1[:, None],
        B2=B2[:, None],
        Q=Q,
        q=q,
        c=-np.ones(2),
        R=np.full((2, 1, 1), 2.0),
        S=np.full((2, 1, 1), 2.0),
        cfg=SimpleNamespace(K=4, tau=1.0),
    )


def fit(directory, seed, steps):
    torch.manual_seed(seed)
    g = shift_game()
    stages = backward(g)
    model = DualActor(len(g.A), len(g.Q), g.cfg.K).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1.0e-7)
    x = torch.zeros(1, len(g.A), dtype=torch.double)
    z = torch.zeros(1, len(g.Q), dtype=torch.double)
    for k in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, w, y, v = branch_loss(model, stages[1], 1, x, z)
        if k % 50 == 0 or k == steps:
            row = {
                "seed": seed,
                "k": k,
                "loss": loss.item(),
                "weights": w[0].tolist(),
                "actions": v[0, :, 0].tolist(),
                "targets": y[0].tolist(),
            }
            print(json.dumps(row, allow_nan=False), flush=True)
            with (directory / f"dual-split-{seed}-{k}.pt").open("xb") as f:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "schedule": schedule.state_dict(),
                        "record": row,
                    },
                    f,
                )
        if k == steps:
            break
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("directory", type=Path)
    a.add_argument("--steps", type=int, default=500)
    args = a.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for seed in range(5):
        fit(args.directory, seed, args.steps)
