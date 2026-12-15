"""Post hoc command-range control for the frozen Riccati landing trees."""

import json

import numpy as np
import torch

from oslqg_bench.lq.primal_response import _affine_response, fixed_tree

from .cams_score import best_response, probabilities, read
from .hexner_pair import rollout
from .landing_nominal import LOWER, UPPER, DroneLanding, stationarity


def clip(commands, cap):
    out = []
    for u in commands:
        y = u.clamp(-cap, cap)
        tied = (y[:, 0] == y[:, 1]).all(1)
        v = y[tied, 1, 0]
        y[tied, 1, 0] = v + torch.where(v >= 0, -0.001, 0.001).to(v)
        if y.abs().max() > cap or (y[:, 0] == y[:, 1]).all(1).any():
            raise ArithmeticError("Command range or identification")
        out.append(y)
    return out


@torch.no_grad()
def clipped(folder, g):
    row = json.loads((folder / "score.json").read_text())["rows"][-1]
    alpha = probabilities(read(folder / f"{row['step']}.npz")["logits"], 10)
    game = DroneLanding()
    resp = best_response(game, alpha, g["x"], g["p"])
    x = g["x"][None]
    commands = []
    assert not g["A"][:6, 6:].any() and not g["B2"][:6].any()
    for U in resp.informed:
        assert U[..., 6:12].abs().max() < 1e-12
        u = (U @ torch.cat((x, x.new_ones(len(x), 1)), 1)[:, None, :, None]).squeeze(-1)
        x = (x @ g["A"].T).repeat_interleave(2, 0) + u.flatten(0, 1) @ g["B1"].T
        commands.append(u)
    tree, costs, sol = fixed_tree(game, alpha, g["p"])
    for gain in sol.K_u:
        gain.zero_()
    results = {}
    for cap in (None, 3, 14, 64):
        cmd = clip(commands, cap) if cap else commands
        br = _affine_response(game, g["x"], tree, costs, sol, cmd)
        value, error = stationarity(g, alpha, cmd, br.opponent)
        np.testing.assert_allclose(
            [br.value, rollout(game, alpha, br, g["x"], g["p"]).item()],
            value,
            rtol=1e-10,
            atol=1e-9,
        )
        if error > 1e-7:
            raise ArithmeticError("Response not stationary")
        if cap is None:
            np.testing.assert_allclose(value, row["B"], rtol=0, atol=1e-9)
        results[str(cap)] = {
            "lower": value - UPPER,
            "upper": value - LOWER,
            "gradient_inf": error,
            "max_command": max(u.abs().max().item() for u in cmd),
        }
    return results
