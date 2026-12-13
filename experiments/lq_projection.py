"""Check the projected gradient update and the resulting simultaneous feedback."""

import json

import numpy as np
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.tasks import make_task
from tools.hexner_reference import simultaneous_path

from .lq_audit import DT, hexner, reference
from .timing import bound, commands, corrections, projected_splits, terms


def compare(game, data, t):
    n = len(t)
    error = 0.0
    for kind in [0, 1]:
        x, p = game.default_initial_state(), game.default_prior()
        sol = simultaneous_path(
            np.linspace(0.0, 1.0, n + 1),
            x.numpy(),
            2 * kind - 1,
            [[0.05, 0.025], [0.05, 0.1]],
        )
        for k, s in enumerate(t.flip(0).sqrt()):
            u, v, alpha = commands(game, data, x, p, k, s)
            u = u[kind]
            error = max(
                error,
                np.max(np.abs(u.numpy() - sol["u_traj"][k])),
                np.max(np.abs(v.numpy() - sol["v_traj"][k])),
            )
            # At a pooling move the branch is irrelevant. At a separating
            # move it equals the type. Subsequent beliefs are degenerate.
            assert s.item() in (0.0, 1.0)
            if s == 0:
                torch.testing.assert_close(
                    u, commands(game, data, x, p, k, s)[0][1 - kind]
                )
            else:
                p = alpha[kind]
            x = game.A @ x + game.B1 @ u + game.B2 @ v
    return float(error)


def check(game, name, initial):
    data, b = terms(game)
    d = data[-1]
    out = []
    for timing, reveal in [("primal", d * 0), ("simultaneous", b)]:
        splits, steps = projected_splits(initial, d, reveal)
        v = corrections(splits, d, reveal)[-1]
        row = {
            "name": name,
            "k": len(d),
            "timing": timing,
            "updates": steps,
            "gap": float((v - bound(d, reveal)) / 4),
            "fraction": splits.flip(0).tolist(),
        }
        if name == "hexner":
            P, r, c = data[:3]
            x, p = game.default_initial_state(), game.default_prior()
            value = 0.5 * x @ P[-1] @ x + p @ (r[-1] @ x + c[-1]) + p.prod() * v
            w = reference(len(d))[1 if timing == "primal" else 2]
            row["value_error"] = abs(float(value - w.min()))
            if timing == "simultaneous":
                row["command_error"] = compare(game, data, splits)
        out.append(row)
    return out


def run():
    for n in [10, 12, 14, 16, 18, 25, 50, 100]:
        yield from check(hexner(n), "hexner", torch.full((n,), 0.5, dtype=DT))
    for name in ["navigation", "flight-bullet", "manipulation"]:
        task = make_task(name)
        m = FullHorizonPlanner(task, task.steps, 64, "cpu")
        yield from check(m.game, name, torch.full((task.steps,), 0.5, dtype=DT))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for row in run():
        print(json.dumps(row))
