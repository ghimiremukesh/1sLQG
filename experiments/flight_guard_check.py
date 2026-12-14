"""Compare the two GPU derivative paths on identical saved training samples.

This is a solver diagnostic only. Replay and Adam updates remain separate.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.flight_active import solve_active
from oslqg_bench.lq.flight_curvature import check_trajectory
from oslqg_bench.lq.flight_history import lifted

from .flight_guarded import GuardedTangents
from .flight_panel import load
from .flight_train import SEARCH, draw, tree


def trial(t, initial, m, derivatives):
    start = perf_counter()
    for n, (prox, twice, budget, resolve, memory) in enumerate(SEARCH):
        try:
            q, g = solve_active(
                t,
                initial,
                m,
                repeated=twice,
                proximal=prox,
                budget=budget,
                tangents=derivatives,
                resolve=resolve,
                memory=memory,
            )
            margin = check_trajectory(t, q, guards=g).margin
            break
        except ArithmeticError:
            if n == len(SEARCH) - 1:
                raise
    return (
        q.rollout,
        g,
        {"seconds": perf_counter() - start, "retries": n, "margin": float(margin)},
    )


def compare(folder, samples, device):
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    kernel = GuardedTangents(True)
    for idx, (s, k, j) in enumerate(samples):
        signals, model, _ = load(folder, "native", s, k - 1)
        resets, X, mass = draw(signals, model, k - 1)
        m = mass[j].detach().numpy()
        orig = torch.load(folder / f"step-{s}-{k}.pt", weights_only=True)["record"][
            "samples"
        ][j]
        if orig["reset"] != resets[j]:
            raise ValueError("Unexpected reset")
        t = tree(s)
        obs = t.play(lifted(X[j]), m, np.zeros(t.ushape), np.zeros(t.vshape))
        pair = {}
        for name in ["old", "new"] if idx % 2 == 0 else ["new", "old"]:
            result = trial(t, obs, m, kernel if name == "new" else kernel.numpy)
            r, _, data = result
            data["cost_error"] = abs(r.cost - orig["cost"])
            print(s, k, j, name, json.dumps(data, allow_nan=False), flush=True)
            np.testing.assert_allclose(r.cost, orig["cost"], atol=1e-10, rtol=0)
            pair[name] = result
        a, g, da = pair["old"]
        b, h, db = pair["new"]
        if g != h or da["retries"] != db["retries"]:
            raise ArithmeticError("Changed active set or solver attempts")
        delta = max(np.max(abs(a.u - b.u)), np.max(abs(a.v - b.v)))
        np.testing.assert_allclose(a.path_cost, b.path_cost, atol=1e-8, rtol=0)
        if not delta <= 1e-7:
            raise ArithmeticError("Changed commands")
        grad = []
        for r in [a, b]:
            cost = (mass[j] * torch.from_numpy(r.path_cost)).sum()
            grad.append(
                torch.cat(
                    [
                        v.flatten()
                        for v in torch.autograd.grad(
                            cost, tuple(model.parameters()), retain_graph=True
                        )
                    ]
                )
            )
        torch.testing.assert_close(*grad, atol=1e-10, rtol=1e-8)
        print(
            "checked",
            s,
            k,
            j,
            delta,
            (grad[0] - grad[1]).abs().max().item(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument(
        "--sample",
        type=int,
        nargs=3,
        action="append",
        required=True,
        metavar=("SEED", "STEP", "INDEX"),
    )
    args = parser.parse_args()
    compare(args.folder, args.sample, args.device)
