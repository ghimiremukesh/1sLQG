"""Full ten-move P1 training, with the simultaneous response used only to score."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.primal_response import best_response, fixed_tree

from .drone_landing import DATA, DroneLanding
from .lq_audit import hexner


def probabilities(z, k):
    """One pair of action logits per type at every internal node."""
    levels = z.softmax(-1).split([2**j for j in range(k)])
    return torch.stack(
        [torch.nn.functional.pad(r, (0, 0, 0, 0, 0, 2**k - len(r))) for r in levels]
    )


def initial_logits(game, seed, warm):
    n = 2**game.cfg.K - 1
    if warm:
        if not isinstance(game, DroneLanding):
            raise ValueError("Warm start uses the saved landing policy")
        with np.load(DATA, allow_pickle=False) as archive:
            odds = torch.tensor(archive["log_odds"], dtype=game.dtype)
        return torch.stack([odds / 2, -odds / 2], -1)
    return torch.tensor(
        np.random.default_rng(seed).normal(scale=0.15, size=(n, 2, 2)), dtype=game.dtype
    )


def run(name, seed, updates, interval, output, warm=False, lr=0.03):
    if updates < 0 or interval <= 0 or lr <= 0:
        raise ValueError("Invalid training parameters")
    torch.set_num_threads(1)
    g = {"hexner": lambda: hexner(10), "landing": DroneLanding}[name]()
    x, p, k = g.default_initial_state(), g.default_prior(), g.cfg.K
    z = initial_logits(g, seed, warm).requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)
    rows, saved = [], []
    start = perf_counter()
    train_s = 0.0
    for j in range(updates + 1):
        begin = perf_counter()
        opt.zero_grad(set_to_none=True)
        a = probabilities(z, k)
        _, _, sol = fixed_tree(g, a, p)
        objective = sol.value_at_root(x)
        objective.backward()
        if not torch.isfinite(objective) or not torch.isfinite(z.grad).all():
            raise ArithmeticError(f"Invalid primal loss or derivative at {j}")
        train_s += perf_counter() - begin
        if j % interval == 0 or j == updates:
            r = best_response(g, a.detach(), x, p)
            np.testing.assert_allclose(r.primal, objective.item(), atol=1e-12, rtol=0)
            rows.append(
                {
                    "update": j,
                    "primal": r.primal,
                    "br_p2": r.value,
                    "grad_inf": z.grad.abs().max().item(),
                }
            )
            saved.append(z.detach().numpy().copy())
            print(j, round(perf_counter() - start, 3), rows[-1], flush=True)
        if j < updates:
            begin = perf_counter()
            opt.step()
            train_s += perf_counter() - begin
    wall_s = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results = {
        "game": name,
        "seed": None if warm else seed,
        "warm_start": warm,
        "horizon": k,
        "tau": g.cfg.tau,
        "separation": 1e-3,
        "optimizer": "Adam",
        "lr": lr,
        "rows": rows,
        "train_s": train_s,
        "wall_s": wall_s,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "checkpoints.npz",
        logits=np.stack(saved),
        update=np.array([row["update"] for row in rows]),
    )
    (output / "trace.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["hexner", "landing"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--interval", type=int, default=25)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--lr", type=float, default=0.03)
    args = parser.parse_args()
    run(**vars(args))
