"""Test one-action execution from saved learned initial targets.

Reports the shortfall implied by the initial target and the exact
continuation, an upper bound on the policy's gap, and checks full
trajectories after independent deviations. Never fits on test starts.
"""

import argparse
import json
from pathlib import Path

import torch

from oslqg_bench.lq.dual_actor import DualActor
from oslqg_bench.lq.dual_pure import PurePolicy

from .amortized_security import COMMON, TEST
from .dual_fit import dataset
from .fit_security import problem


def audit(folder, name, seed, step):
    game, x0, p0 = problem(name)
    x, p = dataset(name, 64, TEST)
    x = torch.cat([x, x.new_tensor(x0)[None]])
    p = torch.cat([p, p.new_tensor(p0)[None]])
    ck = torch.load(
        folder / f"{name}-{seed}-{step}.pt", weights_only=True, map_location="cpu"
    )
    if any(
        ck["record"][k] != v
        for k, v in zip(("name", "seed", "step"), (name, seed, step), strict=True)
    ):
        raise ValueError("Mismatched checkpoint")
    actor = DualActor(x.shape[1], 2, game.cfg.K).double()
    actor.load_state_dict(ck["model"])
    pi = PurePolicy(game, actor)
    st = pi.stages[0]
    z = pi.initialize(x, p)
    opt = st.support(x, p)
    initial = st.pure(x, z)[0]
    gap = ((opt - z) * p).sum(-1) + initial
    if not torch.isfinite(gap).all() or gap.min() < -1e-9:
        raise ArithmeticError("Inconsistent initial support")
    A, B, D, Q, q, c = [
        torch.as_tensor(getattr(game, k), dtype=x.dtype)
        for k in ("A", "B1", "B2", "Q", "q", "c")
    ]
    rng = torch.Generator().manual_seed(TEST + 1)
    max_increase = -float("inf")
    for scale in [0.0, 0.1, 1.0, 5.0]:
        X, Z = x, z
        last = initial
        for k in range(game.cfg.K):
            v = pi.act(k, X, Z)
            u = scale * torch.randn(len(x), B.size(1), dtype=x.dtype, generator=rng)
            X, Z = X @ A.T + u @ B.T + v @ D.T, pi.advance(Z, u, v)
            if k + 1 < len(pi.stages):
                now = pi.stages[k + 1].pure(X, Z)[0]
            else:
                costs = 0.5 * torch.einsum("bi,kij,bj->bk", X, Q, X) + X @ q.T + c
                now = (Z - costs).max(-1).values
            if not torch.isfinite(now).all():
                raise ArithmeticError("Invalid replay")
            max_increase = max(max_increase, float((now - last).max()))
            last = now
    if max_increase > 1.0e-8:
        raise ArithmeticError("Shortfall increased on a deviation")
    return {
        "game": name,
        "seed": seed,
        "step": step,
        "mean": float(gap[:-1].mean()),
        "maximum": float(gap[:-1].max()),
        "additional_problem_default": float(gap[-1]),
        "max_increase": max_increase,
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps", type=int, nargs="+", default=[0, 1500])
    args = a.parse_args()
    torch.set_num_threads(1)
    for name in COMMON:
        for step in args.steps:
            print(
                json.dumps(audit(args.folder, name, args.seed, step), allow_nan=False),
                flush=True,
            )
