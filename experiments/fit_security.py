"""Fit and independently score causal affine policies for simultaneous LQ games."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oslqg_bench.lq.security import SequenceGame
from oslqg_bench.tasks import make_task

from .drone_landing import DroneLanding
from .lq_audit import hexner
from .lq_private import INITIAL


def problem(name, steps=10):
    if name == "coupled":
        game = SimpleNamespace(
            cfg=SimpleNamespace(K=3, tau=1.0),
            A=[[1.1]],
            B1=[[0.25]],
            B2=[[0.15]],
            R=[[[1.3]], [[1.7]]],
            S=[[[2.5]], [[3.0]]],
            Q=[[[2.0]], [[2.0]]],
            q=[[2.0], [-2.0]],
            c=[1.0, 1.0],
        )
        return game, np.array([0.3]), np.array([0.45, 0.55])
    if name in ("hexner", "landing"):
        g = hexner(steps) if name == "hexner" else DroneLanding()
        return g, g.default_initial_state().numpy(), g.default_prior().numpy()
    task = make_task(name)
    game = SimpleNamespace(
        cfg=SimpleNamespace(K=task.steps, tau=task.dt),
        **{
            key: getattr(task, key)
            for key in ("A", "B1", "B2", "Q", "R", "S", "q", "c")
        },
    )
    return game, np.array(INITIAL.get(name, np.zeros(task.nx))), np.array([0.5, 0.5])


def replay(game, initial, policy, path, kind):
    """Compute a realized payoff from the original stage dynamics."""
    A, B1, B2, R, S, Q, q, c = (
        np.asarray(getattr(game, key), dtype=float)
        for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    )
    x = initial.copy()
    cost = 0.0
    for t, u in enumerate(path):
        v = policy.action(path[:t])
        cost += game.cfg.tau * (u @ R[kind] @ u - v @ S[kind] @ v) / 2
        x = A @ x + B1 @ u + B2 @ v
    return float(cost + x @ Q[kind] @ x / 2 + q[kind] @ x + c[kind])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--game",
        choices=[
            "hexner",
            "coupled",
            "navigation",
            "flight-bullet",
            "landing",
            "flight-landing",
            "cartpole",
            "manipulation",
        ],
        required=True,
    )
    parser.add_argument("--steps", type=int, help="Hexner grid size (default 10)")
    parser.add_argument("--prior", type=float, help="Probability of the first type")
    parser.add_argument(
        "--save",
        type=Path,
        help="Write a new .npz file with policies and initial conditions",
    )
    args = parser.parse_args()
    if args.steps is not None and (args.game != "hexner" or args.steps < 1):
        parser.error("--steps requires Hexner and a positive horizon")
    torch.set_num_threads(1)
    g, x, p = problem(args.game, args.steps or 10)
    if args.prior is not None:
        p = np.array([args.prior, 1 - args.prior])
    seq = SequenceGame.condense(g, x)
    try:
        result = seq.fit(p)
    except ValueError as e:
        parser.error(str(e))
    J = float(
        p @ [replay(g, x, result.p2, path, i) for i, path in enumerate(result.p1)]
    )
    if not result.lower - 1e-8 <= J <= result.upper + 1e-8:
        raise ArithmeticError("Original dynamics disagree with response bounds")
    first = next(
        (
            t + 1
            for t, (a, b) in enumerate(zip(*result.p1, strict=True))
            if not np.array_equal(a, b)
        ),
        None,
    )
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
        with args.save.open("xb") as stream:
            np.savez_compressed(
                stream,
                game=args.game,
                initial=x,
                prior=p,
                paths=result.p1,
                gain=result.p2.gain,
                offset=result.p2.offset,
                security=result.security,
                lower=result.lower,
                upper=result.upper,
            )
    print(
        json.dumps(
            {
                "game": args.game,
                "steps": seq.steps,
                "prior": p.tolist(),
                "iterations": result.iterations,
                "optimizer_stop": result.status,
                "security": result.security.tolist(),
                "dual_difference": float(result.security[0] - result.security[1]),
                "lower": result.lower,
                "realized": J,
                "upper": result.upper,
                "gap": result.gap,
                "first_distinct_move": first,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
