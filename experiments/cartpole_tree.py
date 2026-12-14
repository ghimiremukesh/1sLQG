"""Matched 50-decision CartPole fits. Store policies before any response search."""

import argparse
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.cartpole_signals import Signals, envelope

from .lq_private import INITIAL

ARMS = ("lq", "original", "tangent", "native")


def fit(
    output,
    arm,
    seed,
    *,
    updates=5000,
    branching=0.03,
    bias=3.0,
    lr=0.03,
    x=None,
    p=None,
):
    """Per-instance logits. All arms start with the same law for a given seed."""
    if arm not in ARMS or not isinstance(updates, int) or updates < 0:
        raise ValueError("Invalid arm or iteration budget")
    x = np.asarray(INITIAL["cartpole"] if x is None else x, dtype=float)
    p = np.asarray([0.5, 0.5] if p is None else p, dtype=float)
    setup = perf_counter()
    signals = Signals(seed, branching)
    solver = signals.physical(arm)
    z = signals.initial(bias).requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)
    warm = None
    record = {
        k: []
        for k in (
            "iteration",
            "logits",
            "primal",
            "gradient",
            "seconds",
            "active",
            "margin",
            "residual",
            "iterations",
            "min_reach",
            "cold_error",
        )
    }
    # Include compilation in setup rather than in gradient update time.
    solver.solve(x, signals.masses(z, p).detach().numpy(), tol=1.0e-12)
    overhead = perf_counter() - setup
    elapsed = 0.0
    max_residual = 0.0
    min_margin = np.inf
    max_active = 0
    for i in range(updates + 1):
        start = perf_counter()
        opt.zero_grad()
        mass = signals.masses(z, p)
        value, y = envelope(solver, x, mass, warm=warm, tol=1.0e-12)
        value.backward()
        warm = y.variables
        max_residual = max(max_residual, y.residual)
        min_margin = min(min_margin, y.margin)
        max_active = max(max_active, y.active)
        grad = z.grad.norm().item()
        if not np.isfinite(grad):
            raise ArithmeticError("Invalid logit derivative")
        step = perf_counter() - start
        if i in (0, 1, 5, 10, 20, 50, 100, 200, updates) or i % 250 == 0:
            m = mass.detach().numpy()
            cold = solver.solve(x, m, tol=1.0e-12)
            error = abs(cold.variables - y.variables).max()
            if error > 1.0e-8 or abs(cold.value - y.value) > 1.0e-11:
                raise ArithmeticError("Warm and cold solutions disagree")
            row = (
                i,
                z.detach().numpy().copy(),
                y.value,
                grad,
                elapsed,
                y.active,
                y.margin,
                y.residual,
                y.iterations,
                m.sum(1).min(),
                error,
            )
            for key, item in zip(record, row, strict=True):
                record[key].append(item)
            print(seed, arm, i, y.value, grad, round(elapsed, 3), flush=True)
        if i < updates:
            start = perf_counter()
            opt.step()
            elapsed += step + perf_counter() - start
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{arm}-{seed}.npz"
    np.savez_compressed(
        target,
        **record,
        arm=arm,
        seed=seed,
        branching=branching,
        bias=bias,
        lr=lr,
        x=x,
        p=p,
        paths=np.array(signals.paths),
        nodes=len(solver.nodes),
        setup_seconds=overhead,
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        max_residual=max_residual,
        min_margin=min_margin,
        max_active=max_active,
    )
    return target


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("seed", type=int)
    ap.add_argument("--arm", choices=ARMS, nargs="+", default=ARMS)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--branching", type=float, default=0.03)
    ap.add_argument("--bias", type=float, default=3.0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    for arm in a.arm:
        fit(
            a.output, arm, a.seed, updates=a.updates, branching=a.branching, bias=a.bias
        )
