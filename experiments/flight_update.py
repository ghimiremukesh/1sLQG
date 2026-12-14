"""Compare complete matched P1 updates with optional batched flight derivatives.

This timing diagnostic always replays every path. Repetitions start from the
same parameters and Adam state. They are not independent training seeds.
"""

import argparse
import json
from contextlib import closing
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_active import solve_active
from oslqg_bench.lq.flight_curvature import check_trajectory
from oslqg_bench.lq.flight_history import FlightHistory, lifted, replay
from oslqg_bench.tasks import make_task

from .flight_native import FlightSignals, batch
from .flight_tangents import Tangents


def update(engine, tree, signals, seed, tangents):
    torch.manual_seed(seed)
    model = FlightSignals(len(signals.histories), 3.0).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x, p = batch(seed, 0)
    rng = np.random.default_rng([seed, 0, 9807])
    start = perf_counter()
    masses = torch.stack(
        [
            signals.masses(z, prior)
            for z, prior in zip(model(x[:2], p[:2]), p[:2], strict=True)
        ]
    )
    paths = []
    checks = []
    inner = physical = 0.0
    for i, mass in enumerate(masses):
        reset = int(rng.integers(2**31))
        if p[i, 0].item() != rng.choice([0.25, 0.5, 0.75]):
            raise ArithmeticError("Inconsistent prior")
        public = engine.reset(reset, 0)
        np.testing.assert_array_equal(public, x[i].numpy())
        m = mass.detach().numpy()
        begin = perf_counter()
        obs = tree.play(lifted(public), m, np.zeros(tree.ushape), np.zeros(tree.vshape))
        result, guards = solve_active(
            tree, obs, m, repeated=True, budget=180, tangents=tangents
        )
        curvature = check_trajectory(tree, result, guards=guards)
        inner += perf_counter() - begin
        begin = perf_counter()
        r = result.rollout
        rr = replay(tree, r, engine, reset, m)
        rr.check()
        physical += perf_counter() - begin
        paths.append(r.path_cost)
        checks.append((np.c_[r.u, r.v], guards, curvature.margin, rr.state_error))
    loss = (masses * torch.from_numpy(np.stack(paths))).sum() / len(masses)
    loss.backward()
    grad = torch.cat([v.grad.flatten() for v in model.parameters()]).clone()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    elapsed = perf_counter() - start
    weights = torch.cat([v.detach().flatten() for v in model.parameters()])
    return (
        {
            "objective": loss.item(),
            "inner_s": inner,
            "replay_s": physical,
            "seconds": elapsed,
            "max_state_error": max(c[-1] for c in checks),
            "margin": min(c[2] for c in checks),
        },
        checks,
        grad,
        weights,
    )


def benchmark(seed, cuda, repeats):
    torch.set_num_threads(1)
    signals = BinarySignals(30, seed, 0.03)
    tree = FlightHistory(make_task("flight-bullet"), signals.paths)
    device = "cuda" if cuda else "compiled_cpu"
    kernel = Tangents(cuda)
    with closing(make_engine(tree.task)) as engine:
        ref = None
        for k in range(repeats + 1):
            for mode in ["reference", device] if k % 2 == 0 else [device, "reference"]:
                row, checks, grad, weights = update(
                    engine,
                    tree,
                    signals,
                    seed,
                    None if mode == "reference" else kernel.numpy,
                )
                if ref is None:
                    ref = checks, grad, weights, row["objective"]
                for (a, g, *_), (b, h, *_) in zip(checks, ref[0], strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)
                    if g != h:
                        raise ArithmeticError("Changed controller switches")
                np.testing.assert_allclose(row["objective"], ref[3], atol=1e-10, rtol=0)
                torch.testing.assert_close(grad, ref[1], atol=1e-9, rtol=1e-8)
                torch.testing.assert_close(weights, ref[2], atol=1e-7, rtol=0.0)
                row.update(
                    mode=mode,
                    seed=seed,
                    trial=k,
                    warmup=k == 0,
                    grad_error=(grad - ref[1]).abs().max().item(),
                    weight_error=(weights - ref[2]).abs().max().item(),
                )
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    benchmark(args.seed, args.cuda, args.repeats)
