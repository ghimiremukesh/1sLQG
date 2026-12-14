"""Independent simultaneous tracking response and MPE replay for all leaves."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.navigation_box import NavigationBox, evaluate
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .navigation_box import Network, cases, objective


def verify(engine, case, t, m, r):
    reset, _, kind, *_ = scenario(case)
    total = 0.0
    for j, path in enumerate(t.paths):
        engine.reset(reset, kind)
        for k, (u, v) in enumerate(zip(r.u[j], r.v[j], strict=True)):
            x, done, _ = engine.advance(u, v)
            if done:
                raise ArithmeticError("Early termination in navigation")
            for i in range(2):
                total += m[j, i] * t.task.cost(x, u, v, i, k == len(path) - 1)
    if not np.isclose(total, r.cost, atol=1.0e-11, rtol=0):
        raise ArithmeticError("MPE disagreement")
    return abs(total - r.cost)


def fraction(t, m):
    """Total proportion of prior variance explained after each observation."""
    p = m.sum(0)
    scores = []
    for k in range(25):
        idx = t.edge.index[:, k]
        a, b = [np.bincount(idx, weights=w) for w in m.T]
        keep = a + b > 0
        scores.append(1.0 - (a[keep] * b[keep] / (a + b)[keep]).sum() / p.prod())
    return np.array(scores)


@torch.no_grad()
def run(folder, output, arm, seed, *, iteration=5000, delta=1.0e-3, swap=False):
    torch.set_num_threads(1)
    X, P = cases(1200000, 100)
    task = make_task("navigation")
    # Analytical value is computed for evaluation only.
    reference = FullHorizonPlanner(task, 25, 64, "cpu")
    c = 0.0
    first = None
    for remaining, d in enumerate(reference.delta, 1):
        if c + d.item() >= 0:
            first = task.steps - remaining
        c = min(0.0, c + d.item())
    if arm in ("lq", "box"):
        with np.load(folder / f"{arm}-{seed}.npz", allow_pickle=False) as data:
            s = BinarySignals(25, seed, float(data["branching"]))
            t = NavigationBox(s.paths)
            np.testing.assert_array_equal(data["paths"], t.paths)
            n = Network(len(s.histories)).double()
            n.load_state_dict(
                torch.load(
                    folder / f"{arm}-{seed}-{iteration}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            n.eval()
            val, *_ = objective(n, s, t, *cases(900000, 16), arm == "box")
            j = np.flatnonzero(data["iteration"] == iteration).item()
            np.testing.assert_allclose(
                val.numpy(), data["validation"][j], rtol=0, atol=1.0e-12
            )
            logits = n(X, P)
    elif arm == "analytical":
        if first is None:
            raise ValueError("No disclosure in the unconstrained solution")
        t = NavigationBox([(0,) * 25, (0,) * first + (1,) * (25 - first)])
    elif arm == "immediate":
        t = NavigationBox([(0,) * 25, (1,) * 25])
    elif arm == "pool":
        t = NavigationBox([(0,) * 25])
    else:
        raise ValueError(arm)
    engine = make_engine(task)
    rows = []
    try:
        for j, (x, p) in enumerate(zip(X, P, strict=True)):
            prior = p.numpy()
            if arm in ("lq", "box"):
                m = s.masses(logits[j], prior).numpy()
            else:
                m = (
                    np.diag(prior)
                    if arm in ("immediate", "analytical")
                    else prior[None, :]
                )
            reference_value = (
                0.5 * x @ reference.P[-1] @ x
                + p @ (reference.r[-1] @ x + reference.c[-1])
                + p.prod() * c
            )
            legal = (arm not in ("lq", "analytical")) != swap
            a, b = [
                t.tracking(x.numpy(), m, i, limit=1.0 if legal else np.inf)
                for i in (1, 2)
            ]
            q = evaluate(t, x.numpy(), m, bounded=legal, delta=delta)
            error = verify(engine, 1200000 + j, t, m, q)
            scores = fraction(t, m)
            if (np.diff(scores) < -1.0e-12).any():
                raise ArithmeticError("Invalid posterior variance")
            rows.append(
                {
                    "case": 1200000 + j,
                    "prior": prior.tolist(),
                    "state": x.tolist(),
                    "unconstrained_minimum": float(reference_value),
                    "primal": a.value - b.value,
                    "cost": q.cost,
                    "posterior_variance_explained": scores.tolist(),
                    "shifts": float(q.shifts),
                    "clipped": float(q.clipping),
                    "active": float(q.active),
                    "response_gap": float(q.response_gap),
                    "replay_error": float(error),
                }
            )
    finally:
        engine.close()
    output.mkdir(exist_ok=True, parents=True)
    out = output / f"{arm}-{seed}.json"
    out.write_text(
        json.dumps(
            {
                "arm": arm,
                "seed": seed,
                "iteration": iteration,
                "delta": delta,
                "swap": swap,
                "leaves": len(t.paths),
                "rows": rows,
            },
            allow_nan=False,
        )
        + "\n"
    )
    print(
        arm,
        seed,
        np.mean([d["cost"] for d in rows]),
        np.mean([d["primal"] for d in rows]),
        np.mean([d["unconstrained_minimum"] for d in rows]),
        np.round(np.mean([d["posterior_variance_explained"] for d in rows], 0)[17:], 4),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("arm", choices=["lq", "box", "immediate", "pool", "analytical"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--iteration", type=int, default=5000)
    ap.add_argument("--delta", type=float, default=1.0e-3)
    ap.add_argument(
        "--swap",
        action="store_true",
        help="Hold the signals fixed and switch only the tracking law.",
    )
    run(**vars(ap.parse_args()))
