"""Audit a two-type LQ signaling checkpoint independently of its training objective."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import block_diag

from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.tasks import make_task

from .timing import bound, corrections, terms


def innovation_costs(task, simultaneous):
    """Condense the terminal response to one posterior innovation at each date.

    The innovation is orthogonal to earlier observations. Under simultaneous
    timing P2 cannot react until the next stage. All responses to that single
    innovation can therefore be solved jointly in sequence form.
    """
    if any(not np.array_equal(a[0], a[1]) for a in (task.Q, task.R, task.S)):
        raise ValueError("This identity needs common quadratic terms.")
    k = task.steps
    m = task.nu
    powers = [np.linalg.matrix_power(task.A, j) for j in reversed(range(k))]
    u, v = [np.hstack([p @ b for p in powers]) for b in (task.B1, task.B2)]
    w = []
    for j in range(k):
        U = u[:, m * j :]
        V = v[:, m * (j + int(simultaneous)) :]
        B = np.c_[U, V]
        H = B.T @ task.Q[0] @ B + task.dt * block_diag(
            np.kron(np.eye(U.shape[1] // m), task.R[0]),
            -np.kron(np.eye(V.shape[1] // m), task.S[0]),
        )
        f = B.T @ (task.q[1] - task.q[0])
        w.append(-0.5 * f @ np.linalg.solve(H, f))
    return np.asarray([*w, 0.0])


def check(path, task, seed, weights):
    ck, model = restore(path, "cpu")
    cfg = ck["config"]
    if not (
        cfg.get("full_horizon")
        and cfg["task"] == task.name
        and cfg["seed"] == seed
        and cfg["steps"] == cfg["depth"] == model.game.cfg.K == task.steps
        and len(ck["updates"]) == 300
        and np.isclose(model.game.cfg.T, task.dt * task.steps)
    ):
        raise ValueError(f"Wrong checkpoint at {path}")
    for key in ("A", "B1", "B2", "Q", "q", "c", "R", "S"):
        np.testing.assert_array_equal(
            getattr(model.game, key).numpy(), getattr(task, key)
        )
    (*_, d), r = terms(model.game)
    torch.testing.assert_close(model.delta, d)
    fraction = model.strengths().detach().square()
    t = fraction.numpy()[::-1]
    remaining = np.r_[1, np.cumprod(1 - t)]
    mass = np.r_[remaining[:-1] * t, remaining[-1]]
    row = {
        "seed": seed,
        "sha256": checkpoint_id(path),
        "peak_move": int(mass.argmax() + 1) if mass.argmax() < task.steps else None,
        "peak_fraction": float(mass.max()),
    }
    for pattern, b in [("primal", 0 * d), ("simultaneous", r)]:
        w = weights[pattern]
        np.testing.assert_allclose(
            w[:-1], (b - d.cumsum(0)).flip(0).numpy(), atol=1e-11, rtol=1e-11
        )
        gap = (mass @ w - w.min()) / 4
        np.testing.assert_allclose(
            gap,
            (corrections(fraction, d, b)[-1] - bound(d, b)).item() / 4,
            atol=1e-12,
            rtol=0,
        )
        row[pattern] = {
            "optimal_move": int(w.argmin() + 1) if w.argmin() < task.steps else None,
            "equal_prior_split_gap": float(gap),
        }
    return row


def audit(name, root):
    task = make_task(name)
    weights = {
        "primal": innovation_costs(task, False),
        "simultaneous": innovation_costs(task, True),
    }
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(
            pool.map(lambda i: check(root / f"{i}.pt", task, i, weights), range(5))
        )
    return {
        "task": name,
        "K": task.steps,
        "T": task.steps * task.dt,
        "innovation_costs": {k: v.tolist() for k, v in weights.items()},
        "policies": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("navigation", "flight-bullet", "manipulation"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    save_json(args.output, audit(args.task, args.directory))
