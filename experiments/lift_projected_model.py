"""Full-tree saddle proposals from symmetric native terminal pose differences."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_bundle import rollout
from .lift_full_probe import load


def solve(t, a, local, z, q, scale, limit):
    # Minimize/maximize a linearized terminal-pose quadratic with signed
    # proximal effort. Work in terminal coordinates via Woodbury.
    leaves = t.idx[:, -1]
    weights = np.sqrt(t.reach[leaves, None] * q)
    J = np.zeros((len(leaves), len(q), t.n, 8))
    for i, path in enumerate(t.idx):
        J[i][:, path, :] = local[i]
    norm = np.sqrt(t.reach[:, None] * abs(scale))
    L = (J * weights[:, :, None, None] / norm).reshape(weights.size, -1)
    rhs = (weights * z).ravel()
    sign = np.tile(np.sign(scale), t.n)
    v = (a * norm).ravel()
    p2 = L[:, sign < 0]
    lam = float(np.linalg.eigvalsh(p2 @ p2.T)[-1])
    alpha = max(1.0, lam + 0.05)
    S = (L * sign) @ L.T
    for _ in range(48):
        y = np.linalg.solve(alpha * np.eye(len(S)) + S, alpha * rhs - L @ v)
        delta = -(v + sign * (L.T @ y)) / alpha
        err = np.max(abs(alpha * delta + v + sign * (L.T @ (rhs + L @ delta))))
        u = delta.reshape(a.shape) / norm
        if abs(u).max() <= limit:
            return u, alpha, lam, float(err)
        alpha *= 2
    raise ArithmeticError("No admissible proximal parameter")


def directions(k):
    # One constant profile plus one rotating cosine mode.
    phase = np.arange(32) + 0.5
    basis = np.stack([np.ones(32), np.sqrt(2) * np.cos(np.pi * phase * k / 32)])
    return np.einsum("bt,ij->bitj", basis, np.eye(8)).reshape(-1, 32, 8)


def run(folder):
    task, t, a, _, _ = load()
    scale = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    leaves = t.idx[:, -1]
    q = task.Q[0].diagonal()[:6]
    target = -(t.post[leaves] @ task.q[:, :6]) / q
    history = []
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        for i, (k, h, limit) in enumerate(
            [
                (1, 0.15, 0.25),
                (1, 0.1, 0.2),
                (2, 0.075, 0.15),
                (1, 0.05, 0.1),
                (3, 0.04, 0.08),
                (1, 0.025, 0.06),
                (2, 0.02, 0.04),
                (1, 0.01, 0.03),
            ]
        ):
            D = directions(k)
            actions = [a] + [
                np.clip(a + s * h * d[t.depth], -1, 1) for d in D for s in (1, -1)
            ]
            results = list(pool.map(rollout, actions))
            costs, pose, lost = results[0]
            value = t.reach[leaves] @ costs + 0.5 * t.reach @ (a**2 @ scale)
            out = np.array([r[1][leaves] for r in results[1:]])
            slopes = (out[::2] - out[1::2]) / (2 * h)
            local = np.einsum("dlq,dtj->lqtj", slopes, D) / 32
            step, alpha, lam, error = solve(
                t, a, local, pose[leaves] - target, q, scale, limit
            )
            assert error < 1e-9
            row = {
                "iteration": i,
                "value": float(value),
                "lost": lost,
                "z": float(t.reach[leaves] @ pose[leaves, 2]),
                "max": float(abs(a).max()),
                "alpha": alpha,
                "p2_curvature": lam,
                "model_error": error,
                "step": float(abs(step).max()),
            }
            print(json.dumps(row), flush=True)
            history.append(row)
            np.savez(folder / f"pose-{i}.npz", a=a, pose=pose)
            (folder / "pose-model.json").write_text(
                json.dumps(history, indent=2, allow_nan=False)
            )
            a = np.clip(a + step, -1, 1)
        costs, pose, lost = pool.submit(rollout, a).result()
        np.savez(folder / "pose-8.npz", a=a, pose=pose)
        print(
            "final",
            t.reach[leaves] @ costs + 0.5 * t.reach @ (a**2 @ scale),
            lost,
            flush=True,
        )


if __name__ == "__main__":
    run(Path("runs/ilqr"))
