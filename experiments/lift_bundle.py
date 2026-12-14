"""Antithetic rollout estimates for the original native ordered tree."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_full_probe import load


def rollout(a):
    task, t, _, _, _ = load()
    snaps = {-1: sim.root}
    cost = np.zeros(t.n)
    lost = 0.0
    pose = np.empty((t.n, 6))
    assert abs(a).max() <= 1.0
    for e, j in enumerate(t.parent):
        sim.local.h.restore(snaps[j])
        u = a[e]
        y, done, detail = sim.local.env.advance(u[:4], u[4:])
        assert not done
        pose[e] = y[:6]
        if t.depth[e] == 31:
            cost[e] = sum(
                t.post[e, i] * (y @ task.Q[i] @ y / 2 + task.q[i] @ y + task.c[i])
                for i in range(2)
            )
        lost += t.reach[e] * (1 - detail["both_grasped"]) / 32
        snaps[e] = sim.local.h.save()
    return cost[t.idx[:, -1]], pose, float(lost)


def conditional(t, leaf):
    reach = t.reach[t.idx[:, -1]]
    result = np.zeros((t.n, *leaf.shape[2:]))
    for path, w, v in zip(t.idx, reach, leaf, strict=True):
        result[path] += w * v
    return result / t.reach.reshape((-1,) + (1,) * (result.ndim - 1))


def estimate(t, a, noise, diff, covariance, scale):
    # Undo temporal covariance before conditioning on a shared action.
    # Reapply the positive temporal preconditioner to the tree gradient.
    scores = np.linalg.solve(covariance, noise)
    term = np.einsum("pl,ptj->ltj", diff, scores) / len(noise)
    gradient = a + conditional(t, term) / scale
    smooth = np.einsum("ts,lsj->ltj", covariance, gradient[t.idx])
    return conditional(t, smooth) / covariance.sum(1)[t.depth, None]


def run(folder, steps=12):
    task, t, a, ref, _ = load()
    scale = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    rng = np.random.default_rng(92681)
    history = []
    prev = np.zeros_like(a)
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        for i in range(steps + 1):
            sigma = (0.10, 0.055, 0.025, 0.01)[min(i // 3, 3)]
            rho = (0.96, 0.9, 0.8, 0.6)[min(i // 3, 3)]
            K = rho ** np.abs(np.subtract.outer(np.arange(32), np.arange(32)))
            noise = np.linalg.cholesky(K) @ rng.normal(size=(10, 32, 8))
            params = [a] + [
                np.clip(a + sign * sigma * z[t.depth], -1, 1)
                for z in noise
                for sign in (1, -1)
            ]
            results = list(pool.map(rollout, params))
            costs, pose, lost = results[0]
            if not i:
                np.testing.assert_allclose(pose, ref, atol=1e-12, rtol=0)
            val = t.reach[t.idx[:, -1]] @ costs + 0.5 * t.reach @ (a**2 @ scale)
            values = np.stack([r[0] for r in results[1:]])
            diff = (values[::2] - values[1::2]) / (2 * sigma)
            g = estimate(t, a, noise, diff, K, scale)
            rms = np.sqrt(t.reach @ (g.reshape(t.n, 2, 4) ** 2).sum(2) / 128)
            step = g / np.repeat(np.maximum(1, rms / 0.15), 4)
            report = {
                "iteration": i,
                "sigma": sigma,
                "rho": rho,
                "value": float(val),
                "lost": lost,
                "rms": rms.tolist(),
                "max": float(abs(a).max()),
                "terminal_z": float(t.reach[t.idx[:, -1]] @ pose[t.idx[:, -1], 2]),
            }
            print(json.dumps(report), flush=True)
            history.append(report)
            np.savez(folder / f"bundle-{i}.npz", a=a, pose=pose, g=g)
            (folder / "bundle.json").write_text(
                json.dumps(history, indent=2, allow_nan=False)
            )
            # Optimistic gradient with restart at each bandwidth.
            delta = step if i % 3 == 0 else 1.5 * step - 0.5 * prev
            a = np.clip(a - (0.5 if i < 6 else 0.25) * delta, -1, 1)
            prev = step


if __name__ == "__main__":
    run(Path("runs/ilqr"))
