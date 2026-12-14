"""Compare full native tree residuals to independent directional replay."""

import json
from pathlib import Path

import numpy as np

from .lift_ilqr import chain
from .lift_trial_ilqr import model, setup


def inspect(folder):
    task, tree, A, B, X = setup(folder)
    a = np.zeros((tree.n, 8))
    ref = np.load(folder / "root-reference.npz")
    np.testing.assert_allclose(X[-1, -6:], ref["y"][:6], atol=1e-12, rtol=0)
    error = abs(chain(A, B) - ref["J"][0, :, :, :6]).max()
    if error > 5.0e-6:
        raise ArithmeticError("Unverified local chain")

    def analyze(a, A, B, X):
        edge, scale = model(tree, task, a, A, B, X)
        for reg in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0):
            try:
                step = tree.backward(a, edge, reg, scale)
            except ArithmeticError:
                continue
            break
        else:
            raise ArithmeticError("Failed regularized feedback step")
        residual = a - np.clip(
            a - step.gradient / scale * np.r_[np.ones(4), -np.ones(4)], -1.0, 1.0
        )
        metrics = {
            "max": step.residual,
            "unprojected_max": float(abs(step.gradient / scale).max()),
            "above_one": int((abs(step.gradient / scale) > 1).sum()),
            "weighted": float(np.sqrt(tree.reach @ (residual**2 @ scale))),
            "margin": step.margin,
            "damping": reg,
            "worst": list(map(int, np.unravel_index(abs(residual).argmax(), a.shape))),
        }
        return metrics, step, scale

    start, initial, scale = analyze(a, A, B, X)
    trial = np.load(folder / "local-0.0625.npz")
    state, step, _ = analyze(*(trial[k] for k in ["a", "A", "B", "X"]))
    projected = []
    for part in (slice(4), slice(4, 8)):
        d = initial.gradient[:, part] / scale[part]
        projected.append(
            float(
                tree.reach @ np.sum(step.gradient[:, part] * d / abs(d).max(), axis=1)
            )
        )
    s = np.load(folder / "screen.npz")["scores"].sum(0)[2].reshape(2, 2, 2)
    return {
        "initial": start,
        "trial": state,
        "chain_max_error": float(error),
        "projected": projected,
        "direct": s[:, :, 0].tolist(),
        "probe_asymmetry": s[:, :, 1].tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(inspect(Path("runs/ilqr")), indent=2, allow_nan=False))
