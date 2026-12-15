"""Audit the native optimizer call and Monte Carlo gradient on the complete trees."""

import json
import sys
import tempfile
from pathlib import Path

from jax.flatten_util import ravel_pytree

from .cams_train import (
    Environment,
    init,
    jax,
    np,
    player_jax,
    sampled_loss,
    solver_jax,
)


def audit(path, seed=0, batches=128):
    g = Environment(path)
    params = {
        "d": g.B1.shape[1],
        "feat_dim": len(g.x) + 1,
        "K": g.K,
        "box_acc": 14.0,
        "hidden": 32,
    }
    a, b = player_jax.CAMSInformed(I=2, **params), player_jax.BR(**params)
    r, t = jax.random.split(jax.random.PRNGKey(seed))
    pa, pb = init(a, g, r), init(b, g, t)
    with tempfile.TemporaryDirectory() as tmp:
        solver = solver_jax.DSGDASolver(g, a, pa, b, pb, {}, log_root=tmp)
        (value, aux), grads = solver._vg(pa, pb)
        np.testing.assert_allclose(aux["prob_seq"].sum(), 1.0, atol=1e-10)
        exact = [np.asarray(ravel_pytree(x)[0]) for x in grads]
        estimate = sampled_loss(g, a, b, 256)

        @jax.jit
        def draw(p, q, key):
            (v, _), deriv = estimate(p, q, key)
            return v, *[ravel_pytree(x)[0] for x in deriv]

        records = [
            jax.device_get(draw(pa, pb, key))
            for key in jax.random.split(jax.random.PRNGKey(991), batches)
        ]
        stats = {}
        for name, base, data in zip(
            ("cost", "P1", "P2"), (float(value), *exact), zip(*records)
        ):
            samples = np.stack(data)
            mean = samples.mean(0)
            se = np.linalg.norm(samples.std(0, ddof=1)) / np.sqrt(batches)
            err = np.linalg.norm(mean - base)
            norm = np.linalg.norm(base)
            stats[name] = {
                "norm": float(norm),
                "relative_error": err / norm,
                "error_over_rms_se": err / se,
                "single_batch_relative_rms": se * np.sqrt(batches) / norm,
            }
            if not err < 5 * se:
                raise ArithmeticError(stats)
        return stats


if __name__ == "__main__":
    stats = {k: audit(Path(sys.argv[1]) / f"{k}.npz") for k in ("hexner", "landing")}
    print(json.dumps(stats, indent=2))
