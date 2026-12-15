"""Single-atom specialization of the companion lower_dual_neural objective.
Use the companion JAX environment. No action bounds or terminal smoothing.
"""

import sys
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


class Neural:
    def __init__(self, data, width=24):
        for k in data.files:
            setattr(self, k, data[k])
        self.K, self.m = self.base.shape[:2]
        self.n = len(self.x)
        self.dim = self.u[0].size
        self.d = width
        self.shape = (self.K, width * (self.n + 2) + (width + 1) * self.m)
        self.unit = np.sqrt(np.mean(self.u**2))
        self.money = float(np.mean((self.u @ self.R * self.u).sum((1, 2))))
        points = self.points
        self.center = np.mean(points, 1)
        self.scale = np.maximum(np.std(points, 1), 0.035 * np.max(np.abs(points)))
        self.vscale = np.maximum(
            np.sqrt(np.mean(self.v**2, axis=(0, 1))),
            self.unit * (1.0 if self.m > 1 else 0.15),
        )
        self.value_grad = jax.jit(jax.value_and_grad(self.total, 1, has_aux=True))
        self.outer = jax.jit(jax.value_and_grad(self.envelope, 0))
        self.batch = jax.jit(self.costs)

    def init(self, seed=0):
        w = np.zeros(self.shape)
        w[:, : self.d * (self.n + 2)] = np.random.default_rng(seed).normal(
            size=(self.K, self.d * (self.n + 2))
        ) / np.sqrt(self.n + 2)
        return w

    def costs(self, w, r):
        # shape (type, start, flattened controls), whitened in the initial P1 Hessian
        paths = r.reshape(-1, *self.u.shape[1:])
        X = j.broadcast_to(self.x, (len(paths), self.n))
        Z = j.zeros((len(paths), 2))

        def stage(carry, inputs):
            x, z = carry
            a, b, c, f, e, G, W = inputs
            aug = j.concatenate((x, j.ones_like(z[:, :1])), 1)
            u = (
                j.einsum("imn,ibn->ibm", G, aug.reshape(2, -1, self.n + 1))
                + j.einsum("imn,ibn->ibm", W, e.reshape(2, -1, e.shape[-1]))
            ).reshape(e.shape)
            features = j.concatenate(
                (
                    (x - c) / f,
                    (z[:, 1:] - z[:, :1]) / self.money,
                    j.ones_like(z[:, :1]),
                ),
                1,
            )
            hidden = j.tanh(features @ a[: self.d * (self.n + 2)].reshape(-1, self.d))
            v = aug @ b.T + self.vscale * (
                hidden @ a[self.d * (self.n + 2) : -self.m].reshape(self.d, -1)
                + a[-self.m :]
            )
            loss = (
                j.einsum("bi,tij,bj->bt", u, self.R, u)
                - j.einsum("bi,tij,bj->bt", v, self.S, v)
            ) / 2
            return (x @ self.A.T + u @ self.B.T + v @ self.C.T, z - loss), None

        (X, Z), _ = jax.lax.scan(
            stage,
            (X, Z),
            (
                w,
                self.base,
                self.center,
                self.scale,
                paths.swapaxes(0, 1),
                self.gains,
                self.W,
            ),
        )
        X = j.concatenate((X, j.ones_like(X[:, :1])), 1)
        costs = j.einsum("bi,tij,bj->bt", X, self.P, X) / 2 - Z
        return j.stack(j.split(costs, 2))[j.arange(2), :, j.arange(2)]

    def total(self, w, r):
        c = self.costs(w, r)
        return c.sum(), c

    def envelope(self, w, r):
        return -self.p @ self.costs(w, r).min(axis=1)

    def attack(self, w, r, limit=80):
        def fun(y):
            (f, _), g = self.value_grad(w, y.reshape(r.shape))
            return float(f), np.asarray(g).ravel()

        res = minimize(
            fun,
            r.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": limit, "ftol": 1.0e-14, "gtol": 1.0e-9, "maxls": 30},
        )
        paths = res.x.reshape(r.shape)
        c = np.asarray(self.batch(w, paths))
        orig = np.asarray(self.batch(w, r))
        paths = np.where((orig < c)[:, :, None], r, paths)
        return np.minimum(c, orig), paths

    def starts(self, count, seed):
        rng = np.random.default_rng(seed)
        r = rng.normal(size=(2, count, self.dim)) * np.sqrt(self.money / self.dim)
        r[:, 0] = 0
        r[:, 1] *= 0.025
        r[:, 2:] *= np.geomspace(0.05, 5, count - 2)[None, :, None]
        return r

    def fit(self, steps, *, seed=0, seconds=None, trace=None):
        n = int(steps[-1])
        r = self.starts(8, 21)
        w = self.init(seed)
        seen = [w]
        m = q = 0.0
        elapsed = 0.0
        for step in range(1, n + 1):
            start = perf_counter()
            costs, y = self.attack(w, r, 24)
            order = np.argsort(costs, axis=1)
            r[:, :4] = np.take_along_axis(y, order[:, :4, None], axis=1)
            r[:, 4:] = self.starts(8, step + 71)[:, 4:]
            v, g = self.outer(w, y)
            g = np.asarray(g)
            m = 0.9 * m + 0.1 * g
            q = 0.999 * q + 0.001 * g * g
            lr = 0.003 * (0.05 + 0.95 * np.cos(np.pi * step / (2 * n)) ** 2)
            w = w - lr * m / (1 - 0.9**step) / (
                np.sqrt(q / (1 - 0.999**step)) + 1.0e-12
            )
            elapsed += perf_counter() - start
            done = seconds is not None and elapsed >= seconds
            if step in steps or done:
                seen.append(w)
                if trace is not None:
                    trace.append({"step": step, "time": elapsed})
            if done:
                break
            if step % 50 == 0:
                print(step, float(-v), flush=True)
        return np.array(seen)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for name in sys.argv[2:]:
        print(name, flush=True)
        a = Neural(np.load(folder / f"{name}.npz"))
        steps = np.load(f"results/simultaneous/joint/{name}-p1.npz")["steps"]
        w = a.fit(steps)
        np.savez_compressed(folder / f"{name}-net.npz", steps=steps, w=w)
