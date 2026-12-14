"""Check JAX actor and response derivatives against central differences."""

from pathlib import Path

import numpy as np

from .one_audit import Neural, encode, physical


def check(folder, name):
    a = Neural(np.load(folder / f"{name}.npz"))
    rng = np.random.default_rng(129)
    w = np.load(folder / f"{name}-net.npz")["w"][-1]
    r = a.starts(4, 301)[:, 2:3]
    path = physical(a, w, r[:, 0])
    np.testing.assert_allclose(encode(a, w, path[1]), r[:, 0], rtol=1.0e-8, atol=1.0e-9)
    np.testing.assert_allclose(path[0], a.batch(w, r)[:, 0], rtol=1.0e-9, atol=1.0e-10)
    _, g = a.outer(w, r)
    (_, _), h = a.value_grad(w, r)
    for z, grad, f in [
        (w, g, lambda t: float(a.outer(t, r)[0])),
        (r, h, lambda t: float(a.value_grad(w, t)[0][0])),
    ]:
        for _ in range(3):
            d = rng.normal(size=z.shape)
            d /= np.linalg.norm(d)
            eps = 1.0e-6
            fd = (f(z + eps * d) - f(z - eps * d)) / (2 * eps)
            np.testing.assert_allclose(
                fd, (np.asarray(grad) * d).sum(), rtol=2e-5, atol=1e-7
            )
    print(name, "passed")


if __name__ == "__main__":
    for name in ("cartpole", "landing", "flight-landing"):
        check(Path("results/simultaneous/one"), name)
