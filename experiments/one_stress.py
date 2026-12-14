"""Extra final-checkpoint searches. No policy selection."""

import sys
from pathlib import Path

import numpy as np

from .one_audit import Neural, physical


def stress(folder, name):
    a = Neural(np.load(folder / f"{name}.npz"))
    w = np.load(folder / f"{name}-net.npz")["w"][-1]
    levels = np.load(folder / f"{name}-audit.npz")["levels"][-1]
    best = levels.copy()
    for i in range(8):
        r = a.starts(16, 80103 + i)
        c, y = a.attack(w, r, 400)
        chosen = y[np.arange(2), c.argmin(axis=1)]
        v, _u, _ = physical(a, w, chosen)
        np.testing.assert_allclose(v, c.min(axis=1), atol=1e-9, rtol=1e-9)
        best = np.minimum(best, v)
    print(name, levels, best, a.p @ (levels - best), flush=True)
    np.save(folder / f"{name}-stress.npy", best)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        stress(Path(sys.argv[1]), name)
