"""Screen all combinations of joint proposals that can pass the residual cap."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from .lift_branch import contributions
from .lift_correct import metrics
from .lift_trial_ilqr import setup
from .lift_trust import residual


def screen(folder):
    task, t, *_ = setup(folder)
    with np.load(folder / "modes.npz") as start, np.load(folder / "joint.npz") as end:
        base, trial = dict(start), dict(end)
    g, s = contributions(task, t, base)
    change = contributions(task, t, trial)[0] - g
    limits = metrics(t, task, **base)
    r = abs(residual(trial["a"], (g + change).sum(0)))
    viable = []
    changed = 0
    for e in np.unique(t.idx[:, -5]):
        mask = t.idx[:, -5] == e
        ids = np.unique(t.idx[mask, -4:])
        if np.array_equal(base["a"][ids], trial["a"][ids]):
            continue
        changed += 1
        if r[ids].max() <= limits["max"] + 1e-12:
            viable.append((int(e), ids, change[mask].sum(0)))
    # Suffix residuals are independent of every other group. Prefix residuals add before projection.
    best = limits["weighted"]
    selected = []
    assert len(viable) <= 20
    for flags in product([False, True], repeat=len(viable)):
        a = base["a"].copy()
        grad = g.sum(0)
        chosen = []
        for active, (e, ids, delta) in zip(flags, viable, strict=True):
            if active:
                a[ids] = trial["a"][ids]
                grad += delta
                chosen.append(e)
        proj = residual(a, grad)
        w = np.sqrt(t.reach @ (proj**2 @ s))
        if abs(proj).max() <= limits["max"] + 1e-12 and w < best - 1e-12:
            selected = chosen
            best = w
    for e, ids, _ in viable:
        if e in selected:
            for k, value in base.items():
                value[ids] = trial[k][ids]
    result = metrics(t, task, **base)
    np.testing.assert_allclose(result["weighted"], best, atol=1e-12, rtol=0)
    if selected:
        np.savez(folder / "joint-screen.npz", **base)
    return {
        "changed": changed,
        "eligible": [e for e, _, _ in viable],
        "selected": selected,
        "metrics": result,
    }


if __name__ == "__main__":
    print(json.dumps(screen(Path("runs/ilqr"))))
