"""Full-depth contact-screened search with all 4,480 controls free."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from . import lift_trust as trust
from .lift_branch import contributions
from .lift_correct import metrics
from .lift_iterate import evaluate, initialize
from .lift_trial_ilqr import Local, make_engine, scenario, setup


def run(folder, start, workers, radius, steps):
    task, t, *_ = setup(folder)
    with np.load(folder / start) as d:
        base = dict(d)
    best = metrics(t, task, **base)

    def rollout(a):
        snaps = {-1: root}
        Y = []
        signature = []
        for e, j in enumerate(t.parent):
            trust.local.h.restore(snaps[j])
            state, modes = trust.trace(a[e], True)
            Y.append(state)
            signature.extend(modes)
            snaps[e] = trust.local.h.save()
        return np.stack(Y), signature

    with (
        closing(make_engine(task)) as env,
        ProcessPoolExecutor(workers, initializer=initialize) as pool,
    ):
        env.reset(scenario(940001)[0], 0)
        trust.local = Local(env)
        root = trust.local.h.save()
        x, baseline = rollout(base["a"])
        np.testing.assert_allclose(x, base["X"], atol=1.0e-12, rtol=0)
        H = None
        for i in range(steps):
            parts, s = contributions(task, t, base)
            g = parts.sum(0)
            w = t.reach[:, None] * s
            if H is None:
                _, H = trust.direction(
                    task, t, base, np.arange(t.n), np.arange(len(t.idx)), g, s
                )
            step = trust.trust_step(H, g, w, radius)
            a = np.clip(base["a"] + step, -1, 1)
            X, modes = rollout(a)
            change = float(
                np.mean([p != q for p, q in zip(baseline, modes, strict=True)])
            )
            print("probe", i, radius, change, flush=True)
            if change > 0.1:
                radius *= 0.25
                continue
            parts = pool.map(
                evaluate, [(k, workers, t.parent, a, X) for k in range(workers)]
            )
            rows = sorted(row for group in parts for row in group)
            idx, A, B = map(np.stack, zip(*rows, strict=True))
            np.testing.assert_array_equal(idx, np.arange(t.n))
            trial = {"a": a, "X": X, "A": A, "B": B}
            stats = metrics(t, task, **trial)
            gnew = contributions(task, t, trial)[0].sum(0)
            rho = trust.ratio(base["a"], g, a, gnew, H, w)
            H = trust.secant(H, a - base["a"], gnew - g)
            accept = (
                rho >= 0.1
                and stats["max"] <= best["max"]
                and stats["weighted"] < best["weighted"]
            )
            print(
                json.dumps(
                    dict(
                        iteration=i,
                        contact=change,
                        radius=radius,
                        rho=rho,
                        accepted=accept,
                        **stats,
                    )
                ),
                flush=True,
            )
            if accept:
                base, best, baseline = trial, stats, modes
                np.savez(folder / "global-trust.npz", **base)
                if best["max"] < 1e-9:
                    break
            if not accept or rho < 0.25 or change > 0.02:
                radius *= 0.25
            elif rho > 0.75:
                radius *= 2


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--radius", type=float, default=0.01)
    p.add_argument("--start", default="shared.npz")
    run(Path("runs/ilqr"), **vars(p.parse_args()))
