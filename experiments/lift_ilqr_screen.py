"""Independent central-difference checks of full native feedback proposals."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_trial_ilqr import Local, make_engine, scenario, setup


def screen(rank):
    folder = Path("runs/ilqr")
    task, tree, *_ = setup(folder)
    trials = [np.load(folder / f"trial-{s}.npz") for s in (1.0, 0.25, 0.0625)]
    leaf = tree.idx[:, -1]
    d = trials[0]["grad"] / trials[0]["scale"]
    ds = np.zeros((2, *d.shape))
    ds[0, :, :4] = d[:, :4]
    ds[1, :, 4:] = d[:, 4:]
    ds /= abs(ds).max(axis=(1, 2))[:, None, None]
    results = []
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        root = local.h.save()
        for i in range(rank, len(leaf), 4):
            path = tree.idx[i]

            def cost(actions, i=i):
                local.h.restore(root)
                total = np.zeros(2)
                for k, u in enumerate(actions):
                    assert abs(u).max() <= 1
                    y, done, _ = env.advance(u[:4], u[4:])
                    assert not done
                    total += [
                        task.cost(y, u[:4], u[4:], j, k + 1 == task.steps)
                        for j in range(2)
                    ]
                return total @ tree.mass[leaf[i]], y[:6]

            scores = []
            for trial in trials:
                a = trial["a"][path]
                c, y = cost(a)
                np.testing.assert_allclose(
                    y, trial["X"][leaf[i], -6:], atol=1e-12, rtol=0
                )
                projections = []
                for v in ds:
                    for eps in (1e-7, 2e-8):
                        r = v[path] * eps
                        plus, minus = cost(a + r)[0], cost(a - r)[0]
                        projections.append(
                            [
                                (plus - minus) / (2 * eps),
                                abs(plus + minus - 2 * c) / eps,
                            ]
                        )
                scores.append(projections)
            results.append(scores)
    return np.array(results), np.einsum(
        "ea,bea,e->b", trials[0]["grad"], ds, tree.reach
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        ans = list(pool.map(screen, range(4)))
    scores = np.concatenate([s for s, _ in ans])
    print("baseline", ans[0][1], "trials", scores.sum(0))
    np.savez("runs/ilqr/screen.npz", baseline=ans[0][1], scores=scores)
