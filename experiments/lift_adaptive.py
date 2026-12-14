"""Re-estimate extreme local blocks using nominal-centered slope checks."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_correct import metrics
from .lift_tangent import trace
from .lift_trial_ilqr import Local, make_engine, scenario, setup


def run(folder):
    task, t, *_ = setup(folder)
    with np.load(folder / "audit-pose-8.npz") as original:
        data = dict(original)
    ids = np.flatnonzero(
        (abs(data["A"]).max((1, 2)) > 4000) | (abs(data["B"]).max((1, 2)) > 40)
    )
    changes = []
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        root = local.h.save()
        for e in ids:
            leaf, k = np.argwhere(t.idx == e)[0]
            local.h.restore(root)
            for u in data["a"][t.idx[leaf, :k]]:
                local.advance(u)
            log = []
            A, B, x = local.linearize(data["a"][e], None, refinements=log)
            np.testing.assert_allclose(x, data["X"][e], atol=1e-12, rtol=0)
            changes.append(
                {
                    "edge": int(e),
                    "refinements": log,
                    "before": [float(abs(data[n][e]).max()) for n in ("A", "B")],
                    "after": [float(abs(m).max()) for m in (A, B)],
                }
            )
            data["A"][e], data["B"][e] = A, B
    np.savez(folder / "adaptive.npz", **data)
    stats = metrics(t, task, **data)
    print(stats, changes, flush=True)
    probes = [
        trace(folder, 9, k, j, 1e-7, "adaptive.npz") for k, j in [(14, 0), (15, 5)]
    ]
    (folder / "adaptive.json").write_text(
        json.dumps(
            {"metrics": stats, "changes": changes, "probes": probes},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(Path("runs/ilqr"))
