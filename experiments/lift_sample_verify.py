"""Replay separately optimized ordered responses by full native path."""

import json
import sys
from contextlib import closing

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .lift_native import History


def verify(name, fixed_prefix=28):
    task = make_task("manipulation")
    with np.load("results/diagnostics/lift-rejected.npz") as d:
        idx, m = d["idx"], d["m"]
    with np.load(name) as d:
        a, b, history = d["a"], d["separate"], d["history"]
    assert abs(a).max() <= 1 and abs(b).max() <= 1
    if fixed_prefix:
        np.testing.assert_array_equal(a[idx[:, :fixed_prefix]], b[idx[:, :fixed_prefix]])
    costs = []
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        native = History(env)
        root = native.save()
        for controls in (
            a,
            np.column_stack((b[:, :4], a[:, 4:])),
            np.column_stack((a[:, :4], b[:, 4:])),
        ):
            total = 0.0
            for path, mass in zip(idx, m, strict=True):
                native.restore(root)
                for k, u in enumerate(controls[path]):
                    y, done, _ = env.advance(u[:4], u[4:])
                    assert not done
                    total += sum(
                        mass[i] * task.cost(y, u[:4], u[4:], i, k == task.steps - 1)
                        for i in range(2)
                    )
            costs.append(float(total))
    gains = [costs[0] - costs[1], costs[2] - costs[0]]
    np.testing.assert_allclose(gains, history[:, -1], atol=1e-12, rtol=0)
    return {"ordered_costs": costs, "gains": gains}


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 28)))
