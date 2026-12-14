from contextlib import closing

import numpy as np
import pytest

from experiments.lift_native import History, NativeLiftLaw
from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


def test_real_lift_shared_history():
    pytest.importorskip("robosuite")
    t = make_task("manipulation")
    paths = [(0,) * 32, (0,) * 11 + (1,) * 21]
    m = np.array([[0.15, 0.35], [0.1, 0.4]])
    rng = np.random.default_rng(4143)
    U = {h[:i]: rng.uniform(-0.3, 0.3, 4) for h in paths for i in range(1, 33)}

    def policy(x, h, past):
        assert len(past) == len(h)
        return np.stack([U[h + (i,)] for i in (0, 1) if h + (i,) in U])

    law = NativeLiftLaw(t, paths, m, policy)
    assert len(law.edges) == 53 and len(law.parents) == 52
    v = rng.uniform(-0.4, 0.4, (len(law.parents), 4))
    seed = scenario(950001)[0]
    with closing(make_engine(t)) as env:
        x = env.reset(seed, 0)
        hist = History(env)
        root = hist.save()
        row = law.score(hist, x, root, v)
        for i, path in enumerate(paths):
            # Reset from scratch and bypass the snapshot machinery.
            np.testing.assert_array_equal(x, env.reset(seed, 0))
            cost = np.zeros(2)
            for k in range(1, t.steps + 1):
                j = law.edges[path[:k]]
                a = U[path[:k]]
                b = v[law.index[path[: k - 1]]]
                y, done, info = env.advance(a, b)
                assert not done
                np.testing.assert_array_equal(row["states"][j], y)
                np.testing.assert_array_equal(row["u"][j], a)
                assert info["both_grasped"] == row["grasp"][j]
                cost += [t.cost(y, a, b, r, k == 32) for r in range(2)]
            np.testing.assert_array_equal(cost, row["costs"][i])
        assert (row["costs"] * m).sum() == row["score"]
        with pytest.raises(ValueError, match="feasible"):
            law.score(hist, x, root, np.full_like(v, 1.01))
