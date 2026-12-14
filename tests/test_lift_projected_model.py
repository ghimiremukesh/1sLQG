import numpy as np

from experiments.lift_projected_model import directions, solve
from oslqg_bench.lq.tree_ilqr import Tree


def test_joint_proximal_model():
    rng = np.random.default_rng(4)
    t = Tree(np.array([[0, 1], [0, 2]]), np.array([[0.15, 0.35], [0.45, 0.05]]), 4)
    a = rng.normal(size=(3, 8)) * 0.04
    local = rng.normal(size=(2, 6, 2, 8)) * 0.03
    z = rng.normal(size=(2, 6)) * 0.05
    scale = np.repeat([0.02, -0.04], 4)
    q = np.arange(1.0, 7.0)
    step, alpha, lam, err = solve(t, a, local, z, q, scale, 0.2)
    assert alpha > lam and err < 1e-12 and abs(step).max() <= 0.2
    g = (scale * t.reach[:, None]) * (a + alpha * step)
    for path, J, y in zip(t.idx, local, z, strict=True):
        state = y + np.einsum("qtj,tj->q", J, step[path])
        g[path] += t.reach[path[-1]] * np.einsum("qtj,q->tj", J, state * q)
    np.testing.assert_allclose(g, 0, atol=1e-12)


def test_time_modes():
    for k in (1, 2, 3):
        d = directions(k).reshape(16, -1)
        np.testing.assert_allclose(d @ d.T, 32 * np.eye(16), atol=1e-12)


def test_native_slope_repair():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-bundle")
    old = json.loads((folder / "tangent.json").read_text())
    new = json.loads((folder / "adaptive.json").read_text())
    assert len(old) == len(new["probes"]) == 2
    for x, y in zip(old, new["probes"], strict=True):
        assert x["adjoint"] * x["replay"] < 0
        np.testing.assert_allclose(x["replay"], y["replay"], atol=1e-12)
        np.testing.assert_allclose(y["adjoint"], y["replay"], rtol=0.002)
        for r in (x, y):
            np.testing.assert_allclose(
                sum(s[1] for s in r["steps"]), r["adjoint"] - r["replay"], atol=1e-10
            )
    with (
        np.load(folder / "pose-endpoint.npz") as a,
        np.load(folder / "adaptive.npz") as b,
    ):
        for key in ["a", "pose"]:
            np.testing.assert_array_equal(a[key], b[key])
    for name in ("adaptive-witness", "witness"):
        witnesses = json.loads((folder / f"{name}.json").read_text())["witnesses"]
        for v in witnesses.values():
            slopes = [y for h, y, _ in v["probes"] if abs(h) == 1e-7]
            np.testing.assert_allclose(slopes, v["gradient"], rtol=0.002)
            assert v["best_gain"] > 0


def test_continuation_replay():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-bundle")
    for src, verify in [
        ("cut", "cut-verify"),
        ("pose-8-cut", "pose-cut-verify"),
        ("pose-check", "pose-verify"),
    ]:
        witness = json.loads((folder / f"{verify}.json").read_text())
        with np.load(folder / f"{src}.npz") as d:
            assert abs(d["a"]).max() <= 1 and abs(d["separate"]).max() <= 1
            np.testing.assert_allclose(
                witness["gains"], d["history"][:, -1], atol=1e-12, rtol=0
            )
