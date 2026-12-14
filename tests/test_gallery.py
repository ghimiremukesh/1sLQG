"""Regenerate selected histories and check the rendered timelines."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.gallery import ROOT, cart_history, trace

records = json.loads((ROOT.parent / "gallery.json").read_text())


@pytest.mark.parametrize("name", sorted(records))
def test_history(name):
    r = records[name]
    if "archive" in r:
        with np.load(ROOT.parent / r["archive"] / "raw_arrays.npz") as h:
            for suffix, key in [("x", "x"), ("belief", "p")]:
                a = h[r["key"] + "_" + suffix + "_traj"]
                if a.ndim == 3:
                    a = a[0]
                np.testing.assert_array_equal(r[key], a[:, 1] if key == "p" else a)
    elif name == "hexner":
        with np.load(ROOT.parent / "hexner/raw_arrays.npz") as h:
            np.testing.assert_array_equal(r["x"], h["type1.0_x_traj"])
            np.testing.assert_array_equal(r["p"], h["type1.0_belief_traj"][:, 1])
    else:
        replay = (
            cart_history()
            if name == "cartpole"
            else trace(name, r["seed"], r["type"] - 1)
        )
        for k in r:
            np.testing.assert_allclose(r[k], replay[k], atol=1e-10, rtol=1e-10)
    if name == "cartpole":
        from oslqg_bench.tasks import make_task

        g = make_task(name)
        x = np.array(r["x"])
        u, v = np.array(r["forces_N"]).T
        np.testing.assert_allclose(
            x[1:],
            x[:-1] @ g.A.T + (u[:, None] / 6) @ g.B1.T + (v[:, None] / 1.5) @ g.B2.T,
            atol=1e-13,
        )
        assert np.all(np.diff(r["p"]) >= 0) and r["p"][1] == pytest.approx(0.998600009)
    n = len(r["p"]) - 1
    assert len(r["x"]) == n + 1
    assert r["p"][0] == pytest.approx(0.1 if name in ("fixed", "resolve") else 0.5)
    with Image.open(Path("docs/assets/gallery") / f"{name}.gif") as im:
        assert im.n_frames == 1 + n * (6 if n == 10 else 2)
        assert im.info["loop"] == 0
        for k in range(im.n_frames):
            im.seek(k)
            im.load()
            assert im.size == (720, 422)
