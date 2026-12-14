"""Regenerate selected histories and check the rendered timelines."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.gallery import ROOT, trace

records = json.loads((ROOT.parent / "gallery.json").read_text())


@pytest.mark.parametrize("name", sorted(records))
def test_history(name):
    r = records[name]
    if name == "hexner":
        with np.load(ROOT.parent / "hexner/raw_arrays.npz") as h:
            np.testing.assert_array_equal(r["x"], h["type1.0_x_traj"])
            np.testing.assert_array_equal(r["p"], h["type1.0_belief_traj"][:, 1])
    else:
        replay = trace(name, r["seed"], r["type"] - 1)
        for k in r:
            np.testing.assert_allclose(r[k], replay[k], atol=1e-10, rtol=1e-10)
    n = len(r["p"]) - 1
    assert r["p"][0] == 0.5 and len(r["x"]) == n + 1
    with Image.open(Path("docs/assets/gallery") / f"{name}.gif") as im:
        assert im.n_frames == 1 + n * (6 if n == 10 else 2)
        assert im.info["loop"] == 0
        for k in range(im.n_frames):
            im.seek(k)
            im.load()
            assert im.size == (720, 422)
