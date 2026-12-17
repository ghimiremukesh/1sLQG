"""Regenerate selected histories and check the rendered timelines."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from experiments.bounded_replay import replay as bounded_replay
from experiments.gallery import ROOT, alternatives, cart_history, trace
from tools.render_gallery import EVENTS, layouts, timeline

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


def test_both_types_and_disclosures():
    other = json.loads((ROOT.parent / "alternatives.json").read_text())
    assert set(other) == set(records) - {"fixed", "resolve"}
    for name, computed in alternatives().items():
        r = other[name]
        for k in computed:
            np.testing.assert_allclose(computed[k], r[k], atol=1e-11, rtol=1e-11)
        assert r["type"] == 1 and records[name]["type"] == 2
        np.testing.assert_allclose(r["x"][0], records[name]["x"][0], atol=1e-12)
        assert r["dt"] == records[name]["dt"]
        assert min(r["p"]) >= 0 and max(r["p"]) <= 1 + 1e-12
    for name, move in {
        "navigation": 23,
        "flight-bullet": 18,
        "flight-landing": 28,
        "hexner": 6,
        "cartpole": 1,
        "manipulation": 1,
    }.items():
        for data in (other, records):
            assert np.flatnonzero(np.array(data[name]["p"]) > 0.99)[0] == move
    assert other["landing"]["p"][1] > 0.999
    assert records["landing"]["p"][1] == pytest.approx(0.8905234)
    assert np.flatnonzero(np.array(records["landing"]["p"]) > 0.99)[0] == 8
    assert (
        other["flight-landing"]["x"][-1][0] < 0 < records["flight-landing"]["x"][-1][0]
    )
    assert records["fixed"]["p"][8] == pytest.approx(0.1746424)
    assert records["resolve"]["p"][8] == pytest.approx(0.4479814)
    # P2 cannot see P1's force before choosing its own first action.
    left = other["cartpole"]
    np.testing.assert_allclose(
        left["forces_N"][0][1], records["cartpole"]["forces_N"][0][1]
    )
    from oslqg_bench.tasks import make_task

    g = make_task("cartpole")
    x = np.array(left["x"])
    u, v = np.array(left["forces_N"]).T
    np.testing.assert_allclose(
        x[1:],
        x[:-1] @ g.A.T + (u[:, None] / 6) @ g.B1.T + (v[:, None] / 1.5) @ g.B2.T,
        atol=1e-13,
    )


def test_navigation_comparison():
    rows = bounded_replay()
    for method, move, cost in [
        ("learned", 20, -0.18667550082),
        ("immediate", 1, -0.03100587368),
    ]:
        for r in rows[method]:
            assert r["case"] == 1200009
            assert r["expected_cost"] == pytest.approx(cost, abs=1e-10)
            assert np.flatnonzero(np.array(r["p"]) > 0.99)[0] == move
            np.testing.assert_array_equal(r["x"][0], rows["immediate"][0]["x"][0])
        np.testing.assert_allclose(
            np.array(rows[method][0]["x"])[1, 4:],
            np.array(rows[method][1]["x"])[1, 4:],
            atol=1e-12,
        )


def test_synchronized_gifs():
    rendered = Path("docs/assets/gallery")
    games = layouts()
    assert set(games) == set(EVENTS) == {p.stem for p in rendered.glob("*.gif")}
    for name, rows in games.items():
        n = len(rows[0][0][1]["p"]) - 1
        times = list(timeline(name, n))
        for row in rows:
            for _, r, _ in row:
                assert len(r["p"]) == len(r["x"]) == n + 1
                assert r["dt"] == rows[0][0][1]["dt"]
        with Image.open(rendered / f"{name}.gif") as im:
            assert im.n_frames == len(times) and im.info["loop"] == 0
            for k, (f, ms) in enumerate(times):
                im.seek(k)
                im.load()
                assert im.size == (960, 134 + 376 * len(rows))
                assert im.info["duration"] == ms
                if f in EVENTS[name][1]:
                    assert ms >= 1000
