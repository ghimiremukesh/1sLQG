"""Stored policy and physical informed response consistency, without JAX."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.fit_security import problem
from experiments.one_policy import command

ROOT = Path("results/simultaneous/one")


@pytest.mark.parametrize("name", ["cartpole", "landing", "flight-landing"])
def test_response_replay(name):
    game, x, p = problem(name)
    data = np.load(ROOT / f"{name}.npz")
    d = np.load(ROOT / f"{name}-audit.npz")
    ck = np.load(ROOT / f"{name}-net.npz")
    a = SimpleNamespace(**{**data, **d}, d=24, n=len(x), m=game.B2.shape[1])
    scores = json.loads((ROOT / f"{name}.json").read_text())
    np.testing.assert_array_equal(d["steps"], ck["steps"])
    np.testing.assert_array_equal(
        ck["steps"], np.load(ROOT.parent / f"joint/{name}-p1.npz")["steps"]
    )
    assert len(scores) == 5 * len(d["steps"]) and d["steps"][0] == 0
    for t, w in enumerate(ck["w"]):
        X = np.tile(x, (2, 1))
        Z = np.zeros((2, 2))
        for k in range(game.cfg.K):
            v = command(a, w, k, X, Z)
            np.testing.assert_allclose(v, d["v"][t, :, k], atol=1.0e-10, rtol=1.0e-10)
            u = d["u"][t, :, k]
            for i in range(2):
                Z[:, i] -= (
                    game.cfg.tau
                    * (
                        (u @ np.asarray(game.R[i]) * u).sum(1)
                        - (v @ np.asarray(game.S[i]) * v).sum(1)
                    )
                    / 2
                )
            X = (
                X @ np.asarray(game.A).T
                + u @ np.asarray(game.B1).T
                + v @ np.asarray(game.B2).T
            )
        levels = [
            y @ np.asarray(game.Q[i]) @ y / 2
            + np.asarray(game.q[i]) @ y
            + float(game.c[i])
            - Z[i, i]
            for i, y in enumerate(X)
        ]
        np.testing.assert_allclose(levels, d["levels"][t], atol=1e-10, rtol=0)
        for seed, r in enumerate(scores[t * 5 : t * 5 + 5]):
            assert (r["step"], r["seed"]) == (d["steps"][t], seed)
            np.testing.assert_allclose(
                [p @ levels, r["J"] - r["p1_found"], r["B"] - r["nashconv_lower"]],
                r["L_found"],
                atol=1e-10,
                rtol=0,
            )
            assert abs(r["p2"] + r["p1_found"] - 2 * r["exploitability_lower"]) < 1e-12
    np.testing.assert_allclose(
        np.load(ROOT / f"{name}-stress.npy"), d["levels"][-1], atol=1e-12, rtol=0
    )
