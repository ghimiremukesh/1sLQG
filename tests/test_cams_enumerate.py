"""Joint play uses separate draws with access only to the preceding history."""

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.cams_dual_score import dual_policy
from experiments.cams_enumerate import (
    DATA,
    apply_records,
    enumerate_joint,
    released_weights,
)
from experiments.cams_inputs import export
from experiments.cams_score import network, read


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


@pytest.mark.parametrize("group", ["dual", "dual-three"])
def test_explicit_type_and_history_sum(tmp_path, group):
    """Keep the true type fixed all the way through a small independent tree."""
    export(tmp_path)
    g = read(tmp_path / "landing.npz")
    g["K"] = 2
    tag = "landing-full"
    run = load(group)[tag][0]
    a, d = released_weights(DATA, tag, run, 9)

    def visit(i, k, x, p, z):
        us, law = network(a, x[None], p[None], k, None, "a")
        rho, vs, child = dual_policy(d, x[None], z[None], k, None)
        total = np.zeros(3)
        A, U, V = g["A"], g["B1"], g["B2"]
        Q, q, R, S = (g[key][i] for key in ("Q", "q", "R", "S"))

        def rate(u, v):
            return g["tau"] * (u @ R @ u - v @ S @ v) / 2

        def final(u, v):
            y = A @ x + U @ u + V @ v
            return rate(u, v) + y @ Q @ y / 2 + q @ y + g["c"][i]

        for j, u in enumerate(us[0]):
            weights = p * law[0, :, j]
            next_p = weights / weights.sum()
            for l, v in enumerate(vs[0]):
                mass = float(law[0, i, j] * rho[0, l])
                if k == 0:
                    cost = rate(u, v)
                    out = visit(i, 1, A @ x + U @ u + V @ v, next_p, child[0, l] - cost)
                    out[0] += float(cost)
                else:
                    # Direct payoff differences, independent of the variance formulas.
                    alt = law[0, i] @ us[0]
                    if not torch.count_nonzero(U.T @ g["Q"] @ V):
                        alt = -torch.linalg.solve(
                            U.T @ Q @ U + g["tau"] * R, U.T @ (Q @ A @ x + q)
                        )
                    mean = rho[0] @ vs[0]
                    J = final(u, v)
                    out = np.array(
                        [float(J), float(J - final(alt, v)), float(final(u, mean) - J)]
                    )
                total += mass * out
        return total

    direct = sum(
        float(p) * visit(i, 0, g["x"], g["p"], d["phat"]) for i, p in enumerate(g["p"])
    )
    for chunk in (1, 13):
        np.testing.assert_allclose(
            enumerate_joint(g, a, d, block=chunk), direct, atol=1e-10, rtol=1e-10
        )


def test_short_rows_and_landing_stress_agree():
    raw = load("dual")
    records = load("joint-costs")
    assert len(records) == 240
    two, three = apply_records(records, raw, load("dual-three"))
    assert "J" not in raw["landing-full"][0]["rows"][-1]
    assert "joint_enumerated" not in three["hexner-full"][1]["rows"][2]
    stress = [
        r
        for r in load("landing-stress/results")
        if r["opponents"] == 1 and r["seconds"] < 21
    ]
    assert sorted(r["seed"] for r in stress) == list(range(5))
    with (DATA / "deviations.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    short = [r for r in rows if r["game"] in ("hexner", "landing") and r["cams_atoms"]]
    exact = [r for r in short if r["joint_evaluation"] == "enumerated"]
    assert len(exact) == 240
    assert all(float(r["J_se"]) == 0 for r in exact)
    assert all(r["cams_atoms"] == "3" for r in short if r not in exact)
    for r in stress:
        seed = r["seed"]
        front = two["landing-full"][seed]["rows"][-1]
        row = [
            a
            for a in exact
            if a["game"] == "landing"
            and a["method"] == "CAMS-MPC"
            and a["cams_atoms"] == "2"
            and int(a["seed"]) == seed
        ][-1]
        for col, k in (
            ("J", "joint_exact"),
            ("delta1", "delta1_lower"),
            ("delta2", "delta2_lower"),
            ("exploitability", "enumerated_lower"),
        ):
            field = col if col == "J" else col + "_estimate"
            assert float(row[col]) == front[field]
            assert front[field] == pytest.approx(r[k], rel=1e-10, abs=1e-10)
    records["hexner-full-2-0-9"]["dual_sha256"] = "stale"
    with pytest.raises(ValueError, match="Stale joint rollout P2"):
        apply_records(records, raw, load("dual-three"))


def test_paper_replay_needs_joint_costs(tmp_path):
    (tmp_path / "delayed").mkdir()
    (tmp_path / "delayed/records.json").write_text("[]")
    cmd = [sys.executable, "-m", "experiments.cams_report", str(tmp_path), "--paper"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "joint-costs.json" in result.stderr
    assert not (tmp_path / "cams_gaps.pdf").exists()
