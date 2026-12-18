"""Small deterministic checks for the LQ CAMS-MPC evaluation adapter."""

import numpy as np
import pytest
import torch

from experiments.cams_inputs import GAMES, export
from experiments.cams_score import (
    enumerate_cost,
    prefix_floor,
    read,
    stage,
    terminal,
)
from experiments.fit_security import problem
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame


def weights(g):
    k, d, n = int(g["K"]), g["B1"].shape[1], len(g["x"]) + 1
    rng = torch.Generator().manual_seed(134)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64) * 0.1

    w = {
        "a/root_mu": tensor(2, d),
        "a/root_logits": tensor(2, 2),
        "b/root_mu": tensor(d),
    }
    for t in range(1, k):
        for side, heads in [("a", [2 * d, 4]), ("b", [d])]:
            for j, (a, b) in enumerate([(n, 4), (4, 4)] + [(4, h) for h in heads]):
                if t == k - 1 and j == 3:
                    continue
                stem = f"{side}/step{t}/Dense_{j}/"
                w[stem + "kernel"] = tensor(a, b)
                w[stem + "bias"] = tensor(b)
    return w


def test_export_preserves_stage_weights_and_horizons(tmp_path):
    export(tmp_path)
    for name, k in zip(GAMES, (10, 10, 30, 32), strict=True):
        g = read(tmp_path / f"{name}.npz")
        assert g["K"] == k
        assert g["lo"] <= g["hi"] <= g["lo"] + 1e-8
        ref = SequenceGame.condense(problem(name)[0], g["x"].numpy())
        u = torch.linspace(-1, 1, k * ref.du, dtype=torch.float64).reshape(k, -1)
        v = u.flip(0) * 0.25
        x = g["x"]
        for a, b in zip(u, v, strict=True):
            x = g["A"] @ x + g["B1"] @ a + g["B2"] @ b
        vals = stage(g, u, v).sum() + terminal(g, x[None])[0]
        y = np.r_[u.flatten(), v.flatten(), 1.0]
        np.testing.assert_allclose(
            vals, 0.5 * y @ ref.matrix @ y, atol=1e-11, rtol=1e-11
        )


def test_conditional_completion_is_lower_bound(tmp_path):
    export(tmp_path)
    g = read(tmp_path / "landing.npz")
    game = problem("landing")[0]
    n = game.cfg.K
    pol = HistoryPolicy(np.zeros((n, 3)), np.zeros((n, 3, n, 3)))
    w = weights(g)
    full = enumerate_cost(g, w, 14.0, torch.zeros((2**n - 1, 3), dtype=torch.float64))
    values = [prefix_floor(g, w, 14.0, pol, game, k) for k in (1, 3, 8, n)]
    assert min(np.diff(values)) >= -1.0e-10
    np.testing.assert_allclose(values[-1], full, rtol=1e-12)


@pytest.mark.parametrize("scale", [14.0, None])
def test_prefix_decision_gradient_and_public_information(tmp_path, scale):
    export(tmp_path)
    g = read(tmp_path / "hexner.npz")
    w = weights(g)
    val, plan, sep = enumerate_cost(g, w, scale, trace=True)
    assert len(plan) == 1023 and sep > 0
    plan.requires_grad_()
    score = enumerate_cost(g, w, scale, plan)
    np.testing.assert_allclose(score.item(), val, rtol=1e-12)
    grad = torch.autograd.grad(score, plan)[0]
    for t in (0, 1, 8):
        delta = torch.zeros_like(plan)
        delta[t, 0] = 1.0e-5
        fd = (
            enumerate_cost(g, w, scale, plan.detach() + delta)
            - enumerate_cost(g, w, scale, plan.detach() - delta)
        ) / 2.0e-5
        torch.testing.assert_close(grad[t, 0], fd, atol=1.0e-8, rtol=1.0e-5)


def test_landing_nominal_and_command_limits(tmp_path):
    from experiments.landing_clip import clip
    from experiments.landing_nominal import nominal
    from experiments.landing_range import floor

    export(tmp_path)
    g = read(tmp_path / "landing.npz")
    w = weights(g)
    tab = nominal(g, w, 3.0)
    assert tab["valid"] and tab["gradient_inf"] < 1.0e-9
    assert tab["upper"] >= tab["lower"] >= float(floor()) - 1e-8
    assert tab["upper"] - tab["lower"] < 1.0e-8
    w["a/root_mu"].zero_()
    assert not nominal(g, w, 3.0)["valid"]
    u = torch.tensor([[[20.0, 16.0], [25.0, 19.0]], [[-20.0, 16.0], [-25.0, 19.0]]])
    (y,) = clip([u], 14)
    assert y.abs().max() <= 14 and (y[:, 0] != y[:, 1]).any(1).all()
    assert u.abs().max() == 25


def test_landing_screen_is_disjoint():
    from experiments.landing_sweep import GRID, SCREEN, TEST

    assert len(set(GRID)) == len(GRID) == 18
    assert not set(SCREEN).intersection(TEST)
    assert (14, 32, 1, 1) in GRID


@pytest.mark.parametrize(("key", "atoms"), [("dual", 2), ("dual-three", 3)])
def test_dual_martingale_and_informed_deviation(tmp_path, key, atoms):
    import json

    from experiments.cams_dual_score import complete_information, deviation, dual_policy
    from experiments.cams_inputs import ROOT

    export(tmp_path)
    base = ROOT / "cams-lq"
    tag = "hexner-full"
    doc = json.loads((base / (key + ".json")).read_text())[tag][0]
    w = read(base / key / f"{tag}-0.npz")
    g = read(tmp_path / "hexner.npz")
    parent = w["phat"][None]
    rho, v, z = dual_policy(w, g["x"][None], parent, 0, None)
    assert v.shape == (1, atoms, 2)
    assert (rho > 0.0).all()
    torch.testing.assert_close((z * rho[:, :, None]).sum(1), parent)
    for i in range(2):
        steps = complete_information(g, i)
        full = deviation(g, w, None, i, steps, 10)
        prefix = deviation(g, w, None, i, steps, 4)
        assert full <= prefix + 1e-10
        np.testing.assert_allclose(full, doc["rows"][-1]["L_by_type"][i], atol=1e-9)


@pytest.mark.parametrize(("key", "atoms"), [("dual", 2), ("dual-three", 3)])
def test_primal_dual_checkpoint_pairs(key, atoms):
    import hashlib
    import json

    from experiments.cams_inputs import ROOT

    base = ROOT / "cams-lq"
    dual = json.loads((base / (key + ".json")).read_text())
    primal = json.loads((base / "traces.json").read_text())
    assert set(dual) == {k for k in primal if not k.endswith("-tree")}
    for tag, group in dual.items():
        assert [x["seed"] for x in group] == list(range(5))
        for run, pr in zip(group, primal[tag], strict=True):
            assert pr["seed"] == run["seed"]
            assert pr["scale"] == (
                None if tag.startswith(("hexner-", "landing-")) else 3.0
            )
            assert pr["rows"][-1]["checkpoint_sha256"] == run["primal_sha256"]
            path = base / key / f"{tag}-{run['seed']}.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == run["dual_sha256"]
            assert run["atoms"] == atoms
            start, *curve = run["rows"]
            assert start["dual_step"] == start["primal_step"] == 0
            assert [r["target"] for r in curve] == [0, 0.1, 0.5, 1, 2, 5, 10, 15, 20]
            assert all(r["primal_step"] == pr["rows"][-1]["step"] for r in curve)
            assert curve[-1]["dual_step"] == run["dual_step"]
            assert curve[-1]["exploitability_lower"] == run["pair_lower"]
            for row in run["rows"]:
                assert row["nashconv_lower"] + 1e-12 >= max(
                    0, row["B_lower"] - row["L_upper"]
                )
                assert row["nashconv_lower"] == 2 * row["exploitability_lower"]
                for i in (1, 2):
                    assert row[f"delta{i}_estimate"] == max(
                        0.0, row[f"p{i}_deviation_estimate"], row[f"p{i}_last_move"]
                    )
                assert (
                    row["delta1_estimate"] + row["delta2_estimate"]
                    == row["nashconv_estimate"]
                    == 2 * row["exploitability_estimate"]
                )


def test_rare_sibling_uses_same_posterior_in_joint_play_and_deviation(
    monkeypatch, tmp_path
):
    from experiments import cams_score

    export(tmp_path)
    g = read(tmp_path / "hexner.npz")
    g["K"] = torch.tensor(2)
    visited = []

    def actor(w, x, p, k, scale, side):
        visited.append(p.clone())
        law = x.new_tensor([[1e-14, 1 - 1e-14], [3e-14, 1 - 3e-14]])
        return x.new_zeros(len(x), 2, g["B1"].shape[1]), law.expand(len(x), -1, -1)

    monkeypatch.setattr(cams_score, "network", actor)
    plan = g["x"].new_zeros(3, g["B2"].shape[1])
    cams_score.enumerate_cost(g, {}, 14.0, plan)
    torch.testing.assert_close(visited[1][0], plan.new_tensor([0.25, 0.75]))
    cams_score.enumerate_cost(g, {}, 14.0, plan, training=True)
    assert visited[-1][0].sum() < 1e-4


def test_paired_collection_rejects_missing_initialization(tmp_path):
    import json

    import pytest

    from experiments.cams_collect_pairs import cams_record

    trial = {"game": "hexner", "seed": 0, "scale": 14, "samples": 0}
    (tmp_path / "dual.json").write_text(json.dumps(trial))
    (tmp_path / "scored.json").write_text(json.dumps([{"target": 20}]))
    with pytest.raises(ValueError, match="Missing paired checkpoint"):
        cams_record(tmp_path, trial, tmp_path / "unused.npz")


@pytest.mark.parametrize("name", ["landing", "manipulation"])
def test_terminal_deviations_against_direct_counterfactuals(name, tmp_path):
    from experiments.cams_dual_score import last_move

    export(tmp_path)
    g = read(tmp_path / f"{name}.npz")
    rng = torch.Generator().manual_seed(17)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng)

    x = rand(1, len(g["x"]))
    p = g["p"][None]
    law = rand(1, 2, 2).softmax(-1)
    rho = rand(1, 3).softmax(-1)
    U, V = g["B1"], g["B2"]
    u, v = rand(1, 2, U.shape[1]), rand(1, 3, V.shape[1])
    actual = last_move(g, x, p, u, law, rho, v)
    expected = torch.zeros(2, dtype=torch.double)
    for i in range(2):
        a = law[0, i] @ u[0]
        if not torch.count_nonzero(U.T @ g["Q"] @ V):
            h = g["tau"] * g["R"][i] + U.T @ g["Q"][i] @ U
            a = -torch.linalg.solve(h, U.T @ (g["Q"][i] @ g["A"] @ x[0] + g["q"][i]))
        b = rho[0] @ v[0]

        def cost(y, z, i=i):
            end = g["A"] @ x[0] + U @ y + V @ z
            return stage(g, y, z) + terminal(g, end[None])[0, i]

        for j in range(2):
            for l in range(3):
                y, z = u[0, j], v[0, l]
                weight = p[0, i] * law[0, i, j] * rho[0, l]
                expected[0] += weight * (cost(y, z) - cost(a, z))
                expected[1] += weight * (cost(y, b) - cost(y, z))
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_linear_control_heads_have_no_prescribed_range():
    from experiments.cams_dual_score import dual_policy
    from experiments.cams_score import network

    x = torch.tensor([[3.0, -4.0]], dtype=torch.float64)
    z = x.new_tensor([[0.3, 0.7]])
    w = {
        "a/root_mu": x.new_tensor([[55.0], [-42.0]]),
        "a/root_logits": x.new_zeros(2, 2),
        "b/root_mu": x.new_tensor([40.0]),
        "dual/root_mu": x.new_tensor([[22.0], [-67.0]]),
        "dual/root_logits": x.new_zeros(2, 1),
        "dual/root_p_hats": x.new_zeros(2, 2),
    }
    torch.testing.assert_close(network(w, x, z, 0, None, "a")[0][0], w["a/root_mu"])
    torch.testing.assert_close(network(w, x, z, 0, None, "b")[0], w["b/root_mu"])
    torch.testing.assert_close(dual_policy(w, x, z, 0, None)[1][0], w["dual/root_mu"])
    for role, sizes in [
        ("a", [3, 1, 1, 2]),
        ("b", [3, 1, 1, 1]),
        ("dual", [4, 1, 1, 2, 4]),
    ]:
        for k, (m, n) in enumerate(zip(sizes, sizes[1:])):
            key = f"{role}/step1/Dense_{k}"
            w[key + "/kernel"] = x.new_full(
                (1 if k == 3 else m, n), 50.0 if k == 2 else 1.0
            )
            w[key + "/bias"] = x.new_full((n,), 2.0 if k == 0 else 0.0)
    for state in (x, x * 1e6):
        commands = [
            network(w, state, z, 1, None, "a")[0],
            network(w, state, z, 1, None, "b"),
            dual_policy(w, state, z, 1, None)[1],
        ]
        for cmd in commands:
            assert torch.isfinite(cmd).all() and cmd.abs().max() <= 50
            if state is x:
                assert cmd.abs().min() > 14


def test_landing_full_tree_stress(tmp_path):
    import json
    from experiments.cams_landing_stress import BASE, DATA, evaluate

    export(tmp_path)
    g = read(tmp_path / "landing.npz")
    records = json.loads((DATA / "results.json").read_text())
    assert len(records) == 20
    for seed in range(5):
        rows = [r for r in records if r["seed"] == seed]
        assert {(r["opponents"], int(r["seconds"])) for r in rows} == {
            (1, 20),
            (1, 200),
            (2, 20),
            (2, 50),
        }
        primary = read(BASE / "dual" / f"landing-full-{seed}.npz")
        for r in rows:
            assert r["enumerated_lower"] == (r["delta1_lower"] + r["delta2_lower"]) / 2
            assert r["enumerated_lower"] >= r["exploitability_lower"] - 1e-9
            if r["opponents"] == 1 and r["seconds"] < 21:
                checkpoint = read(DATA / r["file"])
                for k, v in primary.items():
                    torch.testing.assert_close(checkpoint[k], v, rtol=0, atol=0)
            if seed == 0 and r["seconds"] < 21:
                result = evaluate(g, DATA / r["file"], seed)
                for key in (
                    "joint_exact",
                    "loss",
                    "probe",
                    "delta1_lower",
                    "delta2_lower",
                ):
                    assert result[key] == pytest.approx(r[key], rel=1e-9, abs=1e-9)


def test_unbounded_yaw_response_and_summary():
    import csv
    from experiments.cams_inputs import ROOT, bounded_p1_response_unbounded

    assert [g for g in GAMES if bounded_p1_response_unbounded(g)] == ["manipulation"]
    game, x, _ = problem("manipulation")
    # Independent rollout of the t^2 coefficient, without condensing the game.
    v = np.array([0.0, 0.0, 0.0, 1.0])
    direction = np.zeros_like(x)
    for _ in range(game.cfg.K):
        direction = game.A @ direction + game.B2 @ v
    coefficient = (
        direction @ game.Q @ direction - game.cfg.K * game.cfg.tau * (v @ game.S @ v)
    ) / 2
    np.testing.assert_allclose(coefficient, [2.56, 2.56], atol=1e-12, rtol=0)
    with (ROOT / "cams-lq/deviations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 790
    assert sum(r["method"] == "Delayed feedback" for r in rows) == 50
    for row in rows:
        infinite = row["game"] == "manipulation" and row["method"] == "Sampled CAMS-MPC"
        assert np.isfinite(float(row["delta1"]))
        for key in ("delta2", "nashconv", "exploitability"):
            assert np.isposinf(float(row[key])) == infinite


def test_landing_terminal_max_and_paired_difference():
    import json
    from experiments.cams_landing_stress import DATA, paired_changes

    rows = json.loads((DATA / "results.json").read_text())
    changes = paired_changes(rows[::-1])
    assert changes.mean() == pytest.approx(-26.61223814, abs=1e-7)
    assert (changes < 0).sum() == 4
    with pytest.raises(ValueError, match="matched"):
        paired_changes(rows[1:])
    for row in rows:
        for response in row["fixed"] + row["trained"]:
            diff = response["loss"] - response["terminal_max"]
            assert -1e-10 <= diff <= np.log(2) + 1e-10
        if row["opponents"] == 1:
            assert row["fixed"][1]["terminal_max"] > row["trained"][0]["loss"] + 71


def test_delayed_feedback_uses_only_previous_move(tmp_path):
    from experiments.cams_delayed import curvature
    from experiments.cams_score import network

    export(tmp_path)
    g = read(tmp_path / "manipulation.npz")
    w = weights(g)
    x, p = g["x"][None], g["p"][None]
    moves = network(w, x, p, 1, 3, "a")
    root = network(w, x, p, 0, 3, "a")
    w["a/delayed"] = torch.tensor(True)
    torch.testing.assert_close(root, network(w, x, p, 0, 3, "a"))
    with pytest.raises(ValueError, match="previous"):
        network(w, x, p, 1, 3, "a")
    prev = x.new_tensor([[1.0, -10.0, 0.0, 1e4]])
    u, law = network(w, x, p, 1, 3, "a", previous=prev)
    torch.testing.assert_close(u, moves[0] - prev[:, None, :])
    torch.testing.assert_close(law, moves[1])
    game = problem("manipulation")[0]
    np.testing.assert_allclose(
        curvature(game, g["x"].numpy()), [-0.02218] * 2, rtol=1e-13
    )

def test_incomplete_paper_replay_fails(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "experiments.cams_report", str(tmp_path), "--require-delayed"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "delayed/records.json" in result.stderr
    assert not (tmp_path / "cams_dual.pdf").exists()
