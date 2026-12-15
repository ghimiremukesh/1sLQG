"""Small deterministic checks for the LQ CAMS-MPC evaluation adapter."""

import numpy as np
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


def test_prefix_decision_gradient_and_public_information(tmp_path):
    export(tmp_path)
    g = read(tmp_path / "hexner.npz")
    w = weights(g)
    val, plan, sep = enumerate_cost(g, w, 14.0, trace=True)
    assert len(plan) == 1023 and sep > 0
    plan.requires_grad_()
    score = enumerate_cost(g, w, 14.0, plan)
    np.testing.assert_allclose(score.item(), val, rtol=1e-12)
    grad = torch.autograd.grad(score, plan)[0]
    for t in (0, 1, 8):
        delta = torch.zeros_like(plan)
        delta[t, 0] = 1.0e-5
        fd = (
            enumerate_cost(g, w, 14.0, plan.detach() + delta)
            - enumerate_cost(g, w, 14.0, plan.detach() - delta)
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
