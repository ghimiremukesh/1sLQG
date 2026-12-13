"""Checks on causal coordinates and the full-horizon response certificates."""

import numpy as np
import pytest

from experiments.fit_security import problem
from oslqg_bench.lq.causal import (
    _derivatives,
    causal_game,
    newton_policy,
    physical_policy,
)
from oslqg_bench.lq.security import SequenceGame


def test_newton_curvature():
    rng = np.random.default_rng(903)
    A = np.stack([np.eye(4), 1.3 * np.eye(4)])
    B = 0.15 * rng.normal(size=(2, 3, 4))
    C = np.stack([np.eye(3), 2 * np.eye(3)])
    p = np.array([0.32, 0.68])
    row, col = np.where(np.tril(np.ones((3, 4)), -1) + np.array([0, 0, 0, 1]))
    args = (0.02, A, B, C, p, row, col)
    z = 0.04 * rng.normal(size=len(row))
    _, grad, H = _derivatives(z, *args)
    for i, d in enumerate(np.eye(len(z))):
        vp, gp, _ = _derivatives(z + 1e-5 * d, *args)
        vm, gm, _ = _derivatives(z - 1e-5 * d, *args)
        np.testing.assert_allclose((vp - vm) / 2e-5, grad[i], atol=1e-9)
        np.testing.assert_allclose((gm - gp) / 2e-5, H[i], atol=1e-9)


@pytest.mark.parametrize("name", ["cartpole", "manipulation"])
def test_causal_reparametrization(name):
    g, x, _ = problem(name)
    s = SequenceGame.condense(g, x)
    seq, D = causal_game(g, s)
    n, m = s.steps * s.du, s.steps * s.dv
    assert np.linalg.eigvalsh(s.matrix[:, n:-1, n:-1]).max() > 0
    assert np.linalg.eigvalsh(seq.matrix[:, n:-1, n:-1]).max() < 0
    assert not np.any(D[np.arange(n)[:, None] // s.du <= np.arange(m) // s.dv])
    rng = np.random.default_rng(300)
    z, v = rng.normal(size=n), rng.normal(size=m)
    a, b = np.r_[z + D @ v, v, 1.0], np.r_[z, v, 1.0]
    np.testing.assert_allclose(
        a @ s.matrix @ a, b @ seq.matrix @ b, atol=1e-9, rtol=1e-12
    )


def test_coupled_game_recover_and_reject_lookahead():
    g, x, p = problem("coupled")
    s = SequenceGame.condense(g, x)
    seq, D = causal_game(g, s)
    policy = newton_policy(seq, p)
    physical = physical_policy(policy, D)
    val, _u = s.best_response(physical)
    np.testing.assert_allclose(val, seq.best_response(policy)[0], atol=1e-10)
    assert abs(p @ val - s.fit(p).upper) < 1e-8
    D[0, 0] = 1e-12
    with pytest.raises(ValueError, match="past"):
        physical_policy(policy, D)


@pytest.mark.parametrize(
    "name", ["landing", "flight-landing", "cartpole", "manipulation"]
)
def test_security_replay(name):
    import json
    from pathlib import Path

    from experiments.feedback_security import run
    from oslqg_bench.lq.security import HistoryPolicy

    directory = Path(__file__).resolve().parents[1] / "results/simultaneous/security"
    f = directory / f"{name}.npz"
    row = run(name, load=f)
    ref = json.loads(f.with_suffix(".json").read_text())
    for key in ("lower", "upper", "realized", "security", "gap"):
        np.testing.assert_allclose(row[key], ref[key], rtol=0, atol=1e-10)
    assert -1e-10 <= row["gap"] < (0.125 if name == "landing" else 1e-8)
    assert row["max_replay_error"] < 1e-10
    if name == "landing":
        assert 0 <= row["affine_ceiling"] - row["lower"] < 1e-7
        assert row["affine_ceiling"] < row["upper"]
    with np.load(f, allow_pickle=False) as data:
        phys = physical_policy(HistoryPolicy(data["offset"], data["gain"]), data["D"])
        np.testing.assert_allclose(phys.offset, data["physical_offset"], atol=1e-11)
        np.testing.assert_allclose(phys.gain, data["physical_gain"], atol=1e-11)


def test_ceiling_bounds_known_optimum_even_for_another_policy():
    from experiments.feedback_security import affine_ceiling
    from oslqg_bench.lq.security import HistoryPolicy

    g, x, p = problem("coupled")
    seq = SequenceGame.condense(g, x)
    fit = seq.fit(p)
    flat = HistoryPolicy(np.zeros_like(fit.p2.offset), np.zeros_like(fit.p2.gain))
    for policy in (flat, fit.p2):
        assert affine_ceiling(seq, p, policy, 1e-5) >= fit.lower - 1e-12
    assert affine_ceiling(seq, p, fit.p2, 1e-7) - fit.lower < 1e-6
