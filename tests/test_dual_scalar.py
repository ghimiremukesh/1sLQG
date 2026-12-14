import numpy as np
import pytest

from experiments.dual_mixed import shift_game
from oslqg_bench.lq.dual_exchange import initialize, solve
from oslqg_bench.lq.dual_scalar import backward


def test_unmodified_four_stage_matrices():
    g = shift_game()
    rows = backward(g)
    x = np.zeros(8)
    r = initialize(rows[0].pricing(x), [0.5, 0.5])
    assert r.lower == pytest.approx(-0.5)
    for u0 in (0.0, 0.125, -0.57, 0.9, -1.2, 3.0):
        y = g.B1[:, 0] * u0 + g.B2 @ r.actions[0]
        z = r.advance(0, u0 * u0 * np.ones(2) - r.actions[0] ** 2)
        m = solve(rows[1].pricing(y), z)
        assert m.upper <= 1.0e-9
        if u0 == 0:
            np.testing.assert_allclose(np.sort(m.actions.ravel()), [-1, 1])
            np.testing.assert_allclose(m.probabilities, 0.5)
        for i, (a,) in enumerate(m.actions):
            for u1 in (0.0, 1.7):
                y2 = g.A @ y + g.B1[:, 0] * u1 + g.B2[:, 0] * a
                z2 = m.advance(i, np.full(2, u1 * u1 - a * a))
                b = solve(rows[2].pricing(y2), z2)
                assert b.upper <= m.upper + 1e-8
                for j, (v2,) in enumerate(b.actions):
                    for u2 in (-3.0, 0.0, 0.45, 2.0):
                        y3 = g.A @ y2 + g.B1[:, 0] * u2 + g.B2[:, 0] * v2
                        z3 = b.advance(j, np.full(2, u2**2 - v2**2))
                        end = solve(rows[3].pricing(y3), z3, vertices=True)
                        assert end.upper <= b.upper + 1.0e-8
                        for v3 in end.actions:
                            final = g.A @ y3 + g.B2 @ v3
                            costs = (
                                0.5 * final @ g.Q @ final + g.q @ final + g.c - v3**2
                            )
                            assert max(z3 - costs) <= end.upper + 1.0e-8


def test_scalar_pure_gradients_and_mixing():
    import torch

    s = backward(shift_game())[1]
    x = torch.zeros(1, 8, dtype=torch.double)
    d = torch.tensor(
        [0.21, 0.43, 0.72, -0.8, 1.3], dtype=torch.double, requires_grad=True
    )

    def value(d):
        return s.pure(x, torch.stack((-d, d), 1))[0]

    assert torch.autograd.gradcheck(value, (d,))
    t, v = s.pure(
        x, torch.tensor([[0.0, 0.0], [-1.0, 1.0], [1.0, -1.0]], dtype=torch.double)
    )
    assert t[0] > 0.8
    torch.testing.assert_close(t[1:], torch.full_like(t[1:], 0.5))
    torch.testing.assert_close(v[1:, 0], torch.tensor([1.0, -1.0], dtype=t.dtype))


@pytest.mark.parametrize("mean", [-1.0, -0.67, -0.1, 0.0, 0.4, 0.99, 1.0])
def test_initial_support_asymmetric(mean):
    s = backward(shift_game())[0]
    x = np.zeros(8)
    col = initialize(s.pricing(x), [(1 - mean) / 2, (1 + mean) / 2])
    # Independent envelope of |m|-m²/4-1/2 through the origin and vertices.
    assert col.lower == pytest.approx(-0.5 + 0.75 * abs(mean), abs=1.0e-10)
    assert col.actions[0, 0] == pytest.approx(0.0)
    import torch

    value, v = s.pure(torch.tensor(x), torch.tensor(col.targets[0]))
    assert value.item() == pytest.approx(0.0, abs=1.0e-9)
    assert v.item() == pytest.approx(0.0, abs=1.0e-9)
