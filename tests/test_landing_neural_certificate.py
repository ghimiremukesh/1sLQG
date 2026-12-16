"""Check the numerical landing certificate independently of the SDP search."""

import numpy as np
import pytest

from experiments.cams_riccati import BASE, landing_floor, network
from experiments.landing_neural_certificate import (
    _KNOTS,
    _matrix,
    _pairs,
    condense,
    verify,
)
from experiments.one_policy import command


def test_condensed_payoff_and_sector_products():
    a, weights, _, _ = network(BASE / "riccati/0")
    w = weights[-1]
    Q, Z = condense(a, w)
    rng = np.random.default_rng(521)
    controls = rng.normal(size=a.u_attack[-1].shape) * 15
    x = np.tile(a.x, (2, 1))
    value = np.zeros(2)
    inputs = []
    for t, u in enumerate(controls.transpose(1, 0, 2)):
        A = w[t, : a.d * (a.n + 2)].reshape(-1, a.d)
        if t:
            inputs.append((x - a.center[t]) / a.scale[t] @ A[:-2] + A[-1])
        v = command(a, w, t, x, np.zeros((2, 2)))
        value += ((u @ a.R[0] * u).sum(1) - (v @ a.S[0] * v).sum(1)) / 2
        x = x @ a.A.T + u @ a.B.T + v @ a.C.T
    x = np.c_[x, np.ones(2)]
    value += np.einsum("bi,bij,bj->b", x, a.P, x) / 2
    z = np.hstack(inputs)
    h = np.tanh(z)
    r = z - h
    y = np.c_[np.ones(2), h, controls.reshape(2, -1)]
    np.testing.assert_allclose(y @ Z.T, r, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        np.einsum("bi,bij,bj->b", y, Q, y), value, atol=1e-10, rtol=0
    )
    i, j = _pairs(len(Z), a.d)
    t = np.tanh(_KNOTS)
    anchors = (h[:, :, None] - t) * (r[:, :, None] - (_KNOTS - t))
    products = np.c_[
        anchors.reshape(2, -1),
        (h[:, i] - h[:, j]) * (r[:, i] - r[:, j]),
        (h[:, i] + h[:, j]) * (r[:, i] + r[:, j]),
    ]
    assert products.min() >= -1e-14
    k = len(Z) + 1
    for b, mult in enumerate(a.certificates[w.tobytes()]):
        P = _matrix(Q[b], Z, (i, j), mult)
        expected = value[b] + mult[:k] @ y[b, :k] ** 2 - mult[k:] @ products[b]
        assert y[b] @ P @ y[b] == pytest.approx(expected, abs=1e-10, rel=0)
        assert value[b] >= -mult[:k].sum()


def test_reject_invalid_certificates():
    a, weights, _, _ = network(BASE / "riccati/0")
    w = weights[-1]
    valid = a.certificates[w.tobytes()]
    for invalid in (np.nan, -1.0):
        broken = valid.copy()
        broken[0, -1] = invalid
        with pytest.raises(ValueError, match="multipliers"):
            verify(a, w, broken)
    with pytest.raises(np.linalg.LinAlgError):
        verify(a, w, np.zeros_like(valid))
    a.R[1, 0, 0] *= 2
    with pytest.raises(ValueError, match="type-independent"):
        verify(a, w, valid)


def test_all_trained_checkpoints_tighten_box():
    for seed in range(5):
        folder = BASE / "riccati" / str(seed)
        a, weights, _, _ = network(folder)
        old, *_ = network(folder, certificates=False)
        for j, w in enumerate(weights[1:], 1):
            assert landing_floor(old, w) < landing_floor(a, w) <= a.p @ a.levels[j]
