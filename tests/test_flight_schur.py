"""Compare a batch of signed Newton updates to the original equations."""

import numpy as np
import pytest
import torch

from oslqg_bench.lq.flight_schur import schur_step
from oslqg_bench.tasks import make_task


def systems(game, switches):
    rng = np.random.default_rng(1404)
    task = make_task(game)
    pos = [0, 1, 2, 6, 7, 8]
    Q = task.Q[:, pos][:, :, pos] * np.array([1, 1, 1, -1, -1, -1])[None, :, None]
    batch, count = 4, 5
    n = count * 6
    m = n + switches
    masses = rng.uniform(size=(batch, count, 2))
    masses[:, 0] *= 1e-8
    masses /= masses.sum((1, 2), keepdims=True)
    weights = masses.sum(-1)
    T = np.einsum("bki,ipq->bkpq", masses / weights[:, :, None], Q)
    w = weights.repeat(6, axis=1)
    # Shared edges, unequal reaches, separate vehicle derivatives and
    # fixed coordinates removed by the free-command mask.
    L = rng.normal(size=(batch, n, 48))
    L.reshape(batch, count, 2, 3, 2, 24)[:, :, 0, :, 1] = 0
    L.reshape(batch, count, 2, 3, 2, 24)[:, :, 1, :, 0] = 0
    L[rng.random((batch, 48))[:, None, :].repeat(n, axis=1) < 0.2] = 0
    L[:, :, ::5] = 0
    M = (L @ L.transpose(0, 2, 1)) * w[:, None]
    J = rng.normal(0, 0.02, (batch, m, m)) + np.eye(m)
    J[:, :n, :n] = np.eye(n) + (T @ M.reshape(batch, count, 6, n)).reshape(batch, n, n)
    b = rng.normal(size=(batch, m))
    return tuple(map(torch.from_numpy, (J, b, T, w)))


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
@pytest.mark.parametrize("switches", [0, 5])
def test_signed_step(game, switches, device):
    args = [x.to(device) for x in systems(game, switches)]
    step = schur_step(*args)
    J, b = args[:2]
    expected = torch.linalg.solve(J, b.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(step, expected, atol=1e-10, rtol=1e-10)


def test_failed_member_rejects_whole_batch():
    for case in ["asymmetric", "singular", "zero", "invalid"]:
        J, b, T, w = systems("flight-bullet", 2)
        if case == "asymmetric":
            J[0, 1, 2] += 0.5
        elif case == "singular":
            J[1, -1] = 0
        elif case == "zero":
            w[2, :6] = 0
        else:
            b[3, 0] = float("nan")
        with pytest.raises(ArithmeticError):
            schur_step(J, b, T, w)
    with pytest.raises(ValueError):
        schur_step(J, b.float(), T, w)
    with pytest.raises(ValueError):
        schur_step(J, b, T, w[:, :-1])
