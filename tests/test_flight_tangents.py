import shutil

import numpy as np
import pytest
import torch

from experiments.flight_tangents import Tangents, reference

pytest.importorskip("casadi")


@pytest.mark.parametrize(
    "cuda",
    [False] + ([True] if torch.cuda.is_available() and shutil.which("nvcc") else []),
)
def test_bulk_move_columns(cuda):
    model = Tangents(cuda)
    x = np.random.default_rng(292).uniform(-0.7, 0.7, (64, 15))
    x[0] = 0
    x[1, 12:] = [1.0, -1.0, 0.0]
    x[2, 3:6] = 0.0
    x[2, 12:] = [-1.0, 1.0, 0.0]
    t = torch.from_numpy(x)
    data = t.cuda() if cuda else t
    result = model(data).cpu().numpy()
    np.testing.assert_allclose(result, reference(t), atol=1e-9, rtol=1e-9)
    for bad in [data[:0], data.float(), data[:, 1:], data.clone().requires_grad_()]:
        with pytest.raises(ValueError):
            model(bad)


def test_bulk_projection_retains_pinned_and_root_derivatives():
    from oslqg_bench.lq.flight_history import FlightHistory
    from oslqg_bench.lq.flight_pattern import Pattern
    from oslqg_bench.tasks import make_task

    model = Tangents()
    t = FlightHistory(make_task("flight-bullet"), [(0,) * 30, (1,) * 30])
    m = np.array([[0.1, 0.4], [0.3, 0.2]])
    x = np.zeros(24)
    x[[2, 14]] = 0.75
    a = np.random.default_rng(834).uniform(-0.5, 0.5, (len(t.edges), 6))
    a[0, 0] = 1
    r = t.play(x, m, a[:, :3], a[:, 3:])
    g = [(6, 0, 0, 2, -1), (11, 1, 4, 1, 1)]
    ref = Pattern(t, r, compiled=True, guards=g)
    alt = Pattern(t, r, compiled=True, guards=g, tangents=model.numpy)
    y, L = ref.project(a)
    u, K = alt.project(a)
    np.testing.assert_allclose(u, y, atol=1e-12, rtol=0)
    np.testing.assert_allclose(K.toarray(), L.toarray(), atol=1e-10, rtol=0)
    alt.tangents = lambda inputs: np.zeros((len(inputs), 16, 12))
    with pytest.raises(ArithmeticError, match="transition"):
        alt.project(a)


@pytest.mark.parametrize(
    "cuda",
    [False] + ([True] if torch.cuda.is_available() and shutil.which("nvcc") else []),
)
def test_guarded(cuda):
    from experiments.flight_guarded import GuardedTangents
    from oslqg_bench.lq.flight_history import FlightHistory
    from oslqg_bench.lq.flight_pattern import Pattern
    from oslqg_bench.tasks import make_task

    model = GuardedTangents(cuda)
    with pytest.raises(ValueError, match="guard index"):
        model.special(np.ones((1, 76)), 1)
    with pytest.raises(ValueError, match="guarded inputs"):
        model.special(np.zeros((2, 75)), 0)
    t = FlightHistory(make_task("flight-bullet"), [(0,) * 30, (1,) * 30])
    x = np.zeros(24)
    x[[2, 14]] = 0.75
    a = np.random.default_rng(12).uniform(-0.6, 0.6, (len(t.edges), 6))
    a[0] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    m = np.array([[0.1, 0.4], [0.2, 0.3]])
    r = t.play(x, m, a[:, :3], a[:, 3:])
    for guards in [
        (),
        (
            (8, 0, 6, 2, 1),
            (1, 0, 8, 0, -1),
            (8, 0, 2, 1, -1),
            (9, 1, 1, 0, 1),
            (8, 0, 2, 2, 1),
        ),
    ]:
        ref = Pattern(t, r, compiled=True, guards=guards)
        alt = Pattern(t, r, compiled=True, guards=guards, tangents=model)
        for scale in [1.0, 0.7]:
            for p in (ref, alt):
                p.switches.pinned = p.switches.sign * scale
            y, L = ref.project(a)
            z, K = alt.project(a)
            np.testing.assert_allclose(y, z, atol=1e-12, rtol=0)
            np.testing.assert_allclose(L.toarray(), K.toarray(), atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                ref.switches.jac, alt.switches.jac, atol=1e-10, rtol=0
            )
            for key, D in ref.switches.cache.items():
                np.testing.assert_allclose(
                    alt.switches.cache[key], D, atol=1e-10, rtol=0
                )
