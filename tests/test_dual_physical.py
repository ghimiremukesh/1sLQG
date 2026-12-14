from types import SimpleNamespace

import pytest

from oslqg_bench.lq.dual_physical import PhysicalGame


def toy(K):
    return SimpleNamespace(
        cfg=SimpleNamespace(K=K, tau=1.0),
        A=[[1.0]],
        B1=[[1.0]],
        B2=[[1.0]],
        R=[[[1.0]]] * 2,
        S=[[[1.0]]] * 2,
        Q=[[[1.0]]] * 2,
        q=[[0.0]] * 2,
        c=[0.0, 0.0],
    )


def toss(k, x, z):
    return x.new_tensor([0.25, 0.75]), z.expand(2, 2), x.new_tensor([[-1.0], [1.0]])


@pytest.mark.parametrize(
    "timing,expected", [("lower", -0.25), ("simultaneous", -0.0625)]
)
def test_current_announcement_observability(timing, expected):
    # Cost is u² + uv. Before seeing v, u*=-E[v]/2. After seeing v, u*=-v/2.
    g = PhysicalGame(toy(1), toss, timing=timing)
    r = g.search([0.0], [0.5, 0.5], 0, budget=100)
    assert abs(r.cost - expected) < 1e-10 and r.evaluations <= 100
    assert len(r.controls) == (1 if timing == "simultaneous" else 2)


def test_hidden_memory_preserved():
    def actor(k, x, z):
        if k == 0:
            return (
                x.new_tensor([0.25, 0.75]),
                x.new_tensor([[-1.0, 0.0], [1.0, 0.0]]),
                x.new_zeros((2, 1)),
            )
        return x.new_ones(1), z[None], (z[:1] - z[1:]).reshape(1, 1)

    for timing in ["lower", "simultaneous"]:
        g = PhysicalGame(toy(2), actor, timing=timing)
        visited = set()
        table = {(1, (0,)): [-0.25], (1, (0, 0)): [0.5], (1, (0, 1)): [-0.5]}
        val = g.cost([0.0], [0.5, 0.5], 0, table, visited=visited)
        assert val == (-0.25 if timing == "lower" else -0.0625)
        assert len(visited) == (3 if timing == "lower" else 2)
        assert (0, (1,)) not in visited


def test_invalid_memory():
    def broken(k, x, z):
        w, y, v = toss(k, x, z)
        return w, y + 1, v

    with pytest.raises(ArithmeticError, match="dual target"):
        PhysicalGame(toy(2), broken, timing="lower").cost([0.0], [0.5, 0.5], 1, {})


def test_merged_current_then_divergent_hidden_branches():
    def actor(k, x, z):
        if not k:
            return (
                x.new_tensor([0.5, 0.5]),
                x.new_tensor([[-2.0, 0.0], [2.0, 0.0]]),
                x.new_zeros((2, 1)),
            )
        w, y, v = toss(k, x, z)
        return w, y, v + z[0] - z[1]

    seen = set()
    g = PhysicalGame(toy(2), actor, timing="lower")
    g.cost([0.0], [0.5, 0.5], 0, {}, visited=seen)
    assert len(seen) == 5
