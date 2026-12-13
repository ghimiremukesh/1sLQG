"""Independent simultaneous-response checks in original state coordinates."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.drone_landing import DATA, DroneLanding
from experiments.lq_audit import hexner
from oslqg_bench.lq.primal_response import best_response, fixed_tree

ROOT = Path(__file__).resolve().parents[1]


def archived(name):
    if name == "hexner":
        manifest = json.loads(
            (ROOT / "results/simultaneous/hexner/run.json").read_text()
        )
        data = torch.load(
            ROOT / manifest["checkpoint"], weights_only=True, map_location="cpu"
        )
        return hexner(10), data["alpha_state_dict"]["logits"].double().softmax(-1)
    with np.load(DATA, allow_pickle=False) as raw:
        z = torch.from_numpy(raw["log_odds"])
    alpha = z.new_full((10, 1024, 2, 2), 0.5)
    for j, row in enumerate(z.split([2**i for i in range(10)])):
        alpha[j, : len(row)] = torch.stack([row, torch.zeros_like(row)], -1).softmax(-1)
    return DroneLanding(), alpha


def evaluate(g, prior, a, response, actions=None):
    # Work with joint type/history masses. Never use posterior-averaged
    # matrices, the backward best response or the training loss to sum costs.
    mass = prior[None]
    x = g.default_initial_state()[None]
    moves = []
    total = x.new_zeros(())
    for k in range(g.cfg.K):
        z = torch.cat([x, x.new_ones(len(x), 1)], -1)
        v = (response.opponent[k] @ z[..., None]).squeeze(-1)
        if actions is not None:
            v = actions[len(x) - 1 : 2 * len(x) - 1]
        moves.append(v)
        u = (response.informed[k] @ z[:, None, :, None]).squeeze(-1)
        assert ((u[:, 0] - u[:, 1]).norm(dim=-1) > 1e-3).all()
        mass = (mass[:, None] * a[k, : len(x)].mT).flatten(0, 1)
        u = u.flatten(0, 1)
        v = v.repeat_interleave(2, dim=0)

        def quad(w, H, mass=mass):
            return torch.einsum("ni,idj,nd,nj->", mass, H, w, w) / 2

        total = total + g.cfg.tau * (quad(u, g.R) - quad(v, g.S))
        x = (x @ g.A.T).repeat_interleave(2, 0) + u @ g.B1.T + v @ g.B2.T
    total = total + quad(x, g.Q) + (mass * (x @ g.q.T + g.c)).sum()
    return total, torch.cat(moves)


@pytest.mark.parametrize("name", ["hexner", "landing"])
def test_all_paths_and_unconstrained_stationarity(name):
    g, a = archived(name)
    p = g.default_prior()
    out = best_response(g, a, g.default_initial_state(), p)
    total, v = evaluate(g, p, a, out)
    assert v.shape == (1023, g.dv)
    assert total.item() == pytest.approx(out.value, abs=2e-12)
    v.requires_grad_()
    loss = evaluate(g, p, a, out, v)[0]
    (grad,) = torch.autograd.grad(loss, v)
    assert grad.abs().max() < 1e-12
    if name == "hexner":
        report = json.loads(
            (ROOT / "results/simultaneous/exploitability/audit.json").read_text()
        )
        assert out.value == pytest.approx(report["hexner"]["br_p2"], abs=1e-12)


def test_dense_hessian_and_single_opening_action():
    g = hexner(3)
    gen = torch.Generator().manual_seed(47)
    a = torch.randn(3, 8, 2, 2, generator=gen, dtype=g.dtype).softmax(-1)
    p = a.new_tensor([0.31, 0.69])
    out = best_response(g, a, g.default_initial_state(), p)
    v = a.new_zeros(7 * g.dv, requires_grad=True)

    def loss(y):
        return evaluate(g, p, a, out, y.view(-1, g.dv))[0]

    H = torch.autograd.functional.hessian(loss, v)
    (grad,) = torch.autograd.grad(loss(v), v)
    torch.linalg.cholesky(-H)
    exact = torch.linalg.solve(-H, grad)
    val, controls = evaluate(g, p, a, out)
    torch.testing.assert_close(controls.flatten(), exact, rtol=0, atol=1e-12)
    torch.testing.assert_close(val, loss(exact), rtol=0, atol=1e-12)
    assert out.value < out.primal - 1e-4


def test_rare_signals_have_their_own_posterior():
    g = hexner(1)
    a = g.A.new_tensor([[[[1e-12, 1 - 1e-12], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]]])
    p = g.default_prior()
    tree, _, _ = fixed_tree(g, a, p)
    torch.testing.assert_close(tree.beliefs[1][0], p.new_tensor([1.0, 0.0]))
    a[0, 0, 0] = p.new_tensor([0.0, 1.0])
    a.requires_grad_()
    tree, _, sol = fixed_tree(g, a, p)
    assert tree.lambda_node[1][0] == 0
    sol.value_at_root(g.default_initial_state()).backward()
    assert a.grad.isfinite().all()


@pytest.mark.parametrize(
    "name", ["hexner", "navigation", "flight-bullet", "manipulation"]
)
@pytest.mark.parametrize("delta", [1e-3, 10.0])
def test_compressed_matches_encoded_tree(name, delta):
    from oslqg_bench.full_horizon import FullHorizonPlanner, split
    from oslqg_bench.lq.primal_response import common_response
    from oslqg_bench.tasks import make_task

    k = 5
    g = (
        hexner(k)
        if name == "hexner"
        else FullHorizonPlanner(make_task(name), k, 4, "cpu").game
    )
    x = torch.linspace(-0.5, 0.7, g.dx, dtype=g.dtype)
    p = x.new_tensor([0.35, 0.65])
    s = x.new_tensor([0.93, 0.56, 0.01, 0.29, 0.63])
    a = x.new_zeros(k, 2**k, 2, 2)
    parents = [p]
    for j in range(k):
        children = []
        for i, b in enumerate(parents):
            a[j, i] = split(b, s[k - j - 1])
            children.extend(a[j, i])
        parents = children
    ref = best_response(g, a, x, p, delta)
    assert common_response(g, s, x, p, delta) == pytest.approx(ref.value, abs=1e-10)


def test_state_dependent_encoding_is_rejected():
    from oslqg_bench.lq.primal_response import _encoded_offsets

    g = hexner(2)
    a = g.A.new_full((2, 4, 2, 2), 0.5)
    _, _, sol = fixed_tree(g, a, g.default_prior())
    sol.K_u[1][0, 1, 0, -1] += 1.0
    with pytest.raises(ValueError, match="Encoder depends"):
        _encoded_offsets(g, sol, g.default_initial_state(), 0.001)


def test_invalid_saddle_is_rejected():
    g = hexner(1)
    g.Q[:, 4, 4] = 100.0
    a = g.A.new_full((1, 2, 2, 2), 0.5)
    with pytest.raises(torch.linalg.LinAlgError):
        fixed_tree(g, a, g.default_prior())


def test_private_curvature_gradient_at_saved_policy():
    from experiments.p1_homing import initial_logits, probabilities

    g = DroneLanding()
    z = initial_logits(g, 0, True).requires_grad_()

    def cost(t):
        _, _, solution = fixed_tree(g, probabilities(t, 10), g.default_prior())
        return solution.value_at_root(g.default_initial_state())

    (grad,) = torch.autograd.grad(cost(z), z)
    direction = grad / grad.norm()
    h = 1e-4
    with torch.no_grad():
        fd = (cost(z + h * direction) - cost(z - h * direction)) / (2 * h)
    torch.testing.assert_close(grad.norm(), fd, atol=1e-9, rtol=1e-6)


@pytest.mark.parametrize("name", ["hexner", "landing"])
def test_response_interval_contains_exact_response(name):
    from oslqg_bench.lq.primal_response import response_interval

    g, a = archived(name)
    x, p = g.default_initial_state(), g.default_prior()
    r = best_response(g, a, x, p)
    result = response_interval(g, a, x, p)
    assert result["feasible"] == pytest.approx(r.value, abs=2e-12)
    assert result["upper"] >= r.value
    assert result["allowance"] > 0
    small = response_interval(g, a, x, p, 1e-6)
    assert small["allowance"] == pytest.approx(result["allowance"] * 1e-6, rel=1e-12)


def test_cartpole_timing_and_encoding():
    from experiments.cartpole_full import game
    from experiments.timing import simultaneous
    from oslqg_bench.lq.primal_response import response_interval

    g = game(5)
    a = torch.randn(
        5, 32, 2, 2, generator=torch.Generator().manual_seed(9), dtype=g.dtype
    ).softmax(-1)
    x = g.A.new_tensor([0.02, 0.03, -0.04, 0.01])
    p = g.default_prior()
    with pytest.raises(ValueError, match="Encoder depends"):
        best_response(g, a, x, p)
    raw = response_interval(g, a, x, p, 1e-12)
    assert raw["unencoded_labeled"] == pytest.approx(raw["feasible"], abs=1e-11)
    assert raw["unencoded_labeled"] > simultaneous(g, a, x, p)[0].item() + 1e-10
    assert raw["upper"] >= raw["feasible"]
