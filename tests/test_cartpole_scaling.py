import numpy as np
import pytest
import torch

from experiments.cartpole_audit import open_loop_bounds
from oslqg_bench.planners import TreePlanner
from oslqg_bench.tasks import make_task


def planner(method="riccati"):
    torch.manual_seed(32)
    return TreePlanner(make_task("cartpole"), method, 4, 16, "cpu", 16, unit_state=True)


@pytest.mark.parametrize("method", ["riccati", "extragradient"])
def test_direction_policy_preserves_physical_scale(method):
    model = planner(method)
    x, p = np.array([0.03, 0.01, -0.02, 0.04]), [0.25, 0.75]
    value, plan = model.objective(x, p, 4, want_plan=True)
    other, larger = model.objective(8 * x, p, 4, want_plan=True)
    torch.testing.assert_close(plan.alpha, larger.alpha)
    torch.testing.assert_close(other, 64 * value)
    u = plan.choices(0, 0, torch.tensor(x, dtype=torch.float32))[0]
    v = larger.choices(0, 0, torch.tensor(8 * x, dtype=torch.float32))[0]
    np.testing.assert_allclose(v, 8 * u)
    loss = model.train_objective(x, p, 4)
    torch.testing.assert_close(loss, model.train_objective(8 * x, p, 4))
    torch.testing.assert_close(loss * float(x @ x), value)
    zero = model.train_objective(x * 0, p, 4)
    assert zero.item() == 0
    zero.backward()
    assert all(torch.isfinite(param.grad).all() for param in model.net.parameters())


@pytest.mark.parametrize(
    "name,method", [("navigation", "riccati"), ("cartpole", "cams")]
)
def test_incompatible_training(name, method):
    with pytest.raises(ValueError, match="CartPole LQ"):
        TreePlanner(make_task(name), method, 4, 16, "cpu", 16, unit_state=True)


@pytest.mark.parametrize("depth", range(1, 5))
@pytest.mark.parametrize("prob", [0.0, 0.25, 0.5, 1.0])
def test_independent_game_values(depth, prob):
    model = planner()
    x = np.array([0.05, -0.03, 0.02, 0.04])
    p = [prob, 1 - prob]
    lower, informed = open_loop_bounds(model.task, depth, x, p)
    assert informed == pytest.approx(
        model.objective(x, p, depth, "immediate").item(), abs=1e-8
    )
    assert lower <= model.objective(x, p, depth).item() + 1e-8
    if prob in (0.0, 1.0):
        assert lower == pytest.approx(informed, abs=1e-12)


def test_cartpole_logit_gradient():
    model = planner().double()
    model.game.dtype = torch.float64
    x = torch.tensor([0.32, -0.15, 0.47, 0.81], dtype=torch.float64)
    p = x.new_tensor([0.25, 0.75])
    z = torch.randn(
        4, model.index.max_nodes_per_depth, 2, 2, dtype=x.dtype, requires_grad=True
    )

    def value(logits):
        return model._inner(logits.softmax(-1), model.index, x, p, False)

    (grad,) = torch.autograd.grad(value(z), z)
    for _ in range(5):
        direction = torch.randn_like(z)
        h = 1e-4
        numeric = (value(z + h * direction) - value(z - h * direction)) / (2 * h)
        torch.testing.assert_close(
            numeric, (grad * direction).sum(), atol=1e-9, rtol=1e-5
        )


def test_single_state_fit_needs_no_network(monkeypatch):
    pytest.importorskip("safe_control_gym")
    from experiments.single_state import solve

    def fail(*args, **kwargs):
        pytest.fail("Direct optimization must not construct a neural network")

    monkeypatch.setattr(torch.nn.Linear, "__init__", fail)
    for substeps in (False, True):
        run = solve("cartpole", 900001, 50, 1, bullet_substeps=substeps)
        curve = run["runs"][0]["curve"]
        assert run["prior"] == [0.5, 0.5]
        assert curve[50]["value"] < curve[0]["value"]
        assert abs(curve[50]["value"] - run["immediate"]["value"]) < 2e-5


def test_cartpole_substeps_match_short_trajectory():
    pytest.importorskip("safe_control_gym")
    from experiments.cartpole_prediction import errors
    from oslqg_bench.engines import make_engine

    task = make_task("cartpole")
    env = make_engine(task)
    try:
        u, v = np.array([-0.2]), np.array([0.05])
        states = [env.reset(17, 0).copy()]
        for _ in range(4):
            states.append(env.advance(u, v)[0].copy())
    finally:
        env.close()
    trace = {"state": states, "p1": [u] * 4, "p2": [v] * 4}
    matched = make_task("cartpole", bullet_substeps=True)
    assert abs(errors(trace, matched, 4)[0, 2]) < abs(errors(trace, task, 4)[0, 2])


def test_navigation_revelation_timing():
    from experiments.revelation_audit import compare

    model = TreePlanner(make_task("navigation"), "riccati", 4, 16, "cpu", 16)
    row = compare(model, np.zeros(8), [0.5, 0.5])
    assert row["best_move"] == 2
    assert row["reveal_at"][1] < row["reveal_at"][0] - 0.01


@pytest.mark.parametrize(
    "name",
    ["cartpole", "navigation", "flight-landing", "flight-bullet", "manipulation"],
)
@pytest.mark.parametrize("prob", [0.0, 0.25, 0.5, 1.0])
def test_public_schedule_comparison(name, prob):
    from experiments.revelation_audit import compare

    task = make_task(name)
    model = TreePlanner(task, "riccati", 4, 16, "cpu", 16)
    x = np.linspace(-0.1, 0.1, task.nx)
    prior = [prob, 1 - prob]
    row = compare(model, x, prior)
    value, plan = model.objective(x, prior, 4, "guarded", want_plan=True)
    assert value.item() == pytest.approx(
        min(row["learned"], *row["reveal_at"]), abs=3e-6
    )
    torch.testing.assert_close(plan.alpha.sum(-1), torch.ones_like(plan.alpha[..., 0]))
    for depth in (1, 2, 3):
        result = model.objective(x, prior, depth, "guarded")
        assert result <= model.objective(x, prior, depth, "immediate") + 3e-6
