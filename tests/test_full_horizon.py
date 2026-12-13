import numpy as np
import pytest
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner, split
from oslqg_bench.lq.outer_opt.amortized_alpha import primal_objective_from_alpha
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.tasks import make_task


@pytest.mark.parametrize("task_name", ["navigation", "flight-bullet", "manipulation"])
@pytest.mark.parametrize("depth", [1, 5, 8])
def test_compact_matches_expanded_primal_tree(task_name, depth):
    task = make_task(task_name)
    model = FullHorizonPlanner(task, task.steps, 12, "cpu")
    tree = FullIaryTreeIndexer(2, depth)
    x = torch.linspace(-0.71, 0.45, task.nx, dtype=torch.float64)
    p = x.new_tensor([0.31, 0.69])
    strengths = torch.linspace(0.17, 0.78, depth, dtype=x.dtype, requires_grad=True)
    alpha = x.new_zeros((depth, 2**depth, 2, 2))
    beliefs = p[None]
    for k, s in enumerate(strengths.flip(0)):
        probs = torch.stack([split(b, s) for b in beliefs])
        alpha[k, : len(beliefs)] = probs
        beliefs = probs.reshape(-1, 2)
    dense, info = primal_objective_from_alpha(
        model.game, alpha, tree, x, p, return_details=True
    )
    compact = model.value(x, p, strengths)
    torch.testing.assert_close(compact, dense, atol=1e-10, rtol=1e-10)
    sol = info["riccati_solution"]
    for k, parents in enumerate(info["belief_tree"].beliefs[:-1]):
        u, _ = model.commands(x, parents[-1], depth - k, strengths[depth - k - 1])
        torch.testing.assert_close(
            u, sol.K_u[k][-1] @ x + sol.kappa_u[k][-1], atol=1e-10, rtol=1e-10
        )
    torch.testing.assert_close(
        torch.autograd.grad(compact, strengths)[0],
        torch.autograd.grad(dense, strengths)[0],
        atol=1e-9,
        rtol=1e-9,
    )


@pytest.mark.parametrize("name", ["cartpole", "flight-landing"])
def test_rejects_type_dependent_curvature(name):
    with pytest.raises(ValueError, match="type-independent"):
        FullHorizonPlanner(make_task(name), 10, 12, "cpu")


def test_navigation_terminal_response():
    task = make_task("navigation")
    m = FullHorizonPlanner(task, 25, 12, "cpu")
    # Independent finite-horizon tracking calculation. An input affects
    # position only after the velocity update, so the last coefficient is zero.
    b = 0.05 * (1 - 0.75 ** np.arange(25)) / (1 - 0.75)
    reach = (b * b).cumsum()
    diff = (0.03 / (0.03 + reach) - 0.006 / (0.006 + reach)) * 1.5**2
    np.testing.assert_allclose(m.delta.cumsum(0), diff, atol=1e-12)
    np.testing.assert_allclose(m.gain[:, 0, 0], -b / (0.006 + reach), atol=1e-12)
    np.testing.assert_allclose(m.gain[0], 0.0, atol=1e-12)


def test_navigation_rollout_uses_entire_remaining_game(monkeypatch):
    pytest.importorskip("mpe2")
    from oslqg_bench.engines import make_engine
    from oslqg_bench.rollout import rollout

    task = make_task("navigation")
    model = FullHorizonPlanner(task, 25, 12, "cpu")
    seen = []
    compute = model.commands

    def record(x, p, h, s):
        seen.append(h)
        return compute(x, p, h, s)

    monkeypatch.setattr(model, "commands", record)
    engine = make_engine(task)
    try:
        rollout(task, engine, model, "passive", 900001, 25)
        assert seen == list(range(25, 0, -1))
        with pytest.raises(ValueError, match="duration"):
            rollout(task, engine, model, "passive", 900001, 26)
    finally:
        engine.close()


@pytest.mark.parametrize("depth", [None, 25, 4])
def test_navigation_cli_checkpoint(tmp_path, monkeypatch, depth):
    import sys

    from oslqg_bench.__main__ import main
    from oslqg_bench.experiment import restore

    if depth == 4:
        pytest.importorskip("mpe2")
    path = tmp_path / "policy.pt"
    args = [
        "oslqg_bench",
        "train",
        "--task",
        "navigation",
        "--method",
        "riccati",
        "--output",
        str(path),
        "--updates",
        "1",
        "--episodes",
        "1",
        "--contexts",
        "1",
    ]
    if depth is not None:
        args.extend(["--depth", str(depth)])
    monkeypatch.setattr(sys, "argv", args)
    main()
    ck, model = restore(path, "cpu")
    assert isinstance(model, FullHorizonPlanner) == (depth != 4)
    assert model.depth == ck["config"]["depth"] == (depth or 25)
    assert ck["config"]["steps"] == 25
