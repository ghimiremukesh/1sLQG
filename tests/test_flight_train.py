import numpy as np
import pytest
import torch

from experiments.flight_train import advance, draw, initialize, save, train
from oslqg_bench.lq.flight_history import lifted


def step(state):
    signals, model, opt, k = state
    resets, x, m = draw(signals, model, k)
    from experiments.landing_full import state as initial

    for i, seed in enumerate(resets):
        np.testing.assert_array_equal(lifted(x[i]), lifted(initial(seed).numpy()))
    torch.testing.assert_close(m.sum((1, 2)), torch.ones(2, dtype=torch.float64))
    costs = np.random.default_rng(k).normal(size=m.shape)
    return advance(model, opt, m, [(a, {}) for a in costs])


def test_exact_resumption(tmp_path):
    s, model, opt, k = initialize(tmp_path, 2)
    row = step((s, model, opt, k))
    save(tmp_path, s, 1, model, opt, row)
    direct = step((s, model, opt, 1))
    state = initialize(tmp_path, 2)
    assert state[-1] == 1
    assert step(state) == direct
    for x, y in zip(model.parameters(), state[1].parameters(), strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    (tmp_path / "step-2-0.pt").unlink()
    with pytest.raises(ValueError, match="Missing"):
        initialize(tmp_path, 2)


def test_replay_failure_prevents_update(tmp_path, monkeypatch):
    state = initialize(tmp_path, 2)

    def trial(seed, reset, public, m, worker, replayers, chunk):
        if worker == 1:
            raise ArithmeticError("failed replay")
        return np.zeros_like(m), {}

    monkeypatch.setattr("experiments.flight_train.sample", trial)
    with pytest.raises(ArithmeticError, match="failed replay"):
        train(tmp_path, state, 1, [0, 1], None, 8)
    assert not state[2].state
    assert not (tmp_path / "step-2-1.pt").exists()


def test_linear_panel_resume(tmp_path):
    from types import SimpleNamespace

    from experiments.flight_panel import run

    initialize(tmp_path, 2)
    panel = tmp_path / "panel"
    args = SimpleNamespace(
        output=panel, folder=tmp_path, method="box", device=None, steps=[0], seeds=[2]
    )
    run(args)
    saved = sorted(panel.glob("*.pt"))
    assert len(saved) == 12
    run(args)
    obj = torch.load(saved[0], weights_only=True)
    assert torch.isfinite(obj["gradient"]).all()
    assert obj["row"]["residual"] <= 1e-11
    obj["sha256"] = "other"
    torch.save(obj, saved[0])
    with pytest.raises(ValueError, match="changed"):
        run(args)
