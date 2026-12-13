import numpy as np
import pytest
import torch

from experiments.cartpole_amortized import Network, load, loss, train, training_batch
from oslqg_bench.lq.cartpole_signals import Signals

pytest.importorskip("casadi")


def test_network_gradient():
    torch.manual_seed(0)
    s = Signals(2, 0.03)
    t = s.physical("native")
    n = Network(len(s.histories)).double()
    x, p = training_batch(2, 99, 3)
    v = loss(n, s, t, x, p)[0].mean()
    v.backward()
    grad = sum(q.grad.square().sum() for q in n.parameters()).sqrt()
    assert grad.item() > 1e-10
    eps = 1e-4
    with torch.no_grad():
        for q in n.parameters():
            q.add_(eps * q.grad / grad)
        a = loss(n, s, t, x, p)[0].mean()
        for q in n.parameters():
            q.sub_(2 * eps * q.grad / grad)
        b = loss(n, s, t, x, p)[0].mean()
    assert (a - b).item() / (2 * eps) == pytest.approx(grad.item(), abs=1e-12, rel=1e-5)


def test_restore(tmp_path):
    train(tmp_path, "tangent", 2, updates=2)
    n, s, t = load(tmp_path / "tangent-2.npz", 2)
    x, p = training_batch(2, 99, 2)
    assert not n.training
    with torch.no_grad():
        r = loss(n, s, t, x, p)
        assert np.all(np.isfinite(r[0].numpy()))
        assert r[1] <= 1e-12
        assert not torch.equal(n(x, p), n(2 * x, p))


@pytest.mark.parametrize("kind,accuracy", [("immediate", 1.0), ("pool", None)])
def test_matched_replay(tmp_path, kind, accuracy):
    import json

    from experiments.cartpole_transfer import worker
    from experiments.cartpole_verify import verify

    pytest.importorskip("safe_control_gym")
    folder = tmp_path / "data"
    assert not worker((tmp_path, folder, 5000, "native", -1, kind, [0], 3, 1.0e-3, 1.0))
    directory = folder / f"native-{kind}--1"
    data = json.loads((directory / "0.json").read_text())
    assert data["accuracy"] == pytest.approx(accuracy or max(data["prior"]))
    assert len(data["trials"]) == 2
    assert data["cost"] == max(r["cost"] for r in data["trials"])
    check = verify((tmp_path, directory, [0]))[0]
    assert check["edges"] == (100 if kind == "immediate" else 50)
    assert check["cost_error"] < 1.0e-12


def test_paired():
    from experiments.cartpole_summary import paired

    stats = paired(np.zeros((5, 64)))
    assert stats["interval"] == [0.0, 0.0]
    assert stats["pairs"] == 320
    assert stats["negative"] == 0
