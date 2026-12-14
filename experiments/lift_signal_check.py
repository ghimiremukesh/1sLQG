"""Compare a prior-preserving increase in first-move signal separation."""

import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.tree_ilqr import Tree

from .lift_full_probe import load
from .lift_sequence_grad import cached_game, layer, recover
from .lift_train import LiftLinear, batch


def contrast(mass, first):
    prior = mass.sum(0)
    b = mass[first].sum(0) / prior
    delta = np.sign(b[0] - b[1]) * np.array([prior[1], -prior[0]])
    derivative = mass * np.where(first[:, None], delta / b, -delta / (1 - b))
    np.testing.assert_allclose(derivative.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(derivative[first].sum(), 0, atol=1e-13)
    return derivative, b


def measure(folder, index, extra=False):
    task, t, *_ = load()
    x, _ = batch(Path("runs/phase2/lift/resets"), 0)
    if index:
        t = Tree(t.idx, np.array(json.loads((folder / "mass.json").read_text())), 4)
    s, _, _ = recover(t)
    lq = LiftLinear(task, s.paths)
    with np.load(folder / ("expanded.npz" if extra else "seq-cost.npz")) as d:
        raw = d["raw"]
    solve = cached_game(raw, t, extra)
    m = t.mass[t.idx[:, -1]]
    first = np.array(s.paths)[:, 0] == 0
    dm, b = contrast(m, first)

    def values(h):
        mm = m + h * dm
        assert mm.min() >= 0
        costs, _err, peak = lq.solve(x[index].numpy(), mm)
        v = torch.tensor(mm, requires_grad=True)
        loss, _gaps, _, _ = layer(solve, raw, v)
        grad = torch.autograd.grad(loss, v)[0].numpy()
        return (
            np.array([(costs * mm).sum(), loss.item()]),
            np.array([(costs * dm).sum(), (grad * dm).sum()]),
            float(peak),
        )

    val, gradient, peak = values(0.0)
    h = 1e-5
    fd = (values(h)[0] - values(-h)[0]) / (2 * h)
    np.testing.assert_allclose(gradient, fd, atol=1e-9, rtol=1e-6)
    return {
        "sid": 940001 + index,
        "expanded": extra,
        "branch_probabilities": b.tolist(),
        "value_LQ_finite": val.tolist(),
        "slope_LQ_finite": gradient.tolist(),
        "central_LQ_finite": fd.tolist(),
        "peak_LQ": peak,
    }


if __name__ == "__main__":
    root = Path("runs/ilqr")
    print(
        json.dumps(
            [measure(root, 0), measure(root, 0, True), measure(root / "second", 1)],
            indent=2,
        )
    )
