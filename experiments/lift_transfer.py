"""Reuse the first frozen command library on the second original training reset."""

import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.tree_ilqr import Tree

from .lift_full_probe import load
from .lift_sequence import generate
from .lift_train import BinarySignals, LiftSignals, batch


def setup():
    task, t, *_ = load()
    root = Path("runs/phase2/lift")
    x, p = batch(root / "resets", 0)
    s = BinarySignals(32, 2, 0.03)
    model = LiftSignals(len(s.histories)).double()
    init = torch.load(
        root / "fit/lq/step-2-0.pt", weights_only=True, map_location="cpu"
    )
    assert init["paths"] == s.paths
    model.load_state_dict(init["model"])
    logits = model(x, p)
    mass = [
        s.masses(logit, prior).detach().numpy()
        for logit, prior in zip(logits, p, strict=True)
    ]
    np.testing.assert_allclose(mass[0], t.mass[t.idx[:, -1]], atol=1e-12, rtol=0)
    return task, Tree(t.idx, mass[1], 4)


if __name__ == "__main__":
    torch.set_num_threads(1)
    task, t = setup()
    folder = Path("runs/ilqr/second")
    folder.mkdir(exist_ok=True)
    with np.load("runs/ilqr/seq-cost.npz") as data:
        controls = data["controls"]
    (folder / "mass.json").write_text(json.dumps(t.mass[t.idx[:, -1]].tolist()))
    generate(folder, task, t, controls, 940002)
