"""One-reset network check. Leave all original training checkpoints untouched."""

import json
from pathlib import Path

import numpy as np
import torch

from .lift_full_probe import load
from .lift_sequence_grad import cached_game, layer
from .lift_train import BinarySignals, LiftSignals, batch


def run(folder):
    root = Path("runs/phase2/lift")
    x, p = batch(root / "resets", 0)
    s = BinarySignals(32, 2, 0.03)
    model = LiftSignals(len(s.histories)).double()
    initial = torch.load(
        root / "fit/lq/step-2-0.pt", weights_only=True, map_location="cpu"
    )
    assert initial["step"] == 0 and initial["seed"] == 2 and initial["paths"] == s.paths
    model.load_state_dict(initial["model"])
    _, t, *_ = load()
    with np.load(folder / "seq-cost.npz") as data:
        raw = data["raw"]
    solve = cached_game(raw, t)

    def forward():
        m = s.masses(model(x[:1], p[:1])[0], p[0])
        loss, gaps, u, v = layer(solve, raw, m)
        return loss, gaps, m, u, v

    loss, gaps, m, _u, _v = forward()
    np.testing.assert_allclose(
        m.detach().numpy(), t.mass[t.idx[:, -1]], atol=1e-12, rtol=0
    )
    loss.backward()
    params = list(model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(params, 1e10, error_if_nonfinite=True).item()
    directions = [w.grad / norm for w in params]
    baseline = [w.detach().clone() for w in params]
    rows = []
    with torch.no_grad():
        for step in (1e-5, -1e-5, -1e-3):
            for w, b, d in zip(params, baseline, directions, strict=True):
                w.copy_(b + step * d)
            after, g2, mm, xx, yy = forward()
            rows.append({"step": step, "loss": after.item(), "gaps": g2})
    slope = (rows[0]["loss"] - rows[1]["loss"]) / 2e-5
    np.testing.assert_allclose(slope, norm, rtol=1e-6, atol=1e-10)
    assert rows[-1]["loss"] < loss.item()
    np.savez_compressed(
        folder / "seq-network.npz",
        before=m.detach().numpy(),
        after=mm.numpy(),
        x=xx,
        y=yy,
    )
    torch.save(
        {
            "model": model.state_dict(),
            "method": "finite-one-switch-diagnostic",
            "reset": 940001,
            "step": 1,
            "seed": 2,
        },
        folder / "seq-one-reset.pt",
    )
    return {
        "loss": loss.item(),
        "gaps": gaps,
        "norm": norm,
        "slope": slope,
        "checks": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(Path("runs/ilqr")), indent=2))
