"""Check the enlarged LP against dynamic programming, native replay and mass differences."""

import json
from pathlib import Path

import numpy as np
import torch

from .lift_expand import collapse, matrices
from .lift_sequence_grad import evaluate
from .lift_sequence_verify import check, support


def run(folder):
    task, t, _, _, x, y = matrices(folder)
    with np.load(folder / "extra.npz") as data:
        controls, table = data["controls"], data["raw"]
    with np.load(folder / "expanded.npz") as data:
        u, v, raw = data["x"], data["y"], data["raw"]
    np.testing.assert_allclose(collapse(table, x, y), raw, rtol=0, atol=1e-12)
    value, gaps = check(t, raw, u, v, extra=True)
    initial = np.einsum("lijc,lc->lij", raw, t.mass[t.idx[:, -1]])
    origin = np.einsum("lij,li,lj", np.nan_to_num(initial[:, :-1, :-1]), x, y)
    direct = [
        origin - (initial[:, -1, :-1] * y).sum(),
        (initial[:, :-1, -1] * x).sum() - origin,
    ]
    stress = json.loads((folder / "seq-stress.json").read_text())
    np.testing.assert_allclose(direct, stress["gains"], rtol=0, atol=1e-12)
    result = evaluate(raw, t, extra=True)
    (folder / "expanded-grad.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    a = np.column_stack((u[:, :-1], u[:, [-1]] * x))
    b = np.column_stack((v[:, :-1], v[:, [-1]] * y))
    wall = np.einsum("lijk,lk->lij", table, t.mass[t.idx[:, -1]])
    np.testing.assert_allclose(
        value, np.einsum("lij,li,lj", np.nan_to_num(wall), a, b), atol=1e-11, rtol=0
    )
    support(task, t, table, controls, a, b, value, gaps, 940001)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path("runs/ilqr"))
