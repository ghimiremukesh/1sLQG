"""Re-evaluate feasible deviations, including an action-range sensitivity check."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from .cams_score import enumerate_cost, read


def bounded(g, w, scale, plan, *, cap=None):
    cap = scale if cap is None else cap
    limits = torch.cat(
        [plan.new_full((2**k, 1), cap / np.sqrt(2**k)) for k in range(int(g["K"]))]
    )

    def cost(flat):
        v = torch.from_numpy(flat).reshape_as(plan).requires_grad_()
        obj = -enumerate_cost(g, w, scale, limits * v, training=True)
        return obj.item(), torch.autograd.grad(obj, v)[0].numpy().ravel()

    _pair, nominal, _ = enumerate_cost(g, w, scale, trace=True)
    candidates = []
    for start in [
        (nominal / limits).clamp(-1, 1),
        torch.zeros_like(plan),
        (plan / limits).clamp(-1, 1),
    ]:
        res = minimize(
            cost,
            start.numpy().ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-1.0, 1.0)] * start.numel(),
            options={"maxiter": 40, "ftol": 1e-12},
        )
        for candidate in [start, torch.from_numpy(res.x).reshape_as(plan)]:
            value, _, sep = enumerate_cost(g, w, scale, limits * candidate, True)
            if sep > 0 and candidate.abs().max() <= 1 + 1e-12:
                candidates.append((value, candidate * limits))
    return max(candidates, key=lambda z: z[0])


def check(folder, games):
    doc = json.loads((folder / "score.json").read_text())
    if doc["game"] != "landing" or doc.get("scale") is None:
        return
    g = read(games / "landing.npz")
    row = doc["rows"][-1]
    w = read(folder / f"{row['step']}.npz")
    plan = torch.from_numpy(np.load(folder / f"response-{row['step']}.npy"))
    value, witness = bounded(g, w, doc["scale"], plan)
    if value - g["hi"].item() < row["bounded_lower"] - 1e-8:
        raise ArithmeticError(folder)
    np.save(folder / "bounded.npy", witness.numpy())
    result = {"value": value, "lower": value - g["hi"].item()}
    (folder / "bounded.json").write_text(json.dumps(result) + "\n")
    print(folder.name, result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for folder in map(Path, sys.argv[2:]):
        if (folder / "score.json").exists() and not (folder / "bounded.json").exists():
            check(folder, Path(sys.argv[1]))
