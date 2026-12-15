"""Control for off-path feedback by tabulating P1 along the original neural pair."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.primal_response import _affine_response, fixed_tree

from .cams_score import enumerate_cost, network, read, stage, terminal
from .drone_landing import DroneLanding
from .hexner_pair import rollout
from .landing_match import LOWER, UPPER


def table_value(g, alpha, commands, plan):
    """Evaluate a free P2 command at each parent on the tabulated P1 tree."""
    x, mass = g["x"][None], g["p"][None]
    value = x.new_zeros(())
    for k, mu in enumerate(commands):
        n = len(x)
        mass = (mass[:, :, None] * alpha[k, :n]).transpose(1, 2).reshape(-1, 2)
        v = plan[n - 1 : 2 * n - 1].repeat_interleave(2, 0)
        u = mu.flatten(0, 1)
        value += mass.sum(-1) @ stage(g, u, v)
        x = x.repeat_interleave(2, 0) @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
    return value + (mass * terminal(g, x)).sum()


def stationarity(g, alpha, commands, opponent):
    # Recover the commands once, then vary them independently, without
    # differentiating through the response feedback.
    x = g["x"][None]
    plan = []
    for mu, G in zip(commands, opponent, strict=True):
        v = (G @ torch.cat((x, x.new_ones(len(x), 1)), 1).unsqueeze(-1)).squeeze(-1)
        plan.append(v)
        x = (x @ g["A"].T + v @ g["B2"].T).repeat_interleave(2, 0) + mu.flatten(
            0, 1
        ) @ g["B1"].T
    with torch.enable_grad():
        free = torch.cat(plan).detach().requires_grad_()
        cost = table_value(g, alpha, commands, free)
        error = torch.autograd.grad(cost, free)[0].abs().max().item()
    return cost.item(), error


@torch.no_grad()
def nominal(g, w, scale):
    x, p = g["x"][None], g["p"][None]
    K = int(g["K"])
    alpha = x.new_zeros(K, 2**K, 2, 2)
    commands = []
    for k in range(K):
        mu, law = network(w, x, p, k, scale, "a")
        v = network(w, x, p, k, scale, "b")
        alpha[k, : len(x)] = law
        commands.append(mu)
        prob = (p[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
        p = prob / prob.sum(-1, keepdim=True).clamp_min(1e-8)
        x = (x @ g["A"].T + v @ g["B2"].T).repeat_interleave(2, 0) + mu.flatten(
            0, 1
        ) @ g["B1"].T
    pair, rolled, sep = enumerate_cost(g, w, scale, trace=True)
    if sep <= 0:
        return {"pair": pair, "sep": sep, "valid": False}
    ref = torch.cat(
        [rolled[2**k - 1 : 2 ** (k + 1) - 1] * np.sqrt(2**k) for k in range(K)]
    )
    np.testing.assert_allclose(
        table_value(g, alpha, commands, ref).item(), pair, rtol=1e-10, atol=1e-9
    )
    game = DroneLanding()
    tree, costs, sol = fixed_tree(game, alpha, g["p"])
    for gain in sol.K_u:
        gain.zero_()
    resp = _affine_response(game, g["x"], tree, costs, sol, commands)
    achieved = rollout(game, alpha, resp, g["x"], g["p"]).item()
    np.testing.assert_allclose(achieved, resp.value, rtol=1.0e-10, atol=1.0e-9)
    independent, error = stationarity(g, alpha, commands, resp.opponent)
    np.testing.assert_allclose(achieved, independent, rtol=1e-10, atol=1e-9)
    if error > 1e-7:
        raise ArithmeticError("Response not stationary")
    if achieved < max(LOWER, pair) - 1.0e-8:
        raise ArithmeticError("Tabulated policy score")
    return {
        "pair": pair,
        "sep": sep,
        "valid": True,
        "gradient_inf": error,
        "lower": achieved - UPPER,
        "upper": achieved - LOWER,
    }


def evaluate(folder, g):
    doc = json.loads((folder / "train.json").read_text())
    if "scale" not in doc:
        return
    w = read(folder / f"{doc['rows'][-1]['step']}.npz")
    result = nominal(g, w, doc["scale"])
    (folder / "nominal.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(folder.name, result.get("upper"), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    g = read(Path(sys.argv[1]))
    for f in map(Path, sys.argv[2:]):
        if (f / "train.json").exists() and not (f / "nominal.json").exists():
            evaluate(f, g)
