"""Measure envelope sensitivities by resolving the fixed one-switch game."""

import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.binary_signals import BinarySignals

from oslqg_bench.lq.tree_ilqr import Tree
from .lift_sequence import design, game, oracle


def recover(t):
    s = BinarySignals(32, 2, 0.03)
    mass = t.mass[t.idx[:, -1]]
    prior = mass.sum(0)
    for depth in range(t.idx.shape[1]):
        paths = np.array(s.paths)[:, : depth + 1]
        e = t.idx[:, depth]
        np.testing.assert_array_equal(
            (paths[:, None, :] == paths[None, :, :]).all(-1), e[:, None] == e[None, :]
        )
    log = []
    for h in s.histories:
        child = [
            mass[[path[: len(h) + 1] == (*h, i) for path in s.paths]].sum(0)
            for i in (0, 1)
        ]
        log.append(np.log(child[0] / child[1]))
    return s, torch.from_numpy(np.stack(log)), torch.from_numpy(prior)


def cached_game(raw, t, extra=False):
    if (
        raw.ndim != 4
        or raw.shape[0] != len(t.idx)
        or raw.shape[1] != raw.shape[2]
        or (raw.shape[1] - 1 - int(extra)) % 4
    ):
        raise ValueError("Invalid native payoff cache")
    labels, M = design(t.idx, (raw.shape[1] - 1) // 4)
    if extra:
        labels = np.r_[labels, raw.shape[1] - 1]
        M = np.column_stack((M, np.ones(len(t.idx))))
    available = np.isfinite(raw).all(-1)
    active = []
    for complete in (available.all(2), available.all(1)):
        active.append(
            set(np.flatnonzero(np.all((M == 0) | complete[:, labels], axis=0)))
        )

    def solve(m):
        v = m.detach().cpu().numpy()
        if (
            v.shape != (len(t.idx), raw.shape[-1])
            or m.dtype != torch.float64
            or not np.isfinite(v).all()
            or v.min() < 0
            or abs(v.sum() - 1) > 1e-10
        ):
            raise ValueError("Expected normalized float64 path/type masses")
        costs = np.einsum("lijk,lk->lij", raw, v)
        x, y = game(costs, labels, M, *active)
        value, g1, g2, *_ = oracle(costs, labels, M, x, y)
        if abs(g1) + abs(g2) > 1e-9:
            raise ArithmeticError(f"Column generation required: {g1},{g2}")
        return value, g1, g2, x, y

    return solve


def layer(solve, raw, m):
    value, g1, g2, x, y = solve(m)
    leaf = np.einsum("lijk,li,lj->lk", np.nan_to_num(raw), x, y)
    loss = (m * torch.as_tensor(leaf, device=m.device)).sum()
    np.testing.assert_allclose(loss.item(), value, atol=1e-11, rtol=0)
    return loss, (g1, g2), x, y


def evaluate(raw, t, delta=1e-5, extra=False):
    solve = cached_game(raw, t, extra)
    s, z, prior = recover(t)
    z.requires_grad_()

    def mass(q):
        return s.masses(torch.stack([q, -q], -1) * 0.5, prior)

    m = mass(z)
    np.testing.assert_allclose(
        m.detach().numpy(), t.mass[t.idx[:, -1]], atol=1e-14, rtol=0
    )
    loss, (g1, g2), _x, _y = layer(solve, raw, m)
    value = loss.item()
    grad = torch.autograd.grad(loss, z)[0].numpy()
    rows = []
    with torch.no_grad():
        for i in range(z.numel()):
            d = torch.zeros_like(z)
            d.view(-1)[i] = delta
            plus, minus = solve(mass(z + d)), solve(mass(z - d))
            fd = (plus[0] - minus[0]) / (2 * delta)
            rows.append(
                [float(grad.ravel()[i]), fd, max(map(abs, (*plus[1:3], *minus[1:3])))]
            )
    arr = np.array(rows)
    return {
        "value": value,
        "gains": [g1, g2],
        "delta": delta,
        "max_error": float(abs(arr[:, 0] - arr[:, 1]).max()),
        "max_perturbed_gap": float(arr[:, 2].max()),
        "rows": rows,
    }


def audit():
    path = Path(__file__).resolve().parents[1] / "results/simultaneous/lift-sequence"
    with np.load(path / "native.npz") as data:
        tree = Tree(data["idx"], data["mass"], 4)
        result = evaluate(data["raw"], tree)
    reference = json.loads((path / "seq-grad.json").read_text())
    np.testing.assert_allclose(result["value"], reference["value"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        np.array(result["rows"])[:, 0],
        np.array(reference["rows"])[:, 0],
        atol=1e-9,
        rtol=0,
    )
    if result["max_error"] > 1e-8 or result["max_perturbed_gap"] > 1e-9:
        raise ArithmeticError("The fixed-library derivative check failed")
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), indent=2, allow_nan=False))
