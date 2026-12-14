"""Add the two verified off-library randomized response plans to the finite game."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_full_probe import load
from .lift_sequence import design, game, leaf_payoffs, oracle
from .lift_sequence_stress import perturbations


def proposals(folder, t, controls):
    record = json.loads((folder / "seq-stress.json").read_text())
    out = controls.copy()
    for e, (i, j) in zip(record["groups"], record["selected"], strict=True):
        for path in t.idx[t.idx[:, -5] == e]:
            delta = np.column_stack((perturbations()[i, :, :4], perturbations()[j]))
            out[:, path[-4:]] = np.clip(controls[:, path[-4:]] + delta, -1, 1)
    return out


def expanded_design(t):
    labels, M = design(t.idx, 13)
    return np.r_[labels, 53], np.column_stack((M, np.ones(len(t.idx))))


def matrices(folder):
    task, t, *_ = load()
    with np.load(folder / "seq-cost.npz") as d:
        raw, controls = d["raw"], d["controls"]
    with np.load(folder / "seq-solution.npz") as d:
        x, y = d["x"], d["y"]
    return task, t, raw, controls, x, y


def compute(folder):
    task, t, raw, controls, x, y = matrices(folder)
    probs = x, y
    combined = np.concatenate([controls, proposals(folder, t, controls)])
    L, T = x.shape
    fn = folder / "extra.npz"
    table = np.full((L, 2 * T, 2 * T, 2), np.nan)
    table[:, :T, :T] = raw
    if fn.exists():
        with np.load(fn) as d:
            np.testing.assert_array_equal(d["controls"], combined)
            table = d["raw"]
    mask = np.zeros(table.shape[:3], bool)
    for l in range(L):
        rows = np.flatnonzero(x[l] > 1e-12) + T
        cols = np.flatnonzero(y[l] > 1e-12) + T
        mask[l, rows, :T] = True
        mask[l, :T, cols] = True
        mask[l][np.ix_(rows, cols)] = True
    labels, M = expanded_design(t)
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        for iteration in range(30):
            todo = []
            for l, path in enumerate(t.idx):
                pairs = np.argwhere(mask[l] & np.isnan(table[l, :, :, 0]))
                if len(pairs):
                    todo.append((task, l, combined[:, path], pairs))
            print("new pairs", sum(len(job[-1]) for job in todo), flush=True)
            for l, rows in pool.map(leaf_payoffs, todo):
                for i, j, c in rows:
                    table[l, i, j] = c
                if len(rows) > 50:
                    print("leaf", l, flush=True)
            np.savez_compressed(fn, controls=combined, raw=table)
            full = collapse(table, *probs)
            active = coverage(full, labels, M)
            cost = np.einsum("lijk,lk->lij", full, t.mass[t.idx[:, -1]])
            u, v = game(cost, labels, M, *active)
            value, g, h, p, q = oracle(cost, labels, M, u, v)
            row = {
                "value": value,
                "gains": [g, h],
                "new_probabilities": [float(u[0, -1]), float(v[0, -1])],
                "active": [len(s) for s in active],
            }
            print(json.dumps(row), flush=True)
            if abs(g) + abs(h) < 1e-9:
                np.savez_compressed(folder / "expanded.npz", x=u, y=v, raw=full)
                (folder / "expanded.json").write_text(json.dumps(row, indent=2) + "\n")
                return
            for side, plan in enumerate((p, q)):
                for j in np.flatnonzero(plan > 1e-10):
                    if side == 0:
                        mask[M[:, j] > 0, labels[j], :T] = True
                    else:
                        mask[M[:, j] > 0, :T, labels[j]] = True
    raise ArithmeticError("Expansion did not converge")


def coverage(full, labels, M):
    known = np.isfinite(full).all(-1)
    return [
        set(np.flatnonzero(np.all((M == 0) | v[:, labels], axis=0)))
        for v in (known.all(2), known.all(1))
    ]


def collapse(raw, x, y):
    L, T = x.shape
    full = np.empty((L, T + 1, T + 1, 2))
    full[:, :T, :T] = raw[:, :T, :T]
    r = np.nan_to_num(raw)
    full[:, -1, :T] = np.einsum("li,lijk->ljk", x, r[:, T:, :T])
    full[:, :T, -1] = np.einsum("lj,lijk->lik", y, r[:, :T, T:])
    full[:, -1, -1] = np.einsum("li,lj,lijk->lk", x, y, r[:, T:, T:])
    return full


if __name__ == "__main__":
    compute(Path("runs/ilqr"))
