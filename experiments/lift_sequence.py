"""Sequence-form generation for an ordered finite one-switch native game."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import lift_trust as sim
from .lift_exchange import library
from .lift_full_probe import load

DEPTHS = (0, 16, 24, 28)


def tapes(t, origin, bank):
    return np.stack(
        [origin]
        + [np.where((t.depth >= k)[:, None], b, origin) for k in DEPTHS for b in bank]
    )


def design(idx, count):
    # A variable at a shared edge has one common value for every descendant.
    choices = []
    for k, depth in enumerate(DEPTHS):
        for edge in np.unique(idx[:, depth]):
            mask = idx[:, depth] == edge
            for j in range(count):
                choices.append((1 + k * count + j, mask))
    labels = np.array([i for i, _ in choices])
    incidence = np.column_stack([v for _, v in choices]).astype(float)
    return labels, incidence


def leaf_payoffs(job):
    task, l, controls, pairs = job
    # Depth-first traversal merges identical native histories exactly.
    snaps = [sim.root]
    prev = None
    rows = []
    effort = np.zeros(len(controls[0]) + 1)
    R = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]

    def key(pair):
        i, j = pair
        return np.column_stack((controls[i, :, :4], controls[j, :, 4:])).tobytes()

    for i, j in sorted(pairs, key=key):
        commands = np.column_stack((controls[i, :, :4], controls[j, :, 4:]))
        start = (
            0
            if prev is None
            else int(np.flatnonzero(np.r_[np.any(commands != prev, axis=1), True])[0])
        )
        snaps = snaps[: start + 1]
        sim.local.h.restore(snaps[-1])
        for k in range(start, len(commands)):
            u = commands[k]
            y, done, _ = sim.local.env.advance(u[:4], u[4:])
            assert not done
            effort[k + 1] = effort[k] + 0.5 * (u**2 @ R)
            snaps.append(sim.local.h.save())
        costs = effort[-1] + np.array(
            [0.5 * y @ task.Q[q] @ y + y @ task.q[q] + task.c[q] for q in range(2)]
        )
        rows.append((i, j, costs))
        prev = commands
    return l, rows


def solve_matrix(c, M, N, g, h):
    # min_x g'x + max_y (h+C'x)'y with Mx<=1, Ny<=1
    m = c.shape[0]
    res = linprog(
        np.r_[g, np.ones(N.shape[0])],
        A_ub=np.block([[M, np.zeros((M.shape[0], N.shape[0]))], [c.T, -N.T]]),
        b_ub=np.r_[np.ones(M.shape[0]), -h],
        bounds=(0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-10,
            "dual_feasibility_tolerance": 1e-10,
        },
    )
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x[:m], -res.ineqlin.marginals[M.shape[0] :]


def distribution(labels, M, x, count):
    result = np.zeros((M.shape[0], count))
    np.add.at(result.T, labels, (M * x).T)
    result[:, 0] = 1 - result.sum(1)
    assert result.min() > -1e-8
    return result


def best(g, M):
    sol = linprog(
        g,
        A_ub=M,
        b_ub=np.ones(len(M)),
        method="highs",
        options={"dual_feasibility_tolerance": 1e-10},
    )
    assert sol.success
    return sol.fun, sol.x


def game(cost, labels, M, xset, yset):
    # cost already includes the probability of the leaf.
    i, j = np.array(sorted(xset), int), np.array(sorted(yset), int)
    g = ((cost[:, :, 0][:, labels] - cost[:, 0, 0, None]) * M).sum(0)
    h = ((cost[:, 0, :][:, labels] - cost[:, 0, 0, None]) * M).sum(0)
    X, Y = M[:, i], M[:, j]
    cross = np.zeros((len(i), len(j)))
    for l in range(len(M)):
        p, q = labels[i], labels[j]
        C = cost[l]
        mixed = C[np.ix_(p, q)] - C[p, 0, None] - C[0, q] + C[0, 0]
        cross += np.where(np.outer(X[l], Y[l]) > 0, mixed, 0)
    assert np.isfinite(cross).all()
    u, v = solve_matrix(cross, X, Y, g[i], h[j])
    x = distribution(labels[i], X, u, cost.shape[1])
    y = distribution(labels[j], Y, v, cost.shape[2])
    return x, y


def oracle(cost, labels, M, x, y):
    one = np.einsum("lij,lj->li", np.nan_to_num(cost), y)
    two = np.einsum("lij,li->lj", np.nan_to_num(cost), x)
    assert np.isfinite(
        cost[
            np.broadcast_to(
                (x[:, :, None] > 1e-12) | (y[:, None, :] > 1e-12), cost.shape
            )
        ]
    ).all()
    g = ((one[:, labels] - one[:, 0, None]) * M).sum(0)
    h = ((two[:, labels] - two[:, 0, None]) * M).sum(0)
    low, p = best(g, M)
    high, q = best(-h, M)
    value = float((x * one).sum())
    return (
        value,
        float(value - one[:, 0].sum() - low),
        float(two[:, 0].sum() - high - value),
        p,
        q,
    )


def run(folder):
    task, t, *_ = load()
    with np.load(folder / "pose-8-cut.npz") as d:
        a = d["a"]
    bank = library(folder, t, a)
    controls = tapes(t, a, bank)
    return generate(folder, task, t, controls, 940001)


def generate(folder, task, t, controls, sid, workers=7):
    folder.mkdir(exist_ok=True, parents=True)
    if (
        controls.shape[1:] != (t.n, 8)
        or len(controls) % 4 != 1
        or not np.isfinite(controls).all()
        or abs(controls).max() > 1
    ):
        raise ValueError("Expected bounded continuation controls")
    count = (len(controls) - 1) // 4
    for i, k in enumerate(DEPTHS):
        ids = t.depth < k
        if not (
            controls[1 + i * count : 1 + (i + 1) * count, ids] == controls[0, ids]
        ).all():
            raise ValueError("Continuation changed a preceding action")
    labels, M = design(t.idx, count)
    L, T = len(t.idx), len(controls)
    cache = folder / "seq-cost.npz"
    raw = np.full((L, T, T, 2), np.nan)
    if cache.exists():
        with np.load(cache) as d:
            np.testing.assert_array_equal(d["controls"], controls)
            if int(d["sid"]) != sid:
                raise ValueError("Different scenario in payoff cache")
            np.testing.assert_array_equal(d["idx"], t.idx)
            raw = d["raw"]
    mask = np.zeros((L, T, T), bool)
    mask[:, 0, :] = mask[:, :, 0] = True

    def fill(pool):
        jobs = []
        for l, path in enumerate(t.idx):
            pairs = np.argwhere(mask[l] & np.isnan(raw[l, :, :, 0]))
            if len(pairs):
                jobs.append((task, l, controls[:, path], pairs))
        print("new leaf pairs", sum(len(a[-1]) for a in jobs), flush=True)
        for l, rows in pool.map(leaf_payoffs, jobs):
            for i, j, cost in rows:
                raw[l, i, j] = cost
            temp = folder / "seq-tmp.npz"
            np.savez_compressed(temp, controls=controls, raw=raw, sid=sid, idx=t.idx)
            temp.replace(cache)
        return np.einsum("lijk,lk->lij", raw, t.mass[t.idx[:, -1]])

    history = []
    active = [set(), set()]
    with ProcessPoolExecutor(
        workers, initializer=sim.initialize, initargs=(sid,)
    ) as pool:
        for iteration in range(40):
            cost = fill(pool)
            if not iteration:
                x = y = np.eye(T)[np.zeros(L, dtype=int)]
            else:
                x, y = game(cost, labels, M, *active)
            value, g1, g2, p, q = oracle(cost, labels, M, x, y)
            row = {
                "iteration": iteration,
                "value": value,
                "gains": [g1, g2],
                "variables": [len(s) for s in active],
                "fractional": [
                    int(np.sum((v > 1e-8) & (v < 1 - 1e-8))) for v in (x, y)
                ],
            }
            print(json.dumps(row), flush=True)
            history.append(row)
            (folder / "seq.json").write_text(
                json.dumps(history, indent=2, allow_nan=False) + "\n"
            )
            np.savez(folder / "seq-solution.npz", x=x, y=y)
            if abs(g1) + abs(g2) < 1e-9:
                return raw, x, y
            for side, br in enumerate((p, q)):
                active[side].update(np.flatnonzero(br > 1e-9))
                for var in active[side]:
                    if side == 0:
                        mask[M[:, var] > 0, labels[var], :] = True
                    else:
                        mask[M[:, var] > 0, :, labels[var]] = True

    raise ArithmeticError("No equilibrium within the generation limit")


if __name__ == "__main__":
    run(Path("runs/ilqr"))
