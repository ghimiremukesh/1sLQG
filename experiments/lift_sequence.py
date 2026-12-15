"""Sequence-form LP and independent response checks for the fixed command library."""

import numpy as np
from scipy.optimize import linprog

DEPTHS = (0, 16, 24, 28)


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
