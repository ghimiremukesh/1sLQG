"""Rational checks of both observation rules in the 30-move flight approach."""

import argparse
from fractions import Fraction as F
from math import lcm
from pathlib import Path

import numpy as np

from .lq_private import INITIAL

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/security"
SCALE = 10**10
H = [(1 - F(13, 20) ** (30 - t)) / 10 for t in range(30)]
X = [F(float(v)) for v in INITIAL["flight-landing"]]
TARGET = [[F(-13, 20), F(1, 2), F(17, 20)], [F(13, 20), F(1, 2), F(17, 20)]]
WEIGHTS = [[1, 20, 1], [20, 1, 1]]
R, S = F(9, 1000), F(3, 100)


def construct():
    """Prepare the two physical observation tests using a shifted slot."""
    from oslqg_bench.lq.causal import newton_policy
    from oslqg_bench.lq.security import SequenceGame

    from .fit_security import problem

    game, x, p = problem("flight-landing")
    s = SequenceGame.condense(game, x)
    ids = np.r_[np.flatnonzero(np.arange(180) % 3 != 2), 180]
    block = s.matrix[:, ids][:, :, ids]
    M = np.zeros((2, 187, 187))
    slots = np.arange(62, 186).reshape(-1, 4)
    for it, w in [(slots[1:, 2:], 5 / 6), (slots[:-1, :2], 1 / 6)]:
        indices = np.r_[0:60, it.ravel(), 186]
        M[:, indices[:, None], indices] += block * w
    M[:, 60, 60] = M[:, 61, 61] = 1
    for i in [*slots[0, 2:], *slots[-1, :2]]:
        M[:, i, i] = -1
    seq = SequenceGame(M, 31, 2, 4)
    policy = newton_policy(seq, p)
    return pack(policy.gain, policy.offset)


def pack(gain, bias):
    L = np.concatenate([gain[:, :, :30].reshape(31, 4, 60), bias[:, :, None]], -1)
    return np.rint(np.stack([L[1:, 2:], L[:-1, :2]]) * SCALE).astype(np.int64)


def vertical():
    # The altitude target and both altitude weights are public.
    E = sum(h * h for h in H)
    return (X[2] - TARGET[0][2]) ** 2 * R / (R + E) - (X[8] - TARGET[0][2]) ** 2 * S / (
        S + E
    )


def tracking(kind, player, M):
    """Exact integer coefficient matrix and common denominator."""
    scale = lcm(*(h.denominator for h in H), *(v.denominator for v in X), 20)
    h = np.array([int(v * scale) for v in H], dtype=object)
    V = M.astype(object)
    U = V.reshape(-1, 61)
    A = (9 if not player else 30) * scale**2 * (U.T @ U)
    for k in range(2):
        r = h @ V[:, k]
        r[-1] += int(scale * (X[6 * player + k] - TARGET[kind][k])) * SCALE
        A += 1000 * WEIGHTS[kind][k] * np.outer(r, r)
    return A, 1000 * (scale * SCALE) ** 2


def floor_quadratic(A, den):
    """Propose a lower endpoint in double precision, certify by integer congruence."""
    q = np.asarray(A / den, dtype=float)
    x = np.r_[np.linalg.solve(q[:-1, :-1], -q[:-1, -1]), 1.0]
    floor = F(int(np.floor((x @ q @ x) * 10**8)) - 1, 10**8)
    D = A * floor.denominator
    D[-1, -1] -= den * floor.numerator
    L = np.linalg.cholesky(np.asarray(D / (den * floor.denominator), dtype=float))
    T = np.rint(np.linalg.inv(L.T) * 10**9).astype(np.int64).astype(object)
    C = T.T @ D @ T
    if not (np.array_equal(C, C.T) and (2 * C.diagonal() > np.abs(C).sum(1)).all()):
        raise ArithmeticError("Positive definiteness not certified")
    return floor


def guarantee(pair):
    if pair.shape != (2, 30, 2, 61) or pair.dtype != np.int64:
        raise ValueError("Expected integer maps of the two horizontal axes")
    for j in range(2):
        for t in range(30):
            if pair[j, t, :, 2 * (t + 1 - j) : 60].any():
                raise ValueError("Invalid observation timing")
    U = np.eye(61, dtype=np.int64)[:60].reshape(30, 2, 61) * SCALE
    minima = []
    for i in range(2):
        A, d = tracking(i, 0, U)
        E, _ = tracking(i, 1, pair[0])
        S0, _ = tracking(i, 1, pair[1])
        minima.append(floor_quadratic(6 * A - 5 * E - S0, d) + 6 * vertical())
    return sum(minima) / 2


def primal_floor():
    V = np.load(ROOT / "flight-primal.npy", allow_pickle=False)
    ids = np.flatnonzero(np.arange(90) % 3 != 2)
    A = V[ids][:, np.r_[ids, 90]].reshape(30, 2, 61)
    E = np.rint(A * SCALE).astype(np.int64)
    for t in range(30):
        if E[t, :, 2 * (t + 1) : 60].any():
            raise ValueError("Future command in primal witness")
    U = np.eye(61, dtype=np.int64)[:60].reshape(30, 2, 61) * SCALE
    costs = []
    for i in range(2):
        P, d = tracking(i, 0, U)
        Q, _ = tracking(i, 1, E)
        costs.append(floor_quadratic(P - Q, d) + vertical())
    return sum(costs) / 2


def feasible():
    """Upper bound via exact optimization against a feasible four-path P1."""
    saved = np.load(ROOT / "flight-landing.npz")
    paths = np.rint(saved["plans"][:, :, :2] * SCALE).astype(np.int64)
    masses = np.rint(saved["mass"] * SCALE).astype(np.int64)
    types = saved["types"]
    for i in (0, 1):
        if masses[types == i].sum() != SCALE // 2:
            raise ValueError("Prior mismatch")
    if (masses < 0).any() or not np.array_equal(types, [0, 0, 1, 1]):
        raise ValueError("Invalid path masses")
    p = [F(int(m), SCALE) for m in masses]
    value = vertical()
    for a in range(2):
        terms = []
        for j, i in enumerate(types):
            u = [F(int(v), SCALE) for v in paths[j, :, a]]
            w = WEIGHTS[i][a]
            target = TARGET[i][a]
            value += p[j] * (
                R * sum(v * v for v in u)
                + w
                * (X[a] + sum(h * v for h, v in zip(H, u, strict=True)) - target) ** 2
            )
            terms.append((p[j] * w, p[j] * w * target, p[j] * w * target**2))

        def cost(t, group, terms=terms):
            if t == 30:
                return [sum(terms[j][b] for j in group) for b in range(3)]
            subsets = {}
            for j in group:
                subsets.setdefault(tuple(paths[j, t]), []).append(j)
            children = [cost(t + 1, v) for v in subsets.values()]
            P, q, c = map(sum, zip(*children, strict=True))
            d = S * sum(p[j] for j in group)
            inv = H[t] ** 2 / (d + H[t] ** 2 * P)
            return P - P * P * inv, q - P * q * inv, c - q * q * inv

        P, q, c = cost(0, range(len(types)))
        value -= (P * X[6 + a] - 2 * q) * X[6 + a] + c
    return value


def check():
    lower = guarantee(np.load(ROOT / "flight-timing.npy", allow_pickle=False))
    upper = feasible()
    threshold = F(-30255, 100000)
    gap = lower - 5 * threshold - upper
    if gap <= F(11, 1000):
        raise ArithmeticError("Timing gap not certified")
    return list(map(float, (lower, upper, gap, primal_floor())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construct", type=Path)
    args = parser.parse_args()
    if args.construct:
        np.save(args.construct, construct())
    else:
        print(check())
