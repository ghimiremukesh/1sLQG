"""Verify simultaneous ten-move landing strategies using rational arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from oslqg_bench.lq.security import HistoryPolicy

from .landing_certificate import DEFAULT, eliminate, reduced_cost, tracking

PAIR = DEFAULT.with_name("landing-pair.json")
SCALE = 10**12


def read(path=PAIR):
    raw = json.loads(Path(path).read_text())

    def array(name, shape):
        a = np.asarray(raw[name], dtype=object)
        if a.shape != shape or any(type(x) is not int for x in a.flat):
            raise ValueError(f"Invalid {name}")
        return sp.Matrix(a.tolist()) / SCALE

    mass = array("mass", (4, 1))
    if any(x <= 0 for x in mass) or any(
        mass[i] + mass[i + 2] != sp.S.Half for i in range(2)
    ):
        raise ValueError("Invalid type probabilities")
    paths = array("plans", (4, 30))
    n = len(raw["knots"])
    knots = list(array("knots", (n, 1)))
    if not n or sorted(set(knots)) != knots:
        raise ValueError("Unordered thresholds")
    stacked = array("laws", ((n + 1) * 30, 31))
    laws = [stacked[t : t + 30, :] for t in range(0, stacked.rows, 30)]
    for L in laws:
        if L[:3, :] != laws[0][:3, :]:
            raise ValueError("Different openings")
        for t in range(10):
            if any(L[3 * t : 3 * t + 3, 1 + 3 * t :]):
                raise ValueError("Noncausal coefficient")
    return mass, paths, knots, laws


class LandingPair:
    """Sample a P1 path by type and act as P2 from completed controls."""

    def __init__(self, path=PAIR):
        mass, paths, knots, laws = read(path)
        self.mass = np.array(mass, dtype=float).ravel()
        self.paths = np.array(paths, dtype=float).reshape(4, 10, 3)
        self.knots = np.array(knots, dtype=float)
        self.pieces = []
        for L in laws:
            m = np.array(L, dtype=float)
            self.pieces.append(
                HistoryPolicy(m[:, 0].reshape(10, 3), m[:, 1:].reshape(10, 3, 10, 3))
            )

    def sample(self, kind, rng):
        if kind not in (0, 1):
            raise ValueError("Unknown type")
        return self.paths[
            kind if rng.random() < 2 * self.mass[kind] else kind + 2
        ].copy()

    def action(self, history):
        h = (
            int(np.searchsorted(self.knots, history[0][0], side="left"))
            if len(history)
            else 0
        )
        return self.pieces[h].action(history)


def upper(mass, paths, *, observe_current=False):
    """Use actual histories. Only the ordered diagnostic observes the current action."""
    lead = int(observe_current)
    nodes = {}
    rows = [
        [nodes.setdefault(tuple(paths[j, : 3 * (t + lead)]), len(nodes)) for t in range(10)]
        for j in range(4)
    ]
    n = len(nodes)
    bound = 0
    for axis in range(3):
        M = sp.zeros(n + 1)
        for j in range(4):
            u = sp.Matrix([paths[j, 3 * t + axis] for t in range(10)] + [1])
            X = sp.eye(n + 1).extract([*rows[j], n], range(n + 1))
            M += mass[j] * (X.T * tracking(j % 2, 1, axis) * X)
            bound += mass[j] * (u.T * tracking(j % 2, 0, axis) * u)[0]
        bound -= eliminate(M, n)[0, 0]
    return bound


def infimum(S, lo, hi):
    """Minimize on the interval closure, allowing negative scalar curvature."""
    a, b, c = S[0, 0], S[0, 1], S[1, 1]
    candidates = [x for x in (lo, hi) if x is not None]
    if a > 0:
        x = -b / a
        if (lo is None or x >= lo) and (hi is None or x <= hi):
            candidates.append(x)
    elif lo is None or hi is None:
        raise ArithmeticError("Expected strictly convex tails")
    return min(a * x * x + 2 * b * x + c for x in candidates)


def ordered_floor(path=PAIR.with_name("landing-primal-bound.json")):
    """Lower bound when P2 observes the current acceleration, never in simultaneous play."""
    raw = json.loads(Path(path).read_text())
    if raw.get("primal_only") is not True:
        raise ValueError("Expected current-action information")
    edges = raw["thresholds"]
    if any(type(a) is not int for a in edges) or sorted(set(edges)) != edges:
        raise ValueError("Thresholds must be increasing integer numerators")
    L = np.array(raw["matrices"], dtype=object)
    if L.shape != (len(edges) + 1, 30, 31) or any(type(a) is not int for a in L.flat):
        raise ValueError("Invalid matrices")
    for t in range(10):
        if L[:, 3 * t : 3 * t + 3, 1 + 3 * (t + 1) :].any():
            raise ValueError("Future P1 control in bound")
    cuts = [None, *(sp.Rational(t, SCALE) for t in edges), None]
    laws = [sp.Matrix(M.tolist()) / SCALE for M in L]
    costs = [
        min(infimum(reduced_cost(i, policy), cuts[j], cuts[j + 1])
            for j, policy in enumerate(laws))
        for i in range(2)
    ]
    return sum(costs) / 2


def verify(path=PAIR):
    mass, paths, knots, laws = read(path)
    B = upper(mass, paths)
    bounds = [None, *knots, None]
    sigma = [
        min(
            infimum(reduced_cost(i, L), bounds[h], bounds[h + 1])
            for h, L in enumerate(laws)
        )
        for i in range(2)
    ]
    lower = sum(sigma) / 2
    if not 0 <= B - lower < sp.Rational(1, 10**8):
        raise ArithmeticError(f"Gap {float(B - lower)} outside claimed range")
    return {
        "pieces": len(laws),
        "upper": float(B),
        "lower": float(lower),
        "security": list(map(float, sigma)),
        "gap": float(B - lower),
        "exploitability": float((B - lower) / 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, default=PAIR)
    print(json.dumps(verify(parser.parse_args().certificate), indent=2))
