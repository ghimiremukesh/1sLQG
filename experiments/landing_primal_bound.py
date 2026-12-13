"""Certify a lower bound on P1's training objective in nominal landing.

P2 can see the current P1 control in the primal game. This witness is
inadmissible under simultaneous and lower timing. It is used only to bound
the remaining error of P1 on the objective it actually trained against.
"""

import argparse
import json

import numpy as np
import sympy as sp

from .fit_landing_switch import fit
from .fit_security import SequenceGame, problem
from .landing_certificate import reduced_cost
from .landing_pair import PAIR, SCALE, infimum
from .landing_timing import primal_example

CERT = PAIR.with_name("landing-primal-bound.json")


def construct():
    game, x, p = problem("landing")
    cuts = (9, 10.5, 10.8)
    L = fit(
        SequenceGame.condense(game, x), p, knots=cuts, stages=10, observe_current=True
    )
    return {
        "primal_only": True,
        "thresholds": [round(t * SCALE) for t in cuts],
        "matrices": np.rint(L * SCALE).astype(np.int64).tolist(),
    }


def read(raw):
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
    return [None, *(sp.Rational(t, SCALE) for t in edges), None], [
        sp.Matrix(M.tolist()) / SCALE for M in L
    ]


def verify(raw=None):
    edges, laws = read(json.loads(CERT.read_text()) if raw is None else raw)
    minima = [
        min(
            infimum(reduced_cost(i, L), edges[k], edges[k + 1])
            for k, L in enumerate(laws)
        )
        for i in range(2)
    ]
    lower = sum(minima) / 2
    upper = primal_example()
    if not sp.Rational(151868, 10**6) < lower <= upper < sp.Rational(151886, 10**6):
        raise ArithmeticError("Invalid primal bracket")
    return {
        "typewise": list(map(float, minima)),
        "lower": float(lower),
        "upper": float(upper),
        "width": float(upper - lower),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construct", action="store_true")
    if parser.parse_args().construct:
        raw = construct()
        print(json.dumps(verify(raw), indent=2))
        CERT.write_text(json.dumps(raw, separators=(",", ":")) + "\n")
    else:
        print(json.dumps(verify(), indent=2))
