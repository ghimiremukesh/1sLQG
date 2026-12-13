"""Exact timing obstruction for the nominal ten-move P1 landing trees."""

import argparse
import json

import numpy as np
import sympy as sp

from oslqg_bench.lq.security import SequenceGame

from .drone_landing import DroneLanding
from .landing_certificate import eliminate, tracking
from .landing_pair import PAIR, read, upper

CERT = PAIR.with_name("landing-timing.json")
SCALE = 10**10


def construct():
    """Find two test deviations numerically. Only the exact check is trusted.

    Represent the weighted sum by duplicating V. Slot t contains the
    simultaneous v_t and the current-observation v_{t-1}. The two unused
    endpoints and one padding U have independent unit curvature. This lets
    the existing causal matrix fitter enforce both observation masks.
    No padding enters verification or either physical game.
    """
    g = DroneLanding()
    H = SequenceGame.condense(g, g.default_initial_state().numpy()).matrix
    pair = np.zeros((2, 100, 100))
    slots = np.arange(33, 99).reshape(11, 6)
    for v, weight in [(slots[:-1, :3], 1), (slots[1:, 3:], 4)]:
        indices = np.r_[np.arange(30), v.ravel(), 99]
        pair[:, indices[:, None], indices] += (weight / 5) * H
    for j in range(30, 33):
        pair[:, j, j] = 1
    for j in np.r_[slots[-1, :3], slots[0, 3:]]:
        pair[:, j, j] = -1
    response = SequenceGame(pair, 11, 3, 6).fit(np.array([0.5, 0.5]), maxiter=250).p2
    matrix = np.concatenate(
        [response.offset[..., None], response.gain[:, :, :10].reshape(11, 6, 30)], -1
    )
    return {
        key: np.rint(value.reshape(30, 31) * SCALE).astype(np.int64).tolist()
        for key, value in [
            ("current", matrix[1:, 3:]),
            ("simultaneous", matrix[:-1, :3]),
        ]
    }


def witnesses(raw):
    laws = []
    for name, advance in [("current", 1), ("simultaneous", 0)]:
        data = np.asarray(raw[name], dtype=object)
        if data.shape != (30, 31) or any(type(x) is not int for x in data.flat):
            raise ValueError("Expected an integer numerator for every coefficient")
        for t in range(10):
            if data[3 * t : 3 * t + 3, 1 + 3 * (t + advance) :].any():
                raise ValueError(f"Invalid {name} observation at {t}")
        laws.append(sp.Matrix(data.tolist()) / SCALE)
    return laws


def minimum(kind, laws):
    """Infimum of 4 J_i(U,E(U)) + J_i(U,S(U)) over the SAME U."""
    M = sp.zeros(31)
    for axis in range(3):
        indices = [3 * t + axis for t in range(10)]
        U = sp.eye(31).extract([*indices, 30], range(31))
        M += 5 * U.T * tracking(kind, 0, axis) * U
        for L, weight in zip(laws, [4, 1], strict=True):
            V = L.extract(indices, [*range(1, 31), 0]).col_join(sp.eye(31)[30, :])
            M -= weight * V.T * tracking(kind, 1, axis) * V
    return eliminate(M, 30)[0, 0]


def primal_example():
    """Feasible labeled tree for an upper bound, independent of training.

    Rows are joint path/type masses. The last two paths share their first
    seven controls. The public labels can only help P2 at a collision.
    Both drones track separately, so the value is a difference of minima.
    """
    mass = sp.Matrix([[438, 0], [62, 19], [0, 481]]) / 1000
    rows = [list(range(10)), list(range(10, 20)), [*range(10, 17), 20, 21, 22]]
    selectors = [sp.eye(24).extract(row + [23], range(24)) for row in rows]

    def cost(player, axis):
        M = sp.zeros(24)
        for j, T in enumerate(selectors):
            for i in range(2):
                M += mass[j, i] * T.T * tracking(i, player, axis) * T
        return eliminate(M, 23)[0, 0]

    return sum(cost(0, d) - cost(1, d) for d in range(3))


def verify(raw=None):
    laws = witnesses(json.loads(CERT.read_text()) if raw is None else raw)
    weighted = sum(minimum(i, laws) for i in range(2)) / 2
    primal = primal_example()
    # Uniform encoder penalty: coast after a perturbation on the current edge.
    # Max displacement at the terminal time is .095 per unit acceleration.
    curvature = sp.Rational(25, 10000) + 40 * (
        sp.Rational(95, 1000) ** 2 + sp.Rational(1, 10) ** 2
    )
    allowance = 10 * curvature * sp.Rational(3, 1000) ** 2 / 2
    mass, paths, *_ = read()
    simultaneous = upper(mass, paths)
    threshold = sp.Rational(152, 1000)
    gap = weighted - 4 * threshold - simultaneous
    if not (
        weighted > sp.Rational(2827, 10000)
        and primal + allowance < threshold
        and simultaneous < -sp.Rational(52185, 100000)
        and gap > sp.Rational(1965, 10000)
    ):
        raise ArithmeticError("Timing certificate failed")
    return {
        "weighted_lower": float(weighted),
        "labeled_example": float(primal),
        "encoding_allowance": float(allowance),
        "current_ceiling": float(threshold),
        "simultaneous_upper": float(simultaneous),
        "simultaneous_gap_lower": float(gap),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--construct", action="store_true", help="Regenerate and recheck witnesses"
    )
    if parser.parse_args().construct:
        data = construct()
        print(json.dumps(verify(data), indent=2))
        CERT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    else:
        print(json.dumps(verify(), indent=2))
