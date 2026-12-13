"""A numerical lower bound on the primal objective at the flight approach start.

The test response may see the current u. It cannot be used as P2 for
simultaneous evaluation. Recompute the security in physical coordinates.
"""

import argparse
from pathlib import Path

import numpy as np

from oslqg_bench.lq.causal import newton_policy
from oslqg_bench.lq.security import SequenceGame

from .fit_security import problem

CERT = (
    Path(__file__).resolve().parents[1]
    / "results/simultaneous/security/flight-primal.npy"
)


def construct():
    game, x, p = problem("flight-landing")
    s = SequenceGame.condense(game, x)
    # Slot t+1 holds v_t, allowing dependence on u_t with a strict
    # lower-triangular fitter. The unused slots have unit curvature.
    n = 90
    ids = np.r_[0:n, n + 6 : 2 * n + 6, 2 * n + 6]
    H = np.zeros((2, 187, 187))
    H[:, ids[:, None], ids] = s.matrix
    H[:, n : n + 3, n : n + 3] = np.eye(3)
    H[:, n + 3 : n + 6, n + 3 : n + 6] = -np.eye(3)
    seq = SequenceGame(H, 31, 3, 3)
    best = -np.inf
    matrix = None

    def accept(policy):
        nonlocal best, matrix
        V = np.c_[policy.gain[1:, :, :30].reshape(n, n), policy.offset[1:].ravel()]
        lower = p @ s._responses(V)[0]
        if lower > best:
            best = lower
            matrix = V

    newton_policy(seq, p, active=[0, 1], callback=accept)
    return matrix


def verify(V=None):
    if V is None:
        V = np.load(CERT, allow_pickle=False)
    if (
        V.shape != (90, 91)
        or not np.isfinite(V).all()
        or V[:, :90][np.arange(90)[:, None] // 3 < np.arange(90) // 3].any()
    ):
        raise ValueError("Invalid timing or matrix")
    g, x, p = problem("flight-landing")
    # Directly propagate the state and controls as affine maps of [U,1].
    X = np.zeros((len(x), 91))
    X[:, -1] = x
    H = np.zeros((2, 91, 91))
    for u, v in zip(
        np.eye(91)[:90].reshape(30, 3, 91), V.reshape(30, 3, 91), strict=True
    ):
        H += g.cfg.tau * (u.T @ g.R @ u - v.T @ g.S @ v)
        X = g.A @ X + g.B1 @ u + g.B2 @ v
    H += X.T @ g.Q @ X
    H[:, -1] += g.q @ X
    H[:, :, -1] += g.q @ X
    H[:, -1, -1] += 2 * g.c
    H = (H + H.swapaxes(1, 2)) / 2
    np.linalg.cholesky(H[:, :90, :90])
    Y = np.column_stack(
        [np.linalg.solve(H[:, :90, :90], -H[:, :90, 90:]).squeeze(-1), np.ones(2)]
    )
    sigma = np.einsum("bi,bij,bj->b", Y, H, Y) / 2
    np.testing.assert_allclose(
        sigma, SequenceGame.condense(g, x)._responses(V)[0], atol=1e-10, rtol=0
    )
    return float(p @ sigma)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construct", type=Path)
    args = parser.parse_args()
    if args.construct:
        witness = construct()
        print(verify(witness))
        np.save(args.construct, witness)
    else:
        print(verify())
