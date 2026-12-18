"""Exact check of the cost of concealing a site until full disclosure.

The disclosure time may be randomized and depend on public play. For the
lower bound we follow a fixed, strictly causal affine law until the first
revealing action. Knowing P1's policy, P2 can then track the known site.
For the upper bound P1 randomizes between disclosing on moves 7 and 8.

In the ordered primal game P2 can respond to a new disclosure immediately.
A much simpler fixed horizontal plan certifies that immediate disclosure
minimizes the cost among all strategies in the same class.

No SDP solver is needed. The supplied rational coefficients are witnesses,
and all eliminations below use exact arithmetic with positive pivot checks.
"""

import json
from pathlib import Path

import sympy as sp

from .landing_certificate import eliminate, tracking

CERT = (
    Path(__file__).resolve().parents[1]
    / "results/simultaneous/security/landing-disclosure.json"
)
K = 10


def read_rule(path=CERT):
    """Rows contain an intercept followed by gains on completed actions."""
    data = json.loads(Path(path).read_text())
    if data["scale"] != 10**7:
        raise ValueError("Unexpected coefficient scale")
    pair = []
    for axis in ("x", "y"):
        rows = data[axis]
        if len(rows) != K or any(
            len(row) != k + 1 or any(type(n) is not int for n in row)
            for k, row in enumerate(rows)
        ):
            raise ValueError("Expected strictly causal integer coefficients")
        pair.append(
            sp.Matrix([row + [0] * (K - len(row)) for row in rows]) / data["scale"]
        )
    return pair


def prefix_cost(player, axis, shared):
    """Minimize expected tracking over both suffixes. Return a quadratic in (prefix,1)."""
    tail = K - shared
    n = 2 * tail + shared
    H = sp.zeros(n + 1)
    for i in range(2):
        cols = [*range(2 * tail, n), *range(i * tail, (i + 1) * tail), n]
        W = sp.eye(n + 1)[cols, :]
        H += W.T * tracking(i, player, axis) * W / 2
    return eliminate(H, 2 * tail)


def floors(rule):
    """Lower bounds conditional on s shared P1 commands, including no disclosure."""
    # Both sites have the same altitude, and neither horizontal law uses u_z.
    base = prefix_cost(0, 2, 0)[0, 0] - prefix_cost(1, 2, 0)[0, 0]
    out = []
    for s in range(K):
        h = s + 1  # At s=9 we relax the last P1 action, even if it never reveals.
        total = base
        for a, L in enumerate(rule):
            if not L[:h, s + 1 :].is_zero_matrix:
                raise ValueError("P2 saw a future action")
            # [v_0,...,v_{h-1},1] = W [u_0,...,u_{s-1},1].
            W = L[:h, [*range(1, s + 1), 0]].col_join(sp.eye(s + 1)[s:, :])
            F = prefix_cost(0, a, s) - W.T * prefix_cost(1, a, h) * W
            total += eliminate(F, s)[0, 0]
        out.append(total)
    return out


def primal_floors():
    """Lower bounds for s=0,...,10 concealed moves in the primal game.

    Before observing the site, P2 follows a fixed plan in each coordinate.
    On the first revealing move it can immediately start its optimal suffix.
    The altitude is known to both players throughout.
    """
    plan = [
        [-51, -11, 3, 12, 19, 26, 31, 25, -2, -51],
        [-4, -18, -24, -27, -29, -30, -24, -4, 42, 116],
    ]
    base = prefix_cost(0, 2, 0)[0, 0] - prefix_cost(1, 2, 0)[0, 0]
    costs = []
    for s in range(K + 1):
        value = base
        for a, fixed in enumerate(plan):
            w = sp.Matrix([*fixed[:s], 10]) / 10
            value += eliminate(prefix_cost(0, a, s), s)[0, 0]
            value -= (w.T * prefix_cost(1, a, s) * w)[0]
        costs.append(value)
    if costs[0] >= min(costs[1:]):
        raise ArithmeticError("The plan fails to certify immediate disclosure")
    return costs


def two_dates(player):
    """Solve each drone's tracking problem on four paths and their shared prefixes."""
    early = sp.Rational(598, 1000)
    shared = 6 + player  # One extra common action for the simultaneous responder.
    # After the common prefix the early pair separates immediately.
    # On the late pair there is one more shared action.
    tail = K - shared
    late = shared + 2 * tail
    n = late + 1 + 2 * (tail - 1)
    maps = []
    for i in range(2):
        a = shared + i * tail
        b = late + 1 + i * (tail - 1)
        for prob, cols in [
            (early, [*range(a, a + tail)]),
            (1 - early, [late, *range(b, b + tail - 1)]),
        ]:
            W = sp.eye(n + 1)[[*range(shared), *cols, n], :]
            maps.append((i, prob / 2, W))
    value = sp.S.Zero
    distances = [sp.S.Zero] * 4
    for axis in range(3):
        H = sp.zeros(n + 1)
        for i, w, W in maps:
            H += w * W.T * tracking(i, player, axis) * W
        value += eliminate(H, n)[0, 0]
        if player == 0:
            u = -H[:n, :n].inv(method="DM") * H[:n, n]
            for j, (a, b) in enumerate(
                [
                    (shared, shared + tail),
                    (shared, late),
                    (shared + tail, late),
                    (late + 1, late + tail),
                ]
            ):
                distances[j] += (u[a] - u[b]) ** 2
    if player == 0 and min(distances) <= sp.Rational(1, 1000) ** 2:
        raise ValueError("The intended signals were not distinguishable")
    return value


def partial_disclosure():
    """Compute the exact costs of a four-path policy under both observation rules.

    P1 picks opening A with probability 4/5 at site 1 and 1/5 at site 2.
    It reveals on move 2 after A and move 8 after B. Only P2's response
    changes when it sees each command one move later.
    """

    def tracking_cost(player, delay):
        # In simultaneous play, P2's first command is shared by all four paths.
        # Each opening then has its own common prefix until the site is known.
        n = delay
        paths = []
        for shared, weights in ((1, (4, 1)), (7, (1, 4))):
            prefix = [*range(delay), *range(n, n + shared)]
            n += shared
            tail = K - len(prefix)
            for site, weight in enumerate(weights):
                cols = [*prefix, *range(n, n + tail)]
                paths.append((site, sp.Rational(weight, 10), cols))
                n += tail
        identity = sp.eye(n + 1)
        value = sp.S.Zero
        for axis in range(3):
            H = sp.zeros(n + 1)
            for site, mass, cols in paths:
                W = identity[[*cols, n], :]
                H += mass * W.T * tracking(site, player, axis) * W
            value += eliminate(H, n)[0, 0]
            if player == 0 and axis == 0:
                u = -H[:n, :n].inv(method="DM") * H[:n, n]
                # Check physical separation on the x-axis at all three splits.
                a1, a2, b1, b2 = [cols for _, _, cols in paths]
                splits = [(a1[0], b1[0]), (a1[1], a2[1]), (b1[7], b2[7])]
                if any(u[j] == u[k] for j, k in splits):
                    raise ValueError("Indistinguishable landing commands")
        return value

    p1 = tracking_cost(0, 0)
    return p1 - tracking_cost(1, 0), p1 - tracking_cost(1, 1)


def verify(path=CERT):
    lower = floors(read_rule(path))
    upper = two_dates(0) - two_dates(1)
    if not (sp.Rational("-0.274173") < min(lower) <= upper < sp.Rational("-0.274172")):
        raise ValueError("Invalid reveal-or-conceal bracket")
    return lower, upper


if __name__ == "__main__":
    print("Primal game, P2 responds on the revealing move")
    primal_bounds = primal_floors()
    for s, cost in enumerate(primal_bounds):
        print(f"{s:2d} shared moves   {float(cost): .10f}")
    print("Simultaneous play, P2 responds one move later")
    lower, upper = verify()
    for s, cost in enumerate(lower):
        print(f"{s:2d} shared moves   {float(cost): .10f}")
    print(f"Lower {float(min(lower)):.10f}   Upper {float(upper):.10f}")
    primal, simultaneous = partial_disclosure()
    if primal >= min(primal_bounds) or simultaneous >= min(lower):
        raise ArithmeticError("Partial disclosure failed to improve on both bounds")
    print("Same partially revealing P1 policy in both games")
    print(f"Primal {float(primal):.10f}   Simultaneous {float(simultaneous):.10f}")
