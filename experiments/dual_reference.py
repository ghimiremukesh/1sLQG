"""Small lower-game pricing oracles. Type order is (-1,+1).

These callbacks specify Schur-reduced tests, never a P2 action or weight.
"""

import numpy as np

from oslqg_bench.lq.dual_exchange import initialize
from oslqg_bench.lq.dual_quadratic import BinaryPricing


def tracking(a, b, next_balanced):
    # H = min_s E[a(s-theta)^2-b(v-theta)^2] + L_next(m).
    # For this family L_next(m)=L_next(0)*(1-m**2) by induction.
    c = np.zeros((1, 1, 3, 3))
    c[0, 0, 0, [0, 2]] = [a - b + next_balanced, -a - next_balanced]
    c[0, 0, 1, 1] = 2 * b
    c[0, 0, 2, 0] = -b
    return BinaryPricing(c)


def hexner():
    h = (19 - 2 * np.arange(10)) / 200.0
    rho = np.array([1.0 / 400, 1.0 / 100])[:, None]
    D = rho / (rho + np.r_[np.cumsum((h * h)[::-1])[::-1], 0.0])
    weights = np.diff(D)
    stages = []
    future = 0.0
    for a, b in weights.T[::-1]:
        oracle = tracking(a, b, future)
        stages.append(oracle)
        future = initialize(oracle, [0.5, 0.5]).lower
    return stages[::-1], weights, D


def four_move():
    last = tracking(0.0, 1.0, 0.0)
    future = initialize(last, [0.5, 0.5]).lower

    def second(a):
        # min_u E[(u-theta*a)^2] = a^2(1-m^2).
        c = np.zeros((1, 1, 3, 3))
        c[0, 0, 0, [0, 2]] = [1.0, -1.0]
        c[0, 0, 0] *= a * a + future
        c[0, 0, 2, 0] = -1.0
        return BinaryPricing(c)

    # Convex envelope in m of (v^2+future)(1-m^2) changes
    # formula when v^2+future changes sign.
    cut = np.sqrt(-future)
    c = np.zeros((3, 1, 3, 3))
    c[:, 0, 1, 1] = 1.0
    c[:, 0, 2, 0] = -0.5
    c[1, 0, 0, [0, 2]] = [future, -future]
    c[1, 0, 2, [0, 2]] += [1.0, -1.0]
    first = BinaryPricing(c, actions=(-cut, cut))
    # The price is affine on each half of the prior interval.
    # Recover the pieces from actual columns at the endpoints and center.
    values = np.array([initialize(first, [1 - p, p]).lower for p in (0.0, 0.5, 1.0)])
    c = np.zeros((1, 2, 3, 3))
    c[0, :, 0, 0] = values[1]
    c[0, :, 0, 1] = np.diff(values)
    c[0, :, 0, 2] = -1.0
    c[0, :, 2, 0] = -1.0
    root = BinaryPricing(c, means=(0.0,))
    return root, first, second, last


def homing_controls(initial, u, effort):
    """Execute the dual strategy using only completed controls in the ten-move game."""
    from oslqg_bench.lq.dual_exchange import solve

    stages, (a, b), _ = hexner()
    u = np.asarray(u, float)
    effort = np.asarray(effort, float)
    state = np.asarray(initial, float).reshape(2, 4)
    if (
        u.shape != (10, 2)
        or not np.array_equal(effort, [[0.05, 0.025], [0.05, 0.1]])
        or state[:, 1::2].any()
    ):
        raise ValueError("Expected the standard ten-move centered benchmark")
    h = (19 - 2 * np.arange(10)) / 200.0
    z = initialize(stages[0], [0.5, 0.5]).targets[0]
    projection = state[:, :2] + state[:, 2:]
    v = np.empty_like(u)
    for k, price in enumerate(stages):
        r = solve(price, z, tol=1e-9, vertices=True)
        if len(r.actions) != 1:
            raise ArithmeticError("Expected a single verified Hexner announcement")
        gain = h[k] / (effort * 0.1 + h[k:] @ h[k:])
        v[k] = gain[1] * (np.array([0.0, r.actions[0, 0]]) - projection[1])
        # The informed command is observed only after v[k] is fixed.
        s = projection[0, 1] + u[k, 1] / gain[0, 1]
        theta = np.array([-1.0, 1.0])
        z = r.advance(
            0, a[k] * (s - theta) ** 2 - b[k] * (r.actions[0, 0] - theta) ** 2
        )
        projection += h[k] * np.stack([u[k], v[k]])
    return v
