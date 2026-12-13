"""Local exact checks for two finite simultaneous games. Run with Python and SymPy."""

import sympy as sp

Q = sp.Rational


def coupled():
    # Three-stage example of certified_lq_demo.py. Controls have no hard bounds.
    prior = sp.Matrix([Q(9, 20), Q(11, 20)])
    r = [Q(13, 10), Q(17, 10)]
    s = [Q(5, 2), Q(3)]
    target = sp.Matrix([-1, 1])
    A = Q(11, 10)
    free = A**3 * Q(3, 10)
    a = sp.Matrix([A**2, A, 1]) / 4
    b = sp.Matrix([A**2, A, 1]) * Q(3, 20)
    # P1 fixes one path per type. Relax P2 by revealing the type AFTER step 0.
    # Stationarity gives u_i = -2 a e_i/r_i and v_ik = 2 b_k e_i/s_i for k>0.
    # P2's opening move is common. Solve for the two terminal errors.
    sbar = prior.dot(sp.Matrix(s))
    M = (
        sp.diag(
            *[
                1 + 2 * a.dot(a) / r[i] - 2 * b[1:, :].dot(b[1:, :]) / s[i]
                for i in range(2)
            ]
        )
        - 2 * b[0] ** 2 / sbar * sp.ones(2, 1) * prior.T
    )
    e = M.inv() * (free * sp.ones(2, 1) - target)
    u = [-2 * a * e[i] / r[i] for i in range(2)]
    v = [2 * b * e[i] / s[i] for i in range(2)]
    for vi in v:
        vi[0] = 2 * b[0] * prior.dot(e) / sbar

    # Extend the two realized response paths to ALL possible P1 histories.
    L = sp.zeros(3, 3)
    L[:, 0] = (v[1] - v[0]) / (u[1][0] - u[0][0])
    d = v[0] - L * u[0]
    assert all(L[j, k] == 0 for j in range(3) for k in range(j, 3))

    # Check both global best responses directly in the original dynamics.
    def payoff(i, U, V):
        x = Q(3, 10)
        for uk, vk in zip(U, V, strict=True):
            x = A * x + uk / 4 + 3 * vk / 20
        return (x - target[i]) ** 2 + (r[i] * U.dot(U) - s[i] * V.dot(V)) / 2

    def verify_minimum(expr, y, optimum):
        H = sp.hessian(expr, y)
        assert all(H[:k, :k].det() > 0 for k in range(1, len(y) + 1))
        vals = dict(zip(y, optimum, strict=True))
        assert all(expr.diff(var).subs(vals) == 0 for var in y)
        return expr.subs(vals)

    # Any P1 deviation yields a realized U, including deviations with feedback.
    U = sp.Matrix(sp.symbols("u0:3"))
    sigma = sp.Matrix(
        [verify_minimum(payoff(i, U, d + L * U), U, u[i]) for i in range(2)]
    )
    # P2 can choose one opening move and any type-dependent continuation.
    # Against fixed open-loop P1, randomization only averages such payoffs.
    z = sp.Matrix(sp.symbols("z0:5"))
    paths = [sp.Matrix([z[0], z[1], z[2]]), sp.Matrix([z[0], z[3], z[4]])]
    rewards = sp.Matrix([payoff(i, u[i], paths[i]) for i in range(2)])
    optimum = [v[0][0], *v[0][1:], *v[1][1:]]
    upper = -verify_minimum(-prior.dot(rewards), z, optimum)
    assert upper == prior.dot(sigma)
    assert sigma == rewards.subs(dict(zip(z, optimum, strict=True)))
    return {
        "P1": u,
        "P2_offset": d,
        "P2_first_control_gain": L[:, 0],
        "security": sigma,
        "dual_difference": sigma[0] - sigma[1],
        "value": upper,
    }


def hexner():
    # Balanced vertical game from ICML Appendix D, with effort r_j*tau (no half).
    K, step = 10, Q(1, 10)
    b = [(K - k - Q(1, 2)) * step**2 for k in range(K)]

    def coeff(r):
        penalty = r * step
        tail = [penalty + sum(t * t for t in b[k:]) for k in range(K + 1)]
        D = [penalty / t for t in tail]
        weights = [D[k + 1] - D[k] for k in range(K)]
        gain = [t / c for t, c in zip(b, tail[:-1], strict=True)]
        z, a, theta = sp.symbols("z a theta")
        for k in range(K):
            # Completing the square in physical acceleration.
            lhs = (
                D[k + 1] * (z + b[k] * a - theta) ** 2
                + penalty * a**2
                - D[k] * (z - theta) ** 2
            )
            rhs = weights[k] * (z + a / gain[k] - theta) ** 2
            assert sp.expand(lhs - rhs) == 0
            assert 0 < b[k] * gain[k] < 1
        return D, weights, gain

    D1, A, g1 = coeff(Q(1, 40))
    D2, B, g2 = coeff(Q(1, 10))
    ratio = [A[k] / B[k + 1] for k in range(K - 1)]
    reveal = next(k for k, c in enumerate(ratio) if c >= 1)
    assert reveal == 5 and all(c >= 1 for c in ratio[reveal:])
    # Sufficient bounds for P2 on all histories, and for P1 on the reveal path.
    assert 2 * max(g2) < 14 and max(g1) < 14
    # Each paired term A_k(s-theta)^2 - B_{k+1}(c*s-theta)^2
    # is convex with its minimum at s=0 before revelation, s=theta afterward.
    s = sp.Symbol("signal")
    for theta in (-1, 1):
        for k, c in enumerate(ratio):
            pair = A[k] * (s - theta) ** 2 - B[k + 1] * (min(1, c) * s - theta) ** 2
            assert pair.diff(s, 2) >= 0
            assert pair.diff(s).subs(s, 0 if k < reveal else theta) == 0
    return {
        "reveal": reveal,
        "ratio": sp.Matrix([min(1, c) for c in ratio]),
        "value": D1[reveal] - D2[reveal + 1],
        "dual_difference": 0,
    }


if __name__ == "__main__":
    for example in (coupled, hexner):
        print(example.__name__)
        for label, result in example().items():
            print(
                label,
                result,
                "≈",
                sp.N(result, 12)
                if not isinstance(result, list)
                else [sp.N(x, 12) for x in result],
            )
