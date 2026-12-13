"""Fit and bracket simultaneous security for the remaining full LQ models."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from oslqg_bench.lq.causal import causal_game, newton_policy, physical_policy
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame

from .fit_security import problem, replay


def mixed_paths(seq, p, seed):
    """Optimize P1 disclosure probabilities separately from P2 training.

    For each type, draw a time to leave a common path. P1 may use private
    controls from then on. P2 observes the departure after the move. We
    optimize all departure weights jointly and re-score the actual paths
    independently, without giving any label or departure time to P2.
    """
    k, du, dv = seq.steps, seq.du, seq.dv
    n = k * du
    tables = []
    coeff = []
    for t in range(k + 1):
        # Eliminate private tails. K means that the path stays common.
        shared = np.r_[
            np.arange(t * du),
            n + np.arange(min(t + 1, k) * dv),
            seq.matrix.shape[-1] - 1,
        ]
        tail = np.setdiff1d(np.arange(seq.matrix.shape[-1]), shared)
        M = np.eye(seq.matrix.shape[-1])[shared]
        T = np.repeat((M.T @ M)[None], len(p), axis=0)
        T[:, tail, :] = (
            -np.linalg.solve(
                seq.matrix[:, tail][:, :, tail], seq.matrix[:, tail][:, :, shared]
            )
            @ M
        )
        tables.append(T.transpose(0, 2, 1) @ seq.matrix @ T)
        coeff.append(T)
    H = np.array(tables).swapaxes(0, 1)

    def objective(z, export=False):
        w = softmax(z.reshape(len(p), k + 1), axis=1)
        mass = w * p[:, None]
        D = np.einsum("it,itxy->xy", mass, H)
        y = np.r_[np.linalg.solve(D[:-1, :-1], -D[:-1, -1]), 1.0]
        f = (y @ H @ y) / 2
        if export:
            # Keep a compact feasible candidate. Never reuse the optimized
            # objective as its upper bound after this change.
            w[w < 1e-5] = 0
            w /= w.sum(1, keepdims=True)
            types, times = np.nonzero(w)
            paths = (np.stack(coeff)[times, types] @ y)[:, :n].reshape(-1, k, du)
            return types, p[types] * w[types, times], paths
        return np.sum(mass * f), (mass * (f - (w * f).sum(1)[:, None])).ravel()

    z = np.random.default_rng(seed).normal(size=len(p) * (k + 1))
    result = minimize(
        objective,
        z,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-14, 14)] * len(z),
        options={"ftol": 1e-14, "gtol": 1e-11, "maxiter": 300},
    )
    return objective(result.x, True)


def upper_bound(seq, p, types, mass, plans):
    np.testing.assert_allclose(
        np.bincount(types, weights=mass, minlength=len(p)), p, atol=1e-13, rtol=0
    )
    expanded = SequenceGame(seq.matrix[types], seq.steps, seq.du, seq.dv)
    return expanded.worst_cost(mass, plans)


def affine_ceiling(seq, p, policy, mu):
    """Upper bound on affine P2 security from typewise P1 control moments.

    For any affine policy replace each minimizing P1 sequence by a Gaussian
    with the specified moments. This can only increase the cost. Maximize
    that expectation exactly over all strictly causal affine policies.
    """
    n, m = seq.steps * seq.du, seq.steps * seq.dv
    M = np.c_[policy.gain.reshape(m, n), policy.offset.ravel()]
    sigma, y, dv, curvature = seq._responses(M)
    mask = np.arange(m)[:, None] // seq.dv > np.arange(n + 1) // seq.du
    mask[:, -1] = True
    row, col = np.where(mask)
    grad = np.zeros(len(row))
    H = np.zeros((len(row), len(row)))
    for w, J, a, b, F in zip(p, seq.matrix, y, dv, curvature, strict=True):
        cov = np.zeros((n + 1, n + 1))
        cov[:n, :n] = 2 * mu * np.linalg.inv(F)
        C = -J[n:-1, n:-1]
        np.linalg.cholesky(C)
        cross = J[n:-1, :n] - C @ M[:, :n]
        G = np.outer(b, a)
        G[:, :n] += cross @ cov[:n, :n]
        grad += w * G[row, col]
        H += w * C[np.ix_(row, row)] * (np.outer(a, a) + cov)[np.ix_(col, col)]
    H = (H + H.T) / 2
    np.linalg.cholesky(H)
    return float(p @ sigma + mu * n + 0.5 * grad @ np.linalg.solve(H, grad))


def cartpole_responses(g, x, p, D, policy, types, mass, plans):
    """Rebuild the two physical deviation problems at 40 decimal digits.

    Direct condensation on the unstable plant loses digits to cancellation.
    Each control below is a row acting on [deviation variables, 1].
    """
    import mpmath as mp

    def convert(a):
        return np.vectorize(mp.mpf, otypes=[object])(np.asarray(a, dtype=float))

    def cost(i, U, V):
        X = convert(np.zeros((len(x), U.shape[1])))
        X[:, -1] = convert(x)
        A, B, C = map(convert, (g.A, g.B1, g.B2))
        for u, v in zip(U, V, strict=True):
            X = A @ X + B * u + C * v
        H = mp.mpf(g.cfg.tau) * (
            U.T @ (convert(g.R[i])[0, 0] * U) - V.T @ (convert(g.S[i])[0, 0] * V)
        )
        H += X.T @ convert(g.Q[i]) @ X
        H[-1, :] += convert(g.q[i]) @ X
        H[:, -1] += convert(g.q[i]) @ X
        H[-1, -1] += 2 * mp.mpf(g.c[i])
        return H

    def minimum(H):
        rhs = mp.matrix(H[:-1, -1].tolist())
        sol = mp.cholesky_solve(mp.matrix(H[:-1, :-1].tolist()), rhs)
        return (H[-1, -1] - mp.fdot(rhs, sol)) / 2

    with mp.workdps(40):
        k = len(policy.offset)
        U = convert(np.eye(k + 1)[:-1])
        V = convert(np.c_[policy.gain.reshape(k, k), policy.offset])
        minima = [minimum(cost(i, U, V)) for i in range(len(p))]
        nodes = {}
        histories = [
            [nodes.setdefault(z[:j].tobytes(), len(nodes)) for j in range(k)]
            for z in plans
        ]
        eye = convert(np.eye(len(nodes) + 1))
        H = 0
        for i, w, z, ids in zip(types, mass, plans, histories, strict=True):
            V = eye[ids]
            U = convert(D) @ V
            U[:, -1] += convert(z.ravel())
            H = H + mp.mpf(w) * cost(i, U, V)
        return np.array(minima, dtype=float), float(-minimum(-H))


def run(name, *, save=None, load=None):
    g, x, p = problem(name)
    original = SequenceGame.condense(g, x)
    k, du, dv = original.steps, original.du, original.dv
    n, m = k * du, k * dv
    landing = name in ("landing", "flight-landing")
    if landing:
        seq, D = original, np.zeros((n, m))
    else:
        seq, D = causal_game(g, original)
    if load:
        with np.load(load, allow_pickle=False) as archive:
            if archive["game"].item() != name:
                raise ValueError("Game mismatch")
            np.testing.assert_allclose(D, archive["D"], atol=1e-12)
            D = archive["D"]
            policy = HistoryPolicy(archive["offset"], archive["gain"])
            types, mass, plans = archive["types"], archive["mass"], archive["plans"]
    else:
        if name == "manipulation":
            policy = seq.fit(p).p2
        else:
            policy = newton_policy(
                seq, p, active=[0, 1] if name == "flight-landing" else None
            )
        if landing:
            candidates = [mixed_paths(seq, p, seed) for seed in range(8)]
            types, mass, plans = min(
                candidates, key=lambda args: upper_bound(seq, p, *args)
            )
        else:
            types, mass = np.arange(len(p)), p
            plans = seq._recover(p, seq.best_response(policy)[1], 1e-5)
    upper = upper_bound(seq, p, types, mass, plans)
    phys = physical_policy(policy, D)
    sigma, br = original.best_response(phys)
    transformed, zbest = seq.best_response(policy)
    np.testing.assert_allclose(sigma, transformed, atol=1e-10, rtol=0)
    # Both games must give the same best-response costs under the physical
    # dynamics. The coordinate transform does not require P2 to know a type.
    direct = np.array([replay(g, x, phys, u, i) for i, u in enumerate(br)])
    np.testing.assert_allclose(sigma, direct, atol=1e-10, rtol=0)

    def realize(z, i):
        v = np.stack([policy.action(z[:j]) for j in range(k)])
        u = z + (D @ v.ravel()).reshape(k, du)
        np.testing.assert_allclose(
            np.stack([phys.action(u[:j]) for j in range(k)]), v, atol=1e-10, rtol=0
        )
        return replay(g, x, phys, u, i)

    np.testing.assert_allclose(
        sigma, [realize(z, i) for i, z in enumerate(zbest)], atol=1e-10, rtol=0
    )
    played = float(mass @ [realize(z, i) for i, z in zip(types, plans, strict=True)])
    if name == "cartpole":
        precise, bound = cartpole_responses(g, x, p, D, phys, types, mass, plans)
        np.testing.assert_allclose(precise, sigma, rtol=0, atol=1e-10)
        np.testing.assert_allclose(bound, upper, rtol=0, atol=1e-10)
        sigma, upper = precise, bound
    lower = float(p @ sigma)
    if not lower - 1e-10 <= played <= upper + 1e-10:
        raise ArithmeticError("Realized play violates response bounds")
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        with save.open("xb") as stream:
            np.savez_compressed(
                stream,
                game=name,
                D=D,
                offset=policy.offset,
                gain=policy.gain,
                types=types,
                mass=mass,
                plans=plans,
                physical_offset=phys.offset,
                physical_gain=phys.gain,
            )
    report = {
        "game": name,
        "steps": k,
        "initial": x.tolist(),
        "prior": p.tolist(),
        "paths": len(plans),
        "security": sigma.tolist(),
        "lower": lower,
        "upper": upper,
        "gap": upper - lower,
        "realized": played,
        "max_replay_error": float(np.max(np.abs(direct - sigma))),
        "max_curvature_before": float(
            np.linalg.eigvalsh(original.matrix[:, n:-1, n:-1]).max()
        ),
        "max_curvature_after": float(
            np.linalg.eigvalsh(seq.matrix[:, n:-1, n:-1]).max()
        ),
    }

    if name == "landing":
        report["affine_ceiling"] = affine_ceiling(seq, p, policy, 1e-9)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "game", choices=["landing", "flight-landing", "cartpole", "manipulation"]
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--save", type=Path)
    output.add_argument("--load", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.game, save=args.save, load=args.load), indent=2, allow_nan=False
        )
    )
