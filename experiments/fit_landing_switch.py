"""Synthesize the two-piece landing witness independently of exact verification."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, solve

from oslqg_bench.lq.dual_tree import _scaling
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame

from .fit_security import problem
from .landing_certificate import DEFAULT, SCALE, THRESHOLD, verify


def inputs(seq, p, knots, *, observe_current=False):
    """Whiten the game and express the half-space in those coordinates."""
    n = 30
    H = np.tensordot(p, seq.matrix, axes=1)
    left, right, shift = _scaling(H, n)
    inv = np.linalg.inv(right)
    T = block_diag(inv[1:, 1:], left, 1.0)
    T[:n, -1] = inv[1:, 0]
    T[n:-1, -1] = shift
    W = T.T @ seq.matrix @ T
    # Altitude is independent of the type and both horizontal axes.
    # Its saddle is the center of the change of variables.
    act = np.flatnonzero(np.arange(n) % 3 != 2)
    inds = np.r_[act, -1]
    A = W[:, inds][:, :, inds]
    B = W[:, n + act][:, :, inds]
    C = -W[:, n + act][:, :, n + act]
    mask = (np.arange(20)[:, None] // 2 + int(observe_current)) > np.arange(21) // 2
    mask[:, -1] = True
    row, col = np.where(mask)
    e = np.eye(21)[-1]
    f = inv[1, np.r_[1 + act, 0]]

    def sym(a, b):
        G = (np.outer(a, b) + np.outer(b, a)) / 2
        return G / np.linalg.norm(G)

    edges = [f - x * e for x in knots]
    slabs = [
        sym(e, -edges[0]),
        *(sym(a, -b) for a, b in itertools.pairwise(edges)),
        sym(e, edges[-1]),
    ]
    return (
        A,
        B,
        C,
        row,
        col,
        np.array(slabs),
        left,
        right,
        shift,
        act,
    )


def fit(seq, p, *, knots=(THRESHOLD,), stages=5, callback=None, observe_current=False):
    """Fit a bound by a log barrier for each piece and type.

    Set observe_current only for evaluating the primal upper game. Those
    witnesses see the current u and cannot be used for simultaneous play.
    """
    A, B, C, r, c, Gs, left, right, shift, act = inputs(
        seq, p, knots, observe_current=observe_current
    )
    N = len(r)
    eye = np.eye(21)
    R = 2 * np.outer(eye[-1], eye[-1])

    def local(z, G, mu, grad):
        L = np.zeros((20, 21))
        L[r, c] = z[:N]
        F = B - C @ L
        sig = z[-4:-2]
        lam = z[-2:]
        if min(lam) <= 0:
            raise np.linalg.LinAlgError
        # A feasible slack certifies J_i >= sig_i on this half-space.
        D = (
            A
            + L.T @ F
            + B.transpose(0, 2, 1) @ L
            - sig[:, None, None] * R
            - lam[:, None, None] * G
        )
        D = (D + D.transpose(0, 2, 1)) / 2
        chol = np.linalg.cholesky(D)
        v = mu * (
            np.sum(np.log(lam)) + 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum()
        )
        if not grad:
            return v
        g = np.zeros(N + 4)
        h = np.zeros((N + 4, N + 4))
        # Differentiate log det D using tr(inv(D) dD).
        for i, (P, Y, X) in enumerate(zip(np.linalg.inv(D), F, C, strict=True)):
            fp = Y @ P
            g[:N] += 2 * fp[r, c]
            cross = fp[r[:, None], c]
            h[:N, :N] += 2 * (
                (X + fp @ Y.T)[r[:, None], r] * P[c[:, None], c] + cross * cross.T
            )
            j = np.array([N + i, N + 2 + i])
            a = np.array([R, G])
            Paa = P @ a
            g[j] = -np.trace(Paa, axis1=1, axis2=2)
            h[np.ix_(j, j)] = np.einsum("aij,bji->ab", Paa, Paa)
            h[j, :N] = -2 * (fp @ a @ P)[:, r, c]
        h[:N, N:] = h[N:, :N].T
        g[-2:] += 1 / lam
        h[-2:, -2:] += np.diag(1 / lam**2)
        return v, mu * g, mu * (h + h.T) / 2

    # The simultaneous opening is common. In the primal game u_0 is visible.
    shared = 0 if observe_current else 2
    idx = np.r_[0:shared, N, N + 1, shared:N, N + 2, N + 3]
    nc = shared + 2
    z = np.zeros((len(Gs), N + 4))
    z[:, -4:-2] = -20
    z[:, -2:] = 0.01

    def unpack(z):
        rows = []
        for a in z:
            L = np.zeros((30, 31))
            L[act[r], np.r_[act, 30][c]] = a[:N]
            L = left @ L[:, np.r_[-1, 0:30]] @ right
            L[:, 0] += shift
            rows.append(L)
        return np.array(rows)

    if callback is not None:
        callback(unpack(z), None)
    for mu in 10.0 ** np.arange(-1, -stages - 1, -1):
        for _ in range(80):
            g0 = np.r_[np.zeros(shared), p]
            h0 = np.zeros((nc, nc))
            val = z[0, -4:-2] @ p
            sol = []
            grads = []
            for a, G in zip(z, Gs, strict=True):
                v, g, h = local(a, G, mu, True)
                g = g[idx]
                h = h[np.ix_(idx, idx)]
                val += v
                # Eliminate the piece-specific Newton step first.
                block = h[nc:, nc:]
                if len(Gs) > 2:
                    # Stabilize the Newton solve when narrow intervals become active.
                    block = (block + block.T) * 0.5
                    scale = 1 / np.sqrt(block.diagonal())
                    block = scale[:, None] * block * scale
                    block += np.eye(len(block)) * 1e-13
                    rhs = np.c_[g[nc:], h[nc:, :nc]]
                    reduction = scale[:, None] * solve(
                        block, scale[:, None] * rhs, assume_a="pos"
                    )
                else:
                    reduction = solve(block, np.c_[g[nc:], h[nc:, :nc]], assume_a="pos")
                sol.append(reduction)
                g0 += g[:nc] - h[:nc, nc:] @ reduction[:, 0]
                h0 += h[:nc, :nc] - h[:nc, nc:] @ reduction[:, 1:]
                grads.append(g)
            dz0 = np.linalg.solve(h0, g0)
            dz = np.zeros_like(z)
            dz[:, idx[:nc]] = dz0
            dz[:, idx[nc:]] = np.array(
                [step_data[:, 0] - step_data[:, 1:] @ dz0 for step_data in sol]
            )
            dec = np.sum(np.array(grads) * dz[:, idx]) + p @ dz0[-2:]
            if dec < max(1e-13, 1e-6 * mu):
                break
            step = 1
            while step > 1e-10:
                b = z + step * dz
                try:
                    test = p @ b[0, -4:-2] + sum(
                        local(a, G, mu, False) for a, G in zip(b, Gs, strict=True)
                    )
                    if test > val + 0.01 * step * dec:
                        break
                except np.linalg.LinAlgError:
                    pass
                step *= 0.5
            else:
                raise ArithmeticError("No feasible step")
            z = b
            if callback is not None:
                callback(unpack(z), mu)
        else:
            raise ArithmeticError("Newton iteration limit")
    return unpack(z)


def adversary(seq):
    """Compress the affine fit's response moments to two paths per type."""
    with np.load(DEFAULT.with_name("landing.npz"), allow_pickle=False) as data:
        pol = HistoryPolicy(data["physical_offset"], data["physical_gain"])
    M = np.c_[pol.gain.reshape(30, 30), pol.offset.ravel()]
    _, y, _, F = seq._responses(M)
    paths = []
    for i in range(2):
        w, Q = np.linalg.eigh(F[i])
        dev = Q[:, 0] * np.sqrt(2e-9 / w[0])
        if dev[0] < 0:
            dev = -dev
        paths.extend([y[i, :-1] + dev, y[i, :-1] - dev])
    paths = np.stack(paths)
    # Preserve exact shared low-dimensional structure by rounding the
    # coefficients of these factorizations rather than individual controls.
    basis = np.c_[np.ones(4), paths[:, 0], paths[:, 21]]
    early = np.linalg.lstsq(basis[:, :2], paths[:, :21], rcond=None)[0]
    late = np.linalg.lstsq(basis, paths[:, 21:24], rcond=None)[0]
    return {
        "early": early,
        "late": late,
        "coords": paths[:, [0, 21]],
        "tails": paths[:, 24:],
    }


def generate(path):
    g, x, p = problem("landing")
    seq = SequenceGame.condense(g, x)
    result = adversary(seq)
    result["rows"] = fit(seq, p)
    integers = {
        k: np.rint(v * SCALE).astype(np.int64).tolist() for k, v in result.items()
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as stream:
        stream.write(json.dumps(integers).replace("], [", "],\n[") + "\n")
    return verify(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(generate(parser.parse_args().output), indent=2))
