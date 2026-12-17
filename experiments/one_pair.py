"""Freeze archived P1 and neural P2 at the same update on each grid."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from oslqg_bench.lq.flight_tree import FlightTree, initialization

from .joint import (
    ROOT,
    OrderedEffort,
    best_response,
    make_task,
    probabilities,
    problem,
    rollout,
)
from .one_policy import command


def cart(s, x, p, w, act, *, history=None, history_type=1):
    a = s.evaluate(x[None], p[None], w[None])
    t = np.r_[np.arange(s.K + 1), s.K]
    mass = np.r_[a.weights[0] * p[0], p[1]]
    if history is not None:
        # Type 1 uses its most probable exit time. Type 2 never exits.
        row = -1 if history_type == 1 else int(np.argmax(mass[:-1]))
    X = np.tile(x, (len(t), 1))
    Z = np.zeros((len(t), 2))
    for k in range(s.K):
        v = act(k, X, Z)[:, 0]
        base = X @ s.feedback[k, 0]
        cont = X @ a.gains[0, k, 0]
        u = np.where(
            t > k, cont, base + 0.003 * ((t == k) & (abs(base - cont) <= 0.001))
        )
        Z -= ((s.r * u * u - s.s * v * v) / 2)[:, None]
        Z[:, 1] -= s.diff * u * u / 2
        X = X @ s.A.T + np.column_stack((u, v)) @ s.B.T
        if history is not None:
            # Type 2 always continues. The other type can still exit later.
            posterior = p[1] / (p[1] + mass[k + 1 : -1].sum())
            if history_type == 0:
                posterior = 1.0 if k >= row else 1 - posterior
            history.append(
                (X[row].tolist(), float(posterior), [6 * u[row], 1.5 * v[row]])
            )
    costs = -Z[:, 0].copy()
    costs[-1] = -Z[-1, 1]
    return mass @ (costs + ((X @ s.base[-1]) * X).sum(1) / 2), 0.0


def landing(g, x, p, w, act):
    class Policy:
        def initialize(self, x, p):
            return p * 0

        def act(self, k, x, z):
            return torch.from_numpy(act(k, x.numpy(), z.numpy()))

        def advance(self, z, u, v):
            return z  # both running losses coincide

    x, p, w = map(torch.from_numpy, (x, p, w))
    alpha = probabilities(w, g.cfg.K)
    br = best_response(g, alpha, x, p)
    return rollout(g, alpha, br, x, p, Policy()).item(), 0.0


def flight(seed, x, p, w, act):
    """Stratify over every prefix, sampling only the uniform tail labels."""
    task = make_task("flight-landing")
    K = task.steps
    tree = FlightTree(task, initialization(K, seed, 0.1))
    actions = []
    tree.evaluate(
        *(torch.from_numpy(a[None]) for a in (x, p, w)), 0.001, actions=actions
    )
    X = x[None]
    rng = np.random.default_rng(10011 + seed)
    n = 32
    J = np.zeros(n)
    Y = np.zeros((0, n, len(x)))
    prob = np.zeros(0)
    prior = np.zeros((0, 2))
    r, s = tree.effort.numpy()
    for t, edge in enumerate(actions):
        u, mass, post = [a[0].numpy() for a in edge]
        X = np.repeat(X[tree.indices[t].numpy()], 2, axis=0)
        v = act(t, X, np.zeros((len(X), 2)))
        J += mass @ (r * (u * u).sum(1) - s * (v * v).sum(1))
        X = X @ task.A.T + u @ task.B1.T + v @ task.B2.T
        if len(Y):
            H = np.linalg.matrix_power(task.A, K - t)[:3]
            terms = (prior @ tree.terminal.numpy()).reshape(-1, 3, 3)
            P, q = terms[:, :, 0], terms[:, :, 1]
            U = (q[:, None] - P[:, None] * (Y @ H.T)) * (
                (float(tree.h[t]) / r) / (1 + P * float(tree.tail[t, 0]))
            )[:, None]
            U[:, :, 0] += 0.003 * rng.integers(0, 2, size=(len(Y), n))
            V = act(t, Y.reshape(-1, len(x)), np.zeros((len(Y) * n, 2))).reshape(
                U.shape
            )
            J += prob @ (r * (U * U).sum(2) - s * (V * V).sum(2))
            Y = Y @ task.A.T + U @ task.B1.T + V @ task.B2.T
        out = np.ones(len(X), bool)
        if t + 1 < K:
            out[tree.indices[t + 1].numpy()] = False
        Y = np.concatenate((Y, np.repeat(X[out, None], n, axis=1)))
        prob = np.r_[prob, mass[out]]
        prior = np.vstack((prior, post[out]))
    np.testing.assert_allclose(prob.sum(), 1, atol=1e-12, rtol=0)
    for i in range(2):
        term = (Y * (Y @ task.Q[i])).sum(2) / 2 + Y @ task.q[i] + task.c[i]
        J += (prob * prior[:, i]) @ term
    return J.mean(), J.std(ddof=1) / np.sqrt(n)


@torch.no_grad()
def evaluate(folder, name, *, check=False):
    g, x, p = problem(name)
    d = np.load(ROOT / f"{name}-p1.npz")
    refs = json.loads((ROOT / f"{name}.json").read_text())["rows"]
    br = {(r["step"], r["seed"]): r["B"] for r in refs}
    a = SimpleNamespace(
        **{**np.load(folder / f"{name}.npz"), **np.load(folder / f"{name}-audit.npz")}
    )
    a.d, a.n, a.m = 24, len(x), g.B2.shape[1]
    ck = np.load(folder / f"{name}-net.npz")
    for other in (a.steps, ck["steps"]):
        np.testing.assert_array_equal(other, d["steps"])
    rows = []
    if name == "cartpole":
        solver = OrderedEffort(make_task(name))
    for j, (step, w) in enumerate(zip(a.steps, ck["w"], strict=True)):

        def act(t, X, Z, w=w):
            return command(a, w, t, X, Z)

        L = p @ a.levels[j]
        for seed in range(5):
            z = d[f"s{seed}"][j]
            B = br[step, seed]
            if name == "cartpole":
                J, se = cart(solver, x, p, z, act)
            elif name == "landing":
                J, se = landing(g, x, p, z, act)
            else:
                J, se = flight(seed, x, p, z, act)
            if not np.isfinite([J, se, B, L]).all() or B < J - 6 * se - 1.0e-9:
                raise ArithmeticError((step, B, J, L))
            rows.append(
                {
                    "step": int(step),
                    "seed": seed,
                    "J": J,
                    "se": se,
                    "B": B,
                    "L_found": L,
                    "p1_found": J - L,
                    "p2": B - J,
                    "nashconv_lower": B - L,
                    "exploitability_lower": (B - L) / 2,
                }
            )
        if not check:
            print(name, step, L, J, B, flush=True)
    if check:
        from .replay import compare_rows

        path = ROOT.parent / "one" / f"{name}.json"
        if folder.resolve() == path.parent.resolve():
            raise ValueError("Use a separate replay directory")
        compare_rows(rows, json.loads(path.read_text()), name)
    (folder / f"{name}.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "games", nargs="+", choices=["cartpole", "landing", "flight-landing"]
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare with the published policies before writing",
    )
    args = parser.parse_args()
    for name in args.games:
        evaluate(args.folder, name, check=args.check)
