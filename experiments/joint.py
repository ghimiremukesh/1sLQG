"""Paired full-horizon evaluation from frozen policy arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner, coefficients
from oslqg_bench.lq.dual_pure import PurePolicy
from oslqg_bench.lq.lower_dual_affine import DualHeads
from oslqg_bench.lq.ordered_effort import OrderedEffort, simultaneous_response
from oslqg_bench.lq.primal_response import best_response, common_response
from oslqg_bench.tasks import make_task

from .fit_security import problem, replay
from .hexner_pair import informed_infimum, rollout
from .p1_homing import probabilities

COMMON = ("navigation", "flight-bullet", "manipulation")
ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/joint"
N = 8192


def export(name, archive):
    """Pack only the selected executable P1 parameters, including update zero."""
    weights, br = [], []
    for seed in range(5):
        if name == "cartpole":
            d = np.load(archive / f"effort/train/direct-{seed}.npz")
            x, p = d["X"][0], d["p"][0]
            assert d["seed"] == seed and d["direct"]
            steps = d["iteration"]
            weights.append(d["logits"][:, 0])
            continue
        folder = archive / f"{name}-{seed}"
        if name == "flight-landing":
            folder = archive / f"flight/direct-{seed}"
        doc = json.loads((folder / "trace.json").read_text())
        assert (
            doc["game"] == name and doc["seed"] == seed and doc["separation"] == 0.001
        )
        rows = doc["rows"]
        if name in COMMON:
            rows = [
                r
                for r in rows
                if r["update"] in (0, 1, 2, 5, 10, 15) or r["update"] % 20 == 0
            ]
            x, p = doc["initial"], doc["prior"]
            weights.append([r["strengths"] for r in rows])
        else:
            _, x, p = problem(name)
            ck = np.load(folder / "checkpoints.npz")
            if name == "landing":
                np.testing.assert_array_equal(ck["update"], [r["update"] for r in rows])
                indices = np.arange(0, len(rows), 4)
            else:
                indices = np.arange(0, len(rows), 5)
            weights.append(ck["logits"][indices])
            rows = [rows[i] for i in indices]
        steps = np.array([r["update"] for r in rows])
        br.append([r["br_p2"] for r in rows])
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        ROOT / f"{name}-p1.npz",
        steps=steps,
        x=x,
        p=p,
        br=br,
        **{f"s{i}": a for i, a in enumerate(weights)},
    )


def score(step, B, L, J, se=0.0, lo=None):
    if lo is None:
        lo = B
    if not np.isfinite([B, L, J, se, lo]).all() or min(B - J, J - L) < -6 * se - 1e-8:
        raise ArithmeticError((step, B, L, J, se))
    return {
        "step": int(step),
        "J": J,
        "B": B,
        "L": L,
        "B_lower": lo,
        "p1_gain": J - L,
        "p2_gain": B - J,
        "nash_conv": B - L,
        "exploitability": (B - L) / 2,
        "J_se": se,
    }


@torch.no_grad()
def common(name, d, saved=None):
    task = make_task(name)
    g = FullHorizonPlanner(task, task.steps, 64, "cpu").game
    data = coefficients(g, task.steps)
    policy = PurePolicy(g)
    x, p = map(torch.from_numpy, (d["x"], d["p"]))
    L = informed_infimum(g, policy, x, p).item()
    start = policy.initialize(x, p)
    if saved is None:
        np.savez(
            ROOT / f"{name}-p2.npz",
            z=start.numpy(),
            steps=d["steps"],
            gain=torch.stack([a.gain for a in policy.stages]).numpy(),
            value=torch.stack([a.value for a in policy.stages]).numpy(),
        )
    else:
        np.testing.assert_allclose(start.numpy(), saved["z"], atol=1e-11, rtol=0)
        for a, stage in enumerate(policy.stages):
            for key in ("gain", "value"):
                np.testing.assert_allclose(
                    getattr(stage, key).numpy(), saved[key][a], atol=1e-11, rtol=0
                )
    rows = []
    for i in range(5):
        draws = torch.from_numpy(np.random.default_rng(13370 + i).random((g.cfg.K, N)))
        for j, (step, s) in enumerate(
            zip(d["steps"], torch.from_numpy(d[f"s{i}"]), strict=True)
        ):
            stages = []
            B = common_response(g, s, x, p, data=data, stages=stages)
            np.testing.assert_allclose(B, d["br"][i, j], rtol=0, atol=1e-11)
            X, P, Z = x.expand(N, -1), p.expand(N, -1), start.expand(N, -1)
            regret = x.new_zeros(N)
            for k, (mean, du, K, C) in enumerate(reversed(stages)):
                v = policy.act(k, X, Z)
                y = torch.cat([X, P], 1)
                regret += ((v - y @ K.T) @ C).square().sum(1) / 2
                innovation = (draws[k] < P[:, 1]).double() - P[:, 1]
                u = y @ mean.T + innovation[:, None] * du
                P = P + (s[-1 - k] * innovation[:, None]) * p.new_tensor([-1.0, 1.0])
                X = X @ g.A.T + u @ g.B1.T + v @ g.B2.T
                Z = policy.advance(Z, u, v)
            rows.append(
                dict(
                    seed=i,
                    **score(
                        step,
                        B,
                        L,
                        B - regret.mean().item(),
                        regret.std().item() / N**0.5,
                    ),
                )
            )
    return {"rows": rows, "paths": N, "p2": "fixed binary recursion"}


def cart(s, x, p, w, h):
    a = s.evaluate(x[None], p[None], w[None])
    lo, B = simultaneous_response(s, x, p, a)
    # Exit at t=0,...,K-1, or no exit for each type.
    t = np.r_[np.arange(s.K + 1), s.K]
    mass = np.r_[a.weights[0] * p[0], p[1]]
    X = np.tile(x, (len(t), 1))
    costs = np.zeros(len(t))
    for k, F in enumerate(h):
        v = X @ F[0, :-1] + F[0, -1]
        base = X @ s.feedback[k, 0]
        cont = X @ a.gains[0, k, 0]
        u = np.where(
            t > k, cont, base + 0.003 * ((t == k) & (abs(base - cont) <= 0.001))
        )
        costs += (s.r * u * u - s.s * v * v) / 2
        costs[-1] += s.diff * u[-1] ** 2 / 2
        X = X @ s.A.T + np.column_stack((u, v)) @ s.B.T
    return lo, B, mass @ (costs + ((X @ s.base[-1]) * X).sum(1) / 2)


def landing(g, x, p, w, h):
    class Policy:
        def initialize(self, x, p):
            return p

        def act(self, k, x, z):
            return x @ h[k, :, :-1].T + h[k, :, -1]

        def advance(self, z, u, v):
            return z

    x, p, w, h = map(torch.from_numpy, (x, p, w, h))
    alpha = probabilities(w, len(h))
    br = best_response(g, alpha, x, p)
    B = rollout(g, alpha, br, x, p).item()
    np.testing.assert_allclose(B, br.value, atol=1e-10, rtol=0)
    return B, B, rollout(g, alpha, br, x, p, Policy()).item()


@torch.no_grad()
def private(name, d, saved=None):
    x, p, steps = d["x"], d["p"], d["steps"]
    g, x0, p0 = problem(name)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(p, p0)
    model = DualHeads(g, x, p)
    if saved is None:
        trace, n, status = model.train(steps)
    else:
        trace = dict(zip(steps, saved["heads"], strict=True))
        n, status = int(saved["accepted"]), "replay"
    rows = []
    levels = []
    if name == "cartpole":
        s = OrderedEffort(make_task(name))
    for j, it in enumerate(steps):
        h = trace[it]
        z, _ = model.evaluate(h)
        pol = model.history(h)
        l, u = model.seq.best_response(pol)
        costs = [replay(g, x, pol, path, i) for i, path in enumerate(u)]
        np.testing.assert_allclose([l, costs], np.stack([z, z]), rtol=0, atol=2e-8)
        levels.append(z)
        for seed in range(5):
            w = d[f"s{seed}"][j]
            if name == "cartpole":
                lo, B, J = cart(s, x, p, w, h)
            elif name == "landing":
                lo, B, J = landing(g, x, p, w, h)
            else:
                lo, B, J = flight(seed, x, p, w, h)
            if name != "cartpole":
                np.testing.assert_allclose(B, d["br"][seed, j], rtol=0, atol=1e-10)
            rows.append(
                dict(
                    seed=seed, p2_step=int(min(it, n)), **score(it, B, p @ z, J, lo=lo)
                )
            )
    if saved is None:
        np.savez_compressed(
            ROOT / f"{name}-p2.npz",
            steps=steps,
            z=levels,
            heads=np.stack([trace[i] for i in steps]),
            accepted=n,
        )
    else:
        np.testing.assert_allclose(levels, saved["z"], atol=2e-8, rtol=0)
    return {"rows": rows, "p2": "affine lower dual", "accepted": n, "status": status}


def flight(seed, x, p, w, h):
    """Sum sparse active branches and propagate second moments on uniform tails."""
    from oslqg_bench.lq.flight_tree import FlightTree, initialization

    task = make_task("flight-landing")
    K = len(h)
    tree = FlightTree(task, initialization(K, seed, 0.1))
    actions = []
    B = tree.evaluate(
        *(torch.from_numpy(a[None]) for a in (x, p, w)), 0.001, actions=actions
    ).simultaneous.item()
    X = x[None]
    J = 0.0
    # Each inactive subtree has fixed posterior. Column 0 stores the mean,
    # the remaining columns store coefficients of independent random signs.
    Y = np.zeros((0, len(x), K + 1))
    prob = np.zeros(0)
    prior = np.zeros((0, 2))
    for t, (F, edge) in enumerate(zip(h, actions, strict=True)):
        u, mass, post = [a[0].numpy() for a in edge]
        X = np.repeat(X[tree.indices[t].numpy()], 2, axis=0)
        v = X @ F[:, :-1].T + F[:, -1]
        J += mass @ (
            tree.effort[0].item() * (u * u).sum(1)
            - tree.effort[1].item() * (v * v).sum(1)
        )
        X = X @ task.A.T + u @ task.B1.T + v @ task.B2.T
        if len(Y):
            H = np.linalg.matrix_power(task.A, K - t)[:3]
            terms = (prior @ tree.terminal.numpy()).reshape(-1, 3, 3)
            P, q = terms[:, :, 0], terms[:, :, 1]
            U = -P[:, :, None] * (H @ Y)
            U[:, :, 0] += q
            U *= (float(tree.h[t] / tree.effort[0]) / (1 + P * float(tree.tail[t, 0])))[
                :, :, None
            ]
            U[:, 0, [0, t + 1]] += 0.0015
            V = F[:, :-1] @ Y
            V[:, :, 0] += F[:, -1]
            J += prob @ (
                float(tree.effort[0]) * (U * U).sum((1, 2))
                - float(tree.effort[1]) * (V * V).sum((1, 2))
            )
            Y = task.A @ Y + task.B1 @ U + task.B2 @ V
        out = np.ones(len(X), bool)
        if t + 1 < K:
            out[tree.indices[t + 1].numpy()] = False
        Y = np.concatenate((Y, np.pad(X[out, :, None], ((0, 0), (0, 0), (0, K)))))
        prob = np.r_[prob, mass[out]]
        prior = np.vstack((prior, post[out]))
    np.testing.assert_allclose(prob.sum(), 1, atol=1e-12, rtol=0)
    for i in range(2):
        term = (
            (Y * (task.Q[i] @ Y)).sum((1, 2)) / 2 + Y[:, :, 0] @ task.q[i] + task.c[i]
        )
        J += (prob * prior[:, i]) @ term
    return B, B, J


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "games", nargs="+", choices=(*COMMON, "cartpole", "landing", "flight-landing")
    )
    parser.add_argument(
        "--refit", action="store_true", help="Regenerate P2 parameters and result files"
    )
    args = parser.parse_args()
    for name in args.games:
        if not (ROOT / f"{name}-p1.npz").exists():
            export(name, Path("runs/phase1"))
        d = np.load(ROOT / f"{name}-p1.npz")
        saved = None if args.refit else np.load(ROOT / f"{name}-p2.npz")
        if saved is not None:
            np.testing.assert_array_equal(saved["steps"], d["steps"])
        result = (common if name in COMMON else private)(name, d, saved)
        file = ROOT / f"{name}.json"
        if args.refit:
            file.write_text(json.dumps(result, indent=2) + "\n")
        else:
            for r, old in zip(
                result["rows"], json.loads(file.read_text())["rows"], strict=True
            ):
                for key, value in r.items():
                    np.testing.assert_allclose(
                        value, old[key], atol=1.0e-11, rtol=1.0e-9
                    )
        print(name, len(result["rows"]), flush=True)
