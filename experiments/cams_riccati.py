"""Pair timed Riccati P1 checkpoints with independently computed dual policies."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .cams_inputs import GAMES, ROOT
from .joint import (
    FullHorizonPlanner,
    PurePolicy,
    best_response,
    common,
    informed_infimum,
    make_task,
    probabilities,
    problem,
    rollout,
)
from .landing_neural_certificate import verify
from .one_pair import landing
from .one_policy import command

BASE = ROOT / "cams-lq"


def landing_floor(a, w):
    """Check tanh sector certificates for the trained policy.

    At initialization (zero neural output), the following box relaxation is
    exact. It can also score networks loaded without certificate archives.

    Coordinates are [1, residuals over the horizon, informed controls].
    For each type eliminate all P1 controls exactly, then bound the remaining
    quadratic below by summing the negative contributions on the residual box.
    """
    if hasattr(a, "certificates") and not np.array_equal(w, a.initial):
        return verify(a, w, a.certificates[w.tobytes()])
    n, m, k = len(a.x), a.C.shape[1], len(w)
    out = w[:, a.d * (n + 2) :].reshape(k, -1, m)
    # Keep the output bias in the affine term, so the residual box is centered.
    radius = (np.abs(out[:, :-1]).sum(1) * a.vscale).ravel()
    cut = 1 + k * m
    basis = np.eye(cut + k * a.B.shape[1])
    E = basis[1:cut].reshape(k, m, -1)
    U = basis[cut:].reshape(k, a.B.shape[1], -1)
    X = a.x[:, None] * basis[0]
    H = np.zeros((2, len(basis), len(basis)))
    for t in range(k):
        V = (
            a.base[t] @ np.vstack([X, basis[0]])
            + E[t]
            + (a.vscale * out[t, -1])[:, None] * basis[0]
        )
        H += U[t].T @ a.R @ U[t] - V.T @ a.S @ V
        X = a.A @ X + a.B @ U[t] + a.C @ V
    Y = np.vstack([X, basis[0]])
    H += Y.T @ a.P @ Y
    H = (H + H.transpose(0, 2, 1)) / 2
    np.linalg.cholesky(H[:, cut:, cut:])
    Q = H[:, :cut, :cut] - H[:, :cut, cut:] @ np.linalg.solve(
        H[:, cut:, cut:], H[:, cut:, :cut]
    )
    losses = (
        Q[:, 0, 0] / 2
        - np.abs(Q[:, 0, 1:]) @ radius
        - radius @ np.abs(Q[:, 1:, 1:]) @ radius / 2
    )
    return a.p @ losses


def landing_witness(a, w, j):
    """Replay the saved informed deviation on the original dynamics."""
    x = np.tile(a.x, (2, 1))
    z = np.zeros((2, 2))
    for t, u in enumerate(a.u_attack[j].swapaxes(0, 1)):
        v = command(a, w, t, x, z)
        np.testing.assert_allclose(v, a.v_attack[j, :, t], rtol=1e-9, atol=1e-9)
        for i in range(2):
            z[:, i] -= ((u @ a.R[i] * u).sum(1) - (v @ a.S[i] * v).sum(1)) / 2
        x = x @ a.A.T + u @ a.B.T + v @ a.C.T
    y = np.c_[x, np.ones(2)]
    values = np.einsum("bi,bij,bj->b", y, a.P, y) / 2 - z.diagonal()
    np.testing.assert_allclose(values, a.levels[j], atol=1e-9, rtol=1e-9)
    return a.p @ values


def pair(B, J, lo, hi, se=0.0):
    if (
        not np.isfinite([B, J, se, lo, hi]).all()
        or min(B - J, J - lo, hi - lo) < -6 * se - 1e-9
    ):
        raise ArithmeticError((B, J, se, lo, hi))
    return {
        "B": B,
        "J": J,
        "J_se": se,
        "L_lower": lo,
        "L_upper": hi,
        "p1_lower": max(0.0, J - hi),
        "p1_upper": J - lo,
        "p2": B - J,
        "nashconv_lower": B - hi,
        "nashconv_upper": B - lo,
        "pair_lower": (B - hi) / 2,
        "pair_upper": (B - lo) / 2,
    }


def network(folder, *, certificates=True):
    data = dict(np.load(ROOT / "one/landing.npz"))
    audit = dict(np.load(folder / "landing-audit.npz"))
    audit["u_attack"] = audit.pop("u")
    audit["v_attack"] = audit.pop("v")
    a = SimpleNamespace(**data, **audit, d=24, n=len(data["x"]), m=data["C"].shape[1])
    net = folder / "landing-net.npz"
    doc = json.loads((folder / "train.json").read_text())
    with np.load(net) as f:
        np.testing.assert_array_equal(f["steps"], a.steps)
        np.testing.assert_array_equal(a.steps, [r["step"] for r in doc["trace"]])
        weights = f["w"]
    digest = sha256(net.read_bytes()).hexdigest()
    if certificates:
        with np.load(folder / "landing-certificate.npz") as proof:
            if proof["sha256"].item() != digest:
                raise ValueError("Certificate does not match the landing network")
            np.testing.assert_array_equal(proof["steps"], a.steps[1:])
            a.certificates = {
                w.tobytes(): row
                for w, row in zip(weights[1:], proof["multipliers"], strict=True)
            }
            a.initial = weights[0]
    return a, weights, doc, digest


def load_p1(name, d, j, base):
    seed = d["seed"]
    path = (
        base / "endpoints" / f"{name}-tree-{seed}.npz"
        if j
        else base / "riccati" / f"{name}-{seed}.npz"
    )
    if sha256(path.read_bytes()).hexdigest() != d["rows"][j]["checkpoint_sha256"]:
        raise ValueError(f"P1 mismatch at {path}")
    with np.load(path) as f:
        return f["logits" if name in GAMES[:2] else "strengths"]


@torch.no_grad()
def evaluate(name, trials, *, base=BASE):
    short = name in GAMES[:2]
    if short:
        g, x, p = problem(name)
    else:
        task = make_task(name)
        g = FullHorizonPlanner(task, task.steps, 64, "cpu").game
        d = dict(np.load(ROOT / f"joint/{name}-p1.npz"))
        x, p = d["x"], d["p"]
        # Starts and priors define the benchmark. Use this sweep's trained policies.
        d = {
            "x": x,
            "p": p,
            "steps": np.array([0, 300]),
            "br": np.array([[t["rows"][j]["B"] for j in (0, -1)] for t in trials]),
        }
        for seed, trial in enumerate(trials):
            d[f"s{seed}"] = np.stack([load_p1(name, trial, j, base) for j in (0, -1)])
        long = common(name, d, np.load(ROOT / f"joint/{name}-p2.npz"))["rows"]
    X, P = map(torch.from_numpy, (x, p))
    results = []
    for seed, trial in enumerate(trials):
        if trial["seed"] != seed or trial["game"] != name:
            raise ValueError("Seed or game mismatch")
        entry = {
            "seed": seed,
            "primal_sha256": trial["rows"][-1]["checkpoint_sha256"],
            "step": trial["rows"][-1]["step"],
        }
        if name == "landing":
            a, ws, doc, digest = network(base / "riccati" / str(seed))
            if doc["seed"] != seed:
                raise ValueError("Wrong dual seed")
            np.testing.assert_array_equal(x, a.x)
            np.testing.assert_array_equal(p, a.p)
            entry.update(solver="neural", setup=doc["setup"], dual_sha256=digest)
        else:
            before = perf_counter()
            policy = PurePolicy(g)
            policy.initialize(X, P)
            elapsed = perf_counter() - before
            L = informed_infimum(g, policy, X, P).item()
            entry.update(solver="binary", setup=0.0)
        rows = []
        for j in (0, -1):
            rec = trial["rows"][j]
            if short:
                logits = load_p1(name, trial, j, base)
                alpha = probabilities(torch.from_numpy(logits), g.cfg.K)
                br = best_response(g, alpha, X, P)
                B = float(br.value)
                if name == "hexner":
                    J = rollout(g, alpha, br, X, P, policy).item()
                    score = pair(B, J, L, L)
                else:
                    # Hold timed P1 fixed as P2 learns. Also retain the untrained pair.
                    for k in [0] if j == 0 else range(len(ws)):
                        w = ws[k]

                        def act(t, y, z, w=w, a=a):
                            return command(a, w, t, y, z)

                        J, _ = landing(g, x, p, logits, act)
                        hi = landing_witness(a, w, k)
                        lo = landing_floor(a, w)
                        score = pair(B, J, lo, min(hi, J))
                        rows.append(
                            dict(
                                primal_step=rec["step"],
                                dual_step=int(a.steps[k]),
                                dual_s=doc["trace"][k]["time"],
                                **score,
                            )
                        )
            else:
                r = long[2 * seed + (j != 0)]
                B = r["B"]
                np.testing.assert_allclose(r["L"], L, atol=1e-11, rtol=0)
                score = pair(B, r["J"], L, L, r["J_se"])
            np.testing.assert_allclose(B, rec["B"], atol=1e-11, rtol=0)
            if name != "landing":
                rows.append(
                    dict(
                        primal_step=rec["step"],
                        dual_step=g.cfg.K,
                        dual_s=elapsed,
                        **score,
                    )
                )
        entry["rows"] = rows
        results.append(entry)
        print(
            name,
            seed,
            rows[-1]["dual_s"],
            score["pair_lower"],
            score["pair_upper"],
            flush=True,
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    trials = json.loads((BASE / "traces.json").read_text())
    result = {name + "-tree": evaluate(name, trials[name + "-tree"]) for name in GAMES}
    if args.check:
        saved = json.loads((BASE / "riccati.json").read_text())
        for tag, runs in result.items():
            for run, old in zip(runs, saved[tag], strict=True):
                for field in set(run) - {"rows"}:
                    if run[field] != old[field]:
                        raise ValueError(f"Changed {field} for {tag}")
                for row, ref in zip(run["rows"], old["rows"], strict=True):
                    if run["solver"] == "binary":
                        row["dual_s"] = ref["dual_s"]
                    for key, value in row.items():
                        np.testing.assert_allclose(
                            value, ref[key], atol=1e-10, rtol=1e-9
                        )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
