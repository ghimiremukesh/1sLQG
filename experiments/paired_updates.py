"""Best responses to the current two policies, before training and after every update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import exploitability as audit
from .feedback_security import upper_bound
from .fit_landing_switch import fit
from .fit_security import SequenceGame, problem
from .landing_pair import SCALE, infimum, verify
from .lq_audit import reference

# Fixed after an exploratory search. No final gains or probabilities are loaded.
KNOTS = np.array(
    [
        -0.62132,
        2.31192,
        2.89857,
        3.04524,
        3.19190,
        3.77855,
        5.24517,
        7.44511,
        9.27839,
        10.23170,
        10.37836,
        10.52502,
        11.84498,
        14.04492,
    ]
)


def record(rows, B, J, L):
    if not np.isfinite([B, J, L]).all() or J - L < -1e-10 or B - J < -1e-10:
        raise ArithmeticError((B, J, L))
    rows.append(
        {
            "iteration": len(rows),
            "br_p2": B,
            "pair": J,
            "br_p1": L,
            "gain_p1": J - L,
            "gain_p2": B - J,
            "nash_conv": B - L,
            "exploitability": (B - L) / 2,
        }
    )


class Disclosure:
    """Two signals with site disclosure three or two moves from the end."""

    def __init__(self, seq):
        k = seq.steps
        self.steps = k
        nodes = {}
        ids = []
        for j in range(4):
            signal, site = divmod(j, 2)
            t = k - 3 + signal

            def key(player, k, signal=signal, site=site, t=t):
                if player == 1 and k == 0:
                    return ("opening",)
                return (player, k, signal, site if k >= t + player else None)

            ids.append(
                [
                    nodes.setdefault(key(player, k), len(nodes))
                    for player in range(2)
                    for k in range(self.steps)
                ]
            )
        indices = (3 * np.array(ids)[:, :, None] + np.arange(3)).reshape(4, -1)
        self.idx = indices[:, : 3 * k]
        n = 3 * len(nodes)
        T = np.eye(n + 1)[np.c_[indices, [n] * 4]]
        self.H = T.transpose(0, 2, 1) @ seq.matrix[[0, 1, 0, 1]] @ T
        self.w = np.array([0.25, 0.75])

    def profile(self, w, mu):
        mass = np.r_[w, 1 - w] * 0.5
        M = np.tensordot(mass, self.H, axes=1)
        y = np.r_[np.linalg.solve(M[:-1, :-1], -M[:-1, -1]), 1.0]
        value = y @ M @ y / 2 - mu * np.log(w * (1 - w)).sum()
        D = (self.H[:2] - self.H[2:]) @ y * 0.5
        grad = D @ y / 2 - mu * (1 / w - 1 / (1 - w))
        hess = -D[:, :-1] @ np.linalg.solve(M[:-1, :-1], D[:, :-1].T) + mu * np.diag(
            1 / w**2 + 1 / (1 - w) ** 2
        )
        return value, grad, hess, mass, y[self.idx].reshape(4, self.steps, 3)

    def step(self, mu):
        # One damped Newton update on the profiled P1 problem per P2 update.
        f, g, H, mass, paths = self.profile(self.w, mu or 0.0)
        if mu is not None:
            H += np.eye(2) * max(0, 1e-4 - np.linalg.eigvalsh(H)[0])
            d = np.linalg.solve(H, g)
            for k in range(40):
                a = 0.5**k
                new = self.w - a * d
                if np.min(new) <= 0 or np.max(new) >= 1:
                    continue
                trial = self.profile(new, mu)
                if trial[0] <= f - 1e-4 * a * g @ d:
                    self.w = new
                    mass, paths = trial[-2:]
                    break
        return mass, paths


def landing_lower(seq, knots, laws):
    """Eliminate the other 29 controls for every piece and type."""
    T = np.zeros((len(laws), 61, 31))
    T[:, :30, :30] = np.eye(30)
    T[:, 30:60] = laws[:, :, np.r_[1:31, 0]]
    T[:, -1, -1] = 1
    H = T.transpose(0, 2, 1)[:, None] @ seq.matrix @ T[:, None] / 2
    D = H[:, :, 1:30, 1:30]
    C = H[:, :, 1:30, :][:, :, :, [0, 30]]
    np.linalg.cholesky(D)
    S = H[:, :, [0, 30], :][:, :, :, [0, 30]] - C.transpose(
        0, 1, 3, 2
    ) @ np.linalg.solve(D, C)
    limits = [None, *knots, None]
    return np.mean(
        [
            min(infimum(M, limits[j], limits[j + 1]) for j, M in enumerate(type_blocks))
            for type_blocks in S.swapaxes(0, 1)
        ]
    )


def landing(output):
    g, x, p = problem("landing")
    seq = SequenceGame.condense(g, x)
    p1 = Disclosure(seq)
    rows = []

    def observe(laws, mu):
        mass, paths = p1.step(mu)
        types = np.array([0, 1, 0, 1])
        B = upper_bound(seq, p, types, mass, paths)
        L = landing_lower(seq, KNOTS, laws)
        J = 0.0
        for i, m, u in zip(types, mass, paths.reshape(4, 30), strict=True):
            v = laws[np.searchsorted(KNOTS, u[0])] @ np.r_[1, u]
            z = np.r_[u, v, 1]
            J += m * (z @ seq.matrix[i] @ z) / 2
        record(rows, B, J, L)
        rows[-1].update(probabilities=p1.w.tolist(), barrier=mu)

    laws = fit(seq, p, knots=KNOTS, stages=11, callback=observe)
    mass, plans = p1.profile(p1.w, 0.0)[-2:]
    raw = {
        key: np.rint(a * SCALE).astype(np.int64).tolist()
        for key, a in {
            "plans": plans.reshape(4, 30),
            "mass": mass[:, None],
            "knots": KNOTS[:, None],
            "laws": laws.reshape(-1, 31),
        }.items()
    }
    path = output / "landing-pair.json"
    path.write_text(json.dumps(raw).replace("], [", "],\n[") + "\n")

    cert = verify(path)
    np.testing.assert_allclose(
        [cert["upper"], cert["lower"]],
        [rows[-1]["br_p2"], rows[-1]["br_p1"]],
        atol=1e-10,
        rtol=0,
    )
    return rows


def coupled():
    game, p, x = audit.coupled_game()
    g, _, _ = problem("coupled")
    seq = SequenceGame.condense(g, x)
    ct = audit.ct
    z = np.random.default_rng(20261207).normal(scale=0.15, size=(7, 2, 2))
    rows = []

    def objective(z):
        return ct.value(ct.build_tree(game, z, p), x)

    def observe(policy):
        nonlocal z
        if rows:
            z = ct.projected_backtracking(objective, z, 3.0, iterations=1)[0]
        tree = ct.build_tree(game, z, p)
        B, cap = audit.response(tree, x.item(), audit.DELTA)
        np.testing.assert_allclose(B, cap, atol=1e-10, rtol=0)
        J = audit.play(
            tree,
            x.item(),
            lambda j, u: policy.action(np.asarray(u).reshape(-1, 1)).item(),
            audit.DELTA,
            history=True,
        )
        L = p @ seq.best_response(policy)[0]
        record(rows, B, J, L)

    pair = seq.fit(p, callback=observe)
    # The P2 solver has its own stopping rule. Its current policy remains
    # in force through any remaining projected steps.
    while len(rows) < 101:
        observe(pair.p2)
    return rows


def posterior_levels(logits, prior=(0.5, 0.5)):
    prob = logits.softmax(-1)
    mass = logits.new_tensor([list(prior)])
    levels = []
    for k in range(10):
        child = (mass[:, :, None] * prob[k, : 2**k]).transpose(1, 2).reshape(-1, 2)
        mean = (mass[:, 1] - mass[:, 0]) / mass.sum(1)
        next_mean = (child[:, 1] - child[:, 0]) / child.sum(1)
        levels.append((child, mean, next_mean))
        mass = child
    return levels


def hexner_payoffs(seq, levels, policy, initial=None):
    # Enumerate all terminal histories. In this decoupled model, P1 tracks
    # the posterior mean after each signal. A responding P2 tracks the
    # mean available before it. Horizontal offsets distinguish equal actions.
    leaves = np.arange(1024)
    b = (9.5 - np.arange(10)) * 0.01
    tail = np.cumsum(b[::-1] ** 2)[::-1]
    gain = b[:, None] / (tail[:, None] + 0.1 * np.array([0.05, 0.025, 0.1]))
    if initial is None:
        initial = [-1, 0, 0, 0, 1, 0, 0, 0]
    state = np.array(initial, dtype=float).reshape(2, 4)
    z = np.tile((state[:, :2] + state[:, 2:]).ravel(), (1024, 1))
    U, V = [], []
    for k, (mass, m, nxt) in enumerate(levels):
        child = leaves >> (9 - k)
        u = np.stack(
            [-gain[k, 0] * z[:, 0], gain[k, 1] * (nxt[child] - z[:, 1])], axis=1
        )
        shift = (child % 2 == 1) & (
            gain[k, 1] * np.abs(nxt[child] - nxt[child ^ 1]) <= audit.DELTA
        )
        u[shift, 0] += 3 * audit.DELTA
        v = np.stack(
            [-gain[k, 0] * z[:, 2], gain[k, 2] * (m[child // 2] - z[:, 3])], axis=1
        )
        U.append(u)
        V.append(v)
        z += b[k] * np.c_[u, v]
    U, V = np.hstack(U), np.hstack(V)
    played = policy.offset.ravel() + U @ policy.gain.reshape(20, 20).T

    def value(controls):
        Y = np.c_[U, controls, np.ones(len(U))]
        return float(
            sum(
                mass[:, i] @ np.sum(Y * (Y @ H), axis=1) / 2
                for i, H in enumerate(seq.matrix)
            )
        )

    return value(V), value(played)


def hexner():
    g, x, p = problem("hexner")
    seq = SequenceGame.condense(g, x)
    logits = torch.tensor(
        np.random.default_rng(20261207).normal(scale=0.15, size=(10, 512, 2, 2)),
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([logits], lr=0.03)
    _, wp, _ = reference(10)
    rows = []

    def observe(policy):
        if rows:
            optimizer.zero_grad()
            loss = sum(
                wp[j] * (mass.sum(1) @ (nxt - m.repeat_interleave(2)).square())
                for j, (mass, m, nxt) in enumerate(posterior_levels(logits))
            )
            loss.backward()
            optimizer.step()
        levels = [
            tuple(x.numpy() for x in level)
            for level in posterior_levels(logits.detach())
        ]
        B, J = hexner_payoffs(seq, levels, policy)
        L = p @ seq.best_response(policy)[0]
        record(rows, B, J, L)

    seq.fit(p, callback=observe)
    return rows


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = {}
    for fn in [coupled, hexner, landing]:
        data[fn.__name__] = rows = fn(output) if fn is landing else fn()
        print(fn.__name__, len(rows), rows[0], rows[-1], flush=True)
        (output / "paired.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    audit.plot(data, output)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/paired"))
    run(parser.parse_args().output)
