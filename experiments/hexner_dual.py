"""Train a finite P2 feedback tree, then score against balanced Hexner."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from oslqg_bench.lq.dual_tree import DualTree, FeedbackTree
from oslqg_bench.lq.games.hexner_game import HexnerGame, HexnerParams
from oslqg_bench.lq.security import SequenceGame
from tools.hexner_reference import simultaneous_path

from .fit_security import problem, replay


def fit(k=10, atoms=1, seed=0, effort_scale=1.0):
    g, x, p = problem("hexner", k)
    g = HexnerGame(g.cfg, HexnerParams(R1_scale=effort_scale, R2_scale=effort_scale))
    seq = SequenceGame.condense(g, x)
    tree, stages = DualTree(seq, p, [atoms] * k).fit(seed=seed)
    return g, x, p, tree, stages


class BoundedHexner:
    """Project the implied targets of a virtual policy, keeping both trajectories."""

    def __init__(self, policy, game, initial):
        self.policy = policy
        k, dt = game.cfg.K, game.cfg.tau
        self.b = (k - np.arange(k) - 0.5) * dt**2
        tail = np.cumsum(self.b[::-1] ** 2)[::-1]
        self.gain = self.b[:, None] / (
            dt * game.S[0].diag().numpy() / 2 + tail[:, None]
        )
        self.start = initial[4:6] + k * dt * initial[6:]
        if np.any(np.abs(self.start) > 1):
            raise ValueError("Expected normalized initial projected position")
        self.limit = float(2 * self.gain.max())

    def action(self, history):
        # A frozen leaf can be extended with arbitrary future labels.
        raw = self.start.copy()
        actual = raw.copy()
        for j in range(len(history) + 1):
            v = self.policy.action(history[:j])
            target = np.clip(raw + v / self.gain[j], [0.0, -1.0], [0.0, 1.0])
            out = self.gain[j] * (target - actual)
            raw += self.b[j] * v
            actual += self.b[j] * out
        return out


def contingent_response(seq, tree):
    """Independent sparse quadratic over every observable contingent P1 plan."""
    # Use reverse time numbering so elimination of siblings creates no fill
    # between subtrees. Decisions on coincident label prefixes are shared.
    counts = [a.size if tree.timing == "lower" else len(a) for a in tree.probabilities]
    offsets = np.cumsum(counts[::-1])[::-1] - counts
    n = seq.steps * seq.du
    size = sum(counts) * seq.du
    blocks, indices = [], []
    for path in itertools.product(*(range(w.shape[1]) for w in tree.probabilities)):
        node, weight = 0, 1.0
        ids = []
        for a, w, start in zip(path, tree.probabilities, offsets, strict=True):
            weight *= w[node, a]
            child = node * w.shape[1] + a
            index = child if tree.timing == "lower" else node
            ids.extend((start + index) * seq.du + np.arange(seq.du))
            node = child
        policy = tree.leaf(path)
        T = np.vstack(
            [
                np.eye(n + 1)[:n],
                np.c_[policy.gain.reshape(-1, n), policy.offset.ravel()],
                np.eye(n + 1)[-1],
            ]
        )
        blocks.append(weight * (T.T @ seq.matrix @ T))
        indices.append([*ids, size])
    ids = np.asarray(indices)
    rows = np.repeat(ids, n + 1, axis=1).ravel()
    cols = np.tile(ids, (1, n + 1)).ravel()
    values = []
    for data in np.stack(blocks, axis=1):
        H = coo_matrix((data.ravel(), (rows, cols)), shape=(size + 1, size + 1)).tocsc()
        H = (H + H.T) * 0.5
        d = H[:size, size].toarray().ravel()
        lu = splu(
            H[:size, :size].tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"Equil": False},
        )
        if not np.array_equal(lu.perm_r, lu.perm_c) or np.any(lu.U.diagonal() <= 0):
            raise ArithmeticError("Expected positive definite plan Hessian")
        values.append((H[size, size] - d @ lu.solve(d)) / 2)
    return np.array(values), int(size)


def score(g, x, p, tree):
    """Use the analytical paths only after fitting. Audit all leaf policies."""
    k = g.cfg.K
    seq = SequenceGame.condense(g, x)
    effort = np.stack([g.R[0].diag().numpy(), g.S[0].diag().numpy()]) / 2
    ref = [
        simultaneous_path(np.linspace(0.0, 1.0, k + 1), x, 2 * i - 1, effort)
        for i in range(2)
    ]
    U = np.stack([a["u_traj"] for a in ref])
    upper = seq.worst_cost(p, U)
    independent, size = contingent_response(seq, tree)
    np.testing.assert_allclose(independent, tree.security, atol=1e-10, rtol=0)
    lower = float(p @ tree.security)
    error = residual = action_bound = projected_error = 0.0
    clairvoyant = np.zeros_like(p)
    total = 0.0
    realized = np.zeros_like(p)
    # Giving P1 even the future labels is a stronger deviation. The condensed
    # single-path Hessians must be positive definite for this extra check.
    for path in itertools.product(*(range(w.shape[1]) for w in tree.probabilities)):
        policy = tree.leaf(path)
        bounded = BoundedHexner(policy, g, x)
        sigma, br = seq.best_response(policy)
        node, weight = 0, 1.0
        for a, w in zip(path, tree.probabilities, strict=True):
            weight *= w[node, a]
            node = node * w.shape[1] + a
        total += weight
        clairvoyant += weight * sigma
        action_bound = max(
            action_bound,
            float((np.abs(policy.offset) + 16 * np.abs(policy.gain).sum((2, 3))).max()),
        )
        for i, u in enumerate(U):
            v = np.stack([policy.action(u[:j]) for j in range(k)])
            error = max(error, float(np.abs(v - ref[i]["v_traj"]).max()))
            projected = np.stack([bounded.action(u[:j]) for j in range(k)])
            projected_error = max(
                projected_error, float(np.abs(projected - ref[i]["v_traj"]).max())
            )
            residual = max(
                residual, abs(float(sigma[i]) - replay(g, x, policy, br[i], i))
            )
            realized[i] += weight * replay(g, x, policy, u, i)
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-11)
    if (
        np.any(clairvoyant > tree.security + 1e-9)
        or np.any(tree.security > realized + 1e-9)
        or p @ realized > upper + 1e-9
        or residual > 1e-9
    ):
        raise ArithmeticError("Inconsistent response or dynamics replay")
    return {
        "steps": k,
        "contingent_variables_per_type": size,
        "independent_typewise": independent.tolist(),
        "leaves": int(np.prod([a.shape[1] for a in tree.probabilities])),
        "typewise": tree.security.tolist(),
        "centered_dual": (tree.security - lower).tolist(),
        "lower": lower,
        "upper": upper,
        "gap": upper - lower,
        "realized": float(p @ realized),
        "clairvoyant_lower": float(p @ clairvoyant),
        "max_on_path_error": error,
        "max_response_replay_error": residual,
        "max_abs_v_over_box16": action_bound,
        "projected_abs_v_bound": bounded.limit,
        "projected_on_path_error": projected_error,
        "max_abs_reference_u": float(np.abs(U).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--atoms", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--half-effort", action="store_true")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path)
    files.add_argument("--load", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scale = 0.5 if args.half_effort else 1.0
    if args.load:
        tree = FeedbackTree.load(args.load)
        g, x, p = problem("hexner", len(tree.rows))
        g = HexnerGame(g.cfg, HexnerParams(R1_scale=scale, R2_scale=scale))
    else:
        g, x, p, tree, stages = fit(args.steps, args.atoms, args.seed, scale)
    report = score(g, x, p, tree)
    report.update(effort_scale=scale)
    if not args.load:
        report.update(stages=stages, seed=args.seed)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("xb") as stream:
            tree.save(stream)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
