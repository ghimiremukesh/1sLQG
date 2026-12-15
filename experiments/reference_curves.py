"""Refit the simultaneous LQ reference curves in Figure 6 from their starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.full_horizon import coefficients
from oslqg_bench.lq.causal import causal_game, newton_policy, physical_policy
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame
from oslqg_bench.tasks import PlanningGame, make_task

from .fit_security import problem, replay

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/simulators"
NAMES = ("navigation", "cartpole", "flight-bullet", "manipulation")


def terms(game):
    """Return the complete-information data and the correction at full revelation."""
    P, r, c, gain, offset, d = coefficients(game, game.cfg.K)
    prev_P = torch.cat((game.Q[:1], P[:-1]))
    prev_r = torch.cat((game.q[None], r[:-1]))
    hu = game.cfg.tau * game.R[0] + game.B1.T @ prev_P @ game.B1
    f = (prev_r[:, 1] - prev_r[:, 0]) @ game.B1
    # When v must be shared, only the difference in u responds to the signal.
    du = 0.5 * (f * torch.linalg.solve(hu, f.unsqueeze(-1)).squeeze(-1)).sum(-1)
    return (P, r, c, gain, offset, d), d - du


def corrections(fraction, d, reveal):
    """Ordered by moves remaining. fraction = squared split strength."""
    old = d.new_zeros(())
    rows = []
    for a, b, t in zip(d, reveal, fraction, strict=True):
        old = (1 - t) * (old + a) + t * b
        rows.append(old)
    return torch.stack(rows)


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


def splits(name):
    """Projected simultaneous variance updates, starting at full revelation."""
    task = make_task(name)
    game = PlanningGame(task, task.steps, "cpu").double()
    for key in ("A", "B1", "B2", "Q", "q", "c", "R", "S"):
        getattr(game, key).copy_(torch.tensor(getattr(task, key)))
    data, reveal = terms(game)
    d = data[-1]
    t = torch.ones_like(d)
    for _ in range(task.steps + 1):
        indices = np.flatnonzero(t.detach().numpy()[::-1])
        yield int(indices[0]) if len(indices) else task.steps
        loss = corrections(t.requires_grad_(), d, reveal).mean()
        grad = torch.autograd.grad(loss, t)[0]
        y = (t.detach() - grad.sign()).clamp(0, 1)
        if torch.equal(y, t):
            return
        t = y


def solve(name, folder):
    g, _, p = problem(name)
    archive = json.loads((ROOT / f"{name}.json").read_text())
    x = np.array(archive["initial"])
    np.testing.assert_allclose(p, archive["prior"])
    original = SequenceGame.condense(g, x)
    k = g.cfg.K
    n = k * original.du
    seq, D = original, np.zeros((n, n))
    if name in ("cartpole", "manipulation"):
        seq, D = causal_game(g, original)
    common = name != "cartpole"
    if common:
        prefixes = list(splits(name))
        plans = {j: seq.shared_prefix(p, j) for j in set(prefixes)}
    folder.mkdir(exist_ok=True, parents=True)
    rows = []

    def observe(pol):
        j = len(rows)
        types, mass = np.arange(2), p
        if common:
            paths = plans[prefixes[min(j, len(prefixes) - 1)]]
        else:
            paths = seq._recover(p, seq.best_response(pol)[1], 1e-5)
        np.testing.assert_allclose(
            np.bincount(types, weights=mass), p, rtol=0, atol=1e-13
        )
        expanded = SequenceGame(seq.matrix[types], k, seq.du, seq.dv)
        B, V = expanded.worst_cost(mass, paths, controls=True)
        phys = physical_policy(pol, D)
        sig, U = original.best_response(phys)
        if name == "cartpole":
            exact, upper = cartpole_responses(g, x, p, D, phys, types, mass, paths)
            np.testing.assert_allclose(
                np.r_[exact, upper], np.r_[sig, B], atol=1e-9, rtol=0
            )
            sig, B = exact, upper
        J = 0.0
        for i, w, z, v in zip(types, mass, paths, V, strict=True):
            vs = np.stack([pol.action(z[:t]) for t in range(k)])
            u = (z.ravel() + D @ vs.ravel()).reshape(k, -1)
            np.testing.assert_allclose(
                [phys.action(u[:t]) for t in range(k)], vs, atol=1e-10, rtol=0
            )
            J += w * replay(g, x, phys, u, i)
        # Replay maximizing and minimizing actions under the original dynamics.
        br = 0.0
        dummy = np.zeros_like(phys.gain)
        for i, w, z, v in zip(types, mass, paths, V, strict=True):
            u = (z.ravel() + D @ v.ravel()).reshape(k, -1)
            br += w * replay(g, x, HistoryPolicy(v, dummy), u, i)
        np.testing.assert_allclose(br, B, atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            [replay(g, x, phys, u, i) for i, u in enumerate(U)], sig, atol=1e-9, rtol=0
        )
        record(rows, B, J, p @ sig)
        rows[-1]["paths"] = len(paths)
        if common:
            rows[-1]["common_moves"] = prefixes[min(j, len(prefixes) - 1)]

    if common:
        fit = seq.fit(p, callback=observe)
        assert fit.iterations + 1 == len(rows) and len(rows) >= len(prefixes)
    else:
        newton_policy(seq, p, callback=observe)
    # The optimizer may take a different number of steps with a different
    # BLAS library. Check endpoint costs without imposing an iteration count.
    for idx in (0, -1):
        for field in ("br_p1", "pair", "br_p2"):
            np.testing.assert_allclose(
                rows[idx][field], archive["rows"][idx][field], rtol=0, atol=1e-9
            )
    result = {
        "game": name,
        "horizon": k,
        "initial": x.tolist(),
        "prior": p.tolist(),
        "rows": rows,
    }
    (folder / f"{name}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(name, len(rows) - 1, rows[0], rows[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--game", choices=NAMES)
    args = parser.parse_args()
    if args.output.resolve() == ROOT.resolve():
        parser.error("Choose a directory outside the reference archive")
    torch.set_num_threads(1)
    for name in [args.game] if args.game else NAMES:
        solve(name, args.output)
