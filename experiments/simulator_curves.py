"""Simultaneous full-game response curves and bounded simulator deviations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.causal import causal_game, newton_policy, physical_policy
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame
from oslqg_bench.tasks import PlanningGame, make_task

from .feedback_security import cartpole_responses
from .fit_security import problem, replay
from .paired_updates import Disclosure, record
from .timing import corrections, terms

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/simulators"
NAMES = ("navigation", "cartpole", "flight-bullet", "flight-landing", "manipulation")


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
    x = np.array(json.loads((ROOT / "starts.json").read_text())[name])
    original = SequenceGame.condense(g, x)
    k = g.cfg.K
    n = k * original.du
    seq, D = original, np.zeros((n, n))
    if name in ("cartpole", "manipulation"):
        seq, D = causal_game(g, original)
    landing = name == "flight-landing"
    common = name not in ("cartpole", "flight-landing")
    if landing:
        tree = Disclosure(seq)
    if common:
        prefixes = list(splits(name))
        plans = {j: seq.shared_prefix(p, j) for j in set(prefixes)}
    folder.mkdir(exist_ok=True, parents=True)
    rows = []

    def save(j, frame):
        np.savez_compressed(folder / f"{name}-{j}.npz", **frame)

    last = None

    def observe(pol):
        nonlocal last
        j = len(rows)
        types, mass = np.arange(2), p
        if common:
            paths = plans[prefixes[min(j, len(prefixes) - 1)]]
        elif landing:
            types = np.array([0, 1, 0, 1])
            mass, paths = (
                tree.step(max(1e-12, 0.01 * 0.5**j))
                if j
                else tree.profile(tree.w, 0)[-2:]
            )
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
        if landing:
            rows[-1]["opening"] = tree.w.tolist()
        last = {
            "x": x,
            "prior": p,
            "types": types,
            "mass": mass,
            "plans": paths,
            "D": D,
            "offset": phys.offset,
            "gain": phys.gain,
            "U": U,
            "V": V,
        }
        if j == 0 or not j & (j - 1):
            save(j, last)

    if common:
        fit = seq.fit(p, callback=observe)
        assert fit.iterations + 1 == len(rows) and len(rows) >= len(prefixes)
    else:
        newton_policy(seq, p, active=[0, 1] if landing else None, callback=observe)
    save(len(rows) - 1, last)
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
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    solve(args.name, args.folder)
