"""Achieved deviations in the bounded native simulators. These are lower bounds."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.amortized_security import Plan
from oslqg_bench.lq.security import HistoryPolicy
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .simulator_curves import NAMES


def joint_paths(plans, D, mass, policy=None, proposal=None):
    """Roll out together so P2 cannot distinguish identical completed histories.

    A proposal specifies one desired sequence per possible P1 path. Project it
    onto information sets using the conditional mean before each simultaneous move.
    The induced policy can use zero on any unreachable history.
    """
    if (policy is None) == (proposal is None):
        raise ValueError("Supply exactly one P2 strategy")
    U, V = np.zeros_like(plans), np.zeros_like(plans)
    actors = [Plan(z, D) for z in plans]
    for t in range(plans.shape[1]):
        groups = {}
        for j, u in enumerate(U):
            groups.setdefault(tuple(u[:t].ravel()), []).append(j)
        for ids in groups.values():
            v = (
                policy.action(U[ids[0], :t])
                if policy is not None
                else np.average(proposal[ids, t], axis=0, weights=mass[ids])
            )
            V[ids, t] = np.clip(v, -1, 1)
        for j, actor in enumerate(actors):
            U[j, t] = np.clip(actor.action(V[j, :t]), -1, 1)
    return U, V


def evaluate(task, engine, frame):
    seed = scenario(900001)[0]
    p, types, mass, plans, D = (
        frame[key] for key in ("prior", "types", "mass", "plans", "D")
    )
    pol = HistoryPolicy(frame["offset"], frame["gain"])
    count = 0
    descent = []
    moves = []

    def cost(i, u, v):
        nonlocal count
        x = engine.reset(seed, int(i))
        np.testing.assert_allclose(x, frame["x"], rtol=0, atol=1e-10)
        count += 1
        total = 0.0
        if len(u) != task.steps:
            raise ValueError("Expected a full command sequence")
        for t, (a, b) in enumerate(zip(u, v, strict=True)):
            x, done, _ = engine.advance(a, b)
            if done and t + 1 != task.steps:
                raise ArithmeticError("Simulator terminated before its fixed endpoint")
            total += task.cost(x, a, b, i, t + 1 == task.steps)
        moves.append(t + 1)
        return total

    U, V = joint_paths(plans, D, mass, policy=pol)

    def plays(u, v):
        return np.array([cost(i, a, b) for i, a, b in zip(types, u, v, strict=True)])

    base = plays(U, V)
    J = mass @ base
    # Current conditional P1 cost, then every supported pure sequence for that type.
    lo = np.bincount(types, weights=mass * base) / p
    initial = lo.copy()
    best = np.zeros_like(frame["U"])
    for j, i in enumerate(types):
        if base[j] <= lo[i]:
            lo[i] = base[j]
            best[i] = U[j]
    hi = J
    incumbent = V.copy()
    stages = []

    def test(u, v):
        nonlocal hi, incumbent
        u, v = np.clip(u, -1, 1), np.clip(v, -1, 1)
        for i, a in enumerate(u):
            b = np.clip([pol.action(a[:t]) for t in range(task.steps)], -1, 1)
            val = cost(i, a, b)
            if val < lo[i]:
                lo[i], best[i] = val, a
        val = mass @ plays(*joint_paths(plans, D, mass, proposal=v))
        if val > hi:
            hi, incumbent = val, v
        stages.append(float((hi - p @ lo) / 2))
        return val

    test(frame["U"], frame["V"])
    test(np.zeros_like(best), np.zeros_like(incumbent))
    # Same smooth directions for every checkpoint. Two-sided greedy search.
    rng = np.random.default_rng(20261213)

    def direction(shape):
        return np.repeat(
            rng.uniform(-1, 1, (shape[0], 3, shape[2])), (shape[1] + 2) // 3, axis=1
        )[:, : shape[1]]

    for scale in (0.5, 0.2, 0.08, 0.03, 0.01, 0.003):
        a, b = best.copy(), incumbent.copy()
        du, dv = scale * direction(a.shape), scale * direction(b.shape)
        test(a + du, b + dv)
        test(a - du, b - dv)
    if task.family == "flight":
        # Include vertical deviations for both players. All commands are
        # evaluated over the complete horizon, including after contact.
        for mode, a, b in (
            ("vertical", np.zeros_like(best), np.zeros_like(incumbent)),
            ("horizontal", best.copy(), incumbent.copy()),
        ):
            for speed in (0.4, 0.6, 0.8, 1.0):
                a[:, :, 2] = -speed
                b[:, :, 2] = -speed
                moves.clear()
                val = test(a, b)
                descent.append(
                    {
                        "mode": mode,
                        "speed": speed,
                        "p2_cost": val,
                        "p1_lengths": moves[: len(p)],
                        "p2_lengths": moves[len(p) :],
                    }
                )
    return {
        **({"descent": descent} if descent else {}),
        "episodes": count,
        "pair": J,
        "initial_by_type": initial.tolist(),
        "best_by_type": lo.tolist(),
        "p1_cost": p @ lo,
        "p2_cost": hi,
        "gain_p1": J - p @ lo,
        "gain_p2": hi - J,
        "lower_bound": stages[-1],
        "search": stages,
    }


def run(name, folder, shard=0, total=1):
    task = make_task(name)
    last = len(json.loads((folder / f"{name}.json").read_text())["rows"]) - 1
    points = sorted({0, last, *[2**j for j in range(last.bit_length())]})
    engine = make_engine(task)
    try:
        for j in points[shard::total]:
            with np.load(folder / f"{name}-{j}.npz", allow_pickle=False) as data:
                row = evaluate(task, engine, dict(data))
            (folder / f"{name}-{j}.native").write_text(
                json.dumps(dict(iteration=j, **row), allow_nan=False)
            )
            print(name, j, row["episodes"], row["lower_bound"], flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    args = parser.parse_args()
    run(args.name, args.folder, *args.shard)
