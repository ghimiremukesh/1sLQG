"""Reconstruct saved attacks and replay every recorded edge in headless Bullet."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.cartpole_response import Response
from oslqg_bench.lq.cartpole_signals import CartPoleFeedback

from .amortized_security import TEST, contexts
from .cartpole_amortized import load
from .cartpole_transfer import baseline


def replay(env, t, x, m, commands, states, actions):
    """Restore the recorded parent state, then call the unmodified gym step."""
    import pybullet as pb

    np.testing.assert_array_equal(states[0], x)
    if (
        commands.shape != (len(t.parents), 1)
        or not np.isfinite(commands).all()
        or abs(commands).max() > 1
    ):
        raise ValueError("Invalid commands")
    expected = np.zeros_like(states, dtype=bool)[:, 0]
    expected[0] = True
    reached = np.zeros(2)
    total = 0.0
    error = 0.0
    edges = 0
    for j, h in enumerate(t.parents):
        if not expected[j]:
            continue
        y = states[j]
        for e in t.children[h]:
            i = t.index[e]
            if edges % 200 == 0:
                env.reset(17, 0)
            plant = env.plant
            for k in range(2):
                pb.resetJointState(
                    plant.CARTPOLE_ID,
                    k,
                    y[2 * k],
                    y[2 * k + 1],
                    physicsClientId=plant.PYB_CLIENT,
                )
            plant.state = y.copy()
            u = actions[i : i + 1]
            if not abs(u[0]) <= 1.0:
                raise ValueError("Invalid action")
            z, done, _ = env.advance(u, commands[j])
            diff = abs(z - states[i]).max()
            if not diff <= 1e-11:
                raise ArithmeticError(f"Simulator transition discrepancy {diff}")
            error = max(error, diff)
            edges += 1
            masses = m[t.groups[e]].sum(0)
            last = done or len(e) == t.depth
            if last:
                reached += masses
            else:
                expected[i] = True
            total += sum(
                w * t.task.cost(z, u, commands[j], k, last)
                for k, w in enumerate(masses)
            )
    np.testing.assert_allclose(reached, m.sum(0), atol=1e-12, rtol=0)
    if edges != np.isfinite(actions).sum():
        raise ArithmeticError("Incorrect stopping rule")
    return float(total), float(error), edges


def verify(job):
    folder, case_dir, indices = job
    torch.set_num_threads(1)
    X, P = contexts("cartpole", 64, TEST)
    meta = json.loads((case_dir / f"{indices[0]}.json").read_text())
    arm, kind, seed = meta["arm"], meta["kind"], meta["seed"]
    if kind == "net":
        net, s, t = load(folder / f"{arm}-{seed}.npz", meta["iteration"])
    else:
        t = baseline(arm, kind)
    env = make_engine(t.task)
    rows = []
    try:
        for j in indices:
            rec = json.loads((case_dir / f"{j}.json").read_text())
            if rec.get("failure"):
                raise ArithmeticError(rec["failure"])
            if rec["case"] != j or any(
                rec[k] != meta[k]
                for k in (
                    "arm",
                    "kind",
                    "seed",
                    "scale",
                    "delta",
                    "iteration",
                    "budget",
                )
            ):
                raise ValueError("Mismatched protocol")
            x, p = rec["scale"] * X[j], P[j]
            np.testing.assert_array_equal(x, rec["x"])
            np.testing.assert_array_equal(p, rec["prior"])
            if kind == "net":
                with torch.no_grad():
                    m = s.masses(net(torch.tensor(x), torch.tensor(p)), p).numpy()
            else:
                m = np.diag(p) if kind == "immediate" else p[None, :]
            with np.load(case_dir / f"{j}.npz", allow_pickle=False) as arrays:
                np.testing.assert_allclose(m, arrays["mass"], atol=1e-14, rtol=0)
                commands = arrays["commands"]
                r = Response(CartPoleFeedback(t, m, rec["delta"])).evaluate(x, commands)
                for key in ("states", "actions"):
                    np.testing.assert_allclose(
                        getattr(r, key), arrays[key], atol=1.0e-10, rtol=0
                    )
            v, err, edges = replay(env, t, x, m, commands, r.states, r.actions)
            np.testing.assert_allclose(
                [v, r.cost, max(a["cost"] for a in rec["trials"])],
                rec["cost"],
                atol=1e-11,
                rtol=0,
            )
            rows.append(
                {
                    "policy": case_dir.name,
                    "case": j,
                    "edges": edges,
                    "state_error": err,
                    "cost_error": abs(v - rec["cost"]),
                }
            )
    finally:
        env.close()
    print(case_dir.name, indices[0], sum(r["edges"] for r in rows), flush=True)
    return rows


def run(folder, data, output, workers):
    dirs = sorted(
        (d for d in data.iterdir() if d.is_dir()),
        key=lambda d: (not d.name.endswith("net-0"), d.name),
    )
    if len(dirs) != 28:
        raise ValueError("Expected 20 networks and 8 baselines")
    jobs = []
    for d in dirs:
        width = 8 if d.name.endswith("net-0") else 16 if "-net-" in d.name else 64
        jobs.extend((folder, d, list(range(i, i + width))) for i in range(0, 64, width))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(verify, jobs) for r in group]
    if len(rows) != 64 * 28:
        raise ArithmeticError("Incomplete replay")
    output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(
        len(rows),
        sum(r["edges"] for r in rows),
        max(r["state_error"] for r in rows),
        max(r["cost_error"] for r in rows),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    run(**vars(ap.parse_args()))
