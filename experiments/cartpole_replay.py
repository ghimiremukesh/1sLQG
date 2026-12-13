"""Recompute response costs on all realized CartPole branches in PyBullet."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine

from .cartpole_deviation import restore


def replay(checkpoint, report):
    import pybullet as pb

    rec = json.loads(report.read_text())
    x, law = restore(checkpoint, rec["iteration"], rec["delta"])
    root = law.root
    index = int(np.argmax([r["cost"] for r in rec["trials"]]))
    with np.load(report.with_suffix(".npz"), allow_pickle=False) as d:
        commands = d["commands"][index]
    if (
        commands.shape != (len(root.parents), 1)
        or not np.isfinite(commands).all()
        or abs(commands).max() > 1.0
    ):
        raise ValueError("Invalid replay commands")
    env = make_engine(root.task)
    states = {(): x}
    stopped = set()
    total = 0.0
    edges = 0
    shifted = 0.0
    masses = []
    try:
        for j, h in enumerate(root.parents):
            if h in stopped or h not in states:
                continue
            y = states[h]
            a = law.decide(y, h)
            v = commands[j]
            # P2 sees the completed history h only. The same command is
            # applied to both transitions out of this physical state.
            for label, u in a.actions.items():
                if not np.isfinite(u).all() or abs(u).max() > 1.0:
                    raise ArithmeticError("Invalid physical control")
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
                z, done, _ = env.advance(u, v)
                e = h + (label,)
                states[e] = z.copy()
                edges += 1
                m = law.mass[root.groups[e]].sum(0)
                if label in a.shifted:
                    shifted += m.sum()
                last = done or len(e) == root.depth
                if last:
                    stopped.add(e)
                    masses.append(m)
                total += sum(
                    w * root.task.cost(z, u, v, i, last) for i, w in enumerate(m)
                )
    finally:
        env.close()
    np.testing.assert_allclose(np.sum(masses, 0), law.mass.sum(0), rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(total, rec["worst"], rtol=0, atol=1.0e-11)
    return {
        "cost": float(total),
        "error": float(total - rec["worst"]),
        "edges": edges,
        "expected_shifts": float(shifted),
        "leaves": len(stopped),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("reports", nargs="+", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(exist_ok=True, parents=True)
    for report in a.reports:
        name = report.stem.rsplit("-", 1)[0]
        result = replay(a.folder / (name + ".npz"), report)
        print(report.stem, result, flush=True)
        (a.output / report.name).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
