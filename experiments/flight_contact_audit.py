"""Internal numerical diagnostic. Never aggregate these paths as trained results."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_history import FlightHistory, lifted
from oslqg_bench.lq.flight_pattern import Pattern
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


def probe(index):
    import pybullet

    task = make_task("flight-landing")
    start = scenario(900001)[0]
    tree = FlightHistory(task, [(0,) * 30, (1,) * 30, (0,) * 16 + (1,) * 14])
    m = np.array([[0.38, 0.01], [0.02, 0.46], [0.1, 0.03]])
    with closing(make_engine(task)) as engine:
        x = lifted(engine.reset(start, 0))
        observed = tree.play(x, m, np.zeros(tree.ushape), np.zeros(tree.vshape))
        result = Pattern(tree, observed).solve(m)
        record = result.rollout
        ids = tree.trace[index]
        z = np.c_[record.u[ids], record.v[ids]]
        direction = np.random.default_rng(731).normal(size=z.shape)
        direction[np.abs(z) > 0.97] = 0.0
        direction /= np.max(abs(direction))
        posterior = m[index] / m[index].sum()

        def play(h):
            engine.reset(start, 0)
            cost = 0.0
            contacts = []
            for k, a in enumerate(z + h * direction):
                if np.max(abs(a)) > 1:
                    raise ValueError("Outside command box")
                state, done, _ = engine.advance(a[:3], a[3:])
                if pybullet.getContactPoints(physicsClientId=engine.plant.CLIENT):
                    contacts.append(k + 1)
                cost += sum(
                    posterior[i] * task.cost(state, a[:3], a[3:], i, done or k == 29)
                    for i in range(2)
                )
                if done:
                    break
            return {"cost": float(cost), "moves": k + 1, "contact_moves": contacts}

        base = play(0.0)
        pairs = []
        for eps in 10.0 ** np.arange(-3.0, -17.0, -1.0):
            plus = play(eps)
            minus = play(-eps)
            repeat = play(0.0)
            pairs.append(
                {
                    "h": eps,
                    "plus": plus,
                    "minus": minus,
                    "repeat": repeat,
                    "central": (plus["cost"] - minus["cost"]) / (2 * eps),
                }
            )
        return {
            "index": index,
            "base": base,
            "pairs": pairs,
            "commands": z.tolist(),
            "direction": direction.tolist(),
            "posterior": posterior.tolist(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(probe, range(3)))
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    for row in rows:
        base = row["base"]["cost"]
        print(
            row["index"],
            row["base"]["contact_moves"],
            max(abs(p["repeat"]["cost"] - base) for p in row["pairs"]),
            max(
                abs(p[s]["cost"] - base)
                for p in row["pairs"]
                if p["h"] <= 1e-12
                for s in ("plus", "minus")
            ),
        )
