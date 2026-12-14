"""Replay recorded unilateral deviations with per-physics-step contact checks."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.flight_response_audit import MASS, MODES, PATHS, SEED
from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_stopped import FlightHistory
from oslqg_bench.tasks import make_task


def verify(engine, t, record):
    import pybullet as pb

    raw = pb.stepSimulation
    ticks = []

    def tick(*a, **kw):
        value = raw(*a, **kw)
        ticks.append(bool(pb.getContactPoints(physicsClientId=engine.plant.CLIENT)))
        return value

    u_table = record["best_u"]
    v_table = record["best_v"]
    states = record["best_states"]
    total = 0.0
    if np.max(np.abs(v_table)) > 1 or not np.isfinite(v_table).all():
        raise ArithmeticError("Invalid response")
    for l, path in enumerate(PATHS):
        for i in range(2):
            engine.reset(SEED, i)
            h = ()
            cost = 0.0
            for k, b in enumerate(path):
                v = v_table[t.response.index(h)]
                j = t.index[h + (b,)]
                u = u_table[j]
                matches = [
                    p
                    for p in t.edges
                    if p[:-1] == h and np.array_equal(u_table[t.index[p]], u)
                ]
                if (
                    matches != [h + (b,)]
                    or not np.isfinite(u).all()
                    or np.max(abs(u)) > 1
                ):
                    raise ArithmeticError("Invalid or ambiguous completed action")
                h = matches[0]
                with patch.object(pb, "stepSimulation", tick):
                    x, done, _ = engine.advance(u, v)
                np.testing.assert_array_equal(states[j], x)
                cost += t.task.cost(x, u, v, i, done or k == t.task.steps - 1)
                if done:
                    break
            if k + 1 != record["best_lengths"][l]:
                raise ArithmeticError("Incorrect stop")
            np.testing.assert_allclose(
                cost, record["best_path_cost"][l, i], atol=1e-12, rtol=0
            )
            total += MASS[l, i] * cost
    if len(ticks) != 40 * sum(record["best_lengths"]):
        raise ArithmeticError("Missing physics ticks")
    np.testing.assert_allclose(total, record["best_cost"], atol=1e-12, rtol=0)
    np.testing.assert_equal(np.max(record["costs"]), record["best_cost"].item())
    return {"cost": float(total), "ticks": len(ticks), "contacts": int(sum(ticks))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    report = {}
    for name in ["flight-bullet", "flight-landing"]:
        task = make_task(name)
        t = FlightHistory(task, PATHS, simultaneous=True)
        with closing(make_engine(task)) as engine:
            for mode in (*MODES, "feedback"):
                for i in (712, 713):
                    key = f"{name}-{mode}-{i}"
                    with np.load(folder / (key + ".npz")) as record:
                        report[key] = verify(engine, t, record)
    (folder / "replay.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )


if __name__ == "__main__":
    main()
