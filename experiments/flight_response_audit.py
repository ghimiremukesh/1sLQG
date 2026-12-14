"""Diagnostic only. Test whether local flight candidates resist changes to stopping time."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_pattern import Pattern, initialize_pattern
from oslqg_bench.lq.flight_response import NativeLaw, response_search
from oslqg_bench.lq.flight_stopped import FlightHistory, lifted
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

PATHS = [(0,) * 30, (1,) * 30, (0,) * 16 + (1,) * 14]
MASS = np.array([[0.38, 0.01], [0.02, 0.46], [0.10, 0.03]])
SEED = scenario(900001)[0]
MODES = ("continue", "mixed", "early")


def candidate(job):
    name, mode = job
    task = make_task(name)
    t = FlightHistory(task, PATHS)
    with closing(make_engine(task)) as e:
        x = lifted(e.reset(SEED, 0))
    v = np.zeros(t.vshape)
    if mode == "early":
        v[:, 2] = -0.98
    if mode == "mixed":
        v[[h[0] == 0 for h in t.edges], 2] = -0.85
    r = t.play(x, MASS, np.zeros(t.ushape), v)
    if mode == "continue":
        q = Pattern(t, r).solve(MASS)
    else:
        landing = name == "flight-landing"
        p, _ = initialize_pattern(t, r, MASS, sweeps=1 if landing else 3)
        q = p.solve(
            MASS, budget=350, proximal=12.0 if landing else 1.0, initialize=True
        )
    return q.rollout


def audit(job):
    name, mode, trial, records, folder, pairs = job
    task = make_task(name)
    t = FlightHistory(task, PATHS, simultaneous=True)
    law = NativeLaw(t, MASS)
    linear = law.linear_feedback()

    def policy(x, h, past):
        if mode == "feedback":
            return linear(x, h, past)
        group = law.children[h]
        r = records[mode]
        if not r.live[group].any():
            return linear(x, h, past)
        if not r.live[group].all():
            raise ArithmeticError("Incomplete sibling set")
        return r.u[group]

    # The conditional mean is feasible. It is merely a search initialization.
    def project(r):
        return np.array(
            [
                np.average(r.v[g], axis=0, weights=law.reach[g].sum(1))
                if r.live[g].all()
                else np.zeros(3)
                for g in law.children.values()
            ]
        )

    templates = [project(records[m]) for m in MODES]
    starts = [
        *templates,
        np.zeros(t.vshape),
        np.tile([0.0, 0.0, -1.0], (len(t.response), 1)),
    ]
    starts.extend(
        np.column_stack([v[:, :2], np.full(len(v), z)])
        for v in templates
        for z in (-1.0, -0.85, 0.0)
    )
    with closing(make_engine(task)) as e:
        result = response_search(
            law, e, SEED, policy, starts, pairs=pairs, rng=np.random.default_rng(trial)
        )
    key = f"{name}-{mode}-{trial}"
    np.savez_compressed(
        folder / (key + ".npz"),
        costs=result.costs,
        lengths=result.lengths,
        contacts=result.contacts,
        **{"best_" + k: v for k, v in vars(result.best).items()},
    )
    row = {
        "key": key,
        "starts": result.costs[: len(starts)].tolist(),
        "best": result.best.cost,
        "lengths": result.best.lengths.tolist(),
        "contacts": int(result.best.contacts.sum()),
        "evaluations": len(result.costs),
    }
    print(key, row["best"], row["lengths"], row["contacts"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=60)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    names = ["flight-bullet", "flight-landing"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        inputs = [(name, mode) for name in names for mode in MODES]
        records = {name: {} for name in names}
        for (name, mode), r in zip(inputs, pool.map(candidate, inputs), strict=True):
            records[name][mode] = r
            np.savez_compressed(
                args.folder / f"{name}-{mode}.npz", u=r.u, v=r.v, live=r.live
            )
        rows = list(
            pool.map(
                audit,
                [
                    (name, mode, i, records[name], args.folder, args.pairs)
                    for name in names
                    for mode in (*MODES, "feedback")
                    for i in (712, 713)
                ],
            )
        )
    (args.folder / "summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + chr(10)
    )


if __name__ == "__main__":
    main()
