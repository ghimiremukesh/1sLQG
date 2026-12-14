"""One unilateral switch per path, chosen by backward induction on public history."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_bundle import rollout
from .lift_full_probe import load


def cut(t, change, depths):
    # change[d,p,e] is the reach-weighted gain at e from adopting
    # continuation p on the subtree beginning at depth d.
    child = np.zeros(t.n)
    take = np.full(t.n, -1, int)
    for e in reversed(range(t.n)):
        d = t.depth[e]
        if d in depths:
            scores = change[depths.index(d), :, e]
            j = int(scores.argmax())
            if scores[j] > child[e]:
                child[e] = scores[j]
                take[e] = j
        if t.parent[e] >= 0:
            child[t.parent[e]] += child[e]
    selected = np.full(t.n, -1, int)
    for e, p in enumerate(t.parent):
        selected[e] = selected[p] if p >= 0 and selected[p] >= 0 else take[e]
    return float(child[t.parent < 0].sum()), selected


def score(job):
    task, t, a, b, depth = job
    trial = np.where((t.depth >= depth)[:, None], b, a)
    terminal, _, _ = rollout(trial)
    scale = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    totals = 0.5 * (trial**2 @ scale) * t.reach
    leaves = t.idx[:, -1]
    totals[leaves] += terminal * t.reach[leaves]
    for e in reversed(range(t.n)):
        if t.parent[e] >= 0:
            totals[t.parent[e]] += totals[e]
    return totals


def main(folder, workers=5, source=None):
    task, t, _, _, _ = load()

    def read(i):
        with np.load(folder / f"bundle-{i}.npz") as data:
            return data["a"]

    a = np.column_stack((read(9)[:, :4], read(12)[:, 4:]))
    prefix = "cut"
    if source:
        with np.load(folder / f"{source}.npz") as f:
            a = f["a"]
        prefix = source + "-cut"
    rng = np.random.default_rng(8417)
    bank = [read(i) for i in (0, 3, 6, 8, 10, 11)] + [
        a * 0.75,
        np.clip(a * 1.15, -1, 1),
        np.zeros_like(a),
    ]
    for scale in (0.025, 0.08):
        noise = rng.normal(size=(2, 8)) * scale
        z = t.depth[:, None] / 31
        bank.extend(
            [
                np.clip(a + s * ((1 - z) * noise[0] + z * noise[1]), -1, 1)
                for s in (1, -1)
            ]
        )
    depths = [0, 16, 24, 28]
    report = []
    best = a.copy()
    with ProcessPoolExecutor(workers, initializer=sim.initialize) as pool:
        base = pool.submit(score, (task, t, a, a, 0)).result()
        initial = float(sum(base[t.parent < 0]))
        if not source:
            np.testing.assert_allclose(initial, 0.5220293656115873, atol=1e-12, rtol=0)
        for player in (0, 1):
            sl = slice(4 * player, 4 * player + 4)
            trials = np.repeat(a[None], len(bank), axis=0)
            trials[:, :, sl] = np.stack(bank)[:, :, sl]
            jobs = [(task, t, a, b, d) for d in depths for b in trials]
            vals = np.stack(list(pool.map(score, jobs))).reshape(
                len(depths), len(bank), t.n
            )
            diff = (2 * player - 1) * (vals - base)
            gain, selected = cut(t, diff, depths)
            ix = np.flatnonzero(selected >= 0)
            best[ix, sl] = trials[selected[ix], ix, sl]
            single = float(np.maximum(0, diff[0, :, t.parent < 0].sum(0)).max())
            assert gain + 1e-12 >= single
            row = {"gain": gain, "single": single, "changed": len(ix)}
            report.append(row)
            print(row, flush=True)
    np.savez(
        folder / f"{prefix}.npz",
        a=a,
        separate=best,
        history=np.array([[r["gain"]] for r in report]),
    )
    (folder / f"{prefix}.json").write_text(
        json.dumps({"initial": initial, "report": report}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--source")
    main(Path("runs/ilqr"), **vars(parser.parse_args()))
