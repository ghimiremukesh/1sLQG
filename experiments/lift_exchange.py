"""Pure best response iteration in a fixed history-dependent continuation game."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_cut import cut, score
from .lift_full_probe import load


def library(folder, t, a):
    bank = []
    for i in (0, 3, 6, 8, 10, 11):
        with np.load(folder / f"bundle-{i}.npz") as d:
            bank.append(d["a"])
    bank.extend([0.75 * a, np.clip(1.15 * a, -1, 1), np.zeros_like(a)])
    rng = np.random.default_rng(8417)
    z = t.depth[:, None] / 31
    for scale in (0.025, 0.08):
        n = rng.normal(size=(2, 8)) * scale
        bank.extend(
            [np.clip(a + s * ((1 - z) * n[0] + z * n[1]), -1, 1) for s in (1, -1)]
        )
    return np.stack(bank)


def reply(pool, task, t, origin, bank, current, p):
    sl = slice(4 * p, 4 * p + 4)
    start = current.copy()
    start[:, sl] = origin[:, sl]
    options = np.repeat(start[None], len(bank), axis=0)
    options[:, :, sl] = bank[:, :, sl]
    depths = [0, 16, 24, 28]
    inputs = [(task, t, start, start, 0), (task, t, current, current, 0)] + [
        (task, t, start, b, d) for d in depths for b in options
    ]
    scores = np.stack(list(pool.map(score, inputs)))
    base, now = scores[:2]
    change = (2 * p - 1) * (scores[2:].reshape(len(depths), len(bank), t.n) - base)
    gain, ix = cut(t, change, depths)
    root = t.parent < 0
    value = base[root].sum() + (2 * p - 1) * gain
    delta = (2 * p - 1) * (value - now[root].sum())
    assert delta >= -1e-12
    picked = np.flatnonzero(ix >= 0)
    start[picked, sl] = options[ix[picked], picked, sl]
    if delta < 1e-12:
        start = current.copy()
    return start, {
        "p": p,
        "value": float(now[root].sum()),
        "gain": float(delta),
        "next": float(value),
        "switch_edges": len(picked),
    }


def run(folder):
    task, t, *_ = load()
    with np.load(folder / "pose-8-cut.npz") as d:
        origin = d["a"]
        a = origin.copy()
        a[:, :4] = d["separate"][:, :4]
        prior = 0.5316453164779471 - d["history"][0, -1]
    bank = library(folder, t, origin)
    visited = set()
    rows = []
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        for k in range(1, 9):
            key = (k % 2, a.tobytes())
            if key in visited:
                print("cycle", flush=True)
                break
            visited.add(key)
            new, row = reply(pool, task, t, origin, bank, a, k % 2)
            np.testing.assert_allclose(row["value"], prior, atol=1e-12, rtol=0)
            print(k, row, flush=True)
            rows.append(row)
            prior = row["next"]
            np.savez(folder / f"exchange-{k}.npz", a=a, b=new)
            (folder / "exchange.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False) + "\n"
            )
            if row["gain"] < 1e-12:
                print("restricted pure equilibrium", flush=True)
                break
            a = new


if __name__ == "__main__":
    run(Path("runs/ilqr"))
