"""Fit two opening posteriors and causal P2 gains for private landing costs."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.lq.landing_context import LandingPolicy

from .amortized_security import TRAIN, contexts
from .feedback_security import newton_policy, upper_bound
from .fit_security import SequenceGame, problem, replay
from .paired_updates import Disclosure

TEST = 2026121303
ANCHORS = {
    "landing": (
        0.05,
        0.06,
        0.07,
        0.08,
        0.09,
        0.10,
        0.11,
        0.12,
        0.14,
        0.23,
        0.5,
        0.8,
        0.94,
    ),
    "flight-landing": (
        0.15,
        0.5,
        0.77,
        0.79,
        0.81,
        0.83,
        0.85,
        0.87,
        0.89,
        0.91,
        0.93,
        0.95,
    ),
}


def anchor(name, prior):
    game, x, _ = problem(name)
    seq = SequenceGame.condense(game, x)
    p = np.array([prior, 1 - prior])
    current = []

    def accept(pol):
        current.append((p @ seq.best_response(pol)[0], pol))

    try:
        newton_policy(
            seq, p, active=[0, 1] if name == "flight-landing" else None, callback=accept
        )
    except ArithmeticError as exc:
        if str(exc) != "Newton iteration limit" or not current:
            raise
        print(
            "Iteration limit at", prior, "using highest accepted security", flush=True
        )
    return 0.999999 * max(current, key=lambda t: t[0])[1].gain


def regression(name):
    g, _, _ = problem(name)
    X, _ = contexts(name, 128, TRAIN)
    q = []
    for x in X:
        tree = Disclosure(SequenceGame.condense(g, x))
        for j in range(1, 23):
            tree.step(max(1e-10, 0.01 * 0.4**j))
        w = tree.w
        q.append([w[0] / w.sum(), (1 - w[0]) / (2 - w.sum())])
    q = np.array(q)
    print(name, q.min(0), q.mean(0), q.max(0), flush=True)
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], q, rcond=None)[0].T


def audit(name, model):
    g, _, _ = problem(name)
    rows = []
    for x, p in zip(*contexts(name, 64, TEST), strict=True):
        types, mass, paths, pol, estimate = model(x, p)
        seq = SequenceGame.condense(g, x)
        L = seq.best_response(pol)[0] @ p
        np.testing.assert_allclose(L, estimate, rtol=0, atol=1e-7)
        B = upper_bound(seq, p, types, mass, paths)
        J = sum(
            w * replay(g, x, pol, z, i)
            for i, w, z in zip(types, mass, paths, strict=True)
        )
        if min(J - L, B - J) < -1e-9:
            raise ArithmeticError((B, J, L))
        rows.append(
            {
                "x": x.tolist(),
                "p": p.tolist(),
                "B": B,
                "J": J,
                "L": L,
                "gain_p1": J - L,
                "gain_p2": B - J,
                "exploitability": (B - L) / 2,
            }
        )
    errors = np.array([r["exploitability"] for r in rows])
    print(name, errors.mean(), np.median(errors), errors.max(), flush=True)
    return {
        "game": name,
        "train_seed": TRAIN,
        "test_seed": TEST,
        "training": 128,
        "held_out": len(rows),
        "mean": errors.mean(),
        "max": errors.max(),
        "rows": rows,
    }


def run(name, output, load=False):
    path = output / (name + ".npz")
    if not load:
        g, _, _ = problem(name)
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial

        with ProcessPoolExecutor(max_workers=5) as pool:
            reg = pool.submit(regression, name)
            gains = list(pool.map(partial(anchor, name), ANCHORS[name]))
        model = LandingPolicy.fit(g, gains, reg.result())
        output.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            np.savez_compressed(f, **model.model)
    data = audit(name, LandingPolicy.load(path))
    scores = path.with_suffix(".json")
    if load:
        ref = json.loads(scores.read_text())
        for a, b in zip(data["rows"], ref["rows"], strict=True):
            for k in a:
                np.testing.assert_allclose(a[k], b[k], atol=1e-9, rtol=0)
    else:
        scores.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ANCHORS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--load", action="store_true")
    args = parser.parse_args()
    run(args.name, args.output, args.load)
