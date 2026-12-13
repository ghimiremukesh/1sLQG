"""Train once per game, then score frozen current policies at held-out starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.amortized_security import CommonPolicy, train_common
from oslqg_bench.lq.causal import causal_game
from oslqg_bench.lq.security import SequenceGame

from .fit_security import problem, replay

COMMON = ("hexner", "navigation", "flight-bullet", "manipulation")
TRAIN = 2026121301
TEST = 2026121302


def contexts(name, count, seed):
    _, x, _ = problem(name)
    rng = np.random.default_rng(seed)
    width = {
        "hexner": 0.4,
        "navigation": 1.0,
        "flight-bullet": 0.15,
        "manipulation": 0.02,
        "cartpole": 0.05,
        "landing": 0.1,
        "flight-landing": 0.05,
        "coupled": 0.5,
    }[name]
    if name == "flight-bullet":
        x = np.array(
            [-0.32, -0.55, 0.75, 0.0, 0.0, 0.0, 0.32, -0.55, 0.75, 0.0, 0.0, 0.0]
        )
    if name == "cartpole":
        x = np.zeros_like(x)
    scale = np.full(len(x), width)
    if name in ("navigation", "hexner", "flight-bullet", "landing", "flight-landing"):
        scale.reshape(2, 2, -1)[:, 1, :] *= 0.1
    states = x + rng.uniform(-1, 1, (count, len(x))) * scale
    first = rng.uniform(0.05, 0.95, count)
    return states, np.c_[first, 1 - first]


def audit(game, x, p, pair):
    seq = SequenceGame.condense(game, x)
    sig, br = seq.best_response(pair.p2)
    L = p @ sig
    if np.any(pair.D):
        seq, D = causal_game(game, seq)
        np.testing.assert_allclose(D, pair.D, atol=1e-13, rtol=0)
    B = seq.worst_cost(p, pair.plans)
    played = []
    for i in range(2):
        u, v = [], []
        actor = pair.p1(i)
        for _ in range(seq.steps):
            a, b = actor.action(v), pair.p2.action(u)
            u.append(a)
            v.append(b)
        played.append(replay(game, x, pair.p2, u, i))
        np.testing.assert_allclose(
            replay(game, x, pair.p2, br[i], i), sig[i], atol=1e-9, rtol=0
        )
    J = p @ played
    if min(J - L, B - J) < -1e-9:
        raise ArithmeticError((B, J, L))
    return {
        "x": x.tolist(),
        "p": p.tolist(),
        "B": B,
        "J": J,
        "L": L,
        "gain_p1": J - L,
        "gain_p2": B - J,
        "exploitability": (B - L) / 2,
    }


@torch.no_grad()
def archived_hexner(model, game, rows):
    """Audit the archived learned P1 separately from the recovered pair."""
    from .export_hexner_p1 import SOURCE, restore
    from .lq_audit import (
        DT,
        AmortizedAlphaConfig,
        AmortizedAlphaParam,
        FullIaryTreeIndexer,
        reference,
    )
    from .paired_updates import hexner_payoffs, posterior_levels

    alpha = AmortizedAlphaParam(
        FullIaryTreeIndexer(2, 10), 8, 2, AmortizedAlphaConfig((64,), "silu"), dtype=DT
    )
    alpha.load_state_dict(restore())
    alpha.eval()
    results = []
    base, _, ws = reference(10)
    for r in rows:
        x, p = np.array(r["x"]), np.array(r["p"])
        logits = alpha.forward_logits(torch.tensor(x), torch.tensor(p))[0]
        levels = [
            tuple(y.numpy() for y in level) for level in posterior_levels(logits, p)
        ]
        B, J = hexner_payoffs(SequenceGame.condense(game, x), levels, model(x, p).p2, x)
        L = r["L"]
        # Independent simultaneous lower value from the posterior innovation identity.
        state = x.reshape(2, 4)
        err = state[:, :2] + state[:, 2:] - [0, p[1] - p[0]]
        cost = (err**2 * base.numpy()[[[0, 1], [0, 2]]]).sum(1)
        truth = cost[0] - cost[1] + 4 * p.prod() * ws.min().item()
        np.testing.assert_allclose(L, truth, atol=1e-10, rtol=0)
        if min(J - L, B - J) < -1e-10:
            raise ArithmeticError("Invalid best response")
        results.append(
            {
                "B": B,
                "J": J,
                "L": L,
                "gain_p1": J - L,
                "gain_p2": B - J,
                "exploitability": (B - L) / 2,
            }
        )
    return {"checkpoint_sha256": SOURCE, "rows": results}


def run(name, output, load=False):
    g, _, _ = problem(name)
    path = output / (name + ".npz")
    if not load:
        train = contexts(name, 128, TRAIN)
        model, fit = train_common(g, *train, feedback=name == "manipulation")
        model.save(path)
        print(name, fit.iterations, fit.status, flush=True)
    frozen = CommonPolicy.load(path)
    rows = [
        audit(g, x, p, frozen(x, p))
        for x, p in zip(*contexts(name, 64, TEST), strict=True)
    ]
    gaps = np.array([r["exploitability"] for r in rows])
    summary = {
        "game": name,
        "steps": g.cfg.K,
        "training": 128,
        "train_seed": TRAIN,
        "test_seed": TEST,
        "held_out": len(rows),
        "mean_absolute": float(abs(gaps).mean()),
        "max_absolute": float(abs(gaps).max()),
    }
    print(summary, flush=True)
    if name == "hexner":
        summary["archived_p1"] = archived_hexner(frozen, g, rows)
        v = [r["exploitability"] for r in summary["archived_p1"]["rows"]]
        print("archived Hexner P1 + trained P2", np.mean(v), max(v), flush=True)
    scores = path.with_suffix(".json")
    if load:
        ref = json.loads(scores.read_text())
        if name == "hexner":
            archived = summary["archived_p1"]
            assert (
                archived["checkpoint_sha256"] == ref["archived_p1"]["checkpoint_sha256"]
            )
            for a, b in zip(archived["rows"], ref["archived_p1"]["rows"], strict=True):
                for key in a:
                    np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
        for a, b in zip(rows, ref["rows"], strict=True):
            for key in a:
                np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
    else:
        with scores.open("x") as stream:
            json.dump({**summary, "rows": rows}, stream, indent=2, allow_nan=False)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=COMMON)
    parser.add_argument("output", type=Path)
    parser.add_argument("--load", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    run(options.game, options.output, options.load)
