"""Matched post-training searches in the simultaneous headless flight game.

Only empirical P2 responses. Keep all numerical failures in the manifest.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from experiments.flight_frozen import freeze
from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_deviation import response_gradient
from oslqg_bench.lq.primal_deviation import search
from oslqg_bench.rollout import scenario

PANEL = [
    (i, s, p)
    for s in (950001, 950002)
    for p in (0.5, 0.25, 0.75)
    for i in (2, 0, 1, 3, 4)
]


def _score_only(exc, game):
    """Only use a score if the controller itself can still be evaluated."""
    msg = str(exc)
    return msg in {
        "Conditional command and acceleration limits coincide",
        "Only a fixed-state flight action is verified",
        "Nonsmooth opponent acceleration",
        "Unresolved P1 acceleration switch",
        "Ambiguous command clipping",
        "Ambiguous label encoding",
        "No free-flight derivative at contact",
    } or (game == "flight-landing" and msg == "Unverified native response")


def run(folder, method, seed, reset_id, p, device, output, budget, step):
    start = perf_counter()
    reset = scenario(reset_id)[0]
    obj = freeze(
        folder,
        method,
        seed,
        step,
        reset,
        p,
        device=device,
        guarded=device is not None,
        min_batch=10,
    )
    law = obj.law
    t = law.tree
    rng = np.random.default_rng([551134, seed, reset_id, int(p * 100)])
    initial = rng.uniform(-0.03, 0.03, t.vshape)
    reach = np.bincount(t.vid, weights=law.reach.sum(axis=1))
    effort = np.diag(t.task.S[0])
    if not np.all(t.task.S == np.diag(effort)[None]) or not np.all(reach > 0):
        raise ArithmeticError("Invalid response scaling")
    scale = np.sqrt(reach[:, None] * effort * t.task.dt)
    records = []

    def validate(y):
        if (
            not np.all(y.lengths == t.task.steps)
            or max(abs(y.u).max(), abs(y.v).max()) > 1.0
            or not all(
                np.isfinite(a).all() for a in (y.cost, y.u, y.v, y.path_cost, y.states)
            )
        ):
            raise ArithmeticError("Outside the verified flight domain")

    with closing(make_engine(t.task)) as engine:
        base = obj.evaluate(engine, np.zeros_like(initial))
        validate(base)

        best = base

        class ScoreOnly(Exception):
            pass

        def record(y, projected=None):
            nonlocal best
            validate(y)
            if y.cost > best.cost:
                best = y
            records.append(
                {
                    "cost": float(y.cost),
                    "projected": projected,
                    "contacts": int(y.contacts.sum()),
                    "seconds": perf_counter() - start,
                }
            )
            print(json.dumps(dict(n=len(records), **records[-1])), flush=True)

        def evaluate(x, v):
            try:
                y, g = response_gradient(law, engine, reset, obj.policy, v)
            except ArithmeticError as exc:
                if not _score_only(exc, t.task.name):
                    raise
                # Re-evaluate this same command to obtain the physical score.
                # Never pass unverified free-flight derivatives to L-BFGS-B.
                y = obj.evaluate(engine, v)
                record(y)
                raise ScoreOnly(str(exc)) from exc
            if not np.isfinite(g).all():
                raise ArithmeticError("Invalid gradient")
            record(y, float(abs(np.clip(v + g / scale**2, -1, 1) - v).max()))
            return SimpleNamespace(cost=y.cost, gradient=g, score=y)

        problem = SimpleNamespace(shape=t.vshape, bound=1.0, evaluate=evaluate)
        try:
            sol = search(problem, None, initial, budget, scale=scale)
            if len(records) != sol.evaluations:
                raise ArithmeticError("Incorrect search count")
            message = str(sol.message)
        except ScoreOnly as exc:
            message = f"Native score probes after loss of derivative ({exc})"
            # Same seed, limits and total number of distinct search trials.
            # Each command is shared across siblings in the simultaneous game.
            for j in range(budget - len(records)):
                if j % 2 == 0:
                    center = best.v.copy()
                    direction = rng.normal(size=t.vshape)
                    probe = direction / abs(direction).max() * (0.05 * 0.5 ** (j // 2))
                v = np.clip(center + (-1) ** j * probe, -1.0, 1.0)
                record(obj.evaluate(engine, v))
        replay = obj.evaluate(engine, best.v)
        validate(replay)
        for key in ("u", "v", "path_cost", "states", "cost"):
            np.testing.assert_array_equal(getattr(best, key), getattr(replay, key))
        if len(records) > budget:
            raise ArithmeticError("Incorrect evaluation count")
        data = {
            "game": t.task.name,
            "method": method,
            "seed": seed,
            "step": step,
            "scenario": reset_id,
            "reset": reset,
            "prior": p,
            "sha": obj.sha256,
            "budget": budget,
            "zero": float(base.cost),
            "score": float(best.cost),
            "evaluations": records,
            "status": message,
            "seconds": perf_counter() - start,
            "peak": float(max(abs(best.u).max(), abs(best.v).max())),
        }
        with output.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f,
                v=best.v,
                u=best.u,
                initial=initial,
                meta=json.dumps(data, allow_nan=False),
            )
        output.with_suffix(".tmp").replace(output)
        return data


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    for idx in range(args.rank, len(PANEL), args.workers):
        seed, s, p = PANEL[idx]
        output = args.output / f"{args.method}-{idx}.npz"
        if output.exists():
            raise FileExistsError(output)
        print(
            json.dumps(
                {
                    "index": idx,
                    "method": args.method,
                    "seed": seed,
                    "scenario": s,
                    "prior": p,
                }
            ),
            flush=True,
        )
        try:
            info = run(
                args.folder,
                args.method,
                seed,
                s,
                p,
                args.device,
                output,
                args.budget,
                args.step,
            )
        except (ArithmeticError, ValueError, RuntimeError, AssertionError) as exc:
            info = {"index": idx, "error": repr(exc)}
            output.with_suffix(".error").write_text(json.dumps(info))
        print(json.dumps(info, allow_nan=False), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("method", choices=["native", "box", "lq"])
    a.add_argument("output", type=Path)
    a.add_argument("--device", type=int)
    a.add_argument("--rank", type=int, default=0)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--budget", type=int, default=12)
    a.add_argument("--step", type=int, default=200)
    args = a.parse_args()
    if not 0 <= args.rank < args.workers or args.budget < 1:
        a.error("Invalid worker partition or budget")
    main(args)
