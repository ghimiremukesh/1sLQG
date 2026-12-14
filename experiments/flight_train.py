"""Full-horizon flight training with independent native replay workers.

For example, on a 16-core two-A100 allocation set OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1, set CC=gcc, and run
python -m experiments.flight_train OUTPUT --devices 0 1 --workers 2
    --replayers 11 --updates 200
Use an empty output directory or resume at each seed's last complete step.
All 30 moves and all paths are checked before each update.
Use --guarded for GPU derivatives at internal limits and --parallel-retries
to overlap two subsequent search directions after a failed first solve.
The first passing candidate in the prescribed order always wins.
"""

import argparse
import json
import multiprocessing
import os
import resource
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_active import solve_active
from oslqg_bench.lq.flight_curvature import check_trajectory
from oslqg_bench.lq.flight_history import FlightHistory, lifted, replay
from oslqg_bench.tasks import make_task

from .flight_native import FlightSignals, batch
from .flight_tangents import Tangents

# Preserve serial priority. Only the last four searches vary the damping,
# projection continuation or Anderson memory after the original attempts.
SEARCH = tuple(
    (p, r, b, False, 6)
    for p, r, b in (
        (0.0, True, 180),
        (0.0, False, 180),
        (1.0, True, 180),
        (2.0, True, 180),
        (4.0, True, 180),
        (2.0, True, 550),
        (1.5, True, 550),
        (4.0, True, 850),
        (2.0, False, 550),
        (3.0, True, 600),
    )
) + (
    (0.75, True, 600, False, 6),
    (0.0, True, 600, True, 6),
    (6.0, True, 600, False, 6),
    (2.0, True, 900, False, 3),
)


def tree(seed, game="flight-bullet"):
    return _tree(seed, game)


@lru_cache(None)
def _tree(seed, game):
    signals = BinarySignals(30, seed, 0.03)
    return FlightHistory(make_task(game), signals.paths)


@lru_cache(None)
def engine(game="flight-bullet"):
    return make_engine(make_task(game))


@lru_cache(None)
def kernel(device, guarded=False):
    torch.cuda.set_device(device)
    if guarded:
        from .flight_guarded import GuardedTangents

        return GuardedTangents(True)
    return Tangents(True)


def candidate(
    seed, public, m, device, *, game="flight-bullet", guarded=False, searches=SEARCH
):
    """Recover the checked ordered controls and active guards for a fixed law."""
    t = tree(seed, game)
    if guarded and device is None:
        raise ValueError("Guarded GPU mode requires a device")
    tangents = (
        kernel(device, True)
        if guarded
        else (kernel(device).numpy if device is not None else None)
    )
    start = perf_counter()
    obs = t.play(lifted(public), m, np.zeros(t.ushape), np.zeros(t.vshape))
    errors = []
    for prox, twice, budget, resolve, memory in searches:
        try:
            q, g = solve_active(
                t,
                obs,
                m,
                repeated=twice,
                proximal=prox,
                budget=budget,
                tangents=tangents,
                resolve=resolve,
                memory=memory,
            )
            c = check_trajectory(t, q, guards=g)
            break
        except ArithmeticError as exc:
            errors.append(str(exc))
    else:
        raise ArithmeticError(f"All searches failed for seed {seed}: {errors}")
    return (
        q,
        g,
        {
            "device": device,
            "guarded": guarded,
            "inner_s": perf_counter() - start,
            "margin": float(c.margin),
            "residual": float(c.residual),
            "switches": len(g),
            "search": [prox, twice, budget, resolve, memory],
            "retries": errors,
            "solver_pid": os.getpid(),
            "solver_peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cuda_peak_bytes": torch.cuda.max_memory_allocated(device)
            if device is not None
            else 0,
        },
    )


def solve(seed, public, m, device, guarded=False, game="flight-bullet"):
    q, _, info = candidate(seed, public, m, device, game=game, guarded=guarded)
    return q.rollout, info


def verify(seed, reset, m, r, ids, game="flight-bullet"):
    start = perf_counter()
    rr = replay(tree(seed, game), r, engine(game), reset, m, leaves=ids)
    rr.check()
    return (
        len(rr.lengths),
        rr.cost,
        rr.state_error,
        rr.path_error,
        perf_counter() - start,
    )


def draw(signals, model, k):
    x, p = batch(signals.seed, k)
    rng = np.random.default_rng([signals.seed, k, 9807])
    resets = []
    for prior in p[:2]:
        resets.append(int(rng.integers(2**31)))
        if rng.choice([0.25, 0.5, 0.75]) != prior[0].item():
            raise ArithmeticError("Inconsistent prior")
    masses = torch.stack(
        [
            signals.masses(z, prior)
            for z, prior in zip(model(x[:2], p[:2]), p[:2], strict=True)
        ]
    )
    return resets, x[:2].numpy(), masses


def single_search(seed, public, m, device, guarded, search, game):
    try:
        q, _, info = candidate(
            seed, public, m, device, game=game, guarded=guarded, searches=(search,)
        )
        return q.rollout, info
    except ArithmeticError as exc:
        return None, str(exc)


def ordered_search(pool, seed, public, m, device, guarded, game):
    """Keep the serial acceptance rule even if a later search finishes first."""
    errors = []
    start = perf_counter()
    for first in [0, *range(1, len(SEARCH), 2)]:
        wave = SEARCH[:1] if first == 0 else SEARCH[first : first + 2]
        jobs = [
            pool.submit(single_search, seed, public, m, device, guarded, search, game)
            for search in wave
        ]
        try:
            for job in jobs:
                r, info = job.result()
                if r is None:
                    errors.append(info)
                    continue
                info.update(
                    retries=errors,
                    selected_search_s=info["inner_s"],
                    inner_s=perf_counter() - start,
                    parallel_retries=True,
                )
                return r, info
        finally:
            for job in jobs:
                job.cancel()
    raise ArithmeticError(f"All searches failed for seed {seed}: {errors}")


def sample(seed, reset, public, m, worker, replayers, chunk):
    pool, device, guarded, parallel, game = worker
    if parallel:
        r, info = ordered_search(pool, seed, public, m, device, guarded, game)
    else:
        r, info = pool.submit(solve, seed, public, m, device, guarded, game).result()
    ids = np.arange(len(m))
    jobs = [
        replayers.submit(verify, seed, reset, m, r, ids[i : i + chunk], game)
        for i in range(0, len(m), chunk)
    ]
    parts = [job.result() for job in jobs]
    if sum(p[0] for p in parts) != len(m) or not np.isclose(
        sum(p[1] for p in parts), r.cost, rtol=0, atol=1e-10
    ):
        raise ArithmeticError("Incomplete replay")
    info.update(
        reset=reset,
        cost=r.cost,
        leaves=len(m),
        state_error=max(p[2] for p in parts),
        path_error=max(p[3] for p in parts),
        replay_worker_s=sum(p[4] for p in parts),
    )
    return r.path_cost, info


def save(directory, signals, k, model, opt, record):
    path = directory / f"step-{signals.seed}-{k}.pt"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "seed": signals.seed,
            "game": signals.game,
            "step": k,
            "paths": signals.paths,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "record": record,
        },
        tmp,
    )
    tmp.replace(path)


def initialize(directory, seed, game="flight-bullet"):
    torch.manual_seed(seed)
    signals = BinarySignals(30, seed, 0.03)
    signals.game = game
    model = FlightSignals(len(signals.histories), 3.0).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    found = sorted(
        int(p.stem.split("-")[-1]) for p in directory.glob(f"step-{seed}-*.pt")
    )
    if not found:
        save(directory, signals, 0, model, opt, {})
        return signals, model, opt, 0
    k = found[-1]
    if found != list(range(k + 1)):
        raise ValueError("Missing intermediate checkpoint")
    state = torch.load(directory / f"step-{seed}-{k}.pt", weights_only=True)
    if state.get("game", "flight-bullet") != game:
        raise ValueError("Checkpoint game mismatch")
    if (state["seed"], state["step"], state["paths"]) != (seed, k, signals.paths):
        raise ValueError("Checkpoint mismatch")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    if k and any(int(opt.state[v]["step"]) != k for v in model.parameters()):
        raise ValueError("Inconsistent Adam state")
    return signals, model, opt, k


def advance(model, opt, masses, results):
    paths = torch.from_numpy(np.stack([r[0] for r in results]))
    loss = (masses * paths).sum() / len(results)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    return loss.item(), norm.item()


def train(directory, state, updates, workers, replayers, chunk):
    signals, model, opt, first = state
    seed = signals.seed
    with ThreadPoolExecutor(max_workers=2) as samples:
        for k in range(first, updates):
            start = perf_counter()
            resets, x, masses = draw(signals, model, k)
            jobs = [
                samples.submit(
                    sample,
                    seed,
                    reset,
                    x[j],
                    masses[j].detach().numpy(),
                    workers[(seed + k + j) % len(workers)],
                    replayers,
                    chunk,
                )
                for j, reset in enumerate(resets)
            ]
            results = [job.result() for job in jobs]
            loss, norm = advance(model, opt, masses, results)
            row = {
                "seed": seed,
                "step": k + 1,
                "loss": loss,
                "grad": norm,
                "seconds": perf_counter() - start,
                "samples": [r[1] for r in results],
            }
            line = json.dumps(row, allow_nan=False)
            save(directory, signals, k + 1, model, opt, row)
            print(line, flush=True)


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if (
        len(set(args.seeds)) != len(args.seeds)
        or min(args.seeds) < 0
        or min(args.workers, args.replayers, args.chunk, args.updates) < 1
    ):
        raise ValueError("Invalid training configuration")
    if len(set(args.devices)) != len(args.devices) or any(
        d < 0 or d >= torch.cuda.device_count() for d in args.devices
    ):
        raise ValueError("Invalid devices")
    if args.guarded and not args.devices:
        raise ValueError("Guarded GPU mode requires a device")
    # Initialize in order before starting any threads that use PyTorch.
    states = [initialize(args.output, i, args.game) for i in args.seeds]
    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:

        def pool(n):
            return stack.enter_context(
                ProcessPoolExecutor(max_workers=n, mp_context=ctx)
            )

        workers = [
            (pool(args.workers), d, args.guarded, args.parallel_retries, args.game)
            for d in args.devices or [None]
        ]
        replayers = pool(args.replayers)
        threads = stack.enter_context(ThreadPoolExecutor(max_workers=len(states)))
        jobs = {
            threads.submit(
                train, args.output, s, args.updates, workers, replayers, args.chunk
            ): s[0].seed
            for s in states
        }
        failures = []
        for job in as_completed(jobs):
            if (failure := job.exception()) is not None:
                failures.append(jobs[job])
                print(f"Stopped seed {jobs[job]}", flush=True)
                traceback.print_exception(failure)
        if failures:
            raise ArithmeticError(f"Stopped seeds {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--game", choices=("flight-bullet", "flight-landing"), default="flight-bullet"
    )
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--devices", type=int, nargs="+", default=[])
    p.add_argument("--workers", type=int, default=2, help="Solver processes per device")
    p.add_argument("--replayers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--parallel-retries", action="store_true")
    run(p.parse_args())
