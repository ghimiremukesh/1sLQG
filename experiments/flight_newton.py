"""Time only the first Newton system at sampled starts of the 30-move game."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_history import FlightHistory, lifted
from oslqg_bench.lq.flight_pattern import Pattern
from oslqg_bench.lq.flight_schur import schur_step
from oslqg_bench.tasks import make_task

from .flight_native import FlightSignals, batch


@torch.no_grad()
def systems(seed, count):
    if count < 1:
        raise ValueError("Empty batch")
    torch.manual_seed(seed)
    law = BinarySignals(30, seed, 0.03)
    t = FlightHistory(make_task("flight-bullet"), law.paths)
    net = FlightSignals(len(law.histories), 3.0).double()
    rows = []
    for k in range((count + 15) // 16):
        X, P = batch(seed, k)
        for x, prior, logits in zip(X, P, net(X, P), strict=True):
            m = law.masses(logits, prior).numpy()
            r = t.play(lifted(x.numpy()), m, np.zeros(t.ushape), np.zeros(t.vshape))
            model = Pattern(t, r, compiled=True)
            y, L = model.project(model.warm)
            n = len(y)
            K = (
                L.T.multiply(model.weight)
                .tocsr()
                .multiply((1 / model.D)[:, None])
                .tocsr()
            )
            z = model.signed(y)
            raw = -K @ z
            mask = np.abs(raw) < 1.0
            M = (L.multiply(mask[None, :]) @ K).toarray()
            J = np.eye(n) + (model.Q @ M.reshape(-1, 6, n)).reshape(n, n)
            b = model.signed(y + L @ raw.clip(-1, 1)) - z
            rows.append((J, b, model.Q, model.w))
            if len(rows) == count:
                break
    return tuple(torch.from_numpy(np.stack(a)) for a in zip(*rows, strict=True))


def direct(J, b, signed, weights):
    x = torch.linalg.solve(J, b[..., None])
    err = (J @ x).squeeze(-1) - b
    if not bool((err.abs().amax(1) <= 1e-11 * (1 + b.abs().amax(1))).all()):
        raise ArithmeticError("Unverified direct step")
    return x.squeeze(-1)


def timing(args, device, repeats):
    if repeats < 1:
        raise ValueError("Empty timing experiment")
    target = torch.device(device)
    expected = direct(*args)

    def sync():
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    rows = []
    for fn in (direct, schur_step):
        for transfer in [False, True] if target.type == "cuda" else [False]:
            data = args if transfer else tuple(x.to(target) for x in args)

            def step(fn=fn, data=data, transfer=transfer):
                if transfer:
                    return fn(*(x.to(target) for x in data)).cpu()
                return fn(*data)

            for _ in range(3):
                result = step()
                torch.testing.assert_close(
                    result.cpu(), expected, rtol=1e-10, atol=1e-10
                )
            times = []
            for _ in range(repeats):
                sync()
                begin = perf_counter()
                result = step()
                sync()
                times.append(perf_counter() - begin)
            torch.testing.assert_close(result.cpu(), expected, rtol=1e-10, atol=1e-10)
            rows.append(
                {
                    "method": fn.__name__,
                    "transfer": transfer,
                    "seconds": times,
                    "median_ms": 1000 * float(np.median(times)),
                    "max_error": float((result.cpu() - expected).abs().max()),
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    opts = p.parse_args()
    torch.set_num_threads(opts.threads)
    inputs = systems(opts.seed, opts.count)
    print(
        json.dumps(
            dict(
                vars(opts),
                size=inputs[0].size(1),
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if opts.device == "cuda" else None,
                results=timing(inputs, opts.device, opts.repeats),
            ),
            allow_nan=False,
        )
    )
