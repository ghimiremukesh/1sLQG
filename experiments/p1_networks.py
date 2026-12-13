"""Evaluate the two archived homing networks against simultaneous responses."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.landing_context import LandingPolicy
from oslqg_bench.lq.primal_response import best_response
from oslqg_bench.lq.security import SequenceGame

from .amortized_security import contexts
from .drone_landing import DATA
from .export_hexner_p1 import ARCHIVE, SOURCE, nodes, restore
from .feedback_security import upper_bound
from .fit_security import problem
from .lq_audit import (
    AmortizedAlphaConfig,
    AmortizedAlphaParam,
    FullIaryTreeIndexer,
    reference,
)

FOLDERS = {
    "landing": "hexner_mod_3d_amortized_vel_low_running_cost",
    "hexner": "hexner_amortized",
}


def network(g, state):
    net = AmortizedAlphaParam(
        FullIaryTreeIndexer(2, 10),
        g.dx,
        2,
        AmortizedAlphaConfig((64,), "silu"),
        dtype=g.dtype,
    )
    net.load_state_dict(state)
    return net.eval()


def inputs(name):
    result = json.loads(ARCHIVE.with_name(name + ".json").read_text())
    x, p = contexts(name, 64, result["test_seed"])
    for a, b, row in zip(x, p, result["rows"], strict=True):
        np.testing.assert_array_equal(a, row["x"])
        np.testing.assert_array_equal(b, row["p"])
    return x, p, result


def truth(x, p):
    d, _, cost = reference(10)
    state = x.reshape(2, 4)
    err = state[:, :2] + state[:, 2:] - [0, p[1] - p[0]]
    j = (err**2 * d.numpy()[[[0, 1], [0, 2]]]).sum(1)
    return float(j[0] - j[1] + 4 * p.prod() * cost.min().item())


@torch.no_grad()
def assess(name, state, final, *, at_rest=False):
    g, _, _ = problem(name)
    model = network(g, state)
    x, p, result = inputs(name)
    if at_rest:
        x.reshape(len(x), 2, 2, -1)[:, :, 1, :] = 0
    if name == "landing":
        reference_pair = LandingPolicy.load(ARCHIVE.with_name("landing.npz"))
    if name == "landing" and final:
        z = model.forward_logits(g.default_initial_state(), g.default_prior())[
            0
        ].flatten(0, 1)[nodes()]
        with np.load(DATA) as saved:
            np.testing.assert_allclose(
                (z[:, :, 0] - z[:, :, 1]).numpy(), saved["log_odds"], rtol=0, atol=1e-12
            )
    output = []
    for j, (a, b, row) in enumerate(zip(x, p, result["rows"], strict=True)):
        alpha = model.single_alpha(torch.from_numpy(a), torch.from_numpy(b))
        r = best_response(g, alpha, torch.from_numpy(a), torch.from_numpy(b))
        if name == "landing":
            types, masses, plans, policy, _ = reference_pair(a, b)
            seq = SequenceGame.condense(g, a)
            lo = b @ seq.best_response(policy)[0]
            hi = upper_bound(seq, b, types, masses, plans)
        else:
            value = truth(a, b)
            if final and not at_rest:
                np.testing.assert_allclose(
                    r.value, result["archived_p1"]["rows"][j]["B"], rtol=0, atol=1e-10
                )
            lo = hi = value
        if not at_rest:
            np.testing.assert_allclose(
                [lo, hi], [row["L"], row["B"]], atol=1e-9, rtol=0
            )
        if lo > hi + 1e-10 or lo > r.value + 1e-10:
            raise ArithmeticError("Inconsistent numerical bounds")
        output.append([r.primal, r.value, max(0.0, r.value - hi), r.value - lo])
    return np.asarray(output)


def source(name):
    with np.load(DATA) as data:
        return SOURCE if name == "hexner" else str(data["checkpoint_sha256"])


def final_report(name):
    torch.set_num_threads(1)
    state = restore(ARCHIVE.with_name(name + "-p1.npz"), source=source(name))
    summary = {}
    for at_rest in [True, False]:
        values = assess(name, state, True, at_rest=at_rest)
        summary["rest" if at_rest else "velocity"] = {
            "mean": values.mean(0).tolist(),
            "max_upper": float(values[:, 3].max()),
            "rows": values.tolist(),
        }
    return {
        "game": name,
        "checkpoint": source(name),
        "keys": ["primal", "br_p2", "gap_lower", "gap_upper"],
        **summary,
    }


def replay(name, path):
    torch.set_num_threads(1)
    expected = source(name)
    dig = sha256(path.read_bytes()).hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    step = meta["step"]
    if (
        (step == 1999 and dig != expected)
        or meta["args"]["T"] != 1.0
        or meta["args"]["K"] != 10
    ):
        raise ValueError("Wrong model or grid")
    values = assess(name, saved["model_state_dict"], step == 1999)
    return {
        "game": name,
        "step": step,
        "source": dig,
        "keys": ["primal", "br_p2", "gap_lower", "gap_upper"],
        "values": values.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=FOLDERS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        help="Optional original runs folder for all intermediate checkpoints",
    )
    parser.add_argument("--part", nargs=2, type=int, default=[0, 1])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    i, n = args.part
    if not 0 <= i < n:
        parser.error(
            "Expected a zero-based batch index smaller than the number of batches"
        )
    if args.root is None:
        result = final_report(args.game)
        for key in ["rest", "velocity"]:
            print(
                args.game,
                key,
                result[key]["mean"],
                result[key]["max_upper"],
                flush=True,
            )
        (args.out / (args.game + "-final.json")).write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
    else:
        paths = sorted((args.root / FOLDERS[args.game]).glob("checkpoint_step_*.pt"))
        if not paths:
            parser.error("No original checkpoints")
        for path in paths[i::n]:
            report = replay(args.game, path)
            print(report["step"], np.mean(report["values"], axis=0), flush=True)
            (args.out / f"{args.game}-{report['step']}.json").write_text(
                json.dumps(report, allow_nan=False) + "\n"
            )
