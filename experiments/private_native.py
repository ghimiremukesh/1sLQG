"""Independently rescore full-grid private-cost P1 fits on the original LQ games."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.flight_tree import FlightTree, initialization
from oslqg_bench.lq.landing_context import LandingPolicy
from oslqg_bench.lq.ordered_effort import OrderedEffort, simultaneous_response
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .cartpole_full import SCENARIOS
from .fit_security import problem
from .flight_bound import verify
from .flight_native import ROOT, FlightSignals
from .flight_timing import primal_floor
from .landing_full import state


def cartpole(folder, seed):
    s = OrderedEffort(make_task("cartpole"))
    d = np.load(folder / f"direct-{seed}.npz")
    ref = json.loads((ROOT / "security/cartpole.json").read_text())
    x, p = d["X"], d["p"]
    np.testing.assert_array_equal(x[0], ref["initial"])
    np.testing.assert_array_equal(p[0], ref["prior"])
    if not d["direct"] or d["seed"] != seed:
        raise ValueError("Expected a single-instance fit")
    rows = []
    for j, it in enumerate(d["iteration"]):
        e = s.evaluate(x, p, d["logits"][j])
        lo, hi = simultaneous_response(s, x[0], p[0], e)
        lower = s.witness(x[0], p[0], e)[0]
        np.testing.assert_allclose(
            [e.value[0], lower],
            [d["primal"][j, 0], d["lower"][j, 0]],
            atol=1e-13,
            rtol=0,
        )
        rows.append([int(it), float(e.value[0]), float(lower), lo, hi])
    return {
        "seed": seed,
        "lower": ref["lower"],
        "rows": rows,
        "train_s": float(d["seconds"][-1]),
        "peak_bytes": int(d["peak_bytes"]),
    }


@torch.no_grad()
def flight(folder, seed, network, level):
    name = "flight-landing"
    folder = folder / f"{'net' if network else 'direct'}-{seed}"
    tr = json.loads((folder / "trace.json").read_text())
    if (tr["seed"], tr["network"], tr["horizon"], tr["game"]) != (
        seed,
        network,
        30,
        name,
    ):
        raise ValueError("Unexpected training checkpoint")
    s = FlightTree(make_task(name), initialization(30, seed, tr["branching"]))
    g, x, p = problem(name)
    ref = np.load(ROOT / "security/flight-landing.npz")
    pol = HistoryPolicy(ref["physical_offset"], ref["physical_gain"])
    L = SequenceGame.condense(g, x).best_response(pol)[0] @ p
    np.testing.assert_allclose(L, tr["lower"], atol=1e-12, rtol=0)
    d = np.load(folder / "checkpoints.npz")
    np.testing.assert_array_equal(d["widths"], s.widths)
    np.testing.assert_array_equal(d["levels"], np.concatenate(s.levels))
    z = torch.from_numpy(d["logits"])
    n = len(z)
    score = s.evaluate(
        torch.tensor(x).expand(n, -1), torch.tensor(p).expand(n, -1), z, 0.001
    )
    rows = []
    for j, r in enumerate(tr["rows"]):
        value = score.primal[j].item()
        br = score.simultaneous[j].item()
        np.testing.assert_allclose(
            [value, br, score.encoding[j].item()],
            [r["primal"], r["br_p2"], r["encoder"]],
            atol=1e-11,
            rtol=0,
        )
        rows.append([r["update"], value, level, br, br])
    report = {
        "seed": seed,
        "lower": L,
        "rows": rows,
        "train_s": tr["train_s"],
        "peak_bytes": tr["peak_bytes"],
        "variance": score.innovation[-1].tolist(),
        "encoder": score.encoding[-1].item(),
    }
    if not network:
        return report
    net = FlightSignals(s.count, tr["bias"]).double()
    net.load_state_dict(
        torch.load(folder / "network.pt", map_location="cpu", weights_only=True)
    )
    torch.testing.assert_close(
        net(torch.tensor(x)[None], torch.tensor(p)[None])[0], z[-1]
    )
    # Original simulator start distribution, evaluated in the unbounded LQ game.
    X = torch.stack([state(scenario(j)[0]) for j in SCENARIOS])
    P = torch.tensor(np.array([scenario(j)[1] for j in SCENARIOS]), dtype=torch.float64)
    held = s.evaluate(X, P, net(X, P), 0.001)
    witness = LandingPolicy.load(ROOT / "amortized/flight-landing.npz")
    checks = []
    for j, (xx, pp) in enumerate(zip(X.numpy(), P.numpy(), strict=True)):
        *_, policy, estimate = witness(xx, pp)
        lower = SequenceGame.condense(g, xx).best_response(policy)[0] @ pp
        np.testing.assert_allclose(lower, estimate, atol=1e-7, rtol=0)
        checks.append(
            [SCENARIOS[j], held.primal[j].item(), held.simultaneous[j].item(), lower]
        )
    if any(b < l - 1e-10 for _, _, b, l in checks):
        raise ArithmeticError("Negative strategy gap bound")
    report["held"] = checks
    return report


def main(ordered, approach, output):
    torch.set_num_threads(1)
    level = float(primal_floor())
    if not 0 <= verify() - level <= 1e-7:
        raise ArithmeticError("Primal lower levels disagree")
    scores = {"cartpole": [cartpole(ordered, i) for i in range(5)]}
    for net in (False, True):
        scores["flight-net" if net else "flight-landing"] = [
            flight(approach, i, net, level) for i in range(5)
        ]
    for game, group in scores.items():
        a = np.array([r["rows"] for r in group])
        lower = np.array([r["lower"] for r in group])
        assert np.all(a[:, :, 1] >= a[:, :, 2] - 1e-11) and np.all(
            a[:, :, 4] >= lower[:, None] - 1e-11
        )
        print(
            game,
            "primal upper",
            (a[:, -1, 1] - a[:, -1, 2]).max(),
            "gap upper",
            (a[:, -1, 4] - lower).mean(),
            "response width",
            (a[:, :, 4] - a[:, :, 3]).max(),
            "time",
            np.mean([r["train_s"] for r in group]),
            "peak",
            max(r["peak_bytes"] for r in group),
            flush=True,
        )
    held = np.array([r["held"] for r in scores["flight-net"]])
    print("flight held upper", (held[:, :, 2] - held[:, :, 3]).mean())
    output.write_text(json.dumps(scores, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["ordered", "approach", "output"]:
        parser.add_argument(k, type=Path)
    main(**vars(parser.parse_args()))
