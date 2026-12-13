"""Compare the learned primal tree and immediate separation at matched inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.ordered_effort import OrderedEffort, simultaneous_response
from oslqg_bench.tasks import make_task

from .amortized_security import contexts
from .cartpole_ordered import Signals

ROOT = Path(__file__).resolve().parents[1]


def audit(folder, seed, output, delta=1e-3):
    torch.set_num_threads(1)
    s = OrderedEffort(make_task("cartpole"))
    reference = json.loads(
        (ROOT / "results/simultaneous/amortized/cartpole.json").read_text()
    )["rows"]
    L = np.array([r["L"] for r in reference])
    path = folder / f"net-{seed}.npz"
    d = np.load(path, allow_pickle=False)
    X, p = d["X"], d["p"]
    np.testing.assert_array_equal(X, [r["x"] for r in reference])
    np.testing.assert_array_equal(p, [r["p"] for r in reference])
    if int(d["seed"]) != seed or bool(d["direct"]):
        raise ValueError("Unexpected training checkpoint")
    model = Signals(s.K, quadratic=bool(d["quadratic"])).double()
    model.load_state_dict(
        torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    )

    def predict(x, p):
        with torch.no_grad():
            return model(torch.from_numpy(x), torch.from_numpy(p)).numpy()

    np.testing.assert_allclose(predict(X, p), d["logits"][-1], rtol=1e-12, atol=1e-12)

    def br(x, p, e):
        return np.array(
            [simultaneous_response(s, y, p[j], e, j, delta) for j, y in enumerate(x)]
        ).T

    imm = s.evaluate(X, p, np.full((len(X), s.K), np.inf))
    lo, hi = br(X, p, imm)
    rows = []
    for j, it in enumerate(d["iteration"]):
        e = s.evaluate(X, p, d["logits"][j])
        np.testing.assert_allclose(e.value, d["primal"][j], rtol=0, atol=1e-13)
        a, b = br(X, p, e)
        if np.any(b < L - 1e-11) or np.any(b < a):
            raise ArithmeticError("Inconsistent simultaneous enclosure")
        rows.append(
            {
                "iteration": int(it),
                "seconds": float(d["seconds"][j]),
                "primal": float(e.value.mean()),
                "primal_error_upper": float(np.mean(e.value - d["lower"][j])),
                "primal_improvement": float(np.mean(imm.value - e.value)),
                "improved": int(np.sum(imm.value - e.value > 1e-10)),
                "simultaneous_gap_upper": float(np.mean(b - L)),
                "simultaneous_improvement_lower": float(np.mean(lo - b)),
                "simultaneous_improvement_upper": float(np.mean(hi - a)),
                "max_width": float(np.max(b - a)),
            }
        )
    # Separate contexts used only after model selection. Compare directly,
    # without using the lower value at another initial state.
    fresh_seed = 2026121377
    Y, q = contexts("cartpole", 128, fresh_seed)
    trial = s.evaluate(Y, q, predict(Y, q))
    baseline = s.evaluate(Y, q, np.full((len(Y), s.K), np.inf))
    a, b = br(Y, q, trial)
    c, h = br(Y, q, baseline)
    report = {
        "seed": seed,
        "delta": delta,
        "peak_bytes": int(d["peak_bytes"]),
        "held_out": len(X),
        "quadratic": bool(d["quadratic"]),
        "delay_opportunities": int(np.sum(imm.prefix.min(1) < 0)),
        "immediate_gap_upper": float(np.mean(hi - L)),
        "rows": rows,
        "independent": {
            "count": len(Y),
            "seed": fresh_seed,
            "primal_improvement": float(np.mean(baseline.value - trial.value)),
            "opportunities": int(np.sum(baseline.prefix.min(1) < 0)),
            "improved": int(np.sum(baseline.value - trial.value > 1e-10)),
            "simultaneous_improvement_lower": float(np.mean(c - b)),
            "simultaneous_improvement_upper": float(np.mean(h - a)),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"seed-{seed}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(seed, rows[-1], report["independent"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delta", type=float, default=1e-3)
    audit(**vars(parser.parse_args()))
