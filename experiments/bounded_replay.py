"""Reconstruct both bounded policies on the first even-prior held-out start."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.lq.navigation_box import NavigationBox, evaluate

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/navigation-control"
SIGNALS = ROOT / "gallery-signals.json"


def export_signals(folder, x, p):
    """Optional export from the seed-0 training run, before refinement."""
    import torch

    from oslqg_bench.lq.binary_signals import BinarySignals

    from .navigation_box import Network

    with np.load(folder / "box-0.npz") as d:
        signals = BinarySignals(25, 0, float(d["branching"]))
        np.testing.assert_array_equal(signals.paths, d["paths"])
    model = Network(len(signals.histories)).double()
    model.load_state_dict(
        torch.load(folder / "box-0-5000.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x[None]), torch.from_numpy(p[None]))[0]
        mass = signals.masses(logits, p).numpy()
    SIGNALS.write_text(
        json.dumps({"paths": signals.paths, "mass": mass.tolist()}, allow_nan=False)
        + "\n"
    )


def replay(folder=None):
    records = json.loads((ROOT / "heldout.json").read_text())
    j, (case, x, p, _) = next(
        (i, row) for i, row in enumerate(records["cases"]) if row[2] == [0.5, 0.5]
    )
    x, p = np.array(x), np.array(p)
    if folder is not None:
        export_signals(folder, x, p)
    data = json.loads(SIGNALS.read_text())
    benchmark = next(r["cost"][j] for r in records["traces"] if r["arm"] == "immediate")
    learned = next(
        r["cost"][j]
        for r in records["traces"]
        if r["arm"] == "box" and not r["swap"] and r["step"] == 5000 and r["seed"] == 0
    )
    out = {}
    for name, paths, mass, cost in [
        ("learned", data["paths"], np.array(data["mass"]), learned),
        ("immediate", [[0] * 25, [1] * 25], np.diag(p), benchmark),
    ]:
        np.testing.assert_allclose(mass.sum(axis=0), p, atol=1e-12, rtol=0)
        tree = NavigationBox(paths)
        q = evaluate(tree, x, mass, bounded=True)
        np.testing.assert_allclose(q.cost, cost, atol=1e-11, rtol=0)
        assert (
            q.response_gap < 1e-10 and max(abs(q.u).max(), abs(q.v).max()) <= 1 + 1e-12
        )
        task = tree.task
        rows = []
        for typ in (0, 1):
            # Select a representative leaf conditional on the true goal.
            # Bayes updates use all leaves sharing the observed prefix.
            leaf = mass[:, typ].argmax()
            states, posterior = [x], [p[typ]]
            for k, (u, v) in enumerate(zip(q.u[leaf], q.v[leaf], strict=True)):
                states.append(task.A @ states[-1] + task.B1 @ u + task.B2 @ v)
                ix = tree.edge.index[:, k] == tree.edge.index[leaf, k]
                weights = mass[ix].sum(0)
                posterior.append(weights[typ] / weights.sum())
            rows.append(
                {
                    "type": typ + 1,
                    "x": np.array(states).tolist(),
                    "p": posterior,
                    "case": case,
                    "dt": task.dt,
                    "expected_cost": q.cost,
                }
            )
        out[name] = rows
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--net", type=Path, help="Re-export signals from the net directory"
    )
    for arm, rows in replay(parser.parse_args().net).items():
        print(arm, rows[0]["case"], rows[0]["expected_cost"])
        for r in rows:
            print(r["type"], np.round(r["p"], 4))
