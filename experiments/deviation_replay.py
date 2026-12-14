"""Cross saved P1 and P2 checkpoints to isolate changes in the P2 deviation gap."""

import json
from types import SimpleNamespace

import numpy as np
import torch

from .one_pair import ROOT, command, flight, landing, problem


@torch.no_grad()
def replay(name, intervals):
    folder = ROOT.parent / "one"
    game, x, prior = problem(name)
    specs = SimpleNamespace(**{
        **np.load(folder / f"{name}.npz"),
        **np.load(folder / f"{name}-audit.npz"),
    })
    specs.d, specs.n, specs.m = 24, len(x), game.B2.shape[1]
    rows = json.loads((folder / f"{name}.json").read_text())
    with np.load(ROOT / f"{name}-p1.npz") as p1, np.load(folder / f"{name}-net.npz") as p2:
        np.testing.assert_array_equal(p1["steps"], p2["steps"])
        steps = p1["steps"].tolist()
        for start, end in intervals:
            for t1, t2 in [(start, start), (end, start), (start, end), (end, end)]:
                weights = p2["w"][steps.index(t2)]

                def act(t, states, dual):
                    return command(specs, weights, t, states, dual)

                matched = [r for r in rows if r["step"] == t1]
                np.testing.assert_array_equal(sorted(r["seed"] for r in matched), range(5))
                gaps = []
                for row in matched:
                    seed = row["seed"]
                    signals = p1[f"s{seed}"][steps.index(t1)]
                    if name == "landing":
                        cost, _ = landing(game, x, prior, signals, act)
                    else:
                        cost, _ = flight(seed, x, prior, signals, act)
                    # The maximizing response B depends on P1 only.
                    gap = row["B"] - cost
                    if t1 == t2:
                        np.testing.assert_allclose(gap, row["p2"], atol=1e-10, rtol=0)
                    gaps.append(gap)
                print(f"{name:16} {t1:5} {t2:5} {np.mean(gaps):.8f}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Game                P1    P2  Mean P2 deviation gap")
    replay("landing", [(0, 100), (1000, 1100)])
    replay("flight-landing", [(0, 250), (4000, 4250)])
