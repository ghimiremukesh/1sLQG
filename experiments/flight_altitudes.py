"""Replay the public-belief PPO episodes and record both final altitudes."""

import json
import sys
from pathlib import Path

import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import restore
from oslqg_bench.rollout import rollout
from oslqg_bench.tasks import make_task

if __name__ == "__main__":
    torch.set_num_threads(1)
    d = Path(sys.argv[1])
    mode, seed = sys.argv[2].split("-")
    ref = json.loads((d / f"{mode}-{seed}.json").read_text())
    model = restore(d / (seed + ".pt"), "cpu")[1].eval()
    opp = restore(d / "pool-1729/ppo.pt", "cpu")[1].eval().p2
    t = make_task("flight-bullet")
    e = make_engine(t)
    out = []
    try:
        for r in ref["episodes"]:
            if r["opponent"] != "ppo-1729":
                continue
            a, _ = rollout(t, e, model, opp, r["scenario"], 30, mode=mode, trace=True)
            assert (
                abs(a["cost"] - r["cost"]) < 1e-10 and a["decisions"] == r["decisions"]
            )
            v = a["trace"]["state"][-1]
            out.append(
                {
                    "i": r["scenario"],
                    "steps": r["decisions"],
                    "p1": v[2],
                    "p2": v[8],
                    "cost": a["cost"],
                }
            )
    finally:
        e.close()
    assert len(out) == 100
    (d / (sys.argv[2] + ".altitudes")).write_text(json.dumps(out))
