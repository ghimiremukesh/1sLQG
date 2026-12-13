"""Check the full-horizon fits against a scalar bound and paired episode costs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.report import paired, score


def audit(root, task):
    out = root / task
    models = []
    records = []
    for seed in range(5):
        ck, m = restore(out / f"{seed}.pt", "cpu")
        assert m.task.name == task and m.depth == m.task.steps
        assert ck["config"]["seed"] == seed and len(ck["updates"]) == 300
        # Independent of training. The minimum over posterior variances
        # follows by backward induction and does not feed into the policy.
        bound = 0.0
        for delta in m.delta:
            bound = min(0.0, bound + delta.item())
        s = m.strengths().detach()
        gap = (m.corrections(s)[-1].item() - bound) / 4
        assert gap >= -1e-12
        models.append(
            {
                "seed": seed,
                "equal_prior_primal_gap": gap,
                "strength_in_execution_order": s.flip(0).tolist(),
            }
        )
    result = {"horizon": m.depth, "policies": models}
    if task == "manipulation":
        return result
    count, start = (100, 1200000) if task == "navigation" else (30, 900000)
    for mode, seed in [("immediate", 0), *(("learned", i) for i in range(5))]:
        doc = json.loads((out / f"{mode}-{seed}.json").read_text())
        assert doc["checkpoint"] == checkpoint_id(out / f"{seed}.pt")
        assert doc["mode"] == mode and doc["online"] == 0 and doc["actuator_noise"] == 0
        assert doc["timing"] == "simultaneous" and doc["steps"] == m.depth
        assert doc["scenarios"] == count and doc["start"] == start
        rows = doc["episodes"]
        ids = doc["opponents"]
        assert len(ids) == (5 if task == "navigation" else 3)
        assert len(rows) == count * len(ids)
        assert {(r["scenario"], r["opponent"]) for r in rows} == {
            (i, o) for i in range(start, start + count) for o in ids
        }
        if mode == "immediate":
            base = rows
            result["opponents"] = ids
        assert ids == result["opponents"]
        stats = score(rows)
        records.append(
            {
                "mode": mode,
                "seed": seed,
                "worst_cost": stats["worst_cost"],
                "by_opponent": stats["opponent_means"],
                "goal_error": float(
                    np.mean([r["metrics"]["goal_error_m"] for r in rows])
                ),
                "opponent_goal_error": float(
                    np.mean([r["metrics"]["opponent_goal_error_m"] for r in rows])
                ),
                "termination_rate": stats["termination_rate"],
                "paired_with_immediate": paired(rows, base),
            }
        )
    result.update(
        start=start,
        scenarios=count,
        runs=records,
        learned_means={
            key: float(np.mean([r[key] for r in records[1:]]))
            for key in (
                "worst_cost",
                "goal_error",
                "opponent_goal_error",
                "termination_rate",
            )
        },
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    save_json(
        args.root / "summary.json",
        {
            task: audit(args.root, task)
            for task in ("navigation", "flight-bullet", "manipulation")
        },
    )
